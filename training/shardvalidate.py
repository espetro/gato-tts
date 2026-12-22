"""Harvest validation for built shards (post-kernel, pre-training).

Validates a shard directory produced by training/shardprep.py (a
shard_manifest.jsonl plus the clips/ tree next to it):

- hard failures: manifest row whose clip file is missing, does not decode
  with ffmpeg, or yields no stream metadata from ffprobe;
- warnings: decoded duration drifting from the manifest duration beyond
  tolerance, implausible sample rate / channel count, transcripts containing
  characters outside the expected script for the shard language, and
  duplicate clips (identical audio bytes or identical normalized transcripts);
- report: speaker diversity derived from the clip filename structure. The
  kernel names clips ``<seq>_<book>_<chapter>_<segment>.<ext>`` (MLS layout);
  distinct books and chapters approximate speaker diversity — MLS is largely
  speaker-per-book, so the book id is a speaker proxy (see shardprep docs).

CLI: ``python -m training.shardvalidate <shard-dir> [--lang es]``
Prints a JSON report; exits nonzero on hard failures, zero with warnings.
``--lang`` defaults to detection from shard_manifest.provenance.json
(spanish/french/german/korean); charset checking is skipped (with a note)
when the language cannot be determined.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DURATION_ABS_TOLERANCE_SEC = 0.35
DURATION_REL_TOLERANCE = 0.08
SAMPLE_RATE_RANGE = (8000, 48000)
MAX_CHANNELS = 2

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

# Transcript scripts: (a) latin languages — basic latin, latin-1 letters and
# punctuation (es/fr/de accents, ¡ ¿), latin extended-A (fr œ is in -B by
# unicode name but de fr de corpora occasionally carry œ/æ), digits and common
# punctuation; (b) korean — hangul syllables/jamo plus digits and punctuation.
_LATIN_LETTERS = (
    "À-ÖØ-öø-ÿĀ-ž"
    "ŒœÆæ"
)
_LATIN_OK = re.compile(
    rf"^[0-9A-Za-z{_LATIN_LETTERS}"
    r"\s\.,!\?;:\-'\"«»\(\)\[\]\/\\&%\+\*=<>@#\$°ºª¡¿…–—]+$",
    re.UNICODE,
)
_HANGUL_OK = re.compile(
    r"^[0-9ㄱ-ㅣ가-힯\s\.,!\?;:\-'\"«»\(\)\[\]\/\\&%\+\*=<>@#\$…–—A-Za-z]+$",
    re.UNICODE,
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

_LANG_BY_PROVENANCE = {
    "spanish": "es", "french": "fr", "german": "de", "korean": "ko",
}
_LANG_BY_URL = {
    "mls_spanish": "es", "mls_french": "fr", "mls_german": "de",
    "zeroth_korean": "ko", "dev-clean": "en",
}


def find_manifest(shard_dir: Path) -> Path:
    """Locate shard_manifest.jsonl in the shard dir (or its single subtree)."""
    shard_dir = Path(shard_dir)
    direct = shard_dir / "shard_manifest.jsonl"
    if direct.exists():
        return direct
    matches = sorted(shard_dir.rglob("shard_manifest.jsonl"))
    if not matches:
        raise FileNotFoundError(f"no shard_manifest.jsonl under {shard_dir}")
    return matches[0]


def detect_lang(shard_dir: Path, manifest: Path) -> str | None:
    """Best-effort language from the provenance sidecar."""
    for prov in (manifest.parent / "shard_manifest.provenance.json",):
        if not prov.exists():
            continue
        try:
            record = json.loads(prov.read_text())
        except json.JSONDecodeError:
            continue
        haystack = f"{record.get('corpus', '')} {record.get('url', '')}".lower()
        for needle, lang in _LANG_BY_PROVENANCE.items():
            if needle in haystack:
                return lang
        for needle, lang in _LANG_BY_URL.items():
            if needle in haystack:
                return lang
    return None


def _ffprobe(path: Path) -> dict | None:
    """Stream metadata via ffprobe, or None on failure."""
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels:format=duration",
             "-of", "json", str(path)],
            capture_output=True, timeout=60,
        )
        if out.returncode != 0:
            return None
        data = json.loads(out.stdout)
        stream = (data.get("streams") or [{}])[0]
        duration = data.get("format", {}).get("duration")
        return {
            "sample_rate": int(stream.get("sample_rate", 0)),
            "channels": int(stream.get("channels", 0)),
            "duration": float(duration) if duration else None,
        }
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def _decodes(path: Path) -> bool:
    """Full decode check: ffmpeg opus/flac/... -> null muxer."""
    try:
        out = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True, timeout=120,
        )
        return out.returncode == 0 and not out.stderr.strip()
    except (subprocess.SubprocessError, OSError):
        return False


def check_audio(row: dict, clip_path: Path) -> dict:
    """Audio checks for one manifest row. Returns per-clip issue entries."""
    issues: list[str] = []
    info = _ffprobe(clip_path)
    if info is None:
        return {"hard_failure": f"ffprobe failed or no audio stream: {clip_path.name}"}
    if not _decodes(clip_path):
        return {"hard_failure": f"ffmpeg decode failed: {clip_path.name}"}
    if info["duration"] is not None and row.get("duration") is not None:
        drift = abs(info["duration"] - row["duration"])
        tol = max(DURATION_ABS_TOLERANCE_SEC, DURATION_REL_TOLERANCE * row["duration"])
        if drift > tol:
            issues.append(
                f"duration drift {drift:.3f}s "
                f"(manifest {row['duration']:.3f}s, decoded {info['duration']:.3f}s)"
            )
    if not (SAMPLE_RATE_RANGE[0] <= info["sample_rate"] <= SAMPLE_RATE_RANGE[1]):
        issues.append(f"sample rate {info['sample_rate']} outside {SAMPLE_RATE_RANGE}")
    if not (1 <= info["channels"] <= MAX_CHANNELS):
        issues.append(f"channels {info['channels']} outside 1..{MAX_CHANNELS}")
    return {"issues": issues, "decoded_duration": info["duration"]}


def check_transcript(transcript: str, lang: str) -> list[str]:
    """Charset sanity: unexpected script or control characters."""
    issues: list[str] = []
    if _CONTROL.search(transcript):
        issues.append("control characters in transcript")
    if not transcript.strip():
        issues.append("empty transcript")
        return issues
    if lang in ("es", "fr", "de", "en"):
        if not _LATIN_OK.match(transcript):
            bad = sorted({ch for ch in transcript if not _LATIN_OK.match(ch)})
            issues.append(f"non-latin characters: {''.join(bad[:10])!r}")
    elif lang == "ko":
        if not _HANGUL_OK.match(transcript):
            bad = sorted({ch for ch in transcript if not _HANGUL_OK.match(ch)})
            issues.append(f"non-hangul characters: {''.join(bad[:10])!r}")
    return issues


def _speaker_parts(stem: str) -> tuple[str, str, str] | None:
    """Split '<seq>_<book>_<chapter>_<segment>' (kernel naming) into parts.

    Older pilots used '<speaker>-<chapter>-<utt>' LibriSpeech ids; those
    return (stem, '', ''). Anything else unparsable returns None.
    """
    parts = stem.split("_")
    if len(parts) == 4 and parts[0].isdigit():
        return parts[1], parts[2], parts[3]
    if "-" in stem:
        head, _, tail = stem.partition("-")
        return head, tail, ""
    return None


def validate_shard(shard_dir: Path, lang: str | None = None,
                   workers: int = 8) -> dict:
    shard_dir = Path(shard_dir)
    manifest = find_manifest(shard_dir)
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if lang is None:
        lang = detect_lang(shard_dir, manifest)

    hard_failures: list[str] = []
    warnings: list[dict] = []
    decoded_durations: dict[str, float] = {}
    byte_hashes: dict[str, list[str]] = {}
    transcripts: dict[str, list[str]] = {}
    books: set[str] = set()
    chapters: set[str] = set()

    def _check(row: dict) -> tuple[str, dict]:
        return row["path"], check_audio(row, manifest.parent / row["path"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rel_path, result in pool.map(_check, rows):
            clip_id = Path(rel_path).stem
            if "hard_failure" in result:
                hard_failures.append(f"{clip_id}: {result['hard_failure']}")
                continue
            for issue in result["issues"]:
                warnings.append({"clip": clip_id, "kind": "audio", "detail": issue})
            if result.get("decoded_duration") is not None:
                decoded_durations[clip_id] = result["decoded_duration"]

    for row in rows:
        clip_id = Path(row["path"]).stem
        clip_file = manifest.parent / row["path"]
        transcript = (row.get("transcript") or "").strip()
        if lang is not None:
            for issue in check_transcript(transcript, lang):
                warnings.append({"clip": clip_id, "kind": "transcript", "detail": issue})
        else:
            warnings.append({"clip": clip_id, "kind": "transcript",
                             "detail": "language unknown; charset check skipped"})
        if clip_file.exists():
            digest = hashlib.sha256(clip_file.read_bytes()).hexdigest()
            byte_hashes.setdefault(digest, []).append(clip_id)
        key = re.sub(r"\s+", " ", transcript.lower())
        transcripts.setdefault(key, []).append(clip_id)
        parts = _speaker_parts(clip_id)
        if parts:
            book, chapter, _ = parts
            books.add(book)
            if chapter:
                chapters.add(f"{book}/{chapter}")

    duplicate_audio = sorted(ids for ids in byte_hashes.values() if len(ids) > 1)
    duplicate_transcripts = sorted(
        ids for key, ids in transcripts.items() if len(ids) > 1 and key
    )
    for ids in duplicate_audio:
        warnings.append({"clip": ", ".join(ids), "kind": "duplicate",
                         "detail": "identical audio bytes"})
    for ids in duplicate_transcripts:
        warnings.append({"clip": ", ".join(ids), "kind": "duplicate",
                         "detail": "identical transcript"})

    manifest_total = sum(row.get("duration") or 0 for row in rows)
    decoded_total = sum(decoded_durations.values())
    per_book = Counter()
    for row in rows:
        parts = _speaker_parts(Path(row["path"]).stem)
        if parts:
            per_book[parts[0]] += 1
    counts = sorted(per_book.values()) or [0]

    return {
        "shard_dir": str(shard_dir),
        "manifest": str(manifest),
        "lang": lang,
        "clips_total": len(rows),
        "clips_checked": len(decoded_durations),
        "hard_failures": hard_failures,
        "warnings": warnings,
        "warning_count": len(warnings),
        "duplicates": {
            "identical_audio": duplicate_audio,
            "identical_transcripts": duplicate_transcripts,
        },
        "speaker_diversity": {
            "approximation": "MLS book id as speaker proxy (speaker-per-book for most books)",
            "distinct_books": len(books),
            "distinct_chapters": len(chapters),
            "clips_per_book": {
                "min": counts[0],
                "max": counts[-1],
                "mean": round(sum(counts) / len(counts), 2),
            },
        },
        "duration_sec": {
            "manifest_total": round(manifest_total, 1),
            "decoded_total": round(decoded_total, 1),
        },
        "ok": not hard_failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shard_dir", type=Path)
    parser.add_argument("--lang", default=None,
                        choices=["es", "fr", "de", "ko", "en"],
                        help="override language detection from provenance")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    try:
        report = validate_shard(args.shard_dir, lang=args.lang, workers=args.workers)
    except FileNotFoundError as exc:
        print(json.dumps({"ok": False, "hard_failures": [str(exc)]}, indent=2))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
