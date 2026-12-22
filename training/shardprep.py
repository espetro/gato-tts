"""Pilot data shard: a few hundred provenance-cleared English clips.

Source decision (docs/decisions.md, 2026-12-22): Common Voice validated en
(CC0) is the project's first-choice clean corpus and has a register row, but
Mozilla now serves all Common Voice downloads behind an authenticated session,
which a headless Kaggle kernel cannot present. For the measurement pilot the
shard therefore comes from LibriSpeech dev-clean (OpenSLR-12, CC-BY-4.0,
direct anonymous HTTPS, 337 MB tar): read audiobook speech, curated
per-utterance transcripts, many speakers. License position is documented in
the register; CC-BY requires attribution, which the shipping chain decision
(docs/decisions.md, licensing policy) accepts. Common Voice stays the
first choice for Milestone 2 scale-up once an access path exists.

The heavy parts (tarball download, extraction, Mimi latent encoding) run in
the kernel, not on this Mac. Locally only the pure selection/manifest logic
is unit-tested, on synthetic audio.
"""

from __future__ import annotations

import json
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

# Source of record: https://www.openslr.org/12/ (LibriSpeech, CC-BY-4.0;
# audio and texts public-domain LibriVox/Project Gutenberg, corpus release
# under CC-BY-4.0 per the OpenSLR page). dev-clean: 337 MB, 2703 utterances,
# 40 speakers, read English speech with per-utterance transcripts.
LIBRISPEECH_DEV_CLEAN_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_PROVENANCE = {
    "corpus": "LibriSpeech dev-clean",
    "release": "OpenSLR-12 (2017-10-03 file date)",
    "license": "CC-BY-4.0",
    "url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
}

DEFAULT_CLIP_COUNT = 320
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 12.0


@dataclass
class Clip:
    """One utterance in the pilot shard."""

    clip_id: str
    path: str  # final audio path (relative to the manifest)
    duration: float
    transcript: str
    speaker: str


def parse_librispeech_transcript(transcript_text: str) -> dict[str, str]:
    """Parse a LibriSpeech *.trans.txt file: '<speaker>-<chapter>-<utt> <text>' lines."""
    utterances: dict[str, str] = {}
    for line in transcript_text.splitlines():
        line = line.strip()
        if not line:
            continue
        utt_id, _, text = line.partition(" ")
        utterances[utt_id] = text.strip()
    return utterances


def select_clips(clips: list[Clip], limit: int, seed: int = 0) -> list[Clip]:
    """Deterministic shard selection: duration-bounded, seeded shuffle, stable order.

    The same inputs always yield the same shard, so a kernel rerun reproduces
    the pilot's data stream exactly.
    """
    eligible = [
        clip for clip in clips
        if MIN_DURATION_SEC <= clip.duration <= MAX_DURATION_SEC
    ]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected = sorted(eligible[:limit], key=lambda clip: clip.clip_id)
    return selected


def write_manifest(clips: list[Clip], manifest_path: Path) -> Path:
    """Write the upstream training schema: one JSON object per line,
    {"path", "duration", "transcript"}. Relative paths keep the shard
    relocatable (the kernel copies clips next to the manifest)."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as handle:
        for clip in clips:
            handle.write(json.dumps({
                "path": clip.path,
                "duration": round(clip.duration, 3),
                "transcript": clip.transcript,
            }) + "\n")
    return manifest_path


def index_librispeech_extract(root: Path) -> list[Clip]:
    """Walk an extracted LibriSpeech tree into Clip records (no copying).

    Layout: <root>/LibriSpeech/dev-clean/<speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac
    with per-chapter <speaker>-<chapter>.trans.txt.
    """
    import soundfile as sf

    clips: list[Clip] = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        utterances = parse_librispeech_transcript(trans_file.read_text())
        for utt_id, transcript in utterances.items():
            audio = trans_file.parent / f"{utt_id}.flac"
            if not audio.exists():
                continue
            info = sf.info(str(audio))
            clips.append(Clip(
                clip_id=utt_id,
                path=str(audio.relative_to(root)),
                duration=info.duration,
                transcript=transcript,
                speaker=utt_id.split("-")[0],
            ))
    return clips


def download_and_extract(url: str, workdir: Path) -> Path:
    """Kernel-side: stream-download the tarball and extract it. ~400 MB disk."""
    import urllib.request

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    archive = workdir / "dev-clean.tar.gz"
    if not archive.exists():
        with urllib.request.urlopen(url) as response, open(archive, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    extract_root = workdir / "extracted"
    if not extract_root.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_root, filter="data")
    return extract_root


def build_shard(workdir: Path, limit: int = DEFAULT_CLIP_COUNT,
                seed: int = 0, url: str = LIBRISPEECH_DEV_CLEAN_URL) -> dict:
    """Kernel-side end-to-end: download, extract, select, copy clips, manifest.

    Returns {"manifest": path, "clips": n, "provenance": {...}}. The clip
    copies live in <workdir>/clips so the whole directory is relocatable.
    """
    extract_root = download_and_extract(url, workdir)
    clips = index_librispeech_extract(extract_root)
    selected = select_clips(clips, limit, seed)
    clips_dir = Path(workdir) / "clips"
    clips_dir.mkdir(exist_ok=True)
    relocated: list[Clip] = []
    for clip in selected:
        source = extract_root / clip.path
        target = clips_dir / Path(clip.path).name
        if not target.exists():
            target.write_bytes(source.read_bytes())
        relocated.append(Clip(
            clip_id=clip.clip_id,
            path=f"clips/{target.name}",
            duration=clip.duration,
            transcript=clip.transcript,
            speaker=clip.speaker,
        ))
    manifest = write_manifest(relocated, Path(workdir) / "shard_manifest.jsonl")
    return {
        "manifest": str(manifest),
        "clips": len(relocated),
        "provenance": dict(LIBRISPEECH_PROVENANCE),
    }
