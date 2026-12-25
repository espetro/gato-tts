"""YODAS v3 acquisition pipeline: metadata-driven segment selection and streaming extraction.

Scale-up phase 1 (docs/research/2026-12-23-scale-up-integration-plan.md): es/fr
training scale comes from espnet/yodas3.1 (CC-BY-4.0, ungated anonymous HTTPS).
Layout reconnaissance 2026-12-24:

- ``data/<lang>/audio/NNNN.tar`` + ``data/<lang>/metadata/NNNN.parquet`` pairs,
  421 pairs for es. Each metadata row is ONE WHOLE VIDEO (length up to hours);
  ``transcript`` is a JSON array of timed segments with word-level timestamps
  (``[{"start": ms, "duration": ms, "text": ..., "words": [{"t": ms, "w": ...}]}]``).
- The tar holds one audio file per video id. Extraction therefore mirrors the
  MLS kernel design: cut clips out of long-form audio at the segment
  timestamps — except YODAS timestamps come from youtube-caption alignment,
  not forced alignment, so the admission lattice's ASR-agreement lane is not
  optional, it is the alignment oracle.
- ``transcript_lang`` / ``locale_lang`` are file-level and unreliable per the
  corpus landscape doc: per-segment text LID (glotlid lane) is required.

Pipeline stages, each independently testable:

1. ``parse_segments`` — metadata row -> candidate clip specs (pure)
2. ``select_segments`` — filter by duration/text/bandwidth/language metadata
   and subsample to a clip budget per video, so one long video cannot dominate
   the shard (pure, deterministic under seed)
3. ``stream_extract`` — stream a tar over HTTP, decode selected videos, cut
   segment clips at the timestamps, write opus clips (venue-side heavy path)
4. admission: hand the cut shard to ``training.admit`` — the lattice is the
   gate, this module only produces candidates

Local testing uses the real metadata parquet (small) and synthetic audio;
the full extraction run is a venue job.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass

# Segment selection bounds — lattice A2 alignment: [3, 30] s clips.
SEG_MIN_SEC = 3.0
SEG_MAX_SEC = 30.0
# A long tail of youtube captions is music/noise tags or empty; the text must
# carry enough alphabetic content to be a speech segment.
MIN_ALPHA_CHARS = 12
# Bandwidth floor: es training targets the 24 kHz codec path; segments from
# videos with estimated bandwidth under ~12 kHz are telephone-grade and the
# upsampling cost is pure loss. 16000 hz is a conservative floor.
MIN_BANDWIDTH_HZ = 12000.0
# Cap per video: one long video (a 3 h podcast) must not dominate the shard's
# speaker distribution — the speaker is constant within a video.
MAX_CLIPS_PER_VIDEO = 12


@dataclass
class SegmentSpec:
    video_id: str
    shard: str
    start_ms: int
    duration_ms: int
    text: str


def parse_segments(row: dict) -> list[SegmentSpec]:
    """Metadata row -> raw segment specs. Tolerant of malformed JSON: a row
    that does not parse yields nothing, not an exception — the admission
    lattice never sees it."""
    try:
        segs = json.loads(row["transcript"])
    except Exception:
        return []
    if not isinstance(segs, list):
        return []
    out = []
    for seg in segs:
        try:
            start = int(seg["start"])
            dur = int(seg["duration"])
            text = str(seg.get("text") or "").strip()
        except Exception:
            continue
        out.append(SegmentSpec(
            video_id=row["id"], shard=str(row["shard"]),
            start_ms=start, duration_ms=dur, text=text,
        ))
    return out


_CAPTION_TAG = re.compile(r"^\[(music|música|applause|laughter|noise|silence).*\]$", re.IGNORECASE)


def select_segments(
    rows: list[dict],
    lang: str,
    max_per_video: int = MAX_CLIPS_PER_VIDEO,
    seed: int = 20261224,
    merge_first: bool = True,
) -> list[SegmentSpec]:
    """Filter and subsample candidate segments across all metadata rows.

    Filters (metadata-only stage — the audio-side gates run later in admit):
    - duration inside [SEG_MIN_SEC, SEG_MAX_SEC]
    - text carries >= MIN_ALPHA_CHARS alphabetic characters and is not a
      caption tag ([Música] and friends carry no speech content)
    - the row's own language metadata agrees with the target lang when present
      (file-level hint only — the lattice re-checks per segment)
    - estimated bandwidth above the floor
    Then deterministic subsampling caps clips per video.
    """
    rng = random.Random(seed)
    by_video: dict[str, list[SegmentSpec]] = {}
    for row in rows:
        if row.get("estimated_bandwidth_hz") and row["estimated_bandwidth_hz"] < MIN_BANDWIDTH_HZ:
            continue
        tlang = row.get("transcript_lang")
        if tlang and tlang != lang:
            continue
        for spec in parse_segments(row):
            dur_s = spec.duration_ms / 1000.0
            if not (SEG_MIN_SEC <= dur_s <= SEG_MAX_SEC):
                continue
            alpha = sum(1 for c in spec.text if c.isalpha())
            if alpha < MIN_ALPHA_CHARS:
                continue
            if _CAPTION_TAG.match(spec.text):
                continue
            by_video.setdefault(spec.video_id, []).append(spec)
    selected = []
    for video_id, specs in sorted(by_video.items()):
        merged_specs = merge_adjacent_segments(specs) if merge_first else specs
        if len(merged_specs) > max_per_video:
            merged_specs = rng.sample(merged_specs, max_per_video)
        selected.extend(merged_specs)
    return selected


def merge_adjacent_segments(specs: list[SegmentSpec], max_gap_ms: int = 1500,
                            max_merged_ms: int = 20000) -> list[SegmentSpec]:
    """Merge consecutive same-video captions into longer speech segments.

    Validated need (2026-12-24 yield measurement): realigned tight spans are
    2-3.5 s where the lattice floor is 3 s, because youtube captions fragment
    continuous speech. Adjacent captions in the same video with small gaps
    are almost always continuous speech by the same speaker; merging them
    before cutting yields clips in the lattice's target length band and
    improves DNSMOS measurement quality (less zero-padding distortion).
    Merging happens on caption boundaries; the realignment stage still
    decides the true tight span, so a wrong merge costs nothing but one
    no-match.
    """
    by_video: dict[str, list[SegmentSpec]] = {}
    for s in specs:
        by_video.setdefault(s.video_id, []).append(s)
    merged: list[SegmentSpec] = []
    for video_id, segs in by_video.items():
        segs = sorted(segs, key=lambda s: s.start_ms)
        cur = None
        for s in segs:
            if cur is None:
                cur = SegmentSpec(s.video_id, s.shard, s.start_ms, s.duration_ms, s.text)
                continue
            cur_end = cur.start_ms + cur.duration_ms
            gap = s.start_ms - cur_end
            new_dur = (s.start_ms + s.duration_ms) - cur.start_ms
            if gap <= max_gap_ms and new_dur <= max_merged_ms:
                cur.duration_ms = new_dur
                cur.text = cur.text.rstrip() + " " + s.text.lstrip()
            else:
                merged.append(cur)
                cur = SegmentSpec(s.video_id, s.shard, s.start_ms, s.duration_ms, s.text)
        if cur is not None:
            merged.append(cur)
    return merged


def metadata_stats(rows: list[dict], lang: str) -> dict:
    """Yield estimate for planning: how many admissible-candidate clips does a
    metadata parquet imply, before the audio-side lattice?"""
    selected = select_segments(rows, lang)
    hours = sum(s.duration_ms for s in selected) / 3.6e6
    return {
        "videos": len({r["id"] for r in rows}),
        "videos_with_candidates": len({s.video_id for s in selected}),
        "candidate_clips": len(selected),
        "candidate_hours": round(hours, 2),
    }


# ---------------------------------------------------------------------------
# Stage 3: streaming extraction (venue-side heavy path)
# ---------------------------------------------------------------------------

def stream_extract(
    tar_url: str,
    specs: list[SegmentSpec],
    out_dir,
    tar_file: str | None = None,
    hf_token: str | None = None,
    byte_budget: int = 0,
    verbose: bool = True,
    window_pad_ms: int = 0,
    bitrate: str = "32k",
) -> dict:
    """Stream a YODAS audio tar over HTTP and cut selected segments.

    Iterates the tar in stream mode — no seek, no full download: entries
    arrive in tar order, wanted videos are decoded and cut on the fly,
    everything else is discarded as it passes. ``byte_budget`` (compressed
    bytes read) caps the scan for partial/testing runs; 0 means whole tar.

    Output layout matches the project shard convention: ``out_dir/clips/``
    opus files plus rows suitable for shard_manifest.jsonl (returned, not
    written — the caller composes the manifest).
    """
    import subprocess
    import tarfile
    import tempfile
    import urllib.request
    from pathlib import Path

    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    wanted: dict[str, list[SegmentSpec]] = {}
    for s in specs:
        wanted.setdefault(s.video_id, []).append(s)

    rows = []
    stats = {"bytes_read": 0, "tar_entries": 0, "videos_cut": 0, "clips_written": 0,
             "videos_wanted": len(wanted), "aborted_budget": False, "retries": 0}

    # Rate-limit resilience (2026-12-24 research): HF resolver limits are
    # per-request and generous (3-5k per 5 min) — a tar stream is ONE request,
    # so the practical risks are connection drops over multi-GB reads and the
    # per-IP/per-account CDN egress allowance, not request counts. Mitigations
    # here: retry with exponential backoff, and skip videos already cut in a
    # previous attempt so a resume costs download bytes only, never
    # re-computation. Using an authenticated HF token (free tier) moves the
    # egress accounting off shared per-IP pools — important on venues like
    # Kaggle whose egress IPs are crowded.
    done_file = out_dir / ".cut_videos"
    already_cut = set()
    all_wanted = dict(wanted)
    if done_file.exists():
        already_cut = set(done_file.read_text().split())
        # recover rows for videos cut in a previous attempt so the manifest
        # stays complete across resumes
        for vid in already_cut:
            if vid not in all_wanted:
                continue
            for idx, spec in enumerate(all_wanted[vid]):
                clip = clips_dir / f"{vid[:16]}_{idx:03d}.opus"
                if clip.exists():
                    rows.append({
                        "path": f"clips/{clip.name}",
                        "duration": round(spec.duration_ms / 1000.0, 2),
                        "transcript": spec.text,
                        "yodas_video_id": vid,
                        "yodas_start_ms": spec.start_ms,
                    })
        wanted = {v: s for v, s in wanted.items() if v not in already_cut}
        if not wanted:
            return {"rows": rows, "stats": {**stats, "all_videos_already_cut": True,
                                            "clips_written": len(rows)}}

    import time as _time
    max_attempts = 4
    for attempt in range(max_attempts):
        if attempt:
            backoff = 30 * (2 ** (attempt - 1))
            print(f"retry {attempt}/{max_attempts - 1} after {backoff}s", flush=True)
            _time.sleep(backoff)
            stats["retries"] += 1
        try:
            if tar_file:
                resp = open(tar_file, "rb")
            else:
                headers = {"User-Agent": "tiny-tts-yodasprep"}
                if hf_token:
                    headers["Authorization"] = f"Bearer {hf_token}"
                req = urllib.request.Request(tar_url, headers=headers)
                resp = urllib.request.urlopen(req, timeout=120)
            break
        except Exception as e:
            print(f"open failed: {e}", flush=True)
    else:
        raise RuntimeError(f"could not open tar stream after {max_attempts} attempts")

    class CountingReader:
        def __init__(self, raw):
            self.raw = raw
        def read(self, n=-1):
            data = self.raw.read(n)
            stats["bytes_read"] += len(data or b"")
            if byte_budget and stats["bytes_read"] >= byte_budget:
                stats["aborted_budget"] = True
                raise EOFError("byte budget reached")
            return data

    # NOTE: a mid-stream drop currently aborts the scan; the checkpoint above
    # makes re-invocation cheap (already-cut videos are skipped), so the
    # caller's retry loop is the resume mechanism.
    try:
        with tarfile.open(fileobj=CountingReader(resp), mode="r|") as tar:
            for member in tar:
                stats["tar_entries"] += 1
                if not member.isfile():
                    continue
                # entries are <video_id>.<ext> pairs: a .json sidecar plus the
                # audio container (.webm in es tar 0000). Only audio extensions
                # are cut — the sidecar would decode to nothing and waste an
                # ffmpeg invocation per video.
                name = member.name.rsplit("/", 1)[-1]
                stem, dot, ext = name.rpartition(".")
                if not dot or ext.lower() not in ("webm", "opus", "ogg", "mp3", "m4a", "mp4", "wav", "flac"):
                    continue
                if stem not in wanted:
                    continue
                fobj = tar.extractfile(member)
                if fobj is None:
                    continue
                audio_bytes = fobj.read()
                rows.extend(_cut_video(audio_bytes, stem, wanted[stem], clips_dir,
                                        window_pad_ms=window_pad_ms, bitrate=bitrate))
                with open(done_file, "a") as df:
                    df.write(stem + "\n")
                stats["videos_cut"] += 1
                stats["clips_written"] = len(rows)
                if verbose:
                    print(f"cut {stem}: {len(wanted[stem])} segments "
                          f"({stats['bytes_read']/1e9:.2f} GB read)", flush=True)
    except EOFError:
        pass
    finally:
        resp.close()
    return {"rows": rows, "stats": stats}


def _cut_video(audio_bytes: bytes, video_id: str, specs: list[SegmentSpec], clips_dir,
               window_pad_ms: int = 0, bitrate: str = "32k") -> list[dict]:
    """Decode one video's audio and cut segment clips at their timestamps.

    ONE ffmpeg invocation per video with multiple outputs: each output seeks
    independently on the shared decoded stream (input-level -ss before -i is
    per-input, so we use output-level -ss/-t which ffmpeg applies per output).
    Measured motivation (2026-12-24 VPS harvest): spawning one ffmpeg per
    segment serializes behind the tar stream — 150 videos in 21 minutes at
    1.4 MB/s effective while the network can burst 22 MB/s; the stream stalls
    during every decode-cut. A single invocation decodes once and writes all
    segments, lifting the cut phase off the critical path.

    ``window_pad_ms`` > 0 selects harvest mode (data logistics design
    2026-12-24): clips are cut at caption span plus padding on both sides and
    rows carry both caption and window spans, so realignment can run later
    without re-downloading the source tar. The encoding is opus mono at 24
    kHz — the transcode-at-extraction decision."""
    import subprocess
    import tempfile
    from pathlib import Path

    rows = []
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        cmd = ["ffmpeg", "-v", "quiet", "-y", "-i", tmp_path]
        planned = []
        for idx, spec in enumerate(specs):
            out = clips_dir / f"{video_id[:16]}_{idx:03d}.opus"
            cap_start_s = spec.start_ms / 1000.0
            cap_dur_s = spec.duration_ms / 1000.0
            pad_s = window_pad_ms / 1000.0
            start_s = max(0.0, cap_start_s - pad_s)
            dur_s = cap_dur_s + 2 * pad_s
            # output-level seek: ffmpeg applies -ss/-t after decoding when
            # placed before the output file — sample-accurate at a small
            # decode cost, correct for youtube caption drift analysis
            cmd += ["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
                    "-ac", "1", "-ar", "24000", "-c:a", "libopus", "-b:a", bitrate,
                    str(out)]
            planned.append((out, spec, start_s, dur_s))
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        for out, spec, start_s, dur_s in planned:
            if not out.exists() or out.stat().st_size == 0:
                continue
            rows.append({
                "path": f"clips/{out.name}",
                "duration": round(dur_s, 2),
                "transcript": spec.text,
                "yodas_video_id": video_id,
                "yodas_start_ms": spec.start_ms,
                "caption_start_ms": spec.start_ms,
                "caption_duration_ms": spec.duration_ms,
                "window_start_ms": int(start_s * 1000),
                "window_duration_ms": int(dur_s * 1000),
            })
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return rows


def fetch_metadata_parquet(lang: str, shard: str, cache_dir) -> "Path":
    """Download one metadata parquet for a language shard (small, cacheable)."""
    import urllib.request
    from pathlib import Path
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"yodas-{lang}-meta-{shard}.parquet"
    if not dest.exists():
        url = f"https://huggingface.co/datasets/espnet/yodas3.1/resolve/main/data/{lang}/metadata/{shard}.parquet"
        urllib.request.urlretrieve(url, dest)
    return dest


def tar_url(lang: str, shard: str) -> str:
    return f"https://huggingface.co/datasets/espnet/yodas3.1/resolve/main/data/{lang}/audio/{shard}.tar"


def main(argv: list[str] | None = None) -> int:
    """``python -m training.yodasprep harvest --lang es --shard 0000 --out DIR``
    fetches the metadata parquet, selects and merges segments, then streams
    the tar cutting windowed candidates. The output is a candidate shard —
    realignment and admission run downstream (training.realign,
    training.admit), never here: re-tuning them must not force a re-download.
    ``--byte-budget`` caps compressed bytes read for rehearsal runs."""
    import argparse
    from pathlib import Path

    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(prog="python -m training.yodasprep")
    sub = ap.add_subparsers(dest="command", required=True)
    h = sub.add_parser("harvest", help="stream-cut windowed candidates from one tar")
    h.add_argument("--lang", required=True)
    h.add_argument("--shard", required=True, help="tar shard number, e.g. 0000")
    h.add_argument("--out", required=True)
    h.add_argument("--byte-budget", type=int, default=0,
                   help="cap compressed bytes read (0 = whole tar); rehearsal knob")
    h.add_argument("--window-pad-ms", type=int, default=4000,
                   help="padding each side of the caption span; must cover caption drift "
                   "(measured multi-second) — default matches realign.WINDOW_PAD_SEC")
    h.add_argument("--bitrate", default="32k",
                   help="opus bitrate; the transcode-at-extraction knob "
                   "(logistics doc open measurement 24k vs 32k)")
    h.add_argument("--meta-cache", default="/tmp/yodas-meta-cache")
    h.add_argument("--tar-file", default=None,
                   help="local tar path; skips streaming entirely (the "
                        "download-resume venue pattern: hf_hub_download "
                        "resumes at byte level, processing is then local)")
    h.add_argument("--hf-token", default=None,
                   help="HF token for authenticated streaming; falls back to "
                        "the HF_TOKEN env var, then anonymous")
    h.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    if args.command == "harvest":
        meta = fetch_metadata_parquet(args.lang, args.shard, args.meta_cache)
        rows = pq.read_table(meta).to_pylist()
        # select_segments already merges adjacent captions before capping
        # (merge_first=True default — subsampling after the merge preserves
        # adjacency, the 2026-12-24 yield-fix ordering)
        merged = select_segments(rows, args.lang, seed=args.seed)
        print(f"{len(merged)} merged candidate segments "
              f"across {len({s.video_id for s in merged})} videos")
        result = stream_extract(
            tar_url(args.lang, args.shard), merged, args.out,
            byte_budget=args.byte_budget, window_pad_ms=args.window_pad_ms,
            bitrate=args.bitrate, tar_file=args.tar_file,
            hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
        )
        out_dir = Path(args.out)
        manifest = out_dir / "candidates_manifest.jsonl"
        with open(manifest, "w") as f:
            for row in result["rows"]:
                f.write(json.dumps(row) + "\n")
        print(json.dumps(result["stats"], indent=2))
        print(f"candidates manifest: {manifest} ({len(result['rows'])} rows)")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
