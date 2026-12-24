"""Consume stage: harvested candidates -> realigned tight clips -> admission.

Data logistics design 2026-12-24: acquisition (yodasprep harvest) persists
windowed candidates; this module is the consumption-time half. Realignment
and admission are parameter-tunable operations over persisted artifacts —
re-tuning them never touches the network.

Chain per candidate row:

1. decode the windowed opus clip (caption span + padding, drift-covered)
2. realign the caption transcript inside the window with parakeet-ultra word
   timestamps (training.realign) — recovers the TRUE tight span, because
   youtube caption boundaries drift by seconds in both offset and duration
3. trim the window to the tight span and write the final training-form clip
4. write the shard manifest row; admission (training.admit) runs on the
   result as a separate invocation — its lanes are the gate
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def decode_pcm(path, sr: int = 16000) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "-"],
        capture_output=True, timeout=120,
    )
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def write_opus(pcm: np.ndarray, sr: int, out_path, bitrate: str = "32k"):
    """Encode pcm float32 mono to opus at the training-form rate (24k)."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1",
         "-i", "-", "-ar", "24000", "-c:a", "libopus", "-b:a", bitrate, str(out_path)],
        input=pcm.astype(np.float32).tobytes(), capture_output=True, timeout=120,
    )
    return proc.returncode == 0 and Path(out_path).exists() and Path(out_path).stat().st_size > 0


def consume(candidates_dir, out_dir, coverage_min: float = 0.7,
            min_tight_sec: float = 3.0, max_tight_sec: float = 30.0,
            bitrate: str = "32k", verbose: bool = True) -> dict:
    """Realign every candidate and write the tight-clip shard.

    ``coverage_min`` — fraction of normalized transcript words that must be
    matched in the window reading; below it the content is absent or the
    caption wrong, and the candidate drops out here rather than costing
    admission lanes. ``min_tight_sec`` mirrors the lattice A2 floor — a tight
    span under it can never admit, so cutting it is waste."""
    from training.realign import realign_window, UltraEngine

    candidates_dir = Path(candidates_dir)
    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    rows_in = [json.loads(l) for l in open(candidates_dir / "candidates_manifest.jsonl")]

    stats = {"candidates": len(rows_in), "realigned": 0, "no_match": 0,
             "low_coverage": 0, "out_of_band": 0, "written": 0}
    manifest_rows = []
    # the consume checkpoint: rows for clips already written in a previous
    # invocation are reused so a resume costs no re-computation
    done_file = out_dir / ".consumed"
    done = set(done_file.read_text().split()) if done_file.exists() else set()

    with UltraEngine() as engine:
        engine.transcribe_words(np.zeros(16000, dtype=np.float32))  # warm the metal compile
        for i, row in enumerate(rows_in):
            clip_rel = row["path"]
            if clip_rel in done:
                continue
            pcm = decode_pcm(candidates_dir / clip_rel)
            if pcm.size == 0:
                stats["no_match"] += 1
                continue
            res = realign_window(pcm, row["transcript"], engine)
            if res is None:
                stats["no_match"] += 1
                continue
            if res.coverage < coverage_min:
                stats["low_coverage"] += 1
                continue
            tight = res.end - res.start
            if not (min_tight_sec <= tight <= max_tight_sec):
                stats["out_of_band"] += 1
                continue
            stats["realigned"] += 1
            s16 = int(res.start * 16000)
            e16 = int(res.end * 16000)
            out_clip = clips_dir / Path(clip_rel).name
            if not write_opus(pcm[s16:e16], 16000, out_clip, bitrate=bitrate):
                continue
            manifest_rows.append({
                "path": f"clips/{out_clip.name}",
                "duration": round(tight, 2),
                "transcript": row["transcript"],
                "yodas_video_id": row.get("yodas_video_id"),
                "realign_coverage": round(res.coverage, 3),
                "realign_start_in_window": round(res.start, 3),
                "realign_end_in_window": round(res.end, 3),
            })
            stats["written"] += 1
            with open(done_file, "a") as df:
                df.write(clip_rel + "\n")
            if verbose and stats["written"] % 20 == 0:
                print(f"consumed {i + 1}/{len(rows_in)}: {stats['written']} written", flush=True)

    with open(out_dir / "shard_manifest.jsonl", "w") as f:
        for r in manifest_rows:
            f.write(json.dumps(r) + "\n")
    return {"stats": stats, "manifest": str(out_dir / "shard_manifest.jsonl"),
            "rows": len(manifest_rows)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m training.consume")
    ap.add_argument("candidates_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage-min", type=float, default=0.7)
    args = ap.parse_args(argv)
    result = consume(args.candidates_dir, args.out, coverage_min=args.coverage_min)
    print(json.dumps(result["stats"], indent=2))
    print(f"shard manifest: {result['manifest']} ({result['rows']} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
