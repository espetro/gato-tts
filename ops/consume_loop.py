#!/usr/bin/env python3
"""Consume driver resilient to the transcribe.cpp Metal decay: runs
training.consume in process segments of --batch candidates each, with a
stall watchdog. Confirmed failure mode (2026-12-25, twice on es-0000, once
on fr-0000): after extended operation the ggml-metal decode spins at 100%
CPU forever; python-level engine recycling does not help, but a fresh
process transcribes the same candidate in seconds. Checkpointing makes
process restarts free, so segmentation sidesteps the mechanism entirely.

Usage: .venv/bin/python ops/consume_loop.py <candidates_dir> --out <dir>
           [--batch 400] [--stall-timeout 300]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

VENV_PY = "/Users/josocjoq/Documents/prjcts/_own/tiny-tts/.venv/bin/python"
REPO = "/Users/josocjoq/Documents/prjcts/_own/tiny-tts"


def count_lines(p: Path) -> int:
    return sum(1 for _ in open(p)) if p.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--stall-timeout", type=float, default=300,
                    help="seconds without .consumed growth before killing the segment")
    args = ap.parse_args()

    cdir = Path(args.candidates_dir)
    out = Path(args.out)
    total = count_lines(cdir / "candidates_manifest.jsonl")
    done_file = out / ".consumed"
    seg = 0
    zero_segs = 0
    while count_lines(done_file) < total:
        seg += 1
        before = count_lines(done_file)
        print(f"[seg {seg}] starting at {before}/{total}", flush=True)
        proc = subprocess.Popen(
            [VENV_PY, "-m", "training.consume", str(cdir), "--out", str(out),
             "--max-candidates", str(args.batch)],
            cwd=REPO)
        last_progress = time.time()
        last_count = before
        while proc.poll() is None:
            time.sleep(15)
            n = count_lines(done_file)
            if n != last_count:
                last_count = n
                last_progress = time.time()
            elif time.time() - last_progress > args.stall_timeout:
                print(f"[seg {seg}] STALLED at {n}/{total}; killing for recycle", flush=True)
                proc.kill()
                break
        proc.wait()
        after = count_lines(done_file)
        print(f"[seg {seg}] exited; {after}/{total} consumed", flush=True)
        zero_segs = zero_segs + 1 if after == before else 0
        if zero_segs >= 2 and after < total:
            # consecutive zero-progress segments mean the stall is not the
            # failure mode — bail out loudly instead of spinning forever
            print("zero progress across consecutive segments; aborting driver", flush=True)
            return 1
    print(f"consume complete: {count_lines(done_file)}/{total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
