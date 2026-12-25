#!/usr/bin/env python3
"""Distill a narrow student of a released Pocket TTS model on this Mac.

Usage (as a coordinate job, slot mps:gpu):
    .venv/bin/python ops/distill_mps.py es --shape w512 --steps 10000

Needs the split manifests from ops/split_manifest.py. Re-running with the same
run name resumes from the newest checkpoint.
"""
import argparse
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FORK = Path("/Volumes/Sandisk/agents/cache/tiny-tts/pocket-tts-fork")
RUNS = Path("/Volumes/KeVagiBe/agents/cache/tiny-tts/runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["es", "fr", "de"])
    ap.add_argument("--shape", default="w512")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="directory with split_train.jsonl; default the scale-up run's")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--student-text", default=None, help="e.g. ipa-es, see training/ipa.py")
    ap.add_argument("--stop-step", type=int, default=None)
    ap.add_argument("--restart-gb", type=float, default=12.0,
                    help="restart from a checkpoint when the Metal driver holds this much")
    args = ap.parse_args()

    data = args.data_dir or RUNS / f"{args.lang}-mps-scaleup-v1"
    run = RUNS / (args.run_name or f"{args.lang}-distill-{args.shape}-v1")
    run.mkdir(parents=True, exist_ok=True)
    for f in (REPO / "training").glob("*.py"):  # the fork owns the package at runtime
        dst = FORK / "training" / f.name
        if f.name in ("ipa.py", "resumable.py") or dst.exists() and dst.read_bytes() != f.read_bytes():
            shutil.copy2(f, dst)
    python = str(REPO / ".venv/bin/python")
    os.chdir(FORK)
    os.execv(python, [
        python, "-m", "training.pilot", "--device", "mps", "--dtype", "fp32",
        "--model-backend", "pocket", "--fork-path", str(FORK),
        "--train-preset", f"{args.lang}-distill", "--student-shape", args.shape,
        "--manifest", str(data / "split_train.jsonl"),
        "--valid-manifest", str(data / "split_valid_latents.jsonl"),
        "--sample-sentences-file", str(REPO / "configs" / f"{args.lang}-sample-sentences.txt"),
        "--steps", str(args.steps), "--batch-size", str(args.batch_size),
        "--ckpt-every", str(args.ckpt_every), "--keep", "8",
        "--mps-restart-gb", str(args.restart_gb),
        "--artifact-dir", str(run),
        *(["--student-text", args.student_text] if args.student_text else []),
        *(["--stop-step", str(args.stop_step)] if args.stop_step else []),
    ])


if __name__ == "__main__":
    main()
