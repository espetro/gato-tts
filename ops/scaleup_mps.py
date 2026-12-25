#!/usr/bin/env python3
"""Scale-up fine-tune runner (MPS): merge consumed tar manifests for one
language, build a validated RunConfig, exec the pilot.

Usage: .venv/bin/python ops/scaleup_mps.py <lang> [--dtype fp32] [--steps 10000]

Must be launched as a coordinate job from the tiny-tts repo root. The pilot
itself executes from the fork root (the fork owns the `training` package
name; tiny-tts modules overlay into it — see ops/kaggle/es_train/assemble.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.runconfig import RunConfig, InvariantTraining, BackendResources

KEV = Path("/Volumes/KeVagiBe/agents/cache/tiny-tts")
SAN = Path("/Volumes/Sandisk/agents/cache/tiny-tts")
FORK = SAN / "pocket-tts-fork"
VENV_PY = "/Users/josocjoq/Documents/prjcts/_own/tiny-tts/.venv/bin/python"
REPO = Path("/Users/josocjoq/Documents/prjcts/_own/tiny-tts")


def merge_manifests(lang: str, out: Path) -> int:
    rows = 0
    with open(out, "w") as fh:
        for shard in ("0000", "0001", "0002"):
            for base in (KEV, SAN):
                m = base / f"consume-{lang}{shard}-full" / "shard_manifest.jsonl"
                if m.exists():
                    fh.write(m.read_text())
                    rows += sum(1 for _ in open(m))
                    break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["es", "fr", "de"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    run_name = args.run_name or f"{args.lang}-mps-scaleup-v1"
    run_dir = KEV / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    merged = run_dir / "merged_manifest.jsonl"
    rows = merge_manifests(args.lang, merged)
    print(f"merged {rows} rows for {args.lang} -> {merged}", flush=True)
    if rows < 1000:
        print("too few rows — consumes incomplete?", file=sys.stderr)
        return 1

    sents = REPO / "configs" / f"{args.lang}-sample-sentences.txt"
    if not sents.exists():
        sents = REPO / "configs" / "es-sample-sentences.txt"

    cfg = RunConfig(
        name=run_name,
        invariant=InvariantTraining(
            preset=f"{args.lang}-finetune",
            steps=args.steps,
            seed=1234,
            lr=2e-05,
            manifest=str(merged),
            sample_sentences_file=str(sents),
            ckpt_every=500,
            keep_checkpoints=4,
            effective_batch=64,
        ),
        backends={
            "mps": BackendResources(
                device="mps",
                dtype=args.dtype,
                micro_batch=2,
                grad_accum_steps=32,
                max_seconds=28800,
                artifact_dir=str(run_dir),
            )
        },
    )
    # Sync the training-chain overlay into the fork: the fork owns the
    # `training` package name at runtime (cwd), and its copies go stale
    # silently — job 673 launched fp16 without the GradScaler because the
    # fork's dtypesel.py predated the scaler wiring. Copy every training/*.py
    # that already exists in the fork (the training-chain surface).
    import shutil
    synced = 0
    for f in (REPO / "training").glob("*.py"):
        dst = FORK / "training" / f.name
        if dst.exists() and dst.read_bytes() != f.read_bytes():
            shutil.copy2(f, dst)
            synced += 1
    print(f"overlay sync: {synced} files updated in fork", flush=True)

    cfg.to_json(str(run_dir / "runconfig.json"))
    argv = cfg.to_pilot_argv("mps")
    print(f"invariant hash {cfg.invariant_hash()}; exec pilot in {FORK}", flush=True)

    os.chdir(FORK)
    os.execvp(VENV_PY, [VENV_PY, "-m", "training.pilot", *argv, "--fork-path", str(FORK)])


if __name__ == "__main__":
    raise SystemExit(main())
