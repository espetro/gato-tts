#!/usr/bin/env python3
"""Export a training checkpoint (.pt) to the pocket-tts inference safetensors
format — the artifact ttseval's pocket adapter consumes. Enables checkpoint
selection: export several step checkpoints, eval each, pick the best.

Usage: .venv/bin/python ops/export_ckpt.py <ckpt.pt> --out <model.safetensors> [--lang es]

Runs with cwd anywhere; the fork is resolved like the pilot does. CPU-only
operation (state_dict shuffling), safe to run while training occupies the GPU.
"""
import argparse
import sys
from pathlib import Path

# The fork must win the `training` package name — the overlay copies of this
# project's modules live inside it (same shadowing rule as the pilot).
FORK_DEFAULT = "/Volumes/Sandisk/agents/cache/tiny-tts/pocket-tts-fork"
fork_hint = Path(__import__("os").environ.get("TINY_TTS_FORK", FORK_DEFAULT))
sys.path.insert(0, str(fork_hint))

import torch  # noqa: E402

from training import pocket as glue  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="es")
    ap.add_argument("--shape", choices=sorted(glue.STUDENT_SHAPES),
                    help="student shape, for a checkpoint of an ops/distill_mps.py run")
    ap.add_argument("--student-text", help="the run's --student-text, e.g. ipa-es")
    ap.add_argument("--fork", default=str(glue.resolve_fork(None)))
    args = ap.parse_args()

    import os
    os.chdir(args.fork)  # model_config paths are relative; training resolves them the same way
    modules = glue.load_fork_modules(Path(args.fork))
    # TrainArgs only shape the model architecture here; hyperparams are irrelevant.
    common = dict(manifest="unused", sample_sentences=[], run_dir="/tmp/export-ckpt",
                  steps=1, batch_size=1, grad_accum_steps=1)
    if args.shape:
        train_args = glue.build_lang_distill_args(
            args.lang, args.shape, modules, args.fork, **common)
    else:
        train_args = glue.build_lang_finetune_args(args.lang, modules, **common)
    model, mimi, _config = modules.builders.build_models(train_args)
    glue.ensure_mimi_encoder(mimi)

    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = payload["model"] if "model" in payload else payload
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"warning: {len(unexpected)} unexpected keys", file=sys.stderr)
    if len(missing) > 5:
        print(f"warning: {len(missing)} missing keys", file=sys.stderr)

    ema = None
    if payload.get("ema"):
        from training.checkpointing import EMA  # fork's module, post-sys.path
        ema = EMA(model, decay=0.999)
        ema.load_state_dict(payload["ema"])

    from training.checkpointing import export_pocket_safetensors
    export_pocket_safetensors(Path(args.out), model.flow_lm, mimi, ema)
    if args.shape:  # the eval adapter rebuilds the architecture from this
        glue.write_overrides(args.out, glue.student_overrides(args.shape), args.student_text)
    print(f"exported {args.ckpt} (step {payload.get('step', '?')}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
