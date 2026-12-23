#!/usr/bin/env python3
"""Conditioning probe: does the training loss depend on the text tokens?

The permutation-loss delta is the shift-left gate for the conditioning-
destruction failure class (docs/research/2026-12-23-es-conditioning-incident.md):
fine-tuning can silently destroy text conditioning while loss descends
healthily, and neither overfit-one-batch nor ear-check samples detect it at
construction time. This probe measures loss on real shard batches with correct
text vs batch-permuted wrong text (fixed noise, eval mode, training
configuration). A healthy model shows a large positive delta (stock es:
+0.186 absolute, +51%); a text-ignoring model collapses toward zero
(es v3 trained: +0.009).

Usage (from the shard directory, fork venv):
    PYTHONPATH=<fork> python ops/probe_conditioning.py \
        --shard <shard-dir> --latent-manifest <latents.jsonl> \
        [--weights <model.safetensors>] [--lang es] [--batches 6]

Without --weights the probe measures the stock starting point (reference).
Exit code 1 when the delta ratio falls below --min-ratio of the stock
reference measured in the same invocation — the gate shape.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="shard dir (cwd for clip resolution)")
    ap.add_argument("--latent-manifest", required=True)
    ap.add_argument("--weights", default=None, help="trained export; absent = stock reference")
    ap.add_argument("--lang", default="es")
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--fork", default="/tmp/mps-fork")
    ap.add_argument("--min-ratio", type=float, default=0.5,
                    help="fail when trained delta < ratio x stock delta")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.fork)
    import torch
    from safetensors.torch import load_file

    import training.pocket as glue
    from training.dtypesel import select_dtype

    fork = glue.resolve_fork(args.fork)
    modules = glue.load_fork_modules(fork)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_args = glue.build_lang_finetune_args(
        args.lang, modules, args.latent_manifest,
        sample_sentences=["x"], run_dir="/tmp/probe-conditioning-run",
        steps=10, batch_size=8, grad_accum_steps=1, seed=0,
    )
    mc = getattr(train_args, "model_config")
    if not Path(str(mc)).is_absolute():
        train_args.model_config = str(Path(fork) / str(mc))
    dtype_choice = select_dtype(device.type, None)
    backend = glue.PocketBackend.create(modules, train_args, device, dtype_choice)

    import os
    os.chdir(args.shard)
    backend.reset_loader(modules, args.latent_manifest)

    def batch_loss(model, batch, permute):
        latents, mask, vpl, nf = backend.modules_encode(batch)
        tt = list(batch.text_tokens)
        if permute:
            tt = tt[1:] + tt[:1]
        torch.manual_seed(0)
        with torch.no_grad():
            loss, _ = model(latents, mask, tt, vpl, update_stats=False,
                            num_voice_prompt_frames=nf)
        return float(loss)

    def measure(model):
        model.eval()
        rows = []
        for _ in range(args.batches):
            batch = next(backend.loader_iter)
            rows.append((batch_loss(model, batch, False), batch_loss(model, batch, True)))
        c = sum(r[0] for r in rows) / len(rows)
        p = sum(r[1] for r in rows) / len(rows)
        return c, p, p - c

    if args.weights is None:
        c, p, d = measure(backend.model)
        print(f"stock reference: correct {c:.4f} permuted {p:.4f} delta {d:+.4f}")
        return 0

    # stock reference first, then the trained artifact in the same process
    sc, sp, stock_delta = measure(backend.model)
    w = load_file(args.weights)
    flow_state = {k.removeprefix("flow_lm."): v for k, v in w.items() if k.startswith("flow_lm.")}
    missing, unexpected = backend.model.flow_lm.load_state_dict(flow_state, strict=False)
    if unexpected:
        print(f"WARN: {len(unexpected)} unexpected keys in trained weights")
    backend.reset_loader(modules, args.latent_manifest)
    tc, tp, trained_delta = measure(backend.model)

    ratio = trained_delta / stock_delta if stock_delta > 0 else 0.0
    ok = ratio >= args.min_ratio
    if args.json:
        import json
        print(json.dumps({
            "stock": {"correct": sc, "permuted": sp, "delta": stock_delta},
            "trained": {"correct": tc, "permuted": tp, "delta": trained_delta},
            "ratio": ratio, "ok": ok,
        }))
    else:
        print(f"stock   reference: correct {sc:.4f} permuted {sp:.4f} delta {stock_delta:+.4f}")
        print(f"trained artifact : correct {tc:.4f} permuted {tp:.4f} delta {trained_delta:+.4f}")
        print(f"delta ratio {ratio:.2f} (min {args.min_ratio}) — {'PASS' if ok else 'FAIL: conditioning destruction signature'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
