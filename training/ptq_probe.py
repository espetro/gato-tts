"""Fake-quant roundtrip PTQ probe: measure the int4 tax on a real checkpoint.

The measurement design: quantize->dequantize the transformer body weights in
place (the canonical int4 grid from training.quant), write a safetensors that
any standard inference path can load, and eval through the harness. The WER
delta against the fp32 baseline is the int4 PTQ tax — the gate that decides
whether the whole QAT branch closes (docs/backlog.md item 6b).

Keep-list discipline per the QAT spike: only `flow_lm.transformer.layers` 2-D
weights are quantized (attention/MLP bodies); input projection, output head,
adaLN modulation, embeddings and all of mimi stay fp32. This isolates the
best-case tax; a broader sweep is the search variant's job.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from training.quant import quantize_dequantize, relative_error


def probe(checkpoint: str, out_path: str, scope_prefix: str = "flow_lm.transformer.layers",
          bits: int = 4) -> dict:
    tensors = load_file(checkpoint)
    out = {}
    report = {"checkpoint": checkpoint, "scope": scope_prefix, "bits": bits,
              "quantized_tensors": [], "skipped_2d": [], "n_params_quantized": 0}
    total_q = 0
    for name, tensor in tensors.items():
        if name.startswith(scope_prefix) and tensor.dim() == 2:
            err = relative_error(tensor, bits=bits)
            out[name] = quantize_dequantize(tensor, bits=bits)
            report["quantized_tensors"].append({"name": name, "shape": list(tensor.shape),
                                                "rel_err": round(err, 5)})
            total_q += tensor.numel()
        else:
            if tensor.dim() == 2 and not name.startswith(scope_prefix):
                report["skipped_2d"].append(name)
            out[name] = tensor
    report["n_params_quantized"] = total_q
    errs = sorted(t["rel_err"] for t in report["quantized_tensors"])
    report["rel_err_median"] = round(errs[len(errs) // 2], 5) if errs else None
    report["rel_err_max"] = round(errs[-1], 5) if errs else None
    save_file(out, out_path)
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m training.ptq_probe")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scope", default="flow_lm.transformer.layers")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    rep = probe(args.checkpoint, args.out, scope_prefix=args.scope, bits=args.bits)
    text = json.dumps(rep, indent=2)
    if args.report:
        Path(args.report).write_text(text)
    print(text[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
