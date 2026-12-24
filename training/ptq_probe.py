"""Fake-quant roundtrip PTQ probe: measure the int4 tax on a real checkpoint.

The measurement design: quantize->dequantize selected weights in place (the
canonical int4 grid from training.quant), write a safetensors that any
standard inference path can load, and eval through eval/ttseval. The WER
delta against the fp32 baseline is the int4 PTQ tax — the gate that decides
whether the whole QAT branch closes (docs/backlog.md item 6b).

The scope vocabulary mirrors the QAT spike's keep-list scopes
(training/qat_spike.py) but is expressed over the REAL checkpoint's tensor
names, because the checkpoint has two big weight groups the synthetic spike
never had:

  - `flow_lm.transformer.layers.*` — the 6-layer d1024 FlowLM backbone
    (~75.5M params, the dominant share of a shipping artifact);
  - `flow_lm.flow_net.*` — the SimpleMLPAdaLN flow head (~10M params), where
    the spike measured that the adaLN modulation path is the sensitive one.

A scope sweep over these groups is the PTQ analogue of the spike's scope
sweep, and it is what tells us whether the tax is a property of int4 or of
one particular module group.

Scopes (the quantized set; everything else stays fp32):

  transformer-body  the FlowLM backbone only (attention + FFN weights).
  flow-net-body     the flow head with the spike's winning keep-list:
                    MLP bodies and cond_embed quantized; input projection,
                    final output head and the adaLN modulation path fp32.
  flow-net-all      the flow head with nothing protected (the adaLN path
                    quantized too) — the scope the spike showed costs ~58%
                    more held-out loss.
  both              transformer-body plus flow-net-body.
  all-linear        every 2-D weight except the text embedding, the
                    conditioner embedding and the out_eos head (the most
                    aggressive sweep the checkpoint allows).

The keep-list discipline in every scope is the same: biases, norm weights,
embeddings, the Mimi codec and the flow_lm conditioner stay fp32, so the
measurement isolates the body quantization tax.

Usage:
    .venv/bin/python -m training.ptq_probe CHECKPOINT --out OUT --scope both
    .venv/bin/python -m training.ptq_probe CHECKPOINT --out OUT --scope all-linear
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from training.quant import pack_row_int4_bytes, quantize_dequantize, relative_error

SCOPES = (
    "transformer-body",
    "flow-net-body",
    "flow-net-all",
    "both",
    "all-linear",
)

# Never quantized in any scope: the text embedding (the "sensitive" group the
# size budget keeps at int8), the flow_lm conditioner embedding, the out_eos
# head and anything that is not a 2-D weight.
_ALWAYS_FP32 = (
    "flow_lm.conditioner.embed.weight",
    "flow_lm.out_eos.weight",
)

_TRANSFORMER_PREFIX = "flow_lm.transformer.layers."
_FLOW_NET_PREFIX = "flow_lm.flow_net."

# The flow head's protected front-ends, by the QAT spike's keep-list.
_FLOW_NET_PROTECTED = (
    "flow_lm.flow_net.input_proj.",
    "flow_lm.flow_net.final_layer.linear.",
    "flow_lm.flow_net.final_layer.adaLN_modulation.",
)
_FLOW_NET_ADALN = "adaLN_modulation."


def _is_flow_net(name: str) -> bool:
    return name.startswith(_FLOW_NET_PREFIX)


def _is_transformer(name: str) -> bool:
    return name.startswith(_TRANSFORMER_PREFIX)


def quantize_target(name: str, shape: tuple[int, ...], scope: str) -> bool:
    """Whether this tensor is quantized under `scope`.

    Kept as a pure function of (name, shape, scope) so it is directly
    testable: the scope map is the keep-list, and a keep-list that cannot be
    asserted is a keep-list that cannot be trusted.
    """
    if len(shape) != 2:
        return False
    if name in _ALWAYS_FP32:
        return False
    if scope == "transformer-body":
        return _is_transformer(name)
    if scope == "flow-net-body":
        if not _is_flow_net(name):
            return False
        if any(name.startswith(p) for p in _FLOW_NET_PROTECTED):
            return False
        return _FLOW_NET_ADALN not in name
    if scope == "flow-net-all":
        return _is_flow_net(name)
    if scope == "both":
        if _is_transformer(name):
            return True
        return quantize_target(name, shape, "flow-net-body")
    if scope == "all-linear":
        return True
    raise ValueError(f"unknown scope {scope!r}; implemented: {', '.join(SCOPES)}")


def probe(
    checkpoint: str,
    out_path: str,
    scope: str = "transformer-body",
    bits: int = 4,
) -> dict:
    """Write a fake-quantized copy of the checkpoint; return the report."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; implemented: {', '.join(SCOPES)}")
    tensors = load_file(checkpoint)
    out: dict[str, torch.Tensor] = {}
    report = {
        "checkpoint": checkpoint,
        "scope": scope,
        "bits": bits,
        "quantized_tensors": [],
        "skipped_2d": [],
        "n_params_quantized": 0,
        "packed_bytes_quantized": 0,
        "fp32_bytes_quantized": 0,
    }
    total_q = 0
    packed_bytes = 0
    fp32_bytes = 0
    for name, tensor in tensors.items():
        if quantize_target(name, tuple(tensor.shape), scope):
            err = relative_error(tensor, bits=bits)
            out[name] = quantize_dequantize(tensor, bits=bits)
            rows, cols = tensor.shape
            packed_bytes += pack_row_int4_bytes(rows, cols)
            fp32_bytes += rows * cols * 4
            report["quantized_tensors"].append(
                {"name": name, "shape": list(tensor.shape), "rel_err": round(err, 5)}
            )
            total_q += tensor.numel()
        else:
            if len(tensor.shape) == 2:
                report["skipped_2d"].append(name)
            out[name] = tensor
    report["n_params_quantized"] = total_q
    report["packed_bytes_quantized"] = packed_bytes
    report["fp32_bytes_quantized"] = fp32_bytes
    report["packed_vs_fp32_ratio"] = (
        round(packed_bytes / fp32_bytes, 5) if fp32_bytes else None
    )
    errs = sorted(t["rel_err"] for t in report["quantized_tensors"])
    report["rel_err_median"] = round(errs[len(errs) // 2], 5) if errs else None
    report["rel_err_max"] = round(errs[-1], 5) if errs else None
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, out_path)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m training.ptq_probe")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scope", default="transformer-body", choices=list(SCOPES))
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    rep = probe(args.checkpoint, args.out, scope=args.scope, bits=args.bits)
    text = json.dumps(rep, indent=2)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text)
    print(text[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
