"""Config-derived size check for flow_lm student configs.

Standard pre-push sizing check (docs/research/2026-12-22-width-reduction-tokenizer-design.md):
build a FlowLMModel from a real fork config with NO weights loaded, count
parameters from the instantiated modules, and compute packed-int4 bytes.
Nothing here touches eval/ or writes scores; it is packaging arithmetic.

Packing model (docs/research/2026-12-22-decoder-probe-verification.md: packed
4-bit storage is mandatory; brotli on weights saves only 8-12%):
- 2-D weight matrices: symmetric per-output-row int4, values packed two per
  byte, one fp16 scale per row.
- named "sensitive" groups (default the text embedding table, per Kitten's
  int8-sensitive-set pattern): int8 with per-row fp16 scale.
- everything else (norms, biases, small vectors): fp32.

Usage:
    .venv/bin/python -m training.sizecheck \
        --config ~/.cache/tiny-tts/pocket-tts-fork/pocket_tts/config/spanish.yaml \
        --set flow_lm.transformer.d_model=256 --set flow_lm.transformer.num_heads=4 \
        --set flow_lm.lookup_table.dim=256 --budget-mb 3.0
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from training.quant import pack_row_int4_bytes as _packed_int4_bytes

DEFAULT_SENSITIVE_GROUPS = ("conditioner",)
BYTES_PER_MB = 1_000_000


@dataclass
class GroupSize:
    name: str
    params: int = 0
    packed_bytes: int = 0
    detail: str = ""


@dataclass
class SizeReport:
    config: str
    params: int
    packed_bytes: int
    packed_mb: float
    groups: list = field(default_factory=list)

    def fits(self, budget_mb: float) -> bool:
        return self.packed_mb <= budget_mb

    def to_dict(self) -> dict:
        return {
            "config": self.config,
            "params": self.params,
            "packed_bytes": self.packed_bytes,
            "packed_mb": round(self.packed_mb, 3),
            "groups": [
                {"name": g.name, "params": g.params,
                 "packed_bytes": g.packed_bytes, "detail": g.detail}
                for g in self.groups
            ],
        }


def resolve_fork(path: str | None = None) -> Path:
    from training import pocket as fork_glue

    return fork_glue.resolve_fork(path)


def load_flow_lm_config(fork: Path, config_path: str | Path,
                        sets: list[str] | None = None,
                        tokenizer_path: str | Path | None = None):
    """Load a fork Config and return (flow_lm pydantic config, full config)."""
    if str(fork) not in sys.path:
        sys.path.insert(0, str(fork))
    from pocket_tts.utils.config import load_config

    cfg = load_config(str(config_path))
    flow = cfg.flow_lm
    edits = {}
    for item in sets or []:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"--set expects K=V, got {item!r}")
        edits[key] = value
    if tokenizer_path is not None:
        edits["flow_lm.lookup_table.tokenizer_path"] = str(tokenizer_path)
    for dotted, value in edits.items():
        _apply_dotted(flow, dotted.removeprefix("flow_lm."), value)
    return flow, cfg


def _apply_dotted(model, dotted: str, value: str) -> None:
    parts = dotted.split(".")
    target = model
    for part in parts[:-1]:
        target = getattr(target, part)
    field_name = parts[-1]
    current = getattr(target, field_name)
    if isinstance(current, bool):
        converted: object = value.lower() in ("1", "true", "yes")
    elif isinstance(current, int):
        converted = int(value)
    elif isinstance(current, float):
        converted = float(value)
    else:
        converted = value
    setattr(target, field_name, converted)


def build_flow_lm(flow_config, latent_dim: int, insert_bos_before_voice: bool):
    """Instantiate FlowLMModel with fresh (random) weights — no checkpoint."""
    from pocket_tts.models.flow_lm import FlowLMModel

    return FlowLMModel.from_pydantic_config(
        flow_config, latent_dim=latent_dim,
        insert_bos_before_voice=insert_bos_before_voice,
    )


def pack_row_int4_bytes(rows: int, cols: int) -> int:
    """Symmetric per-row int4: packed values + one fp16 scale per row.

    Delegates to the canonical implementation in training.quant so the byte
    formula and the packer cannot diverge.
    """
    return _packed_int4_bytes(rows, cols)


def pack_row_int8_bytes(rows: int, cols: int) -> int:
    return rows * cols + 2 * rows


def analyze(model, sensitive_groups=DEFAULT_SENSITIVE_GROUPS,
            config_label: str = "") -> SizeReport:
    groups: dict[str, GroupSize] = {}
    total_params = 0
    total_bytes = 0
    for name, param in model.named_parameters():
        group = name.split(".")[0]
        n = param.numel()
        total_params += n
        entry = groups.setdefault(group, GroupSize(name=group))
        entry.params += n
        if param.dim() == 2 and any(group == g or name.startswith(g)
                                    for g in sensitive_groups):
            entry.packed_bytes += pack_row_int8_bytes(*param.shape)
            entry.detail = "int8 rows"
        elif param.dim() == 2:
            entry.packed_bytes += pack_row_int4_bytes(*param.shape)
            entry.detail = "int4 packed rows"
        else:
            entry.packed_bytes += 4 * n
            entry.detail = "fp32 vectors"
    total_bytes = sum(g.packed_bytes for g in groups.values())
    return SizeReport(
        config=config_label,
        params=total_params,
        packed_bytes=total_bytes,
        packed_mb=total_bytes / BYTES_PER_MB,
        groups=sorted(groups.values(), key=lambda g: -g.params),
    )


def size_config(config_path, fork: Path | None = None, sets: list[str] | None = None,
                tokenizer_path: str | Path | None = None) -> SizeReport:
    fork = fork or resolve_fork()
    flow, cfg = load_flow_lm_config(fork, config_path, sets=sets,
                                    tokenizer_path=tokenizer_path)
    model = build_flow_lm(flow, latent_dim=cfg.mimi.inner_dim,
                          insert_bos_before_voice=flow.insert_bos_before_voice)
    return analyze(model, config_label=str(config_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="fork yaml config path")
    parser.add_argument("--fork", default=None, help="fork checkout (default: cache)")
    parser.add_argument("--set", action="append", default=[], metavar="K=V",
                        help="dotted override applied to flow_lm config")
    parser.add_argument("--tokenizer", default=None,
                        help="local tokenizer.json (avoids hf:// download)")
    parser.add_argument("--budget-mb", type=float, default=None)
    args = parser.parse_args(argv)

    report = size_config(args.config, fork=Path(args.fork) if args.fork else None,
                         sets=args.set, tokenizer_path=args.tokenizer)
    print(json.dumps(report.to_dict(), indent=2))
    if args.budget_mb is not None:
        ok = report.fits(args.budget_mb)
        print(f"budget {args.budget_mb} MB: {'FIT' if ok else 'OVER'} "
              f"({report.packed_mb:.2f} MB packed)")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
