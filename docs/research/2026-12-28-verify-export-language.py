#!/usr/bin/env python3
"""Reproduce the export language-correctness check cited in
2026-12-28-agent-architecture-precision-research.md.

    python docs/research/2026-12-28-verify-export-language.py

Each Pico export writes fine-tuned weights into Kitten's released int4 ONNX
graph, so a correct export must carry its own language's weights rather than
another language's. This script dequantizes every INT4 tensor blockwise with
the exporter's own `spread` scale expansion and compares the flattened
tensors the two graphs share, then aggregates each distance metric with a
median over tensors.

The finding that matters is the direction, and it is stable across metrics:
an export sits roughly an order of magnitude closer to its own language's
stock graph than to another language's. The exact scalar depends on the
metric and the reference graphs, which is why the report quotes the method
and the direction rather than one scalar pair. Run this to get the numbers
for a given pair of graphs instead of copying a figure out of the report.

Inputs are the exports in /tmp/pico_6c_exports and the stock int4 graphs in
the Kitten cache on the volume. Those paths are machine-local; point STOCK
and EXPORT_DIR at your own copies to reproduce elsewhere.
"""
from __future__ import annotations

import sys
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import numpy_helper

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "pico"))
from export import spread  # noqa: E402

EXPORT_DIR = Path("/tmp/pico_6c_exports")
STOCK = {
    "es": Path("/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten/pico/kitten_tts_2_pico_es_int4.onnx"),
    "de": Path("/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten/pico/kitten_tts_2_pico_de_int4.onnx"),
    "fr": Path("/Volumes/KeVagiBe/agents/cache/tiny-tts/kitten/pico/kitten_tts_2_pico_fr_int4.onnx"),
}


def dequantized(path: Path) -> dict[str, np.ndarray]:
    """Every INT4 tensor, dequantized with the exporter's own blockwise spread."""
    model = onnx.load(str(path))
    init = {t.name: t for t in model.graph.initializer}
    out = {}
    for node in model.graph.node:
        if node.op_type != "DequantizeLinear" or node.input[0] not in init:
            continue
        t = init[node.input[0]]
        if t.data_type != onnx.TensorProto.INT4:
            continue
        raw = numpy_helper.to_array(t).astype(np.float32)
        scale = None
        for inp in node.input[1:]:
            if inp in init:
                scale = numpy_helper.to_array(init[inp]).astype(np.float32)
                break
        if scale is None:
            continue
        out[node.output[0]] = (raw * spread(scale, raw.shape)).reshape(-1)
    return out


def distances(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Three per-tensor distances. The third is the exporter's own pairing cost."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    median_over_maxabs = float(np.median(np.abs(a - b)) / max(np.abs(b).max(), 1e-12))
    rms_relative = float(
        np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b**2)), 1e-12)
    )
    pairing_cost = float(
        np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-9)
    )
    return median_over_maxabs, rms_relative, pairing_cost


def main() -> int:
    # A missing KEY in the input set is the same failure as a missing file or
    # an empty comparison, and it has to be loud for the same reason. The
    # loop iterates the STOCK keys, so a language removed from that dict
    # would drop out of the report without a word: a run that printed four
    # lines and never mentioned fr would return 0 looking like a full run.
    # Compare the exports on disk against the languages this script is meant
    # to cover before any comparison happens.
    present = {
        m.group(1)
        for p in EXPORT_DIR.glob("export_*_allint4.onnx")
        if (m := re.match(r"export_([a-z]{2,3})_allint4\.onnx", p.name))
    }
    missing_stock = sorted(present - set(STOCK))
    if missing_stock:
        raise SystemExit(
            f"exports exist for {', '.join(missing_stock)} but STOCK has no stock "
            f"graph for them; add the language to STOCK so it is compared rather "
            f"than silently dropped"
        )
    missing_exports = sorted(set(STOCK) - present)
    if missing_exports:
        # Name the language AND the file, so a reader sees both which
        # language dropped out and where the file was expected to be.
        lang = missing_exports[0]
        expected = EXPORT_DIR / f"export_{lang}_allint4.onnx"
        raise SystemExit(
            f"missing export for {lang}: {expected}; also missing for "
            f"{', '.join(missing_exports[1:]) or 'none other'}. The check would "
            f"report on fewer languages than it claims."
        )

    for lang in STOCK:
        exp_path = EXPORT_DIR / f"export_{lang}_allint4.onnx"
        # A missing export shrinks the language coverage of the check. It is
        # loud for the same reason a missing stock graph is loud: a partial
        # run reads exactly like a complete one that found nothing.
        if not exp_path.exists():
            raise SystemExit(f"missing export for {lang}: {exp_path}")
        own = dequantized(exp_path)
        if not own:
            raise SystemExit(
                f"no INT4 tensors found in {exp_path}; the export may be all INT8 or "
                f"not the graph this check expects"
            )
        for other_lang, other_path in STOCK.items():
            # A missing reference graph is an error, not a language to skip.
            # An earlier version of this check skipped absent stock graphs,
            # which is how a directory that held only ca/gl/pl produced no
            # es/de/fr comparisons and no warning, and figures from a
            # different language pair were then trusted in its place.
            if not other_path.exists():
                raise SystemExit(
                    f"missing stock graph for {other_lang}: {other_path}; "
                    f"point STOCK at the Kitten stock int4 graphs before running"
                )
            other = dequantized(other_path)
            common = sorted(set(own) & set(other))
            # An empty comparison is not a null result, it is no result.
            # Raising here puts a name on the failure instead of letting a
            # quiet pass look like a measured zero.
            if not common:
                raise SystemExit(
                    f"export_{lang} and stock_{other_lang} share no dequantized "
                    f"tensors; these graphs are not comparable"
                )
            per = [[], [], []]
            for name in common:
                for i, m in enumerate(distances(own[name], other[name])):
                    per[i].append(m)
            agg = [float(np.median(v)) for v in per]
            tag = "own " if other_lang == lang else "cross"
            print(
                f"{tag} export_{lang} vs stock_{other_lang} ({len(common)} tensors): "
                f"median-over-maxabs {agg[0]:.4f}  RMS-relative {agg[1]:.4f}  "
                f"pairing-cost {agg[2]:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
