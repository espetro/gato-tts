"""Compare two tensor dumps (stock vs ort-web) node by node.

usage: compare_dumps.py <stock_dir> <web_dir> [--top N] [--thresh X]

For every tensor in graph order computes rel-L2 (float) or mismatch fraction
(int/bool). A tensor is "diverged" when rel > thresh (float, with a max-abs
sanity bound) or any element differs (int/bool). Then finds "root"
divergences: diverged tensors whose producer-node inputs all matched — those
implicate the op itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
DUMP_MODEL = ROOT / "runtime" / "artifacts" / "kitten_int8_dump.onnx"

NP_DT = {"float32": "<f4", "float64": "<f8", "float16": "<f2", "int32": "<i4", "int64": "<i8", "bool": "|u1"}


def load(d: Path):
    man = json.loads((d / "manifest.json").read_text())
    out = {}
    for name, m in man.items():
        a = np.fromfile(d / "tensors" / m["file"], dtype=NP_DT[m["dtype"]])
        out[name] = a.reshape(m["shape"])
    return out, man


def main() -> None:
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 40
    thresh = float(sys.argv[sys.argv.index("--thresh") + 1]) if "--thresh" in sys.argv else 1e-4

    A, _ = load(a_dir)
    B, _ = load(b_dir)

    model_path = Path(sys.argv[sys.argv.index("--model") + 1]) if "--model" in sys.argv else DUMP_MODEL
    model = onnx.load(model_path)
    order = []
    producer = {}  # tensor name -> node
    for n in model.graph.node:
        for o in n.output:
            if o:
                producer[o] = n
        for o in n.output:
            if o and o in A and o in B and o not in order:
                order.append(o)
    for name in A:
        if name not in order and name in B:
            order.append(name)

    stats = {}   # name -> (diverged, rel, maxabs, neq_frac, size)
    for name in order:
        a, b = A[name], B[name]
        if a.size != b.size:
            stats[name] = (True, None, None, None, (a.shape, b.shape))
            continue
        a, b = a.reshape(-1), b.reshape(-1)
        if a.dtype.kind == "f":
            af, bf = a.astype(np.float64), b.astype(np.float64)
            d = bf - af
            rel = float(np.linalg.norm(d) / max(np.linalg.norm(af), 1e-30))
            mx = float(np.abs(d).max()) if d.size else 0.0
            div = rel > thresh or mx > 0.5
            stats[name] = (div, rel, mx, None, int(a.size))
        else:
            neq = int(np.count_nonzero(a != b))
            stats[name] = (neq > 0, None, None, neq / max(a.size, 1), int(a.size))

    bad = [n for n in order if stats[n][0]]
    print(f"total tensors {len(order)}, diverged {len(bad)} (thresh rel>{thresh})")

    print("\n-- first 60 diverged tensors in node order --")
    for name in bad[:60]:
        div, rel, mx, neqf, size = stats[name]
        print(f"{name[:80]:80s} rel={rel if rel is None else f'{rel:.3e}'} "
              f"maxabs={mx if mx is None else f'{mx:.3e}'} neq={neqf} n={size}")

    # root divergences: diverged tensor whose node inputs are all graph inputs,
    # initializers, or non-diverged tensors
    init_names = {i.name for i in model.graph.initializer}
    in_names = {i.name for i in model.graph.input}
    roots = []
    for name in bad:
        n = producer.get(name)
        if n is None:
            continue
        inputs = [i for i in n.input if i]
        blocking = [i for i in inputs if i not in init_names and i not in in_names
                    and i in stats and stats[i][0]]
        unexplained = [i for i in inputs if i not in init_names and i not in in_names
                       and i not in stats]
        if not blocking:
            roots.append((name, n.op_type, n.name, unexplained))
    print(f"\n-- root divergences (inputs all matched or constants): {len(roots)} --")
    for name, op, nn, unx in roots[:80]:
        div, rel, mx, neqf, size = stats[name]
        rs = f"{rel:.3e}" if rel is not None else f"neq={neqf}"
        print(f"{op:20s} {nn[:50]:50s} -> {name[:60]:60s} {rs} unexplained_inputs={unx}")

    # divergence profile over node order deciles
    idx = {name: i for i, name in enumerate(order)}
    n = len(order)
    print("\n-- diverged count by node-order decile --")
    for k in range(10):
        lo, hi = k * n // 10, (k + 1) * n // 10
        c = sum(1 for nm in bad if lo <= idx[nm] < hi)
        tot = sum(1 for nm in order[lo:hi])
        print(f"decile {k}: {c}/{tot}")


if __name__ == "__main__":
    main()
