"""Build an instrumented copy of the int8 kitten graph for runtime-vs-runtime
bisection.

- Replaces the single RandomNormalLike node with ConstantOfShape(0.0) so both
  runtimes see bit-identical inputs (the vocoder noise is the only stochastic
  op; zero noise keeps every downstream op deterministic and identical).
- Adds every node output as a graph output so a session can dump all
  intermediates. Types/shapes come from onnx.shape_inference.

usage: dump_model.py <in.onnx> <out.onnx>
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import helper, shape_inference


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    model = onnx.load(src)
    g = model.graph

    # Patch RandomNormalLike(X) -> Sub(X, X): zeros with identical shape/dtype.
    patched = []
    for n in g.node:
        if n.op_type == "RandomNormalLike":
            assert len(n.output) == 1 and len(n.input) == 1
            patched.append(
                helper.make_node(
                    "Sub",
                    inputs=[n.input[0], n.input[0]],
                    outputs=n.output,
                    name=n.name + "_zeros",
                )
            )
        else:
            patched.append(n)
    del g.node[:]
    g.node.extend(patched)

    # Shape inference for output types
    inferred = shape_inference.infer_shapes(model)
    vi = {v.name: v for v in inferred.graph.value_info}

    existing = {o.name for o in g.output}
    added = skipped = 0
    seen = set()
    for n in g.node:
        for o in n.output:
            if not o or o in existing or o in seen:
                continue
            seen.add(o)
            v = vi.get(o)
            if v is None or not v.type.HasField("tensor_type") or not v.type.tensor_type.elem_type:
                skipped += 1
                continue
            g.output.append(v)
            added += 1
    onnx.save(model, dst)
    print(f"outputs added={added} skipped={skipped} total={len(g.output)} -> {dst}")


if __name__ == "__main__":
    main()
