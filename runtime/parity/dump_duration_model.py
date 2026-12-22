"""Build a minimally-instrumented kitten graph: original model plus a handful
of extra graph outputs along the duration-prediction path, so ORT 'all'
optimizations still apply upstream (unlike dump_model.py which pins every
node). Used to read the pre-Round duration logits under each runtime/opt level.

usage: dump_duration_model.py <in.onnx> <out.onnx>
"""

from __future__ import annotations

import sys

import onnx
from onnx import shape_inference

# tensor names on the duration path (int8 graph naming; int4 uses letter names,
# so for int4 pass names via a side file if needed)
WATCH = [
    "/duration_proj/linear_layer/Add_output_0",
    "/Sigmoid_output_0",
    "/ReduceSum_output_0",
    "/Div_2_output_0",
    "/Gather_3_output_0",
    "/Round_output_0",
]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    model = onnx.load(src)
    g = model.graph
    watch = WATCH
    if len(sys.argv) > 3:
        watch = [w for w in sys.argv[3].split(",") if w]
    inferred = shape_inference.infer_shapes(model)
    vi = {v.name: v for v in inferred.graph.value_info}
    existing = {o.name for o in g.output}
    added = 0
    for name in watch:
        if name in existing:
            continue
        v = vi.get(name)
        if v is None:
            print("no value_info for", name)
            continue
        g.output.append(v)
        added += 1
    onnx.save(model, dst)
    print(f"added {added} outputs -> {dst}")


if __name__ == "__main__":
    main()
