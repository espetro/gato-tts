"""Run the instrumented kitten graph under stock onnxruntime and dump every
intermediate tensor, plus the fixed feeds, for comparison against ort-web.

usage: dump_stock.py <utt_id> [chunk_idx] [--opt disabled|all] [out_dir]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "runtime" / "artifacts"
PROBE = ROOT / "runtime" / "parity" / "out" / "probe.json"
DUMP_MODEL = ART / "kitten_int8_dump.onnx"
VOICE = ART / "voice_eleanor_en.fp32.tvp"
SR = 24000

DTYPE_BYTES = {
    np.dtype("<f4"): "float32",
    np.dtype("<f8"): "float64",
    np.dtype("<f2"): "float16",
    np.dtype("<i4"): "int32",
    np.dtype("<i8"): "int64",
    np.dtype("<u1"): "bool",
}


def load_voice(path: Path):
    b = path.read_bytes()
    magic = b[:4]
    assert magic in (b"TVP1", b"TVP2"), magic
    rows = int.from_bytes(b[4:6], "little")
    dim = int.from_bytes(b[6:8], "little")
    if magic == b"TVP1":
        data = np.frombuffer(b, dtype="<f2", offset=8, count=rows * dim).astype(np.float32)
    else:
        data = np.frombuffer(b, dtype="<f4", offset=8, count=rows * dim).astype(np.float32)
    return rows, dim, data.reshape(rows, dim)


def main() -> None:
    utt_id = sys.argv[1]
    chunk_idx = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0
    opt = sys.argv[sys.argv.index("--opt") + 1] if "--opt" in sys.argv else "disabled"
    model_path = Path(sys.argv[sys.argv.index("--model") + 1]) if "--model" in sys.argv else DUMP_MODEL
    out_dir = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else (
        ROOT / "runtime" / "parity" / "out" / f"dump-stock-{utt_id}-{chunk_idx}-{opt}"
    )

    probe = json.loads(PROBE.read_text())
    utt = next(u for u in probe if u["id"] == utt_id)
    tokens = utt["chunks"][chunk_idx]

    rows, dim, voice = load_voice(VOICE)
    row = min(len(tokens) - 1, rows - 1)
    style = voice[row]

    feeds = {
        "input_ids": np.array(tokens, dtype=np.int64).reshape(1, -1),
        "style": style.astype(np.float32).reshape(1, -1),
        "speed": np.array([1.0], dtype=np.float32),
    }

    so = ort.SessionOptions()
    so.graph_optimization_level = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[opt]
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

    res = sess.run(None, feeds)

    tdir = out_dir / "tensors"
    tdir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for idx, (name, arr) in enumerate(zip([o.name for o in sess.get_outputs()], res)):
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.bool_:
            key, raw = "bool", arr.astype(np.uint8).tobytes()
        else:
            key = DTYPE_BYTES.get(arr.dtype)
            if key is None:
                raise ValueError(f"unhandled dtype {arr.dtype} for {name}")
            raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        # index prefix: APFS is case-insensitive, so sanitized names can collide
        fname = f"{idx:05d}_" + re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".bin"
        (tdir / fname).write_bytes(raw)
        manifest[name] = {"file": fname, "dtype": key, "shape": list(arr.shape)}

    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    (out_dir / "feeds.json").write_text(json.dumps({
        "utt": utt_id, "chunk": chunk_idx, "tokens": tokens,
        "style_row": row, "style": style.astype(np.float32).tolist(), "speed": 1.0,
    }))
    print(f"{len(manifest)} tensors -> {out_dir}")


if __name__ == "__main__":
    main()
