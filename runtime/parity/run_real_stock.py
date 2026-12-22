"""Run the REAL kitten ONNX under stock onnxruntime on fixed feeds and dump
waveform + durations, matching run_real.mjs.

usage: run_real_stock.py <utt_id> <chunk_idx> <model.onnx> <out_prefix> [--opt all]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "runtime" / "parity" / "out" / "probe.json"
VOICE = ROOT / "runtime" / "artifacts" / "voice_eleanor_en.fp32.tvp"


def load_voice(path: Path):
    b = path.read_bytes()
    rows = int.from_bytes(b[4:6], "little")
    dim = int.from_bytes(b[6:8], "little")
    data = np.frombuffer(b, dtype="<f4", offset=8, count=rows * dim).astype(np.float32)
    return rows, dim, data.reshape(rows, dim)


def main() -> None:
    utt_id, chunk_idx, model, out_prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    opt = sys.argv[sys.argv.index("--opt") + 1] if "--opt" in sys.argv else "all"
    probe = json.loads(PROBE.read_text())
    utt = next(u for u in probe if u["id"] == utt_id)
    tokens = utt["chunks"][chunk_idx]
    rows, dim, voice = load_voice(VOICE)
    style = voice[min(len(tokens) - 1, rows - 1)]
    so = ort.SessionOptions()
    so.graph_optimization_level = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[opt]
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    res = sess.run(None, {
        "input_ids": np.array(tokens, dtype=np.int64).reshape(1, -1),
        "style": style.astype(np.float32).reshape(1, -1),
        "speed": np.array([1.0], dtype=np.float32),
    })
    names = [o.name for o in sess.get_outputs()]
    wave = res[names.index("waveform")]
    dur = res[names.index("durations")]
    Path(out_prefix + ".wave.f32").write_bytes(np.ascontiguousarray(wave, dtype="<f4").tobytes())
    Path(out_prefix + ".dur.i64").write_bytes(np.ascontiguousarray(dur, dtype="<i8").tobytes())
    Path(out_prefix + ".json").write_text(json.dumps({"n": int(wave.size), "dims": list(wave.shape)}))
    print("waveform", wave.size, "samples ->", out_prefix)


if __name__ == "__main__":
    main()
