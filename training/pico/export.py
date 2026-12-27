#!/usr/bin/env python3
"""Write fine-tuned Pico weights into Kitten's released int4 ONNX graph.

    uv run --project training/pico python training/pico/export.py WEIGHTS.safetensors OUT.onnx [--int8 PREFIX ...]

The graph's tensor names are shortened, so each stored tensor is matched to its
PyTorch weight by comparing values against the released fp32 weights. Then the
new values are rounded and written in place with the same operators. Weights whose
name starts with an --int8 prefix get 8 bits, not 4: rounding the decoder to 4 bits
does most of the damage, and 8 bits there (the default) cost 1.1 MB.
Fails unless every weight pairs up. Kitten also adjusted biases after rounding;
this does not, so score the exported file, not only the fp32 weights.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import pico  # noqa: E402
from onnx import TensorProto, numpy_helper  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

CONSTANTS = ["0", "3d", "3e", "3f"]  # fixed filters of the waveform generator
UNUSED = ["bert.pooler.bias", "bert.pooler.weight"]


def lstm(sd, p, what):
    """PyTorch gate order (input, forget, cell, output) -> ONNX (input, output, forget, cell)."""
    out = []
    for d in ("", "_reverse"):
        parts = []
        for w in what:
            x = sd[f"{p}.{w}_l0{d}"]
            h = len(x) // 4
            parts.append(np.concatenate([x[:h], x[3 * h:], x[h:3 * h]]))
        out.append(np.concatenate(parts))
    return np.stack(out)


def fold(sd):
    """Weight-norm pairs -> the plain weight the graph stores."""
    out = {}
    for k, v in sd.items():
        if k.endswith("weight_v"):
            g = sd[k[:-1] + "g"]
            ax = tuple(i for i, n in enumerate(g.shape) if n == 1 and i)
            out[k[:-2]] = g * v / np.sqrt((v ** 2).sum(ax or None, keepdims=True))
        elif not k.endswith("weight_g"):
            out[k] = v
    return out


def views(sd):
    """Every layout a weight may be stored in, as name -> array."""
    out, sd = {}, fold(sd)
    for k, v in sd.items():
        if "_l0" in k:
            continue
        out[k] = v
        if v.ndim == 2:
            out[k + "|T"] = v.T
    for p in sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith("weight_ih_l0")}):
        out[p + "|W"], out[p + "|R"] = lstm(sd, p, ["weight_ih"]), lstm(sd, p, ["weight_hh"])
        out[p + "|B"] = lstm(sd, p, ["bias_ih", "bias_hh"])
    return out


def spread(s, shape):
    """Blockwise scale -> full shape."""
    for ax, (a, b) in enumerate(zip(s.shape, shape)):
        if a != b:
            s = np.repeat(s, -(-b // a), axis=ax).take(range(b), axis=ax)
    return s


def quantize(x, sshape, top):
    """Symmetric rounding; per block, the clipping point with the least squared error."""
    full = [-(-n // s) if s != n else 1 for n, s in zip(x.shape, sshape)]
    pad = np.pad(x, [(0, f * s - n) for f, s, n in zip(full, sshape, x.shape)])
    y = pad.reshape([k for f, s in zip(full, sshape) for k in (s, f)])
    ax = tuple(range(1, y.ndim, 2))
    peak = np.maximum(np.abs(y).max(ax, keepdims=True), 1e-6)
    best, scale = np.full(peak.shape, np.inf), peak / top
    for c in np.linspace(0.6, 1, 17):
        s = peak * c / top
        e = ((np.clip(np.round(y / s), -top - 1, top) * s - y) ** 2).sum(ax, keepdims=True)
        scale, best = np.where(e < best, s, scale), np.minimum(e, best)
    scale = scale.reshape(sshape).astype(np.float16)
    return np.clip(np.round(x / spread(scale.astype(np.float32), x.shape)), -top - 1, top).astype(np.int8), scale


def pack(t, q):
    if t.data_type == TensorProto.INT8:
        t.raw_data = q.tobytes()
        return
    v = (q.reshape(-1) & 15).astype(np.uint8)
    v = np.pad(v, (0, len(v) % 2))
    t.raw_data = (v[::2] | v[1::2] << 4).tobytes()


def export(weights, out, graph=None, base=None, int8=("decoder.",)):
    m = onnx.load(str(graph or pico.KITTEN / "pico/kitten_tts_2_pico_es_int4.onnx"))
    old = views(load_file(str(base or pico.KITTEN / "pico/kitten_tts_2_pico_es.safetensors")))
    new = views(load_file(str(weights)))
    ini = {i.name: i for i in m.graph.initializer}
    dq = {n.input[0]: n for n in m.graph.node if n.op_type == "DequantizeLinear"}
    scales = {n.input[1] for n in dq.values()}
    sig = lambda v: tuple(n for n in v.shape if n > 1)  # noqa: E731
    stored, layouts = defaultdict(list), defaultdict(list)
    for name, t in ini.items():
        if name not in scales:
            x = numpy_helper.to_array(t).astype(np.float32)
            if name in dq:
                x = x * spread(numpy_helper.to_array(ini[dq[name].input[1]]).astype(np.float32), x.shape)
            stored[sig(x)].append((name, x))
    for k, v in old.items():
        layouts[sig(v)].append((k, v.reshape(-1)))
    pairs, constants = {}, []
    for shape, xs in stored.items():
        ks = layouts.get(shape, [])
        cost = np.array([[np.linalg.norm(x.reshape(-1) - v) / (np.linalg.norm(x) + np.linalg.norm(v) + 1e-9) for _, v in ks]
                         for _, x in xs]).reshape(len(xs), len(ks))
        hit = dict(zip(*linear_sum_assignment(cost)))
        for i, (name, x) in enumerate(xs):
            if i in hit and cost[i, hit[i]] < 0.3:
                pairs[name] = (ks[hit[i]][0], x.shape, cost[i, hit[i]])
            else:
                constants.append(name)
    used = [k.split("|W")[0] + "|W" if "|W" in k else k.replace("|T", "") for k, _, _ in pairs.values()]
    left = sorted(k for k in fold(load_file(str(weights))) if "_l0" not in k and k not in used)
    if len(set(used)) != len(used) or sorted(constants) != CONSTANTS or left != UNUSED:
        raise SystemExit(f"weights and graph do not pair up: constants {constants}, unused {left}")
    for name, (k, shape, _) in pairs.items():
        t, v = ini[name], new[k].reshape(shape)
        if name in dq:
            st = ini[dq[name].input[1]]
            if k.startswith(tuple(int8)):
                t.data_type = TensorProto.INT8
            q, scale = quantize(v.astype(np.float32), tuple(st.dims), 7 if t.data_type == TensorProto.INT4 else 127)
            pack(t, q)
            st.raw_data = scale.tobytes()
        else:
            t.CopyFrom(numpy_helper.from_array(v.astype(numpy_helper.to_array(t).dtype), name))
    onnx.save(m, str(out))
    own = Path(weights).with_suffix(".voices.npz")
    if own.exists():  # speaker names end in f or m: ship the average woman and the average man, not a person
        z = {k: v for k, v in np.load(own).items() if not k.startswith("mix")}
        z.update({f"mix{s}": np.mean([v for k, v in z.items() if k.endswith(s)], 0) for s in "fm" if any(k.endswith(s) for k in z)})
        np.savez(Path(out).with_suffix(".voices.npz"), **z)
    return {"paired": len(pairs), "worst_pair": round(float(max(c for _, _, c in pairs.values())), 3), "bytes": Path(out).stat().st_size}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--int8", nargs="*", default=["decoder."], help="name prefixes to store in 8 bits; '' is everything")
    a = ap.parse_args()
    print(export(a.weights, a.out, int8=a.int8))
