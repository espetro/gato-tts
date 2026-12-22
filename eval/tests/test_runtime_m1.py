"""M1 runtime-slice tests. Fast, no model downloads: the C ABI binding proof,
cross-checked against the numpy reference of kittenml's post-processing and
against runtime/web/src/core.mjs (node); plus voice-pack and byte-budget checks."""

import ctypes
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "runtime/native"
sys.path.insert(0, str(ROOT / "runtime/parity"))
sys.path.insert(0, str(ROOT / "runtime/tools"))


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("native") / "libtinytts.dylib"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", str(out), str(NATIVE / "tinytts.c"), "-lm"], check=True)
    L = ctypes.CDLL(str(out))
    L.tinytts_postprocess_chunk.restype = ctypes.c_size_t
    L.tinytts_postprocess_chunk.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    return L


def reference(w, dur, keep):
    """Verbatim logic of KittenTTS2Tiny._chunk after the model call."""
    w = np.clip(w.astype(np.float32), -1, 1)
    total = int(dur.sum())
    spf = max(1, round(len(w) / max(total, 1)))
    lead = 0 if keep else max(0, int(dur[0]) - 1) * spf
    trail = max(0, int(dur[-1]) - 1) * spf
    if lead + trail + spf < len(w):
        w = w[lead: len(w) - trail] if trail else w[lead:]
    w = np.ascontiguousarray(w)
    f = min(120, len(w) // 8)
    if f:
        w[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        w[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return w


def c_postprocess(lib, w, dur, keep):
    w = np.ascontiguousarray(w, np.float32)
    dur = np.ascontiguousarray(dur, np.int64)
    out = np.zeros(len(w), np.float32)
    n = lib.tinytts_postprocess_chunk(w.ctypes.data, len(w), dur.ctypes.data, len(dur), int(keep), out.ctypes.data)
    return out[:n]


def cases():
    rng = np.random.default_rng(0)
    out = []
    for n, d in [(25800, [13, 3, 3, 3, 3, 3, 3, 4, 3, 13]), (24600, [5, 2, 2, 9]), (1000, [1, 1]), (24, [2, 2, 2]), (3000, [4, 10, 1, 2, 1])]:
        for keep in (True, False):
            out.append((rng.uniform(-1.4, 1.4, n).astype(np.float32), np.array(d, np.int64), keep))
    return out


def test_abi_version(lib):
    assert lib.tinytts_abi_version() == 1


def test_c_matches_numpy_reference(lib):
    for w, dur, keep in cases():
        np.testing.assert_allclose(c_postprocess(lib, w, dur, keep), reference(w, dur, keep), atol=1e-6, rtol=0)


@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "runtime/web/node_modules").exists(), reason="node deps not installed")
def test_js_core_matches_numpy_reference():
    cs = cases()
    payload = json.dumps([{"wav": w.tolist(), "dur": d.tolist(), "keep": keep} for w, d, keep in cs])
    res = subprocess.run(["node", str(ROOT / "runtime/web/test/postprocess_vectors.mjs")], input=payload, capture_output=True, text=True, check=True)
    for got, (w, dur, keep) in zip(json.loads(res.stdout), cs):
        np.testing.assert_allclose(np.array(got, np.float32), reference(w, dur, keep), atol=1e-6, rtol=0)


def test_unimplemented_runtime_handle_is_explicit(lib):
    lib.tinytts_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    assert lib.tinytts_create(b"m", b"v", ctypes.byref(h)) == -1


def test_voice_pack_roundtrip(tmp_path):
    from pack_voice import pack

    z = tmp_path / "v.npz"
    arr = np.random.default_rng(1).uniform(-1, 1, (510, 256)).astype(np.float32)
    np.savez(z, eleanor=arr)
    for fmt, magic, size in (("fp16", b"TVP1", 2), ("fp32", b"TVP2", 4)):
        out = tmp_path / f"v.{fmt}"
        assert pack(str(z), "eleanor", str(out), fmt) == 8 + 510 * 256 * size
        blob = out.read_bytes()
        assert blob[:4] == magic and struct.unpack("<HH", blob[4:8]) == (510, 256)


def test_audio_distance_zero_for_identical_and_positive_for_noise():
    from audio_distance import compare

    x = np.random.default_rng(2).normal(size=24000).astype(np.float32) * 0.1
    assert compare(x, x)["mel_l1"] == 0.0
    assert compare(x, x + 0.01 * np.random.default_rng(3).normal(size=24000).astype(np.float32))["mel_l1"] > 0
