"""Seeding the samplers, so a seeded run is actually reproducible.

The harness records a seed in the run config and in every result row. That
is a promise: a run labelled `seed: 42` must produce the same audio when it
is repeated. The promise was broken for the Kitten path, because the
exported graph injects Gaussian noise through a `RandomNormalLike` node and
`KittenSynth` had no `seed_synthesis` hook, so the recorded seed never
reached ONNX Runtime.

These tests pin the mechanism, including the part that is easy to get wrong:
ONNX Runtime's seed is a global stream that a session advances on every run,
so the session has to be rebuilt for the same utterance to reproduce.
"""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np
import pytest

from ttseval.synth.base import Synthesizer

ort = pytest.importorskip("onnxruntime")


def test_onnx_runtime_needs_a_fresh_session_to_reproduce(tmp_path: Path):
    """The core mechanism. A session that has already run draws a different
    noise realisation next time, so seeding alone is not enough."""
    model = onnx_model(tmp_path)
    feeds = {"x": np.ones(4, dtype=np.float32)}

    def run_with(seed: int) -> str:
        ort.set_seed(seed)
        session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        out = session.run(None, feeds)[0]
        return hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()

    # A fresh session under the same seed reproduces.
    assert run_with(5) == run_with(5)
    # But seeding the global stream again before a run does not.
    ort.set_seed(5)
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    first = session.run(None, feeds)[0]
    ort.set_seed(5)
    second = session.run(None, feeds)[0]
    assert not np.array_equal(first, second), "the stream advances, so the same session does not reproduce"


def onnx_model(tmp_path: Path | None = None) -> str:
    """A graph whose output depends on a fresh random draw."""
    import onnx
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])
    shape = helper.make_tensor("shape", TensorProto.INT64, [1], np.array([4], dtype=np.int64))
    noise = helper.make_node("RandomNormalLike", ["shape"], ["n"], dtype=TensorProto.FLOAT)
    mul = helper.make_node("Mul", ["x", "n"], ["y"])
    graph = helper.make_graph([noise, mul], "noisy", [inp], [out], [shape])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = Path(tmp_path or "/tmp") / "noisy.onnx"
    onnx.save(model, str(path))
    return str(path)


def test_the_pack_adapter_implements_the_seed_hook():
    from ttseval.synth.pack_adapter import PackSynth

    assert hasattr(PackSynth, "seed_synthesis")



def test_the_seed_hook_is_part_of_the_adapter_contract():
    """`matrix.py` looks the hook up with getattr, so an adapter that does
    not implement it is silently skipped rather than reported."""
    assert hasattr(Synthesizer, "seed_synthesis")


def test_the_pack_adapter_reproduces_the_same_utterance(tmp_path: Path):
    """A real pack, seeded per utterance, gives the same audio twice."""
    from ttseval.synth.pack_adapter import PackSynth

    pack = tmp_path / "ca"
    pack.mkdir()
    # Reuse a real released pack if one is cached, otherwise skip.
    real = Path("/tmp/tiny-tts-release/ca")
    if not (real / "model.onnx").exists():
        pytest.skip("no released pack cached")
    synth = PackSynth(real)

    def digest() -> str:
        pcm = synth.speak("Hola, com estàs?")
        return hashlib.sha256(pcm.tobytes()).hexdigest()

    synth.seed_synthesis(42, "u-001")
    first = digest()
    synth.seed_synthesis(42, "u-001")
    second = digest()
    assert first == second, "the same (seed, key) must reproduce"


def test_the_pack_adapter_does_not_depend_on_suite_order(tmp_path: Path):
    real = Path("/tmp/tiny-tts-release/ca")
    if not (real / "model.onnx").exists():
        pytest.skip("no released pack cached")
    from ttseval.synth.pack_adapter import PackSynth

    def digest_for(seed: int, key: str) -> str:
        synth = PackSynth(real)
        synth.seed_synthesis(seed, key)
        return hashlib.sha256(synth.speak("Hola, com estàs?").tobytes()).hexdigest()

    forward = {k: digest_for(42, k) for k in ("u-001", "u-002")}
    backward = {k: digest_for(42, k) for k in ("u-002", "u-001")}
    assert forward == backward


def test_different_keys_draw_different_noise(tmp_path: Path):
    real = Path("/tmp/tiny-tts-release/ca")
    if not (real / "model.onnx").exists():
        pytest.skip("no released pack cached")
    from ttseval.synth.pack_adapter import PackSynth

    synth = PackSynth(real)
    synth.seed_synthesis(42, "u-001")
    first = hashlib.sha256(synth.speak("Hola, com estàs?").tobytes()).hexdigest()
    synth.seed_synthesis(42, "u-002")
    second = hashlib.sha256(synth.speak("Hola, com estàs?").tobytes()).hexdigest()
    assert first != second, "each utterance has to draw its own noise"


def test_the_hash_covers_the_sample_rate(tmp_path: Path):
    """A clip at one rate is not the same clip at another."""
    from ttseval.listener import clip_hash, wav_hash

    pcm = np.zeros(2400, dtype=np.float32)
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())
    # The file hashes to its own rate, and the same samples at another rate
    # hash differently.
    assert wav_hash(path) == clip_hash(pcm, 24000)
    assert clip_hash(pcm, 24000) != clip_hash(pcm, 16000)




