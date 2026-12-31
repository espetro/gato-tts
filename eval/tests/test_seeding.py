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


def test_the_kitten_adapter_implements_the_seed_hook():
    """The gap that broke the Pico gate. The adapter has to implement the
    hook, or `matrix.py` records a seed that never reaches the model."""
    from ttseval.synth.kitten_adapter import KittenSynth

    assert hasattr(KittenSynth, "seed_synthesis")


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


def test_the_kitten_rebuild_path_does_not_reference_a_missing_ort():
    """`_rebuild_sessions` used `ort` without importing it.

    It was dead code in the tests because no Kitten session existed when the
    seed hook ran, and it raised `NameError: name 'ort' is not defined` the
    first time a custom exported graph was injected into the adapter's session
    cache. The method body has to be executable on its own, not just importable.
    """
    import ast
    import inspect
    import textwrap

    from ttseval.synth.kitten_adapter import KittenSynth

    source = textwrap.dedent(inspect.getsource(KittenSynth._rebuild_sessions))
    tree = ast.parse(source)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "onnxruntime" in imported, (
        "_rebuild_sessions builds SessionOptions and InferenceSession, so it "
        "must import onnxruntime in its own scope"
    )


def test_the_kitten_seed_hook_survives_a_prepopulated_session_cache(tmp_path: Path):
    """The failure the 6c run would hit: a session already in the cache."""
    from ttseval.synth.kitten_adapter import KittenSynth

    class FakeModel:
        threads = None
        providers = None
        weights = "int8"
        config = {"languages": {"es": {"model_file": "es.onnx"}}}

        def __init__(self, path: str):
            self._sessions = {path: object()}

        @staticmethod
        def _model_files(entry):
            return {"int8": entry["model_file"]}

        def _fetch(self, filename):
            return str(tmp_path / filename)

    path = onnx_model(tmp_path)
    (tmp_path / "es.onnx").write_bytes(Path(path).read_bytes())

    synth = KittenSynth.__new__(KittenSynth)
    synth._prepack = False
    synth._model = FakeModel("es.onnx")
    synth._ort_seed = None

    synth.seed_synthesis(42, "u-001")
    # A second call with the same (seed, key) must rebuild rather than reuse.
    synth.seed_synthesis(42, "u-001")
    import onnxruntime as ort

    assert isinstance(synth._model._sessions["es.onnx"], ort.InferenceSession)


def test_a_custom_graph_is_not_silently_replaced_by_the_stock_one():
    """The trap that would have voided 6c.

    A candidate export was injected into the model's session cache, and
    `seed_synthesis` then rebuilt the sessions from the model's own file, so
    both arms ran the stock graph and produced bit-identical audio with no
    error at all. A comparison has to fail when its two arms are the same
    artifact, not report a null result.
    """
    from ttseval.synth.kitten_adapter import KittenSynth

    assert "graph" in __import__("inspect").signature(KittenSynth.__init__).parameters
    assert KittenSynth._language_of("kitten_tts_2_pico_es_int4.onnx") == "es"
    assert KittenSynth._language_of("kitten_tts_2_pico_de.onnx") == "de"
    assert KittenSynth._language_of("voices_es.npz") is None, (
        "a voice pack must never be replaced by a model graph"
    )


def test_the_graph_flag_reaches_the_adapter():
    """`graph=<path>` in the synth spec selects a custom exported graph."""
    pytest.importorskip(
        "kittenml", reason="kittenml is only installed in the measurement environment"
    )
    from ttseval.synth.base import load_synthesizer

    synth = load_synthesizer("kitten:pico:int8:graph=/tmp/does-not-exist.onnx")
    assert getattr(synth, "_graph", None) == "/tmp/does-not-exist.onnx"
    # The positional slots are untouched: model, weights, voice.
    assert synth.weights == "int8"
    plain = load_synthesizer("kitten:pico:int8")
    assert getattr(plain, "_graph", None) is None
