"""Seeding tests: a run labeled with a seed must actually be reproducible.

The `--seed` flag existed in the CLI and was recorded in every run's
provenance, but nothing applied it. For pocket that means the run is NOT
reproducible, because flow_lm draws fresh Gaussian noise per generated token
from torch's global RNG (flow_lm.py: `torch.nn.init.normal_`).

That matters beyond bookkeeping: the int4 PTQ tax is measured as a WER
delta between a fp32 run and a quantized run, and with the sampler running
free that delta mixes quantization error with sampling noise. A delta that
cannot be attributed to the thing under test is not a measurement.

These tests pin the properties the PTQ comparison relies on:
  1. the same (seed, utterance) yields the same draws;
  2. the draws do not depend on how many utterances ran before it
     (order independence);
  3. different seeds yield different draws (the seed is not a no-op);
  4. the matrix runner applies the seed before each utterance;
  5. the adapter pins the Mimi decoder to one latent frame per call, so a
     seeded run reproduces bit-identical audio across processes.
"""

from __future__ import annotations

import torch

from ttseval.synth.pocket_adapter import PocketSynth


def _make_synth(monkeypatch) -> PocketSynth:
    """A PocketSynth whose model records the RNG state it sampled under."""

    class FakeModel:
        sample_rate = 24000
        has_voice_cloning = False
        # The fork's default; the adapter is expected to override it.
        max_decoder_frames_per_call = 0

        def __init__(self):
            self.draws = []

        @classmethod
        def load_model(cls, language=None, config=None, **kwargs):
            return cls()

        def get_state_for_audio_prompt(self, voice):
            return {"voice": voice}

        def generate_audio(self, state, text, **kwargs):
            # Stand in for the fork's per-token Gaussian draw: one value from
            # the global RNG, which is what the seed must control.
            self.draws.append(torch.randn(1).item())
            return torch.zeros(24000, dtype=torch.float32)

    monkeypatch.setattr(
        "ttseval.synth.pocket_adapter._import_fork",
        lambda: (FakeModel, object()),
    )
    synth = PocketSynth(voice="alba", language="english")
    synth._artifact_bytes = None
    return synth


def test_adapter_pins_decoder_to_one_frame_per_call(monkeypatch):
    """Seeding alone is not enough for reproducible audio.

    The fork's default decoder drains the latent queue with get_nowait(), so
    how many frames land in one Mimi decode call depends on a race against the
    producer thread. Same latents, different batching, and the convnet's float
    accumulation order changes (~3e-7 on near-zero samples), which flips their
    sign. faster-whisper turns those sign flips into different WER, so the
    paired PTQ comparison silently breaks. Pinning to one frame per call is
    what makes a seeded run reproduce bit-identical audio across processes.
    """
    synth = _make_synth(monkeypatch)
    assert synth._model.max_decoder_frames_per_call == 1


def test_same_seed_and_utterance_reproduce_the_same_draw(monkeypatch):
    a = _make_synth(monkeypatch)
    b = _make_synth(monkeypatch)
    a.seed_synthesis(42, "es-numbers-001")
    a.synth("hola", "en")
    b.seed_synthesis(42, "es-numbers-001")
    b.synth("hola", "en")
    assert a._model.draws == b._model.draws


def test_seed_is_order_independent(monkeypatch):
    """The per-utterance draw must not depend on what ran before it."""
    a = _make_synth(monkeypatch)
    b = _make_synth(monkeypatch)

    a.seed_synthesis(42, "utt-A")
    a.synth("a", "en")
    a.seed_synthesis(42, "utt-B")
    a.synth("b", "en")

    # b runs the utterances in the opposite order.
    b.seed_synthesis(42, "utt-B")
    b.synth("b", "en")
    b.seed_synthesis(42, "utt-A")
    b.synth("a", "en")

    assert a._model.draws[0] == b._model.draws[1]
    assert a._model.draws[1] == b._model.draws[0]


def test_different_seeds_give_different_draws(monkeypatch):
    a = _make_synth(monkeypatch)
    b = _make_synth(monkeypatch)
    a.seed_synthesis(1, "utt-A")
    a.synth("a", "en")
    b.seed_synthesis(2, "utt-A")
    b.synth("a", "en")
    assert a._model.draws != b._model.draws


def test_matrix_runner_applies_the_seed_before_each_utterance(tmp_path, monkeypatch):
    """The runner must call seed_synthesis per utterance, before synthesis."""
    from ttseval import matrix as matrix_mod

    calls = []

    class FakeSynth:
        name = "fake"
        languages = ["en"]

        def seed_synthesis(self, seed, key):
            calls.append(("seed", seed, key))

        def synth(self, text, lang, voice=None):
            calls.append(("synth", text))
            return _fake_result()

    def _fake_result():
        import numpy as np

        from ttseval.synth.base import SynthResult

        return SynthResult(pcm=np.zeros(24000, dtype=np.float32), sample_rate=24000)

    class FakeBackend:
        name = "fake-asr"

        def transcribe(self, pcm, sample_rate, lang):
            return "hello"

    monkeypatch.setattr(matrix_mod, "load_backend", lambda name: FakeBackend())
    monkeypatch.setattr(matrix_mod, "load_suite", lambda lang: _fake_suite())
    monkeypatch.setattr(matrix_mod, "suite_hash", lambda lang: "hash")

    matrix_mod.run_matrix(
        FakeSynth(),
        langs=["en"],
        asr_names=["fake"],
        runtime="test",
        hardware="test",
        seed=7,
        db=tmp_path / "results.jsonl",
        out_dir=None,
    )

    # every synth call is preceded by its own seed call
    assert [c[0] for c in calls] == ["seed", "synth", "seed", "synth"]
    assert calls[0] == ("seed", 7, "utt-1")
    assert calls[2] == ("seed", 7, "utt-2")


def _fake_suite():
    class Utt:
        def __init__(self, uid, text):
            self.id = uid
            self.text = text
            self.category = "test"

    return [Utt("utt-1", "one"), Utt("utt-2", "two")]


def test_matrix_runner_without_seed_does_not_seed(tmp_path, monkeypatch):
    """Unseeded runs keep the old behavior (no seeding call), so existing
    runs stay comparable with each other."""
    from ttseval import matrix as matrix_mod

    calls = []

    class FakeSynth:
        name = "fake"
        languages = ["en"]

        def seed_synthesis(self, seed, key):
            calls.append((seed, key))

        def synth(self, text, lang, voice=None):
            import numpy as np

            from ttseval.synth.base import SynthResult

            return SynthResult(pcm=np.zeros(24000, dtype=np.float32), sample_rate=24000)

    class FakeBackend:
        name = "fake-asr"

        def transcribe(self, pcm, sample_rate, lang):
            return "hello"

    monkeypatch.setattr(matrix_mod, "load_backend", lambda name: FakeBackend())
    monkeypatch.setattr(matrix_mod, "load_suite", lambda lang: _fake_suite())
    monkeypatch.setattr(matrix_mod, "suite_hash", lambda lang: "hash")

    matrix_mod.run_matrix(
        FakeSynth(),
        langs=["en"],
        asr_names=["fake"],
        runtime="test",
        hardware="test",
        seed=None,
        db=tmp_path / "results.jsonl",
        out_dir=None,
    )
    assert calls == []
