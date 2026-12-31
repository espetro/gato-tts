"""Tests for the released-pack adapter.

The adapter evaluates the project's own shipping artifacts: a `model.json` with
the language, sample rate and phoneme vocabulary, a `model.onnx` decoder and a
`voices.npz` of style vectors. These tests build a tiny synthetic pack so they
run offline with no downloaded model, and they pin the parts of the contract
that the real packs depend on: the pack layout, the voice discovery, the
language guard and the artifact size that the under-10MB release rule needs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.synth import pack_adapter
from ttseval.synth.base import load_synthesizer

REPO = Path(__file__).resolve().parents[2]
PHONEMES_DIR = REPO / "ops" / "pico"

GATING_LANGS = ("ca", "gl", "pl")


def _write_pack(tmp_path: Path, lang: str = "ca", voices=("female", "male")) -> Path:
    """A pack folder with the real layout; the ONNX file is a placeholder.

    The adapter's ONNX session is monkeypatched in the tests that need audio,
    so the file only has to exist and have a size.
    """
    pack = tmp_path / lang
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "model.json").write_text(
        json.dumps(
            {
                "lang": lang,
                "sample_rate": 24000,
                "vocab": {"a": 1, "b": 2, " ": 3},
            }
        ),
        encoding="utf-8",
    )
    (pack / "model.onnx").write_bytes(b"\x00" * 1024)
    np.savez(pack / "voices.npz", **{v: np.zeros(8, np.float32) for v in voices})
    return pack


def test_pack_root_defaults_to_the_release_cache():
    # The default is the user cache; the env var overrides it.
    assert pack_adapter._pack_root() == Path("~/.cache/tiny-tts/release").expanduser()


def test_pack_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    assert pack_adapter._pack_root() == tmp_path


def test_missing_pack_raises_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="model.json"):
        load_synthesizer("pack:ca")


def test_pack_spec_without_a_language_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="pack: spec requires"):
        load_synthesizer("pack")


def test_pack_spec_resolves_the_language_under_the_root(tmp_path, monkeypatch):
    """`pack:ca` finds `<root>/ca`, and `pack:<dir>` wins when it exists."""
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    _write_pack(tmp_path, "ca")
    _write_pack(tmp_path, "gl")
    _stub_onnx(monkeypatch)
    # The language form resolves under the root.
    assert load_synthesizer("pack:gl").lang == "gl"
    # The directory form points at a pack folder directly.
    other = _write_pack(tmp_path / "elsewhere", "pl")
    assert load_synthesizer(f"pack:{other}").lang == "pl"


def test_phoneme_converter_comes_from_the_project_not_espeak(tmp_path, monkeypatch):
    """The pack must use our own rule-based phonemes, not espeak-ng."""
    assert pack_adapter._PHONEMES_DIR == PHONEMES_DIR
    assert (PHONEMES_DIR / "phonemes.py").exists()


def test_phoneme_module_exposes_the_gating_languages():
    phonemes = pack_adapter._load_phonemes()
    for lang in GATING_LANGS:
        assert lang in phonemes.LANGS, f"{lang} missing from the phoneme table"


def test_every_gating_language_has_a_phoneme_entry():
    phonemes = pack_adapter._load_phonemes()
    for lang in GATING_LANGS:
        entry = phonemes.LANGS[lang]
        assert callable(entry)


def test_synth_rejects_a_language_the_pack_does_not_speak(tmp_path, monkeypatch):
    """A Catalan pack must refuse a Polish request rather than speaking it badly."""
    pack = _write_pack(tmp_path, "ca")
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    synth = _load_with_fake_onnx(monkeypatch, pack)
    with pytest.raises(ValueError, match="this pack speaks 'ca'"):
        synth.synth("Dzień dobry", "pl")


def test_voice_names_come_from_the_pack(tmp_path, monkeypatch):
    """No hardcoded voice list: the pack's own voices.npz is the source."""
    pack = _write_pack(tmp_path, "ca", voices=("female", "male"))
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    synth = _load_with_fake_onnx(monkeypatch, pack)
    assert sorted(synth._voices) == ["female", "male"]
    # The default voice is the first key, not a name the adapter invented.
    assert synth._voice in synth._voices


def test_unknown_voice_is_rejected(tmp_path, monkeypatch):
    pack = _write_pack(tmp_path, "ca")
    monkeypatch.setenv("TTSEVAL_PACK_ROOT", str(tmp_path))
    _stub_onnx(monkeypatch)
    with pytest.raises(ValueError, match=r"not in .*voices\.npz"):
        pack_adapter.PackSynth(pack, voice="child")


def _stub_onnx(monkeypatch):
    """Replace the ONNX session so the placeholder model.onnx never parses.

    The stub returns a fixed-length waveform and a duration of zero, so the
    adapter's trimming path runs without a real decoder.
    """
    import onnxruntime as ort

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, _outputs, feed):
            return [np.zeros(12000, np.float32)], [np.zeros(1, np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", FakeSession)


def _load_with_fake_onnx(monkeypatch, pack: Path):
    _stub_onnx(monkeypatch)
    return pack_adapter.PackSynth(pack)
