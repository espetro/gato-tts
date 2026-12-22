"""Tests for the pocket-tts adapter. Offline: no model download, no fork
checkout required — the fork import and model load are replaced by fakes via
monkeypatching `pocket_adapter._import_fork`."""

from types import SimpleNamespace

import numpy as np
import pytest

from ttseval.synth import pocket_adapter
from ttseval.synth.base import SynthResult, load_synthesizer

_FAKE_WEIGHTS = "hf://example/repo/languages/english/model.safetensors@abcdef1234567890"
_FAKE_TOKENIZER = "hf://example/repo/languages/english/tokenizer.json@abcdef1234567890"
_FAKE_VOICE = "hf://example/repo/languages/english/embeddings/alba.safetensors@abcdef1234567890"

_SIZES = {_FAKE_WEIGHTS: 219_029_196, _FAKE_TOKENIZER: 245_020, _FAKE_VOICE: 6_244_152}


class FakeTTSModel:
    sample_rate = 24000
    has_voice_cloning = False
    config = SimpleNamespace(
        weights_path="hf://gated/repo/model.safetensors@deadbeef",
        weights_path_without_voice_cloning=_FAKE_WEIGHTS,
        flow_lm=SimpleNamespace(tokenizer_path=_FAKE_TOKENIZER),
    )

    def __init__(self):
        self.loaded_language = None
        self.prompted_voice = None
        self.generated = []

    @classmethod
    def load_model(cls, language=None, config=None, **kwargs):
        assert kwargs == {}, f"adapter must not pass generation overrides, got {kwargs}"
        model = cls()
        model.loaded_language = language
        model.loaded_config = config
        return model

    def get_state_for_audio_prompt(self, voice):
        self.prompted_voice = voice
        return {"voice": voice}

    def generate_audio(self, state, text, **kwargs):
        assert kwargs == {}, f"adapter must use the shipping defaults, got {kwargs}"
        assert state == {"voice": self.prompted_voice}
        self.generated.append(text)
        import torch

        return torch.linspace(-0.5, 0.5, 24000, dtype=torch.float32)


class FakePocketUtils:
    @staticmethod
    def download_if_necessary(spec):
        if spec not in _SIZES:
            raise RuntimeError(f"unexpected download spec: {spec}")
        path = FakePath(_SIZES[spec])
        return path

    @staticmethod
    def get_predefined_voice(language, name):
        assert language == "english"
        return _FAKE_VOICE


class FakePath:
    def __init__(self, size):
        self._size = size

    def stat(self):
        return SimpleNamespace(st_size=self._size)


@pytest.fixture
def fake_fork(monkeypatch):
    monkeypatch.setattr(
        pocket_adapter, "_import_fork", lambda: (FakeTTSModel, FakePocketUtils)
    )


def test_spec_bare_and_voice(fake_fork):
    synth = load_synthesizer("pocket")
    assert synth.name == "pocket"
    assert synth.languages == ["en"]
    assert synth.voice == "alba"
    assert synth._model.loaded_language == "english"

    other = load_synthesizer("pocket:anna")
    assert other.voice == "anna"
    assert other._model.prompted_voice == "anna"


def test_synth_returns_steady_state_timing_and_size(fake_fork):
    synth = load_synthesizer("pocket")
    result = synth.synth("Hello world.", "en")
    assert isinstance(result, SynthResult)
    assert result.sample_rate == 24000
    assert result.pcm.dtype == np.float32
    assert len(result.pcm) == 24000
    assert result.seconds_total > 0.0
    assert result.artifact_bytes == 219_029_196 + 245_020 + 6_244_152
    assert synth._model.generated == ["Hello world."]


def test_voice_state_recloned_per_call(fake_fork):
    synth = load_synthesizer("pocket")
    synth.synth("one", "en")
    synth.synth("two", "en")
    # generate_audio saw the same immutable voice state each time
    assert synth._model.prompted_voice == "alba"


def test_rejects_other_languages_and_mid_stream_voice(fake_fork):
    synth = load_synthesizer("pocket")
    with pytest.raises(ValueError, match="instantiate with the matching language variant"):
        synth.synth("bonjour", "fr")
    with pytest.raises(ValueError, match="one voice state"):
        synth.synth("hello", "en", voice="anna")


def test_language_variant_declaration(fake_fork):
    spanish = load_synthesizer("pocket:spanish")
    assert spanish.languages == ["es"]
    english = load_synthesizer("pocket")
    assert english.languages == ["en"]


def test_missing_fork_reports_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setenv("TTSEVAL_POCKET_FORK", str(tmp_path / "nonexistent"))
    with pytest.raises(RuntimeError, match="TTSEVAL_POCKET_FORK"):
        pocket_adapter.PocketSynth()


def test_derived_config_rewrites_both_bundle_paths(tmp_path, monkeypatch):
    """The fine-tuned lane writes <configs>/ttseval-finetuned/<lang>.yaml with
    both safetensors bundle paths swapped for the local export; every other
    line is byte-identical to the stock config."""
    configs = tmp_path / "config"
    configs.mkdir()
    stock = configs / "spanish.yaml"
    stock.write_text(
        "weights_path: hf://gated/repo/model.safetensors@deadbeef\n"
        "weights_path_without_voice_cloning: hf://mirror/repo/model.safetensors@beef\n"
        "flow_lm:\n  depth: 6\n"
    )
    fork = tmp_path
    (fork / "pocket_tts").mkdir()
    import shutil
    shutil.move(str(configs), str(fork / "pocket_tts" / "config"))
    monkeypatch.setenv("TTSEVAL_POCKET_FORK", str(fork))
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fake")
    out = pocket_adapter._derived_config("spanish", str(weights))
    assert out.endswith("ttseval-finetuned/spanish.yaml")
    text = open(out).read()
    assert f"weights_path: {weights.resolve()}" in text
    assert f"weights_path_without_voice_cloning: {weights.resolve()}" in text
    assert "flow_lm:\n  depth: 6" in text


def test_spec_weights_token_routes_to_adapter(monkeypatch):
    """'pocket:spanish:weights=/w/model.safetensors' reaches PocketSynth as
    language + weights, not as a voice token."""
    captured = {}

    class Probe:
        def __init__(self, voice=None, language=None, weights=None,
                     tokenizer=None, langs=None):
            captured.update(voice=voice, language=language, weights=weights,
                            tokenizer=tokenizer, langs=langs)

    import ttseval.synth.base as base_mod
    monkeypatch.setattr("ttseval.synth.pocket_adapter.PocketSynth", Probe)
    synth = load_synthesizer("pocket:spanish:weights=/w/model.safetensors")
    assert captured == {"voice": None, "language": "spanish",
                        "weights": "/w/model.safetensors",
                        "tokenizer": None, "langs": None}


def test_spec_tokenizer_and_langs_route_to_adapter(monkeypatch):
    """The ko lane: 'pocket:english:weights=...:tokenizer=...:langs=ko'
    reaches PocketSynth as the english donor config plus the ko tokenizer
    override and an explicit served-lang list."""
    captured = {}

    class Probe:
        def __init__(self, voice=None, language=None, weights=None,
                     tokenizer=None, langs=None):
            captured.update(voice=voice, language=language, weights=weights,
                            tokenizer=tokenizer, langs=langs)

    monkeypatch.setattr("ttseval.synth.pocket_adapter.PocketSynth", Probe)
    load_synthesizer(
        "pocket:english:weights=/w/m.safetensors"
        ":tokenizer=/t/ko_tokenizer.json:langs=ko")
    assert captured == {"voice": None, "language": "english",
                        "weights": "/w/m.safetensors",
                        "tokenizer": "/t/ko_tokenizer.json", "langs": ["ko"]}


def _fake_english_fork(tmp_path, monkeypatch):
    """A minimal fork checkout whose english.yaml carries the fields the
    derived-config rewrite touches (indented tokenizer_path included)."""
    configs = tmp_path / "pocket_tts" / "config"
    configs.mkdir(parents=True)
    (configs / "english.yaml").write_text(
        "weights_path: hf://gated/repo/m.safetensors@deadbeef\n"
        "weights_path_without_voice_cloning: hf://mirror/repo/m.safetensors@beef\n"
        "flow_lm:\n  lookup_table:\n"
        "    tokenizer_path: hf://mirror/repo/tokenizer.json@cafe\n"
    )
    monkeypatch.setenv("TTSEVAL_POCKET_FORK", str(tmp_path))
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fake")
    tokenizer = tmp_path / "ko_tokenizer.json"
    tokenizer.write_text("{}")
    return weights, tokenizer


def test_derived_config_rewrites_tokenizer_path(tmp_path, monkeypatch):
    """tokenizer= swaps the (indented) tokenizer_path line for the local
    file; without it the stock path survives untouched."""
    weights, tokenizer = _fake_english_fork(tmp_path, monkeypatch)
    out = pocket_adapter._derived_config(
        "english", str(weights), str(tokenizer))
    text = open(out).read()
    assert f"tokenizer_path: {tokenizer.resolve()}" in text
    assert "hf://mirror/repo/tokenizer.json" not in text
    assert f"weights_path: {weights.resolve()}" in text
    plain = pocket_adapter._derived_config("english", str(weights))
    assert "hf://mirror/repo/tokenizer.json@cafe" in open(plain).read()


def test_ko_langs_override_serves_korean(fake_fork, tmp_path, monkeypatch):
    """langs=ko makes the english-donor artifact accept ko suite utterances
    and reject the donor's own lang — the fine-tune serves the language it
    was trained on, not the config's."""
    weights, tokenizer = _fake_english_fork(tmp_path, monkeypatch)
    synth = load_synthesizer(
        f"pocket:english:weights={weights}:tokenizer={tokenizer}:langs=ko")
    assert synth.languages == ["ko"]
    result = synth.synth("안녕하세요", "ko")
    assert result.sample_rate == 24000
    with pytest.raises(ValueError, match="matching language variant"):
        synth.synth("hello", "en")
