"""The cepstral post-filter: identity, energy, and the direction it moves the envelope."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.postfilter import envelope_spread, postfilter, sharpen_frame


def _tone_with_formants(sr: int = 24000, seconds: float = 1.0) -> np.ndarray:
    """A harmonic source with two broad peaks, standing in for speech."""
    # Noise excitation, because the envelope and the fine structure have to
    # separate cleanly for the measurement to mean anything: harmonics leak
    # pitch lines into the low quefrencies and confound the test.
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(int(sr * seconds))
    from scipy.signal import lfilter

    y = np.zeros_like(noise)
    for freq, bw in ((600, 200), (1800, 300)):
        r = np.exp(-np.pi * bw / sr)
        a = [1, -2 * r * np.cos(2 * np.pi * freq / sr), r * r]
        y = y + lfilter([1 - r], a, noise)
    return (y / np.abs(y).max() * 0.5).astype(np.float32)


def test_alpha_one_is_the_identity():
    x = _tone_with_formants()
    out = postfilter(x, 24000, 1.0)
    assert np.array_equal(out, x)


def test_output_length_and_dtype_match_the_input():
    x = _tone_with_formants()
    out = postfilter(x, 24000, 1.25)
    assert len(out) == len(x)
    assert out.dtype == np.float32


def test_total_energy_is_preserved():
    x = _tone_with_formants()
    out = postfilter(x, 24000, 1.25)
    assert float((out**2).sum()) == pytest.approx(float((x**2).sum()), rel=1e-3)


def test_the_envelope_spread_grows_with_alpha():
    x = _tone_with_formants()
    base = envelope_spread(x, 24000)
    gentle = envelope_spread(postfilter(x, 24000, 1.25), 24000)
    strong = envelope_spread(postfilter(x, 24000, 1.5), 24000)
    assert base < gentle < strong


def test_the_gain_is_exactly_one_at_alpha_one():
    mag = np.random.default_rng(0).random((7, 513)).astype(np.float32) + 0.01
    gain = sharpen_frame(mag, 1.0)
    assert np.allclose(gain, 1.0, atol=1e-6)


def test_short_clips_pass_through():
    x = np.zeros(100, dtype=np.float32)
    assert np.array_equal(postfilter(x, 24000, 1.25), x)


def test_the_spec_reaches_the_adapter(tmp_path, monkeypatch):
    """'pack:<dir>:postfilter=1.25' must construct a filtering pack."""
    import json

    import ttseval.synth.pack_adapter as pa

    pack = tmp_path / "ca"
    pack.mkdir()
    (pack / "model.json").write_text(json.dumps({"lang": "ca", "vocab": {}, "sample_rate": 24000}))
    (pack / "model.onnx").write_bytes(b"not-onnx")
    np.savez(pack / "voices.npz", female=np.zeros(256, np.float32))

    constructed = {}

    class FakePack:
        def __init__(self, pack_dir, **kw):
            constructed.update(kw)

    monkeypatch.setattr(pa, "PackSynth", FakePack)
    import ttseval.synth.base as base

    # Parse through the real spec parser with the adapter constructor faked.
    orig = pa.PackSynth
    monkeypatch.setitem(sys.modules, "ttseval.synth.pack_adapter", pa)
    spec = f"pack:{pack}:postfilter=1.25"
    # base.load_synthesizer imports PackSynth lazily, so patch the module attr.
    monkeypatch.setattr(pa, "PackSynth", FakePack)
    synth = base.load_synthesizer(spec)
    assert constructed.get("postfilter") == 1.25


def test_peaks_only_never_attenuates():
    """valleys=0 must leave the valley floor untouched: no gain below 1."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(24000)
    x = noise * np.sin(np.linspace(0, 60 * np.pi, 24000)) ** 2
    sr, nfft, hop = 24000, 1024, 256
    frames = []
    for start in range(0, len(x) - nfft, hop):
        w = np.hanning(nfft)
        frames.append(np.abs(np.fft.rfft(x[start : start + nfft] * w)))
    mag = np.stack(frames)
    sym = sharpen_frame(mag, 1.5)
    peaks = sharpen_frame(mag, 1.5, valleys=0.0)
    assert sym.min() < 1.0
    assert peaks.min() >= 1.0 - 1e-9
    assert peaks.max() > 1.0
    # alpha 1.0 stays bit-identical regardless of the valleys setting
    assert np.array_equal(postfilter(x, 24000, 1.0, valleys=0.0), x)


def test_the_spec_parses_the_valleys_suffix(tmp_path, monkeypatch):
    """'postfilter=1.25v0' must pass alpha and the valleys fraction separately."""
    import json

    import ttseval.synth.pack_adapter as pa
    import ttseval.synth.base as base

    pack = tmp_path / "ca"
    pack.mkdir()
    (pack / "model.json").write_text(json.dumps({"lang": "ca", "vocab": {}, "sample_rate": 24000}))
    (pack / "model.onnx").write_bytes(b"not-onnx")
    np.savez(pack / "voices.npz", female=np.zeros(256, np.float32))

    constructed = {}

    class FakePack:
        def __init__(self, pack_dir, **kw):
            constructed.update(kw)

    monkeypatch.setattr(pa, "PackSynth", FakePack)
    synth = base.load_synthesizer(f"pack:{pack}:postfilter=1.25v0")
    assert constructed.get("postfilter") == 1.25
    assert constructed.get("valleys") == 0.0
