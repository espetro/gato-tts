"""The naturalness probes live inside the harness, and they agree with the
measurements they were moved from.

Two properties are pinned here. The probes must reproduce the values that
`ops/pico/natural.py` recorded in its cached runs, so moving them into the
harness cannot silently change a measurement. And a matrix run must carry the
probe values on every utterance, so a release cannot ship with a collapsed
pitch range unnoticed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ttseval.matrix import run_matrix
from ttseval.naturalness import (
    PROBE_NAMES,
    build_reference,
    compare_to_reference,
    prepare,
    probe_array,
    prosody_probes,
)

# The cached probe values that ops/pico/natural.py recorded for the held-out
# Polish human recordings. These are the numbers the release score tables and
# the naturalness work were read against, so a change here is a change of
# measurement and has to be argued for.
CACHED_PL = {
    "recordings-pl-pl000.wav": {
        "pitch": 11.177,
        "jumps": 0.866,
        "flutter": -11.409,
        "rough": 0.62,
        "high": -22.049,
    },
    "recordings-pl-pl001.wav": {
        "pitch": 3.363,
        "jumps": 0.0,
        "flutter": -13.654,
        "rough": 0.306,
        "high": -24.713,
    },
    "recordings-pl-pl002.wav": {
        "pitch": 4.203,
        "jumps": 2.518,
        "flutter": -7.279,
        "rough": 0.408,
        "high": -38.125,
    },
}

NAT_DIR = Path("/Volumes/KeVagiBe/agents/cache/tiny-tts/nat/full-pl/real")


def _have_recordings() -> bool:
    return NAT_DIR.exists() and any(NAT_DIR.glob("*.wav"))


requires_recordings = pytest.mark.skipif(
    not _have_recordings(), reason="the held-out human recordings are on an external volume"
)


def _synth_tone(freq: float = 220.0, seconds: float = 1.0, sr: int = 24000) -> tuple[np.ndarray, int]:
    t = np.arange(int(seconds * sr), dtype="float32") / sr
    x = 0.4 * np.sin(2 * np.pi * freq * t).astype("float32")
    return x, sr


def test_probes_run_on_a_plain_tone():
    x, sr = _synth_tone()
    values = prosody_probes(prepare(x, sr))
    assert set(values) == set(PROBE_NAMES) - {"mos"}
    for name, value in values.items():
        assert np.isfinite(value), name


def test_a_constant_pitch_has_no_pitch_spread():
    """A pure tone has one pitch, so its spread is zero. A collapsed reading
    looks like this too, which is why the probe is read against a reference
    distribution rather than thresholded."""
    x, sr = _synth_tone()
    values = prosody_probes(prepare(x, sr))
    assert values["pitch"] < 0.5
    assert values["jumps"] == 0.0


def test_a_swept_tone_has_more_pitch_spread_than_a_constant_one():
    sr = 24000
    t = np.arange(sr, dtype="float32") / sr
    swept = 0.4 * np.sin(2 * np.pi * (150 * t + 200 * t**2)).astype("float32")
    constant, _ = _synth_tone()
    assert (
        prosody_probes(prepare(swept, sr))["pitch"]
        > prosody_probes(prepare(constant, sr))["pitch"]
    )


def test_prepare_trims_silence():
    sr = 24000
    silence = np.zeros(sr, dtype="float32")
    tone, _ = _synth_tone(seconds=0.5)
    x = np.concatenate([silence, tone, silence])
    trimmed = prepare(x, sr)
    assert len(trimmed) < len(x)
    assert len(trimmed) > 0


def test_prepare_accepts_a_clip_shorter_than_one_analysis_frame():
    x, sr = _synth_tone(seconds=0.01)
    assert len(prepare(x, sr)) == len(x)


def test_prepare_scales_to_a_fixed_level():
    sr = 24000
    quiet, _ = _synth_tone()
    loud = quiet * 10
    a = float(np.sqrt((prepare(quiet, sr) ** 2).mean()))
    b = float(np.sqrt((prepare(loud, sr) ** 2).mean()))
    assert abs(a - b) < 1e-4


@requires_recordings
@pytest.mark.parametrize("name", sorted(CACHED_PL))
def test_probes_reproduce_the_cached_values(name):
    """Moving the probes must not change the measurement."""
    import soundfile as sf

    path = NAT_DIR / name
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    values = probe_array(x[:, 0], sr)
    expected = CACHED_PL[name]
    for key, want in expected.items():
        assert values[key] == pytest.approx(want, abs=5e-3), key


def test_reference_comparison_is_signed():
    reference = build_reference([{name: 1.0 for name in PROBE_NAMES}])
    values = {name: 2.0 for name in PROBE_NAMES}
    deltas = compare_to_reference(values, reference)
    assert deltas["pitch"] == pytest.approx(1.0)
    assert deltas["rough"] == pytest.approx(1.0)


def test_reference_comparison_flags_a_missing_reference():
    reference = build_reference([{name: 1.0 for name in PROBE_NAMES}])
    reference.values["pitch"] = {"mean": float("nan"), "sd": 0.0, "min": 0.0, "max": 0.0, "n": 1}
    deltas = compare_to_reference({"pitch": 2.0}, reference)
    assert np.isnan(deltas["pitch"])


def test_reference_needs_rows():
    with pytest.raises(ValueError):
        build_reference([])


class _FakeSynth:
    """A synthesizer that returns a fixed tone, so the runner can be exercised
    without a model."""

    name = "fake"
    artifact_bytes = 1024

    def synth(self, text, lang):
        from ttseval.synth.base import SynthResult

        x, sr = _synth_tone()
        return SynthResult(
            pcm=x,
            sample_rate=sr,
            seconds_to_first_audio=0.01,
            seconds_total=0.02,
            notes="",
        )


class _FakeBackend:
    name = "fake-asr"

    def transcribe(self, pcm, sample_rate, lang):
        return "hello"


def test_a_matrix_run_records_the_probes_on_every_utterance(tmp_path, monkeypatch):
    import ttseval.matrix as matrix_module

    monkeypatch.setattr(matrix_module, "load_backend", lambda name: _FakeBackend())
    monkeypatch.setattr(matrix_module, "_load_mos", lambda device: None)

    db = tmp_path / "results.jsonl"
    out = tmp_path / "run"
    summary = run_matrix(
        _FakeSynth(),
        langs=["ca"],
        asr_names=["fake"],
        runtime="python",
        hardware="cpu",
        db=db,
        out_dir=out,
        suite_name="plain",
        max_utterances=1,
    )

    rows = [json.loads(line) for line in db.read_text().splitlines() if line.strip()]
    probes = [
        r
        for r in rows
        if r["metric"].startswith("naturalness/") and r["kind"] == "utterance"
    ]
    # Five signal probes per utterance, one utterance scored.
    assert len(probes) == 5
    assert {r["metric"] for r in probes} == {
        "naturalness/pitch",
        "naturalness/jumps",
        "naturalness/flutter",
        "naturalness/rough",
        "naturalness/high",
    }
    assert all(r["extra"]["scope"] == "diagnostic" for r in probes)

    assert "naturalness" in summary["languages"]["ca"]
    assert "naturalness/pitch" in summary["languages"]["ca"]["naturalness"]

    manifest = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines() if line.strip()]
    assert manifest
    assert set(manifest[0]["naturalness"]) == {
        "pitch",
        "jumps",
        "flutter",
        "rough",
        "high",
    }

def test_a_matrix_run_can_skip_the_probes_explicitly(tmp_path, monkeypatch):
    import ttseval.matrix as matrix_module

    monkeypatch.setattr(matrix_module, "load_backend", lambda name: _FakeBackend())
    monkeypatch.setattr(matrix_module, "_load_mos", lambda device: None)

    db = tmp_path / "results.jsonl"
    summary = run_matrix(
        _FakeSynth(),
        langs=["ca"],
        asr_names=["fake"],
        runtime="python",
        hardware="cpu",
        db=db,
        suite_name="plain",
        max_utterances=1,
        naturalness=False,
    )

    rows = [json.loads(line) for line in db.read_text().splitlines() if line.strip()]
    assert not [r for r in rows if r["metric"].startswith("naturalness/")]
    assert summary["languages"]["ca"]["naturalness"] == {}

