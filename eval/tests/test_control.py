"""The control-response probe.

The question the probe answers is whether the controls a pack exposes move
the speech in a way a user could use. These tests pin the parts that would
silently produce a wrong answer: the blend has to move one half of the style
vector while holding the other, the range has to reflect what actually moved,
and a flat control has to be reported as flat rather than as a small number.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ttseval.control import (
    PROSODY_SLICE,
    TIMBRE_SLICE,
    ControlPoint,
    blend_styles,
    classify,
    monotonicity,
    out_of_range,
    summarize,
    sweep,
    to_json,
)


def _style(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=256).astype(np.float32)


def test_the_style_vector_splits_in_half():
    # Hybrid-voice transplants measured the first half carrying the voice
    # and the second carrying the timing; the slices pin that wiring.
    assert PROSODY_SLICE == slice(128, 256)
    assert TIMBRE_SLICE == slice(0, 128)


def test_blending_moves_only_the_named_half():
    base, other = _style(1), _style(2)
    moved = blend_styles(base, other, "prosody", 0.5)
    assert np.allclose(moved[PROSODY_SLICE], 0.5 * base[PROSODY_SLICE] + 0.5 * other[PROSODY_SLICE])
    assert np.allclose(moved[TIMBRE_SLICE], base[TIMBRE_SLICE])


def test_blending_the_timbre_half_leaves_prosody_alone():
    base, other = _style(1), _style(2)
    moved = blend_styles(base, other, "timbre", 1.0)
    assert np.allclose(moved[PROSODY_SLICE], base[PROSODY_SLICE])
    assert np.allclose(moved[TIMBRE_SLICE], other[TIMBRE_SLICE])


def test_blend_endpoints_are_the_two_voices():
    base, other = _style(1), _style(2)
    assert np.allclose(blend_styles(base, other, "prosody", 0.0)[PROSODY_SLICE], base[PROSODY_SLICE])
    assert np.allclose(blend_styles(base, other, "prosody", 1.0)[PROSODY_SLICE], other[PROSODY_SLICE])


def test_sweep_covers_every_control():
    calls: list[tuple] = []

    def speak(style, speed: float = 1.0):
        calls.append((float(style[0]), speed))
        return np.zeros(2400, dtype=np.float32)

    points = sweep(speak, _style(1), _style(2), 24000)
    controls = {p.control for p in points}
    assert controls == {"prosody", "timbre", "speed"}
    # Five blend points for each half, five speed points.
    assert len([p for p in points if p.control == "prosody"]) == 5
    assert len([p for p in points if p.control == "timbre"]) == 5
    assert len([p for p in points if p.control == "speed"]) == 5


def test_the_speed_sweep_passes_the_speed_through():
    seen: list[float] = []

    def speak(style, speed: float = 1.0):
        seen.append(speed)
        return np.zeros(2400, dtype=np.float32)

    sweep(speak, _style(1), _style(2), 24000)
    assert sorted(set(seen)) == [0.8, 0.9, 1.0, 1.1, 1.2]


def test_summarize_reports_the_range():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 4.0}),
    ]
    table = summarize(points)
    assert table["speed"]["pitch"] == pytest.approx(2.0)


def test_a_flat_control_is_labelled_flat():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 2.0}),
    ]
    table = summarize(points)
    assert classify(points, table)["speed"] == "flat"


def test_a_moving_control_is_labelled_moving_without_a_reference():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 4.0}),
    ]
    table = summarize(points)
    assert classify(points, table)["speed"] == "moves"


def test_a_control_inside_the_human_range_is_in_range():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 4.0}),
    ]
    table = summarize(points)
    reference = {"pitch": {"min": 1.0, "max": 5.0}}
    assert classify(points, table, reference)["speed"] == "in-range"


def test_a_control_overshooting_the_human_range_is_out_of_range():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 9.0}),
    ]
    table = summarize(points)
    reference = {"pitch": {"min": 1.0, "max": 5.0}}
    assert classify(points, table, reference)["speed"] == "out-of-range"


def test_out_of_range_records_the_swept_and_human_ranges():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 9.0}),
    ]
    reference = {"pitch": {"min": 1.0, "max": 5.0}}
    cases = out_of_range(points, reference)
    assert cases["speed"][0]["measurement"] == "pitch"
    assert cases["speed"][0]["swept"] == [2.0, 9.0]
    assert cases["speed"][0]["human"] == [1.0, 5.0]


def test_a_content_dependent_measurement_does_not_produce_a_verdict():
    """speech_rate depends on the text, and the reference recordings read
    different sentences, so it must not drive the in-range label."""
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 2.0, "speech_rate": 0.5}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 2.0, "speech_rate": 0.6}),
    ]
    table = summarize(points)
    reference = {"pitch": {"min": 1.0, "max": 5.0}, "speech_rate": {"min": 0.1, "max": 0.3}}
    assert classify(points, table, reference)["speed"] == "in-range"
    cases = out_of_range(points, reference).get("speed", [])
    assert all(case["measurement"] != "speech_rate" for case in cases)


def test_monotonicity_is_one_for_a_clean_ramp():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 1.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.2, measurements={"pitch": 3.0}),
    ]
    assert monotonicity(points, "speed", "pitch") == 1.0


def test_monotonicity_is_low_for_a_non_monotone_response():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 1.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 3.0}),
        ControlPoint(control="speed", value=1.2, measurements={"pitch": 2.0}),
        ControlPoint(control="speed", value=1.3, measurements={"pitch": 4.0}),
        ControlPoint(control="speed", value=1.4, measurements={"pitch": 3.5}),
    ]
    assert monotonicity(points, "speed", "pitch") < 0.75


def test_to_json_carries_the_response_and_the_labels():
    points = [
        ControlPoint(control="speed", value=1.0, measurements={"pitch": 1.0}),
        ControlPoint(control="speed", value=1.1, measurements={"pitch": 3.0}),
    ]
    data = to_json(points)
    assert "response" in data
    assert "labels" in data
    assert "monotonicity" in data
    assert data["labels"]["speed"] == "moves"

def test_the_stored_gating_results_are_complete():
    """The control findings committed under eval/ttseval/control are evidence,
    so they must carry the measurements, labels and provenance the finding is
    read from rather than just a summary string."""
    import json

    root = Path(__file__).resolve().parents[1] / "ttseval" / "control"
    for lang in ("ca", "gl", "pl"):
        data = json.loads((root / f"{lang}.json").read_text(encoding="utf-8"))
        assert data["lang"] == lang
        assert data["reference"].endswith(f"references/{lang}.json")
        assert {p["control"] for p in data["points"]} == {"prosody", "timbre", "speed"}
        assert len(data["points"]) == 15
        assert set(data["labels"]) == {"prosody", "timbre", "speed"}
        assert "speech_rate" in data["content_dependent"]
        for point in data["points"]:
            for name in ("pitch", "jumps", "flutter", "rough", "high", "speech_rate", "rms"):
                assert name in point["measurements"], (lang, point["control"], point["value"], name)
