"""The control-response probe: what does each control actually move?

The question behind it is whether human-sounding is configurable the way
emotion is. The honest way to answer is to measure the response rather than
argue about it, so this sweeps the controls a pack exposes and records what
moves.

Kitten's exported graph takes a 256-dim style vector and splits it in half.
Hybrid-voice measurements on the released Catalan pack (one half of the
vector transplanted between the female and male voices) show the first
half, `style[0:128]`, carrying the voice: the spectral envelope follows
the first-half donor decisively, and the pitch level leans after it as
voice identity. The second half, `style[128:256]`, carries the timing:
utterance duration follows the second-half donor almost exactly. So the
first half is timbre and the second is prosody, which is also how
`ops/pico/blend.py` builds the shipped voices. The pitch level is not a
clean prosody control: it is entangled with the voice half, so a hybrid
speaks nearer the pitch of the voice it sounds like. The graph also takes
a `speed` scalar. Those are the three controls this sweeps.

**How the style vector is swept matters.** Scaling the vector by a scalar
is not a control: it moves every dimension at once, including the ones the
model reads as absolute, and the response comes out non-monotonic and
meaningless. What a user can actually do is move one speaker's prosody onto
another's timbre, or the other way round, so the sweep interpolates between
the pack's own voices along one half of the style vector while holding the
other half fixed. That is a real control, it is the one the release cards
imply, and the question of whether it works is worth answering.

The result is a table: which control moves which measurement, by how much,
and whether the movement lands inside the human range for that language.
Where the answer is "not configurable", that is a finding worth more than a
feature, and this is where it gets recorded.

Nothing here is a gate. A control that moves nothing is not a defect, and a
control that moves a lot is not automatically good.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ttseval.naturalness import prepare, prosody_probes

# The style vector is split in half by the exported graph. Hybrid-voice
# transplants on the released Catalan pack measured the wiring: the first
# half carries the voice (timbre envelope decisively, pitch level through
# voice identity) and the second half carries the timing. The labels here
# follow that measurement; an earlier reading of the graph had them
# inverted, and the correction is recorded in docs/decisions.md.
PROSODY_SLICE = slice(128, 256)
TIMBRE_SLICE = slice(0, 128)

# The speed scalar's useful range. Below 1.0 the model speaks slower, above
# 1.0 faster. The exported packs accept anything positive, but the useful
# band is narrow and the ends are visibly broken.
SPEED_POINTS = (0.8, 0.9, 1.0, 1.1, 1.2)

# The blend weights for the style sweep. Zero is one voice, one is the other.
BLEND_POINTS = (0.0, 0.25, 0.5, 0.75, 1.0)

# `speech_rate` is the inverse of the clip length, so it depends on the text
# as much as on the voice. The reference recordings read different sentences
# than the sweep does, and there are no reference texts beside them, so this
# measurement cannot be compared content-matched against the reference
# distribution. It is reported as a response and excluded from the in-range
# label rather than being allowed to produce a false verdict.
CONTENT_DEPENDENT = ("speech_rate",)


@dataclass
class ControlPoint:
    """One point of a sweep, with everything measured at that point."""

    control: str
    value: float
    measurements: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "control": self.control,
            "value": self.value,
            "measurements": self.measurements,
        }


def _measure(pcm: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Everything this probe records at one point.

    The prosody probes come from the harness, so the numbers here are the
    same numbers a scored run carries. The rate and level are added because
    they are what the speed control is supposed to move.

    The level is measured on the raw signal, before `prepare` normalizes it,
    because a level that is pinned by construction would report a range of
    zero for a control that does change the loudness.
    """
    raw = np.asarray(pcm, dtype="float32")
    out = prosody_probes(prepare(raw, sample_rate))
    seconds = len(raw) / sample_rate
    out["speech_rate"] = 1.0 / seconds if seconds > 0 else 0.0
    out["rms"] = float(np.sqrt((raw**2).mean()) + 1e-12)
    return out


def blend_styles(
    base: np.ndarray,
    other: np.ndarray,
    control: str,
    weight: float,
) -> np.ndarray:
    """Interpolate one half of the style vector between two voices.

    `control` selects the half: "prosody" moves the first half and "timbre"
    moves the second. The other half stays at the base voice, so the sweep
    moves one thing at a time.
    """
    target = PROSODY_SLICE if control == "prosody" else TIMBRE_SLICE
    out = np.array(base, dtype=np.float32, copy=True)
    out[target] = (1.0 - weight) * base[target] + weight * other[target]
    return out


def sweep(
    speak,
    style: np.ndarray,
    other_style: np.ndarray,
    sample_rate: int,
    blend_points: tuple[float, ...] = BLEND_POINTS,
    speed_points: tuple[float, ...] = SPEED_POINTS,
) -> list[ControlPoint]:
    """Sweep every control and return one point per setting.

    `speak` takes a style vector and an optional speed and returns the
    waveform. The caller supplies it because synthesis lives in the adapter,
    not here: the probe must measure whatever the shipped pack actually
    produces.
    """
    points: list[ControlPoint] = []
    for control in ("prosody", "timbre"):
        for weight in blend_points:
            moved = blend_styles(style, other_style, control, weight)
            pcm = speak(moved)
            points.append(
                ControlPoint(
                    control=control,
                    value=weight,
                    measurements=_measure(pcm, sample_rate),
                )
            )
    for value in speed_points:
        pcm = speak(style, speed=value)
        points.append(
            ControlPoint(
                control="speed",
                value=value,
                measurements=_measure(pcm, sample_rate),
            )
        )
    return points


def summarize(points: list[ControlPoint]) -> dict:
    """The response table: how far each control moves each measurement.

    The reported quantity is the full range of the measurement across the
    sweep. A control that moves nothing produces a range of zero, which is
    the finding.
    """
    by_control: dict[str, list[ControlPoint]] = {}
    for p in points:
        by_control.setdefault(p.control, []).append(p)
    table: dict[str, dict[str, float]] = {}
    for control, group in by_control.items():
        names = set()
        for p in group:
            names |= set(p.measurements)
        table[control] = {}
        for name in sorted(names):
            values = [p.measurements[name] for p in group if name in p.measurements]
            if not values:
                continue
            table[control][name] = round(float(max(values) - min(values)), 4)
    return table


def monotonicity(points: list[ControlPoint], control: str, name: str) -> float | None:
    """How monotone a measurement is across a sweep, from 0 to 1.

    A control that moves a measurement but not in a predictable direction is
    not a control the user can use, so this is reported next to the range.
    """
    group = [p for p in points if p.control == control and name in p.measurements]
    group.sort(key=lambda p: p.value)
    values = [p.measurements[name] for p in group]
    if len(values) < 3:
        return None
    diffs = [b - a for a, b in zip(values, values[1:])]
    total = values[-1] - values[0]
    if abs(total) < 1e-9:
        return None
    same_sign = sum(1 for d in diffs if (d > 0) == (total > 0))
    return round(same_sign / len(diffs), 3)


def classify(
    points: list[ControlPoint],
    table: dict[str, dict[str, float]],
    reference: dict[str, dict[str, float]] | None = None,
    flat_threshold: float = 1e-6,
) -> dict[str, str]:
    """Label each control as moving something, moving nothing, or moving outside the human range.

    Without a reference distribution the only honest label is whether the
    control moves the measurement at all. With one, a control whose full
    range stays inside the human range is labelled `in-range`, and one that
    overshoots it is `out-of-range`.
    """
    labels: dict[str, str] = {}
    for control, moves in table.items():
        if not moves:
            labels[control] = "no-measurement"
            continue
        if max(moves.values()) <= flat_threshold:
            labels[control] = "flat"
            continue
        if not reference:
            labels[control] = "moves"
            continue
        group = [p for p in points if p.control == control]
        outside = []
        for name in moves:
            if name in CONTENT_DEPENDENT:
                continue
            ref = reference.get(name)
            if not ref or "min" not in ref or "max" not in ref:
                continue
            values = [p.measurements[name] for p in group if name in p.measurements]
            if values and (min(values) < ref["min"] or max(values) > ref["max"]):
                outside.append(name)
        labels[control] = "out-of-range" if outside else "in-range"
    return labels


def out_of_range(
    points: list[ControlPoint],
    reference: dict[str, dict[str, float]] | None,
) -> dict[str, list[dict]]:
    """Which measurement of which control left the human range, and by how much.

    A blanket "out of range" is not actionable, so each case records the
    swept range and the human range side by side.
    """
    if not reference:
        return {}
    result: dict[str, list[dict]] = {}
    for control in {p.control for p in points}:
        group = [p for p in points if p.control == control]
        cases = []
        for name in sorted({n for p in group for n in p.measurements}):
            if name in CONTENT_DEPENDENT:
                continue
            ref = reference.get(name)
            if not ref or "min" not in ref or "max" not in ref:
                continue
            values = [p.measurements[name] for p in group if name in p.measurements]
            if not values:
                continue
            lo, hi = min(values), max(values)
            if lo < ref["min"] or hi > ref["max"]:
                cases.append(
                    {
                        "measurement": name,
                        "swept": [round(lo, 4), round(hi, 4)],
                        "human": [round(ref["min"], 4), round(ref["max"], 4)],
                    }
                )
        if cases:
            result[control] = cases
    return result


def to_json(points: list[ControlPoint], reference: dict[str, dict[str, float]] | None = None) -> dict:
    table = summarize(points)
    monotonic = {}
    for control in table:
        for name in table[control]:
            value = monotonicity(points, control, name)
            if value is not None:
                monotonic.setdefault(control, {})[name] = value
    return {
        "points": [p.as_dict() for p in points],
        "response": table,
        "monotonicity": monotonic,
        "labels": classify(points, table, reference),
        "out_of_range": out_of_range(points, reference),
        "content_dependent": list(CONTENT_DEPENDENT),
    }


def save(points: list[ControlPoint], path: Path) -> dict:
    data = to_json(points)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data
