"""Naturalness probes, inside the harness.

The probes here are the same measurements that lived in `ops/pico/natural.py`,
which computed them outside `eval/ttseval`. A release could therefore ship
with a collapsed pitch range and the harness would not have noticed, which
breaks the project rule that nothing grades itself.

Two rules keep these numbers honest:

1. A probe value means nothing on its own. UTMOS22 is trained mostly on
   English and arXiv 2609.13150 measured reference-free predictors at the
   human ceiling on artifact-rich speech and close to chance on clean
   synthetic speech. Absolute values do not compare across languages, and
   they do not compare across systems. Only same-language, same-sentence
   deltas count.
2. The probes are diagnostics, not gates. The shipping gate is paired
   listener preference, which no predictor can stand in for.

So the harness records the probes on every scored run, reports them against a
per-language reference distribution built from real human recordings, and
never thresholds them on an absolute value.

`ops/pico/natural.py` keeps its CLI for ad-hoc folder comparisons. It now
imports the measurement functions from here so the two cannot drift.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The measurement sample rate. Everything is resampled to it first, because
# the pitch and flutter probes assume a fixed frame geometry.
SAMPLE_RATE = 24000

# The probe names, in the order they are reported.
PROBE_NAMES = ("mos", "pitch", "jumps", "flutter", "rough", "high")

# Where the UTMOS22 predictor lives. It is MIT-licensed and registered in
# docs/provenance-register.md as accepted for evaluation. The probs are
# computed from the model's own values, never from a separate copy.
#
# The cache lives on whichever external volume is mounted. KeVagiBe was the
# first choice, but it is removable and the probe must not stop working when
# a drive is unplugged, so the search order tries the volumes in turn and the
# first directory that holds both the source and the weights wins.
_MOS_DIRS = (
    "/Volumes/sddhub/agents/cache/tiny-tts/mos",
    "/Volumes/KeVagiBe/agents/cache/tiny-tts/mos",
    "/Volumes/Sandisk/agents/cache/tiny-tts/mos",
)


def _find_mos_dir() -> Path:
    override = os.environ.get("MOS_DIR")
    if override:
        return Path(override)
    for candidate in _MOS_DIRS:
        path = Path(candidate)
        if (path / "utmos22_strong.pt").is_file() and any((path / "src").glob("SpeechMOS-*")):
            return path
    return Path(_MOS_DIRS[0])


MOS_DIR = _find_mos_dir()


class ProbeUnavailable(RuntimeError):
    """A probe could not run, and the reason is worth recording."""


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x[:, 0], sr


def prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """Normalize a waveform for the probes: one channel, 24 kHz, trimmed, scaled.

    The trim drops silence at both ends so that a long pause cannot dilute
    the pitch or flutter measurements, and the scale puts the signal at a
    fixed loudness so that `rough` and `high` are not level-dependent.
    """
    if sr != SAMPLE_RATE:
        import soxr

        x = soxr.resample(x, sr, SAMPLE_RATE)
    if len(x) == 0:
        return x
    e = np.sqrt((x[: len(x) // 480 * 480].reshape(-1, 480) ** 2).mean(1))
    on = np.flatnonzero(e > e.max() * 0.03)  # drop silence at both ends
    if len(on) == 0:
        return x
    x = x[on[0] * 480: (on[-1] + 1) * 480]
    return x * 0.07 / (np.sqrt((x**2).mean()) + 1e-9)


def prosody_probes(x: np.ndarray) -> dict[str, float]:
    """The five signal probes: pitch spread, pitch jumps, flutter, roughness, high band.

    These are the measurements from `ops/pico/natural.py`, moved here so that
    they run inside the harness path.
    """
    try:
        import pyworld
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ProbeUnavailable(f"pyworld is not installed: {exc}") from exc

    d = x.astype("float64")
    f0, t = pyworld.dio(d, SAMPLE_RATE, f0_floor=60, f0_ceil=500, frame_period=12.5)
    f0 = pyworld.stonemask(d, f0, t, SAMPLE_RATE)
    v = f0 > 0
    st = 12 * np.log2(np.where(v, f0, 1.0))
    both = v[1:] & v[:-1]
    jumps = (np.abs(np.diff(st))[both] > 3).sum() / (len(x) / SAMPLE_RATE)
    rough = []
    for i in np.flatnonzero(v):
        p, c = int(SAMPLE_RATE / f0[i]), int(t[i] * SAMPLE_RATE)
        a, b = x[max(0, c - p): c], x[c: c + p]
        if len(a) == len(b) == p:
            r = float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-9))
            rough.append(r < 0.76)  # 0.76 = 5 dB harmonic-to-noise
    n = len(x) // 120
    env = np.log(np.sqrt((x[: n * 120].reshape(-1, 120) ** 2).mean(1)) + 3e-3)
    m = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(n))) ** 2
    hz = np.fft.rfftfreq(n, 0.005)

    def band(s, f, lo, hi):
        return s[(f >= lo) & (f < hi)].sum() + 1e-12

    s, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
    return {
        "pitch": float(st[v].std()) if v.any() else 0.0,
        "jumps": float(jumps),
        "flutter": float(10 * np.log10(band(m, hz, 12, 40) / band(m, hz, 2, 8))),
        "rough": float(np.mean(rough)) if rough else 0.0,
        "high": float(10 * np.log10(band(s, f, 6000, 12000) / band(s, f, 300, 3000))),
    }


class MosPredictor:
    """UTMOS22 strong, loaded once and reused.

    The predictor is a separate model from the system under test, so it is
    an independent instrument rather than a self-grade: it never saw the
    synthesis pipeline and it was trained on VoiceMOS 2022.
    """

    def __init__(self, mos_dir: Path = MOS_DIR, device: str = "cpu"):
        import torch

        self._torch = torch
        src = next((mos_dir / "src").glob("SpeechMOS-*"), None)
        if src is None:
            raise ProbeUnavailable(f"no SpeechMOS source under {mos_dir / 'src'}")
        weights = mos_dir / "utmos22_strong.pt"
        if not weights.exists():
            raise ProbeUnavailable(f"no UTMOS22 weights at {weights}")
        import sys

        path = str(src)
        if path not in sys.path:
            sys.path.insert(0, path)
        from speechmos.utmos22.strong.model import UTMOS22Strong

        net = UTMOS22Strong()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self._net = net.eval().to(device)
        self._device = device

    def score(self, x: np.ndarray) -> float:
        torch = self._torch
        with torch.inference_mode():
            return float(self._net(torch.from_numpy(x)[None].to(self._device), SAMPLE_RATE))


def probe_array(x: np.ndarray, sr: int, mos: "MosPredictor | None" = None) -> dict[str, float]:
    """Run every probe on one waveform.

    `mos` may be None to skip the UTMOS22 measurement, which is the case when
    the predictor is unavailable. The signal probes always run.
    """
    prepared = prepare(x, sr)
    out = prosody_probes(prepared)
    if mos is not None:
        out["mos"] = mos.score(prepared)
    return out


def probe_file(path: Path, mos: "MosPredictor | None" = None) -> dict[str, float]:
    x, sr = _read_audio(Path(path))
    return probe_array(x, sr, mos)


@dataclass
class Reference:
    """A per-language reference distribution built from real human recordings.

    The distribution is the yardstick a probe value is read against. It is
    not a threshold: a candidate pack is compared with the incumbent pack on
    the same sentences, and both are read against this only to say which
    direction they moved.

    Each probe carries its mean and its spread, so a reader can tell a
    candidate that sits inside the human range from one that sits outside.
    """

    lang: str
    n: int
    values: dict[str, dict[str, float]]

    def mean(self, name: str) -> float | None:
        entry = self.values.get(name)
        if entry is None:
            return None
        if isinstance(entry, dict):
            return entry.get("mean")
        return float(entry)

    def as_dict(self) -> dict:
        return {"lang": self.lang, "n": self.n, "values": self.values}


def build_reference(rows: list[dict]) -> Reference:
    """Build a reference distribution from rows of {probe: value}."""
    if not rows:
        raise ValueError("cannot build a reference from zero rows")
    values = {}
    for name in PROBE_NAMES:
        got = [float(r[name]) for r in rows if r.get(name) is not None]
        if not got:
            continue
        arr = np.array(got)
        values[name] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": len(arr),
        }
    return Reference(lang="", n=len(rows), values=values)


def load_reference(path: Path) -> Reference:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Reference(
        lang=data.get("lang", ""),
        n=int(data.get("n", 0)),
        values={k: dict(v) for k, v in data.get("values", {}).items()},
    )


def compare_to_reference(values: dict[str, float], reference: Reference) -> dict[str, float]:
    """The signed distance of each probe from the reference distribution.

    This is a direction, not a verdict. A negative pitch distance means the
    candidate's pitch spread is below the human reference, which is the
    collapse the probes exist to catch.
    """
    out = {}
    for name, value in values.items():
        ref = reference.mean(name)
        if ref is None or ref != ref:  # missing or NaN reference
            out[name] = float("nan")
            continue
        out[name] = float(value) - float(ref)
    return out
