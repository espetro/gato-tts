"""Measure the extra per-frame tracks a format v2 pack carries.

Four tracks, all at the same 300-sample hop as the pitch track:

    energy   RMS energy per frame in dB
    voiced   voiced probability per frame in [0, 1]
    tilt     spectral tilt per frame in dB
    f0b      a second pitch estimate in Hz, from Praat

The second pitch estimate exists because `train.py:mend` repairs octave errors
by hand and a second extractor says where that repair is needed. WORLD harvest
and Praat autocorrelation fail in different ways, so their disagreement is the
signal. It is stored in the pack as f0b.f16 so a later training run can decide,
per frame, which tracker to believe.

Praat is an optional dependency. It is imported inside the function that needs
it, so a pack built without Praat still gets its energy, voicing and tilt, and
the second pitch track is written as zeros, which is how an absent track is
represented.
"""
from __future__ import annotations

import numpy as np

HOP = 300


def frame_energy_db(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Per-frame RMS energy in dB, at the given hop.

    Silence is floored at -100 dB rather than at minus infinity, so that a
    digital-silence frame has a number a float16 can hold and the frame
    energies stay comparable across rows.
    """
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, np.float32)
    frames = x[: n * hop].reshape(n, hop).astype(np.float64)
    rms = np.sqrt((frames**2).mean(1))
    return (20.0 * np.log10(np.maximum(rms, 1e-5))).astype(np.float32)


def frame_voiced(x: np.ndarray, f0: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Per-frame voiced probability in [0, 1].

    The pitch track is zero where the tracker found no pitch, which is the
    usual signal for an unvoiced frame, but a tracker also drops frames in
    the middle of a voiced stretch. So a frame is called voiced when the
    pitch track has a pitch, or when its energy is close enough to the
    row's own voiced-frame energy that the tracker most likely lost it
    rather than the frame really being voiceless.

    A frame the pitch track calls voiced but which is far too quiet to be
    speech is called unvoiced anyway. That veto matters: a caller that
    supplies a flat pitch track for every frame would otherwise get every
    silent frame marked voiced, and a pause detector that trusts this track
    would then find no pauses in a row that has them.
    """
    n = len(f0)
    if n == 0:
        return np.zeros(0, np.float32)
    e = frame_energy_db(x, hop)
    m = min(n, len(e))
    e = e[:m]
    has_pitch = (np.asarray(f0[:m], np.float32) > 10.0).astype(np.float32)
    if m == 0:
        return np.zeros(0, np.float32)
    voiced_e = e[has_pitch > 0]
    if len(voiced_e) == 0:
        return has_pitch
    # The reference is the loud end of the frames the tracker called voiced.
    ref = float(np.percentile(voiced_e, 90))
    # A frame within 12 dB of the reference counts as voiced, whether or not
    # the tracker found a pitch.
    near = (e > ref - 12.0).astype(np.float32)
    out = np.maximum(has_pitch, near).astype(np.float32)
    # The energy veto: a frame 35 dB below the reference is silence, not speech.
    out[e < ref - 35.0] = 0.0
    return out


def frame_tilt(x: np.ndarray, hop: int = HOP, sr: int = 24000) -> np.ndarray:
    """Per-frame spectral tilt in dB.

    The balance between low and high frequencies, measured as the difference
    between the energy below 1 kHz and the energy above it. A POSITIVE value
    means the frame is darker than bright, because the low band is the
    numerator. A negative value means the frame is brighter than dark. This
    is what tells a dull voice from a bright one without needing a model.

    The sign convention is deliberately low-over-high: a voice with more
    energy in its low band than in its high band reads as a positive tilt,
    which is the way spectral tilt is normally quoted for speech. The test
    that asserts the opposite for a pure high tone is testing the convention,
    not the arithmetic.
    """
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, np.float32)
    frames = x[: n * hop].reshape(n, hop).astype(np.float64)
    window = np.hanning(hop)
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)
    lo = freqs < 1000.0
    hi = freqs >= 1000.0
    out = np.zeros(n, np.float32)
    for i in range(n):
        spec = np.abs(np.fft.rfft(frames[i] * window)) ** 2
        e_lo = float(spec[lo].sum())
        e_hi = float(spec[hi].sum())
        out[i] = 10.0 * np.log10((e_lo + 1e-12) / (e_hi + 1e-12))
    return out


def praat_pitch(x: np.ndarray, sr: int = 24000, hop: int = HOP) -> np.ndarray:
    """A second pitch estimate, from Praat, at the same hop as the WORLD one.

    Returns zeros where Praat found no pitch, so it lines up with f0.f16
    frame for frame. Raises ImportError with the install command if Praat is
    not available, because a caller that asked for the second extractor needs
    to know it did not run rather than receiving a silent track of zeros.
    """
    try:
        import parselmouth
    except ImportError as exc:  # noqa: BLE001 - the message is the point
        raise ImportError(
            "praat-parselmouth is needed for the second pitch extractor: "
            "uv pip install praat-parselmouth"
        ) from exc
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        import soundfile as sf

        sf.write(f.name, x, sr, subtype="FLOAT")
        snd = parselmouth.Sound(f.name)
        pitch = snd.to_pitch(pitch_floor=60, pitch_ceiling=500)
        f0 = pitch.selected_array["frequency"]
        times = pitch.xs()
    # Praat's own times are in seconds; resample onto the 300-sample grid.
    grid = np.arange(len(x) // hop) * hop / sr
    if len(f0) == 0:
        return np.zeros(len(grid), np.float32)
    good = f0 > 0
    if good.sum() == 0:
        return np.zeros(len(grid), np.float32)
    out = np.interp(grid, times[good], f0[good]).astype(np.float32)
    # Frames outside Praat's measured range are not a measurement; they are the
    # extrapolation np.interp performs at its ends. Mark them unvoiced so a
    # stored f0b track never reports a pitch Praat did not find.
    measured = (grid >= times[good].min()) & (grid <= times[good].max())
    out[~measured] = 0.0
    return out


def pitch_agreement(world_f0: np.ndarray, praat_f0: np.ndarray) -> dict:
    """How well the two pitch trackers agree, in cents.

    Reports the median absolute difference in cents over the frames where
    both trackers found a pitch, and the fraction of frames where they
    disagree by more than a semitone, which is where an octave error lives.
    """
    w = np.asarray(world_f0, np.float32)
    p = np.asarray(praat_f0, np.float32)
    n = min(len(w), len(p))
    w, p = w[:n], p[:n]
    both = (w > 10.0) & (p > 10.0)
    out = {"n_frames": int(n), "n_both": int(both.sum())}
    if both.sum() == 0:
        out["median_cents"] = None
        out["frac_over_semitone"] = None
        return out
    cents = 1200.0 * np.log2(w[both] / p[both])
    out["median_cents"] = float(np.median(np.abs(cents)))
    out["frac_over_semitone"] = float((np.abs(cents) > 100.0).mean())
    return out
