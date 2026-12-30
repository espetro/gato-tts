"""The cepstral post-filter: sharpening an over-smoothed spectral envelope at synthesis time.

The released packs decode straight to a waveform, so there is no cepstral layer inside the
exported graph to scale the way arXiv 2612.24460 scaled its own predictor's coefficients. The
zero-training analogue is a post-filter on the waveform itself, which is the same family of
instrument the vocoder literature has always used for the over-smoothing defect.

The mechanism, per frame: the log magnitude spectrum is the sum of a slowly varying envelope
(the formants) and a rapidly varying fine structure (the pitch harmonics and the frication).
A regression trained with a point-wise spectral loss returns the average of the envelopes that
fit the input, so the formant peaks are too shallow and the valleys too full. The filter takes
the cepstrum of the log magnitude, keeps only the low quefrencies that carry the envelope,
scales them by alpha, and applies the difference as a gain in the frequency domain with the
original phase untouched. Alpha 1.0 is the identity, alpha above 1.0 deepens the envelope's
modulation, which is what sharpening means. The zero quefrency term is left out entirely, so
loudness is not scaled, and the paper's own reading is that 1.25 is preferred and 1.5 is too
much, which is the range worth testing.
"""

from __future__ import annotations

import numpy as np

# 27 ms windows at 8 ms hops, the shape formant analysis has always used.
WINDOW = 640
HOP = 160
NFFT = 1024
# The envelope lives at low quefrency and the pitch harmonics above it. 80
# coefficients at 24 kHz is about 3.3 ms, comfortably below the shortest pitch
# period a voice produces, and it matches the resolution the paper calls coarse
# enough to be the envelope rather than the detail.
LIFTER = 80


def _cepstrum(logmag: np.ndarray) -> np.ndarray:
    return np.fft.irfft(logmag, axis=-1)


def sharpen_frame(
    magnitude: np.ndarray,
    alpha: float,
    lifter: int = LIFTER,
    valleys: float = 1.0,
) -> np.ndarray:
    """The multiplicative gain for one frame's magnitude spectrum.

    The returned gain has the same length as `magnitude` and is exactly 1.0
    everywhere when alpha is 1.0, because the scaled part is the envelope with
    its own mean removed. `valleys` is the fraction of the scaling applied to
    the negative half of the envelope deviation: 1.0 scales peaks and valleys
    symmetrically, 0.0 sharpens the formant peaks without deepening the
    valleys at all. The symmetric form is what the paper scaled inside its
    acoustic model, but a post-filter cannot regenerate excitation the way
    their decoder does, and the measurement showed the symmetric form
    attenuates the high-band frication energy that lives in the valleys of
    the tilted envelope.
    """
    eps = 1e-12
    logmag = np.log(np.maximum(magnitude, eps))
    c = _cepstrum(logmag)
    # Keep only the low-quefrency envelope coefficients, then remove the zero
    # quefrency term so the mean level does not move.
    env = np.zeros_like(c)
    n = min(lifter, c.shape[-1])
    env[..., 1:n] = c[..., 1:n]
    envelope = np.fft.rfft(env, n=(magnitude.shape[-1] - 1) * 2, axis=-1).real
    envelope = envelope - envelope.mean(axis=-1, keepdims=True)
    deviation = np.where(envelope > 0, envelope, envelope * valleys)
    return np.exp((alpha - 1.0) * deviation)


def postfilter(
    x: np.ndarray,
    sr: int,
    alpha: float,
    lifter: int = LIFTER,
    valleys: float = 1.0,
) -> np.ndarray:
    """Sharpen the spectral envelope of `x`, a mono float waveform.

    Alpha 1.0 returns the input essentially unchanged (perfect reconstruction
    up to the windowing), so it is the control arm of its own experiment.
    """
    if alpha == 1.0:
        return x.copy()
    if len(x) < WINDOW:
        return x.copy()
    from scipy.signal import stft, istft, windows

    win = windows.hann(WINDOW, sym=False)
    _, _, Z = stft(
        x, fs=sr, window=win, nperseg=WINDOW, noverlap=WINDOW - HOP,
        nfft=NFFT, padded=True, boundary="even",
    )
    gain = sharpen_frame(np.abs(Z).T, alpha, lifter, valleys).T
    _, out = istft(
        Z * gain, fs=sr, window=win, nperseg=WINDOW, noverlap=WINDOW - HOP,
        nfft=NFFT, input_onesided=True,
    )
    out = out[: len(x)]
    in_energy = float((x**2).sum())
    out_energy = float((out**2).sum())
    if out_energy > 0 and in_energy > 0:
        out = out * np.sqrt(in_energy / out_energy)
    if len(out) < len(x):
        out = np.concatenate([out, np.zeros(len(x) - len(out), out.dtype)])
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def envelope_spread(x: np.ndarray, sr: int) -> float:
    """How deep the envelope's modulation is, in dB, averaged over voiced frames.

    This is the statistic the over-smoothing diagnosis is about: the standard
    deviation of the low-quefrency log envelope across frequency, per frame,
    averaged over the frames that carry energy. It is a mechanism check rather
    than a quality score, because a recording and a flat synth can share every
    other measurement and still differ here.
    """
    from scipy.signal import stft, windows

    if len(x) < WINDOW:
        return 0.0
    win = windows.hann(WINDOW, sym=False)
    _, _, Z = stft(
        x, fs=sr, window=win, nperseg=WINDOW, noverlap=WINDOW - HOP,
        nfft=NFFT, padded=True, boundary="even",
    )
    mag = np.abs(Z).T
    logmag = np.log(np.maximum(mag, 1e-12))
    c = _cepstrum(logmag)
    env = np.zeros_like(c)
    n = min(LIFTER, c.shape[-1])
    env[..., 1:n] = c[..., 1:n]
    envelope = np.fft.rfft(env, n=NFFT, axis=-1).real
    energy = (mag**2).sum(axis=-1)
    voiced = energy > energy.max() * 0.01
    if not voiced.any():
        return 0.0
    spread = envelope[voiced].std(axis=-1) / np.log(10) * 20
    return float(spread.mean())
