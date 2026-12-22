"""Audio distance metrics for runtime parity. numpy only."""

from __future__ import annotations

import numpy as np

SR = 24000
N_FFT = 1024
HOP = 256
N_MELS = 80


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    pts = _mel_to_hz(np.linspace(_hz_to_mel(0), _hz_to_mel(sr / 2), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return fb


_FB = mel_filterbank()


def log_mel(pcm: np.ndarray) -> np.ndarray:
    x = np.pad(np.asarray(pcm, np.float64), (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 2
    return np.log10(np.maximum(spec @ _FB.T, 1e-10))  # frames x mels


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Distances between two waveforms. Length mismatch is reported, then the
    shorter length is used for the sample-domain and mel numbers."""
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    ma, mb = log_mel(a), log_mel(b)
    return {
        "len_diff": int(abs(len(a) - len(b))),
        "rel_l2": float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)),
        "mel_l1": float(np.mean(np.abs(ma - mb))),  # mean |log10 mel| difference
        "corr": float(np.corrcoef(a, b)[0, 1]) if n > 1 else 1.0,
    }
