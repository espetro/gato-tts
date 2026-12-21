"""Whisper ASR backend, the primary cross-language round-trip recognizer.

Heavy imports live inside methods so the harness CLI stays fast for
tasks that do not need recognition. Model selection is explicit: the
stack document pins whisper-large-v3 as the primary ASR.
"""

from __future__ import annotations

import numpy as np


class WhisperASR:
    def __init__(self, model_name: str = "large-v3", device: str | None = None):
        self.name = f"whisper-{model_name}"
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            import whisper

            self._model = whisper.load_model(self.model_name, device=self.device)
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int, lang: str) -> str:
        model = self._load()
        if sample_rate != 16000:
            pcm = _resample_linear(pcm, sample_rate, 16000)
        result = model.transcribe(pcm.astype(np.float32), language=lang, fp16=False)
        return result["text"].strip()


def _resample_linear(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Linear resampler for eval-only use. ASR input quality here is not
    the measurement; consistency is. If this ever becomes the bottleneck,
    swap in resampy behind the same function."""
    duration = len(pcm) / src
    n_out = int(duration * dst)
    x_old = np.linspace(0, duration, num=len(pcm), endpoint=False)
    x_new = np.linspace(0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)
