"""faster-whisper backend: the local CPU-friendly Whisper lane.

Same Whisper model family as `whisper_asr.py` but served by CTranslate2
through the faster-whisper package, which runs int8 on CPU without torch.
This is the lane for local baseline runs where openai-whisper's torch
dependency is too heavy for the machine. It is still the Whisper family,
so scores are comparable to the `whisper:` backend modulo implementation
noise; keep both out of the same gated comparison without noting it.
"""

from __future__ import annotations

import numpy as np

from ttseval.asr.whisper_asr import _resample_linear

MODELS = {"tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"}


class FasterWhisperASR:
    def __init__(
        self,
        model_name: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.name = f"faster-whisper-{model_name}"
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int, lang: str) -> str:
        model = self._load()
        if sample_rate != 16000:
            pcm = _resample_linear(pcm, sample_rate, 16000)
        segments, _ = model.transcribe(
            pcm.astype(np.float32), language=lang, beam_size=self.beam_size
        )
        return " ".join(segment.text for segment in segments).strip()
