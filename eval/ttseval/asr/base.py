"""ASR backend protocol.

Two independent ASR systems are required for any gated result, so the
quirks of one recognizer do not become the target the model trains
against. Backends are lazy: importing this module must not pull torch,
whisper or any heavy dependency.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ASRBackend(Protocol):
    name: str

    def transcribe(self, pcm: np.ndarray, sample_rate: int, lang: str) -> str:
        """Transcribe mono float32 PCM. Implementations resample as needed."""
        ...


def load_backend(name: str) -> ASRBackend:
    if name == "whisper":
        from ttseval.asr.whisper_asr import WhisperASR

        return WhisperASR()
    raise ValueError(f"unknown ASR backend {name!r}; implemented: whisper")
