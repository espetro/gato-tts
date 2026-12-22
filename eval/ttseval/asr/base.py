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
    kind, _, arg = name.partition(":")
    if kind == "whisper":
        from ttseval.asr.whisper_asr import WhisperASR

        return WhisperASR(model_name=arg or "large-v3")
    if kind == "faster-whisper":
        from ttseval.asr.faster_whisper_asr import MODELS, FasterWhisperASR

        size = (arg or "small").lower()
        if size not in MODELS:
            raise ValueError(f"unknown faster-whisper size {size!r}; implemented: {', '.join(sorted(MODELS))}")
        return FasterWhisperASR(model_name=size)
    if kind == "qwen":
        from ttseval.asr.qwen_asr import MODELS, QwenASR

        size = (arg or "1.7b").lower()
        if size not in MODELS:
            raise ValueError(f"unknown qwen size {size!r}; implemented: {', '.join(sorted(MODELS))}")
        return QwenASR(model_path=MODELS[size])
    if kind == "qwen3":
        from ttseval.asr.qwen_asr import MODELS
        from ttseval.asr.qwen_subprocess_asr import QwenSubprocessASR

        size = (arg or "0.6b").lower()
        if size not in MODELS:
            raise ValueError(f"unknown qwen3 size {size!r}; implemented: {', '.join(sorted(MODELS))}")
        return QwenSubprocessASR(model_path=MODELS[size])
    raise ValueError(
        f"unknown ASR backend {name!r}; implemented: whisper[:size], faster-whisper[:size], qwen[:0.6b|1.7b], qwen3[:0.6b|1.7b]"
    )
