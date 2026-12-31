"""Qwen3-ASR backend, the independent non-Whisper round-trip recognizer.

The model and package are evaluation-only dependencies. They are large and
belong on the remote GPU eval worker, not in the shipping artifact or casual
local smoke tests. Imports are lazy so the rest of the harness stays small.
"""

from __future__ import annotations

import numpy as np

LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ko": "Korean",
    "pl": "Polish",
}

MODELS = {
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
}


def language_name(lang: str) -> str:
    """Suites are monolingual: pin the language, never let the model guess."""
    try:
        return LANGUAGE_NAMES[lang]
    except KeyError:
        raise ValueError(f"no pinned language for {lang!r}; known: {', '.join(LANGUAGE_NAMES)}") from None


class QwenASR:
    def __init__(
        self,
        model_path: str = MODELS["1.7b"],
        device_map: str = "cuda:0",
        dtype: str = "bfloat16",
        max_new_tokens: int = 1024,
    ):
        self.model_path = model_path
        self.device_map = device_map
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        size = model_path.rsplit("-", 1)[-1].lower()
        self.name = f"qwen3-asr-{size}"
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from qwen_asr import Qwen3ASRModel

            self._model = Qwen3ASRModel.from_pretrained(
                self.model_path,
                dtype=getattr(torch, self.dtype),
                device_map=self.device_map,
                max_inference_batch_size=1,
                max_new_tokens=self.max_new_tokens,
            )
        return self._model

    def transcribe(self, pcm: np.ndarray, sample_rate: int, lang: str) -> str:
        language = language_name(lang)
        model = self._load()
        results = model.transcribe(
            audio=(pcm.astype(np.float32), int(sample_rate)),
            language=language,
            return_time_stamps=False,
        )
        if not results:
            raise RuntimeError("qwen3-asr returned no transcription results")
        return results[0].text.strip()
