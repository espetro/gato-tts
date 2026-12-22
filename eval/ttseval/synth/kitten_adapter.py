"""KittenTTS 2 pico/nano adapter.

KittenTTS 2 tiny models are per-language ONNX graphs (int8 default, int4
optional) plus npz voice packs and a bundled English G2P (misaki lexicon,
CMUdict, small BART fallback). The adapter uses the upstream `kittenml`
package's ONNX path in-process; only the files for the requested language,
backend and weight format are downloaded. Heavy dependencies (torch,
transformers for the BART G2P, spacy + en_core_web_sm for misaki) are imported
lazily so the harness stays light unless this adapter is selected.
"""

from __future__ import annotations

import os
import time

import numpy as np

from ttseval.synth.base import SynthResult

_REPOS = {
    "pico": "KittenML/kitten-tts-2-pico",
    "nano": "KittenML/kitten-tts-2-nano",
    "mini": "KittenML/kitten-tts-2-mini",
}


def _name_for(repo_id: str) -> str:
    base = repo_id.split("/")[-1]
    for prefix in ("kitten-tts-2-", "kitten-tts-"):
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    return f"kitten-{base}"


class KittenSynth:
    name = "kitten"
    languages = ["en"]

    def __init__(
        self,
        model_spec: str = "pico",
        weights: str = "int8",
        voice: str | None = None,
        cache_dir: str | None = None,
    ):
        repo_id = _REPOS.get(model_spec, model_spec)
        from kittenml.kittentts2_tiny import KittenTTS2Tiny

        self._model = KittenTTS2Tiny(repo_id, cache_dir=cache_dir, weights=weights)
        self.repo_id = repo_id
        self.weights = weights
        self.name = _name_for(repo_id)
        self._voice = voice
        self._artifact = self._artifact_bytes("en")

    def _artifact_bytes(self, lang: str) -> int | None:
        try:
            entry = self._model.config["languages"][lang]
            fname = self._model._model_files(entry)[self._model.weights]
            return os.path.getsize(self._model._fetch(fname))
        except Exception:
            return None

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        if lang not in self._model.languages:
            raise ValueError(f"{self.name} does not speak {lang!r}")
        start = time.monotonic()
        audio = self._model.generate(text, voice=voice or self._voice, language=lang)
        elapsed = time.monotonic() - start
        pcm = np.asarray(audio, dtype=np.float32)
        return SynthResult(
            pcm=pcm,
            sample_rate=int(self._model.sample_rate),
            seconds_total=elapsed,
            artifact_bytes=self._artifact,
        )
