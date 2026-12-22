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
    # `languages` is set per-instance from the model config in __init__:
    # kitten-tts-2 ships en/de/es/it/pt/ru/hi/fr, and hardcoding ["en"] here
    # was the only thing gating the multilingual matrix lanes.

    def __init__(
        self,
        model_spec: str = "pico",
        weights: str = "int8",
        voice: str | None = None,
        cache_dir: str | None = None,
        prepack: bool = True,
    ):
        repo_id = _REPOS.get(model_spec, model_spec)
        from kittenml.kittentts2_tiny import KittenTTS2Tiny

        self._model = KittenTTS2Tiny(repo_id, cache_dir=cache_dir, weights=weights)
        if not prepack:
            self._disable_prepacking()
        self.repo_id = repo_id
        self.weights = weights
        self.name = _name_for(repo_id)
        self.languages = list(self._model.languages)
        self._voice = voice
        self._artifact = self._artifact_bytes("en")

    def _disable_prepacking(self) -> None:
        """Pre-create the ONNX session with GEMM prepacking off.

        onnxruntime >=1.32 prepacked GEMM kernels change fp32 results vs the
        unpacked path onnxruntime-web WASM uses; through kitten's LSTM duration
        predictor that flips Round() on logits within ~1e-3 of .5 and shifts a
        chunk by one duration unit (docs/research/2026-12-22-int8-ort-divergence.md).
        kittenml builds SessionOptions internally, so we pre-seed its session
        cache with an equivalent session before first use.
        """
        import onnxruntime as ort

        so = ort.SessionOptions()
        if self._model.threads:
            so.intra_op_num_threads = self._model.threads
        so.add_session_config_entry("session.disable_prepacking", "1")
        kw = {} if self._model.providers is None else {"providers": self._model.providers}
        for lang in self._model.languages:
            entry = self._model.config["languages"][lang]
            path = self._model._model_files(entry)[self._model.weights]
            if path not in self._model._sessions:
                self._model._sessions[path] = ort.InferenceSession(
                    self._model._fetch(path), so, **kw
                )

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
