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
from pathlib import Path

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
        graph: str | None = None,
    ):
        repo_id = _REPOS.get(model_spec, model_spec)
        from kittenml.kittentts2_tiny import KittenTTS2Tiny

        self._model = KittenTTS2Tiny(repo_id, cache_dir=cache_dir, weights=weights)
        self._prepack = prepack
        self._graph = graph
        if graph:
            self._pin_graph(graph)
        if not prepack:
            self._disable_prepacking()
        self.repo_id = repo_id
        self.weights = weights
        self.name = _name_for(repo_id)
        self.languages = list(self._model.languages)
        self._voice = voice
        self._artifact = self._artifact_bytes("en")
        self._ort_seed: int | None = None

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
                    self._graph_path(path), so, **kw
                )

    def _artifact_bytes(self, lang: str) -> int | None:
        try:
            entry = self._model.config["languages"][lang]
            fname = self._model._model_files(entry)[self._model.weights]
            return os.path.getsize(self._graph_path(fname))
        except Exception:
            return None

    def seed_synthesis(self, seed: int, key: str) -> None:
        """Make this utterance's synthesis deterministic under `seed`.

        The exported Kitten graph injects Gaussian noise through a
        `RandomNormalLike` node, so an unseeded run of the same weights
        produces different audio every time. Without this hook a run
        labelled `seed: 42` is irreproducible, and any paired comparison
        between two quantization formats mixes the noise draw with the
        effect under test.

        ONNX Runtime's seed is a global stream that a session draws from,
        and it cannot be reset for a single run: calling `ort.set_seed`
        again before a run does not make the run reproducible, and
        `RunOptions` has no per-run seed in ONNX Runtime 1.32. A fresh
        session is the only thing that resets the stream, so the sessions
        are rebuilt for every utterance.

        The seed is derived from (seed, key) rather than from the seed
        alone, so each utterance draws its own noise and the result does
        not depend on suite order or on how many utterances ran before it.
        """
        import hashlib

        import onnxruntime as ort

        digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        value = int.from_bytes(digest[:4], "big")
        # The sessions must be rebuilt even when the seed value is unchanged.
        # The RNG is a global stream that advances on every run, so a session
        # that has already run this utterance would draw a different noise
        # realisation the second time. Rebuilding resets the stream.
        ort.set_seed(value)
        self._ort_seed = value
        self._rebuild_sessions()

    def _rebuild_sessions(self) -> None:
        """Drop the ONNX sessions so the next call rebuilds them under the new seed.

        `ort.set_seed` seeds the global RNG, and a session's random draws
        come from that global stream at run time, so the sessions have to be
        recreated for a new seed to take effect. The model files are
        already fetched at this point, so rebuilding costs no network.
        """
        import onnxruntime as ort

        sessions = getattr(self._model, "_sessions", None)
        if not sessions:
            return
        for path in list(sessions):
            entry = None
            for lang, cfg in self._model.config["languages"].items():
                if self._model._model_files(cfg)[self._model.weights] == path:
                    entry = cfg
                    break
            if entry is None:
                continue
            so = ort.SessionOptions()
            if getattr(self._model, "threads", None):
                so.intra_op_num_threads = self._model.threads
            if not getattr(self, "_prepack", True):
                so.add_session_config_entry("session.disable_prepacking", "1")
            kw = {} if getattr(self._model, "providers", None) is None else {"providers": self._model.providers}
            sessions[path] = ort.InferenceSession(self._graph_path(path), so, **kw)

    def _graph_path(self, path: str) -> str:
        """The file to load for a session key.

        A custom exported graph, when one was given, replaces the model's own
        file for the language it was exported for. The alternative is to
        inject a session into the model's cache, and that is a trap:
        `seed_synthesis` rebuilds the sessions from this path, so an injected
        session is silently replaced by the stock graph on the next seed. The
        two arms then produce bit-identical audio and the comparison measures
        nothing, without any error.
        """
        return getattr(self, "_graph", None) or self._model._fetch(path)

    def _pin_graph(self, graph: str) -> None:
        """Make the model load `graph` instead of its own ONNX file.

        `KittenTTS2Tiny._session` resolves its file through `_fetch`, so
        pinning `_fetch` is what makes a custom export stick through the
        model's own session creation, the adapter's rebuild, and the
        artifact-size reporting, without any of them needing to know about
        the override.

        A custom export is a single-language artifact, so the pin applies to
        the language it was exported for. The language is taken from the
        filename when it names one, and otherwise the pin applies to every
        language the model knows.
        """
        model = self._model
        original = model._fetch
        pinned = self._pinned_language(graph)

        def fetch(filename, _original=original):
            lang = self._language_of(filename)
            if lang is not None and (pinned is None or lang == pinned):
                return str(graph)
            return _original(filename)

        model._fetch = fetch

    @staticmethod
    def _language_of(filename: str) -> str | None:
        """The language code in an ONNX filename, e.g. `es` for `..._es_int4.onnx`."""
        if not str(filename).endswith(".onnx"):
            return None
        stem = Path(filename).stem
        for lang in ("en", "de", "es", "it", "pt", "ru", "hi", "fr"):
            if stem.endswith(f"_{lang}") or stem.endswith(f"_{lang}_int4"):
                return lang
        return None

    def _pinned_language(self, graph: str) -> str | None:
        """Which language a custom export is for, from its filename."""
        lang = self._language_of(Path(graph).name)
        if lang is None:
            # An export whose name does not carry a language code is a
            # single-language artifact, so it replaces the model's file for
            # the only language it will be asked to speak.
            langs = list(self._model.languages)
            return langs[0] if len(langs) == 1 else None
        return lang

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
