"""Kitten pico running in the project's WASM runtime (onnxruntime-web, driven under node).

The English frontend (G2P) is still upstream Python: it turns text into token
chunks. Everything from the token ids onward (voice style lookup, ONNX
inference in WASM, trim/fade/gap post-processing) is `runtime/web/src/core.mjs`,
the same module the browser worker uses. This adapter exists so the harness can
score the WASM runtime through the same ASR lane as the stock runtime.
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult

_ROOT = Path(__file__).resolve().parents[3]
_RUNTIME = _ROOT / "runtime"
_MODELS = {"int8": "kitten_tts_2_pico_en.onnx", "int4": "kitten_tts_2_pico_en_int4.onnx"}
GAP = int(0.15 * 24000)


class KittenWasmSynth:
    name = "kitten-pico-wasm"
    languages = ["en"]

    def __init__(self, weights: str = "int4", threads: str = "1", voice_fmt: str = "fp16"):
        from kittenml.kittentts2_tiny import KittenTTS2Tiny

        self.weights = weights
        self.name = f"kitten-pico-wasm-{weights}" + ("" if voice_fmt == "fp16" else f"-v{voice_fmt}")
        self._front = KittenTTS2Tiny("KittenML/kitten-tts-2-pico", weights=weights)
        art = _RUNTIME / "artifacts"
        self._model = art / _MODELS[weights]
        self._voice = art / f"voice_eleanor_en.{voice_fmt}.tvp"
        self._proc = subprocess.Popen(
            ["node", str(_RUNTIME / "web/src/node_worker.mjs"), str(self._model), str(self._voice), threads],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=_RUNTIME / "web",
        )
        ready = json.loads(self._proc.stdout.readline())
        assert ready.get("ready"), ready
        self._n = 0
        self._artifact = self._model.stat().st_size + self._voice.stat().st_size

    def token_chunks(self, text: str) -> list[list[int]]:
        return [self._front._tokens(ps) for ps in self._front.phonemize(text, "en")]

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        if lang != "en":
            raise ValueError("kitten-pico-wasm speaks en only")
        chunks = self.token_chunks(text)
        self._n += 1
        start = time.monotonic()
        self._proc.stdin.write(json.dumps({"id": self._n, "chunks": chunks}) + "\n")
        self._proc.stdin.flush()
        resp = json.loads(self._proc.stdout.readline())
        elapsed = time.monotonic() - start
        parts = [np.frombuffer(base64.b64decode(c["b64"]), dtype="<f4") for c in resp["chunks"]]
        out: list[np.ndarray] = []
        for p in parts:
            out += [p, np.zeros(GAP, dtype=np.float32)]
        pcm = np.concatenate(out[:-1]) if out else np.zeros(0, np.float32)
        return SynthResult(
            pcm=pcm, sample_rate=24000, seconds_to_first_audio=resp["first_ms"] / 1000,
            seconds_total=elapsed, artifact_bytes=self._artifact,
            notes={"runtime": "onnxruntime-web-wasm-node", "chunks": len(parts)},
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=10)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
