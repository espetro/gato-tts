"""Phonon (gradium) adapter.

Phonon 31m-en is a 31M-param flow-matching TTS shipped as a GGUF checkpoint
(`model.q8.gguf`, Apache-2.0 weights per the model card, eval-only pending the
codec audit in docs/provenance-register.md). Upstream ships a standalone Rust
`ptts` CLI (MIT OR Apache-2.0) that wraps the checkpoint, tokenizer, default
voice and codec decoder; the macOS PyPI wheel has no arm64 build for recent
versions, so the adapter shells out to the release binary like the piper
adapter does. The binary's own `--lang` normalization (numbers, currency,
dates, urls, ...) is part of the model's intended front end and stays on.
Timing is wall clock of the subprocess, model load included, matching how the
piper adapter measures its binary.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult

_DEFAULT_MODEL = "hf://gradium/phonon-31m-en"
_CACHE_GLOB = os.path.expanduser("~/.cache/tiny-tts/ptts/*/ptts")


def _name_for(model: str) -> str:
    base = model.split("/")[-1].split("@")[0]
    if base.endswith("-en"):
        base = base[: -len("-en")]
    return base


def _find_binary() -> str:
    env = os.environ.get("TTSEVAL_PTTS_BIN")
    if env:
        return env
    import glob

    hits = sorted(glob.glob(_CACHE_GLOB))
    if hits:
        return hits[-1]
    found = shutil.which("ptts")
    if found:
        return found
    raise RuntimeError(
        "ptts binary not found; set TTSEVAL_PTTS_BIN or install the "
        "aarch64-apple-darwin release tarball under ~/.cache/tiny-tts/ptts/"
    )


def _artifact_bytes(model: str, quant: str) -> int | None:
    """Size of the GGUF weights file, resolved through the HF cache when the
    model is an hf:// repo; None for local dirs we cannot identify."""
    try:
        if model.startswith("hf://") or "/" in model:
            repo_id = model.removeprefix("hf://").split("@")[0]
            from huggingface_hub import hf_hub_download

            fname = {"q8": "model.q8.gguf", "q4k": "model.q4k.gguf"}.get(quant, "model.q8.gguf")
            return os.path.getsize(hf_hub_download(repo_id, fname))
        path = Path(model)
        if path.is_dir():
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return path.stat().st_size
    except Exception:
        return None


class PhononSynth:
    languages = ["en"]

    def __init__(
        self,
        model: str | None = None,
        binary: str | None = None,
        quant: str = "q8",
        voice: str | None = None,
    ):
        self.model = model or _DEFAULT_MODEL
        self.binary = binary or _find_binary()
        self.quant = quant
        self._voice = voice
        self.name = _name_for(self.model)
        self._artifact = _artifact_bytes(self.model, quant)

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.wav"
            cmd = [
                self.binary,
                "--lang", lang,
                "--quant", self.quant,
                "-o", str(out),
            ]
            if self.model != _DEFAULT_MODEL:
                cmd += ["--model", self.model]
            v = voice or self._voice
            if v:
                cmd += ["--voice", v]
            cmd.append(text)
            start = time.monotonic()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            elapsed = time.monotonic() - start
            if proc.returncode != 0:
                raise RuntimeError(f"ptts failed: {proc.stderr[-800:]}")
            pcm, rate = _read_wav(out)
        return SynthResult(
            pcm=pcm,
            sample_rate=rate,
            seconds_total=elapsed,
            artifact_bytes=self._artifact,
        )


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, rate
