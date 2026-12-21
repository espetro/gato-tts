"""Piper baseline adapter.

Piper is the quality floor of the baseline matrix: if our artifact cannot
beat VITS-class output, nothing else matters. The adapter shells out to a
piper binary so the harness has no ONNX dependency of its own. Timing is
wall clock of synthesis only, measured here rather than trusted from the
tool, because adapters never get to grade themselves.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult


class PiperSynth:
    name = "piper"
    languages = ["en"]

    def __init__(self, model_path: str | None = None, binary: str = "piper"):
        self.model_path = model_path
        self.binary = binary

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        if not self.model_path:
            raise ValueError("piper adapter needs piper:<model.onnx path>")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.wav"
            start = time.monotonic()
            proc = subprocess.run(
                [self.binary, "--model", self.model_path, "--output_file", str(out)],
                input=text,
                capture_output=True,
                text=True,
                timeout=120,
            )
            elapsed = time.monotonic() - start
            if proc.returncode != 0:
                raise RuntimeError(f"piper failed: {proc.stderr[-500:]}")
            pcm, rate = _read_wav(out)
        artifact = Path(self.model_path).stat().st_size if Path(self.model_path).exists() else None
        return SynthResult(
            pcm=pcm, sample_rate=rate, seconds_total=elapsed, artifact_bytes=artifact
        )


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, rate
