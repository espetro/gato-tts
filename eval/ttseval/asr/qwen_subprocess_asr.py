"""Local CPU Qwen3-ASR lane, served by a worker in an isolated venv.

Same models and metric names as the in-process `qwen:` backend, which stays
for remote GPU workers. The interpreter comes from TTSEVAL_QWEN_ASR_PYTHON,
else <repo>/.venv-qwen-asr (create it with ops/setup_qwen_asr_venv.sh).
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ttseval.asr.qwen_asr import MODELS, language_name

WORKER = Path(__file__).with_name("qwen_worker.py")
DEFAULT_PYTHON = Path(__file__).resolve().parents[3] / ".venv-qwen-asr" / "bin" / "python"


class QwenSubprocessASR:
    def __init__(self, model_path: str = MODELS["0.6b"], python: str | None = None):
        self.model_path = model_path
        self.python = python or os.environ.get("TTSEVAL_QWEN_ASR_PYTHON") or str(DEFAULT_PYTHON)
        self.name = f"qwen3-asr-{model_path.rsplit('-', 1)[-1].lower()}"
        self._proc: subprocess.Popen | None = None

    def _start(self) -> subprocess.Popen:
        if self._proc is None:
            if not Path(self.python).exists():
                raise RuntimeError(
                    f"qwen-asr interpreter not found: {self.python}; run ops/setup_qwen_asr_venv.sh "
                    "or set TTSEVAL_QWEN_ASR_PYTHON"
                )
            self._proc = subprocess.Popen(
                [self.python, "-I", str(WORKER), self.model_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                encoding="utf-8",
            )
            atexit.register(self.close)
            self._read()
        return self._proc

    def _read(self) -> dict:
        line = self._proc.stdout.readline()
        if not line:
            code = self._proc.wait()
            self._proc = None
            raise RuntimeError(f"qwen-asr worker exited with status {code}")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"qwen-asr worker: {response['error']}")
        return response

    def transcribe(self, pcm: np.ndarray, sample_rate: int, lang: str) -> str:
        language = language_name(lang)
        proc = self._start()
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio.npy"
            np.save(audio, pcm.astype(np.float32))
            request = {"audio": str(audio), "sample_rate": int(sample_rate), "language": language}
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            return self._read()["text"]

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
