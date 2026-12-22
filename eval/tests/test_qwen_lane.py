"""Local qwen3 lane: process protocol and language pinning.

A stub worker stands in for the model; no torch or weights needed.
"""

import sys

import numpy as np
import pytest

from ttseval.asr import qwen_subprocess_asr
from ttseval.asr.base import load_backend

STUB = """
import json, sys
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    print(json.dumps({"text": json.loads(line)["language"]}), flush=True)
"""


@pytest.fixture
def stub_worker(tmp_path, monkeypatch):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(qwen_subprocess_asr, "WORKER", stub)
    monkeypatch.setenv("TTSEVAL_QWEN_ASR_PYTHON", sys.executable)


@pytest.mark.parametrize("lang,language", [("es", "Spanish"), ("fr", "French"), ("de", "German"), ("ko", "Korean")])
def test_qwen3_lane_pins_language(stub_worker, lang, language):
    backend = load_backend("qwen3:0.6b")
    assert backend.name == "qwen3-asr-0.6b"
    assert backend.transcribe(np.zeros(160, np.float32), 16000, lang) == language
    backend.close()


def test_missing_interpreter_is_explicit(tmp_path):
    backend = qwen_subprocess_asr.QwenSubprocessASR(python=str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="setup_qwen_asr_venv"):
        backend.transcribe(np.zeros(160, np.float32), 16000, "ko")
