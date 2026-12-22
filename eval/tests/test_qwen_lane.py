"""Local qwen3 lane: process protocol, language pinning, transcribe command.

A stub worker stands in for the model; no torch or weights needed.
"""

import json
import sys

import numpy as np
import pytest

from ttseval.asr import qwen_subprocess_asr
from ttseval.asr.base import load_backend
from ttseval.matrix import _write_wav
from ttseval.transcribe import transcribe_run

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


def test_transcribe_run_skips_synthesis_failures(tmp_path, stub_worker):
    run = tmp_path / "run"
    (run / "audio").mkdir(parents=True)
    _write_wav(run / "audio" / "a.wav", np.zeros(160, np.float32), 16000)
    rows = [
        {"utterance_id": "a", "lang": "ko", "audio_path": "/elsewhere/audio/a.wav"},
        {"utterance_id": "b", "lang": "ko", "audio_path": None},
    ]
    (run / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, n = transcribe_run(run, "qwen3:0.6b")
    assert (out.name, n) == ("transcripts-qwen3-asr-0.6b.jsonl", 1)
    assert json.loads(out.read_text())["hypothesis"] == "Korean"
