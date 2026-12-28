"""Smoke tests for the eval harness core. These run on any machine in
seconds and gate nothing on GPU or model downloads."""

import json

import numpy as np
import pytest

from ttseval.report import DEFAULT_DB, ResultRow, append_row, load_rows
from ttseval.score import error_rate, metric_name, normalize
from ttseval.suite import CATEGORIES, available_languages, load_suite


def test_all_suites_parse_and_have_categories():
    for lang in available_languages():
        suite = load_suite(lang)
        assert len(suite) >= 10, f"{lang} suite too thin: {len(suite)}"
        cats = {u.category for u in suite}
        assert cats <= set(CATEGORIES)
        assert "numbers" in cats and "longform" in cats, f"{lang} missing core categories"
        ids = [u.id for u in suite]
        assert len(ids) == len(set(ids)), f"duplicate ids in {lang}"


def test_suite_longform_is_actually_long():
    for lang in available_languages():
        for utt in load_suite(lang):
            if utt.category == "longform":
                assert len(utt.text) > 200, f"{utt.id} too short for longform"


def test_wer_zero_for_identical():
    assert error_rate("Hello world.", "hello world", "en") == 0.0


def test_cer_primary_for_korean():
    assert metric_name("ko") == "cer"
    assert metric_name("en") == "wer"
    assert error_rate("안녕하세요", "안녕하세요", "ko") == 0.0
    assert error_rate("안녕하세요", "안녕하세여", "ko") > 0.0


def test_normalization_handles_punctuation():
    assert normalize("Wait... you're serious?", "en") == "wait you're serious"


def test_report_roundtrip(tmp_path):
    db = tmp_path / "results.jsonl"
    append_row(ResultRow(kind="utterance", model="test", lang="en", value=0.5), db=db)
    rows = load_rows(db)
    assert len(rows) == 1
    assert rows[0]["model"] == "test"
    assert rows[0]["value"] == 0.5
    assert "checkpoint" not in rows[0]  # None fields dropped
    json.loads(db.read_text().strip())  # valid json


def test_asr_backend_specs_are_explicit_and_lazy():
    from ttseval.asr.base import load_backend

    whisper = load_backend("whisper:large-v3")
    assert whisper.name == "whisper-large-v3"
    qwen = load_backend("qwen:0.6b")
    assert qwen.name == "qwen3-asr-0.6b"
    assert qwen.model_path == "Qwen/Qwen3-ASR-0.6B"
    with pytest.raises(ValueError):
        load_backend("qwen:9b")


def test_default_db_is_inside_eval_tree():
    assert DEFAULT_DB.name == "results.jsonl"
    assert DEFAULT_DB.parent.name == "db"
    assert DEFAULT_DB.parent.parent.name == "eval"


def test_matrix_writes_linked_evidence_and_gate(tmp_path, monkeypatch):
    import numpy as np

    from ttseval.gate import evaluate_gate
    from ttseval.matrix import run_matrix
    from ttseval.synth.base import SynthResult

    reference = load_suite("en")[0].text

    class DummySynth:
        name = "dummy"
        languages = ["en"]

        def synth(self, text, lang, voice=None):
            return SynthResult(
                pcm=np.zeros(16000, dtype=np.float32),
                sample_rate=16000,
                seconds_to_first_audio=0.01,
                seconds_total=0.02,
                artifact_bytes=123,
            )

    class ExactASR:
        name = "exact-asr"

        def transcribe(self, pcm, sample_rate, lang):
            return reference

    class BadASR:
        name = "bad-asr"

        def transcribe(self, pcm, sample_rate, lang):
            return "completely different words"

    backends = {"exact": ExactASR(), "bad": BadASR()}
    monkeypatch.setattr("ttseval.matrix.load_backend", lambda name: backends[name])

    out_dir = tmp_path / "run"
    db = tmp_path / "results.jsonl"
    summary = run_matrix(
        DummySynth(),
        langs=["en"],
        asr_names=["exact", "bad"],
        runtime="test-runtime",
        hardware="test-hardware",
        db=db,
        max_utterances=1,
        out_dir=out_dir,
        run_id="test-run",
    )

    assert summary["run_id"] == "test-run"
    assert (out_dir / "run.json").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "manifest.jsonl").exists()
    assert (out_dir / "audio" / "dummy-en-numbers-001.wav").exists()

    manifest = [json.loads(line) for line in (out_dir / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 1
    assert manifest[0]["run_id"] == "test-run"
    assert len(manifest[0]["transcriptions"]) == 2

    rows = load_rows(db)
    # Two ASR utterance rows, five naturalness probe utterance rows, five
    # benchmark rows, two WER aggregate rows and five naturalness aggregate
    # rows.
    assert len(rows) == 23
    assert {row["run_id"] for row in rows} == {"test-run"}
    metrics = summary["languages"]["en"]["metrics"]
    assert metrics["wer/exact-asr"]["mean"] == 0.0
    assert metrics["wer/bad-asr"]["mean"] > 0.0
    assert "numbers" in summary["languages"]["en"]["categories"]
    # The naturalness probes ride along on every scored run, so a release
    # cannot ship with a collapsed pitch range unnoticed.
    assert "naturalness/pitch" in summary["languages"]["en"]["naturalness"]
    assert summary["languages"]["en"]["naturalness"]["naturalness/pitch"]["n"] == 1
    performance = summary["languages"]["en"]["performance"]
    assert performance["rtf"]["mean"] == pytest.approx(0.02)
    assert performance["artifact_bytes"]["mean"] == 123.0
    assert summary["config"]["normalization_version"] == "v5"
    assert len(summary["config"]["suite_hashes"]["en"]) == 64

    passing = evaluate_gate(summary, max_mean_error=10.0, max_category_error=10.0)
    assert passing.passed
    failing = evaluate_gate(summary, max_mean_error=0.01)
    assert not failing.passed
    assert any("bad-asr" in failure for failure in failing.failures)
    failing_worst = evaluate_gate(summary, max_worst_error=0.01)
    assert not failing_worst.passed
    assert any("worst" in failure for failure in failing_worst.failures)

    with pytest.raises(FileExistsError):
        run_matrix(
            DummySynth(),
            langs=["en"],
            asr_names=["exact"],
            runtime="test-runtime",
            hardware="test-hardware",
            db=db,
            max_utterances=1,
            out_dir=out_dir,
            run_id="test-run-repeated",
        )


def test_qwen_refuses_to_autodetect_language():
    from ttseval.asr.base import load_backend

    with pytest.raises(ValueError, match="no pinned language"):
        load_backend("qwen:0.6b").transcribe(np.zeros(160, np.float32), 16000, "xx")
