"""Smoke tests for the eval harness core. These run on any machine in
seconds and gate nothing on GPU or model downloads."""

import json

import pytest

from ttseval.report import ResultRow, append_row, load_rows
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
