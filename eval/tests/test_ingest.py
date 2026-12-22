"""Ingest glue coverage: external transcripts -> scored db rows.

The remote half (Kaggle kernel) is not tested here; this covers the join,
the metric naming, the normalization version plumbing and the aggregate
rows, all through the same append_row path the matrix uses.
"""

import json

import pytest

from ttseval.ingest import ingest_transcripts, load_transcripts
from ttseval.report import load_rows
from ttseval.suite import load_suite


def _make_run_dir(tmp_path):
    run_dir = tmp_path / "run"
    audio_dir = run_dir / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "dummy-en-numbers-001.wav").write_bytes(b"RIFF")
    (audio_dir / "dummy-en-numbers-002.wav").write_bytes(b"RIFF")
    utts = load_suite("en")[:2]
    manifest_rows = []
    for u in utts:
        manifest_rows.append({
            "run_id": "test-run",
            "utterance_id": u.id,
            "lang": "en",
            "category": u.category,
            "reference": u.text,
            "audio_path": str(audio_dir / f"dummy-{u.id}.wav"),
            "sample_rate": 16000,
            "synthesis": {"ttfa": None, "seconds_total": 0.1, "audio_seconds": 1.0, "rtf": 0.1, "artifact_bytes": 10, "notes": {}},
            "transcriptions": [],
        })
    (run_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in manifest_rows)
    )
    (run_dir / "run.json").write_text(json.dumps({
        "run_id": "test-run",
        "config": {
            "synth": "dummy", "langs": ["en"], "asr": [], "runtime": "test",
            "hardware": "test", "checkpoint": None, "quantization": None,
            "seed": None, "max_utterances": None, "normalization_version": "v1",
            "suite_hashes": {},
        },
    }))
    return run_dir, utts


def test_ingest_scores_transcripts_into_db(tmp_path):
    run_dir, utts = _make_run_dir(tmp_path)
    transcripts = tmp_path / "transcripts.jsonl"
    transcripts.write_text(
        json.dumps({"utterance_id": utts[0].id, "hypothesis": utts[0].text}) + "\n"
        + json.dumps({"utterance_id": utts[1].id, "hypothesis": "completely wrong words here"}) + "\n"
    )
    db = tmp_path / "results.jsonl"

    summary = ingest_transcripts(run_dir, transcripts, backend="qwen3-asr-0.6b", normalization_version="v2", db=db)

    assert summary["utterance_rows"] == 2
    assert summary["matched"] == 2
    rows = [r for r in load_rows(db) if r["kind"] == "utterance"]
    assert len(rows) == 2
    assert {r["metric"] for r in rows} == {"wer/qwen3-asr-0.6b"}
    assert all(r["run_id"] == "test-run" for r in rows)
    assert all(r["extra"]["normalization_version"] == "v2" for r in rows)
    assert all(r["extra"]["asr_backend"] == "qwen3-asr-0.6b" for r in rows)
    by_id = {r["utterance_id"]: r["value"] for r in rows}
    assert by_id[utts[0].id] == 0.0
    assert by_id[utts[1].id] > 0.0

    aggs = [r for r in load_rows(db) if r["kind"] == "aggregate"]
    lang_agg = [r for r in aggs if r.get("scope") is None and r.get("category") is None]
    # language-scope aggregate has extra.scope == "language"
    lang_rows = [r for r in aggs if r["extra"].get("scope") == "language"]
    cat_rows = [r for r in aggs if r["extra"].get("scope") == "category"]
    assert len(lang_rows) == 1 and lang_rows[0]["metric"] == "wer/qwen3-asr-0.6b"
    assert len(cat_rows) == 1
    assert lang_rows[0]["extra"]["normalization_version"] == "v2"
    expected_mean = sum(by_id.values()) / len(by_id)
    assert lang_rows[0]["value"] == pytest.approx(expected_mean)


def test_ingest_reports_missing_and_extra(tmp_path):
    run_dir, utts = _make_run_dir(tmp_path)
    transcripts = tmp_path / "transcripts.jsonl"
    transcripts.write_text(
        json.dumps({"utterance_id": utts[0].id, "hypothesis": utts[0].text}) + "\n"
        + json.dumps({"utterance_id": "en-nonexistent-999", "hypothesis": "ghost"}) + "\n"
    )
    db = tmp_path / "results.jsonl"

    summary = ingest_transcripts(run_dir, transcripts, backend="qwen3-asr-0.6b", normalization_version="v2", db=db)

    assert summary["utterance_rows"] == 1
    assert summary["missing_in_transcripts"] == [utts[1].id]
    assert summary["extra_in_transcripts"] == ["en-nonexistent-999"]


def test_load_transcripts_skips_blank_lines(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text('{"utterance_id": "a", "hypothesis": "x"}\n\n  \n')
    assert load_transcripts(p) == {"a": {"utterance_id": "a", "hypothesis": "x"}}
