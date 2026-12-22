"""Tests for the DB-backed M0 gate and hardened legacy summary gate."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from ttseval.gate import (
    DEFAULT_M0_GATE_CONFIG,
    classify_asr_family,
    evaluate_gate,
    evaluate_m0_gate,
    format_gate_report,
    load_gate_config,
    main as gate_main,
)
from ttseval.report import ResultRow, append_row
from ttseval.score import NORMALIZATION_VERSION
from ttseval.suite import load_suite


def _base_config() -> dict:
    return copy.deepcopy(load_gate_config(DEFAULT_M0_GATE_CONFIG))


def _write_complete_m0_db(
    db_path: Path,
    *,
    models: list[str] | None = None,
    metrics: list[str] | None = None,
    norm_version: str = NORMALIZATION_VERSION,
    lang: str = "en",
    drop_utterance_id: str | None = None,
    value_override: dict[tuple[str, str, str], float | None] | None = None,
    artifact_bytes: int | None = 123456,
    rtf: float | None = 0.08,
    timestamp: float = 1000.0,
) -> None:
    models = models if models is not None else [
        "kitten-pico",
        "kitten-nano",
        "phonon-31m",
        "pocket-tts",
        "piper",
    ]
    metrics = metrics if metrics is not None else [
        "wer/faster-whisper-small",
        "wer/qwen3-asr-0.6b",
    ]
    suite = load_suite(lang)
    for model in models:
        for metric in metrics:
            for utt in suite:
                if drop_utterance_id and utt.id == drop_utterance_id:
                    continue
                val: float | None = 0.05 if "faster-whisper" in metric else 0.08
                if value_override and (model, metric, utt.id) in value_override:
                    val = value_override[(model, metric, utt.id)]
                append_row(
                    ResultRow(
                        kind="utterance",
                        run_id=f"run-{model}",
                        model=model,
                        lang=lang,
                        timestamp=timestamp,
                        utterance_id=utt.id,
                        category=utt.category,
                        metric=metric,
                        value=val,
                        runtime="test",
                        hardware="mac",
                        extra={
                            "normalization_version": norm_version,
                            "artifact_bytes": artifact_bytes,
                            "rtf": rtf,
                        },
                    ),
                    db=db_path,
                )


def _check_map(report) -> dict:
    return {c.name: c for c in report.checks}


def test_default_config_loads_and_matches_current_normalization():
    cfg = load_gate_config()
    assert cfg["gate_id"] == "m0"
    assert cfg["schema_version"] == 1
    assert cfg["normalization"]["pinned_version"] == NORMALIZATION_VERSION
    assert cfg["asr"]["min_independent_families"] == 2
    assert cfg["models"]["min_distinct_models"] == 4
    assert "pocket-tts" in cfg["models"]["required_models"]
    assert "supertonic-3" in cfg["models"]["optional_models"]


def test_classify_asr_family_groups_whisper_variants_and_rejects_unknown():
    asr_cfg = load_gate_config()["asr"]
    assert classify_asr_family("wer/faster-whisper-small", asr_cfg) == "whisper"
    assert classify_asr_family("wer/whisper-large-v3", asr_cfg) == "whisper"
    assert classify_asr_family("wer/qwen3-asr-0.6b", asr_cfg) == "qwen"
    assert classify_asr_family("cer/qwen3-asr-1.7b", asr_cfg) == "qwen"
    assert classify_asr_family("wer/parakeet-tdt-0.6b", asr_cfg) == "parakeet"
    assert classify_asr_family("wer/canary-1b", asr_cfg) == "canary"
    assert classify_asr_family("wer/unknown-asr-v1", asr_cfg) is None


def test_m0_gate_passes_on_complete_fixture_db(tmp_path):
    db = tmp_path / "results.jsonl"
    _write_complete_m0_db(db)

    report = evaluate_m0_gate(db)
    checks = _check_map(report)
    assert report.passed, format_gate_report(report)
    assert checks["db_non_empty"].status == "pass"
    assert checks["normalization_pin_current"].status == "pass"
    assert checks["normalization_version_rows"].status == "pass"
    assert checks["metric_values"].status == "pass"
    assert checks["min_distinct_models"].status == "pass"
    assert checks["required_models"].status == "pass"
    assert checks["dual_asr_lane"].status == "pass"
    assert checks["suite_coverage"].status == "pass"
    assert checks["artifact_metadata"].status == "pass"
    # Advisory warnings stay non-blocking
    assert checks["category_coverage"].status == "warn"
    assert not checks["category_coverage"].blocking
    assert checks["published_wer_sanity"].status == "warn"
    assert not checks["published_wer_sanity"].blocking
    assert checks["multilingual_coverage"].status == "warn"
    assert not checks["multilingual_coverage"].blocking


def test_m0_gate_fails_on_missing_db(tmp_path):
    report = evaluate_m0_gate(tmp_path / "missing.jsonl")
    checks = _check_map(report)
    assert not report.passed
    assert checks["db_non_empty"].status == "fail"
    assert checks["normalization_version_rows"].status == "fail"
    assert checks["metric_values"].status == "fail"
    assert checks["min_distinct_models"].status == "fail"


def test_m0_gate_fails_on_too_few_models_and_missing_required_model(tmp_path):
    db = tmp_path / "results.jsonl"
    _write_complete_m0_db(db, models=["kitten-pico", "kitten-nano", "phonon-31m", "piper"])

    report = evaluate_m0_gate(db)
    checks = _check_map(report)
    assert not report.passed
    # Numeric floor of 4 is met...
    assert checks["min_distinct_models"].status == "pass"
    # ...but named required baseline pocket-tts is missing.
    assert checks["required_models"].status == "fail"
    assert "pocket-tts/en" in checks["required_models"].details["missing_cells"]

    db_small = tmp_path / "small.jsonl"
    _write_complete_m0_db(db_small, models=["piper", "kitten-pico"])
    report_small = evaluate_m0_gate(db_small)
    assert not report_small.passed
    assert _check_map(report_small)["min_distinct_models"].status == "fail"


def test_m0_gate_fails_on_single_asr_and_two_whisper_variants(tmp_path):
    db_single = tmp_path / "single.jsonl"
    _write_complete_m0_db(db_single, metrics=["wer/faster-whisper-small"])
    rep_single = evaluate_m0_gate(db_single)
    assert not rep_single.passed
    assert _check_map(rep_single)["dual_asr_lane"].status == "fail"

    # Two Whisper implementations must NOT satisfy two independent ASR families.
    db_two_whisper = tmp_path / "two_whisper.jsonl"
    _write_complete_m0_db(
        db_two_whisper,
        metrics=["wer/faster-whisper-small", "wer/whisper-large-v3"],
    )
    rep_whisper = evaluate_m0_gate(db_two_whisper)
    assert not rep_whisper.passed
    dual = _check_map(rep_whisper)["dual_asr_lane"]
    assert dual.status == "fail"
    assert all(fams == ["whisper"] for fams in dual.details["families_by_cell"].values())


def test_m0_gate_fails_on_unregistered_asr_backend(tmp_path):
    db = tmp_path / "unreg.jsonl"
    _write_complete_m0_db(db, metrics=["wer/faster-whisper-small", "wer/mystery-asr-1"])
    report = evaluate_m0_gate(db)
    assert not report.passed
    dual = _check_map(report)["dual_asr_lane"]
    assert dual.status == "fail"
    assert dual.details["unregistered_backends"]


def test_m0_gate_fails_on_stale_normalization_version_and_stale_pin(tmp_path):
    db = tmp_path / "stale_rows.jsonl"
    _write_complete_m0_db(db, norm_version="v2")
    report = evaluate_m0_gate(db)
    checks = _check_map(report)
    assert not report.passed
    assert checks["normalization_version_rows"].status == "fail"
    assert checks["normalization_version_rows"].details["other_versions"]["v2"] > 0
    assert checks["min_distinct_models"].details["any_version_models"] == [
        "kitten-nano",
        "kitten-pico",
        "phonon-31m",
        "piper",
        "pocket-tts",
    ]

    db_cur = tmp_path / "cur_rows.jsonl"
    _write_complete_m0_db(db_cur, norm_version=NORMALIZATION_VERSION)
    stale_cfg = _base_config()
    stale_cfg["normalization"]["pinned_version"] = "v2"
    report_stale_pin = evaluate_m0_gate(db_cur, config=stale_cfg)
    assert not report_stale_pin.passed
    assert _check_map(report_stale_pin)["normalization_pin_current"].status == "fail"


def test_m0_gate_fails_on_incomplete_suite_coverage(tmp_path):
    db = tmp_path / "partial.jsonl"
    first_utt = load_suite("en")[0].id
    _write_complete_m0_db(db, drop_utterance_id=first_utt)
    report = evaluate_m0_gate(db)
    checks = _check_map(report)
    assert not report.passed
    assert checks["suite_coverage"].status == "fail"
    assert any(first_utt in f for f in checks["suite_coverage"].details["failures"])


def test_m0_gate_fails_on_missing_or_non_finite_metric_values_and_metadata(tmp_path):
    first_utt = load_suite("en")[0].id
    db = tmp_path / "bad_val.jsonl"
    _write_complete_m0_db(
        db,
        value_override={("piper", "wer/faster-whisper-small", first_utt): None},
        artifact_bytes=0,
        rtf=None,
    )
    report = evaluate_m0_gate(db)
    checks = _check_map(report)
    assert not report.passed
    assert checks["metric_values"].status == "fail"
    assert checks["artifact_metadata"].status == "fail"


def test_m0_gate_gates_on_worse_asr_and_respects_data_thresholds(tmp_path):
    db = tmp_path / "thresh.jsonl"
    # faster-whisper scores 0.05, qwen3-asr scores 0.08 -> worse ASR is 0.08.
    _write_complete_m0_db(db)

    cfg_pass = _base_config()
    cfg_pass["metrics"]["max_mean_error"] = 0.09
    assert evaluate_m0_gate(db, config=cfg_pass).passed

    cfg_fail = _base_config()
    cfg_fail["metrics"]["max_mean_error"] = 0.07
    rep_fail = evaluate_m0_gate(db, config=cfg_fail)
    assert not rep_fail.passed
    thresh = _check_map(rep_fail)["metric_thresholds"]
    assert thresh.status == "fail"
    assert any("qwen3-asr-0.6b" in f for f in thresh.details["failures"])


def test_m0_gate_published_wer_sanity_when_enabled(tmp_path):
    db = tmp_path / "sanity.jsonl"
    _write_complete_m0_db(db)

    cfg = _base_config()
    cfg["published_wer_sanity"] = {
        "enabled": True,
        "ranges": {
            "kitten-pico": {"en": [0.0, 0.2]},
            "kitten-nano": {"en": [0.0, 0.2]},
            "phonon-31m": {"en": [0.0, 0.2]},
            "pocket-tts": {"en": [0.0, 0.2]},
            "piper": {"en": [0.0, 0.05]},  # worse-ASR mean 0.08 is outside
        },
    }
    report = evaluate_m0_gate(db, config=cfg)
    assert not report.passed
    sanity = _check_map(report)["published_wer_sanity"]
    assert sanity.status == "fail"
    assert sanity.blocking
    assert any("piper/en" in f for f in sanity.details["failures"])


def test_m0_gate_deduplicates_append_only_rows_by_latest_timestamp(tmp_path):
    db = tmp_path / "dedup.jsonl"
    first_utt = load_suite("en")[0].id
    _write_complete_m0_db(db, timestamp=100.0)
    # Append a newer row superseding a single utterance from 0.08 to 0.50.
    append_row(
        ResultRow(
            kind="utterance",
            run_id="run-piper",
            model="piper",
            lang="en",
            timestamp=200.0,
            utterance_id=first_utt,
            category=load_suite("en")[0].category,
            metric="wer/qwen3-asr-0.6b",
            value=0.50,
            extra={"normalization_version": NORMALIZATION_VERSION, "artifact_bytes": 123, "rtf": 0.1},
        ),
        db=db,
    )
    cfg = _base_config()
    cfg["metrics"]["max_worst_error"] = 0.20
    report = evaluate_m0_gate(db, config=cfg)
    assert not report.passed
    thresh = _check_map(report)["metric_thresholds"]
    assert thresh.status == "fail"
    assert any("piper/en: worst utterance 0.5000 > 0.2000" in f for f in thresh.details["failures"])


def test_m0_gate_cli_json_exit_codes(tmp_path, capsys):
    db = tmp_path / "results.jsonl"
    _write_complete_m0_db(db)
    rc_pass = gate_main(["--db", str(db), "--json"])
    assert rc_pass == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["gate_id"] == "m0"

    rc_fail = gate_main(["--db", str(tmp_path / "nope.jsonl"), "--json"])
    assert rc_fail == 1
    payload_fail = json.loads(capsys.readouterr().out)
    assert payload_fail["passed"] is False


def test_legacy_evaluate_gate_does_not_silently_skip_none_or_nan():
    summary = {
        "languages": {
            "en": {
                "metrics": {"wer/faster-whisper-small": {"n": 2, "mean": None, "max": math.nan}},
                "categories": {"numbers": {"wer/faster-whisper-small": {"n": 1, "mean": None}}},
            }
        }
    }
    res = evaluate_gate(summary, max_mean_error=0.5, max_category_error=0.5, max_worst_error=0.5)
    assert not res.passed
    assert len(res.failures) == 3
