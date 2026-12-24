"""Tests for the paired run comparison used by the int4 PTQ gate.

The comparison is what turns "the quantized run scored worse" into an
attributable delta, so its statistics and its comparability checks are pinned
here rather than trusted by inspection.
"""

from __future__ import annotations

import json

import pytest

from training import ptq_compare


def _write_run(root, name, config, rows):
    run = root / name
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"config": config}))
    with (run / "manifest.jsonl").open("w") as f:
        for uid, category, values in rows:
            f.write(
                json.dumps(
                    {
                        "run_id": name,
                        "utterance_id": uid,
                        "category": category,
                        "transcriptions": [
                            {"backend": backend, "value": v} for backend, v in values.items()
                        ],
                    }
                )
                + "\n"
            )
    return run


@pytest.fixture
def paired_runs(tmp_path):
    config = {
        "suite_hashes": {"es": "abc"},
        "normalization_version": "v5",
        "asr": ["faster-whisper-small"],
        "langs": ["es"],
        "seed": 42,
    }
    base = _write_run(
        tmp_path,
        "base",
        config,
        [
            ("a", "numbers", {"faster-whisper-small": 0.0}),
            ("b", "numbers", {"faster-whisper-small": 0.5}),
            ("c", "dates", {"faster-whisper-small": 0.25}),
        ],
    )
    cand = _write_run(
        tmp_path,
        "cand",
        config,
        [
            ("a", "numbers", {"faster-whisper-small": 0.5}),
            ("b", "numbers", {"faster-whisper-small": 0.5}),
            ("c", "dates", {"faster-whisper-small": 0.75}),
        ],
    )
    return base, cand


def test_paired_delta_and_counts(paired_runs):
    base, cand = paired_runs
    result = ptq_compare.compare(base, cand)
    assert result["n_paired"] == 3
    # baseline (0 + .5 + .25)/3 = .25; candidate (.5 + .5 + .75)/3 = .5833
    assert result["baseline_mean"] == pytest.approx(0.25, abs=1e-4)
    assert result["candidate_mean"] == pytest.approx(0.5833, abs=1e-4)
    assert result["delta_mean"] == pytest.approx(0.3333, abs=1e-4)
    assert result["n_worse"] == 2
    assert result["n_better"] == 0
    assert result["n_tie"] == 1


def test_per_category_breakdown(paired_runs):
    base, cand = paired_runs
    result = ptq_compare.compare(base, cand)
    assert result["categories"]["numbers"]["n"] == 2
    assert result["categories"]["numbers"]["delta"] == pytest.approx(0.25, abs=1e-4)
    assert result["categories"]["dates"]["delta"] == pytest.approx(0.5, abs=1e-4)


def test_comparable_runs_produce_no_warnings(paired_runs):
    base, cand = paired_runs
    assert ptq_compare._check_comparable(base, cand) == []


def test_seed_mismatch_is_flagged(tmp_path, paired_runs):
    base, cand = paired_runs
    config = json.loads((cand / "run.json").read_text())["config"]
    config["seed"] = 43
    (cand / "run.json").write_text(json.dumps({"config": config}))
    problems = ptq_compare._check_comparable(base, cand)
    assert any("seed differs" in p for p in problems)


def test_normalization_mismatch_is_flagged(tmp_path, paired_runs):
    base, cand = paired_runs
    config = json.loads((cand / "run.json").read_text())["config"]
    config["normalization_version"] = "v4"
    (cand / "run.json").write_text(json.dumps({"config": config}))
    problems = ptq_compare._check_comparable(base, cand)
    assert any("normalization_version differs" in p for p in problems)


def test_sign_test_all_worse_is_significant():
    # 10 of 10 moving in one direction has p = 2 * 1/1024
    assert ptq_compare._sign_test(10, 0) == pytest.approx(2 / 1024, rel=1e-6)


def test_sign_test_balanced_is_not_significant():
    assert ptq_compare._sign_test(5, 5) == pytest.approx(1.0, rel=1e-6)


def test_sign_test_no_ties_only():
    assert ptq_compare._sign_test(0, 0) == 1.0


def test_missing_utterances_are_reported(tmp_path):
    config = {"suite_hashes": {}, "normalization_version": "v5",
              "asr": ["faster-whisper-small"], "langs": ["es"], "seed": 42}
    base = _write_run(tmp_path, "b", config,
                      [("a", "c", {"faster-whisper-small": 0.0}),
                       ("b", "c", {"faster-whisper-small": 0.1})])
    cand = _write_run(tmp_path, "c", config,
                      [("a", "c", {"faster-whisper-small": 0.2})])
    result = ptq_compare.compare(base, cand)
    assert result["n_paired"] == 1
    assert result["missing_utterances"] == ["b"]
