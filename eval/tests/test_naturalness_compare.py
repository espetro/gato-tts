"""The paired naturalness comparison.

A naturalness claim has to carry the same evidence a WER claim does: a
paired delta over the same sentences, with an interval. The probes are
diagnostics rather than gates, but the comparison that reads them is what
decides whether a candidate moved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.ptq_compare import compare_naturalness, load_naturalness_values


def _write_run(path: Path, probes: list[dict], backend: str = "exact-asr") -> None:
    path.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in probes:
        manifest.append(
            {
                "run_id": path.name,
                "utterance_id": row["utterance_id"],
                "lang": "ca",
                "category": "prose",
                "reference": "text",
                "naturalness": row["naturalness"],
                "transcriptions": [
                    {"backend": backend, "metric": "wer", "metric_id": f"wer/{backend}",
                     "hypothesis": "text", "value": 0.0}
                ],
            }
        )
    (path / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest), encoding="utf-8"
    )


def test_naturalness_values_load_from_the_manifest(tmp_path):
    run = tmp_path / "run"
    _write_run(
        run,
        [
            {"utterance_id": "a", "naturalness": {"pitch": 2.0, "mos": 2.5}},
            {"utterance_id": "b", "naturalness": {"pitch": 3.0, "mos": 2.7}},
        ],
    )
    values = load_naturalness_values(run)
    assert values == {"a": {"pitch": 2.0, "mos": 2.5}, "b": {"pitch": 3.0, "mos": 2.7}}


def test_a_manifest_without_probes_loads_empty(tmp_path):
    run = tmp_path / "run"
    _write_run(run, [{"utterance_id": "a", "naturalness": {}}])
    assert load_naturalness_values(run) == {}


def test_paired_comparison_reports_a_delta_and_an_interval(tmp_path):
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    _write_run(
        base,
        [
            {"utterance_id": "a", "naturalness": {"pitch": 2.0}},
            {"utterance_id": "b", "naturalness": {"pitch": 4.0}},
        ],
    )
    _write_run(
        cand,
        [
            {"utterance_id": "a", "naturalness": {"pitch": 3.0}},
            {"utterance_id": "b", "naturalness": {"pitch": 6.0}},
        ],
    )
    result = compare_naturalness(base, cand)
    assert result["n_paired"] == 2
    stats = result["probes"]["pitch"]
    assert stats["baseline_mean"] == 3.0
    assert stats["candidate_mean"] == 4.5
    assert stats["delta_mean"] == 1.5
    assert stats["delta_ci95"][0] <= stats["delta_mean"] <= stats["delta_ci95"][1]
    assert stats["n_higher"] == 2
    assert stats["n_lower"] == 0


def test_paired_comparison_only_uses_shared_utterances(tmp_path):
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    _write_run(
        base,
        [
            {"utterance_id": "a", "naturalness": {"pitch": 2.0}},
            {"utterance_id": "b", "naturalness": {"pitch": 4.0}},
        ],
    )
    _write_run(cand, [{"utterance_id": "a", "naturalness": {"pitch": 3.0}}])
    result = compare_naturalness(base, cand)
    assert result["n_paired"] == 1
    assert result["probes"]["pitch"]["n"] == 1


def test_paired_comparison_of_disjoint_runs_is_empty(tmp_path):
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    _write_run(base, [{"utterance_id": "a", "naturalness": {"pitch": 2.0}}])
    _write_run(cand, [{"utterance_id": "z", "naturalness": {"pitch": 3.0}}])
    result = compare_naturalness(base, cand)
    assert result["n_paired"] == 0
    assert result["probes"] == {}
