"""Regression tests for training.searchratchet (frozen keep/discard evaluator).

The ratchet is the frozen-evaluator half of an autoresearch-style loop. Its
verdict logic is the thing that must not be editable by the search agent, so
it gets unit tests independent of any MPS run: the MPS scoring path is covered
by the assay scenario, not here.
"""

from __future__ import annotations

import json

import pytest

from training import searchratchet


def test_keep_on_strict_improvement(tmp_path, monkeypatch):
    cfg = tmp_path / "cand.json"
    cfg.write_text(json.dumps({"scope": "body"}))
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps({"heldout_loss_mean": 0.20}))

    monkeypatch.setattr(
        searchratchet,
        "_score_one",
        lambda c, d, s: {"heldout_loss_mean": 0.15, "heldout_loss_sd": 0.001,
                         "n_seeds": 1, "any_diverged": False, "quant_rel_err": 0.0,
                         "config": c, "seeds": s, "arms": []},
    )
    rc = searchratchet.main(["compare", str(cfg), "--incumbent", str(inc)])
    assert rc == 0


def test_discard_on_tie(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "cand.json"
    cfg.write_text(json.dumps({"scope": "body"}))
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps({"heldout_loss_mean": 0.20}))
    monkeypatch.setattr(
        searchratchet, "_score_one",
        lambda c, d, s: {"heldout_loss_mean": 0.20, "heldout_loss_sd": 0.0,
                         "n_seeds": 1, "any_diverged": False, "quant_rel_err": 0.0,
                         "config": c, "seeds": s, "arms": []},
    )
    searchratchet.main(["compare", str(cfg), "--incumbent", str(inc)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["verdict"] == "DISCARD"


def test_discard_on_divergence_even_if_lower(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "cand.json"
    cfg.write_text(json.dumps({"scope": "all"}))
    inc = tmp_path / "inc.json"
    inc.write_text(json.dumps({"heldout_loss_mean": 0.20}))
    monkeypatch.setattr(
        searchratchet, "_score_one",
        lambda c, d, s: {"heldout_loss_mean": 0.05, "heldout_loss_sd": 0.0,
                         "n_seeds": 1, "any_diverged": True, "quant_rel_err": 0.0,
                         "config": c, "seeds": s, "arms": []},
    )
    searchratchet.main(["compare", str(cfg), "--incumbent", str(inc)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["verdict"] == "DISCARD"


def test_score_exit_one_on_divergence(tmp_path, monkeypatch):
    cfg = tmp_path / "cand.json"
    cfg.write_text(json.dumps({"scope": "all"}))
    monkeypatch.setattr(
        searchratchet, "_score_one",
        lambda c, d, s: {"heldout_loss_mean": float("nan"), "heldout_loss_sd": 0.0,
                         "n_seeds": 0, "any_diverged": True, "quant_rel_err": 0.0,
                         "config": c, "seeds": s, "arms": []},
    )
    assert searchratchet.main(["score", str(cfg)]) == 1


def test_missing_config_is_operational_error():
    assert searchratchet.main(["score", "/nonexistent/nope.json"]) == 2
