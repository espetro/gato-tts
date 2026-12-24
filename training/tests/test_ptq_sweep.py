"""Tests for the seeded PTQ sweep driver.

The sweep is the gate's engine: it runs every scope plus the fp32 baseline
at each seed through eval/ttseval and pairs the runs. Two things must hold
or the numbers are meaningless: the baseline is always present (a tax is a
difference from it), and the pairing uses the backend NAME the manifest
stores, not the CLI spec.
"""

from __future__ import annotations

import pytest

from training import ptq_sweep


def test_fp32_baseline_is_always_included_and_first():
    """A tax is a difference from the baseline, so it is never optional."""
    scopes = ptq_sweep.expand_scopes("transformer-body")
    assert scopes[0] == "fp32"
    assert "transformer-body" in scopes


def test_expand_scopes_all_includes_every_scope():
    scopes = ptq_sweep.expand_scopes("all")
    assert scopes[0] == "fp32"
    assert set(scopes) == set(ptq_sweep.SCOPES)


def test_expand_scopes_rejects_unknown_scope():
    with pytest.raises(ValueError, match="unknown scopes"):
        ptq_sweep.expand_scopes("not-a-scope")


def test_scope_table_covers_every_probe_scope():
    from training.ptq_probe import SCOPES as PROBE_SCOPES

    for scope in PROBE_SCOPES:
        assert scope in ptq_sweep.SCOPES


def test_backend_name_is_derived_from_the_cli_spec():
    """The manifest stores the backend NAME; the CLI takes a spec."""
    assert ptq_sweep.backend_name_from_spec("faster-whisper:small") == "faster-whisper-small"
    assert ptq_sweep.backend_name_from_spec("whisper:large-v3") == "whisper-large-v3"
    assert ptq_sweep.backend_name_from_spec("qwen3") == "qwen3"


def test_artifact_stems_are_distinct():
    stems = [stem for stem, _ in ptq_sweep.SCOPES.values() if stem]
    assert len(stems) == len(set(stems))


def test_main_rejects_unknown_scope():
    assert ptq_sweep.main(["--scopes", "not-a-scope"]) == 2
