"""Tests for the verb: wrapper and the node verbalize bridge.

Golden file: eval/tests/fixtures/verbalize_golden.json pins the verbalizer
output for hardtext-derived inputs per language — any drift in the TS module
or the subprocess bridge fails loudly here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys_path_inserted = False


def _import_bridge():
    import sys

    global sys_path_inserted
    if not sys_path_inserted:
        sys.path.insert(0, str(REPO / "eval"))
        sys_path_inserted = True
    from ttseval.synth import verbalize_bridge

    return verbalize_bridge


node_missing = shutil.which("node") is None


@pytest.mark.skipif(node_missing, reason="node not installed on this machine")
def test_golden_file_parity():
    bridge = _import_bridge()
    golden = json.loads(
        (REPO / "eval/tests/fixtures/verbalize_golden.json").read_text())
    v = bridge.Verbalizer()
    try:
        for case in golden["cases"]:
            got = v.verbalize(case["text"], case["lang"])
            assert got == case["verbalized"], (
                f"verbalizer drift on {case['lang']}:{case['id']}\n"
                f"  expected: {case['verbalized']}\n"
                f"  got:      {got}"
            )
    finally:
        v.close()


def test_missing_node_fails_loudly(monkeypatch):
    bridge = _import_bridge()
    monkeypatch.setattr(bridge.shutil, "which", lambda name: None)
    with pytest.raises(bridge.VerbalizeError, match="node is required"):
        bridge.Verbalizer()


def test_missing_module_fails_loudly(monkeypatch):
    bridge = _import_bridge()
    monkeypatch.setattr(bridge, "REPO_ROOT", REPO / "nonexistent")
    with pytest.raises(bridge.VerbalizeError, match="verbalizer module missing"):
        bridge.Verbalizer(node="node")


@pytest.mark.skipif(node_missing, reason="node not installed on this machine")
def test_unknown_lang_fails_loudly():
    bridge = _import_bridge()
    v = bridge.Verbalizer()
    try:
        with pytest.raises(bridge.VerbalizeError, match="does not serve lang"):
            v.verbalize("hola", "xx")
    finally:
        v.close()


def test_verb_wrapper_delegates_with_verbalized_input():
    from dataclasses import dataclass, field

    import sys

    sys.path.insert(0, str(REPO / "eval"))
    import numpy as np
    from ttseval.synth.base import SynthResult, load_synthesizer
    from ttseval.synth.verb_adapter import VerbalizedSynth

    @dataclass
    class StubSynth:
        name: str = "stub"
        languages: list = field(default_factory=lambda: ["es"])
        seen: list = field(default_factory=list)

        def synth(self, text, lang, voice=None):
            self.seen.append((text, lang))
            return SynthResult(pcm=np.zeros(2400, dtype=np.float32), sample_rate=24000)

    inner = StubSynth()
    wrapper = VerbalizedSynth(inner)
    assert wrapper.name == "verb:stub"

    import unittest.mock as mock

    with mock.patch("ttseval.synth.verb_adapter.verbalize_text", return_value="VERBED") as m:
        result = wrapper.synth("1.247 artículos", "es")
    m.assert_called_once_with("1.247 artículos", "es")
    assert inner.seen == [("VERBED", "es")]
    assert result.notes["verbalized_input"] == "VERBED"
    assert result.notes["raw_input"] == "1.247 artículos"


def test_verb_spec_parses_in_load_synthesizer():
    import sys

    sys.path.insert(0, str(REPO / "eval"))
    from ttseval.synth.base import load_synthesizer

    with pytest.raises(ValueError, match="unknown synthesizer"):
        load_synthesizer("verb:nosuchkind:xyz")
    with pytest.raises(ValueError, match="requires an inner"):
        load_synthesizer("verb:")
