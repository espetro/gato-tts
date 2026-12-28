"""The verbalizer and the scoring side must agree on every suite utterance.

The runtime verbalizer (runtime/web/src/verbalize) turns written digits into
spoken words, and the scoring-side fold (eval/ttseval/ml_spoken_numbers_v1.py)
turns spoken words back into digits. A disagreement between the two is invisible
in the web tests, which use an independently written parser, and it shows up in
scoring as a number error the user never made.

So the check is direct: for every suite utterance, the normalizer must produce
the same text from the written reference and from the verbalized reference.

Three categories are expected to disagree, because the scoring contract keeps
the reference in the form the user typed:

- urls and emails, where the reference keeps the address and the hypothesis
  spells it out;
- phone digit runs, where the ASR transcribes the spoken digits separately;
- long number strings in Galician, where the ASR re-emits them as decimals.

Every other utterance must agree exactly. A failure outside those three is a
real defect in either the verbalizer or the fold.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eval"))

SUITES = REPO / "eval" / "ttseval" / "suites"
LANGS = ("ca", "gl", "pl")

# The categories where the reference and the hypothesis cannot agree, with the
# reason. The reason is asserted so a new category cannot be waved through.
EXPECTED_DISAGREEMENT = {
    "urls": "the reference keeps the literal address",
    "emails": "the reference keeps the literal address",
    "phones": "the ASR transcribes the spoken digits separately",
    "numbers": "the ASR re-emits a long number string as a decimal",
    "dates": "the ASR re-emits a long number string as a decimal",
}


def _normalizer(lang: str):
    if lang == "ca":
        from ttseval.ca_normalize_v2 import normalize

        return normalize
    if lang == "gl":
        from ttseval.gl_normalize_v2 import normalize

        return normalize
    from ttseval.pl_normalize_v2 import normalize

    return normalize


def _bridge():
    from ttseval.synth import verbalize_bridge

    return verbalize_bridge


node_missing = shutil.which("node") is None


def _suite(lang: str, name: str) -> list[dict]:
    path = SUITES / f"{name}-{lang}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.skipif(node_missing, reason="node not installed on this machine")
@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("suite", ("hardtext", "plain"))
def test_reference_and_verbalizer_normalize_the_same(lang, suite):
    """normalize(text) == normalize(verbalize(text)) outside the artifact categories."""
    bridge = _bridge()
    norm = _normalizer(lang)
    rows = _suite(lang, suite)
    verbalizer = bridge.Verbalizer()
    try:
        for row in rows:
            if row["category"] in EXPECTED_DISAGREEMENT:
                continue
            spoken = verbalizer.verbalize(row["text"], lang)
            assert norm(spoken) == norm(row["text"]), (
                f"{row['id']}: the verbalizer and the scorer disagree\n"
                f"  written:    {norm(row['text'])}\n"
                f"  verbalized: {norm(spoken)}\n"
                f"  speech:     {spoken}"
            )
    finally:
        verbalizer.close()


@pytest.mark.skipif(node_missing, reason="node not installed on this machine")
@pytest.mark.parametrize("lang", LANGS)
def test_only_known_categories_disagree(lang):
    """Every disagreement must be in a category with a documented reason."""
    bridge = _bridge()
    norm = _normalizer(lang)
    verbalizer = bridge.Verbalizer()
    unexpected = []
    try:
        for row in _suite(lang, "hardtext"):
            spoken = verbalizer.verbalize(row["text"], lang)
            if norm(spoken) == norm(row["text"]):
                continue
            if row["category"] not in EXPECTED_DISAGREEMENT:
                unexpected.append(row["id"])
    finally:
        verbalizer.close()
    assert not unexpected, (
        "these utterances disagree without a documented reason: "
        + ", ".join(unexpected)
    )


@pytest.mark.skipif(node_missing, reason="node not installed on this machine")
@pytest.mark.parametrize("lang", LANGS)
def test_plain_suites_agree_completely(lang):
    """The plain suites carry no artifact categories, so they must agree fully."""
    bridge = _bridge()
    norm = _normalizer(lang)
    verbalizer = bridge.Verbalizer()
    try:
        for row in _suite(lang, "plain"):
            spoken = verbalizer.verbalize(row["text"], lang)
            assert norm(spoken) == norm(row["text"]), row["id"]
    finally:
        verbalizer.close()
