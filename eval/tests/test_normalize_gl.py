"""Round-trip and exact pins for the Galician spoken-number fold.

The fixture lists [expected_int, spoken_words] pairs; every one must fold to its
digits. Tokens are built exactly as the engine does: a `w` token per whitespace
word (see `_words` / `fold_numbers` in eval/ttseval/ml_spoken_numbers_v1.py).
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.ml_spoken_numbers_v1 import fold_gl

FIXTURES = Path(__file__).parent / "fixtures"


def _tokens(words: str) -> list:
    return [("w", w) for w in words.split()]


def _fixture() -> list:
    with gzip.open(FIXTURES / "numbers-gl.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def test_fixture_roundtrip():
    # 1 is excluded: "un"/"unha" alone are articles and never fold (same as es/fr/de).
    failures = [
        (n, words, fold_gl(_tokens(words)))
        for n, words in _fixture()
        if n != 1 and fold_gl(_tokens(words)) != [("n", str(n))]
    ]
    assert failures[:10] == []


@pytest.mark.parametrize("n,words", _fixture())
def test_each_entry(n, words):
    if n == 1:
        pytest.skip("article alone never folds")
    assert fold_gl(_tokens(words)) == [("n", str(n))]


def test_articles_never_fold_alone():
    for word in ("un", "unha", "uns", "unhas"):
        assert fold_gl(_tokens(word)) == [("w", word)]


def test_cen_never_takes_un():
    # "cen" = 100, "cen un" = 101 (never a fused "cen-un").
    assert fold_gl(_tokens("cen")) == [("n", "100")]
    assert fold_gl(_tokens("cen un")) == [("n", "101")]
    assert fold_gl(_tokens("cen vinte e un")) == [("n", "121")]


def test_decimal_coma():
    assert fold_gl(_tokens("cero coma cinco")) == [("n", "0.5")]
    assert fold_gl(_tokens("trinta e oito coma cinco")) == [("n", "38.5")]


def test_articles_fold_inside_scales():
    assert fold_gl(_tokens("un millón")) == [("n", "1000000")]
    assert fold_gl(_tokens("dous millóns")) == [("n", "2000000")]


def test_clock_time_drops_the_conjunction():
    # "ás nove e corenta e cinco" reads as the written "9:45", so the "e"
    # between the hour and the minute does not survive. Without the article
    # the two numbers stay separate: "nove e corenta e cinco" is ambiguous.
    assert fold_gl(_tokens("ás nove e corenta e cinco")) == [("w", "ás"), ("n", "9"), ("n", "45")]
    assert fold_gl(_tokens("nove e corenta e cinco")) == [("n", "9"), ("w", "e"), ("n", "45")]
