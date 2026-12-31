"""Round-trip and exact pins for the Catalan spoken-number fold.

The fixture lists [expected, spoken_words] pairs; every one must fold to its
canonical form. Tokens are built exactly as the engine builds them: one
("w", word) token per whitespace-separated word, with hyphenated forms split on
the hyphen, because Catalan writes "vint-i-dos" and "dos-cents" as single
orthographic words (eval/ttseval/ml_spoken_numbers_v1.py).
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.ml_spoken_numbers_v1 import fold_ca

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "numbers-ca.json.gz"


def _load():
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _tokens(words: str) -> list:
    """The engine's (kind, text) tokens for a run of words."""
    out = []
    for word in words.split():
        for part in word.split("-"):
            out.append(("w", part))
    return out


CASES = _load()


@pytest.mark.parametrize("expected,words", CASES, ids=[w for _, w in CASES])
def test_fold_round_trip(expected, words):
    assert fold_ca(_tokens(words)) == [("n", expected)]


def test_fixture_is_a_plain_list_of_pairs():
    assert CASES
    for row in CASES:
        assert isinstance(row, list) and len(row) == 2
        expected, words = row
        assert isinstance(expected, str) and expected
        assert isinstance(words, str) and words


# --- rules the fixture does not pin ------------------------------------------


@pytest.mark.parametrize("word", ["un", "una", "uns", "unes", "u"])
def test_article_never_folds_alone(word):
    assert fold_ca(_tokens(word)) == [("w", word)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("cent u", "101"),
        ("cent vint-i-un", "121"),
        ("dos-cents", "200"),
        ("dos-cents u", "201"),
        ("vint-i-un", "21"),
        ("vint-i-dos", "22"),
        ("trenta-tres", "33"),
    ],
)
def test_hyphenated_forms(words, expected):
    assert fold_ca(_tokens(words)) == [("n", expected)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("mil", "1000"),
        ("mil u", "1001"),
        ("dos mil", "2000"),
        ("cent mil", "100000"),
        ("un milió", "1000000"),
        ("dos milions", "2000000"),
        ("un milió u", "1000001"),
    ],
)
def test_scales(words, expected):
    assert fold_ca(_tokens(words)) == [("n", expected)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("zero coma cinc", "0.5"),
        ("tres coma catorze", "3.14"),
    ],
)
def test_decimals(words, expected):
    assert fold_ca(_tokens(words)) == [("n", expected)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("primer", "1"),
        ("segon", "2"),
        ("tercer", "3"),
        ("quart", "4"),
        ("cinquè", "5"),
        ("desè", "10"),
        ("vintè", "20"),
        ("centè", "100"),
    ],
)
def test_ordinals(words, expected):
    # Ordinals carry the "o" kind, not the "n" kind.
    assert fold_ca(_tokens(words)) == [("o", expected)]


@pytest.mark.parametrize("words", ["un segon", "dos segon", "tres segon"])
def test_segon_after_a_number_is_a_time_unit(words):
    # "dos segon" reads as two seconds, not the second ordinal: the ordinal
    # fold is suppressed once a number precedes it.
    result = fold_ca(_tokens(words))
    assert ("o", "2") not in result
    assert result[-1] == ("w", "segon")


def test_misformed_input_stays_words():
    # "quarentatre" is not a Catalan number word; it must not fold.
    assert fold_ca(_tokens("quarentatre")) == [("w", "quarentatre")]


@pytest.mark.parametrize(
    "words,expected",
    [
        # The feminine hundreds the verbalizer produces before a feminine noun.
        ("dos-centes", "200"),
        ("tres-centes", "300"),
        ("quatre-centes", "400"),
        ("cinc-centes", "500"),
        ("sis-centes", "600"),
        ("set-centes", "700"),
        ("vuit-centes", "800"),
        ("nou-centes", "900"),
        ("mil dos-centes quaranta-set", "1247"),
        ("cent", "100"),
        ("dos-cents", "200"),
    ],
)
def test_hundreds_accept_both_genders(words, expected):
    assert fold_ca(_tokens(words)) == [("n", expected)]
