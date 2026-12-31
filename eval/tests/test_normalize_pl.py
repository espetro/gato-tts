"""Round-trip pins for the Polish spoken-number fold.

Every fixture pair folds to the expected digits. Tokens are built exactly the way
the engine builds them: one ("w", word) token per whitespace-separated word, with
the text already lowercased and NFC-normalized (eval/ttseval/ml_normalize_common_v2.py).
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.ml_spoken_numbers_v1 import fold_pl

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "numbers-pl.json.gz"


def _load():
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _tokens(words):
    """The engine's (kind, text) tokens for a run of words."""
    return [("w", w) for w in words.split()]


CASES = _load()


@pytest.mark.parametrize("expected,words", CASES, ids=[w for _, w in CASES])
def test_fold_round_trip(expected, words):
    assert fold_pl(_tokens(words)) == [("n", expected)]


def test_fixture_is_a_plain_list_of_pairs():
    assert CASES
    for row in CASES:
        assert isinstance(row, list) and len(row) == 2
        expected, words = row
        assert expected.isdigit()
        assert isinstance(words, str) and words


# --- rules the fixture does not pin ------------------------------------------


@pytest.mark.parametrize("word", ["jeden", "jedna", "jedno", "jednych", "jednym"])
def test_article_never_folds_alone(word):
    assert fold_pl(_tokens(word)) == [("w", word)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("sto", "100"),
        ("sto jeden", "101"),
        ("sto dwadzieścia jeden", "121"),
        ("tysiąc", "1000"),
        ("jeden tysiąc", "1000"),
        ("dwa tysiące", "2000"),
        ("pięć tysięcy", "5000"),
        ("dwa tysiące pięćset", "2500"),
        ("milion", "1000000"),
        ("jeden milion", "1000000"),
        ("dwa miliony", "2000000"),
        ("pięć milionów", "5000000"),
        ("trzydzieści trzy", "33"),
        ("dwadzieścia jeden", "21"),
    ],
)
def test_scale_and_composition(words, expected):
    assert fold_pl(_tokens(words)) == [("n", expected)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("zero przecinek pięć", "0.5"),
        ("trzy przecinek czternaście", "3.14"),
        ("tysiąc dwieście czterdzieści trzy", "1243"),
    ],
)
def test_decimal_and_long_scale(words, expected):
    assert fold_pl(_tokens(words)) == [("n", expected)]


@pytest.mark.parametrize(
    "words,expected",
    [
        ("pierwszy", "1"),
        ("drugi", "2"),
        ("trzeci", "3"),
        ("dziesiąty", "10"),
    ],
)
def test_ordinals(words, expected):
    assert fold_pl(_tokens(words)) == [("o", expected)]


def test_ordinal_after_number_is_a_time_unit():
    # "dwie drugie" reads as two seconds, not an ordinal
    assert fold_pl(_tokens("dwie drugie"))[0] == ("n", "2")


def test_misformed_input_stays_words():
    # "dziewięćdziewięć" is not a Polish number word; it must not fold
    assert fold_pl(_tokens("dziewięćdziewięć")) == [("w", "dziewięćdziewięć")]


@pytest.mark.parametrize(
    "words,expected",
    [
        # Long scale: 10^9 is a separate scale word, not a thousand millions.
        ("miliard", "1000000000"),
        ("dwa miliardy", "2000000000"),
        ("pięć miliardów", "5000000000"),
        ("miliard pięć", "1000000005"),
        ("dwa miliardy sto milionów dwieście", "2100000200"),
    ],
)
def test_billions_fold(words, expected):
    assert fold_pl(_tokens(words)) == [("n", expected)]


def test_repeated_scale_stays_visible():
    # A repeated scale word is not a well-formed number; the second one stays.
    assert fold_pl(_tokens("dwa miliony miliony"))[0] == ("n", "2000000")
