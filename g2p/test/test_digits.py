"""No pack may drop a number or read two numbers the same way: a voice would skip what it was asked to say."""

import pytest
from conftest import engine
from gato_build import languages

NUMBERS = [*"0123456789", "10", "11", "21", "100", "101", "1000", "2027", "1000000"]
PAIRS = [("12", "21"), ("1,5", "15"), ("3.14", "314"), ("007", "7"), ("-5", "5"), ("5%", "5"), ("5 €", "5"),
         ("5 $", "5"), ("21:30", "21"), ("03/05/2027", "2027"), ("3/4", "34")]


@pytest.mark.parametrize("language", languages())
def test_no_number_is_dropped(language: str) -> None:
    g = engine(language)
    read = [g.ipa(n).strip() for n in NUMBERS]
    assert [n for n, x in zip(NUMBERS, read) if not x] == [], "numbers read as nothing"
    assert [n for i, n in enumerate(NUMBERS) if read.index(read[i]) != i] == [], "numbers read like an earlier one"
    assert [(a, b) for a, b in PAIRS if g.ipa(a) == g.ipa(b)] == [], "texts read alike"
