"""Readings against a second opinion, and properties that hold for any number.

num2words (LGPL-2.1, used here only, never shipped) was written by other people from other sources than CLDR."""

import random
import re
import unicodedata

import pytest
from conftest import engine
from num2words import num2words

LANGUAGES = ("ca", "es")
SHAPES = ("{a}", "{a},{c:02d}", "{a} €", "{a},{c:02d} €", "{h}:{m:02d}", "{d:02d}/{mo:02d}/20{c:02d}", "-{a}", "+{a}", "{a}%", "{a} kg")


def numbers(seed: int) -> list[int]:
    r = random.Random(seed)
    edges = [10**k + d for k in range(1, 13) for d in (-1, 0, 1)]
    return sorted(set(range(1200)) | set(edges) | {r.randrange(10 ** r.randrange(4, 13)) for _ in range(3000)})


# Where num2words differs and we keep ours. Spanish shortens uno before mil and millones (treinta y un mil), which
# num2words does not. Catalan counts "u, vint-i-u" (CLDR); num2words says "un", which is the form before a noun.
THEIRS = {"es": ((r"veintiuno(?= mil| millones)", "veintiún"), (r"\buno(?= mil| millones)", "un")),
          "ca": ((r"-un$", "-u"), (r"(^| )un$", r"\1u"))}


def same(text: str, language: str = "") -> str:
    text = unicodedata.normalize("NFC", text.lower()).replace("’", "'")
    for pattern, to in THEIRS.get(language, ()):
        text = re.sub(pattern, to, text)
    return text


@pytest.mark.parametrize("language", LANGUAGES)
def test_cardinals_agree_with_num2words(language):
    g = engine(language)
    differ = [(n, g.words(str(n)), num2words(n, lang=language)) for n in numbers(1)]
    differ = [(n, ours, theirs) for n, ours, theirs in differ if same(ours) != same(theirs, language)]
    assert not differ, f"{len(differ)} readings differ, for example {differ[:8]}"


@pytest.mark.parametrize("language", LANGUAGES)
def test_nothing_stays_in_figures(language):
    g, r = engine(language), random.Random(2)
    left = []
    for _ in range(4000):
        shape = r.choice(SHAPES)
        text = shape.format(a=r.randrange(10 ** r.randrange(1, 10)), c=r.randrange(100), h=r.randrange(24), m=r.randrange(60), d=r.randrange(1, 29), mo=r.randrange(1, 13))
        said = g.words(text)
        if re.search(r"[\d€%+]", said) or not said.strip():
            left.append((text, said))
    assert not left, f"{len(left)} left, for example {left[:8]}"
