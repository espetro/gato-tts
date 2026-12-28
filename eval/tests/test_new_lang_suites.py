"""Suite loading and normalization dispatch for ca/gl/pl (the gating languages).

These tests verify the suite files and the normalizer wiring independently of
the spoken-number fold modules, which are added separately. Number folding is
pinned by eval/tests/test_normalize_{ca,gl,pl}.py (fold_* round-trips).
"""

from __future__ import annotations

import pytest

from ttseval.score import normalize
from ttseval.suite import load_suite

GATING_LANGS = ("ca", "gl", "pl")


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_hardtext_suite_loads(lang):
    suite = load_suite(lang, suite="hardtext")
    assert len(suite) == 14
    cats = {u.category for u in suite}
    assert "numbers" in cats
    assert "longform" in cats
    assert "codemix" in cats
    for u in suite:
        assert u.lang == lang
        assert u.id.startswith(f"{lang}-")
        assert len(u.text) > 5


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_plain_suite_loads(lang):
    suite = load_suite(lang, suite="plain")
    assert len(suite) == 40
    assert all(u.category == "prose" for u in suite)
    for u in suite:
        assert u.lang == lang
        assert len(u.text) > 10


@pytest.mark.parametrize(
    "lang,text,expected",
    [
        ("ca", "Hola, món! dos mil", "hola món 2000"),
        ("gl", "Ola, mundo! dous mil", "ola mundo 2000"),
        ("pl", "Cześć, świecie! dwa tysiące", "cześć świecie 2000"),
    ],
)
def test_normalizer_v5_dispatches_to_the_language_fold(lang, text, expected):
    assert normalize(text, lang, version="v5") == expected


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_written_digits_pass_through_the_fold(lang):
    assert "123" in normalize("123 456", lang, version="v5")


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_suite_hashes_are_stable(lang):
    from ttseval.suite import suite_hash
    h1 = suite_hash(lang, suite="hardtext")
    h2 = suite_hash(lang, suite="hardtext")
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex
