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


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_normalizer_v5_dispatches(lang):
    # Without a fold module, the v2 normalizer falls back to v4 (v1) for these
    # languages, which lowercases and strips punctuation. This is correct
    # behavior before the fold lands and must not crash.
    text = "Hola, món!"
    result = normalize(text, lang, version="v5")
    assert result == "hola món"


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_normalizer_handles_digits_without_fold(lang):
    # Digits pass through v4 (v1) normalization: punctuation is stripped,
    # digits survive as text. The v5 fold module turns these into canonical
    # number form once it lands.
    text = "123 456"
    result = normalize(text, lang, version="v5")
    assert "123" in result or "456" in result


@pytest.mark.parametrize("lang", GATING_LANGS)
def test_suite_hashes_are_stable(lang):
    from ttseval.suite import suite_hash
    h1 = suite_hash(lang, suite="hardtext")
    h2 = suite_hash(lang, suite="hardtext")
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex
