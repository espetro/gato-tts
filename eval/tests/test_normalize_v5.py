"""Normalization v5: es/fr/de/ko spoken-number fold. Exact strings, not properties."""

from __future__ import annotations

import pytest

from ttseval.report import DEFAULT_DB, load_rows
from ttseval.score import NORMALIZATION_VERSION, error_rate, normalize


def n5(text: str, lang: str) -> str:
    return normalize(text, lang, version="v5")


def test_v5_is_opt_in():
    assert NORMALIZATION_VERSION == "v4"


def test_english_is_v4_unchanged():
    for row in load_rows(DEFAULT_DB):
        if row["kind"] == "utterance" and row["lang"] == "en":
            for key in ("reference", "hypothesis"):
                text = row["extra"][key]
                assert n5(text, "en") == normalize(text, "en", version="v4")
