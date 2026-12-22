"""Korean normalizer v1. See docs/normalization-multilingual-v1.md.

Scope, deliberately small (same discipline as es/fr/de v1): comma-thousands
grouping canonicalised (Korean uses Arabic numerals with comma thousands even
for 4-digit numbers), dot decimals, hyphenated phone digit groups joined,
currency symbols. Korean-specific facts: 원/달러/엔 are postpositive currency
words already in the right position, dates and times are hangul-marked
(년/월/일/시/분) identically on both sides, so no ordinal or time machinery is
needed. Spoken number words (Sino-Korean vs native) are out of scope, exactly
as the other v1 normalizers exclude spoken-number grammar: when the ASR writes
hangul number words where the reference has digits, that mismatch remains an
honest error until a later version.
"""

from __future__ import annotations

from .ml_normalize_common import LangConfig, normalize_with

CONFIG = LangConfig(
    plus_word="플러스",
    # Korean uses English-style comma thousands, including single-group 1,247.
    thousands_re=r"[1-9]\d{0,2}(?:\d{3})+(?:\.\d+)?",  # unused: ko thousands are comma-style, matched by en_thou
    comma_always_thousands=True,
    word_map={},
    currency_words={"₩": "원", "$": "달러", "¥": "엔", "€": "유로"},
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
