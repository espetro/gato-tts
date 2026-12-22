"""Korean normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_ko

CONFIG = LangConfig(
    plus_word="플러스",
    # Korean uses English-style comma thousands, including single-group 1,247.
    thousands_re=r"[1-9]\d{0,2}(?:\d{3})+(?:\.\d+)?",  # unused: ko thousands are comma-style, matched by en_thou
    comma_always_thousands=True,
    word_map={},
    currency_words={"₩": "원", "$": "달러", "¥": "엔", "€": "유로"},
    fold=fold_ko,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
