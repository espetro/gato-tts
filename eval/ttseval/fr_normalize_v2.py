"""French normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_fr

CONFIG = LangConfig(
    plus_word="plus",
    thousands_re=r"[1-9]\d{0,2}(?: \d{3})+(?:,\d+)?(?!\d)",
    ordinal_digits_re=r"(?<![\d.,])(?P<od>\d{1,3})(?:er|re|ère|e|ème|è|nd|nde)(?![\w])",
    # every other ordinal is composed in the fold, so "vingt deuxième" stays one number
    ordinal_words={"premier": 1, "première": 1},
    pre_subs=(
        (r"(?<![\w@./-])etc\.", "et cetera"),
        (r"(?<=\d) ?heures?(?![\w])", " h"),
    ),
    word_map={
        "dr": "docteur", "pr": "professeur", "mme": "madame", "mlle": "mademoiselle",
        "av": "avenue", "bd": "boulevard", "euro": "euros", "dollar": "dollars", "yen": "yens", "livre": "livres",
    },
    currency_words={"€": "euros", "$": "dollars", "¥": "yens", "£": "livres"},
    time_h_re=r"(?<![\d.,])(?P<th>\d{1,2}) ?h(?: ?(?P<tm>\d{2}))?(?![\w])",
    time_dot_re=None,
    time_sep="h",
    split_apostrophe=True,
    fold=fold_fr,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
