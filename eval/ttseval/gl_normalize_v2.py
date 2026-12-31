"""Galician normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_gl

_ABBR = (
    # unspaced forms only when followed by whitespace, so emails (dra.x@y) stay intact
    (r"(?<![\w@./-])([ap])\. ?m\.?(?![\w@])", r"\1m"),
    (r"(?<![\w@./-])etc\.", "etc."),
)

CONFIG = LangConfig(
    plus_word="máis",
    thousands_re=r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?(?![\d.]\d)(?![\d])",
    # Galician writes both "1.º" and "1º", and the suffix is consumed so it
    # does not survive as a stray "º" token.
    ordinal_digits_re=r"(?<![\d.,])(?P<od>\d{1,3})\.?(?:º|ª|er|ra|ro|re)(?![\w])",
    ordinal_words={
        "primeiro": 1, "primeira": 1, "segundo": 2, "segunda": 2, "terceiro": 3, "terceira": 3,
    },
    pre_subs=_ABBR,
    word_map={
        "dr": "doutor", "dra": "doutora", "sr": "señor", "sra": "señora", "srta": "seniorita",
        "av": "avenida", "avda": "avenida", "ud": "vostede", "uds": "vostedes",
        "núm": "número", "páx": "páxina", "aprox": "aproximadamente",
        "euro": "euros", "dólar": "dólares", "ien": "ienes", "libra": "libras",
    },
    currency_words={"€": "euros", "$": "dólares", "¥": "ienes", "£": "libras"},
    time_dot_re=r"(?<![\d.,])(?P<dh>\d{1,2})\.(?P<dm>\d{2})(?![\d.,])",
    time_sep="",
    fold=fold_gl,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
