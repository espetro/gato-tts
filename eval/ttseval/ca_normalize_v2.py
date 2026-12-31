"""Catalan normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_ca

_ABBR = (
    # unspaced forms only when followed by whitespace, so emails (dra.x@y) stay intact
    (r"(?<![\w@./-])([ap])\. ?m\.?(?![\w@])", r"\1m"),
    (r"(?<![\w@./-])etc\.", "etcétera"),
)

CONFIG = LangConfig(
    plus_word="més",
    thousands_re=r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?(?![\d.]\d)(?![\d])",
    # Catalan ordinal abbreviations: 1r, 2n, 3r, 4t (masculine), 1ra, 2na, 3ra,
    # 4ta (feminine), 1er, 2on, 3er (apocope). The suffix is consumed, not
    # left behind. Longer suffixes come first so "na" wins over "n".
    ordinal_digits_re=r"(?<![\d.,])(?P<od>\d{1,3})(?:rta|nta|era|ona|rt|nt|ra|na|ta|er|on|r|n|t)(?![\w])",
    ordinal_words={
        "primer": 1, "primera": 1, "segon": 2, "segona": 2, "tercer": 3, "tercera": 3,
    },
    pre_subs=_ABBR,
    word_map={
        "dr": "doctor", "dra": "doctora", "sr": "senyor", "sra": "senyora", "srta": "senyoreta",
        "av": "avinguda", "avda": "avinguda", "ud": "vostè", "uds": "vostès",
        "núm": "número", "pàg": "pàgina", "aprox": "aproximadament",
        "euro": "euros", "dòlar": "dòlars", "ien": "iens", "lliura": "lliures",
    },
    currency_words={"€": "euros", "$": "dòlars", "¥": "iens", "£": "lliures"},
    time_dot_re=r"(?<![\d.,])(?P<dh>\d{1,2})\.(?P<dm>\d{2})(?![\d.,])",
    time_sep="",
    fold=fold_ca,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
