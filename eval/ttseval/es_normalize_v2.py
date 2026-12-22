"""Spanish normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_es

_ABBR = (
    # unspaced forms only when followed by whitespace, so emails (dra.x@y) stay intact
    (r"(?<![\w@./-])([ap])\. ?m\.?(?![\w@])", r"\1m"),
    (r"(?<![\w@./-])etc\.", "etcétera"),
)

CONFIG = LangConfig(
    plus_word="más",
    thousands_re=r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?(?![\d.]\d)(?![\d])",
    ordinal_digits_re=r"(?<![\d.,])(?P<od>\d{1,3})(?:\.?(?:er|º|ª|°)|\.(?:o|a))(?![\wº])",
    ordinal_words={
        "primero": 1, "primer": 1, "primera": 1, "tercero": 3, "tercer": 3, "tercera": 3,
    },
    pre_subs=_ABBR,
    word_map={
        "dr": "doctor", "dra": "doctora", "sr": "señor", "sra": "señora", "srta": "señorita",
        "av": "avenida", "avda": "avenida", "ud": "usted", "uds": "ustedes",
        "núm": "número", "pág": "página", "aprox": "aproximadamente",
        "euro": "euros", "dólar": "dólares", "yen": "yenes", "libra": "libras",
    },
    currency_words={"€": "euros", "$": "dólares", "¥": "yenes", "£": "libras"},
    time_dot_re=r"(?<![\d.,])(?P<dh>\d{1,2})\.(?P<dm>\d{2})(?![\d.,])",
    time_sep="",
    fold=fold_es,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
