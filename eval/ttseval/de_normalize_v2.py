"""German normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_de

_MONTHS = (
    "januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember"
)
_ORD_NOUNS = "platz|mal|stock|klasse|teil|jahrhundert|weltkrieg"

_ORD_STEMS = {
    "erst": 1, "zweit": 2, "dritt": 3, "viert": 4, "fünft": 5, "sechst": 6,
    "siebt": 7, "acht": 8, "neunt": 9, "zehnt": 10,
}
_ORD_WORDS = {
    stem + ending: n
    for stem, n in _ORD_STEMS.items()
    for ending in ("e", "er", "en", "es", "em")
}

# 11..31, eszett already folded
_ORD_HIGH_STEMS = {
    "elft": 11, "zwölft": 12, "dreizehnt": 13, "vierzehnt": 14, "fünfzehnt": 15,
    "sechzehnt": 16, "siebzehnt": 17, "achtzehnt": 18, "neunzehnt": 19, "zwanzigst": 20,
    **{
        f"{unit}undzwanzigst": 20 + n
        for n, unit in enumerate(
            ("ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"), 1
        )
    },
    "dreissigst": 30, "einunddreissigst": 31,
}
_ORD_WORDS.update(
    {stem + ending: n for stem, n in _ORD_HIGH_STEMS.items() for ending in ("e", "er", "en", "es", "em")}
)

CONFIG = LangConfig(
    plus_word="plus",
    thousands_re=r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?(?![\d.]\d)(?![\d])",
    ordinal_digits_re=rf"(?<![\d.,])(?P<od>\d{{1,2}})\.(?=\s+(?:{_MONTHS}|{_ORD_NOUNS})\b)",
    ordinal_words=_ORD_WORDS,
    pre_subs=(
        (r"(?<![\w@./-])z\. ?b\.", "zum beispiel"),
        (r"(?<![\w@./-])d\. ?h\.", "das heisst"),
        (r"(?<![\w@./-])u\. ?a\.", "unter anderem"),
        (r"(?<![\w@./-])usw\.", "und so weiter"),
        (r"(?<=\w)str\.", "strasse"),
        (r"(?<![\w@./-])str\.", "strasse"),
    ),
    word_map={
        "dr": "doktor", "prof": "professor", "ca": "circa", "bzw": "beziehungsweise",
        "nr": "nummer", "ggf": "gegebenenfalls", "evtl": "eventuell",
        "euros": "euro", "dollars": "dollar", "yens": "yen",
    },
    currency_words={"€": "euro", "$": "dollar", "¥": "yen", "£": "pfund"},
    time_dot_re=r"(?<![\d.,])(?P<dh>\d{1,2})\.(?P<dm>\d{2})(?=\s+uhr\b)",
    time_sep="",
    fold_eszett=True,
    fold=fold_de,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
