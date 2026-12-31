"""Polish normalizer v2 (v5 epoch). See docs/normalization-v5-migration.md."""

from __future__ import annotations

from .ml_normalize_common_v2 import LangConfig, normalize_with
from .ml_spoken_numbers_v1 import fold_pl

_MONTHS = (
    "styczeń|stycznia|luty|lutego|marzec|marca|kwiecień|kwietnia|maj|maja|czerwiec|czerwca"
    "|lipiec|lipca|sierpień|sierpnia|wrzesień|września|październik|października"
    "|listopad|listopada|grudzień|grudnia"
)
_ORD_NOUNS = "miejsce|miejscu|miejsca|raz|razu|piętro|piętrze|klasa|klasie|część|części|stulecie|wieku|wojna|wojny"

# Polish ordinal stems, in the common nominative masculine form.
_ORD_STEMS = {
    "pierwsz": 1, "drug": 2, "trzec": 3, "czwart": 4, "piąt": 5, "szóst": 6,
    "siódm": 7, "ósm": 8, "dziewiąt": 9, "dziesiąt": 10,
}
_ORD_WORDS = {
    stem + ending: n
    for stem, n in _ORD_STEMS.items()
    for ending in ("y", "a", "e", "ego", "ym", "ej", "emu")
}
_ORD_HIGH_STEMS = {
    "jedenast": 11, "dwunast": 12, "trzynast": 13, "czternast": 14, "piętnast": 15,
    "szesnast": 16, "siedemnast": 17, "osiemnast": 18, "dziewiętnast": 19,
    "dwudziest": 20,
}
_ORD_WORDS.update(
    {stem + ending: n for stem, n in _ORD_HIGH_STEMS.items() for ending in ("y", "a", "e", "ego", "ym", "ej", "emu")}
)

def _expand_scale(m: re.Match) -> str:
    """`31 tys.` -> `31000`, `1,5 mln` -> `1500000`, `2 mld` -> `2000000000`.

    The verbalizer scales the whole expression before speaking it, including a
    fractional prefix. Scaling here keeps the reference and hypothesis identical.
    """
    mult = {"tys": 1000, "mln": 1_000_000, "mld": 1_000_000_000}[m[2]]
    whole, _, frac = m[1].replace(",", ".").partition(".")
    value = int(whole) * mult
    if frac:
        value += round(float(f"0.{frac}") * mult)
    return str(value)


CONFIG = LangConfig(
    plus_word="plus",
    thousands_re=r"[1-9]\d{0,2}(?:[. ]\d{3})+(?:,\d+)?(?![\d.]\d)(?![\d])",
    ordinal_digits_re=rf"(?<![\d.,])(?P<od>\d{{1,2}})\.(?=\s+(?:{_MONTHS}|{_ORD_NOUNS})\b)",
    ordinal_words=_ORD_WORDS,
    pre_subs=(
        (r"(?<![\w@./-])np\.", "na przykład"),
        (r"(?<![\w@./-])itp\.", "i tym podobne"),
        (r"(?<![\w@./-])itd\.", "i tak dalej"),
        (r"(?<![\w@./-])tzw\.", "tak zwany"),
        (r"(?<=\w)ul\.", "ulica"),
        (r"(?<![\w@./-])dr\.", "doktor"),
        # Scale abbreviations: `31 tys.` / `5 mln` / `2 mld`, with the same
        # fractional scaling the verbalizer applies. The final boundary keeps
        # the inflected forms (`tysięcy`, `milionów`) untouched.
        (r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(tys|mln|mld)(?![a-ząćęłńóśźż])", _expand_scale),
    ),
    word_map={
        "dr": "doktor", "prof": "profesor", "ok": "około", "ul": "ulica",
        "nr": "numer", "ew": "ewentualnie", "zł": "złoty",
        "euro": "euro", "dolar": "dolary", "jen": "jeny", "funt": "funty",
    },
    currency_words={"€": "euro", "$": "dolary", "¥": "jeny", "£": "funty"},
    time_dot_re=r"(?<![\d.,])(?P<dh>\d{1,2})[:.](?P<dm>\d{2})(?=\s+(?:rano|wieczorem|po południu|nocą)\b)",
    time_sep="",
    fold=fold_pl,
)


def normalize(text: str) -> str:
    return normalize_with(text, CONFIG)
