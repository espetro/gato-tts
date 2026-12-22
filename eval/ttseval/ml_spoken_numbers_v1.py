"""Spoken number words -> digits, for the v5 es/fr/de/ko normalizers.

Runs on the engine's (kind, text) tokens, one run between punctuation breaks at a
time. It only composes well-formed number expressions: anything malformed or
incomplete stays as words and keeps scoring as an error. FORMAT only, never a
repair. Design: docs/research/2026-12-22-spoken-number-normalization-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

Tok = tuple  # (kind, text); kinds: w word, n number, o ordinal, c currency symbol word


@dataclass(frozen=True)
class NumberLang:
    below1000: Callable          # (words, i) -> (end, value) | None
    thousand: frozenset
    million: frozenset
    articles: frozenset          # never fold alone: "un", "una", "ein", ...
    decimal_words: frozenset
    ordinal: Optional[Callable] = None  # (toks, i) -> (end, value) | None


def _int_token(tok: Tok) -> Optional[int]:
    """A digit token usable as one group of a scaled number (`2 millones 403 mil 118`)."""
    kind, text = tok
    if kind == "n" and text.isdigit() and len(text) <= 3 and (text == "0" or text[0] != "0"):
        return int(text)
    return None


def parse_number(toks: list, words: list, i: int, lang: NumberLang):
    """Longest well-formed cardinal starting at i, as (end, value), or None.

    Scales are strictly descending: [a million] [b thousand] [c]. A repeated or
    ascending scale ends the number, so a dropped "millones" stays visible.
    """
    n = len(toks)

    def group(j: int):
        if j >= n:
            return None
        v = _int_token(toks[j])
        if v is not None:
            return j + 1, v, True
        got = lang.below1000(words, j)
        return (got[0], got[1], False) if got else None

    def scale_at(j: int, scale: frozenset) -> bool:
        return j < n and words[j] in scale

    total, j, scaled = 0, i, False
    g = group(j)
    if g and g[1] and scale_at(g[0], lang.million):
        total, j, scaled = g[1] * 1_000_000, g[0] + 1, True
        g = group(j)
    if g and g[1] and scale_at(g[0], lang.thousand):
        total, j, scaled = total + g[1] * 1000, g[0] + 1, True
        g = group(j)
    elif scale_at(j, lang.thousand) and not (g and g[2]):
        total, j, scaled = total + 1000, j + 1, True
        g = group(j)
    if g and not (scaled and g[1] == 0):
        # a digit token alone is not ours to rewrite
        if scaled or not g[2]:
            return g[0], total + g[1]
    return (j, total) if scaled else None


def _digit_at(toks: list, words: list, i: int, lang: NumberLang):
    """A single spoken or written digit 0..9 at i, for decimal and phone sequences."""
    if i >= len(toks):
        return None
    if toks[i][0] == "n":
        return toks[i][1] if len(toks[i][1]) == 1 and toks[i][1].isdigit() else None
    got = lang.below1000(words, i)
    return str(got[1]) if got and got[0] == i + 1 and got[1] <= 9 else None


def _fraction(toks: list, words: list, i: int, lang: NumberLang):
    """Right side of a decimal: a digit sequence, else one cardinal. (end, digits)."""
    digits, j = [], i
    while (d := _digit_at(toks, words, j, lang)) is not None:
        digits.append(d)
        j += 1
    if len(digits) >= 2:
        return j, "".join(digits)
    if i < len(toks) and toks[i][0] == "n":
        return (i + 1, toks[i][1]) if toks[i][1].isdigit() else None
    got = parse_number(toks, words, i, lang)
    return (got[0], str(got[1])) if got else None


def fold_numbers(toks: list, lang: NumberLang, words: Optional[list] = None) -> list:
    """Replace every well-formed number expression in one run with a digit token."""
    words = words if words is not None else [t if k in ("w", "o") else None for k, t in toks]
    out: list = []
    i = 0
    after_number = False
    while i < len(toks):
        if lang.ordinal:
            got = lang.ordinal(toks, i)
            if got:
                out.append(("o", str(got[1])))
                i, after_number = got[0], False
                continue
        # a scale word right after a number could not compose with it: keep it literal
        orphan = after_number and words[i] in (lang.thousand | lang.million)
        got = None if orphan else parse_number(toks, words, i, lang)
        if got and got[0] == i + 1 and words[i] in lang.articles:
            is_zero_run = bool(out) and out[-1] == ("n", "0")
            is_decimal = i + 2 < len(toks) and words[i + 1] in lang.decimal_words and _fraction(toks, words, i + 2, lang)
            if not (is_zero_run or is_decimal):
                got = None
        if got:
            end, text = got[0], str(got[1])
        elif toks[i][0] == "n":
            end, text = i + 1, toks[i][1]
        else:
            out.append(toks[i])
            i, after_number = i + 1, False
            continue
        if end + 1 < len(toks) and words[end] in lang.decimal_words and text.isdigit():
            frac = _fraction(toks, words, end + 1, lang)
            if frac:
                end, text = frac[0], f"{text}.{frac[1]}".rstrip("0").rstrip(".")
        out.append(("n", text))
        i, after_number = end, True
    return out


# --- Spanish -----------------------------------------------------------------

_ES_UNITS = {
    "cero": 0, "uno": 1, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
}
_ES_UNDER30 = {
    "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciséis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veinte": 20,
    "veintiuno": 21, "veintiún": 21, "veintiuna": 21, "veintidós": 22, "veintitrés": 23,
    "veinticuatro": 24, "veinticinco": 25, "veintiséis": 26, "veintisiete": 27,
    "veintiocho": 28, "veintinueve": 29,
}
_ES_TENS = {
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
}
_ES_HUNDREDS = {
    stem + ending: value
    for stem, value in (
        ("doscient", 200), ("trescient", 300), ("cuatrocient", 400), ("quinient", 500),
        ("seiscient", 600), ("setecient", 700), ("ochocient", 800), ("novecient", 900),
    )
    for ending in ("os", "as")
}


def _at(words: list, i: int):
    return words[i] if i < len(words) else None


def _es_below100(words: list, i: int):
    w = _at(words, i)
    if w in _ES_UNITS:
        return i + 1, _ES_UNITS[w]
    if w in _ES_UNDER30:
        return i + 1, _ES_UNDER30[w]
    if w in _ES_TENS:
        unit = _ES_UNITS.get(_at(words, i + 2))
        if _at(words, i + 1) == "y" and unit:
            return i + 3, _ES_TENS[w] + unit
        return i + 1, _ES_TENS[w]
    return None


def _es_below1000(words: list, i: int):
    w = _at(words, i)
    if w == "cien":
        return i + 1, 100
    if w == "ciento" or w in _ES_HUNDREDS:
        rest = _es_below100(words, i + 1)
        if rest and rest[1]:
            return rest[0], (100 if w == "ciento" else _ES_HUNDREDS[w]) + rest[1]
        # bare "ciento" is "por ciento", not a number
        return None if w == "ciento" else (i + 1, _ES_HUNDREDS[w])
    return _es_below100(words, i)


ES = NumberLang(
    below1000=_es_below1000,
    thousand=frozenset({"mil"}),
    million=frozenset({"millón", "millones"}),
    articles=frozenset({"un", "uno", "una"}),
    decimal_words=frozenset({"coma", "punto"}),
)


def fold_es(toks: list) -> list:
    return fold_numbers(toks, ES)
