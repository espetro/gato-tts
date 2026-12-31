"""Spoken number words -> digits, for the v5 es/fr/de/ko normalizers.

Runs on the engine's (kind, text) tokens, one run between punctuation breaks at a
time. It only composes well-formed number expressions: anything malformed or
incomplete stays as words and keeps scoring as an error. FORMAT only, never a
repair. Design: docs/research/2026-12-22-spoken-number-normalization-design.md.
"""

from __future__ import annotations

import re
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
    ordinal: Optional[Callable] = None  # (toks, i, previous output) -> (end, value) | None
    billion: frozenset = frozenset()   # optional 10^9 scale; empty = not handled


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
    if lang.billion and g and g[1] and scale_at(g[0], lang.billion):
        total, j, scaled = g[1] * 1_000_000_000, g[0] + 1, True
        g = group(j)
    if g and g[1] and scale_at(g[0], lang.million):
        total, j, scaled = total + g[1] * 1_000_000, g[0] + 1, True
        # `2 millions 403 118`: the engine has already joined the written remainder
        if j < n and toks[j][0] == "n" and toks[j][1].isdigit() and 4 <= len(toks[j][1]) <= 6 and toks[j][1][0] != "0":
            return j + 1, total + int(toks[j][1])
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


def _words(toks: list) -> list:
    return [t if k in ("w", "o") else None for k, t in toks]


def fold_numbers(toks: list, lang: NumberLang, pieces: Optional[list] = None) -> list:
    """Replace every well-formed number expression in one run with a digit token.

    `pieces` (German compounds) lists, per position of `toks`, the original token a
    morpheme came from, or None for a continuation. A number must then cover whole
    original tokens; otherwise the original token stays as written.
    """
    words = _words(toks)
    starts = (
        [i for i, p in enumerate(pieces) if p is not None] + [len(toks)] if pieces else list(range(len(toks) + 1))
    )
    boundary = set(starts)
    out: list = []
    i = 0
    after_number = False
    while i < len(toks):
        if lang.ordinal:
            got = lang.ordinal(toks, i, out[-1] if out else None)
            if got:
                out.append(("o", str(got[1])))
                i, after_number = got[0], False
                continue
        # a scale word right after a number could not compose with it: keep it literal
        orphan = after_number and words[i] in (lang.thousand | lang.million | lang.billion)
        got = None if orphan else parse_number(toks, words, i, lang)
        next_start = next(b for b in starts if b > i)
        if got and got[0] not in boundary:
            # ran into the middle of a compound: retry with this token alone
            got = parse_number(toks[:next_start], words[:next_start], i, lang)
            if got and got[0] != next_start:
                got = None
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
            out.append(pieces[i] if pieces else toks[i])
            i, after_number = next_start, False
            continue
        if end + 1 < len(toks) and words[end] in lang.decimal_words and text.isdigit():
            frac = _fraction(toks, words, end + 1, lang)
            if frac:
                end, text = frac[0], f"{text}.{frac[1]}".rstrip("0").rstrip(".")
        out.append(("n", text))
        i, after_number = end, True
    return out


# --- Markers applied after the fold -------------------------------------------

def _is_int(tok, low: int = 0, high: int = 10**12) -> bool:
    return tok is not None and tok[0] == "n" and tok[1].isdigit() and low <= int(tok[1]) <= high


def _is_word(tok, words) -> bool:
    return tok is not None and tok[0] in ("w", "c") and tok[1] in words


def merge_cents(toks: list, currency: frozenset, connectors: frozenset, cents: frozenset) -> list:
    """`N euros [con] M céntimos` / `N euros M` -> `N.M euros`.

    Without the cents word, M must be two digits and follow the currency directly.
    """
    out = list(toks)
    i = 0
    while i + 2 < len(out):
        if not (_is_int(out[i]) and _is_word(out[i + 1], currency)):
            i += 1
            continue
        j = i + 2 + bool(_is_word(out[i + 2], connectors))
        amount = out[j] if j < len(out) else None
        named = j + 1 < len(out) and _is_word(out[j + 1], cents)
        bare = j == i + 2 and _is_int(amount, 10, 99) and len(amount[1]) == 2
        if _is_int(amount, 1, 99) and (named or bare):
            value = f"{out[i][1]}.{int(amount[1]):02d}".rstrip("0")
            out[i : j + 1 + named] = [("n", value), out[i + 1]]
        i += 1
    return out


def join_cued_digits(toks: list, cues: frozenset, articles: frozenset) -> list:
    """After a phone cue, join adjacent numbers until a non-number.

    Inside the run "uno"/"un" is a digit once a number has been read. Without a cue
    nothing joins: `2 403 118` may be a number with its scale words dropped.
    """
    out: list = []
    i = 0
    while i < len(toks):
        out.append(toks[i])
        cued = _is_word(toks[i], cues)
        i += 1
        if not cued:
            continue
        digits = ""
        while i < len(toks):
            if toks[i][0] == "n" and toks[i][1].isdigit():
                digits += toks[i][1]
            elif digits and _is_word(toks[i], articles):
                digits += "1"
            else:
                break
            i += 1
        if digits:
            out.append(("n", digits))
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


_ES_ORDINALS = {
    stem + ending: value
    for stem, value in (
        ("segund", 2), ("cuart", 4), ("quint", 5), ("sext", 6), ("séptim", 7), ("sétim", 7),
        ("octav", 8), ("noven", 9), ("décim", 10), ("undécim", 11), ("duodécim", 12),
        ("decimotercer", 13), ("decimocuart", 14), ("decimoquint", 15), ("decimosext", 16),
        ("decimoséptim", 17), ("decimoctav", 18), ("decimonoven", 19), ("vigésim", 20),
        ("trigésim", 30),
    )
    for ending in ("o", "a")
}
# homographs: "un segundo" is a time unit, "un cuarto" a room or a quarter
_ES_TIME_HOMOGRAPHS = frozenset({"segundo", "cuarto"})


def _es_ordinal(toks: list, i: int, previous):
    kind, word = toks[i]
    value = _ES_ORDINALS.get(word) if kind == "w" else None
    if value is None:
        return None
    if word in _ES_TIME_HOMOGRAPHS and previous and (previous[0] == "n" or previous == ("w", "un")):
        return None
    if value in (10, 20, 30) and i + 1 < len(toks):
        nxt_kind, nxt = toks[i + 1]
        unit = int(nxt) if nxt_kind == "o" else _ES_ORDINALS.get(nxt)
        if unit and unit <= 9 and value + unit <= 31:
            return i + 2, value + unit
    return i + 1, value


ES = NumberLang(
    below1000=_es_below1000,
    thousand=frozenset({"mil"}),
    million=frozenset({"millón", "millones"}),
    articles=frozenset({"un", "uno", "una"}),
    decimal_words=frozenset({"coma", "punto"}),
    ordinal=_es_ordinal,
)


def fold_es(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(fold_numbers(toks, ES), frozenset({"más", "extensión"}), ES.articles),
        frozenset({"euros"}), frozenset({"con"}), frozenset({"céntimos", "céntimo", "centimos"}),
    )
    # "las N y M" -> "las N M", as "9:45" is written
    for i in range(len(out) - 4, -1, -1):
        if (
            _is_word(out[i], ("las", "la")) and _is_int(out[i + 1], 0, 24)
            and _is_word(out[i + 2], ("y",)) and _is_int(out[i + 3], 0, 59)
        ):
            del out[i + 2]
    return out


# --- German ------------------------------------------------------------------

_DE_UNITS = {
    "ein": 1, "eins": 1, "zwei": 2, "zwo": 2, "drei": 3, "vier": 4, "fünf": 5,
    "sechs": 6, "sieben": 7, "acht": 8, "neun": 9,
}
_DE_TEENS = {
    "null": 0, "zehn": 10, "elf": 11, "zwölf": 12, "dreizehn": 13, "vierzehn": 14,
    "fünfzehn": 15, "sechzehn": 16, "siebzehn": 17, "achtzehn": 18, "neunzehn": 19,
}
# written after eszett folding, like the engine's tokens
_DE_TENS = {
    "zwanzig": 20, "dreissig": 30, "vierzig": 40, "fünfzig": 50, "sechzig": 60,
    "siebzig": 70, "achtzig": 80, "neunzig": 90,
}
_DE_SCALES = ("hundert", "tausend")
_DE_MILLION = frozenset({"million", "millionen"})
_DE_MORPHEMES = sorted(
    (*_DE_UNITS, *_DE_TEENS, *_DE_TENS, *_DE_SCALES, *_DE_MILLION, "eine", "und"), key=len, reverse=True
)


def de_split(word: str) -> Optional[list]:
    """Split a compound into number morphemes; None unless the whole word is consumed."""
    if not word:
        return []
    for m in _DE_MORPHEMES:
        if word.startswith(m):
            rest = de_split(word[len(m):])
            if rest is not None:
                return [m, *rest]
    return None


def _de_below100(words: list, i: int):
    w = _at(words, i)
    if w in _DE_TEENS:
        return i + 1, _DE_TEENS[w]
    if w in _DE_TENS:
        return i + 1, _DE_TENS[w]
    if w == "eine":
        return (i + 1, 1) if _at(words, i + 1) in _DE_MILLION else None
    if w in _DE_UNITS:
        tens = _DE_TENS.get(_at(words, i + 2))
        if w != "eins" and _at(words, i + 1) == "und" and tens:
            return i + 3, _DE_UNITS[w] + tens
        if w == "eins" and _at(words, i + 1) in (*_DE_SCALES, "und"):
            return None
        return i + 1, _DE_UNITS[w]
    return None


def _de_below1000(words: list, i: int):
    head = _de_below100(words, i)
    if head and _at(words, head[0]) == "hundert" and head[1] not in (0, 10):
        # 11..99 hundert is the year reading (neunzehnhundert...)
        value, j = head[1] * 100, head[0] + 1
    elif _at(words, i) == "hundert":
        value, j = 100, i + 1
    else:
        return head
    rest = _de_below100(words, j)
    # a trailing "ein" is an article ("hundert ein ...") unless a scale follows
    if rest and rest[1] and not (words[j] == "ein" and rest[0] == j + 1 and _at(words, rest[0]) not in ("tausend", *_DE_MILLION)):
        return rest[0], value + rest[1]
    return j, value


DE = NumberLang(
    below1000=_de_below1000,
    thousand=frozenset({"tausend"}),
    million=_DE_MILLION,
    articles=frozenset({"ein", "eine"}),
    decimal_words=frozenset({"komma", "punkt"}),
)


def fold_de(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(_fold_de_numbers(toks), frozenset({"plus", "durchwahl"}), DE.articles), frozenset({"euro"}), frozenset({"und"}), frozenset({"cent", "cents"}),
    )
    # "neun Uhr fünfundvierzig" -> "9 45 uhr", as "9:45 Uhr" is written
    for i in range(len(out) - 2):
        if _is_int(out[i], 0, 24) and _is_word(out[i + 1], ("uhr",)) and _is_int(out[i + 2], 0, 59):
            out[i + 1], out[i + 2] = out[i + 2], out[i + 1]
    return out


def _fold_de_numbers(toks: list) -> list:
    morphemes: list = []
    pieces: list = []
    for tok in toks:
        parts = de_split(tok[1]) if tok[0] == "w" else None
        if parts:
            morphemes += [("w", p) for p in parts]
            pieces += [tok] + [None] * (len(parts) - 1)
        else:
            morphemes.append(tok)
            pieces.append(tok)
    return fold_numbers(morphemes, DE, pieces)


# --- French ------------------------------------------------------------------

_FR_UNITS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
    "six": 6, "sept": 7, "huit": 8, "neuf": 9,
}
_FR_TEENS = {"dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16}
_FR_TENS = {
    "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50, "soixante": 60,
    "septante": 70, "octante": 80, "huitante": 80, "nonante": 90,
}


def _fr_teen(words: list, i: int):
    """10..19, with "dix sept/huit/neuf" (the engine drops the hyphen)."""
    w = _at(words, i)
    if w not in _FR_TEENS:
        return None
    unit = _FR_UNITS.get(_at(words, i + 1))
    if w == "dix" and unit and unit >= 7:
        return i + 2, 10 + unit
    return i + 1, _FR_TEENS[w]


def _fr_below100(words: list, i: int):
    w = _at(words, i)
    nxt = _at(words, i + 1)
    if w == "zéro":
        return i + 1, 0
    if w == "quatre" and nxt in ("vingt", "vingts"):
        teen = _fr_teen(words, i + 2)
        if teen:
            return teen[0], 80 + teen[1]
        unit = _FR_UNITS.get(_at(words, i + 2))
        return (i + 3, 80 + unit) if unit else (i + 2, 80)
    if w in _FR_UNITS:
        return i + 1, _FR_UNITS[w]
    if w in _FR_TEENS:
        return _fr_teen(words, i)
    if w not in _FR_TENS:
        return None
    base = _FR_TENS[w]
    if nxt == "et":
        # "et" only joins un (and onze after soixante)
        last = _at(words, i + 2)
        if last in ("un", "une"):
            return i + 3, base + 1
        if last == "onze" and base == 60:
            return i + 3, 71
        return i + 1, base
    if base == 60:
        teen = _fr_teen(words, i + 1)
        if teen:
            return teen[0], 60 + teen[1]
    unit = _FR_UNITS.get(nxt)
    if unit and unit >= 2:
        return i + 2, base + unit
    return i + 1, base


def _fr_below1000(words: list, i: int):
    w = _at(words, i)
    unit = _FR_UNITS.get(w)
    if unit and unit >= 2 and _at(words, i + 1) in ("cent", "cents"):
        value, j = unit * 100, i + 2
    elif w == "cent" and (i == 0 or words[i - 1] != "pour"):
        value, j = 100, i + 1
    else:
        return _fr_below100(words, i)
    rest = _fr_below100(words, j)
    return (rest[0], value + rest[1]) if rest and rest[1] else (j, value)


# ordinal form -> the cardinal word it is built on
_FR_ORDINAL_BASE = {
    "unième": "un", "deuxième": "deux", "troisième": "trois", "quatrième": "quatre",
    "cinquième": "cinq", "sixième": "six", "septième": "sept", "huitième": "huit",
    "neuvième": "neuf", "dixième": "dix", "onzième": "onze", "douzième": "douze",
    "treizième": "treize", "quatorzième": "quatorze", "quinzième": "quinze",
    "seizième": "seize", "vingtième": "vingt", "trentième": "trente",
}


def _fr_ordinal(toks: list, i: int, previous):
    kind, word = toks[i]
    if kind == "w" and word in ("second", "seconde"):
        # "une seconde" is a time unit
        unit_of_time = previous and (previous[0] == "n" or previous in (("w", "un"), ("w", "une")))
        return None if unit_of_time else (i + 1, 2)
    for j in range(i, min(i + 5, len(toks))):
        base = _FR_ORDINAL_BASE.get(toks[j][1])
        if base is None or (j == i and base == "un"):
            continue
        words = [t if k == "w" else None for k, t in toks[i:j]] + [base]
        got = _fr_below100(words, 0)
        if got and got[0] == len(words) and got[1] <= 31:
            return j + 1, got[1]
    return None


FR = NumberLang(
    below1000=_fr_below1000,
    thousand=frozenset({"mille"}),
    million=frozenset({"million", "millions"}),
    articles=frozenset({"un", "une"}),
    decimal_words=frozenset({"virgule", "point"}),
    ordinal=_fr_ordinal,
)


def fold_fr(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(fold_numbers(toks, FR), frozenset({"plus", "poste"}), FR.articles),
        frozenset({"euros"}), frozenset({"et"}), frozenset({"centimes", "centime", "cents"}),
    )
    # "dix sept heures" -> "17 h", as "17 h" is written
    for i in range(len(out) - 1):
        if _is_int(out[i]) and _is_word(out[i + 1], ("heure", "heures")):
            out[i + 1] = ("w", "h")
    return out


# --- Galician ----------------------------------------------------------------
# "e" joins the tens and the units ("vinte e un" = 21) and may also join the
# hundreds and the rest ("cen e vinte e un"). "cen" never takes "un" ("cen" = 100,
# "cen un" = 101), so there is no "cen-un" reading to reject.

_GL_UNITS = {
    "cero": 0, "un": 1, "ún": 1, "unha": 1, "dous": 2, "dúas": 2, "tres": 3,
    "catro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
    # RAG spellings, which the fold now accepts alongside the older forms.
    "zero": 0, "cinc": 5,
}
_GL_TEENS = {
    "dez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dezaseis": 16, "dezasete": 17, "dezaoito": 18, "dezanove": 19,
    # RAG spelling of 19, which the fold now accepts alongside "dezanove".
    "dezenove": 19,
}
_GL_TENS = {
    "vinte": 20, "trinta": 30, "corenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "oitenta": 80, "noventa": 90,
}
_GL_HUNDREDS = {
    "douscentos": 200, "trescentos": 300, "catrocentos": 400, "cincocentos": 500,
    "seiscentos": 600, "setecentos": 700, "oitocentos": 800, "novecentos": 900,
    # RAG spelling of 500, which the fold now accepts alongside "cincocentos".
    "cincentos": 500,
    # Feminine forms agree with the noun: "douscentas unidades", "trescentas páxinas".
    "douscentas": 200, "trescentas": 300, "catrocentas": 400, "cincocentas": 500,
    "cincentas": 500, "seiscentas": 600, "setecentas": 700, "oitocentas": 800,
    "novecentas": 900,
}


def _gl_below100(words: list, i: int):
    w = _at(words, i)
    if w in _GL_UNITS:
        return i + 1, _GL_UNITS[w]
    if w in _GL_TEENS:
        return i + 1, _GL_TEENS[w]
    if w in _GL_TENS:
        unit = _GL_UNITS.get(_at(words, i + 2))
        # "vinte e un" = 21: the unit follows the tens across the conjunction
        if _at(words, i + 1) == "e" and unit:
            return i + 3, _GL_TENS[w] + unit
        return i + 1, _GL_TENS[w]
    return None


def _gl_below1000(words: list, i: int):
    w = _at(words, i)
    # "cent" is the RAG spelling of 100; "cen" is the older form. Both fold.
    if w in ("cen", "cent"):
        value, j = 100, i + 1
    elif w in _GL_HUNDREDS:
        value, j = _GL_HUNDREDS[w], i + 1
    else:
        return _gl_below100(words, i)
    # the hundreds may join the rest with "e" ("cen e vinte e un")
    if _at(words, j) == "e" and _at(words, j + 1) is not None:
        rest = _gl_below100(words, j + 1)
        if rest and rest[1]:
            return rest[0], value + rest[1]
    rest = _gl_below100(words, j)
    # "cen un" = 101 and "cen vinte e un" = 121; a bare "cen" is exactly 100
    if rest and rest[1]:
        return rest[0], value + rest[1]
    return j, value


# Galician ordinals: 1..9 are simple words, 13..19 are two words ("decimo
# terceiro"), the rest are single compounds.
_GL_ORDINALS = {
    "primeiro": 1, "primeira": 1,
    "segundo": 2, "segunda": 2,
    "terceiro": 3, "terceira": 3,
    "cuarto": 4, "cuarta": 4,
    "quinto": 5, "quinta": 5,
    "sexto": 6, "sexta": 6,
    "sétimo": 7, "sétima": 7,
    "oitavo": 8, "oitava": 8,
    "novo": 9, "nona": 9, "nono": 9,
    "décimo": 10, "décima": 10,
    "undécimo": 11, "undécima": 11,
    "duodécimo": 12, "duodécima": 12,
    "decimoterceiro": 13, "decimoterceira": 13,
    "decimoquarto": 14, "decimoquarta": 14,
    "decimoquinto": 15, "decimoquinta": 15,
    "decimosexto": 16, "decimosexta": 16,
    "decimosétimo": 17, "decimosétima": 17,
    "decimooitavo": 18, "decimooitava": 18,
    "decimonovo": 19, "decimonona": 19,
    "vigésimo": 20, "vigésima": 20,
    "trigésimo": 30, "trigésima": 30,
}
# the two-word tens ("decimo terceiro" = 13) and their unit
_GL_DECIMO = frozenset({"decimo", "décimo"})
_GL_ORDINAL_UNIT = frozenset({"terceiro", "terceira", "cuarto", "cuarta", "quinto", "quinta", "sexto", "sexta", "sétimo", "sétima", "oitavo", "oitava", "novo", "nona", "nono"})
# homographs: "un segundo" is a time unit, "un cuarto" a room or a quarter
_GL_TIME_HOMOGRAPHS = frozenset({"segundo", "segunda", "cuarto", "cuarta"})


def _gl_ordinal(toks: list, i: int, previous):
    kind, word = toks[i]
    if kind != "w":
        return None
    if word in _GL_TIME_HOMOGRAPHS and previous and (previous[0] == "n" or previous == ("w", "un")):
        return None
    value = _GL_ORDINALS.get(word)
    if value is not None:
        return i + 1, value
    if word in _GL_DECIMO and i + 1 < len(toks):
        nxt_kind, nxt = toks[i + 1]
        if nxt_kind == "w" and nxt in _GL_ORDINAL_UNIT:
            return i + 2, 10 + _GL_ORDINALS[nxt]
    return None


GAL = NumberLang(
    below1000=_gl_below1000,
    thousand=frozenset({"mil"}),
    million=frozenset({"millón", "millóns"}),
    articles=frozenset({"un", "unha", "uns", "unhas"}),
    decimal_words=frozenset({"coma"}),
    ordinal=_gl_ordinal,
)


def fold_gl(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(fold_numbers(toks, GAL), frozenset({"máis", "extensión"}), GAL.articles),
        frozenset({"euros"}), frozenset({"con"}), frozenset({"céntimos", "céntimo", "centimos"}),
    )
    # "ás N e M" -> "ás N M" (clock times), same shape as the Spanish rule.
    for i in range(len(out) - 4, -1, -1):
        if (
            _is_word(out[i], ("ás", "á")) and _is_int(out[i + 1], 0, 24)
            and _is_word(out[i + 2], ("e",)) and _is_int(out[i + 3], 0, 59)
        ):
            del out[i + 2]
    return out


# --- Polish ------------------------------------------------------------------
# Tens and units join with a bare space ("trzydzieści trzy" = 33); the conjunction
# "i" never appears inside a number, so there is no connector to skip. Scale words
# inflect: "tysiąc"/"tysiące"/"tysięcy", "milion"/"miliony"/"milionów".

_PL_UNITS = {
    "zero": 0, "jeden": 1, "jedna": 1, "jedno": 1, "dwa": 2, "dwie": 2, "trzy": 3,
    "cztery": 4, "pięć": 5, "sześć": 6, "siedem": 7, "osiem": 8, "dziewięć": 9,
}
_PL_TEENS = {
    "dziesięć": 10, "jedenaście": 11, "dwanaście": 12, "trzynaście": 13,
    "czternaście": 14, "piętnaście": 15, "szesnaście": 16, "siedemnaście": 17,
    "osiemnaście": 18, "dziewiętnaście": 19,
}
_PL_TENS = {
    "dwadzieścia": 20, "trzydzieści": 30, "czterdzieści": 40, "pięćdziesiąt": 50,
    "sześćdziesiąt": 60, "siedemdziesiąt": 70, "osiemdziesiąt": 80, "dziewięćdziesiąt": 90,
}
_PL_HUNDREDS = {
    "sto": 100, "dwieście": 200, "trzysta": 300, "czterysta": 400, "pięćset": 500,
    "sześćset": 600, "siedemset": 700, "osiemset": 800, "dziewięćset": 900,
}


def _pl_below100(words: list, i: int):
    w = _at(words, i)
    if w in _PL_UNITS:
        return i + 1, _PL_UNITS[w]
    if w in _PL_TEENS:
        return i + 1, _PL_TEENS[w]
    if w in _PL_TENS:
        unit = _PL_UNITS.get(_at(words, i + 1))
        # "dwadzieścia jeden" = 21: a unit follows the tens with no conjunction
        if unit:
            return i + 2, _PL_TENS[w] + unit
        return i + 1, _PL_TENS[w]
    return None


def _pl_below1000(words: list, i: int):
    w = _at(words, i)
    if w in _PL_HUNDREDS:
        rest = _pl_below100(words, i + 1)
        # "sto jeden" = 101, but a bare "sto" is exactly 100
        if rest and rest[1]:
            return rest[0], _PL_HUNDREDS[w] + rest[1]
        return i + 1, _PL_HUNDREDS[w]
    return _pl_below100(words, i)


# Polish ordinals, nominative masculine/feminine/neuter. Only the ones short
# enough to be unambiguous; the composed teens/tens are left as words.
_PL_ORDINALS = {
    "pierwszy": 1, "pierwsza": 1, "pierwsze": 1,
    "drugi": 2, "druga": 2, "drugie": 2,
    "trzeci": 3, "trzecia": 3, "trzecie": 3,
    "czwarty": 4, "czwarta": 4, "czwarte": 4,
    "piąty": 5, "piąta": 5, "piąte": 5,
    "szósty": 6, "szósta": 6, "szóste": 6,
    "siódmy": 7, "siódma": 7, "siódme": 7,
    "ósmy": 8, "ósma": 8, "ósme": 8,
    "dziewiąty": 9, "dziewiąta": 9, "dziewiąte": 9,
    "dziesiąty": 10, "dziesiąta": 10, "dziesiąte": 10,
    "dwudziesty": 20, "dwudziesta": 20, "dwudzieste": 20,
    "trzydziesty": 30, "trzydziesta": 30, "trzydzieste": 30,
}


def _pl_ordinal(toks: list, i: int, previous):
    kind, word = toks[i]
    if kind != "w":
        return None
    value = _PL_ORDINALS.get(word)
    if value is None:
        return None
    # "drugi" / "druga" is also "second" the time unit when it follows a number
    if value == 2 and previous and previous[0] == "n":
        return None
    return i + 1, value


PL = NumberLang(
    below1000=_pl_below1000,
    thousand=frozenset({"tysiąc", "tysiące", "tysięcy"}),
    million=frozenset({"milion", "miliony", "milionów"}),
    billion=frozenset({"miliard", "miliardy", "miliardów"}),
    articles=frozenset({"jeden", "jedna", "jedno", "jednych", "jednym"}),
    decimal_words=frozenset({"przecinek"}),
    ordinal=_pl_ordinal,
)


def _pl_bare_million(toks: list) -> list:
    """A bare "milion" reads as 1000000, a bare "miliard" as 1000000000.

    The generic engine only folds a bare thousand word (`tysiąc` = 1000); a bare
    million or billion word needs a leading unit. Prepend "jeden" to a million or
    billion word that no number group precedes, mirroring the thousand case. This
    runs before the fold so the engine still composes any following groups
    ("milion dwieście tysiące"). A scale word that follows another scale word is
    an orphan, not a bare million: "dwa miliony miliony" keeps the second one.
    """
    out: list = []
    for i, tok in enumerate(toks):
        kind, word = tok
        prev = toks[i - 1] if i else None
        prev_is_number = prev is not None and (
            prev[0] == "n" or (prev[0] == "w" and _pl_below1000([prev[1]], 0) is not None)
        )
        prev_is_scale = prev is not None and prev[0] == "w" and prev[1] in (PL.thousand | PL.million | PL.billion)
        if kind == "w" and word in (PL.million | PL.billion) and not prev_is_number and not prev_is_scale:
            out.append(("w", "jeden"))
        out.append(tok)
    return out


def fold_pl(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(fold_numbers(_pl_bare_million(toks), PL), frozenset({"plus", "wewnętrzny"}), PL.articles),
        frozenset({"złotych", "złoty", "złote"}), frozenset({"i"}), frozenset({"groszy", "grosz", "grosze"}),
    )
    return out


# --- Korean ------------------------------------------------------------------
# Number syllables are also ordinary syllables (이 "this", 일 "day", 사 as in 회사),
# so a span only folds when a counter anchors it.

_KO_DIGITS = {c: n for n, c in enumerate("일이삼사오육칠팔구", 1)}
_KO_SPOKEN_DIGITS = {**_KO_DIGITS, "공": 0, "영": 0}
_KO_GROUP = r"(?:[일이삼사오육칠팔구]?천)?(?:[일이삼사오육칠팔구]?백)?(?:[일이삼사오육칠팔구]?십)?[일이삼사오육칠팔구]?"
_KO_SINO = re.compile(rf"(?:(?P<eok>{_KO_GROUP})(?P<e>억))?(?:(?P<man>{_KO_GROUP})(?P<m>만))?(?P<low>{_KO_GROUP})")
_KO_NATIVE_TENS = {
    "열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
    "예순": 60, "일흔": 70, "여든": 80, "아흔": 90,
}
_KO_NATIVE_UNITS = {
    "한": 1, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
}
_KO_NATIVE = re.compile(rf"({'|'.join(_KO_NATIVE_TENS)})?({'|'.join(_KO_NATIVE_UNITS)})?")
_KO_NATIVE_COUNTERS = (
    "시간", "번째", "마리", "군데", "가지", "송이", "켤레", "개", "명", "살", "잔", "병", "권", "장",
    "곳", "벌", "채", "그루", "시", "달", "배",
)
_KO_SINO_COUNTERS = (
    "개월", "퍼센트", "킬로", "미터", "그램", "리터", "유로", "위안", "달러", "년", "월", "일", "분",
    "초", "원", "엔", "등", "층", "호", "번", "도", "주", "회", "세", "점", "위", "차",
)
_KO_PARTICLES = (
    "에서", "에게", "으로", "부터", "까지", "짜리", "정도", "마다", "보다", "입니다", "습니다", "이었",
    "였", "었", "이다", "이며", "이고", "이나", "에", "로", "은", "는", "이", "가", "을", "를", "과",
    "와", "의", "도", "만", "씩", "쯤", "인", "나", "반", "간", "째", "며", "고", "다",
)
_KO_PARTICLE_RUN = f"(?:{'|'.join(_KO_PARTICLES)})*"
_KO_ANCHOR = re.compile(
    f"(?P<counter>{'|'.join(sorted(_KO_NATIVE_COUNTERS + _KO_SINO_COUNTERS, key=len, reverse=True))})"
    f"{_KO_PARTICLE_RUN}"
)
# ordinary words that happen to read as number + counter when written without a space
_KO_WORDS = (
    "이번", "이분", "이원", "이점", "이주", "일도", "일원", "일주", "사회", "사원", "사장", "사주", "사위",
    "구분", "구원", "구장", "구호", "영원", "만일", "만점", "만년", "천장",
)
_KO_ORDINARY = re.compile(f"(?:{'|'.join(_KO_WORDS)}){_KO_PARTICLE_RUN}")
_KO_MONTHS = {"유월": "6월", "시월": "10월"}
_KO_DECIMAL = re.compile(r"(?P<int>\w*?)점(?P<rest>\w*)")


def ko_sino(text: str) -> Optional[int]:
    """Value of a whole Sino-Korean cardinal, or None."""
    if text == "영":
        return 0
    m = _KO_SINO.fullmatch(text) if text else None
    if not m or (m.group("e") and not m.group("eok")):
        return None

    def group(chars: str) -> int:
        total, digit = 0, 0
        for c in chars or "":
            if c in _KO_DIGITS:
                digit = _KO_DIGITS[c]
            else:
                total += (digit or 1) * {"천": 1000, "백": 100, "십": 10}[c]
                digit = 0
        return total + digit

    value = group(m.group("low"))
    if m.group("m"):
        value += (group(m.group("man")) or 1) * 10_000
    if m.group("e"):
        value += group(m.group("eok")) * 100_000_000
    return value


def _ko_native(text: str) -> Optional[int]:
    m = _KO_NATIVE.fullmatch(text) if text else None
    if not m:
        return None
    return _KO_NATIVE_TENS.get(m.group(1), 0) + _KO_NATIVE_UNITS.get(m.group(2), 0)


def _ko_counted(number: str, counter: str) -> Optional[int]:
    """Value of `number` if its numeral system is right for `counter`."""
    native = counter in _KO_NATIVE_COUNTERS
    value = _ko_native(number)
    if value is not None:
        return value if native else None
    value = ko_sino(number)
    if value is None:
        return None
    # small Sino numbers before a native counter are a reading error (구 시 for 9시);
    # large ones and the 24-hour clock are normal
    if native and not (value >= 20 or (counter == "시" and value >= 13)):
        return None
    return value


def _word(toks: list, i: int) -> str:
    return toks[i][1] if i < len(toks) and toks[i][0] == "w" else ""


def _ko_span(toks: list, i: int, prefix: str = ""):
    """A counter-anchored number starting at word i: (end, replacement tokens) or None."""
    word = _word(toks, i)
    # "사십일만 육천 원": a number may continue over a space, only after 만 or 억.
    # Tried first: in "백만 일 원" the 일 is a digit, and 사십일만 is not "40 일 만".
    if word.endswith(("만", "억")) and ko_sino(prefix + word) is not None:
        got = _ko_span(toks, i + 1, prefix + word)
        if got:
            return got
    following = _KO_ANCHOR.fullmatch(_word(toks, i + 1))
    # detached counter first: in "이백일 원" the 일 is a digit, not "day"
    if following:
        value = _ko_counted(prefix + word, following.group("counter"))
        if value is not None:
            return i + 1, [("n", str(value))]
    if not _KO_ORDINARY.fullmatch(word):
        for k in range(len(word) - 1, 0, -1):
            anchor = _KO_ANCHOR.fullmatch(word[k:])
            if anchor:
                value = _ko_counted(prefix + word[:k], anchor.group("counter"))
                if value is not None:
                    return i + 1, [("n", str(value)), ("w", word[k:])]
    return None


def _ko_decimal(toks: list, i: int):
    """`삼십팔 점 오`, `삼십팔점오`, `38점 오` -> `38.5`, with any counter left in place."""
    joined, j = "", i
    if toks[i][0] == "n" and toks[i][1].isdigit():
        integer, j = toks[i][1], i + 1
    else:
        integer = None
    while j < len(toks) and j < i + 3 and toks[j][0] == "w":
        joined += toks[j][1]
        j += 1
        m = _KO_DECIMAL.fullmatch(joined)
        if not m:
            continue
        left = integer if integer is not None and not m.group("int") else ko_sino(m.group("int"))
        if left is None or (integer is not None and m.group("int")):
            return None
        rest = m.group("rest")
        if not rest:
            continue
        # the longest digit run whose remainder is a counter or particles
        for k in range(len(rest), 0, -1):
            digits, tail = rest[:k], rest[k:]
            if not all(c in _KO_SPOKEN_DIGITS for c in digits):
                continue
            if digits.endswith("이") and re.match("고|며|다", tail):
                continue
            if tail and not (_KO_ANCHOR.fullmatch(tail) or re.fullmatch(_KO_PARTICLE_RUN, tail)):
                continue
            fraction = "".join(str(_KO_SPOKEN_DIGITS[c]) for c in digits)
            value = f"{left}.{fraction}".rstrip("0").rstrip(".")
            return j, [("n", value)] + ([("w", tail)] if tail else [])
        return None
    return None


def _ko_scaled_digits(toks: list, i: int):
    """`200만`, `2천만 원`: a written multiplier with hangul scale syllables."""
    kind, text = toks[i]
    if not (kind == "n" and text.isdigit() and len(text) <= 4):
        return None
    m = re.fullmatch(r"(?P<scale>천?[만억]|천)(?P<tail>\w*)", _word(toks, i + 1))
    if not m:
        return None
    tail = m.group("tail")
    if tail and not (_KO_ANCHOR.fullmatch(tail) or re.fullmatch(_KO_PARTICLE_RUN, tail)):
        return None
    scale = 1
    for c in m.group("scale"):
        scale *= {"천": 1000, "만": 10_000, "억": 100_000_000}[c]
    value, end = int(text) * scale, i + 2
    # "240만 3118" continues with the written remainder
    if not tail and scale >= 10_000 and end < len(toks):
        rest_kind, rest = toks[end]
        if rest_kind == "n" and rest.isdigit() and int(rest) < scale:
            value, end = value + int(rest), end + 1
    return end, [("n", str(value))] + ([("w", tail)] if tail else [])


def _ko_digit_run(toks: list, i: int, cued: bool):
    """Digit-by-digit readings: 7 or more digits, or anything after 내선."""
    digits, j, tail = "", i, ""
    while j < len(toks) and not tail:
        kind, text = toks[j]
        if cued and kind == "n" and text.isdigit():
            digits, j = digits + text, j + 1
            continue
        if kind != "w":
            break
        k = 0
        while k < len(text) and text[k] in _KO_SPOKEN_DIGITS:
            k += 1
        rest = text[k:]
        if not k or (rest and not (rest.startswith("번") and _KO_ANCHOR.fullmatch(rest))):
            break
        digits += "".join(str(_KO_SPOKEN_DIGITS[c]) for c in text[:k])
        j, tail = j + 1, rest
    if j == i or (not cued and len(digits) < 7):
        return None
    return j, [("n", digits)] + ([("w", tail)] if tail else [])


def fold_ko(toks: list) -> list:
    out: list = []
    i = 0
    while i < len(toks):
        cued = bool(out) and out[-1] == ("w", "내선")
        month = re.fullmatch(f"(유월|시월)({_KO_PARTICLE_RUN})", _word(toks, i))
        got = _ko_digit_run(toks, i, cued) or _ko_decimal(toks, i) or _ko_scaled_digits(toks, i)
        if not got and month:
            got = i + 1, [("w", _KO_MONTHS[month.group(1)] + month.group(2))]
        if not got and toks[i][0] == "w":
            got = _ko_span(toks, i)
        if got:
            i = got[0]
            out += got[1]
        else:
            out.append(toks[i])
            i += 1
    return out



# --- Catalan ------------------------------------------------------------------
# Catalan uses the long scale ("cent mil" = 100000), and the engine's tokenizer
# splits on hyphens, so "dos-cents" arrives as ["dos", "cents"] and "vint-i-un"
# as ["vint", "i", "un"]. The conjunction "i" joins tens and unit for 21-29
# ("vint-i-dos" = 22), and may join the hundreds and the rest ("cent i un" =
# 101). "cent" never takes "un" for exactly 100.

_CA_UNITS = {
    "zero": 0, "u": 1, "un": 1, "una": 1, "uns": 1, "unes": 1, "dos": 2, "tres": 3,
    "quatre": 4, "cinc": 5, "sis": 6, "set": 7, "vuit": 8, "nou": 9,
}
_CA_TEENS = {
    "deu": 10, "onze": 11, "dotze": 12, "tretze": 13, "catorze": 14, "quinze": 15,
    "setze": 16, "disset": 17, "divuit": 18, "dinou": 19,
}
_CA_TENS = {
    "vint": 20, "trenta": 30, "quaranta": 40, "cinquanta": 50, "seixanta": 60,
    "setanta": 70, "vuitanta": 80, "noranta": 90,
}
_CA_HUNDREDS = {"cent": 100, "cents": 100}

_CA_ORDINALS = {
    "primer": 1, "primera": 1, "segon": 2, "segona": 2, "tercer": 3, "tercera": 3,
    "quart": 4, "quarta": 4, "cinquè": 5, "cinquena": 5, "sisè": 6, "sisena": 6,
    "setè": 7, "setena": 7, "vuitè": 8, "vuitena": 8, "novè": 9, "novena": 9,
    "desè": 10, "desena": 10, "onzè": 11, "onzena": 11, "dotzè": 12, "dotzena": 12,
    "tredzè": 13, "tredzena": 13, "catorzè": 14, "catorzena": 14, "quinzè": 15,
    "quinzena": 15, "setzè": 16, "setzena": 16, "dissetè": 17, "dissetena": 17,
    "divuitè": 18, "divuitena": 18, "dinovè": 19, "dinovena": 19, "vintè": 20,
    "vintena": 20, "trentaè": 30, "trentaena": 30, "quarantaè": 40,
    "quarantaena": 40, "cinquantaè": 50, "cinquantaena": 50, "seixantaè": 60,
    "seixantaena": 60, "setantaè": 70, "setantaena": 70, "vuitantaè": 80,
    "vuitantaena": 80, "norantaè": 90, "norantaena": 90, "centè": 100,
    "centena": 100,
}
# The word that follows the ordinal suffix gives the cardinal to compose with.
_CA_ORDINAL_BASE = {
    "primer": "un", "primera": "un",
    "segon": "dos", "segona": "dos",
    "tercer": "tres", "tercera": "tres",
    "quart": "quatre", "quarta": "quatre",
    "cinquè": "cinc", "cinquena": "cinc",
    "sisè": "sis", "sisena": "sis",
    "setè": "set", "setena": "set",
    "vuitè": "vuit", "vuitena": "vuit",
    "novè": "nou", "novena": "nou",
    "desè": "deu", "desena": "deu",
    "onzè": "onze", "onzena": "onze",
    "dotzè": "dotze", "dotzena": "dotze",
    "tredzè": "tretze", "tredzena": "tretze",
    "catorzè": "catorze", "catorzena": "catorze",
    "quinzè": "quinze", "quinzena": "quinze",
    "setzè": "setze", "setzena": "setze",
    "dissetè": "disset", "dissetena": "disset",
    "divuitè": "divuit", "divuitena": "divuit",
    "dinovè": "dinou", "dinovena": "dinou",
    "vintè": "vint", "vintena": "vint",
    "trentaè": "trenta", "trentaena": "trenta",
    "quarantaè": "quaranta", "quarantaena": "quaranta",
    "cinquantaè": "cinquanta", "cinquantaena": "cinquanta",
    "seixantaè": "seixanta", "seixantaena": "seixanta",
    "setantaè": "setanta", "setantaena": "setanta",
    "vuitantaè": "vuitanta", "vuitantaena": "vuitanta",
    "norantaè": "noranta", "norantaena": "noranta",
    "centè": "cent", "centena": "cent",
}
# "un segon" is a time unit (one second), not an ordinal.
_CA_TIME_HOMOGRAPHS = frozenset({"segon", "segona"})


def _ca_below100(words: list, i: int):
    w = _at(words, i)
    if w is None:
        return None
    if w in _CA_UNITS:
        return i + 1, _CA_UNITS[w]
    if w in _CA_TEENS:
        return i + 1, _CA_TEENS[w]
    if w in _CA_TENS:
        base = _CA_TENS[w]
        # "vint-un" (21) arrives as two tokens after hyphen splitting
        unit = _CA_UNITS.get(_at(words, i + 1))
        if unit is not None:
            return i + 2, base + unit
        # "vint-i-dos" (22): the conjunction "i" joins tens and unit
        if _at(words, i + 1) == "i":
            unit = _CA_UNITS.get(_at(words, i + 2))
            if unit is not None:
                return i + 3, base + unit
        return i + 1, base
    return None


def _ca_below1000(words: list, i: int):
    w = _at(words, i)
    if w is None:
        return None
    # "dos-cents" = 200: the unit multiplies the hundreds word. The feminine
    # "dos-centes" is the same number, so both spellings fold.
    unit = _CA_UNITS.get(w)
    if unit is not None and unit >= 2 and _at(words, i + 1) in ("cents", "centes"):
        value, j = unit * 100, i + 2
        rest = _ca_below100(words, j)
        return (rest[0], value + rest[1]) if rest and rest[1] else (j, value)
    if w in _CA_HUNDREDS:
        value, j = _CA_HUNDREDS[w], i + 1
        # the "i" may join the hundreds and the rest, but only when a rest follows
        k = j + 1 if _at(words, j) == "i" else j
        rest = _ca_below100(words, k)
        if rest and rest[1]:
            return rest[0], value + rest[1]
        return j, value
    return _ca_below100(words, i)


def _ca_ordinal(toks: list, i: int, previous):
    kind, word = toks[i]
    if kind != "w":
        return None
    if word in _CA_TIME_HOMOGRAPHS and previous and (
        previous[0] == "n" or previous in (("w", "un"), ("w", "una"), ("w", "u"))
    ):
        return None
    # a multiplier before the ordinal word: "vint-i-dosè" -> 22
    for j in range(i, min(i + 5, len(toks))):
        base = _CA_ORDINAL_BASE.get(toks[j][1])
        if base is None:
            continue
        words = [t if k == "w" else None for k, t in toks[i:j]] + [base]
        got = _ca_below1000(words, 0)
        if got and got[0] == len(words) and got[1] <= 999:
            return j + 1, got[1]
    return None


CAT = NumberLang(
    below1000=_ca_below1000,
    thousand=frozenset({"mil", "miler"}),
    million=frozenset({"milió", "milions"}),
    articles=frozenset({"un", "una", "uns", "unes", "u"}),
    decimal_words=frozenset({"coma"}),
    ordinal=_ca_ordinal,
)


def fold_ca(toks: list) -> list:
    out = merge_cents(
        join_cued_digits(fold_numbers(toks, CAT), frozenset({"més"}), CAT.articles),
        frozenset({"euros"}), frozenset({"amb"}), frozenset({"cèntims", "cèntim", "centims"}),
    )
    # "les N i M" -> "les N M" (clock times), same shape as the Spanish rule
    for i in range(len(out) - 4, -1, -1):
        if (
            _is_word(out[i], ("les", "la")) and _is_int(out[i + 1], 0, 24)
            and _is_word(out[i + 2], ("i",)) and _is_int(out[i + 3], 0, 59)
        ):
            del out[i + 2]
    return out
