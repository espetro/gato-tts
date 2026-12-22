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
        orphan = after_number and words[i] in (lang.thousand | lang.million)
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
