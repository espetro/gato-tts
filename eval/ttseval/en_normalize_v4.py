"""English normalization v4: v3 plus format-only fixes for spelled-out numbers.

Design rule (from the independent audit): unify pure notation variants of the
SAME semantics, never collapse distinctions a listener can hear.

v4 is a standalone copy of the v3 design with five changes (see
docs/normalization-v4-migration.md). It does not import v2 or v3, both frozen. Text is tokenized into
typed tokens (word, cardinal, ordinal, digit string); the type lives in a
Python object, never in the output text, so no internal marker can leak.
Both reference and hypothesis go through the same function.

Canonical forms:

- cardinal: plain digits, thousands commas removed, trailing decimal zeros
  dropped (`1,247`, `one thousand two hundred forty seven` -> `1247`)
- ordinal: digits plus suffix (`third`, `3rd` -> `3rd`); never equal to `3`
- money: `<amount> dollars|euros|pounds|cents`; the unit is part of the token
  stream (`$2.07`, `two dollars and seven cents` -> `2.07 dollars`;
  `$0.07` and `seven cents` -> `7 cents`). A dropped or changed unit differs.
- `/` -> `slash`, `@` -> `at`, `.` between letters/digits and a name -> `dot`,
  `+` before a digit -> `plus`, `%` -> `percent`, `://` -> `slash slash`
  (a `colon` right before `slash` is dropped, since writers and speakers both
  produce `https colon slash slash`)
- times `9:45` / `9.45 am` -> `9 45 am`; years `nineteen ninety nine`,
  `twenty twenty six` -> `1999`, `2026` (first part 19 or 20 only)
- spoken cardinals follow a strict grammar: `twelve forty seven` is `12 47`,
  not `1247`; it never merges with `one thousand two hundred forty seven`.

v4 changes, all FORMAT-only (they never repair a content error):

- G1 digit runs: spoken numbers below 100 (`fifteen`, `forty five`) join digit
  runs, so `one four fifteen five five five zero one three two` is one string.
  Spoken or scaled numbers of 100 or more never join a run.
- G2 spoken decimals: `point forty` is `.40`, `point one forty nine` is `.149`,
  and a cardinal after `point` of 100 or more (`point one thousand four hundred
  fifty nine`) is its digit string (`.1459`).
- G3 is deliberately NOT implemented. `two thousand four hundred three thousand
  one hundred eighteen` stays `2403 thousand 118`: the missing `million` is a
  content error and must keep scoring as one (pocket adjudication,
  docs/research/2026-12-22-pocket-numbers-adjudication.md).
- G4 abbreviations: `dr`/`doctor`, `prof`/`professor`, `st`/`saint`,
  `ave`/`avenue` are one word each.
- G5 scaled numbers: `2 million 403,118` is `2403118`. The scale word must be
  present, so `2 403118` (million dropped) is never `2403118`.

Digit-run policy (documented tradeoff, see docs/normalization-v3-migration.md):
runs of single digits (spoken `four four oh seven`, written `4 4 0 7`) and
US phone groups `(415) 555-0132` are merged into one digit string on BOTH
sides when the run has 4 or more digits. Shorter runs stay separate tokens.
Adjacent written digit groups totalling 10 or more digits are also one string
(ASR groupings like `1 4 1 15 555 0132`).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

_ONES = {w: i for i, w in enumerate(
    "one two three four five six seven eight nine".split(), start=1)}
_TEENS = {w: 10 + i for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 10**9, "trillion": 10**12}

_ORD_ONES = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9}
_ORD_TEENS = {"tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
              "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
              "seventeenth": 17, "eighteenth": 18, "nineteenth": 19}
_ORD_TENS = {"twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
             "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90}
_ORD_SCALES = {"hundredth": 100, "thousandth": 1_000, "millionth": 10**6}

_UNIT_WORDS = {
    "dollar": "dollars", "dollars": "dollars",
    "euro": "euros", "euros": "euros",
    "pound": "pounds", "pounds": "pounds",
    "cent": "cents", "cents": "cents",
}
_SYMBOL_UNIT = {"$": "dollars", "€": "euros", "£": "pounds"}
_ABBREV = {"dr": "doctor", "prof": "professor", "st": "saint", "ave": "avenue"}

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_TOKEN_RE = re.compile(
    rf"""
    (?P<phone>(?<![\d.,])(?:1[\s-]+)?\(?\d{{3}}\)?[\s-]*\d{{3}}[\s-]*\d{{4}}(?![\d]|[.,]\d))
  | (?P<cur>[$€£])\s*(?P<camt>{_NUM})
  | (?P<time>(?<![\d.,:])\d{{1,2}}:\d{{2}}(?![\d]))
  | (?P<num>{_NUM})(?P<suf>st|nd|rd|th)?(?![^\W\d_])
  | (?P<year_s>\d+s)\b
  | (?P<word>[^\W\d_]+(?:'[^\W\d_]+)*)
  | (?P<plus>\+(?=\s*[\d(]))
  | (?P<sym>[/@%])
    """,
    re.VERBOSE | re.UNICODE,
)
_AM_RE = re.compile(r"\ba\.m\.?(?![^\W_])")
_PM_RE = re.compile(r"\bp\.m\.?(?![^\W_])")
_TIME_DOT_RE = re.compile(r"\b(\d{1,2})\.(\d{2})(?=\s*(?:am|pm)\b)")
_DOT_RE = re.compile(r"(?<=[a-z0-9])\.(?=[a-z]{2})")
_PER_CENT_RE = re.compile(r"\bper\s+cent\b")


@dataclass
class _Tok:
    kind: str  # 'w' word, 'n' cardinal, 'o' ordinal, 'd' digit string
    text: str = ""
    val: Optional[Decimal] = None
    unit: Optional[str] = None
    words: bool = False  # cardinal came from spoken words
    scale: Optional[int] = None  # set when a written number was multiplied by a scale word


def _fmt(v: Decimal) -> str:
    if v == v.to_integral_value():
        return str(int(v))
    return format(v.normalize(), "f")


def _ord_suffix(n: int) -> str:
    if 10 <= n % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _is_single(t: _Tok) -> bool:
    return (
        t.kind == "n" and t.unit is None and t.val is not None
        and t.val == t.val.to_integral_value() and 0 <= t.val <= 9
    )


def _spoken_fraction(toks: list[_Tok], k: int):
    """Digits after `point`. Returns (digit string, next index) or None.

    Accepts single digits (`one four`), `oh`/`zero`, two-digit groups
    (`forty`, `forty nine`, `fifteen`) and one cardinal of 100 or more
    (`one thousand four hundred fifty nine` -> `1459`).
    """

    def word(i: int) -> Optional[str]:
        return toks[i].text if i < len(toks) and toks[i].kind == "w" else None

    big = _parse_spoken(toks, k) if k < len(toks) else None
    if big is not None and big[0].kind == "n" and big[0].val == big[0].val.to_integral_value():
        if big[0].val >= 100:
            return str(int(big[0].val)), big[1]
    digits = ""
    while True:
        w = word(k)
        if w in _ONES:
            digits += str(_ONES[w])
            k += 1
        elif w in ("zero", "oh"):
            digits += "0"
            k += 1
        elif w in _TEENS:
            digits += str(_TEENS[w])
            k += 1
        elif w in _TENS:
            if word(k + 1) in _ONES:
                digits += str(_TENS[w] + _ONES[word(k + 1)])
                k += 2
            else:
                digits += str(_TENS[w])
                k += 1
        else:
            break
    return (digits, k) if digits else None


def _parse_spoken(toks: list[_Tok], i: int):
    """Greedy spoken-number grammar starting at toks[i]. Returns (tok, next_i) or None."""
    if toks[i].kind != "w":
        return None
    w0 = toks[i].text
    if w0 == "zero":
        return _Tok("n", val=Decimal(0), words=True), i + 1

    total = 0
    cur = 0
    last: Optional[str] = None  # ones|teens|tens|hundred|scale
    last_scale = 10**13
    j = i
    consumed = 0
    ordinal = False

    def word(k: int) -> Optional[str]:
        return toks[k].text if k < len(toks) and toks[k].kind == "w" else None

    def is_numword(w: Optional[str]) -> bool:
        return w is not None and (w in _ONES or w in _TEENS or w in _TENS)

    while j < len(toks):
        w = word(j)
        if w is None:
            break
        free_tens = last in (None, "hundred", "scale")
        if w in _ONES:
            if last in ("ones", "teens") or cur % 10 or 10 <= cur % 100 <= 19:
                break
            cur += _ONES[w]
            last = "ones"
        elif w in _TEENS:
            if not free_tens:
                break
            cur += _TEENS[w]
            last = "teens"
        elif w in _TENS:
            if not free_tens:
                break
            cur += _TENS[w]
            last = "tens"
        elif w == "hundred":
            if last == "ones" and 1 <= cur <= 9 and cur == cur % 10:
                cur *= 100
            elif consumed == 0:
                cur = 100
            elif last == "ones" and total == 0 and cur < 10:
                cur *= 100
            else:
                break
            last = "hundred"
        elif w in _SCALES:
            s = _SCALES[w]
            if cur == 0 or s >= last_scale:
                break
            total += cur * s
            cur = 0
            last_scale = s
            last = "scale"
        elif w == "and":
            if consumed > 0 and last in ("hundred", "scale") and is_numword(word(j + 1)):
                j += 1
                consumed += 1
                continue
            break
        elif w in _ORD_ONES:
            if last in ("ones", "teens") or cur % 10 or 10 <= cur % 100 <= 19:
                break
            cur += _ORD_ONES[w]
            ordinal = True
            j += 1
            consumed += 1
            break
        elif w in _ORD_TEENS or w in _ORD_TENS:
            if not free_tens:
                break
            cur += _ORD_TEENS.get(w) or _ORD_TENS[w]
            ordinal = True
            j += 1
            consumed += 1
            break
        elif w in _ORD_SCALES:
            s = _ORD_SCALES[w]
            if s == 100:
                if last == "ones" and cur < 10:
                    cur *= 100
                elif consumed == 0:
                    cur = 100
                else:
                    break
            else:
                if cur == 0 or s >= last_scale:
                    break
                total += cur * s
                cur = 0
            ordinal = True
            j += 1
            consumed += 1
            break
        else:
            break
        j += 1
        consumed += 1

    if consumed == 0:
        return None
    value = Decimal(total + cur)
    if ordinal:
        return _Tok("o", val=value, words=True), j

    # spoken decimals: "three point one four", "one thousand twenty three point forty"
    if word(j) == "point":
        r = _spoken_fraction(toks, j + 1)
        if r is not None:
            digits, k = r
            return _Tok("n", val=Decimal(f"{value}.{digits}"), words=True), k
    return _Tok("n", val=value, words=True), j


def _tokenize(text: str) -> list[_Tok]:
    s = unicodedata.normalize("NFC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _AM_RE.sub("am", s)
    s = _PM_RE.sub("pm", s)
    s = _TIME_DOT_RE.sub(r"\1:\2", s)
    s = _PER_CENT_RE.sub("percent", s)
    s = s.replace("://", " slash slash ")
    s = _DOT_RE.sub(" dot ", s)

    out: list[_Tok] = []
    for m in _TOKEN_RE.finditer(s):
        k = m.lastgroup
        if m.group("phone"):
            out.append(_Tok("d", text=re.sub(r"\D", "", m.group("phone"))))
        elif m.group("cur"):
            amt = Decimal(m.group("camt").replace(",", ""))
            out.append(_Tok("n", val=amt, unit=_SYMBOL_UNIT[m.group("cur")]))
        elif m.group("time"):
            h, mm = m.group("time").split(":")
            out.append(_Tok("n", val=Decimal(int(h))))
            if mm.startswith("0"):
                out.append(_Tok("n", val=Decimal(0)))
                out.append(_Tok("n", val=Decimal(int(mm[1]))))
            else:
                out.append(_Tok("n", val=Decimal(int(mm))))
        elif m.group("num"):
            raw = m.group("num").replace(",", "")
            suf = m.group("suf")
            if suf and "." not in raw:
                out.append(_Tok("o", val=Decimal(raw)))
            elif len(raw) > 1 and raw.startswith("0") and "." not in raw:
                out.append(_Tok("d", text=raw))
            else:
                out.append(_Tok("n", val=Decimal(raw)))
        elif m.group("year_s"):
            out.append(_Tok("w", text=m.group("year_s")))
        elif m.group("word"):
            wtxt = m.group("word").strip("'") or m.group("word")
            out.append(_Tok("w", text=_ABBREV.get(wtxt, wtxt)))
        elif m.group("plus"):
            out.append(_Tok("w", text="plus"))
        else:
            out.append(_Tok("w", text={"/": "slash", "@": "at", "%": "percent"}[m.group("sym")]))
        del k
    return out


def _parse_spoken_numbers(toks: list[_Tok]) -> list[_Tok]:
    out: list[_Tok] = []
    i = 0
    while i < len(toks):
        r = _parse_spoken(toks, i)
        if r is None:
            out.append(toks[i])
            i += 1
        else:
            out.append(r[0])
            i = r[1]
    return out


def _apply_multipliers(toks: list[_Tok]) -> list[_Tok]:
    """`5 million`, `$5 million`, `2.5 billion` -> scaled value."""
    out: list[_Tok] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if (
            t.kind == "n" and not t.words and nxt is not None
            and nxt.kind == "w" and nxt.text in _SCALES
        ):
            out.append(_Tok("n", val=t.val * _SCALES[nxt.text], unit=t.unit, scale=_SCALES[nxt.text]))
            i += 2
            continue
        out.append(t)
        i += 1
    return _join_scaled(out)


def _join_scaled(toks: list[_Tok]) -> list[_Tok]:
    """G5: `2 million 403,118` / `2 million 403 thousand` -> one number.

    The first token must carry a scale word and the second must be an integer
    in the next lower groups (at least scale/1000, below scale; three digits
    or more for thousand). Without the scale word nothing joins.
    """
    out: list[_Tok] = []
    for t in toks:
        prev = out[-1] if out else None
        if (
            prev is not None and prev.scale and prev.kind == "n" and t.kind == "n"
            and prev.unit is None and t.unit is None and prev.val == prev.val.to_integral_value()
            and t.val == t.val.to_integral_value()
            and max(prev.scale // 1000, 100 if prev.scale == 1000 else 1) <= t.val < prev.scale
            and (t.scale is None or t.scale < prev.scale)
        ):
            out[-1] = _Tok("n", val=prev.val + t.val, scale=t.scale, words=prev.words)
            continue
        out.append(t)
    return out


def _resolve_oh(toks: list[_Tok]) -> list[_Tok]:
    """`oh` is a zero only when it touches a single digit."""
    toks = list(toks)

    def single_at(k: int) -> bool:
        return 0 <= k < len(toks) and _is_single(toks[k])

    for rng in (range(len(toks)), range(len(toks) - 1, -1, -1)):
        for k in rng:
            if toks[k].kind == "w" and toks[k].text == "oh" and (
                single_at(k - 1) or single_at(k + 1)
            ):
                toks[k] = _Tok("n", val=Decimal(0), words=True)
    return toks


def _merge_years(toks: list[_Tok]) -> list[_Tok]:
    out: list[_Tok] = []
    i = 0

    def is_int(t: _Tok, lo: int, hi: int) -> bool:
        return (
            t.kind == "n" and t.words and t.unit is None
            and t.val == t.val.to_integral_value() and lo <= t.val <= hi
        )

    while i < len(toks):
        t = toks[i]
        if is_int(t, 19, 20) and t.val in (19, 20) and i + 1 < len(toks):
            a = toks[i + 1]
            if is_int(a, 10, 99):
                out.append(_Tok("n", val=t.val * 100 + a.val))
                i += 2
                continue
            if (
                i + 2 < len(toks) and is_int(a, 0, 0)
                and is_int(toks[i + 2], 1, 9)
            ):
                out.append(_Tok("n", val=t.val * 100 + toks[i + 2].val))
                i += 3
                continue
        out.append(t)
        i += 1
    return out


def _attach_units(toks: list[_Tok]) -> list[_Tok]:
    out: list[_Tok] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if (
            t.kind == "n" and t.unit is None and nxt is not None
            and nxt.kind == "w" and nxt.text in _UNIT_WORDS
        ):
            t = _Tok("n", val=t.val, unit=_UNIT_WORDS[nxt.text], words=t.words)
            i += 1
        out.append(t)
        i += 1
    # `$2 and 7 cents` -> 2.07 dollars
    merged: list[_Tok] = []
    i = 0
    while i < len(out):
        t = out[i]
        if t.kind == "n" and t.unit == "dollars":
            j = i + 1
            if j < len(out) and out[j].kind == "w" and out[j].text == "and":
                j += 1
            if (
                j < len(out) and out[j].kind == "n" and out[j].unit == "cents"
                and out[j].val == out[j].val.to_integral_value() and out[j].val < 100
            ):
                merged.append(_Tok("n", val=t.val + out[j].val / 100, unit="dollars"))
                i = j + 1
                continue
        merged.append(t)
        i += 1
    for t in merged:
        if t.kind == "n" and t.unit == "dollars" and 0 < t.val < 1:
            t.val, t.unit = t.val * 100, "cents"
    return merged


def _merge_digit_runs(toks: list[_Tok]) -> list[_Tok]:
    out: list[_Tok] = []
    i = 0
    while i < len(toks):
        if not (_is_single(toks[i]) or toks[i].kind == "d"):
            out.append(toks[i])
            i += 1
            continue
        j = i
        digits = ""
        n_singles = n_d = 0
        while j < len(toks) and (_is_single(toks[j]) or toks[j].kind == "d"):
            if toks[j].kind == "d":
                digits += toks[j].text
                n_d += 1
            else:
                digits += str(int(toks[j].val))
                n_singles += 1
            j += 1
        count = j - i
        if (n_d and count >= 2) or n_singles >= 4:
            out.append(_Tok("d", text=digits))
        else:
            out.extend(toks[i:j])
        i = j
    return out


def _is_written_int(t: _Tok) -> bool:
    return (
        t.kind == "n" and not t.words and t.unit is None and t.scale is None
        and t.val == t.val.to_integral_value()
    )


def _merge_long_digit_groups(toks: list[_Tok]) -> list[_Tok]:
    """Adjacent digit groups are one identifier (G1).

    Two tiers. Written groups of any size and spoken numbers below 100 join
    when the run totals 10 or more digits (`1 4 1 15 555 0132`,
    `1 4 15 5550132`). A run built only from digit strings, single digits,
    spoken numbers below 100 and written groups of at most two digits joins
    from 7 digits. Spoken numbers of 100 or more and scaled numbers never
    join, so a dropped scale word (`two thousand four hundred three one
    hundred eighteen`) is never repaired into `2403118`.
    """

    def spoken_small(t: _Tok) -> bool:
        return (
            t.kind == "n" and t.words and t.unit is None and t.scale is None
            and t.val == t.val.to_integral_value() and 0 <= t.val < 100
        )

    def member(t: _Tok) -> bool:
        if t.scale is not None:
            return False
        if t.kind == "n" and t.words:
            return spoken_small(t)
        return t.kind == "d" or _is_single(t) or _is_written_int(t)

    def small(t: _Tok) -> bool:
        return t.kind == "d" or _is_single(t) or spoken_small(t) or (
            _is_written_int(t) and t.val < 100)

    def digits(t: _Tok) -> str:
        return t.text if t.kind == "d" else str(int(t.val))

    out: list[_Tok] = []
    i = 0
    while i < len(toks):
        if not member(toks[i]):
            out.append(toks[i])
            i += 1
            continue
        j = i
        while j < len(toks) and member(toks[j]):
            j += 1
        run = toks[i:j]
        joined = "".join(digits(t) for t in run)
        if len(run) >= 2 and (
            len(joined) >= 10 or (len(joined) >= 7 and all(small(t) for t in run))
        ):
            out.append(_Tok("d", text=joined))
        else:
            out.extend(run)
        i = j
    return out


def _drop_colon(toks: list[_Tok]) -> list[_Tok]:
    return [
        t for k, t in enumerate(toks)
        if not (
            t.kind == "w" and t.text == "colon"
            and k + 1 < len(toks) and toks[k + 1].kind == "w" and toks[k + 1].text == "slash"
        )
    ]


def _render(t: _Tok) -> str:
    if t.kind == "w":
        return t.text
    if t.kind == "d":
        return t.text
    if t.kind == "o":
        n = int(t.val)
        return f"{n}{_ord_suffix(n)}"
    s = _fmt(t.val)
    return f"{s} {t.unit}" if t.unit else s


def normalize_english_v4(text: str) -> str:
    toks = _tokenize(text)
    toks = _parse_spoken_numbers(toks)
    toks = _apply_multipliers(toks)
    toks = _resolve_oh(toks)
    toks = _merge_years(toks)
    toks = _attach_units(toks)
    toks = _drop_colon(toks)
    toks = _merge_digit_runs(toks)
    toks = _merge_long_digit_groups(toks)
    return " ".join(_render(t) for t in toks)
