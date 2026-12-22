"""Engine for the v5 es/fr/de/ko normalizers: a copy of ml_normalize_common.py.

Two differences from v1, which stays frozen for the v4 epoch: punctuation emits a
break token, and an optional per-language `fold` rewrites each run between breaks
(spoken number words to digits, then markers). With `fold=None` the output equals
v1. See docs/normalization-v5-migration.md.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional

CURRENCY_SYMBOLS = ("€", "$", "¥", "£", "₩")

# English-style grouping (2,403,118). Needs two or more groups so a lone
# `1,247` stays a decimal comma in the European reading.
_EN_THOUSANDS = r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3}){2,}(?:\.\d+)?(?![\d,])"
_BARE_NUMBER = r"\d+(?:[.,]\d+)?"


@dataclass(frozen=True)
class LangConfig:
    plus_word: str
    thousands_re: str                       # locale thousands grouping (+ optional decimal comma)
    ordinal_digits_re: Optional[str] = None  # must contain (?P<od>\d+)
    ordinal_words: dict = field(default_factory=dict)
    pre_subs: tuple = ()                    # (pattern, replacement) on lowercased text
    word_map: dict = field(default_factory=dict)
    currency_words: dict = field(default_factory=dict)  # symbol -> word
    time_h_re: Optional[str] = None         # (?P<th>\d+)(?P<tm>\d+)? ; French `9 h 45`
    time_dot_re: Optional[str] = None       # (?P<dh>\d+)(?P<dm>\d+) ; `9.45`
    time_sep: str = ""                      # word emitted between hour and minute ("" or "h")
    split_apostrophe: bool = False
    fold_eszett: bool = False
    comma_always_thousands: bool = False    # ko: even single-group 1,247 is thousands
    fold: Optional[Callable] = None         # v5: list[(kind, text)] -> list[(kind, text)]


def _canon(raw: str, kind: str) -> str:
    if kind == "en_thou":
        s = raw.replace(",", "")
    elif kind == "thou":
        s = raw.replace(".", "").replace(" ", "").replace(",", ".")
    else:
        s = raw.replace(",", ".")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


_RX_CACHE: dict = {}


def _compile(cfg: LangConfig) -> re.Pattern:
    sym = "".join(re.escape(c) for c in CURRENCY_SYMBOLS)
    parts = [
        r"(?P<phone>\+\d[\d\s().\-]*\d)",
        r"(?P<dphone>(?<![\d.,])\d+(?:-\d+){2,}(?!\d))",
    ]
    if cfg.ordinal_digits_re:
        parts.append(rf"(?P<ord>{cfg.ordinal_digits_re})")
    if cfg.time_h_re:
        parts.append(rf"(?P<timeh>{cfg.time_h_re})")
    if cfg.time_dot_re:
        parts.append(rf"(?P<timed>{cfg.time_dot_re})")
    en_thou = _EN_THOUSANDS
    if cfg.comma_always_thousands:
        # single comma group already reads as thousands (Korean convention)
        en_thou = r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?(?![\d,])"
    parts += [
        r"(?P<timec>(?<![\d.,:])(?P<ch>\d{1,2}):(?P<cm>\d{2})(?![\d:]))",
        rf"(?P<thou>(?<![\d.,]){cfg.thousands_re})",
        rf"(?P<en_thou>{en_thou})",
        rf"(?P<dec>{_BARE_NUMBER})",
        r"(?P<word>[^\W\d_]\w*(?:'\w+)*|\w+)",
        rf"(?P<sym>[{sym}])",
        r"(?P<brk>[.,;:!?…¿¡()\[\]{}\"«»“”„—–\n/])",
    ]
    return re.compile("|".join(parts), re.UNICODE)


def normalize_with(text: str, cfg: LangConfig) -> str:
    rx = _RX_CACHE.get(id(cfg))
    if rx is None:
        rx = _RX_CACHE[id(cfg)] = _compile(cfg)
    s = unicodedata.normalize("NFC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u00a0", " ").replace("\u202f", " ")
    if cfg.fold_eszett:
        s = s.replace("ß", "ss")
    for pat, repl in cfg.pre_subs:
        s = re.sub(pat, repl, s)
    if cfg.split_apostrophe:
        s = s.replace("'", " ")

    toks: list[tuple[str, str]] = []  # (kind, text); kinds: w, n, o, c (currency word)
    for m in rx.finditer(s):
        gd = m.groupdict()
        kind = ""
        for name in ("phone", "dphone", "ord", "timeh", "timed", "timec", "thou", "en_thou", "dec", "word", "sym", "brk"):
            if gd.get(name) is not None:
                kind = name
                break
        if kind == "phone":
            toks += [("w", cfg.plus_word), ("n", re.sub(r"\D", "", m.group("phone")))]
        elif kind == "dphone":
            toks.append(("n", m.group("dphone").replace("-", "")))
        elif kind == "ord":
            toks.append(("o", str(int(m.group("od")))))
        elif kind == "timeh":
            toks += [("n", str(int(m.group("th")))), ("w", "h")]
            if m.group("tm"):
                toks.append(("n", m.group("tm")))
        elif kind == "timed":
            toks += [("n", str(int(m.group("dh")))), ("w", cfg.time_sep), ("n", m.group("dm"))]
        elif kind == "timec":
            toks += [("n", str(int(m.group("ch")))), ("w", cfg.time_sep), ("n", m.group("cm"))]
        elif kind in ("thou", "en_thou", "dec"):
            toks.append(("n", _canon(m.group(kind), kind)))
        elif kind == "word":
            w = m.group("word")
            if w in cfg.ordinal_words:
                toks.append(("o", str(cfg.ordinal_words[w])))
            else:
                toks.append(("w", cfg.word_map.get(w, w)))
        elif kind == "sym":
            toks.append(("c", cfg.currency_words[m.group("sym")]))
        elif kind == "brk":
            toks.append(("b", ""))

    # Fold each run between breaks, then drop the breaks so later passes see the v1 stream.
    folded: list[tuple[str, str]] = []
    run: list[tuple[str, str]] = []
    for tok in toks + [("b", "")]:
        if tok[0] != "b":
            if tok[1]:
                run.append(tok)
            continue
        if run:
            folded += cfg.fold(run) if cfg.fold else run
            run = []
    toks = folded

    # `$5` / `€5` reads "5 dollars": move a currency word that precedes a number behind it.
    for i in range(len(toks) - 1):
        if toks[i][0] == "c" and toks[i + 1][0] == "n":
            toks[i], toks[i + 1] = toks[i + 1], toks[i]
    return " ".join(t[1] + ("\u00b0" if t[0] == "o" else "") for t in toks if t[1])
