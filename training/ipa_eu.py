"""Rule-based Basque text to IPA.

Own code, no espeak-ng (GPL) and no dictionary data. Basque spelling is close to
its sounds, so rules cover it. A model learns this converter's conventions, so
training and inference must use this same module. No torch or package imports.

Conventions: standard Basque (batua) with the central accent, broad phonemic.
z is s and s is ʂ (tongue tip); tz, ts, tx are ʦ, ꭧ, ʧ. j is ʝ and h is silent.
After i, n and l before a vowel are ɲ and ʎ (baina, ilargi). The stress mark sits
right before the vowel of the second syllable, never the last one. Digits and
punctuation pass through: numbers are the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!¿¡-\"'…%$€"
PHONEMES = "a e i o u j w p b t d k ɡ c ɟ f s ʂ ʃ ʦ ꭧ ʧ m n ɲ ŋ l ʎ ʝ ɾ r x θ ˈ".split()

_VOWELS = "aeiouáéíóúü"
_BASE = dict(zip("áéíóúü", "aeiouu", strict=True))
_TWO = {"tz": "ʦ", "ts": "ꭧ", "tx": "ʧ", "dd": "ɟ", "tt": "c", "ll": "ʎ", "rr": "r", "ch": "ʧ", "sh": "ʃ", "ph": "f", "ck": "k"}
_ONE = {"b": "b", "v": "b", "d": "d", "f": "f", "g": "ɡ", "j": "ʝ", "k": "k", "l": "l", "m": "m", "n": "n", "ñ": "ɲ",
        "p": "p", "q": "k", "s": "ʂ", "t": "t", "w": "w", "x": "ʃ", "y": "ʝ", "z": "s", "ç": "s"}
_LETTER_NAMES = dict(zip("bcdfgjklmnñpqrstvwxz", (
    "be ze de efe ge jota ka ele eme ene eñe pe ku erre ese te uve uvebikoitz ixa zeta").split(), strict=True))
_LETTER_NAMES |= {"h": "hatxe", "y": "igreko"}
# Function words that lean on their neighbour.
_UNSTRESSED = set("eta edo ez da du dut dute duen den dira ere bat ba al ote omen".split())


def _normalize(word: str) -> str:
    out = []
    for c in unicodedata.normalize("NFC", word.lower()):
        out.append(c if c in "áéíóúüñç" or c.isascii() else unicodedata.normalize("NFD", c)[0])
    return "".join(c for c in out if "a" <= c <= "z" or c in "áéíóúüñç")


def word_to_ipa(word: str) -> str:
    w = _normalize(word)
    if not w:
        return ""
    if len(w) == 1 and w in _LETTER_NAMES:
        return word_to_ipa(_LETTER_NAMES[w])
    if not any(c in _VOWELS + "y" for c in w):  # "km": spelled out
        return " ".join(word_to_ipa(_LETTER_NAMES[c]) for c in w)

    phones: list[str] = []
    nuclei: list[int] = []
    i = 0
    while i < len(w):
        c, nxt = w[i], w[i + 1] if i + 1 < len(w) else ""
        prev = w[i - 1] if i else ""
        if c in _VOWELS or (c == "y" and nxt not in _VOWELS):
            v = _BASE.get(c, "i" if c == "y" else c)
            falling = nuclei and nuclei[-1] == len(phones) - 1 and (
                (v == "i" and prev in "aeo") or (v == "u" and prev in "ae"))
            if falling and c in "iuy":  # ai ei oi au eu
                phones.append({"i": "j", "u": "w"}[v])
            else:
                nuclei.append(len(phones))
                phones.append(v)
            i += 1
            continue
        step = 1
        two = c + nxt
        if two in _TWO:
            phones.append(_TWO[two])
            step = 2
        elif c in "nl" and nxt and nxt in _VOWELS and prev == "i":  # baina, ilargi
            if phones and phones[-1] == "j":
                phones.pop()
            phones.append("ɲ" if c == "n" else "ʎ")
        elif c == "ñ" and phones and phones[-1] == "j":
            phones[-1] = "ɲ"
        elif c == "r":
            phones.append("r" if not i or prev in "nls" else "ɾ")
        elif c == "c":  # only in foreign names
            phones.append("s" if nxt and nxt in "eiéí" else "k")
        elif c == "q" and nxt == "u" and i + 2 < len(w) and w[i + 2] in "eiéí":
            phones.append("k")
            step = 2
        elif c != "h":
            phones.append(_ONE[c])
            step = 2 if c == nxt else 1
        i += step

    if nuclei and w not in _UNSTRESSED:
        k = 1 if len(nuclei) > 2 else 0
        phones[nuclei[k]] = "ˈ" + phones[nuclei[k]]
    return "".join(phones)


def basque_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´]", "'", text)
    text = re.sub("[“”«»]", '"', text)
    text = re.sub("[—–]", "-", text)
    text = re.sub(r"\s+(?=[,.;:?!…])", "", text)
    parts = []
    for word, digit, other in re.findall(r"([^\W\d_]+)|(\d)|(.)", text, flags=re.S):
        parts.append(word_to_ipa(word) if word else digit if digit else other if other in PUNCTUATION else " ")
    s = re.sub(r"\s+", " ", "".join(parts)).strip()
    s = re.sub(r"(?<=\w)-(?=\w)", "", s)  # txiki-ertainak, EAJ-ren
    # "ez" hardens what follows: ez da, ez dut, ez gara, ez zen; ez naiz and ez luke lose the z.
    for a, b in (("d", "st"), ("ɡ", "sk"), ("b", "sp"), ("s", "ʦ"), ("n", "n"), ("l", "l")):
        s = re.sub(rf"\bes {a}(?=[^\W\d])", f"e{b}", s)
    s = re.sub(r"n(?= ?ˈ?[kɡx])", "ŋ", s)
    return re.sub(r"n(?= ?ˈ?[pbm])", "m", s)
