"""Rule-based Spanish text to IPA, and the symbol table an IPA student reads.

Own code, no espeak-ng (GPL) and no dictionary data. Training and inference must
use this same module: a student learns this converter's conventions, not IPA in
general. No torch or package imports, so the eval adapter can load it by path.

Conventions: broad phonemic, keeping the distinctions spelling makes (θ/s, ʎ/ʝ),
because the voice decides whether they merge. The stress mark sits right before
the stressed vowel. Digits and punctuation pass through: numbers are the
verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!¿¡-\"'…%$€"
PHONEMES = "a e i o u j w p b t d k ɡ f θ s x m n ɲ l ʎ ʝ ɾ r ʃ ʧ ˈ".split()
# Append only: ids are baked into trained checkpoints.
SYMBOLS = [*PUNCTUATION, *"0123456789", *PHONEMES]
SYMBOL_IDS = {s: i for i, s in enumerate(SYMBOLS)}

# The spelling whose released-model embedding seeds each phoneme's row.
SEED_SPELLING = {
    "j": "i", "w": "u", "ɡ": "g", "θ": "z", "x": "j", "ɲ": "ñ", "ʎ": "ll", "ʝ": "y",
    "ɾ": "r", "r": "rr", "ʃ": "s", "ʧ": "ch", "ˈ": "'",
}

_UNSTRESSED = set(
    "el la los las lo un de del al a en con por para sin y e o u que se me te le les nos os "
    "mi tu su mis tus sus si ni como pero porque cuando donde".split())
_LETTER_NAMES = dict(zip("bcdfghjklmnñpqrstvwxyz", (
    "be ce de efe ge hache jota ka ele eme ene eñe pe cu erre ese te uve uvedoble equis "
    "igriega zeta").split(), strict=True))
_RESPELL = {"méxico": "méjico", "mexicano": "mejicano", "mexicana": "mejicana",
            "mexicanos": "mejicanos", "mexicanas": "mejicanas", "texas": "tejas",
            "oaxaca": "oajaca"}
_ACUTE = dict(zip("áéíóú", "aeiou", strict=True))
_VOWELS = "aeiouáéíóúü"
_PLAIN = {"b": "b", "v": "b", "d": "d", "f": "f", "j": "x", "k": "k", "l": "l", "m": "m",
          "n": "n", "ñ": "ɲ", "p": "p", "q": "k", "s": "s", "t": "t", "w": "w", "z": "θ"}


def _normalize(word: str) -> str:
    """Lower case; fold accents Spanish does not use (ç, ã, è) to the base letter."""
    out = []
    for c in unicodedata.normalize("NFC", word.lower()):
        if c in "áéíóúüñ" or c.isascii():
            out.append(c)
        else:
            out.append(unicodedata.normalize("NFD", c)[0])
    return "".join(c for c in out if "a" <= c <= "z" or c in "áéíóúüñ")


def word_to_ipa(word: str) -> str:
    w = _normalize(word)
    if not w:
        return ""
    if len(w) == 1 and w in _LETTER_NAMES and w != "y":
        return word_to_ipa(_LETTER_NAMES[w])
    if not any(c in _VOWELS + "y" for c in w):  # "km", "www": spelled out
        return " ".join(word_to_ipa(_LETTER_NAMES[c]) for c in w)
    w = _RESPELL.get(w, w)
    if w.endswith("mente") and len(w) > 7:  # these adverbs keep the adjective's stress too
        return word_to_ipa(w[:-5]) + "mˈente"

    phones: list[str] = []
    nuclei: list[int] = []  # positions in phones that carry a syllable
    accent = None
    i = 0
    while i < len(w):
        c, nxt = w[i], w[i + 1] if i + 1 < len(w) else ""
        after = w[i + 2] if i + 2 < len(w) else ""
        if c in _VOWELS or (c == "y" and (not nxt or nxt not in _VOWELS)):
            base = "i" if c == "y" else "u" if c == "ü" else _ACUTE.get(c, c)
            weak = c in "iuüy"
            if weak and nxt and nxt in _VOWELS:
                # word-initial hi+vowel is a consonant ("hielo")
                phones.append({"i": "j", "u": "w"}[base])
            elif weak and i and w[i - 1] in _VOWELS and nuclei and nuclei[-1] == len(phones) - 1:
                phones.append({"i": "j", "u": "w"}[base])
            else:
                nuclei.append(len(phones))
                phones.append(base)
                if c in _ACUTE:
                    accent = nuclei[-1]
            i += 1
            continue
        step = 1
        if c == "c" and nxt == "h":
            phones.append("ʧ")
            step = 2
        elif c == "s" and nxt == "h":
            phones.append("ʃ")
            step = 2
        elif c == "p" and nxt == "h":
            phones.append("f")
            step = 2
        elif c == "l" and nxt == "l":
            phones.append("ʎ" if after else "l")
            step = 2
        elif c == "r" and nxt == "r":
            phones.append("r")
            step = 2
        elif c == "r":
            phones.append("r" if i == 0 or w[i - 1] in "nls" else "ɾ")
        elif c == "q" and nxt == "u" and after and after in "eiéí":
            phones.append("k")
            step = 2
        elif c == "g" and nxt == "u" and after and after in "eiéí":
            phones.append("ɡ")
            step = 2
        elif c == "g":
            phones.append("x" if nxt and nxt in "eiéí" else "ɡ")
        elif c == "c" and nxt == "k":
            phones.append("k")
            step = 2
        elif c == "c":
            phones.append("θ" if nxt and nxt in "eiéí" else "k")
        elif c == "x":
            phones.extend("s" if i == 0 else "ks")
        elif c == "y":
            phones.append("ʝ")
        elif c != "h":
            phones.append(_PLAIN[c])
        if c == nxt and step == 1 and c not in "nc":  # "pizza", "twitter"
            step = 2
        i += step

    if nuclei and (accent is not None or w not in _UNSTRESSED):
        if accent is None:
            penultimate = w[-1] in "aeiouns" and len(nuclei) > 1
            accent = nuclei[-2] if penultimate else nuclei[-1]
        phones.insert(accent, "ˈ")
    return "".join(phones)


def spanish_to_ipa(text: str) -> str:
    text = re.sub(r"\[[\s_]*\]", " ", text)  # YODAS censor marks
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("—", "-")
    parts = []
    for word, digit, other in re.findall(r"([^\W\d_]+)|(\d)|(.)", text, flags=re.S):
        if word:
            parts.append(word_to_ipa(word))
        elif digit:
            parts.append(digit if digit in SYMBOL_IDS else "")
        else:
            parts.append(other if other in SYMBOL_IDS else " ")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def encode_spanish(text: str) -> list[int]:
    return [SYMBOL_IDS[s] for s in spanish_to_ipa(text)] or [SYMBOL_IDS[" "]]


FRONTENDS = {"es": encode_spanish}
