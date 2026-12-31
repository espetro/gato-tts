"""Rule-based Galician text to IPA.

Own code, no espeak-ng or Cotovía (both GPL) and no dictionary data: spelling and
stress rules, plus endings that decide open or closed e/o where spelling does not.
A model learns this converter's conventions, so training and inference must use
this same module. No torch or package imports.

Conventions: broad phonemic, standard accent without gheada or seseo. The stress
mark sits right before the stressed vowel. "ll" is ʝ, as most speakers say it
today. Digits and punctuation pass through: numbers are the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!¿¡-\"'…%$€"
PHONEMES = "a e ɛ i o ɔ u j w p b t d k ɡ f θ s ʃ ʧ m n ɲ ŋ l ʝ ɾ r ˈ".split()

_ACUTE = dict(zip("áéíóú", "aeiou", strict=True))
_VOWELS = "aeiouáéíóúüï"
_FRONT = "eiéíï"
_PLAIN = {"b": "b", "v": "b", "d": "d", "f": "f", "j": "ʃ", "k": "k", "l": "l", "m": "m", "n": "n",
          "ñ": "ɲ", "p": "p", "q": "k", "s": "s", "t": "t", "w": "w", "z": "θ", "ç": "s"}
_LETTER_NAMES = dict(zip("bcdfghjklmnñpqrstvwxyz", (
    "be ce de efe gue hache iota ca ele eme ene eñe pe cu erre ese te uve uvedobre xis igrego ceta").split(), strict=True))
_UNSTRESSED = set(
    "o a os as lo la los las e ou nin que se si me te che lle lles nos vos de do da dos das en no na nas "
    "por polo pola polos polas con co coa cos coas para pra ao aos ó ós sen mais un uns nun dun nuns duns".split())
_WORDS = {"é": "ˈɛ", "non": "nˈon", "unha": "ˈuŋa", "unhas": "ˈuŋas", "moi": "mˈoj", "hoxe": "ˈɔʃe",
          "esta": "ˈesta", "estas": "ˈestas", "ela": "ˈɛla", "elas": "ˈɛlas", "el": "ˈɛl", "eu": "ˈew"}
# Learned words where x is ks. Elsewhere it is ʃ, also in exemplo, existir and exame.
_KS = re.compile(r"[aá]xi[ls]|t[aá]xi|m[aá]xim|pr[oó]xim|sex[ou]|^l[eé]xi|^disl[eé]x|t[oó]xi|[oó]xid|onex|anex|fl[eé]x|ompl[eé]x|"
                 r"rtodox|arad[oó]x|sfix|saxo|boxe|n[eé]xo|a[uú]xi|gal[aá]x|^(?:éxit|ex[oó]t|hex)")
# Stressed e/o without a written accent, by how the word goes on.
_OPEN_E = re.compile(
    r"e(?:l|la|las|les|lo|los|rr\w*|r[bcdglmnpqstvz]\w*|nci\w*|sta|stas|sto|stos|so|sos|sa|sas|ca|cas|"
    r"ct\w*|pt\w*|bre|bres|dra|dras|gra|gras|ro|ros|ria|rias|rio|rios|xio|xios|te|tes|z|ces)$")
_OPEN_O = re.compile(
    r"o(?:l|la|las|les|lo|los|sa|sas|r[cdglmnpqtvz]\w*|rr\w*|ta|tas|te|tes|xe|ca|cas|co|cos|que|ques|"
    r"bra|bras|bre|bres|ra|ras|ria|rias|rio|rios|gra\w*|go|gos|ga|gas|sta|stas|stra|stras|ite|ites|l[ftv]\w*|pa|pas|"
    r"ns?tra|ct\w*|pt\w*|da|das|de|des|v[ae]|v[ae]s|z|ces|me|mes)$")


def _normalize(word: str) -> str:
    out = []
    for c in unicodedata.normalize("NFC", word.lower()):
        out.append(c if c in "áéíóúüïñç" or c.isascii() else unicodedata.normalize("NFD", c)[0])
    return "".join(c for c in out if "a" <= c <= "z" or c in "áéíóúüïñç")


def word_to_ipa(word: str) -> str:
    w = _normalize(word)
    if not w:
        return ""
    if w in _WORDS:
        return _WORDS[w]
    if len(w) == 1 and w in _LETTER_NAMES:
        return word_to_ipa(_LETTER_NAMES[w])
    if not any(c in _VOWELS + "y" for c in w):  # "km": spelled out
        return " ".join(word_to_ipa(_LETTER_NAMES.get(c, c)) for c in w)

    phones: list[str] = []
    nuclei: list[int] = []  # positions in phones that carry a syllable
    where: list[int] = []  # and in the spelling
    accent = None
    i = 0
    while i < len(w):
        c, nxt = w[i], w[i + 1] if i + 1 < len(w) else ""
        after = w[i + 2] if i + 2 < len(w) else ""
        if c in _VOWELS or (c == "y" and (not nxt or nxt not in _VOWELS)):
            base = {"y": "i", "ü": "u", "ï": "i"}.get(c, _ACUTE.get(c, c))
            follows = bool(nuclei) and nuclei[-1] == len(phones) - 1 and w[i - 1] in _VOWELS
            if c in "iuy" and follows:  # falling: cantei, falou, partiu, muito
                phones.append({"i": "j", "u": "w"}[base])
            elif c in "iu" and nxt and nxt in _VOWELS and nxt not in "iu":  # rising: historia, auga
                phones.append({"i": "j", "u": "w"}[base])
            else:
                nuclei.append(len(phones))
                where.append(i)
                phones.append(base)
                if c in _ACUTE:
                    accent = len(nuclei) - 1
            i += 1
            continue
        step = 1
        if c == "c" and nxt == "h":
            phones.append("ʧ")
            step = 2
        elif c == "n" and nxt == "h":
            phones.append("ŋ")
            step = 2
        elif c == "l" and nxt == "l":
            phones.append("ʝ" if after else "l")
            step = 2
        elif c == "p" and nxt == "h":
            phones.append("f")
            step = 2
        elif c == "s" and nxt == "h":
            phones.append("ʃ")
            step = 2
        elif c == "r":
            phones.append("r" if i == 0 or nxt == "r" or w[i - 1] in "nls" else "ɾ")
            step = 2 if nxt == "r" else 1
        elif c in "qg" and nxt == "u" and after and after in _FRONT:
            phones.append("k" if c == "q" else "ɡ")
            step = 2
        elif c == "g" and nxt == "ü":
            phones.extend("ɡw")
            step = 2
        elif c == "g":
            phones.append("ʃ" if nxt and nxt in _FRONT else "ɡ")  # only in foreign names
        elif c == "c":
            phones.append("θ" if nxt and nxt in _FRONT else "k")
            step = 2 if nxt == "k" else 1
        elif c == "x":
            hard = (nxt and nxt not in _VOWELS + "h") or not nxt or _KS.search(w)
            phones.extend("ks" if hard and i else "ʃ")
        elif c == "y":
            phones.append("ʝ")
        elif c != "h":
            phones.append(_PLAIN[c])
        if c == nxt and step == 1 and c not in "nc":
            step = 2
        i += step

    if nuclei and (accent is not None or w not in _UNSTRESSED):
        k = accent
        if k is None:
            glide_end = re.search(r"[jw][sn]?$", "".join(phones))  # animais, cantei
            flat = re.search(r"[aeiou](?:n|s|ns)?$", w) and not glide_end
            k = len(nuclei) - 2 if flat and len(nuclei) > 1 else len(nuclei) - 1
        v, rest = phones[nuclei[k]], w[where[k]:]
        if accent is None:
            if v == "e" and _OPEN_E.match(rest):
                v = "ɛ"
            elif v == "o" and _OPEN_O.match(rest):
                v = "ɔ"
        elif rest[0] in "éó" and (len(nuclei) - k > 2 or rest in ("é", "ó", "és", "ós")):  # filólogo, avó, café
            v = {"e": "ɛ", "o": "ɔ"}[v]
        phones[nuclei[k]] = "ˈ" + v
    return "".join(phones)


def galician_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´]", "'", text)
    text = re.sub("[“”«»]", '"', text)
    text = re.sub("[—–]", "-", text)
    text = re.sub(r"\s+(?=[,.;:?!…])", "", text)
    parts = []
    for word, digit, other in re.findall(r"([^\W\d_]+)|(\d)|(.)", text, flags=re.S):
        parts.append(word_to_ipa(word) if word else digit if digit else other if other in PUNCTUATION else " ")
    s = re.sub(r"\s+", " ", "".join(parts)).strip()
    s = re.sub(r"(?<=\w)-(?=\w)", "", s)  # facelo, todo-los: one spoken word
    s = re.sub(r"n(?=ˈ?[kɡ])", "ŋ", s)
    s = re.sub(r"n\b(?! ˈ?[td])", "ŋ", s)  # final n is velar: pan, un home
    return re.sub(r"[nŋ](?= ?[pbm])", "m", s)
