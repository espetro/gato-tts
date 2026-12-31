"""Rule-based Central Catalan text to IPA.

Own code, no espeak-ng (GPL) and no dictionary data: spelling rules plus short
word lists for what spelling does not show (open or closed e/o, silent final r,
unstressed function words). A student learns this converter's conventions, so
training and inference must use this same module. No torch or package imports.

Conventions: broad phonemic. The stress mark sits right before the stressed
vowel. Unstressed a/e and o reduce to ə and u. Digits and punctuation pass
through: numbers are the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!¿¡-\"'…%$€"
PHONEMES = "a e ɛ i o ɔ u ə j w p b t d k ɡ f s z ʃ ʒ ʦ ʣ ʧ ʤ m n ɲ ŋ l ʎ ɾ r ˈ".split()

_VOWELS = "aàeèéiíïoòóuúü"
_BASE = {"à": "a", "è": "ɛ", "é": "e", "í": "i", "ï": "i", "ò": "ɔ", "ó": "o", "ú": "u", "ü": "u"}
_MARKED = "àèéíòóú"
_FRONT = "eèéiíï"
_VOICED = "bdɡzʒʣʤmnɲŋlʎr"
_TO_VOICED = {"s": "z", "ʃ": "ʒ", "ʧ": "ʤ", "ʦ": "ʣ"}
_TO_VOICELESS = {"b": "p", "d": "t", "ɡ": "k", "z": "s", "ʒ": "ʧ", "ʣ": "ʦ", "ʤ": "ʧ"}

_UNSTRESSED = set(
    "el la els les lo los en na n l d s m t de del dels a al als per pel pels que i o amb em et "
    "es ens us se me te li ho hi ne sa ses son ma ta mon ton si ni ls ns".split())
_PRONOUNS = set("me te se lo la li los les ho hi ne en nos vos us n l m t s ls ns".split())
_WORDS = {  # irregular or too frequent to leave to the rules
    "amb": "əm", "és": "ˈes", "una": "ˈunə", "un": "ˈun", "no": "nˈo", "ho": "u", "hi": "i",
    "o": "o", "si": "si", "ni": "ni", "més": "mˈes", "tot": "tˈot", "tots": "tˈots",
    "tota": "tˈotə", "totes": "tˈotəs", "dos": "dˈos", "home": "ˈɔmə", "homes": "ˈɔməs",
    "dona": "dˈɔnə", "dones": "dˈɔnəs", "bona": "bˈɔnə", "bones": "bˈɔnəs", "bon": "bˈɔn",
    "bo": "bˈɔ", "com": "kˈom", "on": "ˈon", "meu": "mˈew", "teu": "tˈew", "seu": "sˈew",
    "meus": "mˈews", "teus": "tˈews", "seus": "sˈews", "jo": "ʒˈɔ", "això": "əʃˈɔ",
    "així": "əʃˈi", "set": "sˈɛt", "deu": "dˈɛw", "sis": "sˈis", "fer": "fˈe", "ser": "sˈe",
    "dir": "dˈi", "dur": "dˈu", "clar": "klˈa", "por": "pˈo", "flor": "flˈɔ", "flors": "flˈɔs",
    "hora": "ˈɔɾə", "hores": "ˈɔɾəs", "ara": "ˈaɾə", "aquest": "əkˈɛt", "aquests": "əkˈɛts",
    "boca": "bˈokə", "jove": "ʒˈobə", "joves": "ʒˈobəs", "món": "mˈon",
    "dues": "dˈuəs", "nou": "nˈɔw", "vuit": "bˈujt", "cor": "kˈɔɾ", "lloc": "ʎˈɔk",
}
_KEEP_R = set(
    "amor humor favor error terror horror cor mar bar sospir futur honor rumor tumor vapor "
    "major menor millor pitjor inferior superior interior exterior anterior posterior "
    "tresor motor sector autor actor doctor director factor senior júnior llar far par "
    "impar militar popular regular similar particular familiar escolar solar vulgar "
    "titular singular circular muscular nuclear pur atur tenor licor vigor rigor respir calor sabor nàcar".split())
_HIATUS = re.compile(r"rein[^aeou]|reit|reun|coinc|coit|coin[^aeou]")
# Stressed e/o without a written accent, by how the word continues. First match wins.
_OPEN_E = re.compile(
    r"e(?:l|ls|la|les|li|len|lin|l·l\w*|rr\w*|ri|r[bcdfgjklmnpqstvxz]\w*|c|cs|ca|gi|na|nes|ni|nya|nyes|"
    r"nc|ncs|nca|nques|nç\w*|ns|nsa|nses|ndre|sa|ses|si|sos|sen|ssa|sses|sc|sca|sques|u|us|ure|i|ig|"
    r"t|ta|tes|ti|ten|tre|da|des|m|x\w*|pt\w*|ct\w*|n)$")
_CLOSED_O = re.compile(
    r"o(?:|n|ns|r|rs|ra|res|s|sa|sos|ses|sca|sques|na|nes|n[bcdfgkmpqtvz]\w*|m|ms|m[bp]\w*|rm\w*|rn\w*|"
    r"rd|rda|rdes|rr\w*|ix\w*|tx\w*|ll\w*|l[cgqz]\w*|p[aei]\w*|tr\w*|ç|da|des)$")


def _normalize(word: str) -> str:
    out = []
    for c in unicodedata.normalize("NFC", word.lower()):
        out.append(c if c in "àèéíïòóúüç·" or c.isascii() else unicodedata.normalize("NFD", c)[0])
    w = "".join(c for c in out if "a" <= c <= "z" or c in "àèéíïòóúüç·")
    return w


def _letters(w: str) -> tuple[list[str], list[int], list[int], int | None]:
    """Phones before stress and reduction, with the vowel positions, their
    spelling positions, and the vowel that carries a written accent."""
    phones: list[str] = []
    nuclei: list[int] = []
    where: list[int] = []
    accent = None
    n = len(w)
    i = 0

    def vowel_before() -> bool:
        return bool(phones) and bool(nuclei) and nuclei[-1] == len(phones) - 1

    while i < n:
        c = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        after = w[i + 2] if i + 2 < n else ""
        rest = w[i:]
        step = 1
        if c in _VOWELS:
            if c == "i" and vowel_before() and rest in ("ig", "igs"):  # roig, maig
                phones.append("ʧ")
                break
            if c == "i" and nxt == "x" and vowel_before():  # caixa, peix
                phones.append("ʃ")
                i += 2
                continue
            if c in "iu" and nxt and nxt in _VOWELS and (i == 0 or (w[:i] == "h")):
                phones.append("j" if c == "i" else "w")  # iode, hiena
            elif c in "iu" and vowel_before() and not (
                    re.match(r"i(r|rs|sme|smes|sta|stes)$", rest) or _HIATUS.match(w) and i < 4):
                phones.append("j" if c == "i" else "w")
            else:
                nuclei.append(len(phones))
                where.append(i)
                if c in _MARKED:
                    accent = len(nuclei) - 1
                phones.append(_BASE.get(c, c))
            i += 1
            continue
        prev = w[i - 1] if i else ""
        between = bool(prev) and prev in _VOWELS and bool(nxt) and nxt in _VOWELS
        if rest.startswith("l·l"):
            phones.append("l")
            step = 3
        elif rest.startswith("tll"):
            phones.append("ʎ")
            step = 3
        elif c == "l" and nxt == "l":
            phones.append("ʎ")
            step = 2
        elif c == "n" and nxt == "y":
            phones.append("ɲ")
            step = 2
        elif c == "t" and nxt == "x":
            phones.append("ʧ")
            step = 2
        elif c == "t" and nxt == "z":
            phones.append("ʣ")
            step = 2
        elif c in "td" and (nxt == "j" or (nxt == "g" and after and after in _FRONT)):
            phones.append("ʤ")
            step = 2
        elif c == "t" and nxt == "s":
            phones.append("ʦ")
            step = 2
        elif c == "s" and nxt == "s":
            phones.append("s")
            step = 2
        elif c == "x" and nxt == "c" and after and after in _FRONT:  # excés
            phones.extend("ks")
            step = 2
        elif c == "s" and nxt == "c" and after and after in _FRONT:
            phones.append("s")
            step = 2
        elif c == "s":
            phones.append("z" if between else "s")
        elif c == "ç":
            phones.append("s")
        elif c == "c" and nxt and nxt in _FRONT:
            phones.append("s")
        elif c == "c" and nxt == "h":
            phones.append("ʧ" if after and after in _FRONT else "k")
            step = 2
        elif c in "ck":
            phones.append("k")
            step = 2 if nxt in ("c", "k") and nxt and not (after and after in _FRONT) else 1
        elif c == "q":
            phones.append("k")
            if nxt == "u" and after and after in _FRONT:
                step = 2
            elif nxt and nxt in "uü":
                phones.append("w")
                step = 2
        elif c == "g" and rest == "g" and prev == "i":  # mig, desig
            phones.append("ʧ")
        elif c == "g" and nxt == "u" and after and after in _FRONT:
            phones.append("ɡ")
            step = 2
        elif c == "g" and nxt and nxt in "uü" and after and after in _VOWELS:
            phones.extend("ɡw")
            step = 2
        elif c == "g" and nxt and nxt in _FRONT:
            phones.append("ʒ")
        elif c == "g":
            phones.append("ɡ")
        elif c == "j":
            phones.append("ʒ")
        elif c == "x":
            if i == 0 or prev not in _VOWELS:
                phones.append("ʃ")
            elif w[:i] in ("e", "ine", "he") and nxt and nxt in _VOWELS + "h":
                phones.extend("ɡz")  # exemple
            else:
                phones.extend("ks")
        elif c == "r":
            phones.append("r" if i == 0 or nxt == "r" or prev in "nls" else "ɾ")
            step = 2 if nxt == "r" else 1
        elif c == "p" and nxt == "h":
            phones.append("f")
            step = 2
        elif c == "y":
            if nxt and nxt in _VOWELS:
                phones.append("j")
            elif vowel_before():
                phones.append("j")
            else:
                nuclei.append(len(phones))
                where.append(i)
                phones.append("i")
        elif c == "v":
            phones.append("b")
        elif c == "h" or c == "·":
            pass
        elif c in "bdfklmnptwz":
            phones.append(c)
            step = 2 if nxt == c else 1
        i += step
    return phones, nuclei, where, accent


def word_to_ipa(word: str, keep_r: bool = False) -> str:
    w = _normalize(word)
    if not w:
        return ""
    if w in _WORDS and not (keep_r and w.endswith("r")):
        return _WORDS[w]
    if w.endswith("ment") and re.search(f"[{_MARKED}]", w[:-4]):  # ràpidament keeps both stresses
        return word_to_ipa(w[:-4]) + "mˈen"
    phones, nuclei, where, accent = _letters(w)
    if not nuclei:
        return "".join(phones)

    stress = accent
    if stress is None:
        flat = re.search(r"[aeiouï](s|)$|[ei](n)$", w)  # a final diphthong takes the stress: heroi
        ends_flat = flat and where[-1] == len(w) - 1 - len(flat[1] or flat[2] or "")
        stress = len(nuclei) - 2 if ends_flat and len(nuclei) > 1 else len(nuclei) - 1

    unstressed = w in _UNSTRESSED
    # silent final r: infinitives, -er/-or nouns
    if (not keep_r and re.search(r"[aeiou]rs?$", w) and accent is None and len(nuclei) > 1
            and re.sub("s$", "", w) not in _KEEP_R and not re.search(r"(?:[ts]ors?|vers)$", w)):
        del phones[-2 if w.endswith("s") else -1]

    # quality of the stressed vowel, reduction of the rest
    for k, pos in enumerate(nuclei):
        v = phones[pos]
        if k == stress and not unstressed:
            if accent is None and v == "e":
                phones[pos] = "ɛ" if _OPEN_E.match(w[where[k]:]) else "e"
            elif accent is None and v == "o":
                phones[pos] = "o" if _CLOSED_O.match(w[where[k]:]) else "ɔ"
        else:
            following = phones[pos + 1] if pos + 1 < len(phones) else ""
            if v == "e" and following in ("a", "ɔ", "o") and not unstressed:
                phones[pos] = "e"  # teatre, real
            else:
                phones[pos] = {"a": "ə", "e": "ə", "ɛ": "ə", "o": "u", "ɔ": "u"}.get(v, v)
    if not unstressed:
        phones[nuclei[stress]] = "ˈ" + phones[nuclei[stress]]

    s = "".join(phones)
    s = s.replace("ʦ", "ts") if re.search("[mnl]ʦ$", s) else s
    s = re.sub(r"([mn])[pbtd](s?)$", r"\1\2", s)  # vent, camp, vents
    s = re.sub(r"n[kɡ](s?)$", r"ŋ\1", s)  # banc
    s = re.sub(r"l[td](s?)$", r"l\1", s)  # molt
    s = re.sub(r"mp(?=[tsk])", "m", s)  # compte, temps
    s = re.sub(r"n(ˈ?)(?=[kɡ])", r"ŋ\1", s)
    s = re.sub(r"n(?=[pbm])", "m", s)
    s = re.sub(r"b(?=ˈ?[sztkʃfp])", "p", s)
    s = re.sub(r"ɡ(?=n)", "ŋ", s)
    s = re.sub(r"s(?=[bdɡmnlʎrʒ])", "z", s)
    m = re.search(r"([bdɡzʒʣʤ])(s?)$", s)
    if m:
        s = s[:m.start()] + _TO_VOICELESS[m[1]] + m[2]
        s = s[:-2] + "ʦ" if s.endswith("ts") else s
    return s


def catalan_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´]", "'", text)
    text = re.sub("[“”«»]", '"', text)
    text = re.sub("[—–]", "-", text)
    text = re.sub(r"(?<=[lL])[.•‧∙](?=[lL])", "·", text)
    text = text.replace("ŀl", "l·l").replace("Ŀl", "l·l")
    tokens = re.findall(r"([^\W\d_]+(?:·[^\W\d_]+)*)|(\d)|(.)", text, flags=re.S)
    parts: list[str] = []
    for i, (word, digit, other) in enumerate(tokens):
        if word:
            low = word.lower()
            before = tokens[i - 1][2] if i else ""
            following = tokens[i + 1][2] if i + 1 < len(tokens) else ""
            joined = tokens[i + 2][0] if i + 2 < len(tokens) else ""
            if following == "'" and joined and low in ("l", "d", "s", "m", "n", "t"):
                parts.append(low)  # l'home
            elif before in ("-", "'") and i > 1 and tokens[i - 2][0] and low in _PRONOUNS:
                parts.append({"ho": "u", "hi": "i", "n": "n", "ls": "ls", "ns": "ns"}.get(
                    low, low if len(low) == 1 else "".join(
                        {"e": "ə", "a": "ə", "o": "u"}.get(c, c) for c in low)))
            else:
                parts.append(word_to_ipa(word, keep_r=following == "-" and joined.lower() in _PRONOUNS))
        elif digit:
            parts.append(digit)
        elif other in "-'" and 0 < i < len(tokens) - 1 and tokens[i - 1][0] and tokens[i + 1][0]:
            continue  # clitics and compounds are one spoken word
        else:
            parts.append(other if other in PUNCTUATION else " ")
    s = re.sub(r"\s+", " ", "".join(parts)).strip()
    # linking inside a phrase: els homes, els dies
    s = re.sub(r"([sʃʧʦ])(?= ˈ?[aeɛioɔuə])", lambda m: _TO_VOICED[m[1]], s)
    return re.sub(rf"s(?= [{_VOICED}])", "z", s)
