"""Rule-based Polish text to IPA.

Own code, no espeak-ng (GPL) and no dictionary data. Polish spelling follows its
sounds closely, so rules plus a few learned words cover it. A model learns this
converter's conventions, so training and inference must use this same module. No
torch or package imports.

Conventions: standard Polish, broad phonemic, Warsaw voicing (a final consonant is
voiceless unless the next word starts with a voiced stop or fricative). sz, ż, cz,
dż are ʂ ʒ ꭧ ʤ; ś ź ć dź are ɕ ʑ ʨ ʥ. ą and ę split into a vowel plus the nasal the
next sound asks for. The stress mark sits right before the stressed vowel.
Digits and punctuation pass through: numbers are the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!-\"'…%$€"
PHONEMES = "a ɛ i ɔ u ɨ j w ̃ p b t d k ɡ f v s z ʂ ʒ ɕ ʑ x ʦ ʣ ꭧ ʤ ʨ ʥ m n ɲ ŋ l r ˈ".split()

_LETTERS = "aąbcćdeęfghijklłmnńoópqrsśtuvwxyzźż"
_V = "aąeęioóuy"
_VOWEL = {"a": "a", "e": "ɛ", "i": "i", "o": "ɔ", "ó": "u", "u": "u", "y": "ɨ", "ą": "Ą", "ę": "Ę"}
_CONS = {"b": "b", "c": "ʦ", "ć": "ʨ", "d": "d", "f": "f", "g": "ɡ", "h": "x", "j": "j", "k": "k", "l": "l", "ł": "w",
         "m": "m", "n": "n", "ń": "ɲ", "p": "p", "q": "k", "r": "r", "s": "s", "ś": "ɕ", "t": "t", "v": "v", "w": "v",
         "z": "z", "ź": "ʑ", "ż": "ʒ",
         "ch": "x", "cz": "ꭧ", "sz": "ʂ", "rz": "R", "dz": "ʣ", "dź": "ʥ", "dż": "ʤ"}
_SOFT = {"s": "ɕ", "z": "ʑ", "c": "ʨ", "dz": "ʥ", "n": "ɲ"}
_VOICED = dict(zip("bdɡvzʒʑʣʤʥR", "ptkfsʂɕʦꭧʨʂ", strict=True))
_VOICELESS = {"p": "b", "t": "d", "k": "ɡ", "f": "v", "s": "z", "ʂ": "ʒ", "ɕ": "ʑ", "ʦ": "ʣ", "ꭧ": "ʤ", "ʨ": "ʥ", "x": "x"}
_LETTER_NAMES = dict(zip("bcćdfghjklłmnńpqrsśtvwxzźż", (
    "be ce cie de ef gie ha jot ka el eł em en eń pe ku er es eś te fał wu iks zet ziet żet").split(), strict=True))
_CLITICS = {"w", "z"}
_UNSTRESSED = set("i a o u w z we ze na do od po za ku by się że nie mi ci go mu ją je jej ich im bo czy dla przy bez pod nad".split())
_UNSTRESSED -= {"nie", "ich", "im", "jej"}
_FOREIGN_I = re.compile(r"^(?:sin[ug]|zirk)")
_R_Z = re.compile(r"mar(?=z(?:[łln]|a(?!nn)))|tar(?=zan)|mier(?=zł)")  # marznąć, Tarzan: r and z apart
# Third syllable from the end: loans in -ika/-yka, conditionals, some numerals. Native words in -ik/-yk are regular.
_IK = re.compile(r"[iy]k(?:a|i|ę|ą|o|u|om|ach|iem)$")
_IK_NATIVE = re.compile(
    r"(?:[cdsz]i|(?:rz|sz|cz|ż|jęz|[cłmw])y|wi|[^a]bi|(?:chom|^tom|poziom)i|(?:kró|sto|sza|choch|kie|męt)li|(?:poko|sło|napo)i"
    r"|(?<!techn)(?<!kron)(?<!chan)(?<!tron)(?<!botan)(?<!^pan)(?<!klin)(?<!harmon)(?<!eugen)(?<!weron)(?<!^mon)(?<!organ)"
    r"(?<!sion)(?<!fon)(?<=n)i|(?:^bo|^ba|scyzo|wyb|imb)ry|^(?:do|po|spo|za|przy|wy|u|na|s|prze|ze|nie)+ty|^(?:pa|mo)ty|^indy|czyby)"
    r"k\w+$")
_YCE = re.compile(r"(?:[tfdr]|(?<![rsc])z)yce$"
                  r"|(?:publ|techn|klin|kron|botan|chan|tron|log|graf|^pan|harmon|organ|weron|^mon|bazyl)ice$")
_THIRD = re.compile(r"(?:(?:ł[aoy]?|li|jeśli|jeżeli)by[mś]?|by(?:śmy|ście)|(?:li|ły|powinni)(?:śmy|ście)"
                    r"|(?:siedem|osiem|dziewięć)set|czteryst[au]|(?:min|maks|opt)imum)$")
_FOURTH = re.compile(r"(?:ły|li)by(?:śmy|ście)$")


def _stress_from_end(w: str, syllables: int) -> int:
    if syllables > 3 and _FOURTH.search(w):  # chcielibyśmy
        return 4
    if syllables > 2 and w != "żałoby" and (
            _THIRD.search(w) or _YCE.search(w) or (_IK.search(w) and not _IK_NATIVE.search(w))):
        return 3
    return min(syllables, 2)


def _normalize(word: str) -> str:
    out = []
    for c in unicodedata.normalize("NFC", word.lower()):
        out.append(c if c in _LETTERS else unicodedata.normalize("NFD", c)[0])
    return "".join(c for c in out if c in _LETTERS)


def _nasal(kind: str, nxt: str) -> str:
    v = {"Ą": "ɔ", "Ę": "ɛ"}[kind]
    if not nxt:
        return v + "w̃" if kind == "Ą" else v
    if nxt in "pb":
        return v + "m"
    if nxt in "kɡ":
        return v + "ŋ"
    if nxt in "ʨʥ":
        return v + "ɲ"
    if nxt in "tdʦʣꭧʤ":
        return v + "n"
    return v if nxt in "lw" else v + "w̃"


def word_to_phones(word: str) -> list[str]:
    """Phonemes of one word, before voicing is settled with the next word."""
    w = _normalize(word)
    if not w:
        return []
    if len(w) == 1 and w in _LETTER_NAMES and w not in _CLITICS:
        return word_to_phones(_LETTER_NAMES[w])
    if not any(c in _V for c in w) and w not in _CLITICS:  # "km": spelled out
        return [p for c in w for p in word_to_phones(_LETTER_NAMES[c])]
    split_rz = {m.end() - 1 for m in _R_Z.finditer(w)}

    ph: list[str] = []
    i = 0
    while i < len(w):
        c = w[i]
        if c in _V:
            if c == "u" and i and w[i - 1] in "ae" and not re.match(r"(?:na|za|nie|prze)u", w) \
                    and not re.match(r"u(?:sz|m$)", w[i:]):  # auto, Europa; not nauka, Tadeusz, muzeum
                ph.append("w")
            else:
                ph.append(_VOWEL[c])
            i += 1
            continue
        if c == "x":
            ph += ["k", "s"]
            i += 1
            continue
        two = w[i:i + 2]
        unit = two if two in _CONS and i not in split_rz else c
        i += len(unit)
        if unit in _SOFT and w[i:i + 1] == "i" and not _FOREIGN_I.match(w):
            ph.append(_SOFT[unit])
            if w[i + 1:i + 2] and w[i + 1] in _V:  # the i only softens: siedem, ciało
                i += 1
        else:
            ph.append(_CONS[unit])
            if w[i:i + 1] == "i" and w[i + 1:i + 2] and w[i + 1] in _V:  # pies, kiedy, radio
                ph.append("j")
                i += 1

    ph = [_nasal(p, ph[k + 1] if k + 1 < len(ph) else "") if p in "ĄĘ" else p for k, p in enumerate(ph)]
    ph = [q for p in ph for q in (re.findall(r"w̃|.", p) if len(p) > 1 else [p])]
    ph = ["ɲ" if p == "n" and ph[k + 1:k + 2] in (["ʨ"], ["ʥ"], ["ɲ"]) else p for k, p in enumerate(ph)]  # momencie
    nuclei = [k for k, p in enumerate(ph) if p in "aɛiɔuɨ"]
    if nuclei and w not in _UNSTRESSED:
        k = nuclei[-_stress_from_end(w, len(nuclei))]
        ph[k] = "ˈ" + ph[k]
    return ph


def _voicing(ph: list[str], following: str) -> list[str]:
    """Clusters agree with their last obstruent; rz and w follow a voiceless one before them."""
    out = list(ph)
    for k in range(1, len(out)):  # przy, kwiat
        if out[k] in "Rv" and out[k - 1] in _VOICELESS:
            out[k] = "ʂ" if out[k] == "R" else "f"
        elif out[k] == "v" and out[k - 1] == "r" and k > 1 and out[k - 2] in _VOICELESS:  # trwać, krwi
            out[k] = "f"
    nxt = following
    for k in range(len(out) - 1, -1, -1):
        p = out[k]
        if p in _VOICED or p in _VOICELESS:
            if nxt == "" or nxt in _VOICELESS:
                out[k] = _VOICED.get(p, p)
            elif nxt in _VOICED and nxt not in "Rv":
                out[k] = _VOICELESS.get(p, p)
        if p != "w" or nxt not in _VOICELESS:  # jabłko: voicing passes through ł
            nxt = out[k]
    return ["ʒ" if p == "R" else p for p in out]


def polish_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´]", "'", text)
    text = re.sub("[“”„«»]", '"', text)
    text = re.sub("[—–]", "-", text)
    text = re.sub(r"\s+(?=[,.;:?!…])", "", text)
    text = re.sub(r"(?<=\w)-(?=\w)", " ", text)
    items: list = []  # phoneme lists and plain strings
    for word, digit, other in re.findall(r"([^\W\d_]+)|(\d)|(.)", text, flags=re.S):
        items.append((word_to_phones(word), _normalize(word) in _CLITICS) if word
                     else digit if digit else other if other in PUNCTUATION else " ")
    out: list[str] = []
    first = ""  # first phoneme of the word to the right, "" after a pause
    glue = False
    for it in reversed(items):
        if isinstance(it, str):
            if it.strip():
                first = ""
            out.append(it)
            continue
        ph, clitic = it
        if clitic and first:  # w domu, z tobą: one spoken word, voiced before vowels and sonorants
            ph, glue = _voicing(ph, first), True
        else:
            ph, glue = _voicing(ph, first if first in _VOICED and first not in "Rv" else ""), False
        if glue and out and out[-1] == " ":
            out.pop()
        out.append("".join(ph))
        first = ph[0].replace("ˈ", "") if ph else first
    return re.sub(r"\s+", " ", "".join(reversed(out))).replace("ʥʥ", "ʥ").strip()
