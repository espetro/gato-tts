"""Rule-based Modern Greek text to IPA.

Own code, no espeak-ng (GPL) and no dictionary data. Spelling gives every sound
and the written accent gives the stress. The one open question is an unstressed
i before another vowel, which is either its own syllable (kirios) or a glide
that melts into the consonant (peðʝa): `_glides` holds the rules and
the word stems for it. A model learns this converter's conventions, so training
and inference must use this same module. No torch or package imports.

Conventions: standard Modern Greek, broad phonemic. k ɡ x ɣ are c ɟ ç ʝ before
front vowels. Medial mp nt gk keep their nasal (mb nd ŋɡ). s is z before a voiced
consonant, also in the next word. The stress mark sits right before the vowel,
and one-syllable words have it only if they are written with an accent.
Polytonic spelling is accepted. Digits and punctuation pass through: numbers are
the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!-\"'…%$€"
PHONEMES = "a e i o u j p b t d k ɡ c ɟ f v θ ð s z x ɣ ç ʝ ʦ ʣ m n ŋ ɲ l ʎ ɾ ˈ".split()

_V = "αεηιουωϊϋ"
_ACUTE = "\u0301"
_LETTER_NAMES = dict(zip("αβγδεζηθικλμνξοπρστυφχψω", (
    "άλφα βήτα γάμα δέλτα έψιλον ζήτα ήτα θήτα γιώτα κάπα λάμδα μι νι ξι όμικρον πι ρο σίγμα ταυ ύψιλον φι χι ψι "
    "ωμέγα").split(), strict=True))
_ACRONYMS = {"ΚΚΕ": "κουκουέ", "ΔΕΗ": "δεή", "ΟΤΕ": "οτέ", "ΗΠΑ": "ήπα", "ΕΕ": "έψιλονέψιλον", "ΟΗΕ": "οηέ", "ΕΚΑΒ": "εκάβ", "ΠΑΣΟΚ": "πασόκ"}
# Latin letters in names and brands, by rough Greek value.
_LATIN = {"th": "θ", "ch": "τσ", "sh": "σ", "ph": "φ", "ck": "κ", "oo": "ου", "ee": "ι", "a": "α", "b": "μπ", "c": "κ",
          "d": "ντ", "e": "ε", "f": "φ", "g": "γκ", "h": "χ", "i": "ι", "j": "τζ", "k": "κ", "l": "λ", "m": "μ", "n": "ν",
          "o": "ο", "p": "π", "q": "κ", "r": "ρ", "s": "σ", "t": "τ", "u": "ου", "v": "β", "w": "ου", "x": "ξ", "y": "ι",
          "z": "ζ"}

# Where the rules in `_glides` guess wrong. Written without accents, final s as σ;
# a pattern decides for every i inside its match.
_GLIDE = re.compile(
    r"\bδυο\b|\b(?:ξανα|ξε|παρα|κατα|μισο)?(?:διαβα[ζσ]|διαβολ|διαολ|πια(?!νο\b)|πιο|πιωμ|φτια|φκια|νιω|νιαου|νιοτ|λιο|λιω|μια)"
    r"|(?:^|κα|τετ|οπ)(?:ποιο|ποια|οιο|οια)(?!τη)|κυριακ|τελειω[νσμ]|αδεια[ζσν]|παλι[οω]|καινουρ[γ]?ι|\bιδι[οαεω](?:σ|ι|υ|υσ|ν)?\b|\bισι[οα]"
    r"|\bσαπι|\bηλιο[συ]?\b|\bγελι|\bδικι[οα]|\bχιλι|περισσι|κερασι|αληθει|συννεφι|στεναχωρι|αρρωστι|πιατ|βιολι|\bκαλλιο\b"
    r"|\bεπια[σν]|\bλια|\bγυα|(?<!γ)ενι(?:οσ?|ου|ον|οι|α|ασ|εσ)\b|\bενιω|\bπαπι[αε]|(?<!σ)ια(?=ζ|σ\w)")
_SYLLABLE = re.compile(
    r"\b(?:εν|ανα|επι|συν|υπο|αν|α|αντι|προ|κατα)?δι[αεω](?!β[αο]|ολ|ω[χξ])|ο?ιοτητ|\bβι[οω](?!λι)|\bαμβιο|\bιατ|\bιερ|\bιων|\bιουδ|\bιαπων"
    r"|(?:πλησ|παρουσ|ενθουσ|σχεδ|φαντασ|εξουσ|εργασ|απουσ|θυσ|ουσ)ια[ζσ]|πεδια|\bδιορθ|ομοι|\bτιμι[αοε]|ιδιαι|αξιω|στρατιω|πιανο\b|ποιησ|ποιητ|ποιω|ποιει"
    r"|(?:δημοσ|πλουσ|εξαισ|τεραστ|αιτ|αιων|\bκυρ(?!ιακ)|αρμον|τηρ|κτιρ|ωριμ|συμποσ|γενεθλ|παγκοσμ|ουσ|στοιχε|σημε|γραφε|σχολε|εκδοσ|εθν"
    r"|αγγλ|γαλλ|χιλιοστ|\bραδ|στουντ|εναντ|κοινων|πρωτοβουλ|εταιρ|κυβερν|στιγμ|λεπτ|αμφ|ιστ)ι[αοωε]|(?<!πο)τηρια")


def _inside(rx, word, i):
    return any(m.start() <= i < m.end() for m in rx.finditer(word))


def _plain(s):
    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", s) if c not in "\u0301\u0308"))


def _glides(word, i, spelled, stressed_next, after_stress, before):
    """Whether the unstressed i at word[i:] melts into the consonant before it."""
    if re.search(r"(?:[πβφτδθκγχσ][ρλ]|[πβφτδθκγχσμ]ν)$", before):  # χρειάζομαι, άγρια: no room for a glide
        return False
    if before[-1:] in ("γ", "χ", "κ") and spelled != "υ":  # για, χιόνι, κιόλας
        return True
    if _inside(_SYLLABLE, word, i) and not word.startswith("ποτηρι"):
        return False
    if _inside(_GLIDE, word, i):
        return True
    if spelled == "οι":  # ποιος, τέτοια
        return True
    if stressed_next:  # παιδιά, δουλειά, φωτιά
        return True
    rest = word[i + len(spelled):]
    return after_stress and spelled == "ι" and rest == "α" and (before[-1:] != "σ" or before.endswith(("τσ", "σσ")))  # μάτια, χρόνια, but δημόσια


def _syllables(word):
    """Split into (letters, vowel sound or '', stressed), one entry per letter group."""
    s, out, k = unicodedata.normalize("NFD", word), [], 0
    units = re.findall(r".[\u0301\u0308]*", s)
    while k < len(units):
        a, b = units[k], units[k + 1] if k + 1 < len(units) else ""
        plain = a[0] + b[:1]
        if plain in ("ου", "αι", "ει", "οι", "υι", "αυ", "ευ", "ηυ") and len(a) == 1 and "\u0308" not in b:
            snd = {"ου": "u", "αι": "e", "αυ": "aV", "ευ": "eV", "ηυ": "iV"}.get(plain, "i")
            out.append((plain, snd, _ACUTE in b))
            k += 2
            continue
        snd = {"α": "a", "ε": "e", "η": "i", "ι": "i", "υ": "i", "ο": "o", "ω": "o"}.get(a[0], "")
        out.append((a[0], snd, _ACUTE in a))
        k += 1
    return out


_CONS = {"β": "v", "δ": "ð", "ζ": "z", "θ": "θ", "λ": "l", "μ": "m", "ν": "n", "ξ": "ks", "π": "p", "ρ": "ɾ",
         "σ": "s", "τ": "t", "φ": "f", "ψ": "ps"}
_FRONT = {"k": "c", "ɡ": "ɟ", "x": "ç", "ɣ": "ʝ"}


def word_to_ipa(word: str) -> str:
    w = unicodedata.normalize("NFC", word)
    if len(w) > 1 and w.isupper() and not re.search("[ΑΕΗΙΟΥΩΆΈΉΊΌΎΏAEIOUY]", w):
        w = "".join(_LETTER_NAMES.get(c, c) for c in w.lower().replace("ς", "σ"))
    w = _ACRONYMS.get(w, w)
    w = re.sub("|".join(_LATIN), lambda m: _LATIN[m[0]], w.lower())
    w = w.replace("ς", "σ")
    units, letters = _syllables(w), _plain(w)
    if sum(bool(u[1]) for u in units) and sum(u[2] for u in units) > 1:  # ο δάσκαλός μου: the last accent is the louder one
        last = max(i for i, u in enumerate(units) if u[2])
        units = [(a, b, c and i == last) for i, (a, b, c) in enumerate(units)]
    out, pos, seen = "", 0, False
    for k, (spell, snd, stress) in enumerate(units):
        nxt = units[k + 1] if k + 1 < len(units) else ("", "", False)
        if not snd:
            out += spell
        elif snd == "i" and not stress and nxt[1] and k and not units[k - 1][1] and nxt[1] != "i" \
                and _glides(letters, pos, spell, nxt[2], seen, letters[:pos]):
            out += "J"
        else:
            out += "ˈ" * stress + snd
        seen |= stress
        pos += len(spell)
    out = re.sub(r"V(?=[θκξπστφχψ]|$)", "f", out).replace("V", "v")
    out = re.sub(r"(?<=f)φ|(?<=v)β", "", out)
    out = re.sub(r"([βγδζθκλμνξπρστφχψ])\1", lambda m: "γγ" if m[1] == "γ" else m[1], out)
    out = re.sub(r"μπ(?=τ)", "mp", out).replace("γγν", "γν")
    for pair, nasal, stop in (("μπ", "m", "b"), ("ντ", "n", "d"), ("γκ", "ŋ", "ɡ"), ("γγ", "ŋ", "ɡ")):
        out = re.sub(rf"(?<=[aeiou]){pair}", nasal + stop, out).replace(pair, stop)
    out = re.sub(r"γ(?=[χξ])", "ŋ", out).replace("τσ", "ʦ").replace("τζ", "ʣ")
    out = "".join({"κ": "k", "γ": "ɣ", "χ": "x"}.get(c, _CONS.get(c, c)) for c in out)
    out = re.sub(r"[kɡxɣ](?=ˈ?[eiJ])", lambda m: _FRONT[m[0]], out)
    out = re.sub(r"([cɟçʝ])J", r"\1", out).replace("nJ", "ɲ").replace("lJ", "ʎ").replace("mJ", "mɲ")
    out = re.sub(r"(?<=[ptfθsʦ])J", "ç", out).replace("J", "ʝ")
    out = re.sub(r"s(?=[vðɣʝzmnɾbdɡɟ])", "z", out)
    return out


def greek_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = re.sub("[\u0313\u0314\u0345\u0304\u0306]", "", text)
    text = re.sub("(?<!\\w)([^\\W\\d_αεηιουω]*[αεηιουω]{1,2})\u0300", r"\1", text)  # καὶ, τὸ: written accent, no stress
    text = re.sub("[\u0300\u0342]", _ACUTE, text)  # grave and circumflex
    text = unicodedata.normalize("NFC", text).replace(";", "?").replace("\u00b7", ";")  # Greek marks for ? and ;
    text = re.sub(r"[“”„«»]", '"', text)
    text = re.sub(r"\s*[–—]\s*|\s+-\s+", ", ", text)
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", text)
    text = re.sub(r"(?<=[^\W\d_])['’᾽ʼ]\s*(?=[^\W\d_])", "", text)  # τ' άλλα is one word when spoken
    text = re.sub(r"['’᾽ʼ‘]", "", text)
    out = re.sub(r"[^\W\d_]+", lambda m: word_to_ipa(m[0]), text)
    out = re.sub(r"s(?= [vðɣʝzmnɾbdɡɟ])", "z", out)
    out = "".join(c for c in out if c in PUNCTUATION or c.isdigit() or c in PHONEMES)
    out = re.sub(r"\s+([.,;:?!])", r"\1", re.sub(r"\s+", " ", out)).strip()
    return re.sub(r"^[,;: ]+", "", out)
