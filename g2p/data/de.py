"""Writes the training table for the German net from Viëtor's pronouncing dictionary (1921).

python3 data/de.py <vietor.tsv> <words of German text, most used first> <out.tsv>

The dictionary has headwords. Forms and compounds that occur in the text are put together from them: Haustür, sagte.
"""
import csv, re, sys, unicodedata
from collections import Counter
from pathlib import Path

from align import align, write, write_left

VOWEL = "aɛeiɪoɔuʊyʏøœəɐɑ"
NUCLEUS = re.compile(r"aɪ|aʊ|ɔʏ|[" + VOWEL + r"]̃?ː?")
START = dict(
    a="a aː aɪ aʊ", b="b p", c="k ʦ", d="d t", e="ə ɛ eː e ɐ", f="f", g="ɡ k ç ʒ", h="h", i="ɪ iː i", j="j", k="k", l="l ə+l", m="m",
    n="n ŋ ə+n", o="ɔ oː o ɔʏ", p="p", q="k", r="ʁ ɐ", s="s z ʃ", t="t", u="ʊ uː u", v="f v", w="v", x="k+s", y="yː ʏ y iː", z="ʦ s",
    ä="ɛ ɛː ɔʏ", ö="œ øː ø", ü="ʏ yː y", ß="s",
)


def phones(row):
    """Our phones for one entry, or None. The stress sign goes before the vowel."""
    t = unicodedata.normalize("NFC", row["transcription"])
    if re.search(r"[\[\]().,|²A-Zßäöüëʌθæw¹†—c -]", t):
        t = re.sub(r"\[.*?\]", "", t).strip()
        if re.search(r"[\[\]().,|²A-Zßäöüëʌθæw¹†—c -]", t):
            return None
    t = t.replace("ai", "aɪ").replace("au", "aʊ").replace("ɔy", "ɔʏ").replace("ts", "ʦ").replace("tʃ", "ʧ").replace("dʒ", "ʤ")
    t = t.replace("g", "ɡ").replace(":", "ː").replace("ĭ", "j").replace("ŭ", "u").replace("ʾ", "ʔ").replace("·", "")
    t = unicodedata.normalize("NFD", t).replace("c\u0327", "\u00e7").replace("a̯", "a")
    t = re.sub("ã", "ɑ̃", t)
    marked = "ˈ" in t
    out, stress, spot = [], False, 0
    want = int(row["stress_syllable_phonetic"] or 1)
    i, count, second = 0, 0, False
    while i < len(t):
        if t[i] == "ˈ":
            stress = True
            i += 1
            continue
        m = NUCLEUS.match(t, i)
        x = m[0] if m else t[i]
        i += len(x)
        if m:
            count += 1
            if stress if marked else count == want:
                x = ("ˌ" if second else "ˈ") + x
                second = True
            stress = False
        out.append(x)
    if not second:
        return None
    return spoken_r(out)


def spoken_r(ps):
    """r after a long vowel or a schwa is a vowel, unless a vowel follows."""
    out = []
    for i, p in enumerate(ps):
        vowel_next = i + 1 < len(ps) and NUCLEUS.search(ps[i + 1])
        if p in "rʁ" and not vowel_next and out and out[-1] == "ə":
            out[-1] = "ɐ"
        elif p in "rʁ":
            out.append("ʁ" if vowel_next or not out or not (out[-1].endswith("ː") or out[-1] == "ɐ") else "ɐ")
        else:
            out.append(p)
    return tuple(out)


def modern(w, ps):
    """What changed since 1921: Doktor with a long o, Drama with a short a, unerwartet with the stress on un."""
    ps = list(ps)
    if re.search("ri[aeouöä]", w):
        ps = ["ʁ" if p == "ɐ" and ps[i + 1:i + 2] == ["j"] else p for i, p in enumerate(ps)]
    if w.endswith(("tor", "sor")) and ps[-2:] == ["ɔ", "ʁ"]:
        ps[-2:] = ["oː", "ɐ"]
    if "tz" in w:
        ps = " ".join(ps).replace("t z", "ʦ").replace("t s", "ʦ").split(" ")
    if ps[-1] in ("aː", "iː", "oː", "uː"):
        ps[-1] = ps[-1][0]
    if w.startswith("un") and ps[:2] == ["ʊ", "n"] and not re.search("(lich|bar|sam|endlich.*)$", w) and "ˌ" not in "".join(ps):
        ps = ["ˈʊ", "n"] + list(weaker(ps[2:]))
    return tuple(ps)


def cut(w, labels):
    """Entries the dictionary shortened: mandant is printed as -dant there."""
    return len(labels) > 2 and not labels[0] and not labels[1] and not w.startswith(("tsch", "ch"))


HARD = str.maketrans("bdɡzv", "ptksf")


def weaker(ps):
    return tuple(p.replace("ˈ", "ˌ") for p in ps)


def prefixed(w, ps):
    """Does the word start with a prefix that never has the stress? Not so gehen, erben."""
    first = next((p for p in ps if NUCLEUS.search(p)), "")
    return bool(re.match("(be|ge|er|ver|zer|ent|emp|miss)", w)) and first[:1] not in "ˈˌ"


def stressed(w, ps):
    """Every word made by rule has a stress: einheit, vereint, erlass."""
    if "ˈ" in "".join(ps):
        return ps
    at = [i for i, p in enumerate(ps) if NUCLEUS.search(p)]
    k = at[1] if len(at) > 1 and re.match("(be|ge|er|ver|zer|ent|emp)", w) else at[0]
    return (*ps[:k], "ˈ" + ps[k].lstrip("ˌ"), *ps[k + 1:])


def forms(words, parts):
    """Verb and adjective forms and plurals that German makes by rule, of those in `parts`."""
    out = {}
    def add(w, ps):
        if w in parts and w not in words:
            out.setdefault(w, spoken_r(ps))
    for w, ps in words.items():
        if w.endswith("en") and ps[-2:] == ("ə", "n") and len(ps) > 3:
            stem, s = w[:-2], ps[:-2]
            add(stem + "e", s + ("ə",))
            add(stem + "end", s + ("ə", "n", "t"))
            for e in ("e", "er", "en", "es", "em"):
                add(stem + "end" + e, s + ("ə", "n", "d", "ə") + tuple({"r": "r", "n": "n", "s": "s", "m": "m"}.get(c, "") for c in e[1:]))
            if s[-1] in "td":
                hard, link, l = s, "e", ("ə",)
            else:
                hard, link, l = s[:-1] + ("ç" if s[-2:] == ("ɪ", "ɡ") else s[-1].translate(HARD),), "", ()
            for e, p in (("t", ("t",)), ("st", ("s", "t") if hard[-1] not in ("s", "ʦ") else ("t",)), ("te", ("t", "ə")), ("ten", ("t", "ə", "n")), ("tet", ("t", "ə", "t")), ("test", ("t", "ə", "s", "t"))):
                if e == "st" and stem[-1] in "szßx":
                    continue
                add(stem + link + e, hard + l + p)
            if not prefixed(w, ps) and not w.endswith("ieren") and sum(p[0] == "ˈ" for p in s) == 1 and next(p for p in s if NUCLEUS.search(p))[0] == "ˈ":
                for e, p in (("t", ("t",)), ("te", ("t", "ə")), ("ten", ("t", "ə", "n")), ("ter", ("t", "ə", "r")), ("tes", ("t", "ə", "s"))):
                    add("ge" + stem + link + e, ("ɡ", "ə") + hard + l + p)
        if w.endswith(("eln", "ern")) and ps[-1] == "n" and len(ps) > 3:
            stem, s = w[:-1], ps[:-1]
            open_r = s[:-1] + ("ə", "ʁ") if s[-1] == "ɐ" else s
            add(stem + "e", open_r + ("ə",))
            add(stem[:-2] + stem[-1] + "e", s[:-2] + ("l", "ə") if stem[-1] == "l" else s[:-1] + ("ʁ", "ə"))
            for e, p in (("d", ("t",)), ("de", ("d", "ə")), ("den", ("d", "ə", "n")), ("der", ("d", "ə", "r")), ("des", ("d", "ə", "s"))):
                add(w + e, ps + p)
            for e, p in (("t", ("t",)), ("st", ("s", "t")), ("te", ("t", "ə")), ("ten", ("t", "ə", "n")), ("tet", ("t", "ə", "t")), ("ter", ("t", "ə", "r")), ("tes", ("t", "ə", "s")), ("tem", ("t", "ə", "m"))):
                add(stem + e, s + p)
                if not prefixed(w, ps) and next(p for p in s if NUCLEUS.search(p))[0] == "ˈ":
                    add("ge" + stem + e, ("ɡ", "ə") + s + p)
            add(stem + "ung", open_r + ("ʊ", "ŋ"))
            add(stem + "ungen", open_r + ("ʊ", "ŋ", "ə", "n"))
        if w.endswith("or") and ps[-1] == "ɐ" and ps[-2] == "oː":
            open_r = tuple(p.replace("ˈ", "") for p in ps[:-2]) + ("ˈoː", "ʁ")
            for e, p in (("en", ("ə", "n")), ("in", ("ɪ", "n")), ("innen", ("ɪ", "n", "ə", "n"))):
                add(w + e, open_r + p)
        soft = {"p": "b", "t": "d", "k": "ɡ", "s": "z"}
        if w[-1] in "bdgs" and w[-2:] != "ss" and ps[-1] in soft and not w.endswith("ng") and not (w[-1] == "s" and ps[-2][-1] != "ː" and not re.search("[ɪʊʏ]$", ps[-2])):
            s = ps[:-1] + (soft[ps[-1]],)
        elif w.endswith("iv") and ps[-1] == "f":
            s = ps[:-1] + ("v",)
        elif w.endswith("ig") and ps[-1] == "ç":
            s = ps[:-1] + ("ɡ",)
        else:
            s = ps
        s = s[:-1] + ("ʁ",) if s[-1] == "ɐ" and w[-1] == "r" and len(s) > 1 and s[-2].endswith("ː") else s
        if ps[-1] != "ə" and w[-1] not in "aeiouyäöü" and w[-2:] not in ("er", "el", "en"):
            for e, p in (("e", ("ə",)), ("en", ("ə", "n")), ("er", ("ə", "r")), ("es", ("ə", "s")), ("em", ("ə", "m")), ("ern", ("ə", "r", "n"))):
                add(w + e, s + p)
        if ps[-1] != "ə" and w[-1] not in "aeiouyäöü" and len(w) > 2:
            link, l = ("e", ("ə",)) if w[-1] in "dtsßzx" or w.endswith("sch") else ("", ())
            for e in ("e", "en", "er", "es", "em"):
                add(w + link + "st" + e, ps + l + ("s", "t", "ə") + tuple(e[1:]))
        if len(w) > 4 and w[-1] not in "aeiouyäöün" and w[-2:] not in ("er", "el"):
            add(w + "in", s + ("ɪ", "n"))
            add(w + "innen", s + ("ɪ", "n", "ə", "n"))
        if ps[-1] == "ə":
            for e in "nrsm":
                add(w + e, ps + (e,))
        if w.endswith("ung"):
            add(w + "en", ps + ("ə", "n"))
        if w[-1] not in "sßzx":
            add(w + "s", ps + ("s",))
        if w[-2:] in ("er", "el"):
            add(w + "n", ps + ("n",))
        if w[-2:] in ("er", "el", "en"):
            for e, p in (("e", ("ə",)), ("en", ("ə", "n")), ("es", ("ə", "s")), ("er", ("ə", "r"))):
                if w[-2:] == "er" and ps[-1] == "ɐ":
                    add(w + e, ps[:-1] + ("ə", "ʁ") + p)
    return out


PREFIXES = dict(be=("b", "ə"), ge=("ɡ", "ə"), ver=("f", "ɛ", "ʁ"), er=("ɛ", "ʁ"), ent=("ɛ", "n", "t"), zer=("ʦ", "ɛ", "ʁ"))
STRESSED = dict(
    ab="ˈa p", an="ˈa n", auf="ˈaʊ f", aus="ˈaʊ s", bei="b ˈaɪ", ein="ˈaɪ n", mit="m ˈɪ t", nach="n ˈaː x", vor="f ˈoː ɐ", zu="ʦ ˈuː",
    um="ˈʊ m", weg="v ˈɛ k", zurück="ʦ u ʁ ˈʏ k", her="h ˈeː ɐ", hin="h ˈɪ n", un="ˈʊ n", dar="d ˈaː ʁ", heraus="h ɛ ʁ ˈaʊ s", los="l ˈoː s",
    zusammen="ʦ u z ˈa m ə n", hinaus="h ɪ n ˈaʊ s", hinein="h ɪ n ˈaɪ n", herein="h ɛ ʁ ˈaɪ n", herum="h ɛ ʁ ˈʊ m", herunter="h ɛ ʁ ˈʊ n t ɐ", raus="ʁ ˈaʊ s", rein="ʁ ˈaɪ n",
    runter="ʁ ˈʊ n t ɐ", rum="ʁ ˈʊ m", fest="f ˈɛ s t", fort="f ˈɔ ʁ t", statt="ʃ t ˈa t", teil="t ˈaɪ l", wieder="v ˈiː d ɐ", nieder="n ˈiː d ɐ", durch="d ˈʊ ʁ ç", hinzu="h ɪ n ʦ ˈuː",
    vorbei="f oː ɐ b ˈaɪ", weiter="v ˈaɪ t ɐ", entgegen="ɛ n t ɡ ˈeː ɡ ə n", voran="f o ʁ ˈa n", auseinander="aʊ s aɪ n ˈa n d ɐ", frei="f ʁ ˈaɪ", hoch="h ˈoː x", rüber="ʁ ˈyː b ɐ", hervor="h ɛ ɐ f ˈoː ɐ",
    kennen="k ˈɛ n ə n", bereit="b ə ʁ ˈaɪ t", rauf="ʁ ˈaʊ f", voraus="f o ʁ ˈaʊ s", vorüber="f o ʁ ˈyː b ɐ", herab="h ɛ ʁ ˈa p", hinab="h ɪ n ˈa p", heran="h ɛ ʁ ˈa n", hinweg="h ɪ n v ˈɛ k", herbei="h ɛ ɐ b ˈaɪ", hinunter="h ɪ n ˈʊ n t ɐ",
    umher="ʊ m h ˈeː ɐ", überein="yː b ɐ ˈaɪ n", hinauf="h ɪ n ˈaʊ f", herauf="h ɛ ʁ ˈaʊ f", unter="ˈʊ n t ɐ", über="ˈyː b ɐ",
)
SUFFIXES = {w: tuple(x.split()) for w, x in dict(
    heit="h aɪ t", keit="k aɪ t", schaft="ʃ a f t", lich="l ɪ ç", los="l oː s", bar="b aː ɐ", sam="z aː m", haft="h a f t", chen="ç ə n",
    lein="l aɪ n", nis="n ɪ s", tum="t uː m", weise="v aɪ z ə",
).items()}


def derived(words, used):
    """Words with a prefix or a suffix, of those in `used`."""
    out, length = {}, {}
    def add(w, ps, k=9):
        if w in used and w not in words and k > length.get(w, 0):  # zurück-kehren, not zu-rückkehren
            out[w], length[w] = ps, k
    for w, ps in words.items():
        if w.endswith("en") and ps[-2:] == ("ə", "n") and len(ps) > 3:
            add(w[:-2] + "ung", ps[:-2] + ("ʊ", "ŋ"))
            add(w[:-2] + "er", ps[:-2] + ("ɐ",))
        for e, x in SUFFIXES.items():
            if e != "chen" or w[-1] != "s":  # chemischen is not chemis-chen
                add(w + e, ps + x)
        if ps[-1] == "ɐ" and w.endswith("er"):
            add(w + "in", ps[:-1] + ("ə", "ʁ", "ɪ", "n"))
            add(w + "innen", ps[:-1] + ("ə", "ʁ", "ɪ", "n", "ə", "n"))
        if not prefixed(w, ps):
            for e, x in PREFIXES.items():
                add(e + w, x + ps)
        for e, x in STRESSED.items():
            if ps[-1] == "n" and w[-1] == "n":
                add(e + "zu" + w, tuple(x.split()) + ("ʦ", "u") + weaker(ps), len(e))
            add(e + w, tuple(x.split()) + weaker(ps), len(e))
    return out


# Verbs whose prefix is not stressed, by their second parts; a part with ge- is a participle: über-(ge)nommen.
INSEPARABLE = {w: x.split() for w, x in dict(
    über="holen prüfen nehmen nimmt nahm genommen tragen trägt trug geben gibt gab gegeben fordern setzen weisen wies gewiesen raschen leben sehen sieht sah fallen fällt fiel queren schreiten schritt geschritten treffen trifft traf getroffen winden wand gewunden arbeiten legen lassen lässt ließ fliegen flog geflogen denken dachte gedacht treiben trieb getrieben schätzen springen sprang gesprungen reden schlagen schlägt schlug mitteln schneiden schnitt stehen steht stand gestanden fahren fährt fuhr bieten bot geboten brücken lagern schwemmen spielen steigen stieg gestiegen führen ragen reagieren wachen häufen hören lasten dauern reichen bringen brachte gebracht kommen kam zeugen wiegen wog gewogen wältigen sättigen blicken denken fluten strömen kleben laden streichen schreiben gehen ging",
    unter="schreiben schrieb geschrieben halten hält hielt suchen stützen nehmen nimmt nahm genommen brechen bricht brach gebrochen richten scheiden geschieden schätzen stellen lassen liegen lag gelegen laufen läuft lief sagen werfen warf geworfen drücken teilen streichen strich gestrichen zeichnen graben gräbt mauern wandern bieten binden band gebunden stehen steht stand gestanden zuckern kühlen malen spülen ziehen zieht zog gezogen legen mischen",
    wieder="holen",
    hinter="lassen lässt ließ fragen gehen ging gangen legen ziehen zog",
    durch="suchen queren schauen leuchten löchern brechen bricht brach gebrochen dringen drang gedrungen laufen wühlen blättern leben denken dacht",
    um="geben gibt gab armen runden kreisen klammern fassen zingeln segeln gehen ging",
    wider="sprechen spricht sprach gesprochen legen stehen steht stand standen fahren fährt fuhr rufen setzen spiegeln",
    voll="enden ziehen zieht zog strecken bringen",
    miss="brauchen handeln achten trauen lingen glücken verstehen fallen billigen",
).items()}
KEEP_FIRST = {"missverstehen", "umgehen", "durchlaufen"}


def inseparable(words):
    weak = {"über": ("yː", "b", "ɐ"), "unter": ("ʊ", "n", "t", "ɐ"), "wieder": ("v", "iː", "d", "ɐ"), "hinter": ("h", "ɪ", "n", "t", "ɐ"),
            "durch": ("d", "ʊ", "ʁ", "ç"), "um": ("ʊ", "m"), "wider": ("v", "iː", "d", "ɐ"), "voll": ("f", "ɔ", "l"), "miss": ("m", "ɪ", "s")}
    out = {}
    for first, seconds in INSEPARABLE.items():
        for x in seconds:
            ps, tail = words.get(x), x
            if ps and x.startswith("ge") and ps[:2] == ("ɡ", "ə"):
                ps, tail = ps[2:], x[2:]
            if ps and first + tail not in KEEP_FIRST:
                out[first + tail] = weak[first] + (stressed(tail, tuple(p.replace("ˌ", "") for p in ps)))
                if tail.endswith("en") and ps[-2:] == ("ə", "n"):
                    out[first + tail[:-2] + "ung"] = weak[first] + ps[:-2] + ("ʊ", "ŋ")
    return out


# Endings that look like words, and the short words that do close a compound.
NO_TAIL = set("chen lein ehen eben esten ellen elle innen inen enden ende sten elten eren ihnen ihren seinen einen einer eines einem eine sich nicht oder aber".split())
SHORT_TAIL = set("tag weg uhr rad tor hof ort zug amt see art eis bus bau not rat tür tee tal hut arm los bar akt typ öl ass ruf ton tod mut weh box app abo fuß maß gas gut maß rot los süß arm reh kuh bad bär zoo job pop rap fan mix set tat rum sud hin her vor aus auf an ab".split())


def compounds(words, texts):
    parts = {w for w in words if len(w) >= 3}
    out = {}
    for w in texts:
        if w in words or len(w) < 7:
            continue
        found = []
        for i in range(3, len(w) - 2):
            for link in ("", "s", "es", "n", "en"):
                a = w[:i - len(link)] if link else w[:i]
                if w[:i].endswith(link) and a in parts and w[i:] in parts and w[i:] not in NO_TAIL and (len(w) - i > 3 or w[i:] in SHORT_TAIL):
                    found.append((len(link), -min(len(a), len(w) - i), a, link, w[i:]))
        if found:
            _, _, a, link, b = min(found)
            extra = {"": (), "s": ("s",), "es": ("ə", "s"), "n": ("n",), "en": ("ə", "n")}[link]
            tail = weaker(words[b])
            if b == "weg" and a not in ("rund", "schlank", "durch", "frisch", "glatt", "kurz", "vor", "hin"):
                tail = ("v", "ˌeː", "k")  # Feldweg, but rundweg
            out[w] = words[a] + extra + tail
    return out


def own():
    """The words of de_own.txt. There the stress sign may also stand before the first consonants of its syllable."""
    here = Path(__file__).with_name("de_own.txt")
    text = " ".join(l for l in open(here, encoding="utf8").read().split("\n") if not l.startswith("//")).split()
    out = {}
    for w, x in zip(text[::2], text[1::2]):
        x = re.sub(f"ˈ([^{VOWEL}]+)", r"\1ˈ", unicodedata.normalize("NFD", x).replace("c\u0327", "\u00e7").replace("i̯", "j"))
        out[w] = tuple(re.findall(f"[ˈˌ]?(?:{NUCLEUS.pattern})|.", x))
    return out


def numbers(ours):
    """Compound numbers: siebenundsechzig, dreihundertzwölf."""
    ones = "ein zwei drei vier fünf sechs sieben acht neun".split()
    tens = "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split()
    small = {w: ours[w] for w in ones[1:] + tens + "zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn".split()}
    small["ein"] = ("ˈaɪ", "n")
    out = {o + "und" + t: weaker(small[o]) + ("ʊ", "n", "t") + small[t] for o in ones for t in tens}
    for k, a in enumerate(ones):
        for i, (w, ps) in enumerate({**small, **out}.items()):
            if "hundert" in w or "tausend" in w or (i + k) % 3:
                continue
            out[a + "hundert" + w] = weaker(small[a]) + ("h", "ˌʊ", "n", "d", "ɐ", "t") + ps
            out[a + "tausend" + w] = weaker(small[a]) + ("t", "ˌaʊ", "z", "ə", "n", "t") + ps
        out[a + "hundert"] = small[a] + ("h", "ˌʊ", "n", "d", "ɐ", "t")
        out[a + "tausend"] = small[a] + ("t", "ˌaʊ", "z", "ə", "n", "t")
    for w in "vier fünf sechs neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn".split():
        for e, p in (("te", ("t", "ə")), ("ten", ("t", "ə", "n")), ("ter", ("t", "ɐ")), ("tes", ("t", "ə", "s"))):
            out[w + e] = small[w] + p
    for w, ps in list(small.items()) + list(out.items()):
        if w.endswith("ig"):
            for e, p in (("ste", ("s", "t", "ə")), ("sten", ("s", "t", "ə", "n"))):
                out[w + e] = ps + p
    return out


NASAL = {"ɑ̃": "{an}", "ɛ̃": "{en}", "ɔ̃": "{on}", "œ̃": "{oe}"}


def named(label):
    for a, b in NASAL.items():
        label = label.replace(a, b)
    return label


def main():
    words = {}
    # Entries with a warning of the scan's reader come last, so that a clean entry for the same word wins.
    entries = sorted(csv.DictReader(open(sys.argv[1], encoding="utf8"), delimiter="\t"), key=lambda r: (r["flags"].count(","), bool(r["flags"])))
    for row in entries:
        w = unicodedata.normalize("NFC", row["word"]).lower()
        if not re.fullmatch("[a-zäöüß]+", w) or w in words:
            continue
        if ps := phones(row):
            words[w] = tuple(p for p in ps if p != "ʔ")
    texts = [l.split("\t")[0] for l in open(sys.argv[2], encoding="utf8")]
    texts = [w for w in texts if re.fullmatch("[a-zäöüß]+", w)]
    vowels = "aɛeiɪoɔuʊyʏøœ"
    start = {c: " ".join(y for x in v.split() for y in ([x, "ˈ" + x, "ˌ" + x] if x[0] in vowels else [x])) for c, v in START.items()}
    ours = own()
    words = {**{w: modern(w, ps) for w, ps in words.items()}, **ours}
    listed = list(words.items())
    got = align(listed, start)
    good = {w: ps for (w, ps), g in zip(listed, got) if g and (g[0] < 2.2 and not cut(w, g[1])) or w in ours}
    print("dropped", len(listed) - len(good), [w for w in words if w not in good][::60][:40])
    used = set(texts)
    only_used = lambda d: {w: ps for w, ps in d.items() if w in used}
    made = {}
    parts = {x for w in used for i in range(len(w)) for x in (w[i:], w[:i + 1])}  # a form is of use alone, or as the start or end of a word
    for _ in range(2):
        firm = {w: ps for w, ps in inseparable({**made, **good}).items() if w not in ours}
        good.update(firm)
        made = {**forms({**made, **good}, parts), **made}
        made = {**derived({**made, **good}, used), **made}
        made = only_used({**forms({**made, **good}, parts), **made})
    both = {**made, **good}
    put = {**compounds(both, texts), **numbers(ours)}
    print(len(good), "headwords,", len(made), "forms,", len(put), "compounds;", sum(w not in both and w not in put for w in texts[:3000]), "of the 3000 most used words missing")
    everything = [(w, ps if w in ours else tuple(stressed(w, ["ʁ" if p == "ɐ" and ps[i + 1:i + 2] == ("j",) and re.search("ri[aeouöä]", w) else p for i, p in enumerate(ps)]))) for w, ps in {**put, **both}.items()]
    got = align(everything, start)
    uses = Counter("".join(l) for g in got if g for l in g[1])
    rows = [(w, [named("".join(l)) for l in g[1]]) for (w, _), g in zip(everything, got) if g and g[0] < 2.2 and all(uses["".join(l)] >= 5 for l in g[1])]
    write(sys.argv[3], rows)
    write_left(sys.argv[3], [(w, [named(p) for p in ps]) for w, ps in everything], rows)
    print(len(rows), "rows,", len({l for _, ls in rows for l in ls}), "labels; missing:", " ".join([w for w in texts[:3000] if w not in both and w not in put][:150]))


if __name__ == "__main__":
    main()
