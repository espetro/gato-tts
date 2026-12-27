"""Writes a page on which a native speaker checks a language pack. It works offline and needs no installation.

python review/make.py <language> <sentences, one per line> <out.html> [espeak-ng voice]     (needs wasmtime, dist/ and, for the voice, espeak-ng)

Half of the words are frequent ones that espeak-ng reads in an unusual other way, the rest are drawn at random. The page does
not say which is which, and espeak-ng's reading is never shown or stored: it only decides what is worth asking.
"""
import collections, hashlib, html, json, random, re, subprocess, sys, tomllib, unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))
from gato_g2p import G2P  # noqa: E402

NAMES = dict(ar="Arabic", ary="Darija", ca="Catalan", de="German", el="Greek", en="English", es="Spanish", eu="Basque", fr="French", gl="Galician", he="Hebrew",
             id="Indonesian", it="Italian", ko="Korean", ml="Malayalam", ms="Malay", nl="Dutch", pl="Polish", pt="Portuguese", scn="Sicilian", te="Telugu", th="Thai",
             tl="Filipino", ur="Urdu", vi="Vietnamese", zh="Mandarin")
HINTS = {
    "ˈ": "the vowel after this mark is stressed", "ː": "the sound before it is long", "ʰ": "a puff of air after the sound", "ʱ": "a breathy puff after the sound", "͈": "a tense consonant",
    "‿": "the two words are joined", "a": "a in Spanish casa", "ɑ": "a in father", "ɐ": "a weak a", "æ": "a in cat", "ʌ": "u in cup", "ə": "a in about", "ɜ": "ir in bird", "e": "é in French été",
    "ɛ": "e in bed", "i": "ee in see", "ɪ": "i in sit", "o": "o in Spanish solo", "ɔ": "o in British lot, more open than o", "u": "oo in food", "ʊ": "u in put", "y": "u in French lune",
    "ʏ": "ü in German Hütte", "ø": "eu in French feu", "œ": "eu in French peur", "ɨ": "y in Polish syn", "ɯ": "oo with spread lips", "ɤ": "o with spread lips", "j": "y in yes", "w": "w in we",
    "ɥ": "u in French huit", "ɰ": "a weak g, almost a vowel", "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "ɡ": "g in go", "ʔ": "the catch in uh-oh", "q": "a k far back in the mouth", "f": "f", "v": "v",
    "θ": "th in thin", "ð": "th in this", "s": "s", "z": "z", "ʃ": "sh in ship", "ʒ": "s in vision", "ʂ": "sh with the tongue curled back", "ʐ": "the same, voiced", "ɕ": "a soft sh", "ʑ": "a soft zh",
    "ç": "ch in German ich", "x": "ch in German Bach", "χ": "ch in German Bach, further back", "ɣ": "g in Spanish agua", "ʁ": "r in French rue", "ħ": "a strong h from the throat", "ʕ": "the Arabic ain", "ˤ": "the consonant before it is dark and heavy", "h": "h",
    "ɦ": "a voiced h", "ʦ": "ts in cats", "ʣ": "ds in beds", "ʧ": "ch in chip", "ʤ": "j in jump", "ʨ": "a soft ch", "ʥ": "a soft j", "ꭧ": "ch with the tongue curled back", "c": "ky", "ɟ": "gy", "ʝ": "y in Spanish yo",
    "m": "m", "n": "n", "ɲ": "ny in canyon", "ŋ": "ng in sing", "ɳ": "n with the tongue curled back", "l": "l", "ɭ": "l with the tongue curled back", "ʎ": "ll in million", "ɫ": "l in full", "r": "a rolled r",
    "ɾ": "r in Spanish pero", "ɹ": "r in English red", "ɻ": "r with the tongue curled back", "ʋ": "between v and w", "β": "b in Spanish haber", "ʈ": "t with the tongue curled back", "ɖ": "d with the tongue curled back",
    "ɓ": "b with air drawn in", "ɗ": "d with air drawn in", "˥": "high pitch", "˦": "fairly high pitch", "˧": "middle pitch", "˨": "fairly low pitch", "˩": "low pitch", "ˀ": "a catch in the voice", "\u0303": "the vowel before it goes through the nose",
    "ˌ": "the vowel after this mark has a weaker stress", "ɽ": "r with the tongue curled back, one tap", "ɚ": "er in American better",
}
SAME = [("[ˈˌː.‿˥˦˧˨˩ˀ|]", ""), ("[ɐɑ]", "a"), ("ɪ", "i"), ("ʊ", "u"), ("ɛ", "e"), ("ɔ", "o"), ("g", "ɡ"), ("ʦ", "ts"), ("ʣ", "dz"), ("ʧ", "tʃ"), ("ʤ", "dʒ"), ("ʨ", "tɕ"), ("ʥ", "dʑ"), ("ꭧ", "tʂ"), ("[ɾɹɻʀʁ]", "r"), ("[0-9_ ]", "")]


def same(s):
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) not in ("Mn", "Cf"))
    for a, b in SAME:
        s = re.sub(a, b, s)
    return s


def changes(a, b):
    """The sounds that differ, by the shortest way from a to b."""
    t = [[(i + j, ()) if not i * j else None for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            t[i][j] = min((t[i - 1][j - 1][0] + (a[i - 1] != b[j - 1]), 0), (t[i - 1][j][0] + 1, 1), (t[i][j - 1][0] + 1, 2))
    i, j, out = len(a), len(b), []
    while i or j:
        way = t[i][j][1] if i and j else (1 if i else 2)
        x, y = a[i - 1] if way != 2 else "", b[j - 1] if way != 1 else ""
        i, j = i - (way != 2), j - (way != 1)
        if x != y:
            out.append((x, y))
    return out


def odd(words, ours, voice):
    """The words that espeak-ng reads otherwise, unless in a way that is usual for that sound: that is notation."""
    ask = lambda w: subprocess.run(["espeak-ng", "-v", voice, "-q", "--ipa", "--", w], capture_output=True, text=True).stdout
    with ThreadPoolExecutor(4) as pool:
        theirs = list(pool.map(ask, words))
    diff = {w: changes(same(ours[w]), same(t)) for w, t in zip(words, theirs)}
    often = collections.Counter(c for d in diff.values() for c in set(d))
    return [w for w in words if any(often[c] <= len(words) / 60 for c in diff[w])]


def main():
    lang, texts, out, *voice = sys.argv[1:]
    meta = tomllib.loads((ROOT / f"packs/{lang}/pack.toml").read_text(encoding="utf-8"))
    pack = ROOT / f"dist/{lang}.pack"
    g, rng = G2P(ROOT / "dist/g2p.wasm", pack), random.Random(7)
    lines = [l.split("\t")[0].strip() for l in open(texts, encoding="utf-8")]
    lines = list(dict.fromkeys(l for l in lines if l))
    rng.shuffle(lines)
    lines = lines[:60000]
    spaced = lang not in ("th", "zh")
    if spaced:
        count = collections.Counter(w for l in lines for w in re.findall(r"[^\W\d_][^\W\d_\u0300-\u036f]*(?:[\w\u0300-\u036f\u0900-\u0dff'’-]*(?:[^\W_]|[\u0900-\u0963\u0980-\u0dff]))?", l) if len(w) > 1)
        low = collections.Counter()
        for w, n in count.items():
            low[w.lower()] += n if w == w.lower() or lang == "de" else 0
        # German nouns keep their capital
        shown = {w.lower(): w for w, _ in reversed(count.most_common())} if lang == "de" else {}
        words = [shown.get(w, w) for w, n in low.most_common(2500) if n and len(w) > 2][:1500]
    else:
        words = [w for w in (ROOT / f"packs/{lang}/words.txt").read_text(encoding="utf-8").split() if len(w) > 1]
    ours = {w: g.ipa(w) for w in words}
    words = [w for w in words if ours[w].strip()]
    flagged = odd(words, ours, voice[0]) if voice else []
    pick = flagged[:: max(1, len(flagged) // 30)][:30]
    rest = [w for w in words if w not in pick]
    pick += rng.sample(rest, min(60 - len(pick), len(rest)))
    rng.shuffle(pick)
    size = (lambda l: len(l.split())) if spaced else (lambda l: len(l) // 3)
    good = [l for l in lines if 4 <= size(l) <= 11 and len(l) < 90 and not re.search(r"[\d()\[\]/\"«»“”„]", l)]
    numbers = ["7", "16", "21", "75", "100", "346", "1994", "2026"]
    groups = [("Words", pick), ("Sentences", good[:12]), ("Numbers", numbers)]
    items = [dict(kind=k, text=t, ipa=g.ipa(t)) for k, ts in groups for t in ts]
    used = collections.Counter(c for i in items for c in i["ipa"] if not c.isspace() and not unicodedata.category(c).startswith("P"))
    key = []
    for c, _ in used.most_common():
        if HINTS.get(c) == c:
            continue  # p is p
        eg = [i["text"] for i in items if i["kind"] == "Words" and c in i["ipa"]]
        key.append([c, HINTS.get(c, ""), ", ".join(sorted(eg, key=len)[:2])])
    data = dict(language=lang, name=NAMES[lang], pack=hashlib.sha256(pack.read_bytes()).hexdigest()[:12], items=items)
    page = (ROOT / "review/page.html").read_text(encoding="utf-8")
    rows = "".join(f"<tr><td class=i>{'◌' if unicodedata.category(c) == 'Mn' else ''}{html.escape(c)}</td><td>{html.escape(h)}</td><td dir=auto>{html.escape(e)}</td></tr>" for c, h, e in key)
    for name, value in dict(NAME=NAMES[lang], LANG=lang, DIALECT=html.escape(meta["dialect"]), KEY=rows, DATA=json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")).items():
        page = page.replace("{{" + name + "}}", value)
    Path(out).write_text(page, encoding="utf-8")
    print(lang, len(items), "items,", len(flagged), "of", len(words), "words flagged,", "no hint for:", " ".join(c for c, h, _ in key if not h) or "-")


if __name__ == "__main__":
    main()
