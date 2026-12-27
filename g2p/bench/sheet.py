"""Writes the page on which a native speaker corrects the readings of the benchmark sentences.

python bench/sheet.py <language> <out.html> [--all]     (needs wasmtime and dist/)
python bench/sheet.py --refresh <out.html>          puts the sentences of an existing page into the present page.html

The page has 40 of the hundred sentences, or with --all every one. One in five gets a mistake on purpose. The page does not say so in words that name them; the list goes to
<out>.planted.json, which stays with us. bench/take.py uses it to see how closely the speaker looked.
"""
import hashlib, html, json, random, re, sys, tomllib, unicodedata, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "py"), str(ROOT / "review")]
from make import HINTS, NAMES, same  # noqa: E402
from tiny_g2p import G2P  # noqa: E402

VOWELS = set("aeiouyɑɐæʌəɜɛɪɔʊʏøœɨɯɤ")


def sentences(lang):
    """(name, group, text) for each sentence; the name comes from the text, so an edited sentence is a new one."""
    group, out = "", []
    for l in (HERE / f"sentences/{lang}.txt").read_text(encoding="utf-8").splitlines():
        if l.startswith("["):
            group = l[1:-1]
        elif l:
            out.append((hashlib.sha256(l.encode()).hexdigest()[:8], group, l))
    return out


def short(rows):
    """40 of the sentences, always the same ones: 20 everyday, 10 numbers, 10 names, half of them sealed where there are enough."""
    out = []
    for group in dict.fromkeys(g for _, g, _ in rows):
        halves = [[r for r in sorted(rows) if r[1] == group and zlib.crc32(r[0].encode()) % 2 == k] for k in (0, 1)]
        want = 5 if group in ("numbers", "names") else 10
        lack = [max(0, want - len(h)) for h in halves]
        out += halves[0][:want + lack[1]] + halves[1][:want + lack[0]]
    return out


def sounds(word):
    """The sounds of a word with their places. Marks after a letter belong to it, stress and tone are left out."""
    return [(m[0], m.start()) for m in re.finditer(r"[^\W\d_][\u0300-\u036fːʰʱ]*", word) if unicodedata.category(m[0][0]) != "Lm"]


def spoil(ipa, known, rng):
    """The same line with one clearly wrong sound: (line, word number), or None if no word is long enough."""
    words = ipa.split(" ")
    at = [i for i, w in enumerate(words) if len(sounds(w)) >= 4]
    if not at:
        return None
    k = rng.choice(at)
    old, start = rng.choice(sounds(words[k]))
    others = [s for s in known if (s[0] in VOWELS) == (old[0] in VOWELS) and same(s) != same(old)]
    if not others:
        return None
    words[k] = words[k][:start] + rng.choice(others) + words[k][start + len(old):]
    return " ".join(words), k


def main(args):
    if args[0] == "--refresh":
        # The same sentences and mistakes, so what the speaker has marked in the browser stays valid.
        out = Path(args[1])
        data = json.loads(re.search(r'id="data">(.*?)</script>', out.read_text(encoding="utf-8"), re.S)[1])
        return write(data, out)
    lang, out = args[0], Path(args[1])
    rows = sentences(lang)
    pack = ROOT / f"dist/{lang}.pack"
    g, rng = G2P(ROOT / "dist/g2p.wasm", pack), random.SystemRandom()
    read = {n: g.ipa(t) for n, _, t in rows}
    items = [dict(id=n, text=t, ipa=read[n]) for n, _, t in (rows if "--all" in args else short(rows))]
    count = {}
    for ipa in read.values():
        for s, _ in (x for w in ipa.split(" ") for x in sounds(w)):
            count[s] = count.get(s, 0) + 1
    known = [s for s, n in count.items() if n >= 5]
    planted = {}
    for i in rng.sample(items, len(items)):
        if len(planted) < len(items) // 5 and (bad := spoil(i["ipa"], known, rng)):
            planted[i["id"]] = dict(word=bad[1], right=i["ipa"].split(" ")[bad[1]], shown=bad[0].split(" ")[bad[1]])
            i["ipa"] = bad[0]
    rng.shuffle(items)
    signs = sorted({c for ipa in read.values() for c in ipa if not c.isspace() and not unicodedata.category(c).startswith("P")}, key=lambda c: (c not in VOWELS, c))
    write(dict(language=lang, pack=hashlib.sha256(pack.read_bytes()).hexdigest()[:12], sheet=f"{rng.getrandbits(32):08x}", items=items, signs=signs), out)
    Path(f"{out}.planted.json").write_text(json.dumps(planted, ensure_ascii=False, indent=1), encoding="utf-8")
    print(lang, len(items), "sentences,", len(planted), "with a mistake on purpose")


def write(data, out):
    lang, signs = data["language"], data["signs"]
    meta = tomllib.loads((ROOT / f"packs/{lang}/pack.toml").read_text(encoding="utf-8"))
    key = [(c, HINTS.get(c, "")) for c in signs if HINTS.get(c) != c]
    page = (HERE / "page.html").read_text(encoding="utf-8")
    rows = "".join(f"<tr><td class=i>{'◌' if unicodedata.category(c) == 'Mn' else ''}{html.escape(c)}</td><td>{html.escape(h)}</td></tr>" for c, h in key)
    for name, value in dict(NAME=NAMES[lang], LANG=lang, COUNT=str(len(data["items"])), TIME="an hour" if len(data["items"]) > 60 else "15 minutes", DIALECT=html.escape(meta["dialect"]), KEY=rows, DATA=json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")).items():
        page = page.replace("{{" + name + "}}", value)
    out.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
