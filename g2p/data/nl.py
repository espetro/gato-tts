"""Writes the training table for the Dutch net. The teacher is our own converter, training/ipa_nl.py, which finds the parts of
compounds with lists of stems; the net learns to read as it does, in less space and in every host of the engine.

python3 data/nl.py <ipa_nl.py> <OpenTaal wordlist.txt> <out.tsv> <texts, .gz too> ... [--rows 150000]

All words of the texts go in, and as many words of OpenTaal as there is room for.
"""
import argparse, collections, gzip, importlib.util, random, re, sys, unicodedata
from multiprocessing import Pool

from align import align, write

PHONE = re.compile(r"ˈ?(?:ɛi|œy|ɑu|[aeoøɑɛɪɔʏəiuyœ]ː?)|.")
WORD = re.compile(r"'?[a-zäëïöüéèêáàíóúç]+(?:'[a-z]{1,3})?")
START = dict(
    a="ɑ aː ɛi ɑu", b="b p", c="k s x ʃ", d="d t", e="ə ɛ eː ɛi øː ʏ", f="f", g="x ɣ ŋ ʒ", h="h", i="ɪ i ə j", j="j", k="k", l="l ə+l", m="m",
    n="n ŋ", o="ɔ oː u ɑu", p="p", q="k", r="r", s="s z ʃ", t="t s", u="ʏ y øː ʋ ə", v="v f", w="ʋ w", x="k+s", y="i j ɪ", z="z s",
    **{"ä": "ɛ", "ë": "ə ɛ eː", "ï": "i ɪ", "ö": "oː ɔ øː", "ü": "y", "é": "eː", "è": "ɛ", "ê": "ɛː ɛ", "á": "aː", "à": "aː", "í": "i", "ó": "oː", "ú": "y", "ç": "s", "'": ""},
)


def load(path):
    global teacher
    spec = importlib.util.spec_from_file_location("converter", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    teacher = m.dutch_to_ipa


def read(w):
    try:
        x = teacher(w)
    except (KeyError, IndexError):
        return None
    return None if " " in x or not x or re.search(r"[\d'.-]", x) else (w, tuple(PHONE.findall(x)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("converter"), p.add_argument("wordlist"), p.add_argument("out"), p.add_argument("texts", nargs="+")
    p.add_argument("--rows", type=int, default=150000)
    a = p.parse_args()
    count = collections.Counter()
    for path in a.texts:
        with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf8") as f:
            for line in f:
                count.update(WORD.findall(unicodedata.normalize("NFC", line).lower().replace("’", "'")))
    used = [w for w, n in count.items() if 1 < len(w) <= 32]
    listed = [w for w in open(a.wordlist, encoding="utf8").read().split("\n") if WORD.fullmatch(w) and 1 < len(w) <= 32 and w not in count]
    random.Random(0).shuffle(listed)
    words = used + listed[: a.rows - len(used)]
    with Pool(6, load, (a.converter,)) as pool:
        pairs = [x for x in pool.map(read, words, 500) if x]
    vowels = "aeoøɑɛɪɔʏəiuyœ"
    start = {c: " ".join(y for x in v.split() for y in ([x, "ˈ" + x] if x[0] in vowels else [x])) for c, v in START.items()}
    got = align(pairs, start)
    uses = collections.Counter("".join(l) for g in got if g for l in g[1])
    rows = [(w, ["".join(l) for l in g[1]]) for (w, _), g in zip(pairs, got) if g and g[0] < 2.2 and all(uses["".join(l)] >= 5 for l in g[1])]
    write(a.out, rows)
    print(len(used), "words of the texts,", len(pairs), "read,", len(rows), "rows,", len({l for _, ls in rows for l in ls}), "labels")


if __name__ == "__main__":
    main()
