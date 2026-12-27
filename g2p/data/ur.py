"""Writes the training table for the Urdu net. Urdu leaves out most short vowels, Hindi writes them all, and the two share
most of their words. So an Urdu word gets the vowels of the Hindi word that would be spelled with the same letters.

python3 data/ur.py <cv_ur.txt> <cv_hi.txt> <urd_train.json> <hin_train.json> <out.tsv>

data/ur_own.txt goes first: the most frequent words, read by hand. Of Aksharantar we leave out the rows from Dakshina.
"""
import json, random, re, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from align import align, write

SHORT = {"ə", "ɪ", "ʊ"}
LONG = {"aː", "iː", "uː", "eː", "ɛː", "oː", "ɔː"}
VOWELS = SHORT | LONG
CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह", "k kʰ ɡ ɡʱ ŋ ʧ ʧʰ ʤ ʤʱ n ʈ ʈʰ ɖ ɖʱ n t tʰ d dʱ n p pʰ b bʱ m j r l ʋ ʃ ʃ s h".split()))
NUKTA = {"क": "q", "ख": "x", "ग": "ɣ", "ज": "z", "ड": "ɽ", "ढ": "ɽʱ", "फ": "f", "झ": "ʒ"}
SIGNS = dict(zip("ािीुूेैोौृॅॉ", "aː ɪ iː ʊ uː eː ɛː oː ɔː ɪ ɛː ɔː".split()))
FULL = dict(zip("अआइईउऊएऐओऔऋऍऑ", "ə aː ɪ iː ʊ uː eː ɛː oː ɔː ɪ ɛː ɔː".split()))
# The letters of Urdu by the sound that a Hindi speller would write.
LOOSE = {**dict(zip("بپتٹثجچحخدڈذرڑزژسشصضطظغفقکگلمنںہھيیےوؤئءاآأۓ", "b p t T s j c h K d D j r D j j s S s j t j g P k k g l m n n h h Y Y Y V V - - A A A Y".split()))}
OF = {"p": "p", "pʰ": "P", "f": "P", "b": "b", "bʱ": "bh", "t": "t", "tʰ": "th", "d": "d", "dʱ": "dh", "ʈ": "T", "ʈʰ": "Th", "ɖ": "D", "ɖʱ": "Dh", "ɽ": "D", "ɽʱ": "Dh",
      "ʧ": "c", "ʧʰ": "ch", "ʤ": "j", "ʤʱ": "jh", "z": "j", "ʒ": "j", "k": "k", "kʰ": "K", "q": "k", "x": "K", "ɡ": "g", "ɡʱ": "gh", "ɣ": "g", "ʋ": "V", "s": "s", "ʃ": "S", "h": "h",
      "m": "m", "n": "n", "ŋ": "n", "l": "l", "r": "r", "j": "Y", "\u0303": "n"}
# What the Urdu letter says where Hindi writes a plainer one.
FINER = {"ز": ("ʤ", "z"), "ذ": ("ʤ", "z"), "ض": ("ʤ", "z"), "ظ": ("ʤ", "z"), "ژ": ("ʤ", "ʒ"), "ق": ("k", "q"), "خ": ("kʰ", "x"), "غ": ("ɡ", "ɣ"), "ف": ("pʰ", "f")}
START = dict(ب="b", پ="p", ت="t", ٹ="ʈ", ث="s", ج="ʤ z", چ="ʧ", ح="h ɛː+h", خ="x k+ʰ", د="d", ڈ="ɖ", ذ="z ʤ", ر="r", ڑ="ɽ ɖ", ز="z ʤ", ژ="ʒ ʤ", س="s", ش="ʃ", ص="s", ض="z ʤ", ط="t", ظ="z ʤ",
             ع="aː ə ɪ ʊ", غ="ɣ ɡ", ف="f p+ʰ", ق="q k", ک="k", گ="ɡ", ل="l", م="m", ن="n ŋ \u0303", ں="\u0303 n", ہ="h aː", ھ="ʰ ʱ", ی="iː eː ɛː j", ے="eː ɛː", و="oː uː ɔː ʋ", ئ="iː", ؤ="oː uː",
             ا="aː ə ɪ ʊ", آ="aː", ء="", أ="ə")
MORE = "əɪʊ"


def clean(w):
    w = w.replace("ي", "ی").replace("ى", "ی").replace("ك", "ک").replace("ه", "ہ").replace("ة", "ہ").replace("ۃ", "ہ").replace("ۂ", "ہ").replace("ۓ", "ئے").replace("أ", "ا").replace("ٱ", "ا")
    return re.sub("[^ءآئؤ-یے]|[\u064b-\u065f\u0670]", "", unicodedata.normalize("NFC", w))


def hindi(word):
    """The phones of a Hindi word, with the vowels that are written but not said left out."""
    w = unicodedata.normalize("NFD", word)
    out, k = [], 0
    while k < len(w):
        c = w[k]
        k += 1
        if c in CONSONANTS:
            p = CONSONANTS[c]
            if k < len(w) and w[k] == "़":
                p, k = NUKTA.get(c, p), k + 1
            if k < len(w) and w[k] == "्":
                out.append(p)
                k += 1
            elif k < len(w) and w[k] in SIGNS:
                out += [p, SIGNS[w[k]]]
                k += 1
            else:
                out += [p, "ə?"]
        elif c in FULL:
            out.append(FULL[c])
        elif c in "ंँ":
            if k < len(w) and w[k] in CONSONANTS and not (out and out[-1] in LONG):
                nxt = CONSONANTS[w[k]]
                out.append("m" if nxt[0] in "pbm" else "ŋ" if nxt[0] in "kɡ" else "n")
            else:
                out.append("\u0303")
        elif c in "ः\u200c\u200d":
            continue
        else:
            return None
    if out and out[-1] == "ə?" and sum(p in VOWELS or p == "ə?" for p in out) > 1:
        out.pop()
    vowel = lambda i: 0 <= i < len(out) and (out[i] in VOWELS or out[i] == "ə?")
    for i in range(len(out) - 2, 1, -1):  # a schwa between single consonants with vowels around them
        if out[i] == "ə?" and vowel(i - 2) and not vowel(i - 1) and i + 2 < len(out) + 0 and not vowel(i + 1) and vowel(i + 2) and out[i - 1] != "\u0303":
            out.pop(i)
    out = ["ə" if p == "ə?" else p for p in out]
    for i in range(len(out) - 1):  # kəhna is said kɛhna
        if out[i] == "ə" and out[i + 1] == "h" and (i + 2 == len(out) or out[i + 2] not in LONG):
            out[i] = "ɛː"
            if i + 2 < len(out) and out[i + 2] == "ə":
                out[i + 2] = ""
    return [p for p in out if p]


def spelled(phones):
    """The loose letters that Urdu would write."""
    out = ""
    for i, p in enumerate(phones):
        if p in VOWELS:
            first = i == 0
            after = i > 0 and phones[i - 1] in VOWELS
            long_ = {"aː": "A", "iː": "Y", "eː": "Y", "ɛː": "Y", "uː": "V", "oː": "V", "ɔː": "V"}.get(p, "")
            if p == "ɛː" and i + 1 < len(phones) and phones[i + 1] == "h":
                long_ = ""
            out += ("A" if first else "") + long_ + ("" if not after else "")
        else:
            out += OF[p]
    if phones[-1] in ("eː", "ɛː"):
        out += "e"
    return re.sub(r"(.)\1+", r"\1", out)


def keys(word):
    """The loose letters of an Urdu word, by what its ع and its last ہ may be."""
    found = set()
    for ain in ("", "A"):
        for h in "hA":
            if h == "A" and word[-1:] != "ہ":
                continue
            k = "".join(ain if c == "ع" and i else "A" if c == "ع" else h if c == "ہ" and i == len(word) - 1 else LOOSE.get(c, "?") for i, c in enumerate(word))
            found.add(re.sub(r"(.)\1+", r"\1", k.replace("-", "")) + ("e" if word[-1:] == "ے" else ""))
    return found


def stressed(phones):
    """The stress sign before the vowel of the heaviest syllable; the last syllable counts one less, and the later of equals wins."""
    at = [i for i, p in enumerate(phones) if p in VOWELS]
    if not at:
        return phones
    weight = []
    for n, i in enumerate(at):
        end = at[n + 1] if n + 1 < len(at) else len(phones)
        after = len([p for p in phones[i + 1:end] if p != "\u0303"]) - (n + 1 < len(at) and end > i + 1)
        whole = (phones[i] in LONG) + 1 + min(after, 2)
        weight.append(min(whole - 1 if n + 1 == len(at) else whole, 2))
    best = max(range(len(at)), key=lambda n: (weight[n], n))
    return phones[:at[best]] + ["ˈ" + phones[at[best]]] + phones[at[best] + 1:]


def cut(ipa):
    """A string of phones, taken apart."""
    return re.findall("ˈ?[əɪʊaiueɛoɔ]ː?|.[ʰʱ]?", ipa)


def finer(word, phones):
    """The Hindi speller writes z as ʤ and so on; the Urdu letters tell."""
    for letters, plain, rough, fine in (("زذضظ", "ج", "ʤ", "z"), ("ژ", "ج", "ʤ", "ʒ"), ("ق", "ک", "k", "q"), ("خ", "ک", "kʰ", "x"), ("غ", "گ", "ɡ", "ɣ"), ("ف", "پ", "pʰ", "f")):
        if any(c in word for c in letters) and plain not in word:
            phones = [fine if x == rough else x for x in phones]
        elif not any(c in word for c in letters):
            phones = [rough if x == fine else x for x in phones]
    return phones


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        new = [i + 1]
        for j, y in enumerate(b):
            new.append(min(row[j] + (x != y), row[j + 1] + 1, new[j] + 1))
        row = new
    return row[-1]


def main():
    cv_ur, cv_hi, ak_ur, ak_hi, out = sys.argv[1:]
    own = {}
    for line in (Path(__file__).parent / "ur_own.txt").read_text(encoding="utf8").splitlines():
        if not line.startswith("//"):
            flat = line.split()
            own.update((clean(w), tuple(cut(x))) for w, x in zip(flat[::2], flat[1::2]))
    said = defaultdict(Counter)  # loose letters: phones, how often
    for w, n in Counter(re.findall("[\u0900-\u097f]+", unicodedata.normalize("NFC", open(cv_hi, encoding="utf8").read()).replace("।", " "))).items():
        p = hindi(w)
        if p:
            said[spelled(p)][tuple(p)] += n
    roman = defaultdict(dict)
    for line in open(ak_hi, encoding="utf8"):
        r = json.loads(line)
        if r["source"] != "Dakshina" and (p := hindi(r["native word"])):
            roman[spelled(p)][tuple(p)] = r["english word"].lower()
    count = Counter(clean(w) for w in re.findall("[\u0600-\u06ff]+", open(cv_ur, encoding="utf8").read()))
    words = dict(own)
    for w in count:
        got = Counter()
        for k in keys(w):
            got.update(said.get(k, {}))
        if w and w not in words and got:
            words[w] = tuple(stressed(finer(w, got.most_common(1)[0][0])))
    by_cv = len(words) - len(own)
    for line in open(ak_ur, encoding="utf8"):
        if len(words) > 50000:
            break
        r = json.loads(line)
        w = clean(r["native word"])
        if r["source"] == "Dakshina" or not 3 <= len(w) <= 12 or w in words:
            continue
        e = r["english word"].lower()
        near = [(distance(e, x), p) for k in keys(w) for p, x in roman.get(k, {}).items()]
        if near and min(near)[0] <= (1 if len(e) < 8 else 2):
            words[w] = tuple(stressed(finer(w, min(near)[1])))
    split = lambda ps: tuple(y for p in ps for y in ((p[:-1], p[-1]) if p[-1] in "ʰʱ" and len(p) > 1 else (p,)))
    items = [(w, split(p)) for w, p in words.items()]
    start = {}
    for c, v in START.items():
        usual = v.split()
        usual += ["ˈ" + x for x in usual if x in VOWELS]
        if c not in "اآےںھ":
            usual += [f"{x}+{s}{y}" for x in usual if x not in VOWELS and x[0] != "ˈ" for y in MORE for s in ("", "ˈ")]
        start[c] = " ".join(usual)
    start["ھ"] += " " + " ".join(f"{x}+{s}{y}" for x in "ʰʱ" for y in MORE for s in ("", "ˈ"))
    rows, bad = [], []
    got = align(items, start)
    uses = Counter("".join(l) for g in got if g for l in g[1])
    for (w, p), g in zip(items, got):
        if g is None or any(uses["".join(l)] < (3 if w in own else 10) for l in g[1]) or g[0] > 3.2 and w not in own:
            bad.append(w)
            continue
        labels = ["".join(l) for l in g[1]]
        rows.append((w, [l.replace(*FINER[c]) if c in FINER else l for c, l in zip(w, labels)]))
    write(out, rows)
    covered = sum(n for w, n in count.items() if w in words)
    print(f"{len(own)} own words, {by_cv} of Common Voice by Hindi, {len(words) - by_cv - len(own)} of Aksharantar by Hindi; {len(rows)} rows, {len(uses)} labels")
    print(f"{100 * covered / sum(count.values()):.1f}% of running words have a reading; not aligned:", len(bad), [w for w in bad if w in own][:40])


if __name__ == "__main__":
    main()
