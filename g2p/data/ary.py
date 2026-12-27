"""Writes the training table for the net of Moroccan Arabic (Darija) from the Darija Open Dataset.

python3 data/ary.py <DODa dir> <out.tsv>

DODa writes Darija in Latin letters, with the vowels. Going from there to Arabic letters leaves out what the net has to
learn: the schwa, short vowels in words from Standard Arabic, and doubled consonants. A word that people write in several
ways gives several rows. <out.tsv>.counts gets how often the words are in the sentences. This software includes data sourced from Darija Open Dataset (https://darija-open-dataset.github.io/).
"""
import csv, glob, random, re, sys
from collections import Counter
from pathlib import Path

SOUNDS = dict(zip("btjdrzsfqklmnhwyvpgBTDSRZ23578946", "b t ʒ d r z s f q k l m n h w j v p ɡ b tˤ dˤ sˤ r z ʔ ʕ x ħ h q ɣ tˤ".split()))
PAIRS = {"kh": "x", "gh": "ɣ", "ch": "ʃ", "sh": "ʃ"}
VOWELS = "aiuə"
LETTERS = {"b": "ب", "t": "ت", "ʒ": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "j": "ي", "v": "ڤ", "p": "پ", "ɡ": "ڭ",
           "tˤ": "ط", "dˤ": "ض", "sˤ": "ص", "ʔ": "ء", "ʕ": "ع", "x": "خ", "ħ": "ح", "ɣ": "غ", "ʃ": "ش"}
SUN = {"t", "d", "r", "z", "s", "l", "n", "tˤ", "dˤ", "sˤ", "ʃ", "ʒ"}
LOUD = {"r": 3, "l": 3, "n": 2, "m": 2, "w": 4, "j": 4, "ʕ": 2, "ħ": 1, "h": 1}


def phones(w):
    """The phones of a word in Latin letters, as written, or None."""
    if not re.fullmatch("[a-zBTDSRZ235789 46]+", w) or re.search("c(?!h)|x|tion|eau", w):
        return None
    w = re.sub("oo|ou", "u", w).replace("ee", "i").replace("o", "u").replace("aa", "a")
    out, k = [], 0
    while k < len(w):
        if w[k:k + 2] in PAIRS:
            out.append(PAIRS[w[k:k + 2]])
            k += 2
            if w[k:k + 2] in PAIRS and PAIRS[w[k:k + 2]] == out[-1]:
                out.append(out[-1])
                k += 2
            continue
        c = w[k]
        k += 1
        if c == "e":
            out.append("ə")
        elif c in "aiu":
            out.append(c)
        else:
            out.append(SOUNDS[c])
    fixed = []
    for i, p in enumerate(out):
        before, after = fixed[-1] if fixed else "", out[i + 1] if i + 1 < len(out) else ""
        if p in ("i", "u") and after and after in VOWELS and (before == "" or before in VOWELS or len(fixed) == 1):
            p = {"i": "j", "u": "w"}[p]  # dial, ouad, taia
        elif p in ("i", "u") and before in ("a", "ə"):
            p = {"i": "j", "u": "w"}[p]
        elif p in "jw" and (before == "" or before not in VOWELS) and (after == "" or after not in VOWELS) and before:
            p = {"j": "i", "w": "u"}[p]
        fixed.append(p)
        if p in ("i", "u") and after and after in "aə":
            fixed.append({"i": "j", "u": "w"}[p])
    return fixed


def schwas(ps, noun):
    """Puts in the schwas that the Latin spelling left out: no three consonants meet, and a word ends in at most one after a full vowel."""
    out = [p for i, p in enumerate(ps) if not (p == "ə" and i + 1 < len(ps) and ps[i + 1] in VOWELS)]
    if not any(p in VOWELS for p in out):
        if len(out) == 1:
            return out
        if len(out) == 3 and out[0] != out[1] and (out[1] == out[2] or noun and LOUD.get(out[1], 0) > LOUD.get(out[2], 0)):
            return out[:1] + ["ə"] + out[1:]
        out.insert(len(out) - 1, "ə") if out[-1] != out[-2] else out.insert(len(out) - 2, "ə")
    last = max(i for i, p in enumerate(out) if p in VOWELS)
    tail = out[last + 1:]
    if len(tail) == 2 and tail[0] != tail[1] and out[last] != "ə" or len(tail) == 3 and tail[1] != tail[2]:
        out.insert(len(out) - 1, "ə")
    elif len(tail) == 3:
        out.insert(len(out) - 2, "ə")
    i = max(k for k, p in enumerate(out) if p in VOWELS)
    while i >= 0:  # out[i] is a vowel; look at the consonants before it
        j = i
        while j > 0 and out[j - 1] not in VOWELS:
            j -= 1
        room = i - j - 1  # consonants besides the one that starts this syllable
        if room >= 2:
            at = i - 2
            if at - 1 >= j and out[at - 1] == out[at]:
                at -= 1
            if at > j or j > 0:
                if at == j:
                    i = j - 1
                    continue
                out.insert(at, "ə")
                i = at
                continue
        i = j - 1
    return out


def spell(ps, style):
    """One way to write the word in Arabic letters: [(letter, label)]."""
    units = []
    for p in ps:
        if units and p not in VOWELS and units[-1] == [p, ""]:
            units[-1][0] = p + "ː"
        elif units and p == "ə" and units[-1][0] not in VOWELS:
            units[-1][1] = "ə"
        else:
            units.append([p, ""])
    vowels = sum(u[0] in VOWELS for u in units)
    out = []
    for i, (p, v) in enumerate(units):
        first, last = i == 0, i == len(units) - 1
        base = p.rstrip("ː")
        if p in ("a", "i", "u", "ə"):
            if first:
                out += {"a": [(random.choice("أاا"), "a")], "i": [(random.choice("إا"), "i")], "u": [("أ", "u")] if random.random() < 0.5 else [("أ", "-"), ("و", "u")], "ə": [("ا", "ə")]}[p]
            elif last:
                if p == "a":
                    out.append((random.choice("ةةةاا" if vowels > 1 else "ااى"), "a"))
                elif p == "u" and random.random() < 0.4:
                    out += [("و", "u"), ("ا", "-")]
                else:
                    out.append(({"i": "ي", "u": "و"}.get(p, "ا"), p))
            elif style == "short" and vowels > 1 and random.random() < 0.5 and out and out[-1][1][-1:] not in VOWELS:
                out[-1] = (out[-1][0], out[-1][1] + p)
            else:
                out.append(({"a": "ا", "i": "ي", "u": "و"}.get(p, "ا"), p))
            continue
        c = LETTERS[base]
        r = random.random()
        if base == "t" and r < 0.05:
            c = "ث"
        elif base == "d" and r < 0.05:
            c = "ذ"
        elif base == "dˤ" and r < 0.25:
            c = "ظ"
        elif base == "p" and r < 0.3:
            c = "ب"
        elif base == "v" and r < 0.4:
            c = "ف"
        elif base == "ɡ" and r < 0.1:
            c = "ك"
        elif base == "ʔ":
            c = "أ" if first else random.choice("ءئأ")
        out.append((c, p + v))
    # The article: l and a consonant, or a doubled first consonant.
    if len(units) > 2 and units[0] == ["l", ""] and units[1][0] not in VOWELS and random.random() < 0.7:
        out = article(out[1:], "")
    elif units[0][0].endswith("ː") and units[0][0][:-1] in SUN and random.random() < 0.7:
        out = [("ا", "-"), ("ل", "-")] + out
    return out


def article(out, before):
    """The word with the article, whose l becomes the next consonant if that is made with the tip of the tongue. Before the
    article may stand و and, ف in, ب with or ل to."""
    letter, label = out[0]
    sound = re.match(".ˤ?", label)[0]
    sun = sound in SUN and label[len(sound):][:1] != "ː"
    if sun:
        out = [(letter, sound + "ː" + label[len(sound):])] + out[1:]
    l = "-" if sun or sound in SUN else "l"
    if before == "ل":
        return [("ل", "l" if l == "-" else "lː"), ("ل", "-")] + out
    return [(c, {"و": "u", "ف": "f", "ب": "b"}[c]) for c in before] + [("ا", "-"), ("ل", l)] + out


def main():
    base, target = sys.argv[1:]
    random.seed(1)
    words, instead = {}, {}  # word in Latin letters: whether to read it as a noun; other spellings of a word: the one we take
    for path in sorted(glob.glob(f"{base}/**/*.csv", recursive=True)):
        name = Path(path).stem
        if name in ("imagenet_b_darija", "sentences", "idioms", "proverbs"):
            continue
        noun = not re.search("verb|conjug|imperative", name) or name == "adverbs"
        same = "n1" in open(path, encoding="utf8").readline()
        for row in list(csv.reader(open(path, encoding="utf8")))[1:]:
            forms = [f.strip() for f in (row[:-1] if same or name in ("femalenames", "malenames") else row)]
            forms = [f for f in forms if f and " " not in f and phones(f)]
            if same and forms:
                best = min(forms, key=lambda f: (f.count("a") - 2 * f.count("aa"), -f.count("e"), -sum(c in "TDS" for c in f)))
                instead.update({f: best for f in forms})
                forms = [best]
            for f in forms:
                words.setdefault(f, noun)
    said, count = Counter(), Counter()  # how often a word is in the sentences, in Latin and in Arabic letters
    for row in list(csv.reader(open(f"{base}/sentences.csv", encoding="utf8")))[1:]:
        for k, w in enumerate(re.findall("[A-Za-z0-9]+", row[-1])):
            w = w if k else w[0].lower() + w[1:]
            if len(w) > 1 and not w.isdigit() and phones(w):
                words.setdefault(instead.get(w, w), False)
                said[instead.get(w, w)] += 1
    rows = {}
    for w, noun in words.items():
        ps = phones(w)
        no = len(ps) > 4 and ps[:2] == ["m", "a"] and ps[-1] == "ʃ" and ps[-2] != "ʃ"  # ma…sh is not: the sh is stuck on
        ps = schwas(ps[:-1], noun) + ["ʃ"] if no else schwas(ps, noun)
        for style in ("full", "full", "short", "short"):
            out = spell(ps, style)
            if random.random() < 0.05:
                out = [("و", "w" if ps[0] in VOWELS else "u")] + out
            letters = "".join(c for c, _ in out)
            rows.setdefault(letters, Counter())[" ".join(l for _, l in out)] += 1
            count[letters] = max(count[letters], said[w])
        if noun and len(ps) > 2 and ps[0] not in VOWELS and ps[0] != ps[1] and not (ps[0] == "l" and ps[1] not in VOWELS):
            for before in ("", random.choice("وفبل")):
                out = article(spell(ps, random.choice(("full", "short"))), before)
                rows.setdefault("".join(c for c, _ in out), Counter())[" ".join(l for _, l in out)] += 2
    uses = Counter(l for r in rows.values() for l in r.most_common(1)[0][0].split(" "))
    with open(target, "w", encoding="utf8") as f:
        n = 0
        for letters, r in rows.items():
            labels = r.most_common(1)[0][0]
            if len(letters) > 1 and all(uses[l] >= 5 for l in labels.split(" ")):
                f.write(f"{letters}\t{labels}\n")
                n += 1
    with open(target + ".counts", "w", encoding="utf8") as f:
        f.writelines(f"{w}\t{n}\n" for w, n in count.most_common() if n)
    print(len(words), "words,", n, "rows,", len(uses), "labels")


if __name__ == "__main__":
    main()
