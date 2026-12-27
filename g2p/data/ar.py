"""Writes the training table for the Arabic net from vowelled sentences: each letter with the vowel marks that follow it.

python3 data/ar.py <out.tsv> <file or folder of texts ...>

Texts are .txt with one sentence per line, or .jsonl with the sentence in "text". The marks are brought to one habit:
no sukun, no marks on a bare alef, the vowel before a long vowel always written, tanwin before its alef.
"""
import argparse, json, random, re
from collections import Counter
from functools import lru_cache
from pathlib import Path

A, I, U, DOUBLE, NONE, DAGGER = "\u064e", "\u0650", "\u064f", "\u0651", "\u0652", "\u0670"
AN, IN, UN = "\u064b", "\u064d", "\u064c"
MARKS = AN + UN + IN + A + U + I + DOUBLE + NONE + DAGGER
VOWELS = {A, I, U, AN, IN, UN}
SUN = set("تثدذرزسشصضطظلن")
LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي"
CARRIED = {"أ", "إ"}
LONGEST = 400


def units(word):
    return [[m[1], "".join(sorted(set(m[2]) - {NONE}, key=(DOUBLE + AN + UN + IN + A + U + I + DAGGER).index))] for m in re.finditer(f"([{LETTERS}])([{MARKS}]*)", word)]


@lru_cache(None)
def read(word):
    """[[letter, marks]] of a word, or None if its marks cannot be right."""
    out = units(word)
    n = len(out)
    for k, (c, m) in enumerate(out):
        after = out[k + 1] if k + 1 < n else ["", ""]
        if c == "ا" and m:
            if k and m == AN and not out[k - 1][1].strip(DOUBLE):
                out[k - 1][1] += AN
            out[k][1] = m = ""
        m = m.replace(A + DAGGER, A).replace(DAGGER, A)
        if c in "اآى":
            out[k][1] = "" if c != "ى" or m in ("", AN) else m
            continue
        silent = c == "و" and after[0] == "ا" and k + 2 == n  # the alef of كتبوا
        if not m.strip(DOUBLE) and not after[1] and after[0] in ("ا", "ى", "و", "ي") and not silent:
            m += {"و": U, "ي": I}.get(after[0], A)
        out[k][1] = m
        if len(m.strip(DOUBLE)) > 1:
            return None
    article = next((k for k in range(min(n - 2, 3)) if out[k][0] == "ا" and out[k + 1][0] == "ل" and not out[k + 1][1]), None)
    if article is not None and all(c in "وفبك" for c, _ in out[:article]) and out[article + 2][0] in SUN and DOUBLE not in out[article + 2][1]:
        out[article + 2][1] = DOUBLE + out[article + 2][1]
    bare = [c not in "اآى" and not m for c, m in out]
    for k in range(n - 1):
        lam = out[k][0] == "ل" and k and out[k - 1][0] == "ا"
        if bare[k] and bare[k + 1] and k + 2 < n and not lam:
            return None  # two consonants without a vowel
    if n > 1 and bare[0] and out[0][0] != "ا":
        return None
    return out


def rows(line):
    """The parts of a line between punctuation, as [(letter, label)]."""
    line = line.replace("ٱ", "ا").replace("ی", "ي").replace("ک", "ك").replace("ـ", "")
    line = re.sub("[\u200e\u200f\u202a-\u202e\u06d6-\u06ed]", "", line)
    for part in re.split(f"[^{LETTERS}{MARKS} ]+", line):
        words = [w for w in part.split() if w]
        if not words:
            continue
        marked = [read(w) for w in words]
        if any(not w for w in marked):
            continue
        if sum(bool(m) for w in marked for _, m in w) < .5 * sum(len(w) for w in marked) and len(words) > 1:
            continue
        # A longer part is cut between words, as the engine does.
        out = []
        for w in marked:
            if len(out) + len(w) > LONGEST:
                yield out
                out = []
            out += ([(" ", "-")] if out else []) + [(c, m or "-") for c, m in w]
        yield out


def careless(row, rng):
    """The same row as people type it, without some of the hamzas."""
    return [("ا" if c in CARRIED and rng.random() < .8 else c, m) for c, m in row]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("texts", nargs="+", type=Path)
    a = p.parse_args()
    rng, seen, count = random.Random(0), set(), Counter()
    with open(a.out, "w", encoding="utf8") as f:
        for path in a.texts:
            for file in sorted(path.glob("*.txt")) if path.is_dir() else [path]:
                for line in open(file, encoding="utf-8-sig"):
                    for row in rows(json.loads(line)["text"] if file.suffix == ".jsonl" else line):
                        row = careless(row, rng) if rng.random() < .1 else row
                        text = "".join(c for c, _ in row)
                        if text in seen:
                            continue
                        seen.add(text)
                        count[path.name] += 1
                        count[path.name + " letters"] += len(text)
                        f.write(text + "\t" + " ".join(m for _, m in row) + "\n")
    print(dict(count))


if __name__ == "__main__":
    main()
