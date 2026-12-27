"""Writes the training table for the English net from CMUdict.

python3 data/en.py <dir with cmudict.txt> <out.tsv>
"""
import re, sys
from collections import Counter
from pathlib import Path

from align import align, write, write_left

PHONES = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɜɹ", "EY": "eɪ", "IH": "ɪ", "IY": "i",
    "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "u", "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v",
    "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
START = dict(
    a="æ ə eɪ ɑ ɔ", b="b", c="k s ʧ", d="d", e="ɛ i ə ɪ", f="f", g="ɡ ʤ", h="h", i="ɪ aɪ i ə", j="ʤ", k="k", l="l ə+l", m="m", n="n ŋ",
    o="ɑ oʊ ʌ ə ɔ", p="p f", q="k", r="ɹ əɹ ɜɹ", s="s z ʃ", t="t θ ð ʃ", u="ʌ u ʊ j+u ə", v="v", w="w", x="k+s", y="i aɪ j ɪ", z="z",
)


def phone(p, only_syllable):
    if p[-1] not in "012":
        return PHONES[p]
    base, stress = p[:-1], p[-1]
    if base == "AH" and stress == "0":
        return "ə"
    if base == "ER" and stress == "0":
        return "əɹ"
    return ("" if only_syllable and stress != "1" else {"0": "", "1": "ˈ", "2": "ˌ"}[stress]) + PHONES[base]


def read(path):
    words = {}
    for line in open(path, encoding="latin-1"):
        m = re.match(r"([a-z][a-z']*) ([A-Z0-9 ]+?)\s*(#.*)?$", line.strip())
        if m and m[1] not in words:
            ps = m[2].split()
            words[m[1]] = tuple(phone(p, sum(p[-1].isdigit() for p in ps) == 1) for p in ps)
    return words


def main():
    words = list(read(Path(sys.argv[1]) / "cmudict.txt").items())
    start = {c: " ".join(y for x in v.split() for y in ([x, "ˈ" + x, "ˌ" + x] if x[0] in "æeɑɔɛiɪaoʌuʊɜ" and x != "əɹ" else [x])) for c, v in START.items()}
    got = align(words, start)
    uses = Counter("".join(l) for g in got if g for l in g[1])
    rows = [(w, ["".join(l) for l in g[1]]) for (w, _), g in zip(words, got) if g and g[0] < 3.5 and all(uses["".join(l)] >= 8 for l in g[1])]
    write(sys.argv[2], rows)
    write_left(sys.argv[2], words, rows)
    print(len(words), "words,", len(rows), "kept,", len({l for _, ls in rows for l in ls}), "labels")


if __name__ == "__main__":
    main()
