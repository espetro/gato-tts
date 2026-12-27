"""Finds which phones each letter of a word stands for, from words with their phones only.

Every letter gets 0 to 3 phones. The prices of the pairs come from counting them in the cheapest cuts, over and over.
"""
import math
from collections import Counter

LONGEST = 3


def viterbi(letters, phones, price, other):
    n, m = len(letters), len(phones)
    best = {0: (0.0, ())}
    for i, c in enumerate(letters):
        nxt = {}
        left = n - i - 1
        for at, (cost, path) in best.items():
            for k in range(0, LONGEST + 1):
                to = at + k
                if to > m or m - to > left * LONGEST:
                    continue
                p = cost + price.get((c, phones[at:to]), other + 3 * k)
                if to not in nxt or p < nxt[to][0]:
                    nxt[to] = (p, (path, phones[at:to]))
        best = nxt
    if m not in best:
        return None
    cost, path = best[m]
    out = []
    while path:
        path, last = path
        out.append(last)
    return cost / n, out[::-1]


def align(words, start, rounds=6, sample=25000):
    """words: [(letters, tuple of phones)]; start: {letter: phones it often is}. Gives [(price per letter, labels) or None]."""
    price = {}
    for c, usual in start.items():
        price[c, ()] = 3.0
        for p in usual.split():
            price[c, tuple(p.split("+"))] = 1.0
    step = max(1, len(words) // sample)
    for _ in range(rounds):
        counts, totals = Counter(), Counter()
        for letters, phones in words[::step]:
            got = viterbi(letters, phones, price, 9.0)
            if got:
                for c, p in zip(letters, got[1]):
                    counts[c, p] += 1
                    totals[c] += 1
        price = {(c, p): -math.log(n / totals[c]) for (c, p), n in counts.items() if n > 1}
    return [viterbi(letters, phones, price, 9.0) for letters, phones in words]


def write_left(path, words, rows):
    """The words that no cut fits (one wʌn, hasn't), each with its phones as one label. The net cannot learn them, so
    data/exceptions.py takes them from here."""
    kept = {w for w, _ in rows}
    with open(f"{path}.left", "w", encoding="utf8") as f:
        f.writelines(f"{w}\t{''.join(ps)}\n" for w, ps in words if w not in kept)


def write(path, rows):
    """Rows of letters and one label per letter, as training/tag.py reads them."""
    with open(path, "w", encoding="utf8") as f:
        for letters, labels in rows:
            assert len(letters) == len(labels), letters
            f.write(letters + "\t" + " ".join(x or "-" for x in labels) + "\n")
