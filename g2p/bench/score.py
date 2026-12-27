"""Scores a reader on the benchmark: python bench/score.py <language> ... [--lines <file>] [--release]

Without --lines it reads with our packs; with it, the file has another program's reading of each sentence, in the order of
sentences/<language>.txt. Prints totals only: whoever writes rules must not learn which words are wrong. Half of the sentences
are sealed and count only with --release, once per release.
"""
import re, sys, unicodedata, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "py"), str(ROOT / "review")]
from make import same  # noqa: E402
from sheet import sentences  # noqa: E402

NO_STRESS = re.compile("[ˈˌ]")
SYLLABLE = re.compile(r"([˥˦˧˨˩]+ˀ?)(?![˥˦˧˨˩ˀ\s]|$)")


def words(line):
    """The words of a reading, without punctuation. With tones they are syllables: Chinese and Thai are written without
    spaces, and every program joins words its own way."""
    line = "".join(" " if unicodedata.category(c).startswith("P") and c != "‿" else c for c in unicodedata.normalize("NFD", line))
    return SYLLABLE.sub(r"\1 ", line).split()


def wrong(ref, got):
    """For each reference word whether it was missed, by the shortest way from one line to the other; and the extra words."""
    t = [[(i + j, i, j) for j in range(len(got) + 1)] for i in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(got) + 1):
            t[i][j] = min((t[i - 1][j - 1][0] + (ref[i - 1] != got[j - 1]), 1, 1), (t[i - 1][j][0] + 1, 1, 0), (t[i][j - 1][0] + 1, 0, 1))
    i, j, missed, extra = len(ref), len(got), [False] * len(ref), 0
    while i or j:
        a, b = (t[i][j][1:] if i and j else (1, 0) if i else (0, 1))
        if a:
            missed[i - 1] = not b or ref[i - 1] != got[j - 1]
        else:
            extra += 1
        i, j = i - a, j - b
    return missed, extra


def score(pairs, fold):
    """(running words, share of them wrong, share of different words wrong at least once)"""
    n = bad = 0
    kinds = {}
    for ref, got in pairs:
        ref, got = [fold(w) for w in words(ref)], [fold(w) for w in words(got)]
        missed, extra = wrong(ref, got)
        n, bad = n + len(ref), bad + sum(missed) + extra
        for w, m in zip(ref, missed):
            kinds[w] = kinds.get(w, False) or m
    return n, 100 * bad / max(n, 1), 100 * sum(kinds.values()) / max(len(kinds), 1)


def main():
    args = sys.argv[1:]
    release = "--release" in args
    lines = args[args.index("--lines") + 1] if "--lines" in args else None
    for lang in [a for a in args if not a.startswith("--") and a != lines]:
        kept = dict(l.split("\t") for l in (HERE / f"readings/{lang}.tsv").read_text(encoding="utf-8").splitlines())
        rows = sentences(lang)
        if lines:
            read = Path(lines).read_text(encoding="utf-8").split("\n")
        else:
            from tiny_g2p import G2P
            g = G2P(ROOT / "dist/g2p.wasm", ROOT / f"dist/{lang}.pack")
            read = [g.ipa(t) for _, _, t in rows]
        use = [(group, kept[name], got) for (name, group, _), got in zip(rows, read) if name in kept and (release or zlib.crc32(name.encode()) % 2)]
        for group in ["all", *dict.fromkeys(g for g, _, _ in use)]:
            pairs = [(a, b) for g, a, b in use if group in ("all", g)]
            n, exact, kinds = score(pairs, str)
            plain, broad = score(pairs, lambda w: NO_STRESS.sub("", w))[1], score(pairs, same)[1]
            print(f"{lang} {group:9} {n:5} words, {exact:5.2f}% wrong, {kinds:5.2f}% of different words, {plain:5.2f}% without stress, {broad:5.2f}% in broad notation")


if __name__ == "__main__":
    main()
