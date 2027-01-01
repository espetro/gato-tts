"""Writes packs/<language>/exceptions.tsv for a pack with a net: our own words, and the frequent words of the training
table that the net gets wrong, most frequent first. The words that the table left out (<rows.tsv>.left) count as wrong too.

python3 data/exceptions.py <language> <rows.tsv> <word TAB count, ...> [--most 12000]
"""
import argparse, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOWEL = re.compile("[aeiouyæœøɐɑɒɔəɛɜɪʊʌʏ]")


def own(path):
    """"word ipa word ipa ..." with the stress sign moved to stand before the vowel."""
    out = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("//"):
            continue
        flat = line.split()
        assert len(flat) % 2 == 0, line[:60]
        for w, ipa in zip(flat[::2], flat[1::2]):
            out[w] = re.sub("([ˈˌ])([^aeiouyæœøɐɑɒɔəɛɜɪʊʌʏ]+)", r"\2\1", ipa.replace("\u032f", ""))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("language")
    p.add_argument("rows")
    p.add_argument("words", nargs="+")
    p.add_argument("--most", type=int, default=12000)
    a = p.parse_args()
    pack = ROOT / "packs" / a.language
    rows = own(ROOT / "data" / f"{a.language}_own.txt")
    names = dict(re.findall(r"^\{(\w+)\} = (\S+)$", (pack / "rules.txt").read_text(encoding="utf8"), re.M))
    table = {}
    left = Path(a.rows + ".left")
    for line in [*(left.open(encoding="utf8") if left.exists() else ()), *open(a.rows, encoding="utf8")]:
        w, labels = line.rstrip("\n").split("\t")
        said = re.sub(r"\{(\w+)\}", lambda m: names[m[1]], "".join(l for l in labels.split(" ") if l != "-"))
        if "ˌ" in said and "ˈ" not in said:
            continue  # the source forgot the main stress: the net knows better
        table[w] = said.replace("ˈ", "ˌ", said.count("ˈ") - 1) if said.count("ˈ") > 1 else said
    count = {}
    for path in a.words:
        for line in open(path, encoding="utf8"):
            w, n = line.rstrip("\n").split("\t")[:2]
            count[w] = count.get(w, 0) + int(n)
    (pack / "exceptions.tsv").write_text("".join(f"{w}\t{x}\n" for w, x in rows.items()), encoding="utf8")
    ask = [w for w in sorted(count, key=lambda w: -count[w]) if w in table and w not in rows]
    said = subprocess.run(["uv", "run", "--no-project", "--with", "wasmtime", ROOT / "test" / "say.py", a.language], input="\n".join(ask), capture_output=True, text=True, check=True).stdout.split("\n")
    wrong = [w for w, x in zip(ask, said) if x != table[w]]
    rows.update((w, table[w]) for w in wrong[: a.most])
    (pack / "exceptions.tsv").write_text("".join(f"{w}\t{x}\n" for w, x in sorted(rows.items())), encoding="utf8")
    print(f"{len(ask)} frequent words in the table, {len(wrong)} read wrong by the net, {len(rows)} exceptions")


main()
