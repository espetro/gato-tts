"""Turns the file a speaker saved into reference readings.

python bench/take.py <answers.tsv> [<sheet.html.planted.json>] [--again <readings.tsv>]

Prints how many of our mistakes the speaker found. A mistake they missed is put right, all else is what they left or wrote.
Below three in four nothing is written: such a sheet says little about the other sentences. Also prints words with letters that
the pack never uses, which are typing slips.

A file from phonebench names our mistakes itself, one from an old page needs the list beside that page. With --again the readings
go to a file of their own, whatever was found: phonebench starts a second look from it (app/scripts/assets.py --starts).
"""
import argparse, json, re, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def take(lines, planted):
    """(readings by sentence, mistakes found, mistakes seen) from the lines of an answers file."""
    out, found, seen = {}, 0, 0
    for l in lines:
        name, done, ipa = l.split("\t")[:3]
        if done != "1":
            continue
        words = re.sub("['’]", "ˈ", ipa).split(" ")
        if p := planted.get(name):
            seen += 1
            if words[p["word"]] == p["shown"]:
                words[p["word"]] = p["right"]
            else:
                found += 1
        out[name] = " ".join(w for x in words for w in x.replace("_", " ").split() if any(unicodedata.category(c) in ("Ll", "Lo") for c in w))
    return out, found, seen


def named(lines):
    """Our own mistakes as a phonebench file names them: word number, right, shown."""
    marks = {l.split("\t")[0]: l.split("\t")[3].split(" ") for l in lines if l.count("\t") >= 3 and l.split("\t")[3]}
    return {name: dict(word=int(word), right=right, shown=shown) for name, (word, right, shown) in marks.items()}


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("answers", type=Path)
    ask.add_argument("planted", type=Path, nargs="?")
    ask.add_argument("--again", type=Path)
    a = ask.parse_args()
    head, *lines = a.answers.read_text(encoding="utf-8").strip("\n").split("\n")
    lang, _, note, signs = (head.lstrip("# ").split("\t") + [""] * 3)[:4]
    if not (HERE / f"sentences/{lang}.txt").exists():
        sys.exit(f"no sentences for {lang!r}")
    out, found, seen = take(lines, json.loads(a.planted.read_text(encoding="utf-8")) if a.planted else named(lines))
    print(f"{lang}: {len(out)} sentences checked, {found} of {seen} mistakes found")
    if a.planted:
        page = Path(str(a.planted).removesuffix(".planted.json")).read_text(encoding="utf-8")
        signs = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1])["signs"]
    if odd := sorted({w for r in out.values() for w in r.split() if any(unicodedata.category(c)[0] in "LM" and c not in signs for c in w)}):
        print("words with letters the pack never uses:", *odd)
    if note:
        print("note:", note)
    rows = "".join(f"{k}\t{v}\n" for k, v in sorted(out.items()))
    if a.again:
        if a.planted:  # on an old page an open sentence is one still to be read, in phonebench one that nobody would say
            planted = json.loads(a.planted.read_text(encoding="utf-8"))
            left = ["\t".join([l.split("\t")[0], "1", *l.split("\t")[2:]]) for l in lines if l.split("\t")[1] != "1"]
            rows += "".join(f"{k}\t{v}\n" for k, v in sorted(take(left, planted)[0].items()))
        return a.again.write_text(rows, encoding="utf-8")
    if found < 0.75 * seen or not seen:
        sys.exit("too few found, nothing written")
    (HERE / "readings").mkdir(exist_ok=True)
    (HERE / f"readings/{lang}.tsv").write_text(rows, encoding="utf-8")


if __name__ == "__main__":
    main()
