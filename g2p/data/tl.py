"""Writes packs/tl/exceptions.tsv: the stress and the last glottal stop of Filipino words, from a printed book that marks them.

python3 data/tl.py <Noli Me Tangere, Tagalog, Gutenberg 20228, as text>

The book (1909, public domain) puts accents on words, but not each time. Its Spanish spelling is changed to the modern one.
A word gets the accents that most of its accented prints have, if enough of its prints have them. Only words that the rules
read differently are kept.
"""
import re, subprocess, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V = "aeiou"
FINAL = {"\u0300": "grave", "\u0301": "acute", "\u0302": "circumflex"}


def modern(w):
    w = re.sub("qu(?=[ei])", "k", w)
    w = re.sub("gu(?=[ei])", "g", w)
    return re.sub("c(?![eih])", "k", w)


def split(word):
    """Letters without accents, and {place: accent}."""
    letters, marks = [], {}
    for c in unicodedata.normalize("NFD", word):
        if c in FINAL:
            marks[len(letters) - 1] = c
        else:
            letters.append(c)
    return "".join(letters), marks


def kind(letters, marks):
    """How the word ends in this print: "last", "last ʔ", "ʔ" (stress on the one before), "before", or None without accents."""
    vowels = [i for i, c in enumerate(letters) if c in V]
    if not marks or len(vowels) < 2:
        return None
    last, before = marks.get(vowels[-1]), marks.get(vowels[-2])
    open_end = letters[-1] in V
    if open_end and last == "\u0302":
        return "last ʔ"
    if open_end and last == "\u0300":
        return "ʔ"
    if last == "\u0301":
        return "last"
    if before == "\u0301" and not last:
        return "before"
    return None


def written(letters, how):
    """The word with the accents that the rules of the pack understand."""
    vowels = [i for i, c in enumerate(letters) if c in V]
    at, sign = {"last": (vowels[-1], "\u0301"), "last ʔ": (vowels[-1], "\u0302"), "ʔ": (vowels[-1], "\u0300"), "before": (vowels[-2], "\u0301")}[how]
    return unicodedata.normalize("NFC", letters[: at + 1] + sign + letters[at + 1 :])


def say(words):
    run = subprocess.run(["uv", "run", "--no-project", "--with", "wasmtime", ROOT / "test" / "say.py", "tl"], input="\n".join(words), capture_output=True, text=True, check=True)
    return run.stdout.split("\n")[: len(words)]


def main():
    text = open(sys.argv[1], encoding="utf8").read()
    text = text[text.index("*** START OF") : text.index("*** END OF")].lower().replace("n~g", "ng").replace("m~ga", "mga").replace("g~", "g")
    prints, all_prints = defaultdict(Counter), Counter()
    # A word before 't or 'y has lost its last sound.
    for w in re.findall(r"(?<![^\W\d_])[^\W\d_]+(?![\w'’~])", unicodedata.normalize("NFC", text)):
        letters, marks = split(w)
        if not marks:
            letters = modern(letters)
        else:
            # Change the spelling around the accents: the accents keep their vowels.
            places = [sum(c in V for c in letters[:i]) for i in marks]
            new = modern(letters)
            dropped = [i for i, c in enumerate(letters) if c == "u" and letters[i - 1 : i] in ("q", "g") and letters[i + 1 : i + 2] in ("e", "i")]
            vowels = [i for i, c in enumerate(new) if c in V]
            shift = [sum(d < i for d in dropped) for i in marks]
            marks = {vowels[p - s]: m for p, s, m in zip(places, shift, marks.values()) if p - s < len(vowels)}
            letters = new
        if not re.fullmatch("[a-zñ]+", letters):
            continue
        all_prints[letters] += 1
        if k := kind(letters, marks):
            prints[letters][k] += 1
    chosen = {}
    for w, n in all_prints.items():
        vowels = sum(c in V for c in w)
        if vowels < 2 or n < 2:
            continue
        accented = sum(prints[w].values())
        if accented >= 2 and accented >= n * 0.15:
            how, m = prints[w].most_common(1)[0]
            if m >= accented * 0.7:
                chosen[w] = how
        elif n >= 8 and accented <= n * 0.05:
            chosen[w] = "before"  # the usual stress, which careful print leaves unmarked
    # The linker -ng after a vowel leaves the stress where it is, and takes the glottal stop away.
    for w, how in list(chosen.items()):
        if w[-1] in V:
            chosen.setdefault(w + "ng", {"last ʔ": "last", "ʔ": "before"}.get(how, how))
    (ROOT / "packs" / "tl" / "exceptions.tsv").unlink(missing_ok=True)
    subprocess.run([sys.executable, ROOT / "py" / "gato_build.py", "tl"], check=True, stdout=subprocess.DEVNULL)
    ours = set(re.findall(r"^(\w+) = ", (ROOT / "packs" / "tl" / "rules.txt").read_text(encoding="utf8"), re.M))
    words = sorted(set(chosen) - ours)
    plain, right = say(words), say([written(w, chosen[w]) for w in words])
    rows = [(w, r) for w, p, r in zip(words, plain, right) if p != r]
    (ROOT / "packs" / "tl" / "exceptions.tsv").write_text("".join(f"{w}\t{r}\n" for w, r in rows), encoding="utf8")
    print(len(all_prints), "words in the book,", len(chosen), "with a known stress,", len(rows), "not as the rules read them:", Counter(chosen[w] for w, _ in rows))


main()
