"""Writes marks.blood, the tables of src/unicode.rs, from the Unicode data that comes with Python.

uv run --python 3.15 --no-project python unicode.py
"""
import sys
import unicodedata as u
from pathlib import Path

CHARS = [chr(i) for i in range(sys.maxunicode + 1) if not 0xD800 <= i < 0xE000]


def ranges(value):
    """(first, last, value) for each run of characters with one value other than 0."""
    out = []
    for c in CHARS:
        v = value(c)
        if v and out and out[-1][1] == ord(c) - 1 and out[-1][2] == v:
            out[-1][1] = ord(c)
        elif v:
            out.append([ord(c), ord(c), v])
    return out


def lines(rows):
    text = [f"({', '.join(f'{x:#x}' for x in r)})," for r in rows]
    return "\n".join("    " + " ".join(text[i:i + 6]) for i in range(0, len(text), 6))


apart = []
for c in CHARS:
    d = u.decomposition(c)
    if d and not d.startswith("<") and not 0xAC00 <= ord(c) < 0xD7A4:  # Hangul is counted out, not listed
        parts = [int(x, 16) for x in d.split()]
        # The pairs that NFC does not put together again are those that Unicode excludes.
        apart.append((ord(c), parts[0], parts[1] if len(parts) > 1 else 0, int(len(parts) > 1 and u.normalize("NFC", c) == c)))
classes = ranges(u.combining)
marks = [r[:2] for r in ranges(lambda c: u.category(c)[0] == "M")]


def table(name, about, kind, values):
    text = [f"{x:#x}{kind}" for x in values]
    rows = "\n".join("    " + ", ".join(text[i:i + 12]) + "," for i in range(0, len(text), 12))
    return f"\n/// {about}\npub const {name}: [{kind}; {len(text)}] = [\n{rows}\n]\n"


(Path(__file__).parent / "src" / "marks.blood").write_text(
    f"/// Written by unicode.py from the Unicode Character Database {u.unidata_version} (licences/unicode.txt). Do not edit.\nnamespace g2p.marks\n"
    + table("APART", "Three numbers each: a character and the one or two that it is made of.", "u32", [x for r in apart for x in r[:3]])
    + table("TOGETHER", "Three numbers each: two characters and the one that NFC makes of them.", "u32", [x for r in sorted((a, b, c) for c, a, b, one in apart if one) for x in r])
    + table("CLASSES", "Three numbers each: first, last and combining class.", "u32", [x for r in classes for x in r])
    + table("MARKS", "Two numbers each: first and last of a run of combining marks.", "u32", [x for r in marks for x in r]),
    encoding="utf8")
print(u.unidata_version, len(apart), "decompositions,", len(classes), "classes,", len(marks), "runs of marks")
