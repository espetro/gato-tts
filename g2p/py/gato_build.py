"""Builds dist/<language>.pack from packs/<language>: python3 py/gato_build.py [language ...]

A pack file is the length of its head (u32, little endian), the head as JSON, then tables and weights.
engine/src/engine.blood reads it.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

from gato_numbers import parse_numbers
from gato_rules import CLITIC, GAP, Anchored, PackError, Rule, Rules, finish, mark, parse_rules, read_word, typed

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0", "Unlicense",
           "Unicode-3.0", "ODC-By-1.0", "public-domain"}
# These ask for their text and copyright line in every copy: `text` names the file in licences/.
WITH_TEXT = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unicode-3.0"}


def check_sources(meta: dict) -> None:
    """Refuses a pack whose data we may not ship. The list says what is allowed, so an unknown licence is refused."""
    sources = meta.get("sources")
    if not isinstance(sources, list) or not sources:
        raise PackError("pack.toml lists no [[sources]]")
    for s in sources:
        if not isinstance(s.get("name"), str) or not isinstance(s.get("used_for"), str):
            raise PackError("a source needs a name and used_for")
        name, licence = s["name"], s.get("license")
        if not isinstance(licence, str) or not licence:
            raise PackError(f'source "{name}" has no license')
        if licence not in ALLOWED:
            raise PackError(f'source "{name}": license {licence} is not on the allowed list')
        if licence in WITH_TEXT and not (ROOT / "licences" / str(s.get("text"))).is_file():
            raise PackError(f'source "{name}": {licence} needs text, a file in licences/')


def check_examples(r: Rules) -> None:
    wrong = []
    for e in r.examples:
        got = finish(r, read_word(r, typed(r, e.word))).replace(" ", GAP)
        if got != e.ipa:
            wrong.append(f"line {e.line}: {e.word} should be {e.ipa}, is {got}")
    if wrong:
        raise PackError("\n".join(wrong))


def check_phones(r: Rules, meta: dict) -> None:
    declared = set("".join(str(meta.get("phones", "")).split()))
    used = [p for s in r.sounds.values() for p in [*s.plain, *(s.stressed or []), *(s.in_stressed or [])]]
    used += [p for w in r.words.values() if not w.startswith("@") for p in w]
    # A phone that only decides about its neighbours, such as the silent t of petit, has a last rule that takes it away.
    passing = {f for x in r.after
               if not x.left.slots and not x.right.slots and not x.left.edge and not x.right.edge for f, _ in x.pairs}
    used += [p for x in [*r.after, *r.line] for _, to in x.pairs for p in to]
    extra = [p for p in dict.fromkeys(used) if p not in declared and p not in passing and p not in "°_ "]
    if extra:
        raise PackError(f"phones missing from pack.toml: {' '.join(extra)}")


def _read(language: str, name: str) -> str:
    return (ROOT / "packs" / language / name).read_text(encoding="utf-8")


def load(language: str) -> tuple[Rules, dict]:
    """The rules and data of a pack, with those of the pack it extends."""
    meta = tomllib.loads(_read(language, "pack.toml"))
    if meta.get("language") != language:
        raise PackError(f"pack.toml says language {meta.get('language')}")
    check_sources(meta)
    if "extends" not in meta:
        return parse_rules(_read(language, "rules.txt")), meta
    parent = meta["extends"]
    above = tomllib.loads(_read(parent, "pack.toml"))
    if "extends" in above:
        raise PackError(f"{parent} extends another pack itself; one level only")
    check_sources(above)
    return parse_rules(_read(language, "rules.txt"), _read(parent, "rules.txt")), meta


def notice(language: str, meta: dict) -> str:
    """What has to go along with a built pack: its sources, and the licence texts they ask for."""
    above = tomllib.loads(_read(meta["extends"], "pack.toml"))["sources"] if "extends" in meta else []
    sources = [*meta["sources"], *above]
    lines = dict.fromkeys(
        f"- {s['name']}. Licence: {s['license']}. Used for {s['used_for']}." + (f" {s['credit']}" if s.get("credit") else "")
        for s in sources)
    texts = dict.fromkeys([*(s["text"] for s in sources if s.get("text")), "g2p.wasm.txt", "unicode.txt"])
    blocks = [f"\n{'=' * 20} {t}\n\n{(ROOT / 'licences' / t).read_text(encoding='utf-8').strip()}" for t in texts]
    head = f"The {language} language pack is under Apache-2.0. It was made with:\n"
    return "\n".join([head, *lines, *blocks]) + "\n"


def files(language: str, meta: dict) -> dict:
    """The other files of a pack. A pack that extends another one takes its number rules too.

    numbers: number rules in the notation of CLDR. exceptions: lines "word TAB phones", or "word TAB @spelling".
    lexicon: lines "word TAB price", or "word TAB price TAB spelling". net: what training/tag.py writes.
    """
    def at(name: str, source: str = language) -> Path | None:
        path = ROOT / "packs" / source / name
        return path if path.exists() else None

    def text(path: Path | None) -> str | None:
        return None if path is None else path.read_text(encoding="utf-8")

    shape = text(at("net.json"))
    numbers = at("numbers.txt") or (at("numbers.txt", meta["extends"]) if "extends" in meta else None)
    return {
        "numbers": text(numbers),
        "exceptions": text(at("exceptions.tsv")),
        "lexicon": text(at("lexicon.tsv")),
        "net": None if shape is None else (json.loads(shape), at("net.bin").read_bytes()),
    }


def table(rows) -> bytes:
    """Lines sorted by the bytes of their keys. For UTF-8 that is the order of code points."""
    lines = []
    for k, v in dict(rows).items():
        if re.search(r"[\t\n]", k) or "\n" in v:
            raise PackError(f"a table cannot hold {json.dumps(k)}")
        lines.append((k.encode(), f"{k}\t{v}\n"))
    return "".join(line for _, line in sorted(lines, key=lambda x: x[0])).encode()


def rows_of(tsv: str) -> list[tuple[str, str]]:
    out = []
    for line in filter(None, tsv.split("\n")):
        cut = line.find("\t")
        if cut < 1:
            raise PackError(f"not a table line: {line}")
        out.append((line[:cut], line[cut + 1:]))
    return out


def _digits_first(d: dict) -> dict:
    """The order of keys that packs have always had: whole numbers first, in order, then the rest as they came."""
    return dict(sorted(d.items(), key=lambda x: (0, int(x[0])) if re.fullmatch("0|[1-9][0-9]*", x[0]) else (1, 0)))


def pack(r: Rules, numbers: str | None = None, exceptions: str | None = None, lexicon: str | None = None,
         net: tuple[dict, bytes] | None = None) -> bytes:
    sets: list[list[str]] = []
    known: dict[str, int] = {}

    def set_of(any_: list[str]) -> int:
        key = "\0".join(any_)
        if key not in known:
            known[key] = len(sets)
            sets.append(any_)
        return known[key]

    def side(x: Anchored) -> dict:
        return {"edge": x.edge, "slots": [
            {"set": set_of(s.any), **({"star": True} if s.star else {}), **({"not": True} if s.negated else {})}
            for s in x.slots]}

    def rule(x: Rule) -> dict:
        return {"pairs": x.pairs, "left": side(x.left), "right": side(x.right)}

    bad = [a for a in r.accents if a not in r.vowels]
    if bad:
        raise PackError(f"accent letters without a stressed sound: {' '.join(bad)}")

    words: dict[str, str] = {}
    for w, x in rows_of(exceptions or ""):
        words[w] = "".join(read_word(r, r.letters(x[1:]))) if x.startswith("@") else x
    for w in [*r.words, *r.unstressed, *r.letter_names]:
        words[w] = "".join(read_word(r, w))

    parts: list[bytes] = []

    def part(data: bytes) -> list[int]:
        start = sum(map(len, parts))
        parts.append(data)
        return [start, len(data)]

    rows = None if lexicon is None else rows_of(lexicon)
    if (rows is None) != (r.split_other is None):
        raise PackError("lexicon.tsv and the split section go together")
    if (numbers is None) != (not r.numbers):
        raise PackError("numbers.txt and the numbers section go together")

    shape = net[0] if net else {}
    seen = dict.fromkeys([
        *r.sounds, *(c for x in r.rules for source, _ in x.pairs for c in source), *(c for w, _ in rows or [] for c in w),
        *shape.get("letters", []), *shape.get("marks", [])])
    raw = [c for c in seen
           if (len(c) == 1 and unicodedata.category(c)[0] == "L" or c in r.text["signs"]) and c not in (CLITIC, r.text["silent"])]

    def vowelish(c: str) -> bool:
        """Whether a raw letter is a vowel, or is rewritten to one alone (ê is read as e)."""
        return c in r.vowels or any(source == c and to in r.vowels for x in r.rules for source, to in x.pairs)

    t = r.text
    head = {
        "text": {**t, "letters": raw, "vowels": [c for c in raw if vowelish(c)], "signs": list(t["signs"]),
                 "keep": list(t["keep"]), "join": list(t["join"]), "hosts": list(t["hosts"]), "split": list(t["split"])},
        "rules": [rule(x) for x in r.rules], "after": [rule(x) for x in r.after],
        **({"line": [rule(x) for x in r.line]} if r.line else {}), "sets": sets,
        "sounds": _digits_first({c: {"plain": "".join(s.plain),
                       **({"stressed": "".join(mark(s.stressed))} if s.stressed is not None else {}),
                       **({"in_stressed": "".join(s.in_stressed)} if s.in_stressed is not None else {})}
                   for c, s in r.sounds.items()}),
        "stress": {"accents": r.accents, "endings": r.stress, "fallback": r.fallback, "avoid": list(r.avoid)},
        "links": [{"word": x.word, "last": x.last, "next": x.next, "to": "".join(x.to), "next_to": x.next_to}
                  for x in sorted(r.links, key=lambda x: x.word is None)],  # those of one word come first
        "names": _digits_first({c: "".join(read_word(r, name)) for c, name in r.letter_names.items()}),
        "spelled_without": list(r.spelled_if_without),
        "words": part(table(words.items())),
        "split": None if rows is None else {
            "at": part(table((w, r.letters(x)) for w, x in rows)), "longest": max(len(w) for w, _ in rows),
            "other": r.split_other},
        "net": [{**shape, "labels": [r.letters(x) for x in shape["labels"]]}, part(net[1])] if net else None,
        "numbers": None if numbers is None else parse_numbers(r, numbers),
    }
    text = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode()
    return b"".join([len(text).to_bytes(4, "little"), text, *parts])


def build(language: str) -> bytes:
    r, meta = load(language)
    check_phones(r, meta)
    check_examples(r)
    return pack(r, **files(language, meta))


def languages() -> list[str]:
    return sorted(p.name for p in (ROOT / "packs").iterdir())


def main(chosen: list[str]) -> None:
    (ROOT / "dist").mkdir(exist_ok=True)
    for language in chosen or languages():
        data = build(language)
        (ROOT / "dist" / f"{language}.pack").write_bytes(data)
        (ROOT / "dist" / f"{language}.NOTICE").write_text(notice(language, load(language)[1]), encoding="utf-8")
        print(language, len(data), "bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
