"""The engine has its own GRU. It has to give the labels that PyTorch gave with the same stored weights:
training/tag.py writes them to sample.tsv for rows that the net was not trained on."""

import json
import re
import unicodedata

import pytest
from conftest import ROOT, engine, load
from gato_build import files, languages, pack
from gato_build import load as load_pack
from gato_rules import parse_rules


def rows_of(language: str) -> list[list[str]]:
    text = (ROOT / "packs" / language / "sample.tsv").read_text(encoding="utf-8")
    return [line.split("\t") for line in text.rstrip().split("\n")]


@pytest.mark.parametrize("language", [x for x in languages() if (ROOT / "packs" / x / "net.json").exists()])
def test_the_net_of_the_engine_gives_the_labels_of_the_trained_one(language: str) -> None:
    shape, weights = files(language, load_pack(language)[1])["net"]
    # A pack that says the number of each label: one letter and one phone for every label.
    letter = lambda i: chr(0xF000 + i)  # noqa: E731
    phone = lambda i: chr(0x4E00 + i)  # noqa: E731
    labels = shape["labels"]
    # The signs that this net reads inside words, such as the quote marks in Hebrew initials.
    signs = "".join(dict.fromkeys(
        ["'", *(c for c in shape["letters"] if unicodedata.category(c)[0] not in "LM" and not c.isspace())]))
    sounds = "".join(f"{letter(i)} = {phone(i)}\n" for i in range(len(labels)))
    rules = parse_rules(f"[sounds]\n{sounds}[stress]\nnone\n[text]\nsigns = {signs}\n")
    trained = {**shape, "labels": [letter(i) for i in range(len(labels))], "keep": False}
    g = load(pack(rules, net=(trained, weights)))
    # The engine takes a quote mark at an end of a word for a quotation mark.
    rows = [(w, x) for w, x in rows_of(language) if not re.search("^'|'$", w)]
    said = [[" " if c == " " else labels[ord(c) - 0x4E00] for c in g.ipa(w)] for w, _ in rows]
    want = [[" " if w[i] == " " else "" if x == "-" else x for i, x in enumerate(line.split(" "))] for w, line in rows]
    assert len(rows) >= 300
    assert [w for (w, _), a, b in zip(rows, said, want) if json.dumps(a) != json.dumps(b)] == []


def test_ary_a_net_without_stressed_labels_keeps_its_first_letter() -> None:
    # The test above renames the labels, so it can not see what the engine does to give a word one stress.
    g = engine("ary")
    by_hand = {line.split("\t")[0] for line in (ROOT / "packs/ary/exceptions.tsv").read_text(encoding="utf-8").split("\n")}
    rows = [(w, x) for w, x in rows_of("ary") if w not in by_hand]
    assert len(rows) >= 300
    assert [w for w, x in rows if g.ipa(w) != "".join("" if p == "-" else p for p in x.split(" "))] == []
