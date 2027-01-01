"""Every pack, with the shipped engine."""

import json
import unicodedata

import pytest
from conftest import ROOT, engine
from gato_build import files, languages, load
from gato_rules import CLITIC, finish, read_word, typed

# Inputs where the pack is known to differ from the Python converter, with the pack's own answer. README.md says why.
KNOWN = dict(line.split("\t") for line in (ROOT / "test/known.tsv").read_text(encoding="utf-8").rstrip().split("\n"))


def raw_letters(rules) -> list[str]:
    seen = dict.fromkeys([*rules.sounds, *(c for x in rules.rules for source, _ in x.pairs for c in source)])
    return [c for c in seen
            if (len(c) == 1 and unicodedata.category(c)[0] == "L" or c in rules.text["signs"]) and c != CLITIC]


def sample(language: str) -> tuple[bool, list[tuple[str, ...]]]:
    """Packs ported from a Python converter have its outputs, the others a list of words."""
    folder = ROOT / "packs" / language
    ported = (folder / "frozen.tsv").exists()
    text = (folder / ("frozen.tsv" if ported else "words.txt")).read_text(encoding="utf-8")
    return ported, [tuple(line.split("\t")) for line in text.rstrip().split("\n")]


@pytest.mark.parametrize("language", [x for x in languages() if sample(x)[0]])
def test_the_engine_gives_the_frozen_output(language: str) -> None:
    g, (_, rows) = engine(language), sample(language)
    assert len(rows) > 1000
    assert [(s, g.ipa(s)) for s, *_ in rows] == [(s, KNOWN.get(s, x)) for s, x in rows]


# Splits and nets are only in the engine: the texts section and test/score.py look after those.
@pytest.mark.parametrize("language", [x for x in languages()
                                      if not any((ROOT / "packs" / x / f).exists() for f in ("net.json", "lexicon.tsv"))])
def test_the_interpreter_and_the_engine_agree(language: str) -> None:
    g, rules = engine(language), load(language)[0]
    raw = set(raw_letters(rules))
    # Words of the exceptions table never reach the rules.
    table = files(language, load(language)[1])["exceptions"] or ""
    listed = {line.split("\t")[0] for line in table.split("\n")}
    words = [*rules.words, *rules.unstressed, *(typed(rules, row[0].lower()) for row in sample(language)[1])]
    words = [w for w in words if w and w not in listed and all(c in raw for c in w)]
    assert len(words) > 800
    assert [w for w in words if finish(rules, read_word(rules, w)) != g.ipa(w)] == []


@pytest.mark.parametrize("language", [x for x in languages() if load(x)[0].texts])
def test_the_texts_of_the_rule_file_read_as_they_say(language: str) -> None:
    g, texts = engine(language), load(language)[0].texts
    assert [(x.word, g.ipa(x.word)) for x in texts] == [(x.word, x.ipa) for x in texts]


@pytest.mark.parametrize("language", languages())
def test_any_text_gives_only_declared_symbols(language: str) -> None:
    g, (rules, meta) = engine(language), load(language)
    allowed = {*str(meta["phones"]), *rules.text["keep"], "ˈ"}
    seed = 1

    def random(n: int) -> int:
        nonlocal seed
        seed = (seed * 48271) % 2147483647
        return seed % n

    pool = [*raw_letters(rules),
            *"aeiouàéíüçñlrsxygtnh'-·.  \n<>&*_[]@/:#0129ˑː°ßİǅŀ’“😀中мαע\u0301\u200d\u0000\ue200\ue210",
            "http://", "www.", "<b>", "|"]
    for _ in range(2000 if (ROOT / "packs" / language / "net.json").exists() else 20000):
        s = "".join(pool[random(len(pool))] for _ in range(random(24)))
        said = g.ipa(s)
        assert set(said) <= allowed, f"{json.dumps(s)} gives {said!r}"
