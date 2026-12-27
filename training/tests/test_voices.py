"""Cheap checks on the voice code that need no model and no network."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

PICO = Path(__file__).resolve().parents[1] / "pico"
sys.path.insert(0, str(PICO))
import phonemes  # noqa: E402

CARDS = sorted((PICO / "release").glob("*.json"))


@pytest.mark.parametrize("path", CARDS, ids=lambda p: p.stem)
def test_card_is_complete(path):
    card = json.loads(path.read_text(encoding="utf-8"))
    assert card["lang"] == path.stem
    assert "PENDING" not in json.dumps(card)
    assert {"name", "intro", "voices", "scores", "score_note", "limits", "made", "notice"} <= card.keys()
    for text in card["examples"]:
        assert len(phonemes.LANGS[path.stem](text)) >= len(text) // 2


@pytest.mark.parametrize("lang", phonemes.LANGS)
def test_converter_loads_and_reads(lang):
    ipa = phonemes.LANGS[lang]("mama")
    assert "m" in ipa and "a" in ipa.replace("ɑ", "a")


@pytest.mark.parametrize("path", sorted([*PICO.glob("*.py"), *PICO.glob("release/*.py")]), ids=lambda p: p.name)
def test_script_compiles(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_no_large_or_binary_file_is_tracked():
    root = PICO.parents[1]
    files = subprocess.run(["git", "ls-files", "-z", "training", "demo"], cwd=root, capture_output=True, check=True).stdout
    for name in filter(None, files.decode().split("\0")):
        data = (root / name).read_bytes()
        assert len(data) < 500_000 and b"\0" not in data[:4096], name
