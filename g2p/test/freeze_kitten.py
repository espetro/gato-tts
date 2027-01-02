"""Writes packs/<language>-kitten/frozen.tsv: the inputs of packs/<language>/frozen.tsv as the voices were trained on them.

Usage: python g2p/test/freeze_kitten.py <ops/pico/phonemes.py> <language>...
It needs the converters in training/ of the same checkout as phonemes.py. Inputs in known.tsv are left out.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).parent
source, *wanted = sys.argv[1:]
spec = importlib.util.spec_from_file_location("phonemes", source)
phonemes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phonemes)


def rows(name: str) -> list[str]:
    return [x.split("\t")[0] for x in (HERE / name).read_text(encoding="utf-8").rstrip().split("\n")]


known = set(rows("known.tsv"))
for language in wanted:
    inputs = [s for s in rows(f"../packs/{language}/frozen.tsv") if s not in known]
    out = HERE.parent / "packs" / f"{language}-kitten" / "frozen.tsv"
    out.write_text("".join(f"{s}\t{phonemes.LANGS[language](s)}\n" for s in inputs), encoding="utf-8")
    print(language, len(inputs))
