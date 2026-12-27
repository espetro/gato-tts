"""Writes packs/<language>/frozen.tsv from the Python converters, which know nothing of the packs.

Usage, from the repository root: python g2p/test/freeze.py <language> <text file> [folder that holds training/]
Keeps a fixed sample of the words of the text, plus the sentences below, which are our own. For the languages in LINES
it also keeps whole lines, because their words change each other.
"""

import importlib
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
CONVERT = {"es": ("ipa", "spanish_to_ipa"), "ca": ("ipa_ca", "catalan_to_ipa"), "gl": ("ipa_gl", "galician_to_ipa"),
           "eu": ("ipa_eu", "basque_to_ipa"), "pl": ("ipa_pl", "polish_to_ipa")}
LINES = {"gl": 500, "eu": 500, "pl": 500}
SENTENCES = {
    "es": ["¿Qué hora es? ¡Son las 3!", "El tren sale a las 8:45, vía 2.", "Pídele a Íñigo “el whisky” del pingüino — rápidamente.",
           "km, kg y http", "RC44 y H2O (ver www)", "¡CUIDADO! No pasar.", "Guille, ¿y el jersey rojo?"],
    "ca": ["Els amics i els homes van als dies grisos.", "L'home s'ha d'anar-se'n.", "Vol fer-ho i dir-li: dóna'm-la!",
           "El col·legi, paral.lel al COL·LEGI", "TV, DVD i «la caixa» — 25 euros", "els (amics), els, amics", "Ràpidament, qüestió de pot-ser."],
    "gl": ["Un can, un gato e un home.", "Vou facelo; é a miña avó!", "km, kg e DVD — 25 euros", "Quen cho dixo? Ninguén."],
    "eu": ["Ez da hemen, ez naiz ni.", "Ez gara joango; ez zen etorri!", "km, kg eta DVD — 25 euro", "Hemen gaude, zurekin batera?"],
    "pl": ["W domu, z tobą i z matką.", "Zrobiliśmy to; muzyka gra!", "km, kg i DVD — 25 euro", "Sąd grodzki, jak brat zza rzeki?"],
}
WORDS = 3000

language, source, *folder = sys.argv[1:]
sys.path.insert(0, folder[0] if folder else str(ROOT))
module, function = CONVERT[language]
convert = getattr(importlib.import_module(f"training.{module}"), function)
text = Path(source).read_text(encoding="utf-8")
words = sorted(set(re.findall(r"[^\W\d_]+", text)))
# The engine reads three equal letters as one. Roman numerals such as viii are the verbalizer's job.
words = [w for w in words if not re.search(r"(.)\1\1", w.lower())]
sample = sorted(random.Random(1).sample(words, min(WORDS, len(words))))
lines = sorted({x.strip() for x in text.splitlines() if x.strip() and "\t" not in x and not re.search(r"(.)\1\1", x.lower())})
sample += sorted(random.Random(2).sample(lines, min(LINES.get(language, 0), len(lines))))
rows = [f"{s}\t{convert(s)}\n" for s in SENTENCES[language] + sample]
(ROOT / "g2p" / "packs" / language / "frozen.tsv").write_text("".join(rows), encoding="utf-8")
print(language, len(rows))
