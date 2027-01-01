"""Writes packs/<language>/exceptions.tsv for a pack of rules: the frequent words that our Python converter reads in another
way. Both are our own work; the converter knows more stems, the pack is smaller and runs everywhere.

uv run --no-project --with wasmtime python data/teach.py <language> <converter.py> <function> <text file, .gz too> ... [--least 2] [--skip regex]

Needs dist/g2p.wasm. Only counts of words are taken from the texts.
"""
import argparse, collections, gzip, importlib.util, re, subprocess, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))
import gato_g2p  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("language")
p.add_argument("converter")
p.add_argument("function")
p.add_argument("texts", nargs="+")
p.add_argument("--least", type=int, default=2)
p.add_argument("--skip", default="$^", help="words whose reading in the pack stays")
p.add_argument("--only", default="", help="take the converter's reading for these words alone")
a = p.parse_args()
spec = importlib.util.spec_from_file_location("converter", a.converter)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
teacher = getattr(module, a.function)

count = collections.Counter()
for path in a.texts:
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf8") as f:
        for line in f:
            count.update(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", line).lower()))
table = ROOT / f"packs/{a.language}/exceptions.tsv"
table.unlink(missing_ok=True)
subprocess.run([sys.executable, ROOT / "py/gato_build.py", a.language], check=True, stdout=subprocess.DEVNULL)
g = gato_g2p.G2P(ROOT / "dist/g2p.wasm", ROOT / f"dist/{a.language}.pack")
letters = set(re.search(r"^// letters of the table: (.+)$", (ROOT / f"packs/{a.language}/rules.txt").read_text(encoding="utf8"), re.M)[1])
rows, seen, same = {}, 0, 0
for w, n in count.items():
    if n < a.least or len(w) < 2 or not set(w) <= letters:
        continue
    seen += n
    said = teacher(w)
    if said == g.ipa(w) or re.search(a.skip, w) or not re.search(a.only, w) or not said or " " in said:
        same += n
    else:
        rows[w] = said
table.write_text("".join(f"{w}\t{x}\n" for w, x in sorted(rows.items())), encoding="utf8")
subprocess.run([sys.executable, ROOT / "py/gato_build.py", a.language], check=True, stdout=subprocess.DEVNULL)
pack = (ROOT / f"dist/{a.language}.pack").read_bytes()
print(f"{len(rows)} words in the table; the rules alone read {same / seen:.1%} of the running text the same; {len(gzip.compress(pack))} bytes compressed")
