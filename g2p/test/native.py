"""The native library has to read every pack like dist/g2p.wasm: python test/native.py dist/libg2p.dylib (or .so)."""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "py"))
from gato_g2p import G2P  # noqa: E402

packs = sorted((ROOT / "dist").glob("*.pack"))
assert len(packs) == len(list((ROOT / "packs").glob("*/pack.toml"))), "build all packs first: python3 py/gato_build.py"
for pack in packs:
    native, wasm = G2P(sys.argv[1], pack), G2P(ROOT / "dist" / "g2p.wasm", pack)
    folder = ROOT / "packs" / pack.stem
    words = folder / "words.txt" if (folder / "words.txt").exists() else folder / "frozen.tsv"
    lines = [x.split("\t")[0] for x in words.read_text(encoding="utf-8").splitlines()]
    texts = [*lines[:: max(1, len(lines) // 500)], *(ROOT / "bench" / "sentences" / f"{pack.stem}.txt").read_text(encoding="utf-8").splitlines(),
             "", "a" * 5000, "12.345,67 € 🙂"]
    for t in texts:
        a, b = native.ipa(t), wasm.ipa(t)
        assert a == b, f"{pack.stem}: {t!r} is {a!r}, in WASM {b!r}"
    print(pack.stem, len(texts), "texts alike")
bad = ROOT / "py" / "gato_g2p.py"
for engine in (sys.argv[1], ROOT / "dist" / "g2p.wasm"):
    try:
        G2P(engine, bad)
    except ValueError as e:
        assert len(str(e)) > len("pack refused: "), "a reason"
    else:
        raise AssertionError("took a file that is no pack")
