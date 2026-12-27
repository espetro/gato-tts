"""Collects what the app needs into app/public/data.

uv run --no-project --python 3.13 --with numpy --with wasmtime python app/scripts/assets.py --kitten <dir> [--ca <dir>] [--starts <dir>]

Needs the packs and the engine in g2p/dist. --kitten has kitten_tts_2_pico_<lang>_int4.onnx, voices_<lang>.npz and vocab.json;
--ca has our Catalan voice, model.onnx and voices.npz. --starts has <lang>.tsv files with readings that a speaker corrected
before (written by g2p/bench/take.py --again): the app then opens with a second look at them.
"""
import argparse, hashlib, json, shutil, sys, tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G2P = HERE.parents[2] / "g2p"
sys.path.insert(0, str(G2P / "bench"))
from sheet import HINTS, NAMES, sentences  # noqa: E402

VOICES = dict(es="sofia", ca="female", en="eleanor", pt="juliana", it="francesca", fr="amelie", de="anna")


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--kitten", type=Path, required=True)
    ask.add_argument("--ca", type=Path)
    ask.add_argument("--starts", type=Path)
    a = ask.parse_args()
    out = HERE.parent / "public/data"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy(G2P / "dist/g2p.wasm", out)
    shutil.copy(a.kitten / "vocab.json", out)
    made = []
    for lang, voice in VOICES.items():
        ours = lang == "ca"
        if ours and not a.ca:
            continue
        shutil.copy(a.ca / "model.onnx" if ours else a.kitten / f"kitten_tts_2_pico_{lang}_int4.onnx", out / f"{lang}.onnx")
        style = np.load(a.ca / "voices.npz" if ours else a.kitten / f"voices_{lang}.npz")[voice].astype("<f4")
        (out / f"{lang}.style.bin").write_bytes(style.reshape(-1, 256).tobytes())
        pack = G2P / f"dist/{lang}.pack"
        shutil.copy(pack, out)
        shutil.copy(G2P / f"dist/{lang}.NOTICE", out)
        start = a.starts / f"{lang}.tsv" if a.starts else None
        before = dict(l.split("\t") for l in start.read_text(encoding="utf-8").splitlines()) if start and start.exists() else None
        rows = [dict(id=i, group=g, text=t) for i, g, t in sentences(lang)]
        assert not before or set(before) <= {r["id"] for r in rows}, f"{lang}: the readings are of other sentences"
        (out / f"{lang}.json").write_text(json.dumps(dict(sentences=rows, before=before), ensure_ascii=False), encoding="utf-8")
        meta = tomllib.loads((G2P / f"packs/{lang}/pack.toml").read_text(encoding="utf-8"))
        made.append(dict(id=lang, name=NAMES[lang], dialect=meta["dialect"], pack=hashlib.sha256(pack.read_bytes()).hexdigest()[:12], voice=hashlib.sha256((out / f"{lang}.onnx").read_bytes()).hexdigest()[:12], again=bool(before)))
    (out / "index.json").write_text(json.dumps(dict(languages=made, hints=HINTS), ensure_ascii=False), encoding="utf-8")
    print(", ".join(m["id"] + (" (second look)" if m["again"] else "") for m in made), f"{sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
