"""Stock-vs-WASM audio parity on hardtext-en.

For each utterance: stock A, stock A' (a second stock run = the runtime's own
noise floor, since the vocoder source uses RandomNormalLike), and the WASM
runtime B. Writes runtime/parity/out/parity-<weights>.json and prints a table.

usage: run_parity.py [int4|int8] [--voice fp16|fp32] [--max N]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audio_distance import compare  # noqa: E402

from ttseval.suite import load_suite  # noqa: E402
from ttseval.synth.base import load_synthesizer  # noqa: E402


def main() -> None:
    weights = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "int4"
    voice = sys.argv[sys.argv.index("--voice") + 1] if "--voice" in sys.argv else "fp16"
    max_n = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    stock_spec = f"kitten:pico:{weights}" + (":noprepack" if "--noprepack" in sys.argv else "")
    stock = load_synthesizer(stock_spec)
    wasm = load_synthesizer(f"kitten-wasm:{weights}:1:{voice}")
    stock.synth("warmup.", "en")
    wasm.synth("warmup.", "en")
    rows = []
    for utt in load_suite("en")[:max_n]:
        a = stock.synth(utt.text, "en").pcm
        a2 = stock.synth(utt.text, "en").pcm
        b = wasm.synth(utt.text, "en").pcm
        rows.append({
            "id": utt.id,
            "floor": compare(a, a2),
            "wasm_vs_stock": compare(a, b),
            "wasm_vs_stock2": compare(a2, b),
        })
        print(utt.id, f"floor mel={rows[-1]['floor']['mel_l1']:.4f} wasm mel={rows[-1]['wasm_vs_stock']['mel_l1']:.4f}", flush=True)
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    (out / f"parity-{weights}-{voice}.json").write_text(json.dumps(rows, indent=1))

    def agg(key, metric):
        v = [r[key][metric] for r in rows]
        return float(np.mean(v)), float(np.max(v))

    print(f"\n| metric ({weights}, voice {voice}, n={len(rows)}) | stock vs stock (floor) mean/max | wasm vs stock mean/max |\n|---|---|---|")
    for m in ("mel_l1", "rel_l2", "corr", "len_diff"):
        f, w = agg("floor", m), agg("wasm_vs_stock", m)
        print(f"| {m} | {f[0]:.4f} / {f[1]:.4f} | {w[0]:.4f} / {w[1]:.4f} |")


if __name__ == "__main__":
    main()
