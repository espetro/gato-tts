"""Compare browser-WebWorker audio (f32 dumps from browser_run.mjs) with stock.
usage: compare_browser.py <browser-out-dir> [int4|int8]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audio_distance import compare  # noqa: E402

from ttseval.suite import load_suite  # noqa: E402
from ttseval.synth.base import load_synthesizer  # noqa: E402

d = Path(sys.argv[1])
weights = sys.argv[2] if len(sys.argv) > 2 else "int4"
stock = load_synthesizer(f"kitten:pico:{weights}")
stock.synth("warm", "en")
rows = []
for u in load_suite("en"):
    f = d / f"{u.id}.f32"
    if not f.exists():
        continue
    b = np.frombuffer(f.read_bytes(), "<f4")
    a, a2 = stock.synth(u.text, "en").pcm, stock.synth(u.text, "en").pcm
    rows.append({"id": u.id, "floor": compare(a, a2), "browser_vs_stock": compare(a, b)})
(d / "parity.json").write_text(json.dumps(rows, indent=1))
for m in ("mel_l1", "rel_l2", "corr", "len_diff"):
    fl = [r["floor"][m] for r in rows]; br = [r["browser_vs_stock"][m] for r in rows]
    print(f"| {m} | {np.mean(fl):.4f} / {np.max(fl):.4f} | {np.mean(br):.4f} / {np.max(br):.4f} |")
