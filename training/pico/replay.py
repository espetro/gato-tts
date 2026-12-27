#!/usr/bin/env python3
"""Speak sentences with the released Pico so training can rehearse what it already knows.

    uv run --project training/pico python training/pico/replay.py es TEXTS.jsonl OUT [--n 1200]
Same layout as prepare.py plus exact durations ('dur'). Also writes OUT/loudness.json,
the line that maps measured loudness to the scale the network predicts.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import phonemes  # noqa: E402
import pico  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("texts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=1200)
    a = ap.parse_args()
    torch.set_num_threads(3)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in a.texts.open()]
    key = next(k for k in ("text", "transcript", "sentence") if k in rows[0])
    texts = sorted({r[key].strip() for r in rows if 25 < len(r[key]) < 130 and not any(c.isdigit() for c in r[key])})
    random.Random(0).shuffle(texts)
    net, voices, mel = pico.load(lang=a.lang), pico.voices(a.lang), pico.Mel()
    na = nf = 0
    fit = []
    with (a.out / "audio.i16").open("wb") as fa, (a.out / "f0.f16").open("wb") as ff, (a.out / "rows.jsonl").open("w") as fr:
        for i, text in enumerate(texts[: a.n]):
            v = list(voices)[i % len(voices)]
            tok = phonemes.tokens(phonemes.LANGS[a.lang](text), pico.VOCAB)
            w, dur, f0, n = pico.synth(net, tok, voices[v][min(len(tok) - 1, 509)], noise_seed=i)
            m = pico.Mel.loudness(mel(torch.from_numpy(w)))[: len(n)].numpy()
            fit.append(np.stack([m, n[: len(m)]]))
            x = (np.clip(w, -1, 1) * 32767).astype("<i2")
            f = np.where(f0 > 40, f0, 0).astype("<f2")
            fa.write(x.tobytes()), ff.write(f.tobytes())
            fr.write(json.dumps({"off": na, "n": len(x), "f0": nf, "nf": len(f), "spk": v, "text": text, "tok": tok,
                                 "dur": dur.tolist(), "split": "valid" if i % 12 == 0 else "train"}, ensure_ascii=False) + "\n")
            na, nf = na + len(x), nf + len(f)
            if i % 200 == 0:
                print(i, f"{na / pico.SR / 60:.0f} min", flush=True)
    m, n = np.concatenate(fit, 1)
    k, b = np.polyfit(m, n, 1)
    left = float(np.abs(k * m + b - n).mean())
    (a.out / "loudness.json").write_text(json.dumps({"slope": float(k), "offset": float(b), "mean_abs_error": left}))
    print("COMPLETE", f"{na / pico.SR / 3600:.2f} h, loudness slope {k:.3f} offset {b:.3f} error {left:.3f}")


if __name__ == "__main__":
    main()
