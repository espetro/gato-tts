#!/usr/bin/env python3
"""Mix Kitten's own sound back into a fine-tuned model, then export it.

    uv run --project training/pico python training/pico/blend.py WEIGHTS.safetensors OUT.onnx [--share 0.7] [--base es]

Fine-tuning blurs the decoder, the part that makes the sound. It started as Kitten's,
so averaging the two keeps the new pronunciation and loses the blur: --share is
Kitten's part of the average. A voice has two halves, 128 numbers for how it sounds
and 128 for rhythm and pitch. The shipped voices take the sound from Kitten's
speakers of --base and the rhythm from the average of our own.
See docs/training.md.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import export  # noqa: E402
import numpy as np  # noqa: E402
import pico  # noqa: E402
from safetensors.numpy import load_file, save_file  # noqa: E402

SOUND = 128


def decoder(own, kitten, share):
    if own.keys() != kitten.keys():
        raise SystemExit("the two models do not have the same tensors")
    return {k: (share * kitten[k].astype(np.float32) + (1 - share) * v.astype(np.float32)).astype(v.dtype)
            if k.startswith("decoder.") else v for k, v in own.items()}


def voices(own, kitten):
    """own: speaker -> style, names end in f or m. kitten: its two women first, then its two men."""
    names, out = list(kitten), {}
    for s, pair in (("f", names[:2]), ("m", names[2:])):
        rhythm = np.mean([v for k, v in own.items() if k.endswith(s) and not k.startswith("mix")], 0)
        sound = np.mean([kitten[k].mean(0) for k in pair], 0)
        out[f"mix{s}"] = np.concatenate([sound[:SOUND], rhythm[SOUND:]]).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--share", type=float, default=0.7, help="Kitten's part of the decoder, 0 to 1")
    ap.add_argument("--base", choices=("es", "ru", "de"), default="es", help="released language the model started from")
    a = ap.parse_args()
    kitten = load_file(str(pico.KITTEN / f"pico/kitten_tts_2_pico_{a.base}.safetensors"))
    with tempfile.TemporaryDirectory(dir=a.out.parent) as t:
        w = Path(t) / "mixed.safetensors"
        save_file(decoder(load_file(str(a.weights)), kitten, a.share), str(w))
        print(export.export(w, a.out))
    np.savez(a.out.with_suffix(".voices.npz"), **voices(dict(np.load(a.weights.with_suffix(".voices.npz"))), pico.voices(a.base)))


if __name__ == "__main__":
    main()
