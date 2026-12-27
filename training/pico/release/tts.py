#!/usr/bin/env python3
"""Speak a sentence with this model. Needs only onnxruntime and numpy.

    uv run --python 3.13 --with onnxruntime --with numpy tts.py "TEXT" out.wav [--voice female|male] [--speed 1.0] [--seed 1]
"""
import argparse
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "g2p"))
import phonemes  # noqa: E402

RATE, FRAME = 24000, 600


class TTS:
    def __init__(self, folder=HERE, threads=2, seed=None):
        if seed is not None:  # the model adds a little noise; a seed makes it repeatable
            ort.set_seed(seed)
        folder, o = Path(folder), ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        self.net = ort.InferenceSession(str(folder / "model.onnx"), o, providers=["CPUExecutionProvider"])
        self.voices = dict(np.load(folder / "voices.npz"))
        self.ipa = phonemes.LANGS[self.info["lang"]]

    def _part(self, text, voice, speed):
        ids = phonemes.tokens(self.ipa(text), self.info["vocab"])
        x, d = self.net.run(None, {"input_ids": np.array([ids], np.int64), "style": self.voices[voice][None].astype(np.float32),
                                   "speed": np.array([speed], np.float32)})
        x = np.clip(x.reshape(-1), -1, 1)
        return x[: len(x) - max(0, int(d.reshape(-1)[-1]) - 1) * FRAME]  # drop the trailing silence

    def speak(self, text, voice="female", speed=1.0):
        """Samples between -1 and 1 at 24 kHz."""
        if re.search(r"\d", text):
            print("warning: digits are skipped, write numbers as words", file=sys.stderr)
        parts = [text] if len(self.ipa(text)) < 350 else [p for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
        long = [p for p in parts if len(self.ipa(p)) > 500]
        if long:
            raise ValueError(f"sentence too long, split it: {long[0][:60]}...")
        return np.concatenate([y for p in parts for y in (self._part(p, voice, speed), np.zeros(3600, np.float32))][:-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--voice", default="female", choices=["female", "male"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    x = TTS(seed=a.seed).speak(a.text, a.voice, a.speed)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    print(f"{a.out}: {len(x) / RATE:.2f} s")


if __name__ == "__main__":
    main()
