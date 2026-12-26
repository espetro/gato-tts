#!/usr/bin/env python3
"""Score Pico weights through the project's own evaluator.

    python ops/pico/score.py [--texts LANG=FILE.jsonl] -- matrix --synth pico:LANG:VOICE:WEIGHTS ... (ttseval arguments)

--synth recordings:LANG:DIR scores real speech of the same sentences instead.
WEIGHTS is a fine-tuned .safetensors or an exported .onnx. VOICE is a Kitten
voice, or a trained speaker from the WEIGHTS-side .voices.npz.
"""
import json
import re
import sys
import time
import wave
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import phonemes  # noqa: E402
import pico  # noqa: E402
import torch  # noqa: E402
import ttseval.suite as suite  # noqa: E402
import ttseval.synth.base as base  # noqa: E402


class Pico:
    def __init__(self, lang, voice, weights):
        self.languages, self.say, w = [lang], phonemes.LANGS[lang], Path(weights)
        self.name = f"pico-{lang}-{voice}-{w.stem}{w.suffix.replace('.', '-')}"
        own = w.with_suffix(".voices.npz")
        table = {**pico.voices(), **(dict(np.load(own)) if own.exists() else {})}
        self.style = table[voice].astype("float32")
        if w.suffix == ".onnx":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self.run = self.onnx
            self.net = ort.InferenceSession(str(w), so, providers=["CPUExecutionProvider"])
        else:
            torch.set_num_threads(2)
            self.run, self.net = self.torch, pico.load(w)

    def seed_synthesis(self, seed, key):
        torch.manual_seed(seed + zlib.crc32(key.encode()))

    def torch(self, tok, st):
        w, d, _, _ = pico.synth(self.net, tok, st)
        return w, d

    def onnx(self, tok, st):
        return self.net.run(None, {"input_ids": np.array([tok], np.int64), "style": st[None], "speed": np.ones(1, np.float32)})

    def one(self, text):
        tok = phonemes.tokens(self.say(text), pico.VOCAB)
        st = self.style if self.style.ndim == 1 else self.style[min(len(tok) - 1, 509)]
        w, d = self.run(tok, st)
        w = np.clip(np.asarray(w, np.float32).reshape(-1), -1, 1)
        return w[: len(w) - max(0, int(np.reshape(d, -1)[-1]) - 1) * pico.FRAME]

    def synth(self, text, lang, voice=None):
        t = time.monotonic()
        parts = [text] if len(self.say(text)) < 350 else [p for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
        gap = np.zeros(3600, np.float32)
        pcm = np.concatenate([x for p in parts for x in (self.one(p), gap)][:-1])
        return base.SynthResult(pcm=np.ascontiguousarray(pcm), sample_rate=pico.SR, seconds_total=time.monotonic() - t)


class Recordings:
    """Real speech for the same sentences: DIR/texts.jsonl next to DIR/ID.wav."""

    def __init__(self, lang, folder):
        self.name, self.languages, self.dir = f"recordings-{lang}", [lang], Path(folder)
        self.ids = {r["text"]: r["id"] for r in map(json.loads, (self.dir / "texts.jsonl").open())}

    def seed_synthesis(self, *a):
        pass

    def synth(self, text, lang, voice=None):
        with wave.open(str(self.dir / f"{self.ids[text]}.wav")) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768
            return base.SynthResult(pcm=pcm, sample_rate=w.getframerate(), seconds_total=1.0)


def main():
    k = sys.argv.index("--")
    texts = dict(a.split("=", 1) for a in sys.argv[1:k] if a != "--texts")
    path, load = suite.suite_path, base.load_synthesizer
    suite.suite_path = lambda lang, *a, **kw: Path(texts[lang]) if lang in texts else path(lang, *a, **kw)
    base.load_synthesizer = lambda spec: Pico(*spec.split(":", 3)[1:]) if spec.startswith("pico:") \
        else Recordings(*spec.split(":", 2)[1:]) if spec.startswith("recordings:") else load(spec)
    from ttseval.cli import main as cli
    sys.argv[1:] = sys.argv[k + 1:]
    return cli()


if __name__ == "__main__":
    sys.exit(main())
