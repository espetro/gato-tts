#!/usr/bin/env python3
"""Can a speech recogniser write down what a voice says? Word error rate per sentence.

    uv run --project training/pico python training/pico/score.py LANG TEXTS.jsonl OUT WHAT ...

TEXTS has one {"id", "text"} per line. WHAT is MODEL.onnx:VOICE, WEIGHTS.safetensors:VOICE,
or a folder with ID.wav files: the real recordings, or another system reading the same sentences.
Always score the recordings too. The recogniser also makes mistakes on people, and how many
depends on the language, so a score means nothing without that number beside it.

Writes OUT/NAME/ID.wav (for natural.py and for listening) and OUT/NAME.jsonl, and prints the
mean over sentences and the 95% interval of the difference from the first WHAT.
"""
import json
import re
import sys
import unicodedata
import wave
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import phonemes
import pico

ASR = "large-v3-turbo"


class Pico:
    def __init__(self, lang, voice, weights):
        self.say, w = phonemes.LANGS[lang], Path(weights)
        own = w.with_suffix(".voices.npz")
        table = {**pico.voices(), **(dict(np.load(own)) if own.exists() else {})}
        self.style = table[voice].astype("float32")
        if w.suffix == ".onnx":
            import onnxruntime as ort
            ort.set_seed(1)  # the model adds a little noise; without this no run repeats another
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self.run = self.onnx
            self.net = ort.InferenceSession(str(w), so, providers=["CPUExecutionProvider"])
        else:
            torch.set_num_threads(2)
            self.run, self.net = self.torch, pico.load(w)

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

    def synth(self, text):
        parts = [text] if len(self.say(text)) < 350 else [p for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
        gap = np.zeros(3600, np.float32)
        return np.concatenate([x for p in parts for x in (self.one(p), gap)][:-1])


def normal(text):
    text = re.sub(r"[^\w\s']", " ", unicodedata.normalize("NFC", text).lower())
    return " ".join(text.split())


def read(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: 16-bit mono WAV only"
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768, w.getframerate()


def write(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(pico.SR)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    import jiwer
    from faster_whisper import WhisperModel
    lang, texts, out, *what = sys.argv[1:]
    rows = [json.loads(x) for x in open(texts, encoding="utf-8")]
    asr = WhisperModel(ASR, device="cpu", compute_type="int8", cpu_threads=3, num_workers=2)

    def hear(path, text):
        x, sr = read(path)
        if sr != 16000:
            n = int(len(x) / sr * 16000)
            x = np.interp(np.arange(n) * len(x) / n, np.arange(len(x)), x).astype("float32")
        heard = " ".join(s.text for s in asr.transcribe(x, language=lang, beam_size=5)[0]).strip()
        return heard, jiwer.wer(normal(text), normal(heard))

    first = None
    for spec in what:
        folder = Path(spec)
        if not folder.is_dir():
            weights, voice = spec.rsplit(":", 1)
            system, folder = Pico(lang, voice, weights), Path(out) / f"{Path(weights).stem}-{voice}"
            folder.mkdir(parents=True, exist_ok=True)
            for r in rows:
                torch.manual_seed(zlib.crc32(r["text"].encode()))
                write(folder / f"{r['id']}.wav", system.synth(r["text"]))
        with ThreadPoolExecutor(2) as pool:
            got = list(pool.map(lambda r: hear(folder / f"{r['id']}.wav", r["text"]), rows))
        Path(out).mkdir(parents=True, exist_ok=True)
        with (Path(out) / f"{folder.name}.jsonl").open("w", encoding="utf-8") as f:
            for r, (heard, wer) in zip(rows, got):
                f.write(json.dumps({**r, "heard": heard, "wer": wer}, ensure_ascii=False) + "\n")
        w = np.array([g[1] for g in got])
        line = f"{folder.name}: {100 * w.mean():.1f}% of words wrong, {len(w)} sentences"
        if first is None:
            first = w
        else:
            d = (w - first)[np.random.default_rng(0).integers(0, len(w), (10000, len(w)))].mean(1) * 100
            line += f", {100 * (w - first).mean():+.1f} points (95% {np.quantile(d, .025):+.1f} to {np.quantile(d, .975):+.1f})"
        print(line, flush=True)


if __name__ == "__main__":
    main()
