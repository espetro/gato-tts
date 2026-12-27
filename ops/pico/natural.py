#!/usr/bin/env python3
"""How natural does speech sound? Compare folders of WAV files with real recordings.

    python ops/pico/natural.py [--mos DIR] [--json OUT.jsonl] FOLDER ...

mos      UTMOS22 strong, a listener-score predictor (1 to 5). Trained mostly on English:
         compare systems on the same sentences in one language, never across languages.
pitch    spread of the voiced pitch in semitones; flat reading is low
jumps    voiced pitch steps over 3 semitones within 12.5 ms, per second; glitches
flutter  loudness changes at 12-40 Hz against 2-8 Hz (syllables), dB; stutter and buzz
rough    share of voiced frames whose pulses do not repeat (harmonic-to-noise under 5 dB)
high     energy over 6 kHz against 0.3-3 kHz, dB; hiss, or dullness when far below real speech

DIR holds tarepan/SpeechMOS v1.2.0 under src/ and utmos22_strong.pt (both MIT).
None of these replaces listening.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

MOS = Path(os.environ.get("MOS_DIR", "/Volumes/KeVagiBe/agents/cache/tiny-tts/mos"))
NAMES = ("mos", "pitch", "jumps", "flutter", "rough", "high")


def read(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != 24000:
        import soxr
        x = soxr.resample(x, sr, 24000)
    e = np.sqrt((x[: len(x) // 480 * 480].reshape(-1, 480) ** 2).mean(1))
    on = np.flatnonzero(e > e.max() * 0.03)  # drop silence at both ends
    x = x[on[0] * 480: (on[-1] + 1) * 480]
    return x * 0.07 / (np.sqrt((x ** 2).mean()) + 1e-9)


def probes(path):
    import pyworld
    x = read(path)
    d = x.astype("float64")
    f0, t = pyworld.dio(d, 24000, f0_floor=60, f0_ceil=500, frame_period=12.5)
    f0 = pyworld.stonemask(d, f0, t, 24000)
    v = f0 > 0
    st = 12 * np.log2(np.where(v, f0, 1.0))
    both = v[1:] & v[:-1]
    jumps = (np.abs(np.diff(st))[both] > 3).sum() / (len(x) / 24000)
    rough = []
    for i in np.flatnonzero(v):
        p, c = int(24000 / f0[i]), int(t[i] * 24000)
        a, b = x[max(0, c - p): c], x[c: c + p]
        if len(a) == len(b) == p:
            r = float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-9))
            rough.append(r < 0.76)  # 0.76 = 5 dB harmonic-to-noise
    n = len(x) // 120
    env = np.log(np.sqrt((x[: n * 120].reshape(-1, 120) ** 2).mean(1)) + 3e-3)
    m = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(n))) ** 2
    hz = np.fft.rfftfreq(n, 0.005)
    band = lambda s, f, lo, hi: s[(f >= lo) & (f < hi)].sum() + 1e-12  # noqa: E731
    s, f = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / 24000)
    return {"pitch": float(st[v].std()) if v.any() else 0.0, "jumps": float(jumps),
            "flutter": float(10 * np.log10(band(m, hz, 12, 40) / band(m, hz, 2, 8))),
            "rough": float(np.mean(rough)) if rough else 0.0,
            "high": float(10 * np.log10(band(s, f, 6000, 12000) / band(s, f, 300, 3000)))}


def predictor(folder, device):
    import torch
    sys.path.insert(0, str(next((folder / "src").glob("SpeechMOS-*"))))
    from speechmos.utmos22.strong.model import UTMOS22Strong
    net = UTMOS22Strong()
    net.load_state_dict(torch.load(folder / "utmos22_strong.pt", map_location="cpu", weights_only=True))
    net.eval().to(device)

    @torch.inference_mode()
    def score(path):
        return float(net(torch.from_numpy(read(path))[None].to(device), 24000))
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--mos", type=Path, default=MOS)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    files = [(d, f) for d in a.folders for f in sorted(d.glob("*.wav"))]
    with ProcessPoolExecutor(a.workers) as ex:
        later = ex.map(probes, [f for _, f in files], chunksize=8)
        score = predictor(a.mos, a.device)
        mos = [score(f) for _, f in files]
        rows = [{"folder": d.name, "file": f.name, "mos": m, **p} for (d, f), m, p in zip(files, mos, later)]
    if a.json:
        a.json.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{'folder':28} {'n':>3} " + " ".join(f"{k:>8}" for k in NAMES))
    for d in a.folders:
        r = [x for x in rows if x["folder"] == d.name]
        if r:
            print(f"{d.name:28} {len(r):3} " + " ".join(f"{np.mean([x[k] for x in r]):8.2f}" for k in NAMES))


if __name__ == "__main__":
    main()
