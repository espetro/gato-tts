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

The measurements themselves live in eval/ttseval/naturalness.py, because the
harness has to run them on every scored run and two copies of a probe drift.
This file is the ad-hoc folder comparison; the harness is the gate path.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from ttseval.naturalness import (  # noqa: E402
    MOS_DIR as MOS,
    PROBE_NAMES as NAMES,
    MosPredictor,
    prepare,
    prosody_probes,
)

MOS = Path(os.environ.get("MOS_DIR", str(MOS)))
NAMES = tuple(NAMES)


def read(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return prepare(x[:, 0], sr)


def probes(path):
    return prosody_probes(read(path))


def predictor(folder, device):
    mos = MosPredictor(mos_dir=Path(folder), device=device)

    def score(path):
        return mos.score(read(path))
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
