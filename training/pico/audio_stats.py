#!/usr/bin/env python3
"""Measure every clip of a cv_fetch pack: duration, trim points, noise, bandwidth.

    uv run --project training/pico python training/pico/audio_stats.py OUT_DIR [--workers 5]
Writes OUT_DIR/stats.jsonl (one row per index row) and prints a table per speaker.
"""
import argparse
import io
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

WIN = 0.02


def measure(job):
    path, rows = job
    out = []
    with open(path, "rb") as f:
        for i, off, n in rows:
            f.seek(off)
            try:
                x, sr = sf.read(io.BytesIO(f.read(n)), dtype="float32", always_2d=True)
            except Exception as e:  # a broken clip is dropped, not fatal
                out.append({"i": i, "error": str(e)[:80]})
                continue
            x = x[:, 0]
            h = int(sr * WIN)
            if len(x) < h * 20:
                out.append({"i": i, "error": "short"})
                continue
            fr = x[: len(x) // h * h].reshape(-1, h)
            db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
            top, floor = np.percentile(db, 95), np.percentile(db, 5)
            on = np.flatnonzero(db > max(top - 35, floor + 6))
            a, b = (int(on[0]), int(on[-1]) + 1) if len(on) else (0, len(db))
            sp = (np.abs(np.fft.rfft(fr[a:b] * np.hanning(h), axis=1)) ** 2)[db[a:b] > top - 20].mean(0)
            hz = np.fft.rfftfreq(h, 1 / sr)
            ref = 10 * np.log10(sp[(hz > 300) & (hz < 3000)].mean() + 1e-12)
            hi = 10 * np.log10(sp + 1e-12) > ref - 50
            out.append({"i": i, "sr": sr, "dur": round(len(x) / sr, 2), "t0": round(a * WIN, 2), "t1": round(b * WIN, 2),
                        "top": round(float(top), 1), "snr": round(float(top - floor), 1),
                        "bw": int(hz[np.flatnonzero(hi)[-1]]) if hi.any() else 0,
                        "clip": round(float((np.abs(x) > 0.985).mean()), 5)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    idx = [json.loads(x) for x in (a.out / "index.jsonl").open()]
    jobs = [(i, r["off"], r["len"]) for i, r in enumerate(idx)]
    parts = [(str(a.out / "clips.bin"), jobs[k:k + 200]) for k in range(0, len(jobs), 200)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for p in ex.map(measure, parts) for r in p]
    with (a.out / "stats.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in res)
    by = defaultdict(list)
    for r in res:
        if "error" not in r:
            by[idx[r["i"]]["spk"]].append(r)
    print("clips", len(res), "failed", sum("error" in r for r in res))
    for s, v in sorted(by.items()):
        m = lambda k: float(np.median([r[k] for r in v]))  # noqa: E731
        print(f"{s} n={len(v)} hours={sum(r['t1'] - r['t0'] for r in v) / 3600:.1f} snr={m('snr'):.0f} "
              f"bw={m('bw'):.0f} level={m('top'):.0f} clipped={np.mean([r['clip'] > 1e-4 for r in v]):.2f}")


if __name__ == "__main__":
    main()
