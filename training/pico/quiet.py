#!/usr/bin/env python3
"""Remove room noise from the pauses of chosen speakers in a prepared set.

    uv run --no-project --with sherpa-onnx --with soxr --with scipy --with numpy \
        python training/pico/quiet.py make SET PATCH MODEL.onnx SPEAKER... [--workers 3]
    uv run --project training/pico python training/pico/quiet.py apply SET PATCH

make  writes PATCH.i16 and PATCH.jsonl and leaves SET alone. MODEL is DPDFNet2 48 kHz.
      Run it again after a stop and it goes on from the last whole clip.
apply puts the patch into SET/audio.i16. It refuses a set the patch was not made from
      and can be run twice. It needs nothing but Python, so it also runs where the set is.

Speech keeps the recording and only the pauses take the denoised copy: a denoiser moves the
speech itself away from the truth more than noise at 35 dB does (docs/data.md).
"""
import argparse
import json
import os
import zlib
from pathlib import Path

SR, BELOW = 24000, 30  # a frame this many dB under the loud speech counts as a pause


def blend(x, y):
    import numpy as np
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    h = SR // 100
    n = len(x) // h
    e = 10 * np.log10((y[: n * h].reshape(n, h) ** 2).mean(1) + 1e-10)
    w = (e > np.percentile(e, 95) - BELOW).astype("float32")
    w = uniform_filter1d(maximum_filter1d(w, 7), 5)  # 30 ms of recording on either side, 50 ms fade
    w = np.interp(np.arange(len(x)), np.arange(n) * h + h / 2, w)
    return x * w + y * (1 - w)


def start(model):
    global D
    import sherpa_onnx as s
    net = s.OfflineSpeechDenoiserDpdfNetModelConfig(model=model)
    D = s.OfflineSpeechDenoiser(s.OfflineSpeechDenoiserConfig(
        model=s.OfflineSpeechDenoiserModelConfig(dpdfnet=net, num_threads=1)))


def clean(job):
    import numpy as np
    import soxr
    path, r = job
    with open(path, "rb") as f:
        f.seek(r["off"] * 2)
        old = f.read(r["n"] * 2)
    x = np.frombuffer(old, "<i2").astype("float32") / 32767
    o = D.run(soxr.resample(x, SR, 48000), 48000)
    y = soxr.resample(np.asarray(o.samples, "float32"), o.sample_rate, SR)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
    new = (np.clip(blend(x, y), -1, 1) * 32767).astype("<i2").tobytes()
    return {"off": r["off"], "n": r["n"], "spk": r["spk"], "old": zlib.crc32(old), "new": zlib.crc32(new)}, new


def finished(a, rows):
    """How many of ROWS an earlier, stopped run already wrote; cuts whatever follows them off."""
    k = size = text = 0
    if os.path.exists(f"{a.patch}.i16") and os.path.exists(f"{a.patch}.jsonl"):
        with open(f"{a.patch}.jsonl", "rb") as fr, open(f"{a.patch}.i16", "rb") as fa, (a.set / "audio.i16").open("rb") as f:
            for r, line in zip(rows, fr):
                try:
                    d = json.loads(line)
                except ValueError:
                    break
                f.seek(r["off"] * 2)
                if [d[x] for x in ("off", "n", "spk")] != [r[x] for x in ("off", "n", "spk")] or not line.endswith(b"\n") \
                        or zlib.crc32(f.read(r["n"] * 2)) != d["old"] or zlib.crc32(fa.read(r["n"] * 2)) != d["new"]:
                    break
                k, size, text = k + 1, size + r["n"] * 2, text + len(line)
    for name, n in ((f"{a.patch}.i16", size), (f"{a.patch}.jsonl", text)):
        with open(name, "ab") as f:
            f.truncate(n)
    return k


def make(a):
    from concurrent.futures import ProcessPoolExecutor
    rows = [r for r in map(json.loads, (a.set / "rows.jsonl").open(encoding="utf-8")) if r["spk"] in a.speakers]
    if {r["spk"] for r in rows} != set(a.speakers):
        raise SystemExit("a speaker is not in the set")
    had = finished(a, rows)
    print("already done", had, flush=True)
    jobs = [(str(a.set / "audio.i16"), r) for r in rows[had:]]
    with ProcessPoolExecutor(a.workers, initializer=start, initargs=(str(a.model),)) as ex, \
            open(f"{a.patch}.i16", "ab") as fa, open(f"{a.patch}.jsonl", "a") as fr:
        for k, (r, new) in enumerate(ex.map(clean, jobs, chunksize=8), had + 1):
            fa.write(new), fr.write(json.dumps(r) + "\n")
            if k % 500 == 0:
                print(k, "/", len(rows), flush=True)
    print("MADE", len(rows), flush=True)


def apply(a):
    rows, done, had = [json.loads(x) for x in open(f"{a.patch}.jsonl")], 0, 0
    if os.path.getsize(f"{a.patch}.i16") != 2 * sum(r["n"] for r in rows):
        raise SystemExit("the patch is incomplete")
    with (a.set / "audio.i16").open("r+b") as f:
        def crc(r):
            f.seek(r["off"] * 2)
            return zlib.crc32(f.read(r["n"] * 2))
        now = [crc(r) for r in rows]
        if any(c not in (r["old"], r["new"]) for c, r in zip(now, rows)):
            raise SystemExit("this patch was made from another set; nothing was changed")
        with open(f"{a.patch}.i16", "rb") as p:
            for c, r in zip(now, rows):
                new = p.read(r["n"] * 2)
                if zlib.crc32(new) != r["new"]:
                    raise SystemExit("the patch is damaged; copy it again and run this once more")
                if c == r["new"]:
                    had += 1
                    continue
                f.seek(r["off"] * 2), f.write(new)
                done += 1
        bad = sum(crc(r) != r["new"] for r in rows)
    print("APPLIED", done, "already there", had, "wrong", bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    m, p = sub.add_parser("make"), sub.add_parser("apply")
    for s in (m, p):
        s.add_argument("set", type=Path)
        s.add_argument("patch", type=Path)
    m.add_argument("model", type=Path)
    m.add_argument("speakers", nargs="+")
    m.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    make(a) if a.do == "make" else apply(a)
