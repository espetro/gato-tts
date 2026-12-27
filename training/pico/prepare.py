#!/usr/bin/env python3
"""Turn a cv_fetch pack into a training set for training/pico.

    uv run --project training/pico python training/pico/prepare.py LANG CV_DIR OUT [--per-speaker 1500] [--workers 5]

OUT/audio.i16  mono 24 kHz int16, clips back to back, each at one speech level
OUT/f0.f16     pitch in Hz every 300 samples, 0 where unvoiced (WORLD harvest)
OUT/rows.jsonl off/n (samples), f0/nf (frames), spk, text, ipa, tok, split
Run it again with the same options to continue after an interruption.
"""
import argparse
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import phonemes  # noqa: E402

SR, HOP, MARGIN = 24000, 300, 0.3


def extract(job):
    import pyworld
    import soundfile as sf
    import soxr
    path, rows = job
    out = []
    with open(path, "rb") as f:
        for r in rows:
            f.seek(r["off"])
            x, sr = sf.read(io.BytesIO(f.read(r["len"])), dtype="float32", always_2d=True)
            x = x[int(max(0, r["t0"] - MARGIN) * sr): int((r["t1"] + MARGIN) * sr), 0]
            x = soxr.resample(x - x.mean(), sr, SR)
            fr = x[: len(x) // 480 * 480].reshape(-1, 480)
            e = (fr ** 2).mean(1)
            x = x * min(0.1 / np.sqrt(e[e > np.percentile(e, 95) * 1e-3].mean() + 1e-9), 0.95 / np.abs(x).max())
            x = x[: len(x) // 600 * 600]
            f0, _ = pyworld.harvest(x.astype("float64"), SR, f0_floor=60, f0_ceil=500, frame_period=12.5)
            out.append((r, (x * 32767).astype("<i2"), f0[: len(x) // HOP].astype("<f2")))
    return out


def resume(out, rows):
    """Cut the three files back to the last whole group of 50 clips. -> groups done, samples, pitch frames"""
    f = out / "rows.jsonl"
    if not f.exists():
        return 0, 0, 0
    done = []
    for line in f.read_text(encoding="utf-8").split("\n")[:-1]:  # the last piece is empty or half a line
        done.append(json.loads(line))
    have = [(out / n).stat().st_size // 2 for n in ("audio.i16", "f0.f16")]
    while done and (done[-1]["off"] + done[-1]["n"] > have[0] or done[-1]["f0"] + done[-1]["nf"] > have[1]):
        done.pop()
    done = done[: len(done) // 50 * 50]
    if [(r["spk"], r["text"]) for r in done] != [(r["spk"], r["text"]) for r in rows[: len(done)]]:
        raise SystemExit(f"{out} was made from other clips or options; use another folder")
    na, nf = (done[-1]["off"] + done[-1]["n"], done[-1]["f0"] + done[-1]["nf"]) if done else (0, 0)
    os.truncate(out / "audio.i16", na * 2), os.truncate(out / "f0.f16", nf * 2)
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    return len(done) // 50, na, nf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=sorted(phonemes.LANGS))
    ap.add_argument("cv", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="JSONL with held-out 'text' values, whoever reads them")
    ap.add_argument("--per-speaker", type=int, default=1500)
    ap.add_argument("--min-snr", type=float, default=35, help="loud speech over the noise floor, dB")
    ap.add_argument("--valid", type=int, default=200)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vocab, why, by = json.loads(a.vocab.read_text()), Counter(), defaultdict(list)
    norm = lambda t: " ".join(re.findall(r"\w+", t.lower()))  # noqa: E731
    held = {norm(json.loads(x)["text"]) for x in a.exclude.open()} if a.exclude else set()
    idx = [json.loads(x) for x in (a.cv / "index.jsonl").open()]
    for line in (a.cv / "stats.jsonl").open():
        s = json.loads(line)
        if "error" in s:
            why["broken"] += 1
            continue
        r = {**idx[s["i"]], **s}
        sec = r["t1"] - r["t0"]
        ipa = phonemes.LANGS[a.lang](r["text"])
        n = len(phonemes.tokens(ipa, vocab))
        if re.search(r"\d", r["text"]) or phonemes.unknown(ipa, vocab):
            why["digits or unknown symbols"] += 1
        elif norm(r["text"]) in held:
            why["held out"] += 1
        elif not 1.2 <= sec <= 10:
            why["length"] += 1
        elif r["snr"] < a.min_snr or r["clip"] > 1e-3:
            why["noise"] += 1
        elif not 6 <= n / sec <= 32:  # text and audio cannot match
            why["speaking rate"] += 1
        else:
            r["ipa"], r["tok"] = ipa, phonemes.tokens(ipa, vocab)
            by[r["spk"]].append(r)
    rng, rows = random.Random(0), []
    for v in by.values():
        rng.shuffle(v)
        rows += v[: a.per_speaker]
    rng.shuffle(rows)
    valid = {r["text"] for r in rows[: a.valid]}
    print("kept", len(rows), "dropped", dict(why), {k: min(len(v), a.per_speaker) for k, v in sorted(by.items())}, flush=True)
    parts = [(str(a.cv / "clips.bin"), rows[k:k + 50]) for k in range(0, len(rows), 50)]
    start, na, nf = resume(a.out, rows)
    print("starting at group", start, flush=True)
    with (a.out / "audio.i16").open("ab") as fa, (a.out / "f0.f16").open("ab") as ff, \
            (a.out / "rows.jsonl").open("a", encoding="utf-8") as fr, ProcessPoolExecutor(a.workers) as ex:
        for k, part in enumerate(ex.map(extract, parts[start:]), start):
            for r, x, f0 in part:
                fa.write(x.tobytes()), ff.write(f0.tobytes())
                fr.write(json.dumps({"off": na, "n": len(x), "f0": nf, "nf": len(f0), "spk": r["spk"], "text": r["text"],
                                     "ipa": r["ipa"], "tok": r["tok"], "split": "valid" if r["text"] in valid else "train"},
                                    ensure_ascii=False) + "\n")
                na, nf = na + len(x), nf + len(f0)
            if k % 40 == 0:
                print(k, "/", len(parts), f"{na / SR / 3600:.1f} h", flush=True)
    print("COMPLETE", len(rows), f"{na / SR / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
