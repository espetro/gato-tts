#!/usr/bin/env python3
"""Turn a cv_fetch pack into a training set for ops/pico.

    python ops/pico/prepare.py LANG CV_DIR OUT [--per-speaker 1500] [--workers 5]

OUT/audio.i16  mono 24 kHz int16, clips back to back, each at one speech level
OUT/f0.f16     pitch in Hz every 300 samples, 0 where unvoiced (WORLD harvest)
OUT/rows.jsonl off/n (samples), f0/nf (frames), spk, text, ipa, tok, split
OUT/energy.f16, OUT/voiced.f16, OUT/tilt.f16, OUT/f0b.f16
                the extra per-frame tracks, fp16, at the same 300-sample hop as
                f0. f0b.f16 is the second pitch extractor, from Praat. These are
                format v2. A pack without them is format v1 and still loads.
OUT/pauses.jsonl  one record per pause: spk, text, start, end (samples
                inside the row). Also format v2.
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
import features  # noqa: E402
import phonemes  # noqa: E402
import packfmt  # noqa: E402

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
            f0 = f0[: len(x) // HOP]
            # The three measured tracks, at the same hop as the pitch track.
            energy = features.frame_energy_db(x, HOP)
            voiced = features.frame_voiced(x, f0, HOP)
            tilt = features.frame_tilt(x, HOP, SR)
            # The second pitch extractor. Praat is optional: a pack built
            # without it gets a track of zeros rather than no track, so the
            # row's frame count stays consistent across all four tracks.
            try:
                f0b = features.praat_pitch(x, SR, HOP)[: len(f0)]
                f0b = np.pad(f0b, (0, len(f0) - len(f0b)))
            except ImportError:
                f0b = np.zeros(len(f0), np.float32)
            # Silence and pause boundaries, measured once, here.
            pauses = packfmt.pause_boundaries(energy, voiced, HOP)
            out.append((r, (x * 32767).astype("<i2"), f0.astype("<f2"),
                        energy.astype("<f2"), voiced.astype("<f2"), tilt.astype("<f2"),
                        f0b.astype("<f2"), pauses))
    return out


def resume(out, rows):
    """Cut the files back to the last whole group of 50 clips.

    -> groups done, samples, pitch frames, feature frames

    A pack that already has the extra files is resumed on all of them. A pack
    that does not, which is every pack written before format v2, is resumed on
    the original three, and the extra tracks are written for the rows that are
    added, so an interrupted v2 build does not lose its extra tracks.
    """
    f = out / "rows.jsonl"
    if not f.exists():
        return 0, 0, 0, 0
    done = []
    for line in f.read_text(encoding="utf-8").split("\n")[:-1]:  # the last piece is empty or half a line
        done.append(json.loads(line))

    def ends(r):
        # How many samples each track must contain for this row to be whole.
        # A row that names a feature file but has no offset for it is an
        # interrupted row, not a valid one, and is treated as needing the
        # whole file, so it is cut rather than kept.
        out = {"audio.i16": r["off"] + r["n"], "f0.f16": r["f0"] + r["nf"]}
        for name in packfmt.FEATURE_FILES.values():
            if name in r:
                entry = r[name]
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise SystemExit(f"row {r.get('spk')!r} has a malformed {name} offset")
                out[name] = int(entry[0]) + int(entry[1])
        return out

    # Every file the pack actually has, and how far it goes. A pack that only
    # has rows.jsonl has no rows to keep, so there is nothing to stat.
    names = [n for n in ["audio.i16", "f0.f16"] + list(packfmt.FEATURE_FILES.values()) if (out / n).exists()]
    if not done:
        f.write_text("", encoding="utf-8")
        for n in names:
            os.truncate(out / n, 0)
        return 0, 0, 0, 0
    # Every row is checked, not just the last one: a malformed offset anywhere
    # is an interrupted write and must be named, not read past.
    needed_by_row = [ends(r) for r in done]
    have = {n: (out / n).stat().st_size // 2 for n in names}
    # A row is whole only when every file the pack has can satisfy it.
    while done:
        needed = needed_by_row.pop()
        if all(needed.get(n, 0) <= have[n] for n in names):
            break
        done.pop()
    done = done[: len(done) // 50 * 50]
    if [(r["spk"], r["text"]) for r in done] != [(r["spk"], r["text"]) for r in rows[: len(done)]]:
        raise SystemExit(f"{out} was made from other clips or options; use another folder")
    for n in names:
        end = ends(done[-1])[n] if done else 0
        os.truncate(out / n, end * 2)
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    # The pause records are keyed by the row's offsets, so cutting the pack
    # back is a filter on that key. The end of the last kept row is the limit:
    # a row whose own end sits at or past that limit is not a kept row.
    pf = out / packfmt.PAUSE_FILE
    if pf.exists():
        limit = done[-1]["off"] + done[-1]["n"] if done else 0
        kept = []
        for p in pf.read_text(encoding="utf-8").splitlines():
            if not p.strip():
                continue
            rec = json.loads(p)
            if rec.get("off", 0) + rec.get("n", 0) <= limit:
                kept.append(p)
        pf.write_text("".join(p + "\n" for p in kept), encoding="utf-8")
    na = done[-1]["off"] + done[-1]["n"] if done else 0
    nf = done[-1]["f0"] + done[-1]["nf"] if done else 0
    extra = done[-1][packfmt.FEATURE_FILES["energy"]][0] + done[-1][packfmt.FEATURE_FILES["energy"]][1] if done and packfmt.FEATURE_FILES["energy"] in done[-1] else 0
    return len(done) // 50, na, nf, extra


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
    start, na, nf, extra = resume(a.out, rows)
    print("starting at group", start, flush=True)
    nrow = start * 50  # the row index the next row written will carry
    with (a.out / "audio.i16").open("ab") as fa, (a.out / "f0.f16").open("ab") as ff, \
            (a.out / "energy.f16").open("ab") as fe, (a.out / "voiced.f16").open("ab") as fv, \
            (a.out / "tilt.f16").open("ab") as ft, (a.out / "f0b.f16").open("ab") as fb, \
            (a.out / packfmt.PAUSE_FILE).open("a", encoding="utf-8") as fp, \
            (a.out / "rows.jsonl").open("a", encoding="utf-8") as fr, ProcessPoolExecutor(a.workers) as ex:
        for k, part in enumerate(ex.map(extract, parts[start:]), start):
            for r, x, f0, energy, voiced, tilt, f0b, pauses in part:
                fa.write(x.tobytes()), ff.write(f0.tobytes())
                fe.write(energy.tobytes()), fv.write(voiced.tobytes()), ft.write(tilt.tobytes())
                fb.write(f0b.tobytes())
                row = {"off": na, "n": len(x), "f0": nf, "nf": len(f0), "spk": r["spk"], "text": r["text"],
                       "ipa": r["ipa"], "tok": r["tok"], "split": "valid" if r["text"] in valid else "train",
                       "format_version": packfmt.FORMAT_VERSION}
                # Each extra track is recorded as [offset, count] inside its
                # file. All four tracks share the same hop and the same frame
                # count, so they share one offset cursor.
                for name, track in (("energy.f16", energy), ("voiced.f16", voiced),
                                    ("tilt.f16", tilt), ("f0b.f16", f0b)):
                    row[name] = [extra, len(track)]
                    assert len(track) == len(f0), f"{name} has {len(track)} frames, pitch has {len(f0)}"
                fr.write(json.dumps(row, ensure_ascii=False) + "\n")
                # The pause records are written after the row, so the row index
                # they name is the one the reader will find.
                for start_s, end_s in pauses:
                    fp.write(json.dumps(packfmt.pause_record(
                        nrow, r["spk"], r["text"], na, len(x), start_s, end_s),
                        ensure_ascii=False) + "\n")
                na, nf = na + len(x), nf + len(f0)
                extra += len(energy)
                nrow += 1
            if k % 40 == 0:
                print(k, "/", len(parts), f"{na / SR / 3600:.1f} h", flush=True)
    print("COMPLETE", len(rows), f"{na / SR / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
