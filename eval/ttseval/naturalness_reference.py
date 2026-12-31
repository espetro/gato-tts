#!/usr/bin/env python3
"""Build the per-language naturalness reference distribution.

    python -m ttseval.naturalness_reference --lang pl --recordings DIR --out FILE.json

The reference distribution is the yardstick a probe value is read against. It
comes from real human recordings of the same language, read with the same
probes as a synthesized run.

Two things this does not do. It does not set thresholds: the probes are
diagnostics, and the shipping gate is paired listener preference. It also does
not compare across languages, because the probes are not comparable there.

The recordings are the held-out Common Voice and other human sets already
used for the release score tables. Nothing here enters a training chain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ttseval.naturalness import MOS_DIR, PROBE_NAMES, MosPredictor, prepare, probe_file, prosody_probes

# The level and rate of the human recordings are measured too, so the
# control-response probe can say whether a control's movement lands inside
# the human range.
EXTRA_NAMES = ("rms", "speech_rate")


def build(recordings: Path, lang: str, device: str = "cpu", with_mos: bool = True) -> dict:
    files = sorted(recordings.glob("*.wav"))
    if not files:
        raise SystemExit(f"no wav files under {recordings}")
    mos = MosPredictor(device=device) if with_mos else None
    rows = []
    for f in files:
        values = probe_file(f, mos)
        raw, sr = _read(f)
        seconds = len(raw) / sr
        values["rms"] = float(np.sqrt((raw**2).mean()) + 1e-12)
        values["speech_rate"] = 1.0 / seconds if seconds > 0 else 0.0
        rows.append({"file": f.name, **values})
    reference = {}
    for name in list(PROBE_NAMES) + list(EXTRA_NAMES):
        got = [float(r[name]) for r in rows if r.get(name) is not None]
        if not got:
            continue
        arr = np.array(got)
        reference[name] = {
            "mean": float(arr.mean()),
            "sd": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": len(arr),
        }
    return {
        "lang": lang,
        "n": len(rows),
        "source": str(recordings),
        "values": reference,
    }


def _read(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x[:, 0], sr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--recordings", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-mos", action="store_true")
    a = ap.parse_args(argv)
    data = build(a.recordings, a.lang, a.device, not a.no_mos)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{a.lang}: n={data['n']} -> {a.out}")
    for name, stats in data["values"].items():
        print(f"  {name:8s} mean {stats['mean']:8.3f}  sd {stats['sd']:7.3f}  n {stats['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
