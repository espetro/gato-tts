"""Analysis-only: per-category v3 -> v4 effect tables from eval/db/results.jsonl.

Reads stored rows (never writes). Whisper and qwen-0.6b rows come from the
harness paths (`ttseval rescore`, `ttseval ingest-asr`); the qwen-1.7b columns
are recomputed here from the lane transcripts with `ttseval.score.error_rate`
and are research material, not gate rows.

    .venv/bin/python scripts/v4_effect_tables.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ttseval.score import error_rate

REPO = Path(__file__).resolve().parents[1]
DB = REPO / "eval" / "db" / "results.jsonl"
LANE = REPO / "ops" / "kaggle" / "asr-lane" / "out-models"
RUNS = {
    "kitten-pico": "20261222T100832Z-kitten-pico-9b0bc42f",
    "kitten-nano": "20261222T100914Z-kitten-nano-9b1a0c16",
    "phonon-31m": "20261222T101000Z-phonon-31m-9dfd0d02",
    "pocket": "20261222T104540Z-pocket-bb76b2ac",
    "piper": "20261222T095947Z-piper-7ea1e7fd",
}


def rows():
    return [json.loads(l) for l in DB.read_text(encoding="utf-8").splitlines() if l.strip()]


def cell_means(metric: str, version: str) -> dict[tuple[str, str], float]:
    """(model, category) -> mean utterance WER for the baseline run of each model."""
    acc = defaultdict(list)
    for r in rows():
        if r["kind"] != "utterance" or r["metric"] != metric or r["extra"].get("normalization_version") != version:
            continue
        if RUNS.get(r["model"]) != r["run_id"]:
            continue
        acc[(r["model"], r["category"])].append(r["value"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def lane17(version: str) -> dict[tuple[str, str], float]:
    refs = {}
    cats = {}
    for r in rows():
        if r["kind"] == "utterance" and r["metric"] == "wer/faster-whisper-small" and r["extra"].get("normalization_version") == "v4":
            if RUNS.get(r["model"]) == r["run_id"]:
                refs[(r["model"], r["utterance_id"])] = r["extra"]["reference"]
                cats[(r["model"], r["utterance_id"])] = r["category"]
    acc = defaultdict(list)
    for path in sorted(LANE.glob("transcripts-*-1.7b.jsonl")):
        slug = path.stem.replace("transcripts-", "").rsplit("-", 1)[0]
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            key = (slug, t["utterance_id"])
            if key in refs:
                acc[(slug, cats[key])].append(error_rate(refs[key], t["hypothesis"], "en", version=version))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def overall(d: dict, model: str) -> float:
    v = [x for (m, c), x in d.items() if m == model]
    return sum(v) / len(v)


def main() -> None:
    cats = sorted({c for (_, c) in cell_means("wer/faster-whisper-small", "v4")})
    series = {
        ("whisper", "v3"): cell_means("wer/faster-whisper-small", "v3"),
        ("whisper", "v4"): cell_means("wer/faster-whisper-small", "v4"),
        ("qwen-0.6b", "v3"): cell_means("wer/qwen3-asr-0.6b", "v3"),
        ("qwen-0.6b", "v4"): cell_means("wer/qwen3-asr-0.6b", "v4"),
        ("qwen-1.7b", "v3"): lane17("v3"),
        ("qwen-1.7b", "v4"): lane17("v4"),
    }
    print("## per category, mean over models in lane (v3 -> v4)")
    print("| category | " + " | ".join(a for a, _ in series if _ == "v3") + " |")
    print("|---|" + "---|" * 3)
    for c in cats:
        out = []
        for asr in ("whisper", "qwen-0.6b", "qwen-1.7b"):
            def mean(v):
                xs = [x for (m, cc), x in series[(asr, v)].items() if cc == c]
                return sum(xs) / len(xs) if xs else float("nan")
            out.append(f"{mean('v3'):.4f} -> {mean('v4'):.4f}")
        print(f"| {c} | " + " | ".join(out) + " |")
    print("\n## per model x category, only cells that move (asr: v3 -> v4)")
    for asr in ("whisper", "qwen-0.6b", "qwen-1.7b"):
        for (m, c), v4 in sorted(series[(asr, "v4")].items()):
            v3 = series[(asr, "v3")].get((m, c))
            if v3 is not None and abs(v3 - v4) > 1e-9:
                print(f"{asr:10s} {m:12s} {c:14s} {v3:.4f} -> {v4:.4f}")
    print("\n## per model overall macro (worse-of lane = max(whisper, qwen-0.6b))")
    for m in RUNS:
        w3, w4 = overall(series[("whisper", "v3")], m), overall(series[("whisper", "v4")], m)
        q3, q4 = overall(series[("qwen-0.6b", "v3")], m), overall(series[("qwen-0.6b", "v4")], m)
        print(f"{m:12s} whisper {w3:.4f}->{w4:.4f} qwen0.6 {q3:.4f}->{q4:.4f} worse {max(w3,q3):.4f}->{max(w4,q4):.4f}")
    print("\n## gate-grade matrix, worse-of-both-lanes (v4), model x category")
    print("| category | " + " | ".join(RUNS) + " |")
    print("|---|" + "---|" * len(RUNS))
    for c in cats:
        cells = []
        for m in RUNS:
            w, q = series[("whisper", "v4")].get((m, c)), series[("qwen-0.6b", "v4")].get((m, c))
            cells.append(f"{max(w, q):.3f}" if w is not None and q is not None else "n/a")
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("| macro | " + " | ".join(f"{max(overall(series[('whisper','v4')], m), overall(series[('qwen-0.6b','v4')], m)):.4f}" for m in RUNS) + " |")
    print("\n## phones/currency/numbers means over 5 models (qwen-0.6b), v3 -> v4")
    for c in ("phones", "currency", "numbers", "abbreviations"):
        for asr in ("whisper", "qwen-0.6b"):
            a = [x for (m, cc), x in series[(asr, "v3")].items() if cc == c]
            b = [x for (m, cc), x in series[(asr, "v4")].items() if cc == c]
            print(f"{c:14s} {asr:10s} {sum(a)/len(a):.4f} -> {sum(b)/len(b):.4f}")


if __name__ == "__main__":
    main()
