"""Offline divergence analysis for the dual-ASR lane.

NOT A GATE PATH. This script computes nothing that is written to
`eval/db/results.jsonl`; it only reads the database and the Kaggle lane
artifacts and prints analysis tables. Gate rows come exclusively from the
harness paths (`ttseval matrix` / `ttseval ingest-asr`), per the
"nothing grades itself" rule in AGENTS.md. Numbers produced here are
research-note material and are labelled as such in
`docs/research/2026-12-22-asr-divergence-analysis.md`.

Usage:

    .venv/bin/python scripts/asr_divergence_analysis.py            # tables
    .venv/bin/python scripts/asr_divergence_analysis.py --cases    # worst cases
    .venv/bin/python scripts/asr_divergence_analysis.py --attrib   # attribution
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import jiwer

from ttseval.score import error_rate, normalize

REPO = Path(__file__).resolve().parents[1]
DB = REPO / "eval" / "db" / "results.jsonl"
OUT_MODELS = REPO / "ops" / "kaggle" / "asr-lane" / "out-models"
PIPER_LANE = REPO / "ops" / "kaggle" / "asr-lane-out2" / "transcripts.jsonl"

# Baseline (non-parity) run ids whose whisper rows are the lane references.
BASELINE_RUNS = {
    "kitten-pico": "20261222T100832Z-kitten-pico-9b0bc42f",
    "kitten-nano": "20261222T100914Z-kitten-nano-9b1a0c16",
    "phonon-31m": "20261222T101000Z-phonon-31m-9dfd0d02",
    "pocket": "20261222T104540Z-pocket-bb76b2ac",
    "piper": "20261222T095947Z-piper-7ea1e7fd",
}
NORM = "v3"

# Analysis-only constants.
# Tokens that carry number-form noise rather than content.
NUMBER_NOISE = {
    "thousand", "million", "billion", "trillion", "hundred", "point",
    "dash", "colon", "and",
}
# A written abbreviation and its spoken expansion are the same content. v3
# does not unify them, so they are folded here before content is compared.
EXPANSIONS = {
    "doctor": "dr", "dr": "dr",
    "professor": "prof", "prof": "prof",
    "saint": "st", "st": "st",
    "avenue": "ave", "ave": "ave",
    "boulevard": "blvd", "blvd": "blvd",
    "number": "no", "no": "no",
    "mister": "mr", "mr": "mr",
}
_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")
_INT_RE = re.compile(r"^\d+$")


def _rows() -> list[dict]:
    return [json.loads(line) for line in DB.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_whisper() -> dict[tuple[str, str], str]:
    """(model, utterance_id) -> hypothesis, from v3 whisper rows of baseline runs."""
    out: dict[tuple[str, str], str] = {}
    for r in _rows():
        if r.get("kind") != "utterance" or r.get("metric") != "wer/faster-whisper-small":
            continue
        if r["extra"].get("normalization_version") != NORM:
            continue
        if BASELINE_RUNS.get(r["model"]) != r.get("run_id"):
            continue
        out[(r["model"], r["utterance_id"])] = r["extra"]["hypothesis"]
    return out


def _load_jsonl(path: Path) -> dict[str, dict]:
    return {
        json.loads(line)["utterance_id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def load_qwen() -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """(model, utterance_id) -> hypothesis for 0.6b and 1.7b."""
    small: dict[tuple[str, str], str] = {}
    large: dict[tuple[str, str], str] = {}
    for path in sorted(OUT_MODELS.glob("transcripts-*.jsonl")):
        slug, size = path.stem.replace("transcripts-", "").rsplit("-", 1)
        target = small if size == "0.6b" else large
        for utt, row in _load_jsonl(path).items():
            target[(slug, utt)] = row["hypothesis"]
    for utt, row in _load_jsonl(PIPER_LANE).items():
        small[("piper", utt)] = row["hypothesis"]
    return small, large


def corpus_wer(refs: list[str], hyps: list[str]) -> tuple[float, int, int, int]:
    """Corpus-level WER over the joined corpus plus error counts."""
    ref_txt = " ".join(normalize(r, "en", NORM) for r in refs)
    hyp_txt = " ".join(normalize(h, "en", NORM) for h in hyps)
    out = jiwer.process_words(ref_txt, hyp_txt)
    return out.wer, out.substitutions, out.deletions, out.insertions


def macro_wer(pairs: list[tuple[str, str]]) -> float:
    return sum(error_rate(r, h, "en", version=NORM) for r, h in pairs) / len(pairs)


def channels(text: str) -> tuple[list[str], list[str]]:
    """Split a hypothesis into (word channel, number channel) at v3.

    Word channel: non-numeric tokens, with abbreviation expansions folded.
    Number channel: numeric tokens as written, so segmentation differences
    (one digit string vs several) stay visible.
    """
    words, nums = [], []
    for t in normalize(text, "en", NORM).split():
        if not t:
            continue
        if _NUM_RE.match(t):
            nums.append(t)
        else:
            words.append(EXPANSIONS.get(t, t))
    return words, nums


def digits_of(nums: list[str]) -> str:
    return "".join(n.replace(".", "") for n in nums)


def _content_words(words: list[str]) -> list[str]:
    return [w for w in words if w not in NUMBER_NOISE]


def skeleton(text: str) -> str:
    """Content skeleton: v3-normalized tokens minus digits and number scaffolding."""
    words, _ = channels(text)
    return " ".join(_content_words(words))


def merge_numeric_runs(text: str) -> str:
    """Analysis-only v3 extension: merge adjacent integer numeric tokens into
    one digit string (the phone-number case `1 4 15 5550132` vs `14155550132`).

    This is a simulation of a possible v4 rule, not a change to v3.
    """
    toks = normalize(text, "en", NORM).split()
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if _INT_RE.match(t):
            j = i
            digits = ""
            while j < len(toks) and _INT_RE.match(toks[j]):
                digits += toks[j]
                j += 1
            if j - i >= 2:
                out.append(digits)
            else:
                out.append(t)
            i = j
            continue
        out.append(t)
        i += 1
    return " ".join(out)


def _wer_tokens(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return 0.0
    return jiwer.wer(" ".join(ref), " ".join(hyp))


def error_split(ref: str, hyp: str) -> tuple[int, int, int]:
    """(number errors, word errors, reference length) at v3.

    An error counts as a number error when the reference or the hypothesis
    token involved in it carries a digit; everything else is a word error.
    """
    r = normalize(ref, "en", NORM).split()
    h = normalize(hyp, "en", NORM).split()
    out = jiwer.process_words(" ".join(r), " ".join(h))
    num_err = word_err = 0
    chunks = out.alignments
    if chunks and isinstance(chunks[0], list):
        chunks = [c for group in chunks for c in group]
    for chunk in chunks:
        if chunk.type == "equal":
            continue
        rt = r[chunk.ref_start_idx:chunk.ref_end_idx]
        ht = h[chunk.hyp_start_idx:chunk.hyp_end_idx]
        touched = rt + ht
        if any(any(c.isdigit() for c in t) for t in touched):
            num_err += 1
        else:
            word_err += 1
    return num_err, word_err, len(r)


def _num_bucket(ref: list[str], hyp: list[str], other: list[str]) -> str:
    """equal | format | asr-only | shared for the number channel."""
    if ref == hyp:
        return "equal"
    if digits_of(ref) == digits_of(hyp):
        return "format"  # same digits, different segmentation
    if digits_of(hyp) == digits_of(other):
        return "shared"  # qwen and whisper read the same (wrong) digits
    return "asr-only"


def buckets(rec: dict, hyp_key: str) -> tuple[str, str, str, str]:
    """(label, word bucket, number bucket, detail) for one hypothesis."""
    w_ref, n_ref = channels(rec["ref"])
    w_hyp, n_hyp = channels(rec[hyp_key])
    w_w, n_w = channels(rec["whisper"])
    cw_ref, cw_hyp, cw_w = (
        _content_words(w_ref), _content_words(w_hyp), _content_words(w_w)
    )
    word_bucket = (
        "equal" if cw_hyp == cw_ref
        else "shared" if cw_hyp == cw_w
        else "asr-only"
    )
    num_bucket = _num_bucket(n_ref, n_hyp, n_w)

    if word_bucket == "asr-only":
        label = "qwen wrong (ASR capacity, words)"
    elif num_bucket == "asr-only":
        label = "qwen wrong (ASR capacity, number content)"
    elif word_bucket == "shared":
        label = "real synthesis error (both ASRs, words)"
    elif num_bucket == "shared":
        label = "real synthesis error (both ASRs, number content)"
    elif num_bucket == "format":
        label = "normalization gap (number format)"
    else:
        label = "no divergence"
    return label, word_bucket, num_bucket, ""


def collect() -> list[dict]:
    whisper = load_whisper()
    qwen_small, qwen_large = load_qwen()
    ref_by_model: dict[str, dict[str, str]] = defaultdict(dict)
    cat_by_model: dict[str, dict[str, str]] = defaultdict(dict)
    for r in _rows():
        if r.get("kind") != "utterance":
            continue
        if BASELINE_RUNS.get(r["model"]) != r.get("run_id"):
            continue
        if r["extra"].get("normalization_version") != NORM:
            continue
        if r["metric"] == "wer/faster-whisper-small":
            ref_by_model[r["model"]][r["utterance_id"]] = r["extra"]["reference"]
            cat_by_model[r["model"]][r["utterance_id"]] = r["category"]

    out = []
    for model in sorted(ref_by_model):
        for u in sorted(ref_by_model[model]):
            ref = ref_by_model[model][u]
            rec = {
                "model": model,
                "utt": u,
                "cat": cat_by_model[model][u],
                "ref": ref,
                "whisper": whisper[(model, u)],
                "q06": qwen_small.get((model, u), ""),
                "q17": qwen_large.get((model, u)),
            }
            rec["w"] = error_rate(ref, rec["whisper"], "en", version=NORM)
            rec["s"] = error_rate(ref, rec["q06"], "en", version=NORM)
            rec["l"] = (
                error_rate(ref, rec["q17"], "en", version=NORM) if rec["q17"] is not None else None
            )
            out.append(rec)
    return out


def _label(rec: dict, hyp_key: str) -> str:
    return buckets(rec, hyp_key)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", action="store_true", help="dump worst divergence cases")
    ap.add_argument("--attrib", action="store_true", help="attribute the qwen-minus-whisper excess")
    args = ap.parse_args()

    recs = collect()
    models = sorted({r["model"] for r in recs})

    print("== corpus-level WER (v3), en, 20 utterances per model ==")
    print(f"{'model':12} {'whisper':>16} {'qwen0.6b':>16} {'qwen1.7b':>16}")
    for model in models:
        rs = [r for r in recs if r["model"] == model]
        refs = [r["ref"] for r in rs]
        cells = []
        for key in ("whisper", "q06", "q17"):
            if key == "q17" and any(r["q17"] is None for r in rs):
                cells.append("n/a")
                continue
            m = macro_wer([(r["ref"], r[key]) for r in rs])
            c = corpus_wer(refs, [r[key] for r in rs])[0]
            cells.append(f"{m:.4f}/{c:.4f}")
        print(f"{model:12} " + " ".join(f"{c:>16}" for c in cells))
    print("(macro = mean of per-utterance WER; corpus = joined-corpus WER)")

    print()
    print("== per-category macro WER (v3) ==")
    for model in models:
        rs = [r for r in recs if r["model"] == model]
        bycat = defaultdict(list)
        for r in rs:
            bycat[r["cat"]].append(r)
        print(f"-- {model}")
        for c in sorted(bycat):
            group = bycat[c]
            cells = []
            for key in ("whisper", "q06", "q17"):
                if key == "q17" and any(r["q17"] is None for r in group):
                    cells.append(f"{key}=n/a")
                    continue
                cells.append(f"{key}={macro_wer([(r['ref'], r[key]) for r in group]):.4f}")
            print(f"   {c:12} " + "  ".join(cells))

    print()
    print("== per-utterance divergence ranking (qwen0.6b minus whisper) ==")
    ranked = sorted(recs, key=lambda r: (r["s"] - r["w"]), reverse=True)
    print(f"{'model':12} {'utt':18} {'cat':14} {'whisper':>8} {'q0.6b':>8} {'q1.7b':>8} {'delta':>8} {'bucket':>42}")
    for r in ranked[:20]:
        lv = f"{r['l']:.3f}" if r["l"] is not None else "n/a"
        print(
            f"{r['model']:12} {r['utt']:18} {r['cat']:14} {r['w']:8.3f} {r['s']:8.3f} "
            f"{lv:>8} {r['s'] - r['w']:+8.3f} {_label(r, 'q06'):>42}"
        )

    if args.attrib:
        print()
        print("== attribution of the qwen excess over whisper (per utterance) ==")
        for hyp in ("q06", "q17"):
            print(f"-- qwen {hyp}")
            acc = defaultdict(lambda: {"n": 0, "delta": 0.0, "w": 0.0, "h": 0.0})
            for r in recs:
                if r[hyp] is None:
                    continue
                hv = r["s"] if hyp == "q06" else r["l"]
                lab = _label(r, hyp)
                a = acc[lab]
                a["n"] += 1
                a["delta"] += hv - r["w"]
                a["w"] += r["w"]
                a["h"] += hv
            tot = sum(v["delta"] for v in acc.values())
            print(f"   {'bucket':42} {'utts':>5} {'sum delta':>11} {'mean wer hyp':>13} {'mean wer whisper':>17}")
            for lab, v in sorted(acc.items(), key=lambda kv: -kv[1]["delta"]):
                print(
                    f"   {lab:42} {v['n']:5} {v['delta']:+11.4f} "
                    f"{v['h'] / v['n']:13.4f} {v['w'] / v['n']:17.4f}"
                )
            print(f"   total excess over whisper: {tot:+.4f} (sum of per-utterance WER deltas)")

        print()
        print("== error split (word errors vs number errors) at v3 ==")
        for hyp in ("q06", "q17"):
            agg = defaultdict(lambda: [0, 0])
            for r in recs:
                if r[hyp] is None:
                    continue
                for name, text in (("whisper", r["whisper"]), (hyp, r[hyp])):
                    n_err, w_err, _ = error_split(r["ref"], text)
                    agg[name][0] += n_err
                    agg[name][1] += w_err
            w_num, w_word = agg["whisper"]
            h_num, h_word = agg[hyp]
            print(
                f"   qwen {hyp}: whisper {w_word} word + {w_num} number errors; "
                f"qwen {h_word} word + {h_num} number errors; "
                f"excess word {h_word - w_word:+d}, number {h_num - w_num:+d}"
            )

        print()
        print("== error split per model (whisper vs qwen) ==")
        for model in models:
            rs = [r for r in recs if r["model"] == model]
            for hyp in ("q06", "q17"):
                if any(r[hyp] is None for r in rs):
                    continue
                agg = defaultdict(lambda: [0, 0])
                for r in rs:
                    for name, text in (("whisper", r["whisper"]), (hyp, r[hyp])):
                        n_err, w_err, _ = error_split(r["ref"], text)
                        agg[name][0] += n_err
                        agg[name][1] += w_err
                w_num, w_word = agg["whisper"]
                h_num, h_word = agg[hyp]
                print(
                    f"   {model:12} qwen {hyp}: whisper {w_word:3}w/{w_num:3}n   "
                    f"qwen {h_word:3}w/{h_num:3}n   excess {h_word - w_word:+d}w/{h_num - w_num:+d}n"
                )

        print()
        print("== error split per bucket (qwen vs whisper), error counts ==")
        for hyp in ("q06", "q17"):
            acc = defaultdict(lambda: {"n": 0, "wn": 0, "hn": 0, "ww": 0, "hw": 0})
            for r in recs:
                if r[hyp] is None:
                    continue
                wn, ww, _ = error_split(r["ref"], r["whisper"])
                hn, hw, _ = error_split(r["ref"], r[hyp])
                a = acc[_label(r, hyp)]
                a["n"] += 1
                a["wn"] += wn
                a["hn"] += hn
                a["ww"] += ww
                a["hw"] += hw
            print(f"   -- qwen {hyp}")
            for lab, a in sorted(acc.items(), key=lambda kv: -(kv[1]["hn"] - kv[1]["wn"])):
                print(
                    f"      {lab:42} utts {a['n']:3}  number errors whisper {a['wn']:3} qwen {a['hn']:3}"
                    f" ({a['hn'] - a['wn']:+d})   word errors whisper {a['ww']:3} qwen {a['hw']:3}"
                    f" ({a['hw'] - a['ww']:+d})"
                )

        print()
        print("== simulated v4 rule: merge adjacent integer numeric tokens (both sides) ==")
        for hyp in ("q06", "q17"):
            before = after = 0.0
            n = 0
            for r in recs:
                if r[hyp] is None:
                    continue
                n += 1
                before += r["s"] if hyp == "q06" else r["l"]
                ref_merged = merge_numeric_runs(r["ref"])
                after += _wer_tokens(
                    normalize(ref_merged, "en", NORM).split(),
                    merge_numeric_runs(r[hyp]).split(),
                )
            print(
                f"   qwen {hyp}: macro WER {before / n:.4f} -> {after / n:.4f} "
                f"(v4 simulation, {n} utterances)"
            )

        print()
        print("== v4 simulation per category (qwen vs whisper) ==")
        for hyp in ("q06", "q17"):
            bycat = defaultdict(lambda: {"n": 0, "w": 0.0, "h": 0.0, "hv": 0.0})
            for r in recs:
                if r[hyp] is None:
                    continue
                c = bycat[r["cat"]]
                c["n"] += 1
                c["w"] += r["w"]
                c["h"] += r["s"] if hyp == "q06" else r["l"]
                c["hv"] += _wer_tokens(
                    normalize(merge_numeric_runs(r["ref"]), "en", NORM).split(),
                    merge_numeric_runs(r[hyp]).split(),
                )
            print(f"   -- qwen {hyp}")
            for cat in sorted(bycat):
                c = bycat[cat]
                print(
                    f"      {cat:14} whisper {c['w'] / c['n']:.4f}   qwen {c['h'] / c['n']:.4f}"
                    f"   qwen+v4 {c['hv'] / c['n']:.4f}"
                )

    if args.cases:
        print()
        print("== case dumps (raw + normalized) ==")
        for r in ranked[:12]:
            lab, wb, nb, _ = buckets(r, "q06")
            print(
                f"\n### {r['model']} {r['utt']} ({r['cat']}) whisper={r['w']:.3f} "
                f"q0.6b={r['s']:.3f} q1.7b={r['l']} bucket={lab} (words={wb} numbers={nb})"
            )
            print(f"  REF   raw: {r['ref']}")
            print(f"  REF   v3 : {normalize(r['ref'], 'en', NORM)}")
            print(f"  WHIS  raw: {r['whisper']}")
            print(f"  WHIS  v3 : {normalize(r['whisper'], 'en', NORM)}")
            print(f"  Q0.6B raw: {r['q06']}")
            print(f"  Q0.6B v3 : {normalize(r['q06'], 'en', NORM)}")
            if r["q17"] is not None:
                print(f"  Q1.7B raw: {r['q17']}")
                print(f"  Q1.7B v3 : {normalize(r['q17'], 'en', NORM)}")


if __name__ == "__main__":
    main()
