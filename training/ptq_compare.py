"""Compare a quantized eval run against a baseline run, utterance by utterance.

The int4 PTQ tax is a difference between two eval runs, so the comparison has
to be paired: same suite, same normalization, same ASR backend, and (since
the seeding fix, 9825bfc) the same seed, so the only difference between the
two runs is the weights.

This module reports, for a candidate run against a baseline run:
  - the mean WER of each run and the paired mean delta;
  - the paired spread (sd, standard error, 95% CI);
  - a sign test over the utterances that moved (ties excluded);
  - the per-category breakdown.

It reads the run directories under eval/runs/ (manifest.jsonl holds the
per-utterance transcription values), so it never re-runs synthesis.

Usage:
    .venv/bin/python -m training.ptq_compare BASELINE_RUN CANDIDATE_RUN
    .venv/bin/python -m training.ptq_compare BASELINE_RUN CANDIDATE_RUN --json OUT
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "eval" / "runs"


def load_utterance_values(run_dir: Path, backend: str = "faster-whisper-small") -> dict[str, float]:
    """utterance_id -> WER for one ASR backend, from a run's manifest."""
    values: dict[str, float] = {}
    manifest = run_dir / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"no manifest in {run_dir}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for t in row.get("transcriptions", []):
            if t.get("backend") == backend:
                values[row["utterance_id"]] = float(t["value"])
    return values


def run_config(run_dir: Path) -> dict:
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["config"]


def load_naturalness_values(run_dir: Path) -> dict[str, dict[str, float]]:
    """utterance_id -> {probe: value} from a run's manifest.

    The naturalness probes ride along on every scored run, so a candidate is
    compared with the incumbent on the same sentences, which is the only
    comparison the probes support. Absolute values across languages mean
    nothing.
    """
    values: dict[str, dict[str, float]] = {}
    manifest = run_dir / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"no manifest in {run_dir}")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        probes = row.get("naturalness") or {}
        if probes:
            values[row["utterance_id"]] = {
                k: float(v) for k, v in probes.items() if v is not None
            }
    return values


def compare_naturalness(baseline_dir: Path, candidate_dir: Path) -> dict:
    """Paired per-probe comparison of two runs.

    Each probe is reported with the paired mean delta, a 95% interval and a
    sign test, so a naturalness claim carries the same evidence a WER claim
    does. The direction of "better" depends on the probe, so the sign test is
    reported as the raw worse/better split against the baseline and the
    caller reads the direction from the probe's own meaning.
    """
    base = load_naturalness_values(baseline_dir)
    cand = load_naturalness_values(candidate_dir)
    shared = sorted(set(base) & set(cand))
    if not shared:
        return {"n_paired": 0, "probes": {}}

    probes: dict[str, dict] = {}
    names = sorted({k for i in shared for k in base[i]} & {k for i in shared for k in cand[i]})
    for name in names:
        deltas = [cand[i][name] - base[i][name] for i in shared if name in base[i] and name in cand[i]]
        n = len(deltas)
        if not n:
            continue
        mean = st.mean(deltas)
        sd = st.stdev(deltas) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n else 0.0
        base_mean = st.mean(base[i][name] for i in shared if name in base[i])
        n_worse = sum(1 for d in deltas if d > 0)
        n_better = sum(1 for d in deltas if d < 0)
        probes[name] = {
            "baseline_mean": round(base_mean, 4),
            "candidate_mean": round(st.mean(cand[i][name] for i in shared if name in cand[i]), 4),
            "delta_mean": round(mean, 4),
            "delta_sd": round(sd, 4),
            "delta_se": round(se, 4),
            "delta_ci95": [round(mean - 1.96 * se, 4), round(mean + 1.96 * se, 4)],
            "n": n,
            "n_higher": n_worse,
            "n_lower": n_better,
            "n_tie": n - n_worse - n_better,
        }
    return {"n_paired": len(shared), "probes": probes}


def _sign_test(n_worse: int, n_better: int) -> float:
    """Two-sided exact sign test over the non-tied utterances."""
    n = n_worse + n_better
    if n == 0:
        return 1.0
    k = min(n_worse, n_better)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / (2**n))


def compare(
    baseline_dir: Path,
    candidate_dir: Path,
    backend: str = "faster-whisper-small",
) -> dict:
    base = load_utterance_values(baseline_dir, backend)
    cand = load_utterance_values(candidate_dir, backend)
    shared = sorted(set(base) & set(cand))
    missing = sorted(set(base) ^ set(cand))
    deltas = [cand[i] - base[i] for i in shared]
    n = len(deltas)
    mean = st.mean(deltas) if n else 0.0
    sd = st.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    base_mean = st.mean(base[i] for i in shared) if shared else 0.0
    cand_mean = st.mean(cand[i] for i in shared) if shared else 0.0
    n_worse = sum(1 for d in deltas if d > 0)
    n_better = sum(1 for d in deltas if d < 0)
    n_tie = n - n_worse - n_better

    # per-category breakdown
    cats: dict[str, list[float]] = {}
    for line in (baseline_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cats.setdefault(row["category"], []).append(row["utterance_id"])
    categories = {}
    for cat, ids in sorted(cats.items()):
        ids = [i for i in ids if i in base and i in cand]
        if not ids:
            continue
        b = st.mean(base[i] for i in ids)
        c = st.mean(cand[i] for i in ids)
        categories[cat] = {
            "baseline": round(b, 4),
            "candidate": round(c, 4),
            "delta": round(c - b, 4),
            "n": len(ids),
        }

    return {
        "baseline_run": baseline_dir.name,
        "candidate_run": candidate_dir.name,
        "backend": backend,
        "n_paired": n,
        "missing_utterances": missing,
        "baseline_mean": round(base_mean, 4),
        "candidate_mean": round(cand_mean, 4),
        "delta_mean": round(mean, 4),
        "delta_sd": round(sd, 4),
        "delta_se": round(se, 4),
        "delta_ci95": [round(mean - 1.96 * se, 4), round(mean + 1.96 * se, 4)],
        "delta_rel_pct": round(100 * mean / base_mean, 1) if base_mean else None,
        "n_worse": n_worse,
        "n_better": n_better,
        "n_tie": n_tie,
        "sign_test_p": round(_sign_test(n_worse, n_better), 4),
        "categories": categories,
        "per_utterance": {
            i: {"baseline": round(base[i], 4), "candidate": round(cand[i], 4),
                "delta": round(deltas[k], 4)}
            for k, i in enumerate(shared)
        },
    }


def _check_comparable(baseline_dir: Path, candidate_dir: Path) -> list[str]:
    """Warn when the two runs are not directly comparable."""
    problems = []
    b = run_config(baseline_dir)
    c = run_config(candidate_dir)
    for key in ("suite_hashes", "normalization_version", "asr", "langs"):
        if b.get(key) != c.get(key):
            problems.append(f"{key} differs: {b.get(key)!r} vs {c.get(key)!r}")
    if b.get("seed") != c.get("seed"):
        problems.append(f"seed differs: {b.get('seed')!r} vs {c.get('seed')!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", help="baseline run directory name under eval/runs")
    ap.add_argument("candidate", help="candidate run directory name under eval/runs")
    ap.add_argument("--backend", default="faster-whisper-small")
    ap.add_argument("--json", help="write the full comparison JSON here")
    args = ap.parse_args(argv)

    base_dir = RUNS_DIR / args.baseline
    cand_dir = RUNS_DIR / args.candidate
    problems = _check_comparable(base_dir, cand_dir)
    result = compare(base_dir, cand_dir, backend=args.backend)
    result["comparability_warnings"] = problems
    try:
        result["naturalness"] = compare_naturalness(base_dir, cand_dir)
    except FileNotFoundError:
        result["naturalness"] = {"n_paired": 0, "probes": {}}

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2))

    print(f"baseline  {result['baseline_run']}: {result['baseline_mean']:.4f}")
    print(f"candidate {result['candidate_run']}: {result['candidate_mean']:.4f}")
    print(
        f"paired delta {result['delta_mean']:+.4f} "
        f"(sd {result['delta_sd']:.4f}, 95% CI {result['delta_ci95'][0]:+.4f}..{result['delta_ci95'][1]:+.4f})"
    )
    if result["delta_rel_pct"] is not None:
        print(f"relative {result['delta_rel_pct']:+.1f}%")
    print(
        f"sign test: {result['n_worse']} worse / {result['n_better']} better / "
        f"{result['n_tie']} tie, p={result['sign_test_p']}"
    )
    for p in problems:
        print(f"WARNING: {p}")
    naturalness = result.get("naturalness") or {}
    if naturalness.get("probes"):
        print(f"naturalness probes, paired over {naturalness['n_paired']} utterances:")
        for name, stats in naturalness["probes"].items():
            print(
                f"  {name:8s} {stats['baseline_mean']:9.4f} -> {stats['candidate_mean']:9.4f} "
                f"delta {stats['delta_mean']:+8.4f} "
                f"(95% CI {stats['delta_ci95'][0]:+.4f}..{stats['delta_ci95'][1]:+.4f}, n={stats['n']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
