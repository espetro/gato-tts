"""Run the seeded int4 PTQ scope sweep through eval/ttseval.

This is the rehearsal for backlog item 6b: quantify the int4 PTQ tax on the es
proof checkpoint, per module scope, with the sampler seeded so the delta is
attributable to the weights and not to sampling noise (the seeding fix in
9825bfc).

Every cell is a real eval/ttseval run: synthesis through the fork's own
inference path, ASR through faster-whisper, WER under the committed
normalization. Nothing here produces a quality verdict itself; it drives the
harness and then pairs the runs with training.ptq_compare.

The design is paired by construction: for each seed, every scope (including
the fp32 baseline) synthesizes the SAME suite under the SAME per-utterance
seed, so the only difference between the cells is which weights are int4.

Usage:
    .venv/bin/python -m training.ptq_sweep --seeds 42 --scopes fp32,transformer-body
    .venv/bin/python -m training.ptq_sweep --seeds 42,43,44 --scopes all
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from training import ptq_compare

REPO = Path(__file__).resolve().parent.parent
CHECKPOINT = Path("/Volumes/Sandisk/agents/cache/tiny-tts/runs/es-mps-proof-v3/model.safetensors")
ARTIFACT_DIR = Path("/Volumes/Sandisk/agents/cache/tiny-tts/runs")

# scope name -> (artifact file stem, --quantization provenance tag)
SCOPES = {
    "fp32": (None, "fp32"),
    "transformer-body": ("es-proof-int4ptq.safetensors", "int4-transformerbody"),
    "flow-net-body": ("es-proof-int4ptq-flownetbody.safetensors", "int4-flownet-body"),
    "both": ("es-proof-int4ptq-both.safetensors", "int4-both"),
    "flow-net-all": ("es-proof-int4ptq-flownetall.safetensors", "int4-flownet-all"),
    "all-linear": ("es-proof-int4ptq-alllinear.safetensors", "int4-all-linear"),
}


def _python() -> str:
    return str(REPO / ".venv" / "bin" / "python")


def ensure_artifact(scope: str) -> Path:
    """Build the quantized checkpoint for a scope if it is not already there."""
    stem, _ = SCOPES[scope]
    if stem is None:
        return CHECKPOINT
    out = ARTIFACT_DIR / stem
    if out.exists():
        return out
    subprocess.run(
        [_python(), "-m", "training.ptq_probe", str(CHECKPOINT),
         "--out", str(out), "--scope", scope,
         "--report", str(out.with_suffix(".json"))],
        cwd=REPO, check=True,
    )
    return out


def expand_scopes(requested: str) -> list[str]:
    """Resolve a --scopes argument into the scope list to run.

    The fp32 baseline is always included and always first: a tax is a
    difference from it, so a sweep without it has nothing to compare to.
    """
    scopes = list(SCOPES) if requested == "all" else [
        s for s in requested.split(",") if s
    ]
    unknown = [s for s in scopes if s not in SCOPES]
    if unknown:
        raise ValueError(
            f"unknown scopes {unknown}; implemented: {', '.join(SCOPES)}"
        )
    if "fp32" not in scopes:
        scopes = ["fp32"] + scopes
    return scopes


def backend_name_from_spec(spec: str) -> str:
    """The backend NAME the run manifest stores, from the CLI's spec.

    The CLI takes "faster-whisper:small"; the manifest stores
    "faster-whisper-small". Pairing reads the manifest, so it needs the name.
    """
    kind, sep, arg = spec.partition(":")
    return f"{kind}-{arg}" if sep and arg else kind


def run_cell(scope: str, seed: int, lang: str, backend: str) -> str:
    """Run one (scope, seed) cell through the harness; return the run id."""
    artifact = ensure_artifact(scope)
    _, tag = SCOPES[scope]
    synth = f"pocket:spanish:weights={artifact}"
    cmd = [
        _python(), "-m", "ttseval.cli", "matrix",
        "--synth", synth,
        "--lang", lang,
        "--asr", backend,
        "--runtime", f"int4ptq-sweep-{tag}",
        "--hardware", "mac",
        "--checkpoint", str(artifact),
        "--quantization", tag,
        "--seed", str(seed),
    ]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    for line in out.splitlines():
        if line.startswith("run_id:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(f"cell {scope}/{seed} produced no run id:\n{out[-2000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="42", help="comma-separated seeds")
    ap.add_argument("--scopes", default="all",
                    help="comma-separated scopes, or 'all'")
    ap.add_argument("--lang", default="es")
    ap.add_argument("--backend", default="faster-whisper:small")
    ap.add_argument("--out", default=None, help="write the sweep summary JSON here")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    try:
        scopes = expand_scopes(args.scopes)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    start = time.time()
    cells: dict[str, dict[int, str]] = {s: {} for s in scopes}
    for seed in seeds:
        for scope in scopes:
            t0 = time.time()
            run_id = run_cell(scope, seed, args.lang, args.backend)
            cells[scope][seed] = run_id
            print(f"[{time.time()-start:7.1f}s] seed={seed} scope={scope} "
                  f"run={run_id} ({time.time()-t0:.1f}s)", flush=True)

    # Pair every scope against fp32 at the same seed.
    summary = {"seeds": seeds, "scopes": scopes, "cells": cells, "comparisons": {}}
    # The CLI takes a spec ("faster-whisper:small"); the manifest stores the
    # backend NAME ("faster-whisper-small"). Pairing needs the name.
    backend_name = backend_name_from_spec(args.backend)
    for scope in scopes:
        if scope == "fp32":
            continue
        for seed in seeds:
            base_dir = REPO / "eval" / "runs" / cells["fp32"][seed]
            cand_dir = REPO / "eval" / "runs" / cells[scope][seed]
            result = ptq_compare.compare(base_dir, cand_dir, backend=backend_name)
            result["comparability_warnings"] = ptq_compare._check_comparable(base_dir, cand_dir)
            key = f"{scope}@seed{seed}"
            summary["comparisons"][key] = result
            rel = result["delta_rel_pct"]
            rel_s = f"{rel:+.1f}%" if rel is not None else "n/a"
            print(
                f"{key:32s} fp32 {result['baseline_mean']:.4f} -> "
                f"{result['candidate_mean']:.4f} "
                f"delta {result['delta_mean']:+.4f} "
                f"({rel_s}) "
                f"CI {result['delta_ci95'][0]:+.3f}..{result['delta_ci95'][1]:+.3f} "
                f"sign p={result['sign_test_p']}",
                flush=True,
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
