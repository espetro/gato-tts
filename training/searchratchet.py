"""Frozen-evaluator keep/discard ratchet for the QAT int4 keep-list search.

This is the frozen evaluator half of an autoresearch-style loop
(karpathy/autoresearch program.md). A search agent proposes a *candidate*
keep-list in a config file it may edit; this script owns the evaluation and
must NOT be edited by that agent. The agent reads the verdict this script
prints and decides keep vs discard on its own branch.

Shape:
  - Mutable search space: a JSON config the agent edits (default: body scope).
  - Frozen evaluation: the flow-head held-out loss from training.qat_spike,
    measured over N seeds at fixed width/depth. This is a PROBE metric, not a
    speech-quality score. Only eval/ttseval may produce quality claims
    (AGENTS.md rule 1). This ratchet never writes a quality score.
  - Ratchet: `score` prints the candidate's mean held-out loss; `compare`
    prints KEEP/DISCARD against a stored incumbent so the agent can advance
    or reset its branch. The agent keeps the ledger; this script is stateless
    apart from the incumbent it is pointed at.

Why it exists: the QAT spike measured that the keep-list (not the schedule) is
the load-bearing int4 decision (docs/research/2026-12-24-qat-from-scratch-spike
-results.md). Searching the keep-list is exactly the discrete, agent-proposable
space that a GEPA/AlphaEvolve-style loop targets. Assay can drive this as an
exec scenario; tiny-tts evaluation stays independent of assay (AGENTS.md 7).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import qat_spike


def _score_one(cfg: dict, device: str, seeds: list[int]) -> dict:
    """Run the candidate config across seeds; return aggregate diagnostics."""
    arms = []
    for seed in seeds:
        r = qat_spike.run_arm(
            name=f"candidate-s{seed}",
            optimizer=cfg.get("optimizer", "muon"),
            quant=cfg.get("quant", "int4"),
            scope=cfg.get("scope", "body"),
            steps=cfg.get("steps", 300),
            dim=cfg.get("dim", 256),
            depth=cfg.get("depth", 4),
            frames=cfg.get("frames", 512),
            device=qat_spike.torch.device(device),
            warmup_frac=cfg.get("warmup_frac", 0.0),
            seed=seed,
            adaln_fix=cfg.get("adaln_fix", False),
        )
        arms.append(r.to_dict())
    heldouts = [a["heldout_loss"] for a in arms if not a["diverged"]]
    n = len(heldouts)
    mean = sum(heldouts) / n if n else float("inf")
    var = sum((h - mean) ** 2 for h in heldouts) / (n - 1) if n > 1 else 0.0
    return {
        "config": cfg,
        "seeds": seeds,
        "n_seeds": n,
        "heldout_loss_mean": mean,
        "heldout_loss_sd": var**0.5,
        "any_diverged": any(a["diverged"] for a in arms),
        "quant_rel_err": sum(a["quant_rel_err"] for a in arms) / max(len(arms), 1),
        "arms": arms,
    }


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verb", choices=["score", "compare"])
    p.add_argument("config", help="path to candidate config JSON (agent-edited)")
    p.add_argument("--incumbent", help="path to incumbent score JSON (for compare)")
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--seeds", default="0,1,2", help="comma-separated seeds")
    p.add_argument("--out", help="write the candidate score JSON here")
    args = p.parse_args(argv)

    try:
        cfg = _load_json(args.config)
    except Exception as e:
        print(json.dumps({"error": f"cannot read config: {e}"}))
        return 2

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    result = _score_one(cfg, args.device, seeds)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))

    if args.verb == "score":
        print(json.dumps({
            "verb": "score",
            "scope": cfg.get("scope"),
            "heldout_loss_mean": round(result["heldout_loss_mean"], 6),
            "heldout_loss_sd": round(result["heldout_loss_sd"], 6),
            "n_seeds": result["n_seeds"],
            "any_diverged": result["any_diverged"],
        }))
        return 0 if not result["any_diverged"] else 1

    # compare: KEEP iff strictly better than the incumbent and not diverged.
    try:
        inc = _load_json(args.incumbent)
        inc_mean = inc["heldout_loss_mean"]
    except Exception as e:
        print(json.dumps({"error": f"cannot read incumbent: {e}"}))
        return 2
    cand_mean = result["heldout_loss_mean"]
    verdict = "KEEP" if (cand_mean < inc_mean and not result["any_diverged"]) else "DISCARD"
    print(json.dumps({
        "verb": "compare",
        "verdict": verdict,
        "candidate_mean": round(cand_mean, 6),
        "incumbent_mean": round(inc_mean, 6),
        "delta": round(cand_mean - inc_mean, 6),
        "candidate_sd": round(result["heldout_loss_sd"], 6),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
