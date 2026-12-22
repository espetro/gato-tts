"""Prepare the 100-step training pilot job on HF Jobs.

This script does not submit anything by itself; it prints the exact
`hf jobs run` command and its estimated cost ceiling. Submission is a
manual, user-confirmed step because it spends money.

The pilot exists to measure, not to train: steps/s, peak VRAM, data
throughput, checkpoint write time, and the kill-and-resume drill. Its
output decides the hardware tier for real runs.
"""

from __future__ import annotations

import argparse

# Price points from the stack document, dollars per hour.
TIERS = {
    "t4-small": 0.40,
    "l4x1": 0.80,
    "a10g-small": 1.00,
    "a100-large": 2.50,
}

PILOT_BUDGET_MINUTES = 60


def estimate(tier: str, timeout_minutes: int) -> float:
    return TIERS[tier] * timeout_minutes / 60


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=sorted(TIERS), default="a10g-small")
    parser.add_argument("--timeout-minutes", type=int, default=PILOT_BUDGET_MINUTES)
    parser.add_argument("--image", default="pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime")
    parser.add_argument("--submit", action="store_true", help="actually submit; requires user confirmation at runtime")
    args = parser.parse_args()

    cost = estimate(args.tier, args.timeout_minutes)
    print(f"pilot tier: {args.tier}")
    print(f"timeout: {args.timeout_minutes} min")
    print(f"cost ceiling: ${cost:.2f} (plus storage egress)")
    print()
    print("command that would be submitted:")
    print(
        "  hf jobs run \\"
        f"\n    --flavor {args.tier}-gpu \\"
        f"\n    --timeout {args.timeout_minutes}m \\"
        f"\n    --volume espetro/tiny-tts-artifacts:/run/artifacts \\"
        f"\n    {args.image} \\"
        "\n    env PILOT_ARTIFACT_DIR=/run/artifacts/pilot \\"
        "\n    python -m training.pilot --steps 100 --kill-resume-drill"
    )
    print()
    if not args.submit:
        print("dry run only. Rerun with --submit after user confirmation.")
        return
    raise SystemExit(
        "submission path intentionally unimplemented until the training fork exists; "
        "see ops/hf_jobs/README.md rules of engagement"
    )


if __name__ == "__main__":
    main()
