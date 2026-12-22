#!/usr/bin/env python3
"""Harvest-side ear-check gate for train-kernel sample synthesis.

The void-training incident (docs/research/2026-12-23-void-training-incident.md)
produced babble from step 500 that nobody listened to; the in-kernel samples
sat in the artifact unread until the eval readout caught it 3 GPU-hours
later. This script is the cheap automated lane: transcribe every ear-check
wav a kernel emitted with a local ASR and score it against the sentences
file the kernel was given. Run it on the harvest before trusting weights.

Usage:
    .venv/bin/python ops/check_train_samples.py <samples_dir> \
        --sentences <earcheck_sentences.txt> --lang es \
        [--asr faster-whisper:small] [--max-error-rate 0.6]

samples_dir is the harvested `samples/` tree: cadence dirs
(step00000500/samples/step00000500_0.wav, ...) plus the final-step wavs the
pilot writes flat (step00003000_0.wav). The trailing _<i> indexes the
sentences file, matching upstream write_samples ordering.

Exit 0 = latest step's mean error rate at or below --max-error-rate.
Exit 1 = gate failed (degenerate training signature).
Exit 2 = no usable samples found.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "eval"))

from ttseval import score  # noqa: E402
from ttseval.asr.base import load_backend  # noqa: E402
from ttseval.transcribe import read_wav  # noqa: E402

_WAV_RE = re.compile(r"step(\d+)_(\d+)\.wav$")


def collect_samples(samples_dir: Path) -> dict[int, list[tuple[int, Path]]]:
    """step -> [(sentence_index, wav_path)] across nested and flat layouts."""
    by_step: dict[int, list[tuple[int, Path]]] = defaultdict(list)
    for wav in sorted(samples_dir.rglob("step*.wav")):
        m = _WAV_RE.search(wav.name)
        if m:
            by_step[int(m.group(1))].append((int(m.group(2)), wav))
    return by_step


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("samples_dir", type=Path)
    ap.add_argument("--sentences", type=Path, required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--asr", default="faster-whisper:small")
    ap.add_argument("--max-error-rate", type=float, default=0.6,
                    help="mean per-step error rate above this fails the gate")
    ap.add_argument("--normalization-version", default=None)
    args = ap.parse_args(argv)

    sentences = [l.strip() for l in args.sentences.read_text().splitlines()
                 if l.strip()]
    by_step = collect_samples(args.samples_dir)
    if not by_step:
        print(f"EAR_CHECK_GATE: no step*.wav under {args.samples_dir}",
              file=sys.stderr)
        return 2

    backend = load_backend(args.asr)
    version = args.normalization_version
    latest = max(by_step)
    failed = False
    for step in sorted(by_step):
        rates = []
        for idx, wav in sorted(by_step[step]):
            if idx >= len(sentences):
                print(f"step {step}: {wav.name} index {idx} beyond "
                      f"{len(sentences)} sentences; skipped", file=sys.stderr)
                continue
            pcm, rate = read_wav(wav)
            hyp = backend.transcribe(pcm, rate, args.lang)
            ref = sentences[idx]
            err = score.error_rate(ref, hyp, args.lang, version)
            rates.append(err)
            print(f"step {step:08d} utt {idx}: {score.metric_name(args.lang)}="
                  f"{err:.3f} ref={ref[:40]!r} hyp={hyp[:40]!r}")
        if rates:
            mean = sum(rates) / len(rates)
            marker = "LATEST" if step == latest else "     "
            verdict = "FAIL" if step == latest and mean > args.max_error_rate else "ok"
            print(f"{marker} step {step:08d}: mean={mean:.3f} "
                  f"n={len(rates)} [{verdict}]")
            if step == latest and mean > args.max_error_rate:
                failed = True

    if failed:
        print(f"EAR_CHECK_GATE_FAILED: latest step mean error rate exceeds "
              f"{args.max_error_rate}; samples are not speech-like — "
              f"do not trust this harvest", file=sys.stderr)
        return 1
    print(f"EAR_CHECK_GATE_PASSED: latest step within "
          f"{args.max_error_rate}; samples look speech-like")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
