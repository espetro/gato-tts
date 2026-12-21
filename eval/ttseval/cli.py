"""ttseval command line interface.

Examples:
  ttseval suite list                     show languages and utterance counts
  ttseval score-wer --lang en REF HYP    normalize and score one pair
  ttseval matrix --synth piper --lang en --asr whisper --runtime native --hardware mac-m-series
"""

from __future__ import annotations

import argparse
import sys

from ttseval.score import error_rate, metric_name, normalize
from ttseval.suite import CATEGORIES, available_languages, load_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttseval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_suite = sub.add_parser("suite", help="inspect hard-text suites")
    p_suite.add_argument("action", choices=["list", "show"])
    p_suite.add_argument("--lang")

    p_score = sub.add_parser("score-wer", help="score one reference/hypothesis pair")
    p_score.add_argument("reference")
    p_score.add_argument("hypothesis")
    p_score.add_argument("--lang", default="en")

    p_matrix = sub.add_parser("matrix", help="run the baseline matrix for one model")
    p_matrix.add_argument("--synth", required=True, help="synthesizer spec, e.g. piper or piper:/path/model.onnx")
    p_matrix.add_argument("--lang", action="append", required=True)
    p_matrix.add_argument("--asr", action="append", default=["whisper"])
    p_matrix.add_argument("--runtime", required=True)
    p_matrix.add_argument("--hardware", required=True)
    p_matrix.add_argument("--checkpoint")
    p_matrix.add_argument("--quantization")
    p_matrix.add_argument("--seed", type=int)
    p_matrix.add_argument("--max-utterances", type=int)
    p_matrix.add_argument("--audio-dir")

    args = parser.parse_args(argv)

    if args.command == "suite":
        if args.action == "list":
            for lang in available_languages():
                suite = load_suite(lang)
                cats = sorted({u.category for u in suite})
                print(f"{lang}: {len(suite)} utterances, categories: {', '.join(cats)}")
            return 0
        suite = load_suite(args.lang)
        for utt in suite:
            print(f"{utt.id}\t{utt.category}\t{utt.text}")
        return 0

    if args.command == "score-wer":
        value = error_rate(args.reference, args.hypothesis, args.lang)
        print(f"{metric_name(args.lang)}: {value:.4f}")
        print(f"normalized ref: {normalize(args.reference, args.lang)}")
        print(f"normalized hyp: {normalize(args.hypothesis, args.lang)}")
        return 0

    if args.command == "matrix":
        from pathlib import Path

        from ttseval.matrix import run_matrix
        from ttseval.synth.base import load_synthesizer

        synth = load_synthesizer(args.synth)
        summary = run_matrix(
            synth,
            langs=args.lang,
            asr_names=args.asr,
            runtime=args.runtime,
            hardware=args.hardware,
            checkpoint=args.checkpoint,
            quantization=args.quantization,
            seed=args.seed,
            max_utterances=args.max_utterances,
            audio_dir=Path(args.audio_dir) if args.audio_dir else None,
        )
        for lang, metrics in summary.items():
            for metric, agg in metrics.items():
                print(f"{synth.name} {lang} {metric}: {agg['mean']:.4f} (n={agg['n']})")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
