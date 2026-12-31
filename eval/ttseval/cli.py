"""ttseval command line interface.

Examples:
  ttseval suite list                     show languages and utterance counts
  ttseval score-wer --lang en REF HYP    normalize and score one pair
  ttseval matrix --synth piper:model.onnx --lang en --asr whisper --runtime native --hardware mac
  ttseval gate runs/latest --max-mean-error 0.20 --max-category-error 0.30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ttseval.listener import GATING_LANGUAGES, PAIRS_PER_LISTENER
from ttseval.score import error_rate, metric_name, normalize
from ttseval.suite import available_languages, load_suite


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
    p_score.add_argument("--normalization-version")

    p_matrix = sub.add_parser("matrix", help="run the baseline matrix for one model")
    p_matrix.add_argument("--synth", required=True, help="synthesizer spec, e.g. piper:/path/model.onnx")
    p_matrix.add_argument("--lang", action="append", required=True)
    p_matrix.add_argument("--asr", action="append", help="ASR backend; repeatable, default whisper")
    p_matrix.add_argument("--suite", default="hardtext", help="suite name: hardtext (default, the shipping gate) or plain")
    p_matrix.add_argument("--runtime", required=True)
    p_matrix.add_argument("--hardware", required=True)
    p_matrix.add_argument("--checkpoint")
    p_matrix.add_argument("--quantization")
    p_matrix.add_argument("--seed", type=int)
    p_matrix.add_argument("--max-utterances", type=int)
    p_matrix.add_argument("--audio-dir", help="audio output directory; defaults to OUT_DIR/audio when --out-dir is set")
    p_matrix.add_argument("--out-dir", help="write run.json, manifest.jsonl, summary.json and audio evidence; default eval/runs/RUN_ID")
    p_matrix.add_argument("--no-artifacts", action="store_true", help="skip the evidence directory and write only central result rows")
    p_matrix.add_argument("--run-id", help="stable evidence id; generated when omitted")
    p_matrix.add_argument("--normalization-version", help="normalization artifact version; default latest")
    p_matrix.add_argument("--no-naturalness", action="store_true", help="skip the naturalness probes (they are diagnostics, and skipping them makes the run incomparable)")
    p_matrix.add_argument("--mos-device", default="cpu", help="device for the UTMOS22 predictor")

    p_rescore = sub.add_parser("rescore", help="re-score a run's stored hypotheses under a normalization version")
    p_rescore.add_argument("run_dir", nargs="?", help="run directory containing run.json and manifest.jsonl")
    p_rescore.add_argument("--from-db", action="store_true", help="re-score every stored row from the database itself")
    p_rescore.add_argument("--db", help="database for --from-db; default eval/db/results.jsonl")
    p_rescore.add_argument("--dry-run", action="store_true", help="with --from-db: print per-cell effects, write nothing")
    p_rescore.add_argument("--normalization-version", required=True)

    p_transcribe = sub.add_parser("transcribe", help="transcribe a run's stored audio for ingest-asr")
    p_transcribe.add_argument("run_dir", help="run directory containing manifest.jsonl and audio/")
    p_transcribe.add_argument("--asr", required=True, help="ASR backend, e.g. qwen3:0.6b")
    p_transcribe.add_argument("--out", help="default RUN_DIR/transcripts-BACKEND.jsonl")

    p_ingest = sub.add_parser("ingest-asr", help="score externally produced transcripts (e.g. remote ASR lane) into the db")
    p_ingest.add_argument("run_dir", help="run directory containing run.json and manifest.jsonl")
    p_ingest.add_argument("transcripts", help="transcripts.jsonl mapping utterance_id to hypothesis")
    p_ingest.add_argument("--backend", required=True, help="metric suffix, e.g. qwen3-asr-0.6b")
    p_ingest.add_argument("--normalization-version")

    p_gate = sub.add_parser("gate", help="strictly gate a matrix summary")
    p_gate.add_argument("summary", help="run directory or summary.json path")
    p_gate.add_argument("--max-mean-error", type=float)
    p_gate.add_argument("--max-category-error", type=float)
    p_gate.add_argument("--max-worst-error", type=float)
    p_gate.add_argument("--min-utterances", type=int, default=1)

    p_listener = sub.add_parser(
        "listener", help="build and score the paired listener-preference instrument"
    )
    lsub = p_listener.add_subparsers(dest="action", required=True)

    p_build = lsub.add_parser("build", help="synthesize both sides and write a runnable instrument")
    p_build.add_argument("--lang", required=True, choices=list(GATING_LANGUAGES))
    p_build.add_argument("--baseline", help="baseline pack; defaults to the released pack for the language")
    p_build.add_argument("--candidate", required=True, help="candidate pack directory or language code")
    p_build.add_argument("--out", type=Path, required=True, help="output directory for the instrument")
    p_build.add_argument("--suite", default="plain")
    p_build.add_argument("--count", type=int, default=PAIRS_PER_LISTENER)
    p_build.add_argument("--seed", type=int, default=7)
    p_build.add_argument("--baseline-voice")
    p_build.add_argument("--candidate-voice")
    p_build.add_argument("--title")

    p_score_listener = lsub.add_parser("score", help="score listener answers and apply the shipping gate")
    p_score_listener.add_argument(
        "--instrument", type=Path, action="append", required=True, help="one per language"
    )
    p_score_listener.add_argument("--responses", nargs="+", type=Path, required=True)
    p_score_listener.add_argument("--out", type=Path)
    p_score_listener.add_argument("--gate", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "listener":
        if args.action == "build":
            from ttseval.listener_runner import main as build_main

            return build_main(
                [
                    "--lang",
                    args.lang,
                    "--candidate",
                    args.candidate,
                    "--out",
                    str(args.out),
                    "--suite",
                    args.suite,
                    "--count",
                    str(args.count),
                    "--seed",
                    str(args.seed),
                    *([ "--baseline", args.baseline ] if args.baseline else []),
                    *([ "--baseline-voice", args.baseline_voice ] if args.baseline_voice else []),
                    *([ "--candidate-voice", args.candidate_voice ] if args.candidate_voice else []),
                    *([ "--title", args.title ] if args.title else []),
                ]
            )
        from ttseval.listener_analysis import main as score_main

        score_argv: list[str] = []
        for instrument in args.instrument:
            score_argv += ["--instrument", str(instrument)]
        score_argv += ["--responses", *(str(p) for p in args.responses)]
        if args.out:
            score_argv += ["--out", str(args.out)]
        if args.gate:
            score_argv.append("--gate")
        return score_main(score_argv)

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
        value = error_rate(args.reference, args.hypothesis, args.lang, version=args.normalization_version)
        print(f"{metric_name(args.lang)}: {value:.4f}")
        print(f"normalized ref: {normalize(args.reference, args.lang, args.normalization_version)}")
        print(f"normalized hyp: {normalize(args.hypothesis, args.lang, args.normalization_version)}")
        return 0

    if args.command == "matrix":
        from ttseval.matrix import new_run_id, run_matrix
        from ttseval.report import DEFAULT_RUNS_DIR
        from ttseval.synth.base import load_synthesizer

        synth = load_synthesizer(args.synth)
        run_id = args.run_id or new_run_id(synth.name)
        if args.no_artifacts:
            out_dir = None
        elif args.out_dir:
            out_dir = Path(args.out_dir)
        else:
            out_dir = DEFAULT_RUNS_DIR / run_id
        summary = run_matrix(
            synth,
            langs=args.lang,
            asr_names=args.asr or ["whisper"],
            runtime=args.runtime,
            hardware=args.hardware,
            checkpoint=args.checkpoint,
            quantization=args.quantization,
            seed=args.seed,
            max_utterances=args.max_utterances,
            audio_dir=Path(args.audio_dir) if args.audio_dir else None,
            out_dir=out_dir,
            run_id=run_id,
            normalization_version=args.normalization_version,
            suite_name=args.suite,
            naturalness=not args.no_naturalness,
            mos_device=args.mos_device,
        )
        print(f"run_id: {summary['run_id']}")
        for lang, lang_summary in summary["languages"].items():
            for metric, agg in lang_summary["metrics"].items():
                print(f"{synth.name} {lang} {metric}: {agg['mean']:.4f} (n={agg['n']}, max={agg['max']:.4f})")
            for metric, agg in lang_summary.get("naturalness", {}).items():
                print(f"{synth.name} {lang} {metric}: {agg['mean']:.4f} (n={agg['n']}) [diagnostic]")
        if out_dir:
            print(f"evidence: {out_dir}")
        return 0

    if args.command == "rescore":
        from ttseval.rescore import rescore_from_db, rescore_run

        if bool(args.run_dir) == args.from_db:
            parser.error("rescore needs exactly one of run_dir or --from-db")
        if (args.db or args.dry_run) and not args.from_db:
            parser.error("--db and --dry-run only apply to --from-db")
        if args.from_db:
            summary = rescore_from_db(
                args.normalization_version, db=Path(args.db) if args.db else None, dry_run=args.dry_run
            )
            for c in summary["cells"]:
                print(
                    f"{c['run_id']} {c['model']} {c['lang']} {c['metric']}: "
                    f"{c['old_mean']:.4f} -> {c['new_mean']:.4f} (n={c['n']}, changed={c['changed']})"
                )
            verb = "would be appended" if args.dry_run else "appended"
            print(f"utterance rows {verb}: {summary['utterance_rows']} (+{summary['reasserted_rows']} re-asserted)")
            print(f"already at {args.normalization_version}: {summary['already_present']}")
            if summary["skipped_no_text"]:
                print(f"skipped, no stored text: {summary['skipped_no_text']}")
            return 0
        summary = rescore_run(Path(args.run_dir), normalization_version=args.normalization_version)
        print(f"run_id: {summary['run_id']}")
        print(f"normalization_version: {summary['normalization_version']} (from {summary['rescored_from_version']})")
        print(f"utterance rows appended: {summary['utterance_rows']}")
        for lang, metrics in summary["languages"].items():
            for metric, agg in metrics.items():
                print(f"{lang} {metric}: {agg['mean']:.4f} (n={agg['n']}, max={agg['max']:.4f})")
        return 0

    if args.command == "transcribe":
        from ttseval.transcribe import transcribe_run

        out, count = transcribe_run(Path(args.run_dir), args.asr, Path(args.out) if args.out else None)
        print(f"transcripts: {out} ({count} utterances)")
        return 0

    if args.command == "ingest-asr":
        from ttseval.ingest import ingest_transcripts

        summary = ingest_transcripts(
            Path(args.run_dir),
            Path(args.transcripts),
            backend=args.backend,
            normalization_version=args.normalization_version,
        )
        print(f"run_id: {summary['run_id']}")
        print(f"backend: {summary['backend']}  normalization_version: {summary['normalization_version']}")
        print(f"utterance rows appended: {summary['utterance_rows']} (matched {summary['matched']})")
        if summary["missing_in_transcripts"]:
            print(f"missing transcripts: {summary['missing_in_transcripts']}")
        if summary["extra_in_transcripts"]:
            print(f"extra transcripts ignored: {summary['extra_in_transcripts']}")
        for lang, metrics in summary["languages"].items():
            for metric, agg in metrics.items():
                print(f"{lang} {metric}: {agg['mean']:.4f} (n={agg['n']}, max={agg['max']:.4f})")
        return 0

    if args.command == "gate":
        from ttseval.gate import evaluate_gate, load_summary

        try:
            summary = load_summary(Path(args.summary))
            result = evaluate_gate(
                summary,
                max_mean_error=args.max_mean_error,
                max_category_error=args.max_category_error,
                max_worst_error=args.max_worst_error,
                min_utterances=args.min_utterances,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(f"gate operational error: {exc}", file=sys.stderr)
            return 2
        print(f"run_id: {summary.get('run_id', 'unknown')}")
        print(f"checked metrics: {result.checked_metrics}")
        if result.passed:
            print("gate: pass")
            return 0
        print("gate: fail")
        for failure in result.failures:
            print(f"- {failure}")
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
