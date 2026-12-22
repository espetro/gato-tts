"""Ingest externally produced transcripts into the experiment database.

The remote ASR lane (Kaggle GPU kernel) writes transcripts.jsonl mapping
utterance_id to hypothesis text. This module joins those hypotheses to the
run's stored manifest (reference, category, lang, synthesis timing) and
appends scored rows through the same ResultRow/append_row path the matrix
uses, under the same run_id. Nothing is recomputed outside the harness:
error_rate with the requested normalization version decides every value.
"""

from __future__ import annotations

import json
from pathlib import Path

from ttseval.matrix import _stats
from ttseval.report import ResultRow, append_row
from ttseval.score import NORMALIZATION_VERSION, error_rate, metric_name
from ttseval.rescore import _default_db


def load_transcripts(path: Path) -> dict[str, dict]:
    transcripts = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            transcripts[row["utterance_id"]] = row
    return transcripts


def ingest_transcripts(
    run_dir: Path,
    transcripts_path: Path,
    backend: str,
    normalization_version: str | None = None,
    db=None,
) -> dict:
    """Score external hypotheses against a run's manifest and append rows.

    `backend` is the metric suffix, e.g. "qwen3-asr-0.6b", producing metric
    ids like "wer/qwen3-asr-0.6b". Rows are appended, never rewritten; a
    second ingest of the same backend simply adds another generation of
    rows, same as rescore.
    """
    norm_version = normalization_version or NORMALIZATION_VERSION
    run_path = run_dir if run_dir.is_file() else run_dir / "run.json"
    manifest_path = (
        run_dir / "manifest.jsonl" if run_dir.is_dir() else run_dir.parent / "manifest.jsonl"
    )
    run = json.loads(run_path.read_text(encoding="utf-8"))
    config = run["config"]

    transcripts = load_transcripts(Path(transcripts_path))
    manifest_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    matched_ids = {m["utterance_id"] for m in manifest_rows} & set(transcripts)
    missing = sorted(set(m["utterance_id"] for m in manifest_rows) - set(transcripts))
    extra_transcripts = sorted(set(transcripts) - {m["utterance_id"] for m in manifest_rows})

    lang_values: dict[tuple[str, str], list[float]] = {}
    cat_values: dict[tuple[str, str, str], list[float]] = {}
    count = 0

    for m in manifest_rows:
        utt_id = m["utterance_id"]
        if utt_id not in transcripts:
            continue
        t = transcripts[utt_id]
        hypothesis = t.get("hypothesis", "")
        lang = m["lang"]
        value = error_rate(m["reference"], hypothesis, lang, version=norm_version)
        metric_id = f"{metric_name(lang)}/{backend}"
        synthesis = m.get("synthesis", {})
        append_row(
            ResultRow(
                kind="utterance",
                run_id=m["run_id"],
                model=config["synth"],
                lang=lang,
                utterance_id=utt_id,
                category=m["category"],
                metric=metric_id,
                value=value,
                runtime=config.get("runtime"),
                hardware=config.get("hardware"),
                checkpoint=config.get("checkpoint"),
                quantization=config.get("quantization"),
                seed=config.get("seed"),
                extra={
                    "reference": m["reference"],
                    "hypothesis": hypothesis,
                    "ttfa": synthesis.get("ttfa"),
                    "seconds_total": synthesis.get("seconds_total"),
                    "audio_seconds": synthesis.get("audio_seconds"),
                    "rtf": synthesis.get("rtf"),
                    "artifact_bytes": synthesis.get("artifact_bytes"),
                    "audio_path": m.get("audio_path"),
                    "normalization_version": norm_version,
                    "asr_backend": backend,
                    "transcript_source": str(Path(transcripts_path).name),
                },
            ),
            db=db or _default_db(),
        )
        count += 1
        lang_values.setdefault((lang, metric_id), []).append(value)
        cat_values.setdefault((lang, m["category"], metric_id), []).append(value)

    for (lang, metric_id), values in sorted(lang_values.items()):
        agg = _stats(values)
        append_row(
            ResultRow(
                kind="aggregate",
                run_id=run["run_id"],
                model=config["synth"],
                lang=lang,
                metric=metric_id,
                value=agg["mean"],
                runtime=config.get("runtime"),
                hardware=config.get("hardware"),
                checkpoint=config.get("checkpoint"),
                quantization=config.get("quantization"),
                seed=config.get("seed"),
                extra={
                    "n": agg["n"],
                    "max": agg["max"],
                    "scope": "language",
                    "normalization_version": norm_version,
                    "asr_backend": backend,
                },
            ),
            db=db or _default_db(),
        )

    for (lang, category, metric_id), values in sorted(cat_values.items()):
        agg = _stats(values)
        append_row(
            ResultRow(
                kind="aggregate",
                run_id=run["run_id"],
                model=config["synth"],
                lang=lang,
                category=category,
                metric=metric_id,
                value=agg["mean"],
                runtime=config.get("runtime"),
                hardware=config.get("hardware"),
                checkpoint=config.get("checkpoint"),
                quantization=config.get("quantization"),
                seed=config.get("seed"),
                extra={
                    "n": agg["n"],
                    "max": agg["max"],
                    "scope": "category",
                    "normalization_version": norm_version,
                    "asr_backend": backend,
                },
            ),
            db=db or _default_db(),
        )

    return {
        "run_id": run["run_id"],
        "backend": backend,
        "normalization_version": norm_version,
        "utterance_rows": count,
        "matched": len(matched_ids),
        "missing_in_transcripts": missing,
        "extra_in_transcripts": extra_transcripts,
        "languages": {
            lang: {metric_id: _stats(values) for (l, metric_id), values in lang_values.items() if l == lang}
            for lang in {l for l, _ in lang_values}
        },
    }
