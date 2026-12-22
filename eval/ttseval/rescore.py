"""Re-score a completed matrix run under a different normalization version.

Normalization versions are append-only: v1 rows in the experiment database
are never rewritten. Rescoring reads the stored manifest (references and ASR
hypotheses, no audio needed) and appends new utterance and aggregate rows
carrying the new `normalization_version`. Rows keep the original run_id so
the audio evidence in the run directory still resolves; the version in
`extra` is what distinguishes scoring generations.
"""

from __future__ import annotations

import json
from pathlib import Path

from ttseval.matrix import _stats
from ttseval.report import ResultRow, append_row
from ttseval.score import NORMALIZATION_VERSION, error_rate


def rescore_run(run_dir: Path, normalization_version: str | None = None, db=None) -> dict:
    norm_version = normalization_version or NORMALIZATION_VERSION
    run_path = run_dir if run_dir.is_file() else run_dir / "run.json"
    manifest_path = run_dir / "manifest.jsonl" if run_dir.is_dir() else run_dir.parent / "manifest.jsonl"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    config = run["config"]
    source_version = config.get("normalization_version")

    utterance_values: dict[tuple[str, str, str], list[float]] = {}
    count = 0

    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            synthesis = m.get("synthesis", {})
            audio_seconds = synthesis.get("audio_seconds")
            rtf = synthesis.get("rtf")
            for t in m["transcriptions"]:
                value = error_rate(
                    m["reference"], t["hypothesis"], m["lang"], version=norm_version
                )
                append_row(
                    ResultRow(
                        kind="utterance",
                        run_id=m["run_id"],
                        model=config["synth"],
                        lang=m["lang"],
                        utterance_id=m["utterance_id"],
                        category=m["category"],
                        metric=t["metric_id"],
                        value=value,
                        runtime=config.get("runtime"),
                        hardware=config.get("hardware"),
                        checkpoint=config.get("checkpoint"),
                        quantization=config.get("quantization"),
                        seed=config.get("seed"),
                        extra={
                            "reference": m["reference"],
                            "hypothesis": t["hypothesis"],
                            "ttfa": synthesis.get("ttfa"),
                            "seconds_total": synthesis.get("seconds_total"),
                            "audio_seconds": audio_seconds,
                            "rtf": rtf,
                            "artifact_bytes": synthesis.get("artifact_bytes"),
                            "audio_path": m.get("audio_path"),
                            "normalization_version": norm_version,
                            "rescored_from_version": source_version,
                        },
                    ),
                    db=db or _default_db(),
                )
                count += 1
                utterance_values.setdefault(
                    (m["lang"], m["category"], t["metric_id"]), []
                ).append(value)

    # language-scope aggregates
    lang_values: dict[tuple[str, str], list[float]] = {}
    cat_values: dict[tuple[str, str, str], list[float]] = {}
    for (lang, category, metric_id), values in utterance_values.items():
        lang_values.setdefault((lang, metric_id), []).extend(values)
        cat_values.setdefault((lang, category, metric_id), []).extend(values)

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
                    "rescored_from_version": source_version,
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
                    "rescored_from_version": source_version,
                },
            ),
            db=db or _default_db(),
        )

    return {
        "run_id": run["run_id"],
        "normalization_version": norm_version,
        "rescored_from_version": source_version,
        "utterance_rows": count,
        "languages": {
            lang: {
                metric_id: _stats(values)
                for (l, metric_id), values in lang_values.items()
                if l == lang
            }
            for lang in {l for l, _ in lang_values}
        },
    }


def _default_db() -> Path:
    from ttseval.report import DEFAULT_DB

    return DEFAULT_DB
