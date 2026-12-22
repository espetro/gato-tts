"""Re-score a completed matrix run under a different normalization version.

Normalization versions are append-only: v1 rows in the experiment database
are never rewritten. Rescoring reads the stored manifest (references and ASR
hypotheses, no audio needed) and appends new utterance and aggregate rows
carrying the new `normalization_version`. Rows keep the original run_id so
the audio evidence in the run directory still resolves; the version in
`extra` is what distinguishes scoring generations.

`rescore_from_db` does the same from the database alone, for every run at once:
many lanes (externally transcribed ASR) have no hypotheses in the manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from ttseval.matrix import _stats
from ttseval.report import ResultRow, append_row, load_rows
from ttseval.score import NORMALIZATION_VERSION, error_rate, normalize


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


def rescore_from_db(normalization_version: str, db: Path | None = None, dry_run: bool = False) -> dict:
    """Append rows at `normalization_version` for every stored (run, utterance, metric).

    The gate keeps the newest row per (model, lang, metric, utterance_id) whatever
    its run, so runs are processed in their original time order. If a later run
    already has rows at the target version, its row is appended again after the
    older runs' rows so it stays current. Keys already at the target version are
    skipped, which makes a second invocation a no-op.
    """
    db = db or _default_db()
    rows = load_rows(db)

    run_time: dict[str, float] = {}
    for r in rows:
        ts = r.get("timestamp", 0.0)
        run_time[r.get("run_id")] = min(ts, run_time.get(r.get("run_id"), ts))

    def key(r: dict) -> tuple:
        return (r.get("run_id"), r["lang"], r.get("utterance_id"), r.get("metric"))

    def dedup_key(r: dict) -> tuple:
        return (r["model"], r["lang"], r.get("metric"), r.get("utterance_id"))

    source: dict[tuple, dict] = {}
    done: dict[tuple, dict] = {}
    skipped_no_text = 0
    for r in sorted(rows, key=lambda r: r.get("timestamp", 0.0)):
        if r.get("kind") != "utterance":
            continue
        extra = r.get("extra", {})
        if extra.get("normalization_version") == normalization_version:
            done[key(r)] = r
        elif "reference" in extra and "hypothesis" in extra:
            source[key(r)] = r
        else:
            skipped_no_text += 1

    pending = sorted(
        (r for k, r in source.items() if k not in done),
        key=lambda r: (run_time[r.get("run_id")], r.get("run_id") or ""),
    )
    # score everything first: a failure must not leave half a backfill behind
    scored = []
    for r in pending:
        extra = r["extra"]
        value = error_rate(extra["reference"], extra["hypothesis"], r["lang"], version=normalization_version)
        new_extra = {
            **extra,
            "normalization_version": normalization_version,
            "rescored_from_version": extra.get("normalization_version"),
        }
        scored.append((r, value, new_extra))

    cells: dict[tuple, list[tuple[float, float, bool]]] = {}
    for r, value, new_extra in scored:
        normalized = [
            [normalize(r["extra"][k], r["lang"], v) for k in ("reference", "hypothesis")]
            for v in (r["extra"].get("normalization_version"), normalization_version)
        ]
        cells.setdefault((r.get("run_id"), r["model"], r["lang"], r["metric"]), []).append(
            (r["value"], value, normalized[0] != normalized[1])
        )
    summary = {
        "normalization_version": normalization_version,
        "dry_run": dry_run,
        "utterance_rows": len(scored),
        "already_present": len(done),
        "skipped_no_text": skipped_no_text,
        "reasserted_rows": 0,
        "cells": [
            {
                "run_id": run_id,
                "model": model,
                "lang": lang,
                "metric": metric,
                "n": len(v),
                "changed": sum(c for _, _, c in v),
                "old_mean": sum(o for o, _, _ in v) / len(v),
                "new_mean": sum(n for _, n, _ in v) / len(v),
            }
            for (run_id, model, lang, metric), v in cells.items()
        ],
    }

    # rows of later runs that the appended older rows would otherwise supersede
    appended_newest: dict[tuple, float] = {}
    for r, _, _ in scored:
        k = dedup_key(r)
        appended_newest[k] = max(run_time[r.get("run_id")], appended_newest.get(k, 0.0))
    current: dict[tuple, dict] = {}
    for r in sorted(done.values(), key=lambda r: (run_time[r.get("run_id")], r.get("timestamp", 0.0))):
        current[dedup_key(r)] = r
    reassert = [
        r for k, r in current.items() if k in appended_newest and run_time[r.get("run_id")] > appended_newest[k]
    ]
    summary["reasserted_rows"] = len(reassert)

    if dry_run:
        return summary

    def carried(r: dict) -> dict:
        names = ("model", "lang", "run_id", "runtime", "hardware", "checkpoint", "quantization", "seed")
        return {name: r.get(name) for name in names}

    for r, value, new_extra in scored:
        append_row(
            ResultRow(
                kind="utterance",
                utterance_id=r.get("utterance_id"),
                category=r.get("category"),
                metric=r["metric"],
                value=value,
                extra=new_extra,
                **carried(r),
            ),
            db=db,
        )
    for r in reassert:
        append_row(
            ResultRow(
                kind="utterance",
                utterance_id=r.get("utterance_id"),
                category=r.get("category"),
                metric=r["metric"],
                value=r["value"],
                extra=r["extra"],
                **carried(r),
            ),
            db=db,
        )

    # aggregates cover the whole run at the target version, including earlier rows
    at_target = {k: (r, r["value"]) for k, r in done.items()}
    at_target.update({key(r): (r, value) for r, value, _ in scored})
    touched = {r.get("run_id") for r, _, _ in scored}
    groups: dict[tuple, list[tuple[dict, float]]] = {}
    for r, value in at_target.values():
        if r.get("run_id") not in touched:
            continue
        for category in (None, r.get("category")):
            groups.setdefault((r.get("run_id"), r["lang"], r["metric"], category), []).append((r, value))
    for (run_id, lang, metric, category), members in sorted(
        groups.items(), key=lambda g: (run_time[g[0][0]], g[0][1], g[0][2], g[0][3] or "")
    ):
        first = members[0][0]
        agg = _stats([value for _, value in members])
        sources = sorted(
            {str(source[key(r)]["extra"].get("normalization_version")) for r, _ in members if key(r) in source}
        )
        append_row(
            ResultRow(
                kind="aggregate",
                category=category,
                metric=metric,
                value=agg["mean"],
                extra={
                    "n": agg["n"],
                    "max": agg["max"],
                    "scope": "category" if category else "language",
                    "normalization_version": normalization_version,
                    "rescored_from_version": ",".join(sources),
                },
                **carried(first),
            ),
            db=db,
        )
    return summary


def _default_db() -> Path:
    from ttseval.report import DEFAULT_DB

    return DEFAULT_DB
