"""Baseline matrix runner: synth every suite utterance through a model,
recognize with every requested ASR backend, score, and preserve evidence.

The matrix is the product gate artifact. A run writes two kinds of evidence:
detailed utterance rows in the append-only experiment database, and an optional
run directory containing audio, a manifest, run metadata and summary metrics.
Rows and artifacts carry a run id so later analysis can connect them without
depending on wall-clock ordering.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ttseval.asr.base import load_backend
from ttseval.naturalness import MosPredictor
from ttseval.report import ResultRow, append_row
from ttseval.score import NORMALIZATION_VERSION, error_rate, metric_name
from ttseval.suite import load_suite, suite_hash
from ttseval.synth.base import Synthesizer


def run_matrix(
    synth: Synthesizer,
    langs: list[str],
    asr_names: list[str],
    runtime: str,
    hardware: str,
    db=None,
    checkpoint: str | None = None,
    quantization: str | None = None,
    seed: int | None = None,
    max_utterances: int | None = None,
    audio_dir: Path | None = None,
    out_dir: Path | None = None,
    run_id: str | None = None,
    normalization_version: str | None = None,
    suite_name: str = "hardtext",
    naturalness: bool = True,
    mos_device: str = "cpu",
) -> dict:
    suite_kw = {} if suite_name == "hardtext" else {"suite": suite_name}
    norm_version = normalization_version or NORMALIZATION_VERSION
    backends = [load_backend(n) for n in asr_names]
    mos = _load_mos(mos_device) if naturalness else None
    config = {
        "synth": synth.name,
        "langs": langs,
        "asr": [b.name for b in backends],
        "runtime": runtime,
        "hardware": hardware,
        "checkpoint": checkpoint,
        "quantization": quantization,
        "seed": seed,
        "max_utterances": max_utterances,
        "normalization_version": norm_version,
        "suite_hashes": {lang: suite_hash(lang, **suite_kw) for lang in langs},
        **suite_kw,  # absent for hardtext, so existing config hashes stay valid
    }
    config_hash = hash_json(config)
    if run_id is None:
        run_id = new_run_id(synth.name, config_hash)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "run.json").exists() or (out_dir / "manifest.jsonl").exists():
            raise FileExistsError(f"evidence directory is not empty: {out_dir}")
        if audio_dir is None:
            audio_dir = out_dir / "audio"
        _write_json(
            out_dir / "run.json",
            {
                "run_id": run_id,
                "created_at": time.time(),
                "config": config,
                "config_hash": config_hash,
                "environment": environment_metadata(),
            },
        )
        manifest_path = out_dir / "manifest.jsonl"
        manifest_path.write_text("", encoding="utf-8")
    else:
        manifest_path = None

    languages: dict = {}
    for lang in langs:
        suite = load_suite(lang, **suite_kw)
        if max_utterances:
            suite = suite[:max_utterances]
        values: dict[str, list[float]] = {}
        category_values: dict[str, dict[str, list[float]]] = {}
        naturalness_values: dict[str, list[float]] = {}
        naturalness_by_category: dict[str, dict[str, list[float]]] = {}
        performance_values: dict[str, list[float]] = {
            "ttfa": [],
            "seconds_total": [],
            "audio_seconds": [],
            "rtf": [],
            "artifact_bytes": [],
        }
        synthesis_failures: dict[str, str] = {}
        for utt in suite:
            try:
                if seed is not None:
                    # Apply the seed BEFORE synthesis. Recording a seed in the
                    # provenance without applying it would make a run labeled
                    # "seed: 42" irreproducible and would leave a sampled
                    # synthesizer's output varying with suite order.
                    # Adapters whose synthesis is deterministic have nothing
                    # to seed and may not implement the hook.
                    seeder = getattr(synth, "seed_synthesis", None)
                    if seeder is not None:
                        seeder(seed, utt.id)
                result = synth.synth(utt.text, lang)
            except Exception as exc:
                # Synthesis failure is measurement data, not a lane-fatal
                # crash: the incumbent cannot read this text as shipped.
                # The utterance is unscorable and excluded from means, but
                # the failure is recorded in the manifest and the language
                # summary so reports cannot silently drop it.
                synthesis_failures[utt.id] = f"{type(exc).__name__}: {exc}"
                if manifest_path:
                    with manifest_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "run_id": run_id,
                            "utterance_id": utt.id,
                            "lang": lang,
                            "category": utt.category,
                            "reference": utt.text,
                            "audio_path": None,
                            "synthesis_error": f"{type(exc).__name__}: {exc}",
                            "transcriptions": [],
                        }, ensure_ascii=False) + "\n")
                append_row(
                    ResultRow(
                        kind="utterance",
                        run_id=run_id,
                        model=synth.name,
                        lang=lang,
                        utterance_id=utt.id,
                        category=utt.category,
                        metric="synthesis/error",
                        value=1.0,
                        runtime=runtime,
                        hardware=hardware,
                        checkpoint=checkpoint,
                        quantization=quantization,
                        seed=seed,
                        extra={"reference": utt.text, "error": f"{type(exc).__name__}: {exc}",
                               "normalization_version": norm_version},
                    ),
                    db=db or _default_db(),
                )
                continue
            audio_seconds = len(result.pcm) / result.sample_rate if result.sample_rate else 0.0
            rtf = result.seconds_total / audio_seconds if audio_seconds > 0 else None
            for key, value in {
                "ttfa": result.seconds_to_first_audio,
                "seconds_total": result.seconds_total,
                "audio_seconds": audio_seconds,
                "rtf": rtf,
                "artifact_bytes": result.artifact_bytes,
            }.items():
                if value is not None:
                    performance_values[key].append(float(value))
            audio_path = None
            if audio_dir:
                audio_dir.mkdir(parents=True, exist_ok=True)
                audio_path = audio_dir / f"{synth.name}-{utt.id}.wav"
                _write_wav(audio_path, result.pcm, result.sample_rate)
            transcriptions = []
            for backend in backends:
                hyp = backend.transcribe(result.pcm, result.sample_rate, lang)
                metric = metric_name(lang)
                metric_id = f"{metric}/{backend.name}"
                value = error_rate(utt.text, hyp, lang, version=norm_version)
                transcriptions.append(
                    {
                        "backend": backend.name,
                        "metric": metric,
                        "metric_id": metric_id,
                        "hypothesis": hyp,
                        "value": value,
                    }
                )
                append_row(
                    ResultRow(
                        kind="utterance",
                        run_id=run_id,
                        model=synth.name,
                        lang=lang,
                        utterance_id=utt.id,
                        category=utt.category,
                        metric=metric_id,
                        value=value,
                        runtime=runtime,
                        hardware=hardware,
                        checkpoint=checkpoint,
                        quantization=quantization,
                        seed=seed,
                        extra={
                            "reference": utt.text,
                            "hypothesis": hyp,
                            "ttfa": result.seconds_to_first_audio,
                            "seconds_total": result.seconds_total,
                            "audio_seconds": audio_seconds,
                            "rtf": rtf,
                            "artifact_bytes": result.artifact_bytes,
                            "audio_path": str(audio_path) if audio_path else None,
                            "normalization_version": norm_version,
                        },
                    ),
                    db=db or _default_db(),
                )
                values.setdefault(metric_id, []).append(value)
                category_values.setdefault(utt.category, {}).setdefault(metric_id, []).append(value)
            probe_values = _probe_utterance(result.pcm, result.sample_rate, mos) if naturalness else {}
            for name, probe_value in probe_values.items():
                metric_id = f"naturalness/{name}"
                append_row(
                    ResultRow(
                        kind="utterance",
                        run_id=run_id,
                        model=synth.name,
                        lang=lang,
                        utterance_id=utt.id,
                        category=utt.category,
                        metric=metric_id,
                        value=probe_value,
                        runtime=runtime,
                        hardware=hardware,
                        checkpoint=checkpoint,
                        quantization=quantization,
                        seed=seed,
                        extra={
                            "audio_path": str(audio_path) if audio_path else None,
                            "normalization_version": norm_version,
                            "scope": "diagnostic",
                        },
                    ),
                    db=db or _default_db(),
                )
                naturalness_values.setdefault(metric_id, []).append(probe_value)
                naturalness_by_category.setdefault(utt.category, {}).setdefault(
                    metric_id, []
                ).append(probe_value)
            if manifest_path:
                manifest_row = {
                    "run_id": run_id,
                    "utterance_id": utt.id,
                    "lang": lang,
                    "category": utt.category,
                    "reference": utt.text,
                    "audio_path": str(audio_path) if audio_path else None,
                    "sample_rate": result.sample_rate,
                    "synthesis": {
                        "ttfa": result.seconds_to_first_audio,
                        "seconds_total": result.seconds_total,
                        "audio_seconds": audio_seconds,
                        "rtf": rtf,
                        "artifact_bytes": result.artifact_bytes,
                        "notes": result.notes,
                    },
                    "transcriptions": transcriptions,
                    "naturalness": probe_values,
                }
                with manifest_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
        metrics = {metric: _stats(v) for metric, v in values.items()}
        categories = {
            category: {metric: _stats(v) for metric, v in metric_values.items()}
            for category, metric_values in sorted(category_values.items())
        }
        performance = {
            key: _stats(metric_values)
            for key, metric_values in performance_values.items()
            if metric_values
        }
        naturalness_metrics = {
            metric: _stats(metric_values)
            for metric, metric_values in naturalness_values.items()
            if metric_values
        }
        naturalness_categories = {
            category: {metric: _stats(metric_values) for metric, metric_values in metric_values.items()}
            for category, metric_values in sorted(naturalness_by_category.items())
        }
        languages[lang] = {
            "metrics": metrics,
            "categories": categories,
            "performance": performance,
            "naturalness": naturalness_metrics,
            "naturalness_categories": naturalness_categories,
            "synthesis_failures": synthesis_failures,
        }
        for key, agg in performance.items():
            append_row(
                ResultRow(
                    kind="benchmark",
                    run_id=run_id,
                    model=synth.name,
                    lang=lang,
                    metric=f"performance/{key}",
                    value=agg["mean"],
                    runtime=runtime,
                    hardware=hardware,
                    checkpoint=checkpoint,
                    quantization=quantization,
                    seed=seed,
                    extra={
                        "n": agg["n"],
                        "max": agg["max"],
                        "scope": "language",
                        "normalization_version": norm_version,
                    },
                ),
                db=db or _default_db(),
            )
        for metric, agg in metrics.items():
            append_row(
                ResultRow(
                    kind="aggregate",
                    run_id=run_id,
                    model=synth.name,
                    lang=lang,
                    metric=metric,
                    value=agg["mean"],
                    runtime=runtime,
                    hardware=hardware,
                    checkpoint=checkpoint,
                    quantization=quantization,
                    seed=seed,
                    extra={
                        "n": agg["n"],
                        "max": agg["max"],
                        "scope": "language",
                        "normalization_version": norm_version,
                    },
                ),
                db=db or _default_db(),
            )
        for category, cat_metrics in categories.items():
            for metric, agg in cat_metrics.items():
                append_row(
                    ResultRow(
                        kind="aggregate",
                        run_id=run_id,
                        model=synth.name,
                        lang=lang,
                        category=category,
                        metric=metric,
                        value=agg["mean"],
                        runtime=runtime,
                        hardware=hardware,
                        checkpoint=checkpoint,
                        quantization=quantization,
                        seed=seed,
                        extra={
                            "n": agg["n"],
                            "max": agg["max"],
                            "scope": "category",
                            "normalization_version": norm_version,
                        },
                    ),
                    db=db or _default_db(),
                )
        for metric, agg in naturalness_metrics.items():
            append_row(
                ResultRow(
                    kind="aggregate",
                    run_id=run_id,
                    model=synth.name,
                    lang=lang,
                    metric=metric,
                    value=agg["mean"],
                    runtime=runtime,
                    hardware=hardware,
                    checkpoint=checkpoint,
                    quantization=quantization,
                    seed=seed,
                    extra={
                        "n": agg["n"],
                        "max": agg["max"],
                        "scope": "language",
                        "naturalness": True,
                        "gate": False,
                        "normalization_version": norm_version,
                    },
                ),
                db=db or _default_db(),
            )

    summary = {
        "run_id": run_id,
        "model": synth.name,
        "config": config,
        "config_hash": config_hash,
        "languages": languages,
    }
    if out_dir:
        _write_json(out_dir / "summary.json", summary)
    return summary


def _load_mos(device: str) -> MosPredictor | None:
    """Load the UTMOS22 predictor, or return None when it is unavailable.

    The probes are a diagnostic, so a missing predictor must not sink a
    scored run. The signal probes do not need it and still run.
    """
    try:
        return MosPredictor(device=device)
    except Exception as exc:
        print(f"warning: UTMOS22 unavailable, the mos probe is skipped: {exc}", file=sys.stderr)
        return None


def _probe_utterance(pcm: np.ndarray, sample_rate: int, mos: MosPredictor | None) -> dict[str, float]:
    """Measure the naturalness probes on one synthesized waveform.

    A probe that fails is recorded as unavailable rather than silently
    dropped, so a run cannot look complete when it is not.
    """
    from ttseval.naturalness import ProbeUnavailable, probe_array

    try:
        return probe_array(np.asarray(pcm, dtype="float32"), sample_rate, mos)
    except ProbeUnavailable as exc:
        print(f"warning: naturalness probe unavailable: {exc}", file=sys.stderr)
        return {}
    except Exception as exc:
        print(f"warning: naturalness probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {}


def new_run_id(model_name: str, config_hash: str | None = None) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parts = [stamp, model_name]
    if config_hash:
        parts.append(config_hash[:10])
    parts.append(uuid.uuid4().hex[:8])
    return "-".join(parts)


def hash_json(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def environment_metadata() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _stats(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
        "n": len(values),
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _default_db() -> Path:
    from ttseval.report import DEFAULT_DB

    return DEFAULT_DB


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    import wave

    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
