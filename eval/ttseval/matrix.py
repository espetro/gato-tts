"""Baseline matrix runner: synth every suite utterance through a model,
recognize with every requested ASR backend, score, and append rows.

The matrix is the product gate artifact. A run is resumable by design:
rows are appended as they complete, and rerunning the same configuration
is idempotent at the analysis layer because rows carry model, runtime,
checkpoint and seed.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ttseval.asr.base import load_backend
from ttseval.report import ResultRow, append_row
from ttseval.score import error_rate, metric_name
from ttseval.suite import load_suite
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
) -> dict:
    backends = [load_backend(n) for n in asr_names]
    summary: dict = {}
    for lang in langs:
        suite = load_suite(lang)
        if max_utterances:
            suite = suite[:max_utterances]
        rows_scored = 0
        values: dict[str, list[float]] = {}
        for utt in suite:
            result = synth.synth(utt.text, lang)
            if audio_dir:
                audio_dir.mkdir(parents=True, exist_ok=True)
                _write_wav(audio_dir / f"{synth.name}-{utt.id}.wav", result.pcm, result.sample_rate)
            for backend in backends:
                hyp = backend.transcribe(result.pcm, result.sample_rate, lang)
                metric = metric_name(lang)
                value = error_rate(utt.text, hyp, lang)
                append_row(
                    ResultRow(
                        kind="utterance",
                        model=synth.name,
                        lang=lang,
                        utterance_id=utt.id,
                        category=utt.category,
                        metric=f"{metric}/{backend.name}",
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
                            "artifact_bytes": result.artifact_bytes,
                        },
                    ),
                    db=db or _default_db(),
                )
                values.setdefault(f"{metric}/{backend.name}", []).append(value)
                rows_scored += 1
        summary[lang] = {
            metric: {"mean": float(np.mean(v)), "n": len(v)} for metric, v in values.items()
        }
        for metric, agg in summary[lang].items():
            append_row(
                ResultRow(
                    kind="aggregate",
                    model=synth.name,
                    lang=lang,
                    metric=metric,
                    value=agg["mean"],
                    runtime=runtime,
                    hardware=hardware,
                    checkpoint=checkpoint,
                    quantization=quantization,
                    seed=seed,
                    extra={"n": agg["n"]},
                ),
                db=db or _default_db(),
            )
    return summary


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
