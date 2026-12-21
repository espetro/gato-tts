"""Strict gates over matrix summaries.

A gate is deliberately simple: every requested ASR metric must satisfy every
threshold. When two independent recognizers are present this implements the
project rule of reporting both and effectively gating on the worse one.
Diagnostic metrics can be recorded in summaries later without automatically
becoming release gates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checked_metrics: int = 0


def load_summary(path: Path) -> dict:
    summary_path = path if path.is_file() else path / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def evaluate_gate(
    summary: dict,
    *,
    max_mean_error: float | None = None,
    max_category_error: float | None = None,
    max_worst_error: float | None = None,
    min_utterances: int = 1,
) -> GateResult:
    if max_mean_error is None and max_category_error is None and max_worst_error is None:
        raise ValueError("at least one gate threshold is required")

    failures: list[str] = []
    checked = 0
    for lang, lang_summary in summary.get("languages", {}).items():
        metrics = lang_summary.get("metrics", {})
        if not metrics:
            failures.append(f"{lang}: no metrics present")
            continue
        for metric, stats in metrics.items():
            checked += 1
            n = stats.get("n", 0)
            mean = stats.get("mean")
            if n < min_utterances:
                failures.append(f"{lang} {metric}: only n={n}, need {min_utterances}")
            if max_mean_error is not None and mean is not None and mean > max_mean_error:
                failures.append(f"{lang} {metric}: mean {mean:.4f} > {max_mean_error:.4f}")
            worst = stats.get("max")
            if max_worst_error is not None and worst is not None and worst > max_worst_error:
                failures.append(f"{lang} {metric}: worst {worst:.4f} > {max_worst_error:.4f}")
        if max_category_error is not None:
            for category, cat_metrics in lang_summary.get("categories", {}).items():
                for metric, stats in cat_metrics.items():
                    mean = stats.get("mean")
                    if mean is not None and mean > max_category_error:
                        failures.append(
                            f"{lang} {category} {metric}: mean {mean:.4f} > {max_category_error:.4f}"
                        )
    if checked == 0:
        failures.append("summary contains no language metrics")
    return GateResult(passed=not failures, failures=failures, checked_metrics=checked)
