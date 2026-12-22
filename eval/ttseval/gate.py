"""Gates over matrix summaries and the experiment database.

Two entry points live here:

1. `evaluate_m0_gate(...)` (and `python -m ttseval.gate`): the authoritative
   Milestone 0 gate backed directly by the append-only experiment database
   (`eval/db/results.jsonl`) and versioned threshold data
   (`eval/ttseval/gates/m0.json`). It enforces model count and named baseline
   models, dual independent ASR families (gating on the worse backend),
   normalization version currency/pinning, full per-suite and category
   coverage, metric validity (no silently skipped nulls/non-finites), artifact
   metadata (size and RTF), optional numeric ceilings, and published-WER sanity
   checks.

2. `evaluate_gate(summary, ...)`: retained legacy per-summary threshold
   checker used by `ttseval gate <summary>`. Unlike before, missing or
   non-finite metric values fail instead of being silently skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from ttseval.report import DEFAULT_DB, load_rows
from ttseval.score import NORMALIZATION_VERSION
from ttseval.suite import SUITES_DIR, load_suite

DEFAULT_M0_GATE_CONFIG = Path(__file__).resolve().parent / "gates" / "m0.json"

_REQUIRED_CONFIG_KEYS = (
    "gate_id",
    "schema_version",
    "models",
    "asr",
    "normalization",
    "suites",
    "metrics",
)


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checked_metrics: int = 0


@dataclass
class CheckResult:
    name: str
    status: Literal["pass", "fail", "warn"]
    blocking: bool
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class M0GateReport:
    gate_id: str
    schema_version: int
    passed: bool
    db_path: str
    config_path: str | None
    pinned_normalization_version: str
    current_normalization_version: str
    checks: list[CheckResult] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "gate_id": self.gate_id,
            "schema_version": self.schema_version,
            "passed": self.passed,
            "db_path": self.db_path,
            "config_path": self.config_path,
            "pinned_normalization_version": self.pinned_normalization_version,
            "current_normalization_version": self.current_normalization_version,
            "checks": [asdict(c) for c in self.checks],
            "summary": self.summary,
        }


def load_summary(path: Path) -> dict:
    summary_path = path if path.is_file() else path / "summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _is_valid_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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
            if max_mean_error is not None:
                if mean is None or not _is_valid_number(mean):
                    failures.append(f"{lang} {metric}: missing or non-finite mean ({mean!r})")
                elif mean > max_mean_error:
                    failures.append(f"{lang} {metric}: mean {mean:.4f} > {max_mean_error:.4f}")
            worst = stats.get("max")
            if max_worst_error is not None:
                if worst is None or not _is_valid_number(worst):
                    failures.append(f"{lang} {metric}: missing or non-finite worst ({worst!r})")
                elif worst > max_worst_error:
                    failures.append(f"{lang} {metric}: worst {worst:.4f} > {max_worst_error:.4f}")
        if max_category_error is not None:
            for category, cat_metrics in lang_summary.get("categories", {}).items():
                for metric, stats in cat_metrics.items():
                    mean = stats.get("mean")
                    if mean is None or not _is_valid_number(mean):
                        failures.append(
                            f"{lang} {category} {metric}: missing or non-finite mean ({mean!r})"
                        )
                    elif mean > max_category_error:
                        failures.append(
                            f"{lang} {category} {metric}: mean {mean:.4f} > {max_category_error:.4f}"
                        )
    if checked == 0:
        failures.append("summary contains no language metrics")
    return GateResult(passed=not failures, failures=failures, checked_metrics=checked)


def load_gate_config(path: Path = DEFAULT_M0_GATE_CONFIG) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"gate config must be a JSON object: {path}")
    missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in raw]
    if missing:
        raise ValueError(f"gate config {path} missing required keys: {', '.join(missing)}")
    return raw


def _backend_from_metric(metric: str) -> str:
    if "/" in metric:
        return metric.split("/", 1)[1]
    return metric


def classify_asr_family(metric_or_backend: str, asr_config: dict) -> str | None:
    backend = _backend_from_metric(metric_or_backend)
    prefixes: dict[str, str] = asr_config.get("family_prefixes", {})
    for prefix in sorted(prefixes, key=len, reverse=True):
        if backend.startswith(prefix):
            return prefixes[prefix]
    return None


def _row_norm_version(row: dict) -> str | None:
    extra = row.get("extra") or {}
    return extra.get("normalization_version") or row.get("normalization_version")


def _select_latest_utterances(rows: list[dict]) -> tuple[dict[tuple[str, str, str, str], dict], int]:
    """Deduplicate append-only utterance rows by latest timestamp per
    (model, lang, metric, utterance_id). Returns (selected, malformed_count)."""
    selected: dict[tuple[str, str, str, str], dict] = {}
    malformed = 0
    for row in rows:
        model = row.get("model")
        lang = row.get("lang")
        metric = row.get("metric")
        utt_id = row.get("utterance_id")
        if not (model and lang and metric and utt_id):
            malformed += 1
            continue
        key = (str(model), str(lang), str(metric), str(utt_id))
        ts = float(row.get("timestamp", 0.0) or 0.0)
        prev = selected.get(key)
        if prev is None or ts >= float(prev.get("timestamp", 0.0) or 0.0):
            selected[key] = row
    return selected, malformed


def _build_all_versions_overview(utterance_rows: list[dict], asr_config: dict) -> dict:
    versions: Counter[str] = Counter()
    models: set[str] = set()
    langs: set[str] = set()
    metrics_by_model_lang: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in utterance_rows:
        versions[str(_row_norm_version(row) or "missing")] += 1
        model = row.get("model")
        lang = row.get("lang")
        metric = row.get("metric")
        if model and lang and metric:
            models.add(str(model))
            langs.add(str(lang))
            metrics_by_model_lang[(str(model), str(lang))].add(str(metric))
    families_by_cell = {
        f"{m}/{l}": sorted({classify_asr_family(met, asr_config) or f"unregistered:{_backend_from_metric(met)}" for met in mets})
        for (m, l), mets in sorted(metrics_by_model_lang.items())
    }
    return {
        "row_counts_by_normalization_version": dict(sorted(versions.items())),
        "distinct_models": sorted(models),
        "distinct_languages": sorted(langs),
        "asr_families_by_model_lang": families_by_cell,
    }


def evaluate_m0_gate(
    db_path: Path = DEFAULT_DB,
    *,
    config: dict | None = None,
    config_path: Path = DEFAULT_M0_GATE_CONFIG,
    suites_dir: Path = SUITES_DIR,
    current_normalization_version: str | None = None,
) -> M0GateReport:
    if config is None:
        cfg = load_gate_config(config_path)
        cfg_path_str: str | None = str(config_path)
    else:
        missing = [k for k in _REQUIRED_CONFIG_KEYS if k not in config]
        if missing:
            raise ValueError(f"gate config missing required keys: {', '.join(missing)}")
        cfg = config
        cfg_path_str = None

    gate_id = str(cfg["gate_id"])
    schema_version = int(cfg["schema_version"])
    models_cfg = cfg["models"]
    asr_cfg = cfg["asr"]
    norm_cfg = cfg["normalization"]
    suites_cfg = cfg["suites"]
    metrics_cfg = cfg["metrics"]
    sanity_cfg = cfg.get("published_wer_sanity", {})
    artifacts_cfg = cfg.get("artifacts", {})

    pinned_norm = str(norm_cfg["pinned_version"])
    current_norm = current_normalization_version or NORMALIZATION_VERSION
    require_matches_current = bool(norm_cfg.get("require_matches_current", True))

    required_langs: list[str] = list(suites_cfg.get("required_languages", ["en"]))
    expected_langs: list[str] = list(suites_cfg.get("expected_languages", required_langs))

    checks: list[CheckResult] = []

    raw_rows = load_rows(db_path)
    utterance_rows = [r for r in raw_rows if r.get("kind") == "utterance"]
    overview = _build_all_versions_overview(utterance_rows, asr_cfg)

    # 1. Database presence & utterance rows
    if not db_path.exists():
        checks.append(
            CheckResult(
                name="db_non_empty",
                status="fail",
                blocking=True,
                message=f"experiment database does not exist: {db_path}",
                details={"db_exists": False, "utterance_rows": 0},
            )
        )
    elif not utterance_rows:
        checks.append(
            CheckResult(
                name="db_non_empty",
                status="fail",
                blocking=True,
                message=f"experiment database contains 0 utterance rows: {db_path}",
                details={"db_exists": True, "total_rows": len(raw_rows), "utterance_rows": 0},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="db_non_empty",
                status="pass",
                blocking=True,
                message=f"loaded {len(utterance_rows)} utterance rows ({len(raw_rows)} total rows) from DB",
                details={"db_exists": True, "total_rows": len(raw_rows), "utterance_rows": len(utterance_rows)},
            )
        )

    # 2. Normalization pin currency
    if require_matches_current and pinned_norm != current_norm:
        checks.append(
            CheckResult(
                name="normalization_pin_current",
                status="fail",
                blocking=True,
                message=(
                    f"gate config pins normalization {pinned_norm!r}, "
                    f"but harness NORMALIZATION_VERSION is {current_norm!r}"
                ),
                details={"pinned_version": pinned_norm, "current_version": current_norm},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="normalization_pin_current",
                status="pass",
                blocking=True,
                message=f"normalization pin {pinned_norm!r} matches current harness version {current_norm!r}"
                if require_matches_current
                else f"normalization pin {pinned_norm!r} accepted (currency check disabled)",
                details={
                    "pinned_version": pinned_norm,
                    "current_version": current_norm,
                    "require_matches_current": require_matches_current,
                },
            )
        )

    # 3. Normalization version rows present in DB
    pinned_rows_raw = [r for r in utterance_rows if _row_norm_version(r) == pinned_norm]
    stale_versions = {
        v: c for v, c in overview["row_counts_by_normalization_version"].items() if v != pinned_norm
    }
    if not pinned_rows_raw:
        checks.append(
            CheckResult(
                name="normalization_version_rows",
                status="fail",
                blocking=True,
                message=(
                    f"0 utterance rows scored with pinned normalization {pinned_norm!r}; "
                    f"found stale/other versions: {stale_versions or 'none'}"
                ),
                details={
                    "pinned_version": pinned_norm,
                    "pinned_row_count": 0,
                    "other_versions": stale_versions,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="normalization_version_rows",
                status="pass",
                blocking=True,
                message=f"{len(pinned_rows_raw)} utterance rows scored with pinned normalization {pinned_norm!r}",
                details={
                    "pinned_version": pinned_norm,
                    "pinned_row_count": len(pinned_rows_raw),
                    "other_versions": stale_versions,
                },
            )
        )

    selected, malformed_count = _select_latest_utterances(pinned_rows_raw)

    # Index deduplicated rows by (model, lang) -> metric -> list[row]
    # Model aliases: rows recorded under an adapter-registered shorthand count
    # toward their canonical required model (e.g. "pocket" -> "pocket-tts").
    # Aliases are project naming policy, so they live in the versioned config.
    model_aliases: dict = models_cfg.get("model_aliases", {})
    canonical_of = {
        alias: canonical
        for canonical, aliases in model_aliases.items()
        for alias in aliases
    }

    cells: dict[tuple[str, str], dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for (model, lang, metric, utt_id), row in selected.items():
        cells[(canonical_of.get(model, model), lang)][metric][utt_id] = row

    models_on_required_langs = sorted(
        {m for (m, l) in cells if l in required_langs}
    )

    # 4. Metric value validity (no null / non-finite / negative values silently skipped)
    require_non_null = bool(metrics_cfg.get("require_non_null_values", True))
    require_finite = bool(metrics_cfg.get("require_finite_values", True))
    bad_values: list[str] = []
    for (model, lang, metric, utt_id), row in sorted(selected.items()):
        val = row.get("value")
        if val is None:
            if require_non_null:
                bad_values.append(f"{model}/{lang} {metric} {utt_id}: value is null")
        elif not _is_valid_number(val):
            if require_finite:
                bad_values.append(f"{model}/{lang} {metric} {utt_id}: non-finite value {val!r}")
        elif val < 0:
            bad_values.append(f"{model}/{lang} {metric} {utt_id}: negative value {val!r}")

    if malformed_count or bad_values:
        msgs = []
        if malformed_count:
            msgs.append(f"{malformed_count} malformed utterance row(s) missing identity fields")
        if bad_values:
            msgs.append(f"{len(bad_values)} invalid metric value(s)")
        checks.append(
            CheckResult(
                name="metric_values",
                status="fail",
                blocking=True,
                message="; ".join(msgs),
                details={"malformed_rows": malformed_count, "invalid_values": bad_values[:50]},
            )
        )
    elif not selected:
        checks.append(
            CheckResult(
                name="metric_values",
                status="fail",
                blocking=True,
                message=f"no {pinned_norm} utterance rows available to validate metric values",
                details={"checked_rows": 0},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="metric_values",
                status="pass",
                blocking=True,
                message=f"all {len(selected)} deduplicated {pinned_norm} utterance rows have valid non-negative finite values",
                details={"checked_rows": len(selected)},
            )
        )

    # 5. Minimum distinct models scored
    min_models = int(models_cfg.get("min_distinct_models", 4))
    any_ver_models = overview["distinct_models"]
    if len(models_on_required_langs) < min_models:
        checks.append(
            CheckResult(
                name="min_distinct_models",
                status="fail",
                blocking=True,
                message=(
                    f"only {len(models_on_required_langs)} distinct model(s) scored at {pinned_norm} "
                    f"for required language(s) {required_langs}, need >= {min_models}"
                    + (
                        f" (across all stale versions: {len(any_ver_models)} {any_ver_models})"
                        if any_ver_models and not models_on_required_langs
                        else ""
                    )
                ),
                details={
                    "min_required": min_models,
                    "required_languages": required_langs,
                    "scored_models": models_on_required_langs,
                    "any_version_models": any_ver_models,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="min_distinct_models",
                status="pass",
                blocking=True,
                message=(
                    f"{len(models_on_required_langs)} distinct models scored at {pinned_norm} "
                    f"(>= {min_models}): {', '.join(models_on_required_langs)}"
                ),
                details={
                    "min_required": min_models,
                    "required_languages": required_langs,
                    "scored_models": models_on_required_langs,
                },
            )
        )

    # 6. Named required baseline models present (optional models reported separately)
    required_models: list[str] = list(models_cfg.get("required_models", []))
    optional_models: list[str] = list(models_cfg.get("optional_models", []))
    missing_req_models: list[str] = []
    for req_model in required_models:
        for req_lang in required_langs:
            if (req_model, req_lang) not in cells:
                missing_req_models.append(f"{req_model}/{req_lang}")
    any_ver_missing_req = [
        m for m in required_models if m not in set(any_ver_models)
    ]
    present_optional = [m for m in optional_models if m in set(models_on_required_langs)]
    absent_optional = [m for m in optional_models if m not in set(models_on_required_langs)]

    if missing_req_models:
        checks.append(
            CheckResult(
                name="required_models",
                status="fail",
                blocking=True,
                message=(
                    f"missing {len(missing_req_models)} required baseline model/lang cell(s) at {pinned_norm}: "
                    f"{', '.join(missing_req_models)}"
                    + (
                        f" (missing across all versions too: {', '.join(any_ver_missing_req)})"
                        if any_ver_missing_req
                        else ""
                    )
                ),
                details={
                    "required_models": required_models,
                    "missing_cells": missing_req_models,
                    "missing_across_all_versions": any_ver_missing_req,
                    "optional_present": present_optional,
                    "optional_absent": absent_optional,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="required_models",
                status="pass",
                blocking=True,
                message=f"all {len(required_models)} required baseline models scored at {pinned_norm}",
                details={
                    "required_models": required_models,
                    "optional_present": present_optional,
                    "optional_absent": absent_optional,
                },
            )
        )

    # 7. Dual independent ASR lane presence per (model, lang)
    min_families = int(asr_cfg.get("min_independent_families", 2))
    primary_family = asr_cfg.get("primary_family")
    allowed_indep = set(asr_cfg.get("allowed_independent_families", []))
    asr_failures: list[str] = []
    asr_warnings: list[str] = []
    unregistered_backends: list[str] = []
    cell_families: dict[str, list[str]] = {}

    if not cells:
        any_ver_single_asr = [
            f"{k}: {v}"
            for k, v in overview["asr_families_by_model_lang"].items()
            if len([f for f in v if not f.startswith("unregistered:")]) < min_families
        ]
        asr_failures.append(
            f"no {pinned_norm} model/lang cells available to satisfy dual-ASR requirement"
            + (
                f" (across stale versions, lacking independent second ASR: {', '.join(any_ver_single_asr)})"
                if any_ver_single_asr
                else ""
            )
        )
    else:
        # Dual-ASR is a baseline-candidate requirement: it applies to the
        # named required/optional matrix models, not to experimental or
        # parity-probe variants that pass through the harness (e.g. WASM
        # runtime parity rows), which are measurement artifacts, not
        # baseline candidates.
        baseline_models = set(required_models) | set(optional_models)
        for (model, lang), metric_map in sorted(cells.items()):
            if model not in baseline_models:
                continue
            fams: set[str] = set()
            for metric in sorted(metric_map):
                fam = classify_asr_family(metric, asr_cfg)
                if fam is None:
                    backend = _backend_from_metric(metric)
                    unregistered_backends.append(f"{model}/{lang}: {backend}")
                else:
                    fams.add(fam)
            cell_key = f"{model}/{lang}"
            cell_families[cell_key] = sorted(fams)
            issues: list[str] = []
            if len(fams) < min_families:
                issues.append(f"only {len(fams)} registered ASR family ({sorted(fams)}), need >= {min_families}")
            if primary_family and primary_family not in fams:
                issues.append(f"missing primary ASR family {primary_family!r}")
            if allowed_indep and not (fams & allowed_indep):
                issues.append(
                    f"missing independent non-{primary_family} ASR family from {sorted(allowed_indep)}"
                )
            if issues:
                # Blocking only for the gate's required languages: cells in
                # merely-expected languages are exploration lanes whose dual
                # ASR coverage is a later-milestone contract (multilingual
                # lanes are currently noise-dominated anyway, per
                # docs/research/2026-12-22-multilingual-incumbent-landscape.md).
                line = f"{cell_key}: {'; '.join(issues)}"
                if lang in required_langs:
                    asr_failures.append(line)
                else:
                    asr_warnings.append(line)

    if unregistered_backends:
        asr_failures.append(f"unregistered ASR backend(s): {', '.join(unregistered_backends)}")

    if asr_failures:
        checks.append(
            CheckResult(
                name="dual_asr_lane",
                status="fail",
                blocking=True,
                message=f"dual-ASR lane unmet ({len(asr_failures)} issue(s))",
                details={
                    "min_independent_families": min_families,
                    "primary_family": primary_family,
                    "allowed_independent_families": sorted(allowed_indep),
                    "families_by_cell": cell_families,
                    "unregistered_backends": unregistered_backends,
                    "failures": asr_failures,
                    "exploration_lane_warnings": asr_warnings,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="dual_asr_lane",
                status="pass",
                blocking=True,
                message=f"all {len(cells)} model/lang cell(s) have >= {min_families} independent ASR families",
                details={
                    "min_independent_families": min_families,
                    "primary_family": primary_family,
                    "allowed_independent_families": sorted(allowed_indep),
                    "families_by_cell": cell_families,
                    "exploration_lane_warnings": asr_warnings,
                },
            )
        )

    # 8. Per-suite utterance coverage
    require_full = bool(suites_cfg.get("require_full_suite_coverage", True))
    loaded_suites: dict[str, list] = {}
    suite_failures: list[str] = []
    coverage_details: dict[str, dict] = {}

    for lang in sorted({l for (_, l) in cells} | set(required_langs)):
        try:
            loaded_suites[lang] = load_suite(lang, suites_dir=suites_dir)
        except FileNotFoundError as exc:
            suite_failures.append(str(exc))

    if not cells:
        suite_failures.append(f"no {pinned_norm} model/lang cells available for suite coverage check")
    else:
        for (model, lang), metric_map in sorted(cells.items()):
            suite = loaded_suites.get(lang)
            if suite is None:
                continue
            expected_ids = {u.id for u in suite}
            for metric, utt_map in sorted(metric_map.items()):
                present_ids = set(utt_map)
                missing_ids = sorted(expected_ids - present_ids)
                key = f"{model}/{lang} {metric}"
                coverage_details[key] = {
                    "scored": len(present_ids & expected_ids),
                    "expected": len(expected_ids),
                    "missing_count": len(missing_ids),
                }
                if require_full and missing_ids:
                    suite_failures.append(
                        f"{key}: missing {len(missing_ids)}/{len(expected_ids)} suite utterance(s): "
                        f"{', '.join(missing_ids[:10])}"
                        + (" ..." if len(missing_ids) > 10 else "")
                    )

    if suite_failures:
        checks.append(
            CheckResult(
                name="suite_coverage",
                status="fail",
                blocking=True,
                message=f"suite coverage incomplete ({len(suite_failures)} issue(s))",
                details={"require_full_suite_coverage": require_full, "coverage": coverage_details, "failures": suite_failures},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="suite_coverage",
                status="pass",
                blocking=True,
                message=f"full suite coverage across all {len(coverage_details)} model/lang/metric series",
                details={"coverage": coverage_details},
            )
        )

    # 9. Category coverage & minimum utterances per category
    require_all_cats = bool(suites_cfg.get("require_all_suite_categories", True))
    min_per_cat = int(suites_cfg.get("min_utterances_per_category", 1))
    rec_per_cat = int(suites_cfg.get("recommended_min_utterances_per_category", 3))
    cat_failures: list[str] = []
    thin_categories: list[str] = []

    if not cells:
        cat_failures.append(f"no {pinned_norm} model/lang cells available for category coverage check")
    else:
        for (model, lang), metric_map in sorted(cells.items()):
            suite = loaded_suites.get(lang)
            if suite is None:
                continue
            expected_cats = sorted({u.category for u in suite})
            for metric, utt_map in sorted(metric_map.items()):
                cat_counts: Counter[str] = Counter(
                    str(r.get("category")) for r in utt_map.values() if r.get("category")
                )
                for cat in expected_cats:
                    n = cat_counts.get(cat, 0)
                    if require_all_cats and n < min_per_cat:
                        cat_failures.append(f"{model}/{lang} {metric} {cat}: n={n} < min {min_per_cat}")
                    elif n < rec_per_cat:
                        thin_categories.append(f"{model}/{lang} {metric} {cat}: n={n}")

    if cat_failures:
        checks.append(
            CheckResult(
                name="category_coverage",
                status="fail",
                blocking=True,
                message=f"category coverage unmet ({len(cat_failures)} issue(s))",
                details={
                    "min_utterances_per_category": min_per_cat,
                    "recommended_min_utterances_per_category": rec_per_cat,
                    "failures": cat_failures[:50],
                    "thin_categories_count": len(thin_categories),
                },
            )
        )
    elif thin_categories:
        checks.append(
            CheckResult(
                name="category_coverage",
                status="warn",
                blocking=False,
                message=(
                    f"all suite categories meet min n={min_per_cat}, but {len(thin_categories)} "
                    f"category series are below recommended n={rec_per_cat}"
                ),
                details={
                    "min_utterances_per_category": min_per_cat,
                    "recommended_min_utterances_per_category": rec_per_cat,
                    "thin_categories_count": len(thin_categories),
                    "thin_categories_sample": thin_categories[:20],
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="category_coverage",
                status="pass",
                blocking=True,
                message=f"all suite categories meet min n={min_per_cat} and recommended n={rec_per_cat}",
                details={"min_utterances_per_category": min_per_cat},
            )
        )

    # 10. Artifact metadata (size and RTF required by M0 components)
    req_bytes = bool(artifacts_cfg.get("require_artifact_bytes", True))
    req_rtf = bool(artifacts_cfg.get("require_rtf", True))
    meta_failures: list[str] = []
    if req_bytes or req_rtf:
        if not cells:
            meta_failures.append(f"no {pinned_norm} utterance rows available for artifact metadata check")
        else:
            for (model, lang, metric, utt_id), row in sorted(selected.items()):
                extra = row.get("extra") or {}
                if req_bytes:
                    ab = extra.get("artifact_bytes")
                    if ab is None or not _is_valid_number(ab) or ab <= 0:
                        meta_failures.append(f"{model}/{lang} {metric} {utt_id}: invalid artifact_bytes ({ab!r})")
                if req_rtf:
                    rtf = extra.get("rtf")
                    if rtf is None or not _is_valid_number(rtf) or rtf < 0:
                        meta_failures.append(f"{model}/{lang} {metric} {utt_id}: invalid rtf ({rtf!r})")

    if meta_failures:
        checks.append(
            CheckResult(
                name="artifact_metadata",
                status="fail",
                blocking=True,
                message=f"artifact metadata incomplete ({len(meta_failures)} issue(s))",
                details={
                    "require_artifact_bytes": req_bytes,
                    "require_rtf": req_rtf,
                    "failures": meta_failures[:50],
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="artifact_metadata",
                status="pass",
                blocking=True,
                message="all checked rows record positive artifact_bytes and non-negative finite rtf",
                details={"require_artifact_bytes": req_bytes, "require_rtf": req_rtf},
            )
        )

    # Compute per-(model, lang) stats and worse-ASR aggregation
    model_lang_stats: dict[str, dict] = {}
    for (model, lang), metric_map in sorted(cells.items()):
        per_metric: dict[str, dict] = {}
        per_cat_worse: dict[str, float] = {}
        for metric, utt_map in sorted(metric_map.items()):
            vals = [float(r["value"]) for r in utt_map.values() if _is_valid_number(r.get("value"))]
            if not vals:
                continue
            cat_vals: dict[str, list[float]] = defaultdict(list)
            for r in utt_map.values():
                if _is_valid_number(r.get("value")) and r.get("category"):
                    cat_vals[str(r["category"])].append(float(r["value"]))
            cat_means = {c: sum(vs) / len(vs) for c, vs in sorted(cat_vals.items())}
            for c, cm in cat_means.items():
                if c not in per_cat_worse or cm > per_cat_worse[c]:
                    per_cat_worse[c] = cm
            per_metric[metric] = {
                "n": len(vals),
                "mean": sum(vals) / len(vals),
                "max": max(vals),
                "categories": cat_means,
                "asr_family": classify_asr_family(metric, asr_cfg),
            }
        if per_metric:
            worse_metric, worse_stats = max(per_metric.items(), key=lambda kv: kv[1]["mean"])
            worst_utt = max(s["max"] for s in per_metric.values())
            model_lang_stats[f"{model}/{lang}"] = {
                "model": model,
                "lang": lang,
                "metrics": per_metric,
                "worse_asr_metric": worse_metric,
                "worse_asr_mean": worse_stats["mean"],
                "worst_utterance": worst_utt,
                "worse_category_means": per_cat_worse,
            }

    # 11. Numeric metric thresholds (gated on the worse ASR)
    max_mean = metrics_cfg.get("max_mean_error")
    max_cat = metrics_cfg.get("max_category_error")
    max_worst = metrics_cfg.get("max_worst_error")
    thresh_failures: list[str] = []
    if max_mean is not None or max_cat is not None or max_worst is not None:
        if not model_lang_stats:
            thresh_failures.append(f"no {pinned_norm} scores available to evaluate numeric thresholds")
        for cell_key, st in sorted(model_lang_stats.items()):
            if max_mean is not None and st["worse_asr_mean"] > float(max_mean):
                thresh_failures.append(
                    f"{cell_key} ({st['worse_asr_metric']}): worse-ASR mean "
                    f"{st['worse_asr_mean']:.4f} > {float(max_mean):.4f}"
                )
            if max_worst is not None and st["worst_utterance"] > float(max_worst):
                thresh_failures.append(
                    f"{cell_key}: worst utterance {st['worst_utterance']:.4f} > {float(max_worst):.4f}"
                )
            if max_cat is not None:
                for cat, cm in sorted(st["worse_category_means"].items()):
                    if cm > float(max_cat):
                        thresh_failures.append(
                            f"{cell_key} {cat}: worse-ASR category mean {cm:.4f} > {float(max_cat):.4f}"
                        )
        if thresh_failures:
            checks.append(
                CheckResult(
                    name="metric_thresholds",
                    status="fail",
                    blocking=True,
                    message=f"worse-ASR error threshold(s) exceeded ({len(thresh_failures)} failure(s))",
                    details={
                        "max_mean_error": max_mean,
                        "max_category_error": max_cat,
                        "max_worst_error": max_worst,
                        "failures": thresh_failures,
                    },
                )
            )
        else:
            checks.append(
                CheckResult(
                    name="metric_thresholds",
                    status="pass",
                    blocking=True,
                    message="all model/lang cells satisfy worse-ASR error thresholds",
                    details={
                        "max_mean_error": max_mean,
                        "max_category_error": max_cat,
                        "max_worst_error": max_worst,
                    },
                )
            )
    else:
        checks.append(
            CheckResult(
                name="metric_thresholds",
                status="pass",
                blocking=False,
                message="no numeric WER/CER ceilings configured for M0 (baseline-establishing gate)",
                details={
                    "max_mean_error": None,
                    "max_category_error": None,
                    "max_worst_error": None,
                    "gate_on": asr_cfg.get("gate_on", "worse"),
                },
            )
        )

    # 12. Published WER sanity check (non-blocking until reference numbers exist)
    sanity_enabled = bool(sanity_cfg.get("enabled", False))
    sanity_ranges: dict = sanity_cfg.get("ranges", {}) or {}
    if not sanity_enabled or not sanity_ranges:
        checks.append(
            CheckResult(
                name="published_wer_sanity",
                status="warn",
                blocking=False,
                message="published-claim WER sanity check not configured (no reference ranges stored yet)",
                details={"enabled": sanity_enabled, "configured_models": sorted(sanity_ranges)},
            )
        )
    else:
        sanity_failures: list[str] = []
        for cell_key, st in sorted(model_lang_stats.items()):
            model_ranges = sanity_ranges.get(st["model"], {})
            bounds = model_ranges.get(st["lang"])
            if not bounds:
                sanity_failures.append(f"{cell_key}: no published WER reference range configured")
                continue
            lo, hi = float(bounds[0]), float(bounds[1])
            val = st["worse_asr_mean"]
            if val < lo or val > hi:
                sanity_failures.append(
                    f"{cell_key} ({st['worse_asr_metric']}): worse-ASR mean {val:.4f} outside [{lo:.4f}, {hi:.4f}]"
                )
        if not model_lang_stats:
            sanity_failures.append(f"no {pinned_norm} scores available for published-claim sanity check")
        checks.append(
            CheckResult(
                name="published_wer_sanity",
                status="fail" if sanity_failures else "pass",
                blocking=True,
                message=(
                    f"published-claim WER sanity check failed ({len(sanity_failures)} issue(s))"
                    if sanity_failures
                    else "all model/lang cells within published WER reference ranges"
                ),
                details={"failures": sanity_failures, "ranges": sanity_ranges},
            )
        )

    # 13. Expected multilingual launch-suite readiness (informational warning)
    scored_langs = sorted({l for (_, l) in cells})
    missing_expected_langs = [l for l in expected_langs if l not in set(scored_langs)]
    if missing_expected_langs:
        checks.append(
            CheckResult(
                name="multilingual_coverage",
                status="warn",
                blocking=False,
                message=(
                    f"launch suite languages missing {pinned_norm} baseline runs: "
                    f"{', '.join(missing_expected_langs)}"
                ),
                details={
                    "required_languages": required_langs,
                    "expected_languages": expected_langs,
                    "scored_languages": scored_langs,
                    "missing_expected_languages": missing_expected_langs,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                name="multilingual_coverage",
                status="pass",
                blocking=False,
                message=f"all {len(expected_langs)} expected launch languages scored at {pinned_norm}",
                details={"expected_languages": expected_langs, "scored_languages": scored_langs},
            )
        )

    passed = all(c.status != "fail" for c in checks if c.blocking)
    summary = {
        "counts": {
            "pass": sum(1 for c in checks if c.status == "pass"),
            "fail": sum(1 for c in checks if c.status == "fail"),
            "warn": sum(1 for c in checks if c.status == "warn"),
            "blocking_fail": sum(1 for c in checks if c.blocking and c.status == "fail"),
        },
        "pinned_version_cells": model_lang_stats,
        "all_versions_overview": overview,
    }
    return M0GateReport(
        gate_id=gate_id,
        schema_version=schema_version,
        passed=passed,
        db_path=str(db_path),
        config_path=cfg_path_str,
        pinned_normalization_version=pinned_norm,
        current_normalization_version=current_norm,
        checks=checks,
        summary=summary,
    )


def format_gate_report(report: M0GateReport) -> str:
    verdict = "PASS" if report.passed else "FAIL"
    lines = [
        f"gate: {report.gate_id} (schema v{report.schema_version}) -> {verdict}",
        f"db: {report.db_path}",
        f"config: {report.config_path or '<in-memory>'}",
        (
            f"normalization: pinned={report.pinned_normalization_version} "
            f"current={report.current_normalization_version}"
        ),
    ]
    counts = report.summary.get("counts", {})
    lines.append(
        f"checks: {counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail "
        f"({counts.get('blocking_fail', 0)} blocking), {counts.get('warn', 0)} warn"
    )
    for check in report.checks:
        tag = check.status.upper()
        scope = "blocking" if check.blocking else "advisory"
        lines.append(f"[{tag}] {check.name} ({scope}): {check.message}")
        for failure in check.details.get("failures", [])[:10]:
            lines.append(f"  - {failure}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ttseval.gate",
        description="Run the DB-backed M0 baseline-matrix gate",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="path to results.jsonl")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_M0_GATE_CONFIG,
        help="path to versioned gate threshold JSON",
    )
    parser.add_argument(
        "--suites-dir",
        type=Path,
        default=SUITES_DIR,
        help="path to hard-text suites directory",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    try:
        report = evaluate_m0_gate(
            args.db,
            config_path=args.config,
            suites_dir=args.suites_dir,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"gate operational error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_gate_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
