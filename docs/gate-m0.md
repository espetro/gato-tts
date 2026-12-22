# Milestone 0 gate (`m0`)

Authoritative definition: `~/Documents/tiny-tts-iteration-plan.md` (Milestone 0), plus `docs/decisions.md` (2026-12-21 ASR provenance) and eval audit finding 4 (`/tmp/eval-audit-report.md`).

## Where it lives

- Logic: [gate.py](file:///Users/josocjoq/Documents/prjcts/_own/tiny-tts/eval/ttseval/gate.py)
- Versioned threshold & policy data: [m0.json](file:///Users/josocjoq/Documents/prjcts/_own/tiny-tts/eval/ttseval/gates/m0.json)
- Tests: [test_gate.py](file:///Users/josocjoq/Documents/prjcts/_own/tiny-tts/eval/tests/test_gate.py)

The M0 gate reads directly from the append-only experiment database (`eval/db/results.jsonl`), never from an editable `summary.json`. Append-only corrections are deduplicated by latest `timestamp` per `(model, lang, metric, utterance_id)` within the pinned normalization version.

## Running it

```bash
# Human-readable report against eval/db/results.jsonl
.venv/bin/python -m ttseval.gate

# Machine-readable JSON report (exit 0 = pass, 1 = gate fail, 2 = operational error)
.venv/bin/python -m ttseval.gate --json

# Override DB, gate config, or suites directory
.venv/bin/python -m ttseval.gate --db path/to/results.jsonl --config path/to/m0.json --suites-dir path/to/suites
```

The legacy `ttseval gate <summary>` command (`evaluate_gate`) remains intact for per-summary threshold checks, hardened so missing (`None`) and non-finite (`NaN`/`inf`) values fail instead of being silently skipped. `cli.py` was not modified to avoid colliding with concurrent normalization v3 work.

## Checks implemented

Every check emits `{name, status, blocking, message, details}` with `status` in `{"pass", "fail", "warn"}`. The gate passes iff no `blocking: true` check has `status: "fail"`.

| Check | Blocking | Rule (configured in `eval/ttseval/gates/m0.json`) |
|---|---|---|
| `db_non_empty` | yes | `results.jsonl` exists and contains at least one `kind == "utterance"` row. |
| `normalization_pin_current` | yes | `normalization.pinned_version` matches `ttseval.score.NORMALIZATION_VERSION` when `require_matches_current` is true. |
| `normalization_version_rows` | yes | Utterance rows scored with `normalization.pinned_version` exist in the DB; stale/other versions (`v1`, `v2`, ...) are reported explicitly and never count toward passing. |
| `metric_values` | yes | Every deduplicated pinned-version utterance row has valid identity fields and a non-null, finite, non-negative `value`. |
| `min_distinct_models` | yes | At least `models.min_distinct_models` (`4`) distinct models are scored at the pinned normalization version on `suites.required_languages` (`["en"]`). |
| `required_models` | yes | Every unconditional baseline in `models.required_models` (`kitten-pico`, `kitten-nano`, `phonon-31m`, `pocket-tts`, `piper`) is scored at the pinned normalization version. Conditional `optional_models` (`supertonic-3`) are reported in `details` and never block. |
| `dual_asr_lane` | yes | Every scored `(model, lang)` cell has at least `asr.min_independent_families` (`2`) distinct registered ASR families, including `primary_family` (`whisper`) and at least one independent family from `allowed_independent_families` (`qwen`, `parakeet`, `canary`). Multiple Whisper variants (`whisper-large-v3` + `faster-whisper-small`) both classify as `whisper` and fail this check. Unregistered backends fail explicitly. |
| `suite_coverage` | yes | Every utterance ID in `hardtext-<lang>.jsonl` is scored at the pinned normalization version for every `(model, lang, metric)` series. |
| `category_coverage` | yes (below `min`) / advisory warn (below `recommended`) | Every category in the language suite meets `min_utterances_per_category` (`1`). Categories below `recommended_min_utterances_per_category` (`3`) trigger a non-blocking warning flagging the small-sample risk. |
| `artifact_metadata` | yes | Every pinned-version utterance row records positive `extra.artifact_bytes` and non-negative finite `extra.rtf` (covering M0 Size and Speed components). `ttfa` is not required because non-streaming CLI adapters cannot emit it. |
| `metric_thresholds` | yes when configured | Enforces `max_mean_error`, `max_category_error`, and `max_worst_error` on the **worse ASR** across backends per `(model, lang)` and category. All three are `null` in M0 because M0 establishes the baseline matrix rather than imposing a fixed WER ceiling. |
| `published_wer_sanity` | yes when `enabled: true` | Advisory warning while `enabled: false` / `ranges: {}`. Once published incumbent WER ranges are recorded as `[low, high]`, checks each cell's worse-ASR mean against them. |
| `multilingual_coverage` | no (warn) | Reports which launch languages in `suites.expected_languages` (`en`, `es`, `ko`, `fr`, `de`) still lack pinned-version baseline runs. |

## Known differences between the iteration plan, decision log, and audit

1. **Second ASR family**: The iteration plan mentions Whisper plus *Parakeet or Canary*. `docs/decisions.md` (2026-12-21) accepted **Qwen3-ASR** (`qwen3-asr-0.6b` / `qwen3-asr-1.7b`, Apache-2.0) covering all five launch languages; `eval/ttseval/asr/` implements `whisper`, `faster-whisper`, and `qwen`. `m0.json` allows `qwen`, `parakeet`, or `canary` as the independent non-Whisper family.
2. **Model count vs named list**: The iteration plan writes *"at least four existing models and produces the baseline matrix: Kitten Pico and Nano (per language), Phonon 31m, Pocket TTS, Supertonic 3 if its ONNX still runs, Piper for a floor reference."* The audit report treats missing `pocket-tts` (and `supertonic-3`) as blocking M0. `m0.json` checks both `min_distinct_models: 4` and the 5 unconditional named models (`required_models`), keeping `supertonic-3` in `optional_models`.
3. **Numeric WER thresholds**: The iteration plan defines no numeric WER ceiling for M0 (it establishes the baseline matrix). The audit notes that `gate.py` had no stored thresholds and CLI examples used `0.20`/`0.30`. `m0.json` keeps `max_mean_error`, `max_category_error`, and `max_worst_error` explicitly `null` in M0 so no invented cutoff is enforced, while implementing the full worse-ASR threshold logic for later milestones or custom configs.
4. **Published-claim sanity check**: Both the iteration plan and audit call for comparing incumbent WER against published claims, and the audit notes no reference numbers exist in the repo yet. `published_wer_sanity` is modeled in `m0.json` (`enabled: false`, `ranges: {}`) and emits an advisory warning until verified reference ranges are added.
5. **Multilingual scope**: The iteration plan notes Kitten Pico/Nano "per language", while the current adapters for `kitten`, `phonon-31m-en`, and the `piper` baseline voice are English-only. `m0.json` requires `en` and warns on missing `es`, `ko`, `fr`, `de`.
