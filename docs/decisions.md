# Decision log

Reverse-chronological record of project decisions and the evidence behind them. Entries are append-only; a reversed decision gets a new entry citing the old one.

- 2026-12-21: project skeleton created. Milestone M0 in progress. Companion documents: adversarial report, stack, iteration plan in ~/Documents/.
- 2026-12-21: eval architecture boundary clarified. `eval/ttseval` remains the project-owned model-development harness; `assay` is a separate machine-wide substrate. Copy discipline from assay where useful (strict gates, durable evidence, final-state verification), but do not couple tiny-tts evaluation to assay or generalize `ttseval` beyond speech/model-development needs.
- 2026-12-21: evaluation model provenance corrected after OSS review. Whisper large-v3 is Apache-2.0 rather than MIT; Qwen3-ASR and Qwen3-ForcedAligner are accepted as evaluation-only Apache-2.0 dependencies covering all five launch languages; NISQA, SCOREQ and UTMOS-class pretrained naturalness weights are excluded from hard gates because of noncommercial or unclear weight lineage.
