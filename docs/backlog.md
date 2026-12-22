# Standing backlog — path to multilingual TTS delivery

Ordered by critical path. Coordinator acts on this mechanically at every wake: dispatch top unblocked items to free seats per harness rotation policy (docs/autonomy-policy.md). Update this file as items complete. Rule: a worker is never without a spec; the backlog is never empty while milestones remain.

## NOW (unblocked)

1. **M1-G2P** — browser G2P decision+prototype [claude, in flight ctx_0d3e0a63dcb6]
2. **int8-divergence** — ort-web int8 root cause [devin, in flight ctx_386f1df1130b]
3. **qwen-divergence-analysis** — gate lane standard verdict [opencode2, in flight ctx_a949c13216d4]
4. **pilot-measurements** — harvest fixed-version pilot when it executes [harvester job 415 watching; BLOCKED on kaggle scheduler]
5a. **per-language-normalization** — CRITICAL PATH: v3 is English-only; es/fr/de/ko WER is noise-dominated without it (evidence: docs/research/2026-12-22-multilingual-incumbent-landscape.md addendum). Includes number-format rules per language + verifying whisper-small sufficiency vs qwen lane for non-English. [unassigned, high priority]
5. **multilingual-data-shards** — provenance-verified corpus shards for es/fr/de/ko: extend eval audio coverage + build training shard manifests per language (Common Voice validated CC0 first choice per register; MLS CC-BY as documented fallback with attribution). No GPU needed, start NOW. [unassigned]

## NEXT (blocked on above)

6. **m1-native-inference** — native C ABI inference implementation (after G2P decision lands; same runtime worker context preferred)
7. **m2-english-training** — first real training run: needs pilot measurements (steps/s, VRAM) for sizing. BLOCKED on item 4. Fallback if Kaggle queue never delivers: Colab interactive lane (keep-alive already validated) or accept local-estimate extrapolation.
8. **m1-parity-multilingual** — extend parity measurement beyond en once G2P lands
9. **eval-multilingual-matrix** — baseline matrix for es/fr/de/ko suites through the same lane shape as en (needs synth adapters multilingual-capable: phonon/pocket are en-only; kittens multilingual? verify; this DEFINES which incumbents even compete per language — research task)

## LATER (milestone-shaped)

10. **m2-gate** — trained-by-us English model intelligible, measured gap, cost sheet
11. **m3-distillation** — Kyutai-recipe quality jump (codec path legally clear per user ratification)
12. **per-language-shards** — repeat m2/m3 shape per language (es fr de ko), data-prep per item 5
13. **moe-exploration** — mixture-of-experts across per-language shards after at least 2 language shards exist

## Standing chores (any idle seat, any time)

- **qwen-1.7b-gate-lane-decision** — implement whatever item 3 concludes
- **eval-audit-round-2** — cross-harness audit of v3 normalization + gate (rotation: not claude, they wrote v3)
- **kaggle-queue-telemetry** — document queue wait times in plumbing doc as they accumulate; if median >2h, escalate venue decision to user with evidence

## Escalation triggers (stop and message user)

- Kaggle account warning, any reCAPTCHA/presence wall
- Gate-quality tradeoff decisions (quality vs speed vs size)
- Any licensing ambiguity NOT covered by existing directive
- Same infra failing twice in a row
