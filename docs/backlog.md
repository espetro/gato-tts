# Standing backlog — path to multilingual TTS delivery

Ordered by critical path. Coordinator acts on this mechanically at every wake: dispatch top unblocked items to free seats per harness rotation policy (docs/autonomy-policy.md). Update this file as items complete. Rule: a worker is never without a spec; the backlog is never empty while milestones remain.

## NOW (unblocked)

1. ~~M1-G2P~~ DONE 2026-12-22 eve: misaki JS port chosen, 97.9% held-out parity, 1.43MB brotli, budget passes (docs/research/2026-12-22-m1-g2p.md). English-only so far — multilingual G2P is its own item below.
2. **int8-divergence** — ort-web int8 root cause [devin, in flight ctx_386f1df1130b]
3. ~~qwen-divergence-analysis~~ DONE: dual-lane design validated (whisper hallucinates reference-shaped digits); v4 normalization specified and landed; pocket numbers defect adjudicated real.
4. ~~v4-normalization~~ DONE + verified: million-drop content errors survive, format merges canonicalize (commit 0b477af). M0 green under v4.
5. **multilingual-data-shards** — per-language corpora provenance + shard tooling + CPU-only Kaggle packaging [kimi, in flight ctx_b31713dc2fd6]
6. **per-language normalization es/fr/de** [claude, in flight ctx_0d3e0a63dcb6, dispatched eve]
7. **pilot-v5 execution** — truly-fixed kernel pushed 18:45, queued; harvester job 415 watching artifact content-hash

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
