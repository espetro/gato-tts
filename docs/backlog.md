# Standing backlog — path to multilingual TTS delivery

Ordered by critical path. Coordinator acts on this mechanically at every wake: dispatch top unblocked items to free seats per harness rotation policy (docs/autonomy-policy.md). Update this file as items complete. Rule: a worker is never without a spec; the backlog is never empty while milestones remain.

## NOW (in flight — do not redispatch)

1. **qwen3-teacher-lanes** [devin] — teacher quality ceiling per language, gates the codec track switch
2. **distillation-pipeline-design** [opencode2 ctx_dacdb2b81097] — how upstream training wires, student shape options, cost template
3. **shard-validation-tooling** [kimi] — harvest validation + speaker enrichment; fr/de/ko land within hours
4. **ml-verbalization-js** [claude] — es/fr/de/ko number/date/currency verbalization for the shipping runtime (the pocket number-void answer)
5. **shard kernels fr/de/ko** — RUNNING on Kaggle; harvester job 428 armed; es already harvested+validated
6. **pilot-v6** — fp16 cost model, QUEUED on Kaggle GPU; harvest on completion

## NEXT (blocked, in dependency order)

7. **first-shard-training-es** — THE goal milestone. Needs: pilot cost model (6) + design doc (2) + teacher decision input (1). Kernel shape: es shard + chosen student config; expected dispatch shape mirrors pilot overlay packaging. When unblocked, this takes priority over everything. STATE 2026-12-22: kernel ASSEMBLED (ops/kaggle/es_train/, design-doc section 7: es-finetune preset on the released Spanish weights, 3000 steps, B_eff 64) with glue extensions (build_es_finetune_args, upstream-EMA tracking, pocket safetensors export, in-run ear-check samples, encode_batch unpack fix) — not pushed, not run; coordinator owns the push after pilot cost model (6) lands.
8. **shard-scale-up** — 320 clips is pipeline-proof scale; quality scale needs thousands. Parameter change in shardprep LIMIT + kernel repush once 7 proves the loop. KNOWN SKEW (validation.json): one es book contributes 115/320 clips — speaker-balancing cap per book needed at scale, plus duration distribution review.
9. **ko-student-path** — decide melo-vs-qwen3 teacher for ko when 1 lands; melo fallback viability already documented (narration good, symbols void).
10. **m1-runtime-remainder** — native inference, int8 workaround application, byte-budget tightening; runtime milestone work, parallel to training track.
11. **multilingual-asr-dual-lane** — qwen ASR wiring for es/fr/de/ko scoring (accepted eval dependency, covers all five languages); single-whisper multilingual scoring is noise-limited per the migration note.

## LATER (milestone-shaped)

12. **second-shard** (fr or de — whichever harvest validates cleanest) — proves the per-language repeatability
13. **moe-exploration** — mixture across language shards; needs ≥2 trained shards. Routing question: language id explicit vs inferred.
14. **runtime-integration** — student + verbalizer + codec decoder packaged per language; the end-to-end shipping proof.
15. **decoder-distillation** — Qwen3-code-space tiny decoder, gated on teacher lanes; half-day floor probe first.

## Standing chores (any idle seat)

- **kaggle-queue-telemetry** — queue wait times into plumbing doc; escalate if median >2h
- **eval-audit-round-2** — cross-harness audit of v4/per-language normalization
- **session-cap-management** — 5 CPU batch sessions account-wide; coordinate with qwen spikes when pushing

## Escalation triggers (stop and message user)

- Kaggle account warning, any reCAPTCHA/presence wall
- Gate-quality tradeoff decisions (quality vs speed vs size)
- Any licensing ambiguity NOT covered by existing directive
- Same infra failing twice in a row
