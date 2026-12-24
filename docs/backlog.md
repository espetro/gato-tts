# Standing backlog — path to multilingual TTS delivery

Ordered by critical path. Coordinator acts on this mechanically at every wake: dispatch top unblocked items to free seats per harness rotation policy (docs/autonomy-policy.md). Update this file as items complete. Rule: a worker is never without a spec; the backlog is never empty while milestones remain.

## P0 (architecture-changing research gate)

0. **sanotts-decoder-representation-probe** — Evidence/spec seed: docs/research/2026-12-24-sanotts-learnings.md. P0 because decoder representation can change the shipping architecture before more width/decoder investment hardens. First deliverable is a clean-room design note plus half-day floor-probe plan comparing the current xs neural iSTFT decoder path against a parameter-light acoustic-control/DSP renderer path; do not copy sanoTTS training, runtime, DSP or frontend code, and do not admit GPL/NC/SA assets. Gates to design for: streaming parity across chunk sizes, packed byte budget including codec tables/frontend/runtime, ASR transparency, artifact detectors, multilingual voice conditioning, and CPU/WASM cost. Design first, no venue GPU until the design is reviewed.

## NOW (in flight — do not redispatch)

1. **first-shard-training-es** — RUNNING on Kaggle GPU (v2, all three cwd-family bugs fixed: align cwd, transcode opus→flac, config anchoring). v1 execution-proved shard build + transcode 320/320 + Spanish alignment (130s GPU) before dying at train init; v2 past those by construction. Transition watcher job 442, harvester job 437 armed. Post-train eval is one command: ops/evaluate_es_train.sh.
2. **qwen3-teacher-lanes** [devin] — 0.6B lanes harvested (run dir exists, ingest in flight), 1.7B lane COMPLETE pending harvest. Early probe: de/ko/en perfect digit fidelity, fr gibberish — formal scores pending.
3. **dual-asr-backfill** [claude] — qwen3-asr lane across all existing es/fr/de runs; sharpens the incumbent matrix before the trained-model comparison.
4. **shard-speaker-balance** [opencode2] — per-speaker cap in shardprep. Evidence: even the unbiased de reservoir sample has 30.6% single-speaker share — skew is corpus-distribution, not selection artifact.
5. **shard-build-ko** — RUNNING on Kaggle (10.3GB flac off slow OpenSLR, ~90min download is normal); harvester 428 armed. es/fr/de harvested, validated, committed.
6. **pilot-v8** — fp16 cost model; push armed in job 438, fires when second GPU slot frees (es-train holds one).

## NEXT (blocked, in dependency order)

7. **post-train-es-evaluation** — the moment es-train harvests: sh ops/evaluate_es_train.sh, compare vs incumbents (kitten-nano 0.1069 v4), write the gap analysis. This is the recipe-validation measurement everything downstream depends on.
8. **number-format-augmentation** — EVIDENCE 2026-12-22: zero digit strings in any MLS shard transcript (es/fr/de, 960 clips checked) — audiobook narrative never exercises digits, so training scaling alone can never teach number reading. The verbalizing frontend (verbalize.js, delivered) is therefore not optional but THE number path: inference must verbalize everything numeric, matching the training distribution's word forms. Open question for scale-up: composite formats (dates, currencies, ordinals, long numbers like 2027/1.247.000) are rare even as words in narrative — measure coverage after the es proof and decide whether synthetic augmentation (teacher-generated number-format utterances) enters the training mixture. NOT needed for the 320-clip proofs. Coverage measurement in the es proof shard (8356 words): small cardinals 0.44% but teens/tens 9 total, big-number forms (ciento/mil/millón) 3 total, ordinals 9 — compositional number reading must generalize from sparse parts even at corpus scale; expect augmentation to be necessary for the hardtext number suites, decide from the proof run's number-utterance WER breakdown.
9. **shard-scale-up** — QUOTA MATH 2026-12-22: Kaggle budget is 30h GPU/week across 2 concurrent T4. At a projected 0.5 steps/s (unmeasured until es-train reports), 10k steps = 5.6h/language = 19% of the weekly budget — the 4-language shard matrix fits in 1-2 weeks ONLY if steps/s lands in that band and nothing else burns quota. Width-256 students (the shipping shape) improve this further. Measure first, then decide whether Colab/HF Jobs parallelize the matrix or Kaggle suffices. Needs before scale-up: speaker balancing (4) + es proof readout (1) + augmentation decision (8). **SIZED 2026-12-22: scale-up kernels for es/fr/de are assembled and push-ready but not pushed (8000 clips/shard ≈ 24 h, 10000 steps, 6 h training budget, own Kaggle kernel id per language); shard sizing, build-time/quota/disk math and the balance-cap invariance are in docs/research/2026-12-22-scaleup-shard-plan.md. The 3-language matrix is 9.1 GPU-h = 30% of the 30h weekly pool; session total ≈4.5 h against the 12 h cap; French disk is the tight one (17.44 GB of 21 GB).** **MEASURED 2026-12-22 es-train v2: 1.09 s/step median at batch 8×accum8 fp16 T4 (8.7GB peak VRAM) — 10k steps = 3.0 GPU-h = 10% of weekly quota per language; the full 4-language matrix fits in ONE Kaggle week (~12h of 30h). Loss descended 1.6→-0.07 over 500 steps before the config_summary crash; kernel env has 2×T4 (one used, DDP upside noted).**
9b. **student-shape decision** — after the es proof readout, decide the REAL shard-training shape. Design doc section 2 is decisive reading: teacher-cache latent distillation (option 2c-1) is zero-new-code, upstream-blessed, and the only shape that fits the Kaggle quota at real scale (27.5 steps/s H100 from cache vs 8.4 online, tiny VRAM; shrink_checkpoint seeds narrow students from the released full models). Plain fine-tunes (2a) produce full-width 100M models — wrong artifact shape for shipping but right for pipeline proof. Scratch is quota-ruled-out (400k steps). Likely answer: fine-tune validates pipeline NOW, cache distillation is the production shape.
10. **ko-student-path** — decide melo-vs-qwen3 teacher for ko when 2 lands; melo fallback viability documented (narration good, symbols void).
11. **m1-runtime-remainder** — native inference, int8 workaround application, byte-budget tightening; runtime milestone work, parallel to training track.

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

15. **piper-es baseline suspect** — dual-ASR matrix (2026-12-22) shows piper es poor on BOTH ASR lanes even without digits; before using it as a comparison baseline, verify the harness drives the voice correctly (sample rate, espeak-ng phonemization path). Also: spoken-number normalization for es/fr/de/ko is needed before worse-of-two-ASR can gate (claude's caveat) — eval-design work, normalization-versioned, needs migration note discipline per hard rule 4.

16. **scale-up polish (non-blocking, from verification)** — surface balance_cap_relaxed in the coarse shard_ready kernel marker (today only in provenance sidecar); read the 54min alignment estimate as upper bound when first scale-up session reports. NOTE: kernel template edits must wait for devin's ko-preset work to land to avoid collision.

17. **phones: cued-fold vs continuous-digit-reading** — the verb: validation (commit cb3d6dc) zeroed numbers/dates/ordinals/currency on stock pocket-es but phones regressed 1.077→1.231: the verbalizer reads phone digits in groups with pauses and the v5 fold deliberately never joins digit groups, so ASR regrouping cannot match the reference run. Decide: cue-aware fold for phone spans on the ASR side, or make the verbalizer read phone numbers continuously digit-by-digit; defer until the first trained-artifact readout confirms the pattern.

18. **media-lanes-expansion** — evidence/spec seed: docs/research/2026-12-24-scaled-dataset-media-lanes.md. YouTube/YODAS stays the scale lane. E1-E3 RAN 2026-12-24 (results in the research note): PodcastFillers CC-BY pilot passed dual-ASR validation (5 episodes, 2.457h, cross-ASR CER 0.029-0.066) but is blocked on a diarization engine and admits only STT pseudo-labels at lower confidence tier; archive.org film probe shows per-item gating is mandatory (HealthYo accept, Doctorin ASR-consensus-only, GoingPlaces reject); archive.org ko/de podcasts CLOSED (0 permissive ko audio, de 54/55 NC-ND). Music/lyrics lane REJECTED for training. Follow-ups: E1b diarization engine, E1c qwen3 calibration slice, E2b ~20-item archive.org accept-rate probe, E4 PodcastFillers harvest only after E1b. Not on the critical path for shard-scale-up.
