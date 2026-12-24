# Scale-up integration plan: corpora + validation

2026-12-23. Integrates docs/research/2026-12-23-corpus-scale-landscape.md
(corpora) and docs/research/2026-12-23-validation-metrics-landscape.md
(metrics) into one executable plan. Neither source doc is repeated here; read
them for evidence. This document is the decision layer.

## The frame

The es incident closed with three facts: memorization pressure is inverse to
corpus size, lr does not rescue, and bounded adaptation at 320 narrow clips is
value-negative. The 2026 literature names the failure we measured: acoustic
narrowing (arXiv 2611.18653), with a published protocol — evaluate on an
independently produced distribution, use base-referenced selection. Scale-up
is therefore not "more data"; it is more data of independent distributions,
validated by instruments that cannot be gamed by narrowing.

## Scale arithmetic (from corpus doc section 1)

3000 steps x batch 64 at <= 4 epochs requires >= 48,000 distinct clips,
roughly 80-120 h at 6-9 s/clip. That is the floor. The diversity axes that
matter: speaker count, register, acoustic conditions, text domain.

## Phase 0 — build the admission lattice first (local, zero quota)

Lattice A (corpus admission) does not exist in the repo today — no dedup, no
DNSMOS, no LID, no diversity measurement. Building it is a precondition for
ingesting anything at YODAS scale, and it is all locally runnable on the Air.
Order of implementation, each independently valuable:

1. A0 manifest linter + A2 duration/rate stats (pure repo code, hours)
2. A6 ASR back-transcription agreement on samples (whisper + qwen lanes
   already exist and are register-accepted)
3. A4/A5 language-id pair (whisper LID + GlotLID v4 — needs provenance row)
4. A7/A8 DNSMOS + SigMOS ONNX (MIT, needs provenance rows)
5. A9 dedup + A10 speaker diversity (ECAPA-TDNN — needs provenance row,
   threshold must be re-derived, not copied)
6. A11 composite admission score

In parallel: write the new provenance rows (DNSMOS, SigMOS, ECAPA-TDNN,
GlotLID v4, Vendi) per project rule 2 before any of them touches a shard.

## Phase 1 — first scaled shard: Spanish from YODAS v3 (Kaggle/Colab-scale job)

Corpus choice per ranked shortlist: YODAS v3 es is rank 1 (largest, newest,
in-the-wild conversational, ungated anonymous HTTPS, word-level timestamps).
VoxPopuli es (CC0) is the register complement and the only CC0 anchor.

The acquisition path is a filtering pipeline, not a download: terabytes of
shards pass through lattice A and yield a few hundred hours of admitted
clips. The output shard target: ~50k+ distinct clips across thousands of
speakers, mixed registers, with the admission decision recorded per clip.

Validation of the shard BEFORE training: lattice A reports plus A10 diversity
report compared against the MLS shard as the narrowing reference.

## Phase 2 — training with the validation lattice armed

Same recipe as the proven e320 path, but now exposure stays bounded by data
volume rather than step count. Post-training: lattice B — B0 conditioning
probe (exists), B1 hardtext matrix (exists), B2/B3 held-out-domain
base-referenced readout (needs a held-out suite built from an independently
produced source — e.g. MediaSpeech broadcast or VoxPopuli held out from
training), B4 output diversity, B5 naturalness alarm pair.

Success criterion, pre-registered: the fine-tune must beat stock on the
held-out-domain matrix in at least the target categories with no category
regressing beyond noise under paired bootstrap. That is the published
anti-narrowing protocol and it is stricter than anything the project has run.

## Phase 3 — French mirrors Phase 1-2

French adds Emilia-YODAS fr (7.4k h pre-annotated, CC-BY mirror) to the
YODAS/VoxPopuli core. Same lattices, no new tooling.

## Open decisions for the user

1. Quota allocation: Phase 1 filtering is a Kaggle/Colab-scale CPU job
   (terabytes streamed, ASR + DNSMOS on samples). Confirm the spend.
2. Held-out-domain source per language: MediaSpeech (small, broadcast,
   CC-BY) vs a VoxPopuli held-out slice (large, formal, CC0). Default:
   VoxPopuli held-out for scale, MediaSpeech as the second independent check.
3. Whether synthetic-data augmentation (teacher-generated speech over diverse
   text) is in scope; the corpus doc flags it as coverage-not-diversity.


## Update 2026-12-24: Phase 0 built, Phase 1 pipeline validated, alignment finding

Phase 0 is complete ahead of the rest: training/admit.py implements lattice A
(structure, rate, whisper LID + back-transcription agreement, DNSMOS, ECAPA
speaker dedup/diversity, glotlid text-LID), validated on a controlled shard
where every corruption class is caught by its designed lane (commit a9924b7,
6579e86). Provenance rows for the new instruments are in the register.

training/yodasprep.py implements the YODAS v3 acquisition pipeline: metadata
selection validated on the real es parquet (525 videos yield 5619 candidate
clips, 8.17 h — about ten tars suffice for the 50k-clip target), streaming tar
extraction validated live end-to-end (60 real clips cut from a 1.5 GB streamed
slice, commit 601af7c).

The first real-data admission run is the finding that shapes Phase 1: only
2/60 raw candidates passed clean, with whisper cer_hard_reject on 35/60.
Bisecting the failures showed the reference content IS present in the audio
near the captioned time — YouTube caption timestamps drift by seconds, so the
naive cut slices the wrong audio. This is the known caption-alignment problem
and the reason the lattice doc made the forced-alignment lane (A6b,
Qwen3-ForcedAligner-0.6B) part of the lattice. Phase 1 therefore has a
mandatory realignment stage: cut generously, forced-align against the
transcript, re-cut tightly, keep only clips whose alignment covers the
transcript. The measured raw yield is a floor, not the final yield — how much
is recoverable depends on the realignment stage, which is the next
implementation priority. DNSMOS ovrl below floor on 46/60 raw clips is partly
the same cutting defect (cuts include non-speech edges) and partly genuine
in-the-wild noise; re-measure after realignment before calibrating thresholds.
