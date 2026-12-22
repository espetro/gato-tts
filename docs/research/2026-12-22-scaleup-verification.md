# Cross-harness verification: scale-up training kernels (es/fr/de)

Date: 2026-12-22. Verifier: adversarial review of opencode2's scale-up
delivery (commits 107fd98, fbab0bd). Scope: `ops/kaggle/{es,fr,de}_train/
build-scaleup/`, `ops/kaggle/es_train/{assemble.py,kernel_template.py}`,
`training/shardprep.py`, against the plan (`docs/research/2026-12-22-scaleup-shard-plan.md`).
Verdict up front: **PASS with caveats** — all six checks pass; the two
caveats (alignment extrapolation basis, balance-relaxation visibility in
coarse markers) are documented below and do not block the es/fr proof gate.

## 1. Scale correctness of the shard build — PASS

**de reservoir memory.** Arithmetic re-derived from the code and measured
inputs: reservoir capacity is `limit * RESERVOIR_OVERSAMPLE` = 8000 × 4 =
32000 clips (`training/shardprep.py:861,1025`). Mean opus clip size from the
committed proof shard: 387 MB / 8000 ≈ 48.4 KB → 32000 × 48.4 KB ≈ 1.55 GB
held in RAM as resident `_ReservoirEntry.audio` bytes. The transcript index
is the full corpus's transcripts: 476805 entries (measured, provenance
sidecar `ops/kaggle/shard_kernel/out-de/shard/shard_manifest.provenance.json`),
plus a parallel `speakers` dict — at ~100 chars of German text plus Python
str/dict overhead that is 0.2–0.4 GB, not 0.2 GB exactly; opencode2's 1.7 GB
estimate is the right order, plausibly 1.8–2.0 GB at peak. Against the
Kaggle GPU-shape RAM (~29 GB), the reservoir uses under 7%; even a worst-case
halved-RAM session leaves 10x headroom. Disk is trivial: the reservoir path
never writes the corpus to disk (streamed via `r|gz` from the HTTP response;
a mid-pass stream break raises and writes nothing — verified in the embedded
`build_shard_reservoir`).

**es/fr streaming staging.** Peak staged = corpus tarball + extracted opus
clips, with the archive deleted before transcode (`(SHARD_DIR /
"corpus.tar.gz").unlink(missing_ok=True)` runs right after the build, before
`transcode_clips_to_flac`). Registry/committed sizes: es 14.66 GB (measured
download log) + 0.387 GB clips = 15.05 GB (72% of the 21.0 GB measured
disk); fr 17.05 GB + 0.387 GB = 17.44 GB = 83.0% — the "83%, fr is the tight
one" claim verifies exactly. `should_use_reservoir` (threshold 18 GB vs
`MLS_CORPUS_APPROX_GB` 14/16/29) resolves es/fr to streaming and de to
reservoir in-kernel; the resolved builder is logged in the `shard_spec`
marker and the run record.

## 2. Balance-cap math at 8000 — PASS (one visibility note)

The cap is `floor(limit * 0.10)` = 800 clips per speaker group and per book
group, applied inside the duration-eligible set by the one shared
`select_balanced` core that all three builders funnel into. Group-count
sufficiency: the cap needs ≥ 10 distinct groups per axis (ceil(1/0.10)).
Measured evidence: the German split has 236 speakers and 310 books (verified
against `metainfo.txt` per the balance doc), so 8000 clips capped at
800/group is satisfiable many times over on both axes. For es, the candidate
count 225494 is measured (proof bootstrap log, "indexed 225494
transcript-audio pairs"); the Spanish speaker count is not recorded in the
repo, but the streaming builder probes a 64000-clip pool (8x limit) before
balancing, and any realistic MLS split (es is the same size class as de's
236 speakers) offers far more than 10 groups. French is the unmeasured case,
exactly as the plan states; a thin pool surfaces as
`balance_cap_relaxed: true` in the provenance sidecar or a build failure,
not a silent short shard — the builders raise `RuntimeError` below the
requested count (`only {n} clips passed selection`) and the kernel fails
(`SystemExit`) below 7840 aligned rows.

The cap cannot relax silently: relaxation sets `balance_cap_relaxed: true`
in the provenance sidecar, which `publish_artifacts` copies to
`/kaggle/working`. Visibility note (caveat, not a defect): the relaxation
flag does not appear in the coarse `DE-KERNEL`/`<LANG>-KERNEL` stdout
markers; it is only in the sidecar and the detailed file log. A reviewer
reading only the marker stream would miss it. Cheap follow-up: add the
balance fields to the `shard_ready` marker.

## 3. Training-time arithmetic and the 21600 s backstop — PASS

10000 steps × 1.09 s/step (median from the proof run's step log; recent
steps in `ops/kaggle/es_train/out/es_out/train_log.jsonl` run 1.05–1.18
s) = 10900 s ≈ 3.0 h pure training. Backstop 21600 s gives a 1.98x margin
over the expected training time. Session total from the plan's own table:
build ~1280–1730 s + transcode 390 s + align 3225 s + latent precompute
(measured encode rate 1.3 s per 32-row item ⇒ ~250 items ≈ 325 s; the plan
honestly lists this as unmeasured at 8000 clips and bounds it by the proof
leg) + training 10900 s + deps/fork bootstrap a few minutes ≈ 4.6–4.8 h
against the ~12 h session cap. The backstop fits with wide margin.

Exit-3 path verified in the scaled kernels: `training/pilot.py`
(`_train_segment`) checks `--max-seconds` every step, writes a full
checkpoint and — because the finetune leg runs with `finalize=True` —
exports `model.safetensors` and ear-check samples before raising
`_BudgetExhausted`; `main` catches it, writes `pilot_report.json` with
`budget_exhausted: true`, and returns exit code 3. The kernel's `main` then
runs `publish_artifacts(exit_code)` unconditionally, copying `train_log`,
`pilot_report`, `model.safetensors`, `samples`, and both shard manifests to
`/kaggle/working`, records `exit_code` in `run_summary.json`, and returns 0
(so Kaggle does not mark the budget exit as an ERROR). The exit-3-publishes
-artifacts behavior is intact at the scale-up size.

## 4. Kernel isolation and embedded-module freshness — PASS

Metadata slugs: `joqsocjoq/tiny-tts-{es,fr,de}-train-scaleup` in
`build-scaleup/kernel-metadata.json`, distinct from the proof kernels'
`joqsocjoq/tiny-tts-{es,fr,de,ko}-train` (verified unchanged). A scale-up
push cannot overwrite a proof kernel. es/fr/de scale-up kernels differ from
each other only in language tokens (verified by diff). Re-assembling with
`assemble.py <lang> --variant scaleup` reproduces the committed `kernel.py`
and `kernel-metadata.json` byte-for-byte, and `assemble.py` embeds training
modules from `git show HEAD:` (not the working tree), so the pushed artifact
cannot carry uncommitted edits.

All six embedded modules (`pilot.py`, `pocket.py`, `shardprep.py`,
`checkpoint.py`, `dtypesel.py`, `tinymodel.py`) were extracted from each of
the three scale-up kernels via AST and diffed against the repo sources:
byte-identical in all 18 cases. The execution fixes are present in those
sources and therefore in the kernels: `PocketBackend.config_summary`
(pocket.py:436), the sample-dir `mkdir(parents=True)` in
`synthesize_samples` (pocket.py:481), model-config anchoring at the fork in
`resolve_backend` (pilot.py:336-345), and the opus→flac transcode stage with
a 98% completeness floor (`converted < 7840` → `SystemExit`) in the kernel
itself.

## 5. Alignment throughput assumption — PASS, basis reconciled

The proof log shows two different numbers for the same 320-clip run:
`tqdm` reports 82.75 s per audio-hour (≈ 80 s wall for the ~1 h proof
shard), while the `align_start`→`align_exit` markers measure 129 s of wall
(449 s → 578 s elapsed), i.e. 0.403 s/clip including subprocess spawn,
wav2vec2 model load, CUDA init, and manifest I/O. opencode2 extrapolated
the conservative end: 8000 × 0.403 = 3225 s ≈ 54 min. The throughput-only
basis (24.4 h × 82.75 s/h) gives ≈ 34 min, matching the task's "33 min not
54" arithmetic — both are extrapolations of real measurements, differing by
fixed startup cost, which amortizes toward zero at 8000 clips. The 54-min
figure overestimates the likely true cost and the alignment stage sits
outside the training backstop, so the error direction is safe for the wall
budget. Caveat recorded: alignment at scale is unmeasured (the plan says so
itself); if it lands nearer 34 min, the sessions are simply shorter.

## 6. Tests — PASS

`flock /tmp/tsc.lock .venv/bin/pytest ops/kaggle -q`: 88 passed.
`flock /tmp/tsc.lock .venv/bin/pytest training/tests -q`: 126 passed,
1 skipped (opt-in `MLS_DE_HEAD` byte-range test, pre-existing).

## Verdict

Clean pass on all six checks; no fixes applied (nothing defective found).
Two non-blocking follow-ups for the coordinator: (a) surface
`balance_cap_relaxed` in the coarse `shard_ready` marker, not only the
provenance sidecar; (b) treat the 54-min alignment figure as an upper bound
(≈34 min at the measured steady-state throughput) when reading the first
scale-up session's wall time. The es/fr proof-readout gate is not blocked by
anything found here.
