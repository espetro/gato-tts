# Device speed and memory plan: MPS and CUDA

Date: 2026-12-28. Status: measured, agreed in direction, execution pending.

This plan follows from a directive with three parts: on MPS and CUDA we want the maximum speedup
and lean memory; systems that underperform should still work; and offloading to CPU or disk is a
fallback and a safety mechanism to avoid OOMs, not an optimization.

Everything below was measured on this machine (M4 Air 24GB, macOS, torch 2.9.1, repo `.venv`)
against the real Kitten Pico checkpoint and the real `ops/pico/train.py` Trainer, not against a
toy layer. Scripts: `/tmp/bf16_probe.py`, `/tmp/bf16_cause.py`, `/tmp/lstm_boundary.py`,
`/tmp/bf16_ops.py`, `/tmp/bf16_critics.py`, `/tmp/bf16_selective.py`, `/tmp/profile_step.py`,
`/tmp/fallback_cost.py`, `/tmp/copy_source.py`, `/tmp/step_parts.py`, `/tmp/fused_ops.py`,
`/tmp/fused_verify.py`, `/tmp/compile_probe.py`, `/tmp/real_trainer_opt2.py`.

## 1. The headline results

| candidate | result | verdict |
|---|---|---|
| `AdamW(fused=True)` | optimizer 47.0 ms to 16.1 ms in isolation; whole step **1.03x** measured through the CLI, identical loss | **ship** |
| bf16 over the whole model | 1188.3 ms to 1408.0 ms, **0.84x** | **reject on MPS** |
| selective bf16 (LSTM excluded) | 1169.1 ms to 1353.4 ms, **0.86x** | **reject on MPS** |
| `torch.compile` on the decoder | 179.1 ms to 521.8 ms, **3x slower**, max abs diff 11.59 | **reject on MPS** |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` off | 998.2 ms to 1124.3 ms, 1.13x slower | **keep it on** |
| activation checkpointing of the decoder | whole decoder: 0% less peak memory for 1.41x compute. Per generator submodule: 3.238 GB to 1.082 GB, **67% less peak for 1.29x compute**, bit-identical gradients | **ship as a flag, per submodule** |
| `save_on_cpu` | 995.2 ms to 9615.2 ms, 9.7x wall-clock for 20x live memory | **fallback only** |
| disk offload | 4.46 GB/s, about 10x slower than the in-memory copy | **fallback only** |
| CUDA graphs on MPS | `CUDAGraph` is a dummy base class; no `mps_graph` backend in torch 2.9.1 | unavailable |

The first table row is the only win, and it is worth 31 ms per step out of a roughly 1400 ms step. The honest end-to-end figure is **1.03x**, not the 1.18x a first measurement suggested, and section 4 explains why.

## 2. Why the dtype story reversed

`training/dtypesel.py` carried the claim that MPS bf16 is the measured default, because a probe
measured bf16 3x faster than fp32 on `Linear(1024,1024)`. **That does not transfer to our model,
and the reason is architectural.** MPS has no native bf16 convolution kernel at useful widths, and
our model is convolution-dominated rather than matmul-dominated.

Measured per op, batch 16, MPS, fp32 against bf16:

| op | fp32 ms | bf16 ms | ratio |
|---|---|---|---|
| conv1d 256->128 k7 g1 | 0.426 | 0.458 | 0.93x |
| conv1d 128->64 k7 g1 | 0.155 | 0.189 | 0.82x |
| conv1d 64->32 k7 g1 | 0.090 | 0.227 | 0.40x |
| conv1d 256->256 k7 g8 | 0.179 | 0.222 | 0.81x |
| conv1d 128->128 k7 g8 | 0.093 | 0.134 | 0.69x |
| conv1d 256->256 k3 g4 | 0.194 | 0.269 | 0.72x |
| convt1d 256->128 k16 s8 | 15.567 | 9.725 | 1.60x |
| convt1d 128->64 k8 s4 | 0.830 | 1.121 | 0.74x |
| convt1d 64->32 k4 s2 | 0.235 | 0.209 | 1.12x |
| istft n_fft=20 hop=5 | 0.771 | 0.476 | 1.62x |
| istft n_fft=1024 hop=256 | 3.353 | 2.881 | 1.16x |
| matmul (2048,256)@(256,256) | 0.158 | 0.181 | 0.87x |
| matmul (2048,256)@(256,512) | 0.230 | 0.302 | 0.76x |
| conv2d 1->32 k(5,1) s(3,1) | 0.20 | 0.24 | 0.84x |
| conv2d 32->128 k(5,1) s(3,1) | 0.53 | 0.64 | 0.83x |
| conv2d 128->512 k(5,1) s(3,1) | 4.82 | 4.73 | 1.02x |
| conv2d 512->1024 k(5,1) s(3,1) | 81.13 | 36.32 | 2.23x |
| conv2d 16->16 k(5,5) s(2,2) | 0.25 | 0.40 | 0.62x |
| critics forward, 8 rows 0.8 s | 18.36 | 33.94 | 0.54x |
| critics forward and backward | 97.4 | 153.5 | 0.58x |
| mel loss | 13.46 | 13.40 | 1.00x |

**The rule that falls out: on MPS, bf16 pays off only on the widest convolution and on iSTFT, and
loses everywhere else.** A blanket autocast is a net loss of 16% to 18%.

Two hard boundaries fall out of the same measurement:

- **The LSTM has no MPS kernel.** `torch.nn.LSTM` on MPS raises `Placeholder storage has not been allocated on MPS device!`. With the fallback flag it runs on the CPU, and under bf16 autocast it
  raises `input must have the type torch.float32, got type torch.bfloat16`, because the CPU kernel
  is fp32-only. The predictor holds four bidirectional LSTMs of 320 to 96. They cost about 3 ms of
  a 1300 ms step, so they are not the bottleneck, but **no MPS training path may put an LSTM under
  autocast**.
- **The LSTM is faster on MPS than on the CPU at the long sequence**, contrary to the fallback
  framing: at sequence 2048, MPS is 40.45 ms against 151.73 ms on the CPU, and the two copies
  cost 1.70 ms and 1.50 ms. The fallback path is only a win for short sequences.

## 3. Where a step actually spends its time

The step is launch- and transfer-bound, not compute-bound. Profiling one real step, batch 16,
stretch 64, fp32, with `record_shapes=True`:

| op | self CPU | calls |
|---|---|---|
| `aten::copy_` | 622.8 ms (64.5%) | 707 |
| `aten::upsample_nearest1d` | 135.7 ms (14.1%) | 4 |
| `aten::linear` | 36.8 ms | 1673 |
| `aten::_lstm_mps` | 23.1 ms | 2 |
| `aten::linear_backward` | 19.6 ms | 558 |
| `aten::mps_convolution_backward` | 6.1 ms | 99 |

The copies concentrate on two shapes, `[16, 192, 128]` with 22 calls and `[16, 192, 2048]` with 2
calls, which are the LSTM activations and the expanded alignment matrix. The model is small enough
that most of the time goes into per-tensor kernel launches and buffer traffic rather than
arithmetic.

Steady-state per-step costs on the real model (553 parameter tensors), measured after warmup:

| part | ms |
|---|---|
| model forward and backward | about 1000 |
| critics, three passes | 140.6 |
| AdamW step | 41.6 |
| `clip_grad_norm_` | 16.6 |
| EMA Python loop over 553 tensors | 2.2 |

The optimizer and the clip are pure launch overhead over hundreds of small tensors, which is why
the fused optimizer helps and why the gradient clip cannot be improved the same way:
`torch.nn.utils.clip_grad_norm_(..., foreach=True)` **raises on MPS** with `foreach=True was passed, but can't use the foreach API on mps tensors`. It is available on CUDA.

## 4. The fused optimizer, verified

`AdamW(fused=True)` cuts the optimizer from 46.99 ms to 16.14 ms at the real four-group
configuration, a 2.9x speedup on the optimizer and 31 ms saved per step. On a step of roughly
1400 ms that is about 2%, and the end-to-end measurement through the CLI agrees at **1.03x**.

Verification performed:

| check | result |
|---|---|
| multiple parameter groups with distinct lr and weight_decay | supported, as `train.py` needs |
| numerical equivalence against `foreach=True` over 30 steps | max parameter divergence 7.153e-06 |
| together with `torch.amp.GradScaler` | supported, which the CUDA fp16 path needs |
| on CPU | supported, so the same code path serves every backend |

### The measurement trap: why a first pass claimed 1.18x

An early in-process measurement built a fresh Trainer for each mode and reported 1205.5 ms against
1018.8 ms, which would be 1.18x. That number is not trustworthy, and the later measurements show
why. A direct A/B with the same data and alternating modes gave 2.061x, 0.819x, 1.153x, 0.994x,
1.007x, 0.991x over six rounds: the first rounds are dominated by warmup and thermal state, and
the comparison only stabilizes once both variants are warm. A CLI A/B that ran fused first and
default second gave 0.886x, which is the same trap in the other direction.

The fair CLI A/B, with the order alternated and repeated, gave:

| variant | cumulative s/step |
|---|---|
| fused | 1.409, 1.549 |
| default | 1.481, 1.560 |

Median 1.479 against 1.521, so **1.028x**. This is the honest figure.

Three lessons, which apply to every future speed claim on this machine:

1. **Never compare a fresh Trainer against a warm one.** MPS compiles a graph per input shape, and
   the first steps carry that cost.
1. **Alternate the order and repeat.** The M4 Air has no fan, so thermal state drifts over a run.
1. **Do not trust a cumulative average over a short run.** `train.py` logs `s_per_step` as a
   cumulative mean since the start, which includes the warmup and never fully leaves it. Steady-state
   numbers need a per-step delta, or a longer run.

For reference, the isolated optimizer cost at the real four-group configuration, median of 15
measurements with gradients already present, was 46.99 ms against 16.14 ms, which is where the
31 ms saving comes from and which bounds the whole-step effect at about 2%.

### End-to-end measurement, honest version

| measurement | result |
|---|---|
| in-process, alternating modes, same batch | 2.061x to 0.991x over six rounds, warmup-dominated |
| CLI, one order | 0.886x, same trap |
| CLI, alternating order, repeated | **1.028x** |
| isolated optimizer, real config | 46.99 ms to 16.14 ms, 2.9x |

The loss was identical to 8.0349 and peak memory did not change. The EMA cadence bought nothing
measurable and was dropped.

`ops/pico/optim.py` records the optimizer choice in the run's `start` event, and
`PICO_DISABLE_FUSED_ADAMW=1` disables the fused path for A/B measurement or for a broken torch
build. A test asserts the fast path is really selected, so a future torch build cannot silently
lose it.

## 5. What is rejected, and why it is worth recording

- **bf16 on MPS** is rejected by measurement, 0.84x. The MPS dtype default stays fp32 and the
  docstring is corrected, because it currently claims the opposite.
- **`torch.compile`** is rejected on MPS for the decoder, 3x slower and numerically divergent with
  a max absolute difference of 11.59 on the output waveform. That divergence alone disqualifies it.
- **Turning the MPS fallback flag off** is rejected, 1.13x slower with it off. The flag stays on,
  and the LSTM result above shows why: the fallback path still lets the long-sequence LSTM run on
  the MPS kernel.
- **Zero-stuff plus `conv1d` in place of `ConvTranspose1d`** is a research candidate, not a plan
  item. It measured 1.48 ms against 3.88 ms and 1.36 ms against 3.27 ms on the decoder's two
  upsampling layers, which is 2.6x, but no padding and offset combination reproduced the
  `ConvTranspose1d` output exactly, so the equivalence is not established.
- **EMA every N steps** is dropped, because it buys under 1 ms per step.

## 6. The plan

### Phase 1. Native speed

**Delivered in this session:** the fused optimizer in `ops/pico/train.py` through
`ops/pico/optim.py`, with the backend recorded in the run's `start` event, the
`PICO_DISABLE_FUSED_ADAMW` kill-switch, and `training/tests/test_optimizer_fastpath.py`; the dtype
policy correction in `training/dtypesel.py` with its test asserting the measurement; the CUDA fp16
allowance in `training/runconfig.py`. Suite: 984 passed, 2 skipped.

**Pending:**

1. ~~Fused AdamW in `ops/pico/train.py`~~ **done**, for both the model optimizer and the critics
   optimizer, with a capability-probed fallback and the choice logged in the `start` event.
1. **The same fused optimizer in the CUDA venue path: already done upstream.** The pinned
   `kyutai-labs/pocket-tts` fork's `training/train_utils.py:247` already passes
   `fused=device.type == "cuda"`, so the venue path has had it since the fork was pinned. This
   measurement adds the MPS data point, that fused is also 2.9x faster on the optimizer on Apple
   Silicon, which is what `ops/pico/train.py` needed. No upstream change is required, and the
   fork is not modified.
1. **Correct the dtype policy so it matches measurement.** **done**: `training/dtypesel.py` keeps
   MPS on fp32, with an explicit `--dtype bf16` override that carries the measured note that it is
   a loss on this convolution-dominated model, and the test asserts the measurement rather than
   the word "unverified". `training/runconfig.py` gains `cuda/fp16` in `ALLOWED_DTYPES` and a
   `BATCH_CEILINGS` entry, because `select_dtype` already returns fp16 for T4-class GPUs and the
   config could not express a T4 run at all. T4 is the free-cloud venue, so this unblocks real
   remote runs.
1. **CUDA-side measurements that MPS cannot show**, to be run on a Kaggle T4: `foreach` gradient
   clip, TF32 matmul, `channels_last` on the convolutional stacks, and fused attention if the
   shapes allow. Each is a measurement with a verdict, not a default flip. The `foreach` gradient
   clip is known to raise on MPS, so it is the first candidate to measure on CUDA.
1. **A speed regression test.** The harness records per-step seconds and peak memory, and a
   change to the training loop that costs more than 10% of step time without a written reason
   fails a check. The measurement trap in section 4 is the specification for how that test must
   be run: warm up both variants, alternate the order, repeat, and compare steady-state deltas
   rather than cumulative means.

### Phase 2. Lean memory, with offload as the safety net

**Delivered in this session:** `ops/pico/memguard.py`, with `--checkpoint`, `--save-on-cpu` and
`--memory-ladder` flags in `ops/pico/train.py`, and `training/tests/test_memguard.py`.

6. **Activation checkpointing of the decoder, behind a flag.** **done**, as `--checkpoint`, and
   **corrected**: the first implementation checkpointed the whole decoder, which turned out to be a
   peak-memory no-op. The correction and its measurements are in section 6.1 below.

1. **An automatic degradation ladder for machines that underperform.** **done**, as
   `--memory-ladder`. On an out-of-memory error the run steps down through checkpointing, the piece
   size, the stretch, the micro-batch and CPU offload, retrying and recording every rung as a
   `memory_ladder` event. Checkpointing comes first because it changes no numbers at all, so it is
   the cheapest rung to take. The effective batch stays invariant, because the accumulation count
   compensates for a smaller chunk. This is what makes an 8 GB M1 work: stretch 32 with batch 8, or
   stretch 16 with batch 16, fits comfortably given a 7.24M-parameter model whose weights are
   14.5 MB at bf16, so **no offload is needed to reach the 8 GB target**. Measured peak memory by
   stretch on the real Trainer: 4.665 GB driver at stretch 64, 3.200 GB at 32, 2.449 GB at 16.

1. **Offload as the last rung of the ladder, and only that.** **done**, as `--save-on-cpu`.
   `save_on_cpu(device_type="cpu")` works on MPS and needs the explicit `device_type`, because the
   parameter's default is `"cuda"`. It is a rung of the ladder and never a default, because on
   unified memory a copy is a scheduling win rather than a capacity win and the copy dominates the
   cost. Disk offload stays the final rung: about 10x slower than the in-memory copy, and it grows
   a file per saved tensor per step.

### 6.1 Correction: checkpoint granularity, measured twice

The first implementation wrapped the whole decoder in `torch.utils.checkpoint` and reported a large
memory win. That figure measured **saved activations while they were live**, not **peak memory**.
The two are not the same thing, and the distinction is the whole point of the correction.

**Why whole-decoder checkpointing does not reduce peak memory.** The backward pass has to recompute
the region to get its activations back, so the peak of a forward+backward step is set by the moment
when the recomputed activations and the gradient buffers coexist. Inside a single checkpointed
region that moment is just as large as it was without checkpointing. The only way to lower the peak
is to split the region, so that only one part's activations exist at a time.

Measured on the real Kitten Pico decoder, forward+backward, batch 16, stretch 64, MPS, peak driver
memory over the pre-step baseline (median of six timed steps, order alternated):

| granularity | peak driver | vs baseline | median step |
|---|---|---|---|
| none | 3.238 GB | - | 441 ms |
| **whole decoder (the first implementation)** | **3.230 GB** | **-0.2%** | 624 ms |
| whole generator | 3.238 GB | 0% | - |
| per generator upsampling stage | 2.164 GB | -33% | 585 ms |
| resblocks only | 2.156 GB | -33% | 521 ms |
| **per generator submodule (shipped)** | **1.082 GB** | **-67%** | 571 ms |

At batch 8 the same two endpoints are 1.493 GB against 1.082 GB for per-stage, so the win is not a
batch-16 artifact. Whole-decoder checkpointing was paying 41% more compute for nothing.

**Why per-submodule wrapping also fixes the RNG problem.** The first implementation used
`preserve_rng_state=False` because `torch.utils.checkpoint` does not track the MPS generator, and
accepted that the recomputation drew fresh harmonic noise. That was a real numerical difference:
367 of 467 parameter gradients differed by more than 1e-6. The shipped version does not need the
trade at all. The noise is drawn in `generator.m_source`, which runs outside the wrapped
submodules, so recomputation never redraws it. Verified on the real decoder, with a fixed seed:

| check | result |
|---|---|
| forward waveform, plain against checkpointed | max abs diff **0.0** |
| every decoder parameter gradient | max abs diff **0.0** |
| end-to-end `Trainer.forward`, waveform | max abs diff **0.0** |
| end-to-end `Trainer.forward`, decoder gradients | max abs diff **0.0** |
| end-to-end `Trainer.forward`, all 549 gradients | max abs diff 1.9e-06 |

The 1.9e-06 is on a BERT token-type embedding, which is outside the checkpointed region. It is an
MPS reduction-order effect, not a checkpoint effect: the decoder's own gradients are exactly zero.

**Implementation note.** The wrapper patches each generator submodule's `forward` in place, rather
than copying Kitten's generator loop. A copied loop would drift the next time Kitten changes; the
patch cannot. Regions are skipped under `no_grad` and when no input requires a gradient, so
inference and validation pay nothing. `set_enabled` installs and restores the wrappers, which is
what lets the memory ladder take the checkpoint rung mid-run without rebuilding the model.

**End-to-end effect.** On the real training CLI with the synthetic set, six steps, batch 16,
`--checkpoint --memory-ladder`, driver memory at step 1 fell from 5.0 GB to 3.6 GB and the loss
trajectory tracked the uncheckpointed run. Training suite 638 passed, 2 skipped; eval suite 364
passed. Harnesses: `/tmp/ckpt_modes_v2.py`, `/tmp/verify_shipped_ckpt.py`,
`/tmp/verify_trainer_equiv.py`, `/tmp/ckpt_compare.py`.

### 6.2 The ladder, exercised to its floor, and two bugs it exposed

A degradation ladder that is never forced to fail is an untested ladder. These runs cap MPS memory
with `--max-gb` and watch the run recover. All use the real CLI on the synthetic set.

| cap | rungs taken | outcome |
|---|---|---|
| 4.0 GB | checkpoint | 4 steps, driver 3.6 GB |
| 2.4 GB | checkpoint, piece 8 | 3 steps, driver 1.9 GB |
| 1.5 GB | checkpoint, piece 8, piece 4 | 2 steps, driver 1.4 GB |
| 1.35 GB | checkpoint, piece 8, 4, 2, 1 | 3 steps, driver 1.2 GB |

Checkpointing is taken first every time, before any rung that changes the shape of the work, which
is the point of putting it first. The last row reaches the ladder's piece floor and still completes.

**Bug 1: a retry could not train the critics.** `piece_step` freezes the critics with
`requires_grad_(False)` while they judge the generated audio, then restores them at the end. An OOM
between those two points skipped the restore, so the retry raised "element 0 of tensors does not
require grad" on the critic loss and the run died. The restore is now in a `finally`, and the OOM
handler clears both optimizers' gradients and re-enables the critics before retrying. Clearing
gradients matters for a second reason: an OOM part-way through a piece loop leaves partial
accumulation behind, and retrying without clearing it would double-count the pieces that succeeded.

**Bug 2: a piece of one row gave the critics an empty batch.** The critics judge every other row,
`slice(self.step % 2, None, 2)`. On an odd step with `piece=1` that slice is empty, and the first
critic's `reshape` failed on a zero-element tensor. This is a pre-existing bug, not one the ladder
introduced: the previous CLI rejected `piece < 2`, and the ladder was the first thing able to reach
it. A single-row piece now always takes its one row. Behaviour at every other piece size is
unchanged, which the loss values confirm: a plain six-step run and a checkpointed six-step run now
produce identical numbers at step 1.

Combined suite after these fixes: **1005 passed, 2 skipped**.

### Phase 3. The product work

The naturalness programme is unchanged and is described in `2026-12-28-round-plan.md`: probes move
into the harness, suites are added for the released languages, the pack format gains versioned
metadata, the control-response probe measures what the style vector can actually control, the
listener instrument collects paired preferences, and then the zero-training wins, the training
changes, and the composition experiments.

## 7. The gate for Phase 1 and Phase 2

A change in this plan ships when all of these hold:

1. The measured step time does not regress, and the change's own effect is measured on the real
   Trainer, not on a toy layer.
1. The loss curve and the produced audio are unchanged within the tolerance the run already
   tolerates. The fused optimizer's 7.153e-06 parameter divergence over 30 steps is the reference
   for what "unchanged" means.
1. `eval/ttseval` still reports the same WER on the release suite, because the harness is the
   only thing that grades this project.
1. The change is recorded in `docs/decisions.md` with its measurement, so it is not re-litigated.

## 8. Open items

- The CUDA-side measurements in item 4 need a venue. `ovhcloud` has no GPU and `brioso-gpu-worker`
  is offline, so the free tier is the T4 on Kaggle, and the AGENTS rule on paid compute applies.
- The zero-stuff plus `conv1d` equivalence needs a derivation before it can be an option.
- The MPS Metal driver grows without bound and `torch.mps.empty_cache()` does not return it, which
  is why `ops/pico/train.py` clears the cache above 9 GB and why `training/pilot.py` has the
  restart mechanism. Any new memory lever must be measured against the driver figure, not the live
  tensor figure.
