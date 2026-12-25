# Optimizer contract incident

2026-12-25. Every fine-tune run through `PocketBackend.step()` trained with the wrong learning rate and without gradient accumulation.

## What was wrong

Upstream's optimizer groups carry `lr_scale` but no `lr`. Upstream's training loop writes `lr_at(step) * lr_scale` into each group on every step. Our glue reused the optimizer and rewrote the loop without that line, so the groups kept the class defaults of `MuonWithAuxAdam`. The same rewrite dropped the `grad_accum_steps` loop, the warmup and the non-finite gradient check.

| | intended | actual |
|---|---|---|
| Muon lr | 5e-4 | 0.02 |
| AdamW lr | 2e-5 | 2e-4 |
| warmup | 100 steps | none |
| effective batch (es-mps-scaleup-v1) | 64 | 2 |

Muon orthogonalizes its update, so step size follows lr and not gradient size. A wrong lr moves the weights by the same amount however small the gradient is.

## Evidence

Read from the optimizer state inside the saved checkpoints, and from the relative L2 distance to the released Spanish weights.

| checkpoint | transformer drift, raw | transformer drift, EMA |
|---|---|---|
| es-mps-proof-v3, step 30 | 0.145 | 0.002 |
| es-mps-scaleup-v1, step 4000 | 1.828 | 1.479 |

The older Kaggle checkpoints were not reread. They used the same step code, so the same rates are inferred, not measured.

## Why it went unnoticed

- Two runs with a 10x difference in lr gave identical results. That was read as "lr does not matter". Identical results from different settings mean the setting is disconnected until shown otherwise.
- Only the loss was logged. Learning rate, gradient norm and held-out error were not.
- The tests covered the arguments we build, not what the optimizer received.

## Fix

`step()` now follows upstream's loop, and the pilot logs lr, gradient norm and micro-batch count on every step. Three tests in `training/tests/test_pocket_glue.py` fail on the old code. `steps_done` is saved with the loader position so a resumed run continues its schedule.

## A second defect, caught before it cost a run

Upstream's `shrink_width` leaves the flow head input, the EOS head and `z_proj` unseeded when a narrow student is cut from a teacher without a z bottleneck, which is the case for the released Spanish model. `attach_distillation` then freezes both heads at random values. `restore_teacher_heads` copies them from the teacher and `fit_z_proj` solves for the projection.
