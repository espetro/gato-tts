# MPS training measurements, M4 MacBook Air 24GB (2026-12-23)

Measured with `training.pilot --device mps` on the es 320-clip shard, precomputed
latents, `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (required: the default allocator
cap misreads unified memory and caused the first batch-2 OOM at a fake ceiling).

## Fit and throughput matrix, 10-step bursts

| config | median s/step | throughput | fits |
|--------|---------------|------------|------|
| fp32 batch 1 | 2.06 | ~0.5 rows/s | yes |
| fp32 batch 2 | 1.61 | ~1.2 rows/s | yes, only with watermark 0.0 |
| bf16 batch 2 | 1.75 | ~1.1 rows/s | yes |
| bf16 batch 4 | 1.80 | ~2.2 rows/s | yes |

bf16 is not faster per step than fp32 (bf16 compute is not natively accelerated
on this part) but halves activation memory, which buys batch 4, and batch 4
doubles throughput. Consistent with the playbook: activations dominate.

## Sustained thermal behavior, 400 steps bf16 batch-4 (~12 minutes)

Step time by thirds: 1.64 -> 1.77 -> 1.89 s/step. The fanless Air throttles
about 15% over 12 sustained minutes, gradually, no cliff. Mean 1.77 s/step
(2.3 rows/s), final loss still descending, clean export. Extrapolation beyond
12 minutes is unverified; even at the degraded rate a 3000-step proof-scale
run is ~1.6h local versus ~70min on Kaggle T4 once queue, push and harvest
are counted, at zero quota cost.

## Honest caveats

- 10-step loss parity is not a bf16 numerics verdict. Losses converge
  similarly but divergence over thousands of steps is unmeasured. bf16 stays
  opt-in (`--dtype bf16`) until a longer parity run exists.
- torch.mps.current_allocated_memory at step end is an instantaneous reading,
  not a peak; peak memory per configuration is still unmeasured properly.
- torch.compile is active in the fork's Muon polar-express path on 3.13;
  compile warmup cost is in the first step only.
