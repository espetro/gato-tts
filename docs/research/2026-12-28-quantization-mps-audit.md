# Quantization audit: int4 and int8 on Apple Silicon

Date: 2026-12-28. Status: measurements on this machine, with a verdict per path.

Question: can int8 or int4 run on the same hardware and the same layer as bf16? An earlier
round discarded int8 on MPS because it was slower. That conclusion was measured on the
fake-quantization path, which is not the same thing as an int8 matmul, so it was re-examined.

Hardware: M4 Air 24GB, macOS. torch 2.9.1, torchao 0.14.1, mlx 0.33.0, bitsandbytes 0.51.0.
Scripts live at `/tmp/int8_probe.py`, `/tmp/int8_paths.py`, `/tmp/int8_full_audit.py`,
`/tmp/torchao_api.py`, `/tmp/torchao_fixed.py`, `/tmp/torchao_deep.py`, `/tmp/mlx_quant_spike.py`,
`/tmp/mlx_boundary.py`, `/tmp/istft_parity.py`, `/tmp/boundary_final.py`.

## 1. Base torch on MPS has no int8 compute at all

- `torch._int_mm` on MPS raises `NotImplementedError: The operator 'aten::_int_mm' is not currently implemented for the MPS device`. It works on CPU and returns int32.
- The op `aten::_weight_int8pack_mm` exists in the registry, but there is no MPS kernel behind it.
- Quantized tensors cannot even be moved to MPS: `aten::empty_quantized` with arguments from the
  `QuantizedMPS` backend does not exist. There is no qint8 tensor on MPS.
- `torch.backends.quantized.engine` accepts `qnnpack` and rejects `fbgemm` as unsupported.

So the absence of int8 on MPS is a missing-kernel problem, not a slow-kernel problem.

## 2. The fake-quant path, which is what our QAT spike actually measures

Weight-only fake quantization with a straight-through gradient, on a `Linear(1024, 1024)`, batch
64, full training step:

| Path | Dense | Fake-quant int8 | Overhead |
|---|---|---|---|
| torch fp16 | 0.999 ms | 3.173 ms | 3.18x |
| torch bf16 | 0.437 ms | 2.625 ms | 6.01x |

Fake quantization is a dense floating-point matmul plus a round, scale, clamp and dequantize round
trip. It is not low-precision compute. The earlier "int8 is slower on MPS" conclusion was true of
this path and false as a statement about int8 in general.

## 3. torchao on MPS works, and is a dequantization fallback

torchao 0.14.1 on torch 2.9.1:

| Path | MPS forward | Backward | vs dense bf16 |
|---|---|---|---|
| `Int8WeightOnlyConfig` | 1.061 ms | OK | 11x slower |
| `Int8DynamicActivationInt8WeightConfig` | 10.850 ms | OK | 113x slower |
| `Int4DynamicActivationInt4WeightConfig` | 0.922 ms | OK | 10x slower |
| `Int4WeightOnlyConfig` | fails | | needs fbgemm-gpu-genai >= 1.2.0 |
| `Float8DynamicActivationFloat8WeightConfig` | fails | | CUDA >= 8.9 and MI300+ only |
| `Float8WeightOnlyConfig` | fails | | MPS has no float8 dtype |

Dense comparison on the same layer: fp32 0.096 ms, fp16 0.090 ms, bf16 0.092 ms.

The quantized weights are stored as `AffineQuantizedTensor` or `LinearActivationQuantizedTensor`
whose dtype reads `torch.float32` with a strided layout, and `grep` over torchao's `quant_api`
source finds zero mentions of `mps`. There is no MPS-specific kernel. torchao "works" on MPS by
dequantizing and running a dense float matmul, which is why it is slower than the dense path.

bitsandbytes 0.51.0 `Linear8bitLt` on MPS fails with a device mismatch; it is the CUDA path.
optimum and neural-compressor are not installed and are CPU-oriented in any case.

torchao 0.18.0 requires torch >= 2.11 and cannot be used, because `moshi` hard-pins
`torch < 2.10` and the project pins 2.9.1.

## 4. MLX has genuine low-precision kernels on this machine

MLX 0.33.0, `Linear(1024, 1024)`, batch 64, forward on the GPU:

| Path | ms/call |
|---|---|
| dense fp32 | 0.112 |
| dense fp16 | 0.052 |
| dense bf16 | 0.042 |
| **quantized 4-bit, group 64** | **0.034** |
| **quantized 8-bit, group 64** | **0.031** |

int8 is faster than bf16. Packed bytes for that layer: int8 1 048 576 plus 65 536 scales, which
is 3.76x smaller than fp32; int4 524 288 plus 65 536 plus 65 536, which is 7.11x smaller.

`mx.quantize` returns a 3-tuple `(w_q, scales, biases)` in affine mode and has no VJP, so a
gradient cannot be taken through it directly. The workable path is a manual fake-quant built from
differentiable ops, `abs`, `amax`, `round`, `clip`, `mul`, with `mx.stop_gradient` for the
straight-through term. That trains: `mx.value_and_grad(loss_fn, argnums=0)(module)` returns
gradients for the weights and the bias.

Timings for that manual STE path: dense fp32 forward 0.078 ms, int8 STE forward 0.109 ms, int8 STE
forward plus backward 0.172 ms, dense forward plus backward 0.121 ms. So int8 fake-quant training
in MLX costs about 1.4x a dense forward-backward, against 3x to 6x in torch.

## 5. The memory ROI of int8 weight training is near zero for our model

- Pico is 7.2M parameters: 14.40 MB at bf16, 7.20 MB at int8, 3.60 MB at int4. The best case
  saves about 10 MB.
- Activations: batch 16 by 512 tokens by 256 dimensions at 2 bytes is 4.19 MB per saved tensor, and
  a training step saves on the order of 40 such tensors, so about 167.8 MB. Activations dominate.
- Our real runs, from `log.jsonl`: `pico-ca/run1` used 8.40 GB median and 9.50 GB maximum driver
  memory at 2.75 s per step; `pico-gl/run2-fixed` used 2.50 GB at 4.06 s per step. The gap over live
  tensor sizes is the adversarial critics plus Metal driver growth, which `AGENTS.md` records as
  30 GiB of driver memory after 1081 steps with 5.4 GiB live, and which is why `--mps-restart-gb`
  must stay set.
- Only int8 or int4 *activation* quantization would move the activation figure, and that path
  measured 113x slower on MPS, so it is unusable here.

Measured on the real Pico Spanish checkpoint, batch 16, one forward and backward step:

| `--stretch` | audio length | driver after forward | live after forward | live after backward |
|---|---|---|---|---|
| 16 | 0.40 s | 2.265 GB | 1.830 GB | 0.100 GB |
| 32 | 0.80 s | 3.038 GB | 2.718 GB | 0.254 GB |
| 64 | 1.60 s | 4.737 GB | 4.274 GB | 0.426 GB |

Live memory collapsing after the backward pass is the signature of saved-for-backward activations.
Activations dominate the footprint and they scale with `--stretch`. Weights are 14.5 MB at bf16,
7.2 MB at int8 and 3.6 MB at int4, so the best case saves 7.3 MB. The AdamW fp32 master copy plus two
fp32 moments is 86.8 MB, six times the bf16 weight size. The critics are 1.12M parameters and the
model plus critics costs 0.076 GB of driver memory, so neither the critics' weights nor the
optimizer state is the problem.

**Verdict: int8 weight training buys 7.3 MB against a multi-gigabyte activation footprint. It is not
a memory fix.** The binding constraint is activations, and the levers that move them are activation
checkpointing, the decoder segment length and the piece size. This matches the low-bit training
literature: COAT (ICLR 2025) targets optimizer state and FP8 activations for a reported 1.54x
memory cut, integer-only training (2026) targets weights, gradients, velocity and activations
together for a 4x cut, and BitNet-style 1.58-bit QAT is explicitly an inference-efficiency
technique with no training-memory benefit.

### 5.1 Three of the four commonly suggested levers are already in our code

So they are not work items, and re-implementing them would be waste:

- **Critic audio cropping is already done.** `ops/pico/train.py:152` allocates the waveform as
  `SEG * 600` samples, `collate` picks a random stretch per row, and line 242 slices the critics to
  every other row inside a 0.8 s window. Lowering `--stretch` shrinks the critic window too, so one
  flag covers both the decoder and the critics.
- **Periodic MPS cache clearing is already done.** `train.py:419-420` calls
  `torch.mps.empty_cache()` when driver memory exceeds 9 GB.
- **Gradient accumulation is already done**, as `--piece`. `train.py:239-250` splits the step into
  pieces, each with its own backward and a `share` of the loss, so peak activation memory scales
  with `--piece` rather than `--batch`. The optimizer steps once per whole batch.

The one technique we do not have, and the highest-value memory lever left, is **activation
checkpointing** of the decoder resblocks, which hold the largest intermediate tensors. It costs
about 20% extra compute and is measured against the table above rather than assumed.

### 5.2 One correction to the same advice: our pack-producing loop is fp32 today

`ops/pico/train.py` runs fp32 with **no autocast at all**, which `grep` confirms: no `autocast` and
no `GradScaler` in the file. `training/pilot.py` and `training/pocket.py` do have the autocast
policy through `training/dtypesel.py`, so the project has the machinery and the pack-producing loop
simply does not use it. Adopting bf16 for `ops/pico/train.py` is therefore a real change with a real
numerics risk, and it needs the loss-scale and numerical checks that come with it, not just a
default flip.

## 6. The port boundary, if MLX is used

User directive: keep all code the same, build different only at the model layer, share the
training pipeline and model weights through safetensors, maximize reuse.

Verified on this machine:

- `mx.load()` reads Kitten's `kitten_tts_2_pico_es.safetensors` directly: 553 tensors, grouped as
  bert 25, bert_encoder 2, decoder 395, predictor 112, text_encoder 19.
- **iSTFT parity is exact.** `mx.fft.istft` against `torch.istft`, n_fft 20 and hop 5, max absolute
  difference 8.941e-08, relative 2.086e-07.
- **conv1d parity is 9.537e-07**, needing two mappings, both required: weight `(out, in, k)` to
  `(out, k, in)`, and input `(N, C, L)` to `(N, L, C)`, with the output transposed back.
- **LSTM needs one mapping.** MLX `Wx (16, 6)`, `Wh (16, 4)`, `bias (16,)` map to torch
  `weight_ih_l0`, `weight_hh_l0`, and `bias_ih_l0 + bias_hh_l0`, since torch splits the bias. Our
  predictor is bidirectional, with 36 LSTM tensors of which 18 are the reverse direction, so the
  MLX side needs two LSTMs with concatenated outputs.
- The checkpoint stores weight-normalized convolutions as `weight_g (out, 1, 1)` plus
  `weight_v (out, in, k)`. The port must re-pack them into plain weights. There are 156
  three-dimensional convolution weights and 75 two-dimensional linear weights.
- MLX has every layer needed: `Conv1d` including groups, `ConvTranspose1d`, `LayerNorm`,
  `GroupNorm`, `Linear`, `Embedding`, `GELU`, `SiLU`, `MultiHeadAttention`, `LSTM`.
- `mlx.optimizers` has both `Muon` and `AdamW`, which matters because our QAT spike found Muon
  materially better than AdamW under int4, with held-out loss 0.141 against 0.232.
- Note for anyone reading the API: `mx.istft`, `mx.stft` and `mx.rfft` do not exist at the top
  level. They live under `mx.fft`.

The consequence is that the model layer is a layout-mapping exercise rather than a rewrite. The
boundary is model forward, backward and optimizer step. Everything else stays torch: the data
pipeline (`ops/pico/prepare.py` and the `pico.Rows` memory maps), the losses in `ops/pico/train.py`,
the `log.jsonl` logging, checkpointing, `training/runconfig.py` and its `invariant_hash`, and the
`eval/ttseval` harness.

## 7. Test traps found along the way, recorded so they are not repeated

- `torchao.quantization.quantize_(model, config)` mutates the model **in place and returns None**.
  Using its return value as the module gives `TypeError: 'NoneType' object is not callable`.
- In torchao 0.14, `int8_weight_only(lin, Int8WeightOnlyConfig())` expects a **callable** config.
  Passing the instance gives `TypeError: 'Int8WeightOnlyConfig' object is not callable`.
- In MLX, `mx.value_and_grad(loss_fn)(module)` fails with a misleading message about
  "0 positional arguments". The correct form is `mx.value_and_grad(loss_fn, argnums=0)(module)`.
- `nn.quantize(lin, ...)` in MLX 0.33.0 mutates the module and returns None.
- `torch.istft` refuses a Hann window when the overlap-add condition fails for the given hop
  size; use a rectangular window for parity checks.
- `torch.autograd.graph.save_on_cpu` has a `device_type` parameter whose default is `"cuda"`. On
  MPS you must pass `device_type="cpu"` explicitly.
- **The decoder injects Gaussian noise in its forward** (`SourceModuleHnNSF`, `noise_std=0.003`,
  `torch.randn_like(sine_waves)`). Two forward passes with identical inputs are therefore not
  comparable unless the RNG is reseeded immediately before each. A gradient comparison that
  regenerated random inputs between calls reported a bogus max gradient difference of 10.4. Any
  equivalence test on this model must fix the seed first.

## 8. The offload question, measured

Three mechanisms, with the seed fixed and losses identical to 0.000e+00:

| Mode | ms/step | live after forward | driver after forward | max grad diff |
|---|---|---|---|---|
| baseline | 995.2 | 4.071 GB | 4.718 GB | 0 |
| `save_on_cpu(device_type="cpu")` | 9615.2 | 0.203 GB | 1.631 GB | 3.433e-05 |
| `checkpoint(use_reentrant=False)` | 1195.3 | 1.250 GB | 2.545 GB | 1.383e+00 |

`save_on_cpu` works on MPS and cuts live memory 20x and driver memory 2.9x, but costs 9.7x
wall-clock. On unified memory it moves tensors to a different allocator in the same RAM, so it is a
scheduling win rather than a capacity win and the copy dominates. It is a last-resort switch for
fitting a run into a smaller machine, not a default.

Activation checkpointing buys a 3.3x live-memory reduction for 1.20x compute in the live-after-forward
measure above. **Corrected 2026-12-28**: that measure is not the peak of a step. Checkpointing the
whole decoder is a peak-memory no-op (3.238 GB against 3.230 GB on the real decoder, batch 16,
stretch 64), because backward rebuilds the full activation tape inside the region, and it changed 367
of 467 gradients because `torch.utils.checkpoint` does not track the MPS generator and so redrew the
decoder's noise. Wrapping each generator submodule instead leaves the noise draw outside every
checkpointed region: measured peak 1.082 GB, 67% less, 1.29x compute, and bit-identical forward
output and decoder gradients. See section 6.1 of `2026-12-28-device-speed-and-memory-plan.md`.

**Disk offload is rejected on measured grounds.** A 34 MB tensor write to disk took 7.5 ms and the
read took 7.5 ms, at 4.46 GB/s both ways, against 4.3 ms for the MPS-to-CPU-to-MPS copy of the same
tensor, so disk is about ten times slower than the in-memory path and it grows a file per saved
tensor per step. Apple Silicon has one unified memory pool, `iogpu.wired_limit_mb` is 0, and swap
here is 2 GB total with 1.14 GB already used, so "CPU offload" cannot create capacity that does not
exist, and a swap spike becomes a stall rather than a saving.

The 8 GB target is reachable without any offload at all: stretch 32 with batch 8, or stretch 16
with batch 16, fits comfortably given a 7.24M-parameter model. So the answer for lower-resource
machines is the segment length and the piece size, not disk offload.

## 9. What this changes in the plan

1. **MPS default stays fp32, and this reverses an earlier conclusion in this document.** The
   audit's own probe measured bf16 faster than fp32 on MPS, at 0.437 ms against 1.37 ms for a full
   step of a `Linear(1024,1024)` and 0.042 ms against 0.112 ms for a dense matmul in MLX. A later
   measurement on the **real** Kitten Pico decoder reversed it: fp32 1188.3 ms against bf16
   1408.0 ms for forward and backward at batch 16 and stretch 64, so bf16 is **0.84x, slower**.
   The cause is architectural: MPS has no native bf16 convolution kernel at useful widths, and this
   model is convolution-dominated, so the toy-Linear result does not transfer. Per-op, bf16 was
   0.40x to 0.93x on conv1d and 0.62x to 0.84x on small conv2d, and only 1.60x on the widest
   ConvTranspose1d, 2.23x on the widest conv2d and 1.62x on iSTFT. `training/dtypesel.py` now
   keeps fp32 as the MPS default and says why. See
   `docs/research/2026-12-28-device-speed-and-memory-plan.md`.
1. **int8 and int4 weight training is out of scope for this round**, on measured ROI grounds, and
   the deferral is recorded in `docs/decisions.md` so it does not silently become a promise.
   int4 and int8 remain for export, where they are proven near-lossless: 95% to 99% of phoneme
   durations identical to fp32 and speaker-embedding similarity of 0.996 to 0.999.
1. **One timeboxed MLX model-layer spike** decides whether a genuine low-precision path is worth
   having at all, with a hard kill criterion and with the port confined to the model layer.
