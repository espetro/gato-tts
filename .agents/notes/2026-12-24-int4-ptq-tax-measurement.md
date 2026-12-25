# int4 PTQ tax: measurement findings (2026-12-24)

Durable notes for backlog item 6b (qat-int4-keep-list). The gate question is
whether int4 PTQ on the es proof checkpoint is near-lossless; if it is, the
whole QAT branch closes and the keep-list search is unnecessary.

## The measurement was wrong before it was right

The first PTQ numbers looked decisive and were not. Root cause: pocket's flow
matching sampler draws fresh Gaussian noise per generated token from torch's
global RNG (`pocket_tts/models/flow_lm.py`, `torch.nn.init.normal_`, std
derived from temperature 0.3), and the eval harness's `--seed` flag was
parsed and recorded in every run's provenance but never applied to the
synthesizer. So every run sampled independently, and a WER delta between two
runs mixed quantization error with sampling noise.

Measured noise floor, fp32 against fp32 with only the sampling seed
different:

| comparison | baseline | candidate | paired delta | 95% CI | sign test |
|---|---|---|---|---|---|
| fp32 unseeded vs fp32 seeded | 0.4296 | 0.5025 | +0.0729 | +0.014..+0.132 | 9 worse / 2 better / 3 tie, p=0.065 |

That is the same order as the "tax" the first (unseeded) measurement
reported, which is exactly why the first number could not be trusted.

Fix, committed as `9825bfc`: the matrix runner calls
`synth.seed_synthesis(seed, utterance_id)` before each utterance, and the
pocket adapter derives a per-utterance seed from `(seed, utterance_id)` so
the draw does not depend on suite order or on how many utterances ran before
it. `eval/tests/test_seed_reproducibility.py` pins the property.

## The second root cause: the decoder was racy too

Seeding alone was NOT enough. Two runs at the same seed still produced
different audio, and the difference was tiny: 8 to 105 samples out of
150k-260k per utterance, max abs diff 3e-5, relative RMS ~1e-5. The flow_lm
latents were bit-identical; the divergence was downstream in Mimi.

Root cause: the fork's default `max_decoder_frames_per_call = 0` drains the
latent queue with `get_nowait()`, so how many frames land in one Mimi decode
call depends on a race against the producer thread. Same latents, different
batching, and the convnet's float accumulation order changes, which flips the
sign of near-zero samples.

faster-whisper is deterministic on identical audio, yet that 1e-5 difference
flipped the WER on 4 of 14 utterances between two runs that should have been
identical. Inaudible, and enough to hide or invent a PTQ tax.

Fix, committed as `2ceede1`: the adapter pins
`max_decoder_frames_per_call = 1` (one latent frame per decode call).
Repeated fresh-process synthesis now gives the same sha256. The decoded
content is unchanged apart from float rounding, so measured audio is the same
artifact.

Verification: a fresh-process synthesis at seed 42 matches the sweep run's
stored WAV exactly under the harness's int16 transform
`(clip(pcm,-1,1)*32767).astype(int16)` — 0 differing samples out of 151680.
(An earlier float comparison looked like a 4e-5 residual; that was just the
int16 quantization step, not divergence.)

Consequence for the gate: the PTQ tax must be measured seeded and paired,
against a seeded fp32 baseline at the same seed. `training/ptq_compare.py`
does the pairing and flags non-comparable runs (suite hash, normalization
version, ASR backend, language list, seed).

## Probe scope correction

The first probe quantized only `flow_lm.transformer.layers`. The real
checkpoint has two large weight groups and the QAT spike's findings live in
the other one: the spike measured the SimpleMLPAdaLN flow head
(`flow_lm.flow_net`), where the adaLN modulation path is the sensitive one.
The probe now takes a scope over the real tensor names
(`training/ptq_probe.py`, commit `f940e53`):

- `transformer-body`: the 6-layer d1024 FlowLM backbone, 24 tensors, 75.5M params.
- `flow-net-body`: the flow head with the spike's winning keep-list (MLP
  bodies and cond_embed quantized; input projection, final output head and
  the adaLN path fp32), 17 tensors, 4.46M params.
- `flow-net-all`: the flow head with the adaLN path quantized too.
- `both`: transformer body plus the protected flow head.
- `all-linear`: every 2-D weight except the text embedding, the conditioner
  embedding and the out_eos head.

Always fp32 in every scope: biases, norm weights, embeddings, the Mimi codec
and the flow_lm conditioner.

## Scope of the rehearsal

The es proof checkpoint is proof-scale, not production-representative: a
30-step fp32 MPS finetune on 227 real YODAS es clips, final loss 0.648. Its
fp32 WER is 0.43-0.50 on the 14-utterance es suite, which is a weak
baseline. The numbers here rehearse the measurement path and the keep-list
mechanism; they do not settle the production int4 question, which needs the
scale-up es checkpoint (backlog item 7).

Nothing here is a quality verdict about a shipping artifact: every WER comes
from `eval/ttseval`, and the probe itself writes no quality score.
