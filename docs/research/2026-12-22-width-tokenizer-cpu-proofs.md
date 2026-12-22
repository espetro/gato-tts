# CPU proofs: width reduction, packed int4, fertility

Date: 2026-12-22. Implements the four CPU-now items from
`docs/research/2026-12-22-width-reduction-tokenizer-design.md`. Tools:
`training/sizecheck.py` (config-derived sizing), `training/fertility.py`
(tokenizer fertility), tests in `training/tests/test_sizecheck.py`. Nothing
here writes to `eval/`; these are packaging measurements. Suite: 490 passed,
1 skipped (incl. 8 new tests).

## 1. Config-derived byte calculator — measured, and it corrected the design doc

`sizecheck` builds a real `FlowLMModel` from a fork config with no weights
loaded and counts parameters from the instantiated modules
(`python -m training.sizecheck --config …/spanish.yaml`).

Measured on the released `spanish.yaml` (d1024 backbone):

| group | params | packed |
|---|---|---|
| transformer (6L, d1024, FFN 4096) | 75,522,048 | 37.96 MB |
| flow_net head (SimpleMLPAdaLN, depth 6, dim 512) | 9,758,752 | 5.01 MB |
| conditioner (4000×1024 table, int8) | 4,097,024 | 4.11 MB |
| input_linear / norms / eos / bos | 36,897 | 0.03 MB |
| **total** | **89,414,721** | **47.11 MB** |

Two doc corrections, both exactly why the tool exists: the design doc's
hand-estimate "~80M params" is really **89.4M**, and the doc's "<0.5M" for
the flow head is really **9.76M** — the AdaLN/time-condition MLP at depth 6,
dim 512 is the second-largest component. The head cannot be assumed away when
sizing bands.

Width-256 band, scanned by overriding the config (`d_model 256, heads 4,
table dim 256`, head variants):

| head config | total params | packed |
|---|---|---|
| head dim 512, depth 6 (backbone-only shrink) | 15.12M | 8.27 MB |
| head dim 256, depth 6 | 8.21M | 4.75 MB |
| head dim 256, depth 4 | 7.55M | 4.40 MB |
| **head dim 192, depth 4 (pinned band)** | **6.81M** | **4.01 MB** |

The honest conclusion: the width-256 band is **Pico-class (4-4.8 MB packed
with an int8 table), not the doc's ~3 MB**. Kitten Pico is 3.97 MB int4 — so
the band matches the market reference, but the "~3 MB shard" framing should
be read as "~4 MB, Pico-class". With the table at int4 instead of int8 the
pinned band drops to ~3.5 MB.

## 2. Packed-int4 measurement (proxy, documented)

The released kyutai weights are **not** in the local HF cache (checked; a
~320 MB download on the shared Mac is exactly what hard rule 6 and the
shared-device policy discourage), so the packing proof runs on a
**verified-shaped proxy**: the real `spanish.yaml` module tree at the pinned
width-256 band with fresh random init, packed tensor-by-tensor. Symmetric
per-output-row quantization, values packed two-per-byte, fp16 scales;
embedding table at int8 (Kitten's sensitive-set pattern), matching
`sizecheck.analyze`.

Measured (brotli q11, per-tensor):

- Analytic formula vs actual packing: **within 2%** (4,014,088 B formula).
- Packed + brotli: **3.80 MB**; fp32-stored quantized + brotli: **4.63 MB**.

The decoder-probe caveat (fp32-stored quantized weights blow the budget)
holds in direction but is weaker here: ratio **1.22×**, not the probe's ~2×
(different tensor mix — trained vs random weights, fp16 scales). Real
trained-weight packing must be re-measured before the shipping artifact
commits to a format; the tooling is in `test_packed_int4_bytes_match_formula_and_brotli`.

## 3. Width-256 forward smoke — the band is no longer paper-only

`test_width_256_forward_smoke` runs the venue overlay layout (fork first on
sys.path, like `test_pocket_glue`): builds the width-256 band config,
attaches `speaker_proj_weight` (as `builders.py:155` and the fork's own
`training/tests/test_smoke.py:102` do), wraps `TrainableTTS` with the fork's
`LSD` loss, and executes a full forward (LUTConditioner tokenize+embed,
streaming transformer, flow loss) on CPU with random latents/mask/voice.
Result: **finite loss**. One integration fact worth recording: `FlowLMModel`
does not own `speaker_proj_weight`; any width-reduction implementation must
attach it the way `builders.py:155` does or the conditioner path fails at
first touch.

## 4. Tokenizer fertility — the measured viability numbers

`fertility` (pieces/word, pieces/char, byte-fallback rate), local corpora
only:

| tokenizer | corpus | pieces/word | pieces/char | byte-fallback |
|---|---|---|---|---|
| ko (project, 4000 unigram) | zeroth shard + hardtext-ko | 3.34 | 0.868 | 1.7% |
| ko | hardtext-ko alone | **4.65** | 0.933 | **28.6%** |
| es (upstream donor, 4000 unigram) | es shard + hardtext-es | 1.62 | 0.302 | 0.7% |

Reading: the ko tokenizer is healthy on its training distribution (zeroth is
pure hangul) but **hardtext-ko costs 4.65 pieces/word with 28.6% byte
fallback** — digits split to byte pieces (`split_digits=True`) and
punctuation/latin have no dedicated pieces, so every number in a hard-text
utterance is ~4 byte pieces. A unified tokenizer must spend vocab on
digits/punctuation/latin script pieces for every language, or the exact
hard-text categories the eval suite gates on pay a 5× fertility premium.
Fertility parity between scripts (latin ~1.6 vs hangul ~3.3 today) is the
number to watch when the unified 4000-vocab is trained: the vocab is zero-sum,
so hangul's dedicated-piece share will shrink; byte_fallback keeps coverage
lossless but the design doc's fertility-risk flag is now a measured 2× gap.
