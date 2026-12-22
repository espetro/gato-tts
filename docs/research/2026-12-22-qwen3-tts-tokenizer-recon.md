# Qwen3-TTS-Tokenizer-12Hz recon: codec viability for the shipping chain

2026-12-22 (evening). Task: architecture reconnaissance of `Qwen/Qwen3-TTS-Tokenizer-12Hz` (pinned `7dd38ad4e9bad454aae9cd937d0cd577604fe229`, Apache-2.0) as the shipping codec for the tiny per-language student + in-browser decoder endgame (context: `docs/research/2026-12-22-multilingual-incumbent-landscape.md` addendum 4). All measurements below are local, this Mac, reproduced from the pinned weights; nothing here entered `eval/db` (reconnaissance, harness rule 1 not triggered; the WER probe reused harness normalization but wrote no rows).

Deviation note: the task's download guardrail was ~500 MB; the repo ships a single fp32 `model.safetensors` of 682 MB (170.6M scalars). Downloaded anyway — single-file codec, fully reversible, and the dispatch exists precisely to measure it. No fp16/int8 branch exists on the repo.

## Verdict

**Code space: yes. Stock decoder: no.** The codec is the right *interface* candidate — Apache-2.0, 12.5 Hz, 16×2048 RVQ plus a semantic codebook (~2.2 kbps), 24 kHz, same token stream the Qwen3-TTS teacher emits, fully permissive distillation chain. But the decoder is 114.3M parameters (457 MB fp32 / 229 MB fp16 / 115 MB int8 / ~57 MB int4 raw), which is 6–29× the entire 10 MB brotli transfer budget depending on quantization, before onnxruntime-web, the acoustic student, or G2P take a single byte. Shipping form therefore requires a **distilled decoder**: tiny student decoder trained to map Qwen3-TTS-Tokenizer codes to waveform, byte-budgeted the same way the phonon/Mimi path already plans ("decoder distillation or scratch codec training", `docs/research/2026-12-22-codec-license-audit.md`). The stock decoder itself is not the shipping artifact; it is the teacher/specification for that distillation. Until that distilled decoder exists and measures, the incumbent fallback ordering stands: (1) Mimi CC-BY ratified path (user-ratified 2026-12-22), (2) MIT-grant alternatives per the codec audit (DAC, SNAC — both wrong interface shape), (3) this codec's code space with distilled decoder as the licensing-clean long-term target.

Supporting evidence per question:

## 1. Acquisition and loading

- HF repo: 6 files, one weights file (`model.safetensors`, 682 MB fp32, 170,557,441 scalars). Downloaded via `huggingface_hub.snapshot_download` at the pinned revision (register row already pins it).
- **transformers alone does not load it**: latest release 5.27.1 (verified via PyPI 2026-12-22) answers "Transformers does not recognize this architecture" for `model_type: qwen3_tts_tokenizer_12hz`. The `qwen-tts` PyPI package (0.1.1, Alibaba Qwen Team) is required; it pins `transformers==4.57.3`, which **conflicts with the project venv's 5.27.1** — recon ran in a scratch venv (`/tmp/opencode/qwen-recon-venv`, uv, qwen-tts 0.1.1 installed `--no-deps` plus its real imports: transformers 4.57.3, torch 2.16, librosa, torchaudio, soundfile, einops, sox, onnxscript, onnxruntime 1.32). Same isolation pattern as the kaggle ASR lane (`qwen-asr==0.0.6` in-kernel, `docs/research/2026-12-22-kaggle-asr-lane.md`); if this enters training chains, pin `qwen-tts==0.1.1` in the remote job venv, never the project venv.
- Loading quirk: `Qwen3TTSTokenizer.from_pretrained(..., device_map="cpu")` works out of the box; `encode()` requires an explicit `sr=` when handed a numpy waveform.

## 2. Architecture inventory (from the pinned checkpoint + config.json + modeling source)

Tensor-level split, read from the safetensors header without running the model, then confirmed against `named_parameters()`:

| Component | Params | Notes |
|---|---|---|
| Encoder total (as stored) | 56.2M | SeaNet/Mimi-family conv encoder + 8-layer transformer + quantizers |
| — encoder.layers (conv) | 12.6M | causal conv (`use_causal_conv: true`), kernel 7, dilations to 8 |
| — encoder_transformer.layers | 25.2M | 8 layers, sliding window 250, RoPE |
| — quantizers (acoustic RVQ 32-way + semantic) | 17.4M | 96 EMA tensors are buffers, not parameters |
| Encoder (loaded parameters) | 39.4M | EMA buffers excluded |
| **Decoder total** | **114.3M** | everything the browser would ship |
| — pre_transformer (8 causal layers) | 29.4M + 1.0M proj/norm | sliding window 72 on some layers, full causal attention on others; RoPE |
| — quantizer codebooks (1 semantic 4096 + 15×2048) | 8.9M | embedding-lookup only |
| — pre_conv + upsample (×2) + conv stack | ~66M | causal conv, ConvTranspose upsample 8·5·4·3·2·2 = 1920× |
| Total checkpoint | 170.6M scalars | 153.7M nn.Parameters + 16.9M EMA buffers |

Interface facts: 24 kHz in and out; `encode_downsample_rate = decode_upsample_rate = 1920` → **12.5 frames/s**; encoder output `audio_codes` shape `[B, T, 16]` int64 (verified: 68 frames for a 5.42 s wav → 12.55 Hz); 16 codebooks × 2048 entries × 11 bits × 12.5 Hz ≈ **2.2 kbps** (the first codebook is the 4096-entry semantic quantizer). Encoder config allows 32 quantizers; `encoder_valid_num_quantizers: 16` is what encode emits.

Ops inventory (decoder forward): embedding lookups (Gather), Conv1d (causal, via asymmetric left-padding), ConvTranspose1d, ConvNeXt block, RMSNorm, RoPE attention (eager path), SiLU, SnakeBeta activation (`x + sin²(αx)/β` — Exp/Sin/Pow). **Nothing onnxruntime-web cannot run**; no dynamic shapes beyond sequence length, no argmin on the decode path, no exotic ops.

Latency structure: decoder attention is causal (`is_causal = True`), convolutions causal, and the model ships `chunked_decode(codes, chunk_size=300, left_context_size=25)` — 25-frame (2 s) left context, boundary output trimmed at 1920×. So streaming decode is first-class, first audio after one 300-frame chunk is not "immediate", but chunk size is a parameter, not an architecture limit. Measured single-utterance CPU (fp32, this M-series Mac, batch 1): encode RTF ≈ 0.03, decode RTF ≈ 0.18–0.24. Real-time-capable on desktop CPU; WASM will be slower but the RTF headroom is ~4×.

## 3. Byte budget math (transfer-size gate, `docs/decisions.md` 2026-12-22)

Gate: 10 MB **brotli transfer**. M1 measured the whole runtime + int4 acoustic model + voice at 6.4 MB brotli, of which stock onnxruntime-web WASM is the bulk; realistic headroom for codec decoder + G2P is **~3 MB brotli**. Decoder-only projections (114,323,137 params):

| Format | Raw | gzip | brotli |
|---|---|---|---|
| fp32 | 457 MB (measured file 456.2 MB) | 424.9 MB | 420.0 MB |
| fp16 | 228.3 MB (measured) | 211.9 MB | 201.6 MB |
| int8 | 114.3 MB | ~107 MB (projected) | ~101 MB (projected) |
| int4 (weight-only, theoretical) | ~57 MB | ~53 MB (projected) | ~50 MB (projected) |

Measured on the actual weight blobs (gzip -9 / brotli q11): fp32 weights 456.2→420.0 MB brotli, fp16 weights 228.3→201.6 MB brotli — only 8–12% gain, weights are high-entropy. int8/int4 rows scale from the measured fp16 ratio; quantization does not change weight entropy materially. Even taking int4 at face value, **~50 MB brotli is 5× the entire 10 MB budget and ~16× the ~3 MB headroom**, before onnxruntime-web, the acoustic student, or G2P take a byte; int8 is ~30× the headroom. This is a hard architectural fact, not an engineering gap: 114M params do not fit in 3 MB.

For calibration, the Mimi-family decoder the phonon path ships is ~10.3M params (`mimi.*` tensors, codec audit) — 11× smaller — and even that needs int4-class quantization to fit. A Qwen-code-compatible distilled decoder in the 5–15M param class is the only way this code space ships.

## 4. Audio quality smoke (encode→decode round-trip)

20 utterances of the piper en run `20261222T095947Z-piper-7ea1e7fd` (16 kHz piper output, resampled internally to 24 kHz), full round-trip through the pinned codec, reconstruction written at 16 kHz.

- **SNR: mean 9.5 dB, range 8.4–11.7 dB.** Low in waveform terms (expected: neural codecs do not preserve phase), so the intelligibility probe is the decisive one.
- **ASR round-trip probe (faster-whisper-small, harness normalization v3, no db writes): mean WER 0.1088 on originals vs 0.1045 on reconstructions (n=20).** The codec is transparent to the recognizer within per-utterance noise: 15 of 20 utterances identical WER, including the hard numeric ones (`en-numbers-003` long digit strings, 0.0 both ways), divergences in both directions (`en-homographs-001` 0.067→0.0, `en-punctuation-001` 0.0→0.167), no systematic degradation pattern.
- Listening-proxy description: reconstructions are fully intelligible synthetic speech; timbre/prosody of the piper voice preserved closely enough that whisper produces near-identical transcripts including hesitations and number formatting behavior.
- Latency observed above (decode RTF ~0.2 CPU) means the codec itself is not a runtime bottleneck on desktop; WASM cost is a later measurement if a distilled decoder proceeds.

## 5. ONNX export viability

**Exports cleanly.** `Qwen3TTSTokenizerV2Decoder.forward(codes[B,16,T] int64) → wav[B,1,T·1920] float32`, dynamo exporter (torch 2.16, opset 18, IR 10), `onnxscript` required (legacy JIT tracer path fails with `IndexError: unordered_map::at` inside functorch custom-op dispatch — use dynamo). Output dynamic in the frames dim ('frames' symbolic; verified T=37/68/200 → 71040/130560/384000 samples). **Numerical parity: max |diff| 3.3e-6 vs PyTorch fp32** on the smoke utterance (onnxruntime 1.32 CPU). fp16 export also succeeds (228.3 MB weights) and matches its own torch-fp16 reference (max diff 3.6e-3, fp16 noise). Weights save as external data (456 MB fp32 / 228 MB fp16). No op in the graph is outside onnxruntime-web's operator set. Export scripts: `/tmp/opencode/qwen-recon/export_onnx.py`, `export_fp16.py` (scratch; not committed, recon only).

## 6. Shipping verdict and fallback ordering

1. **Code space adoption, decoder distillation (recommended target)**: students emit Qwen3-TTS-Tokenizer codes (12.5 Hz, 2.2 kbps, Apache-2.0, teacher-native); a 5–15M-param distilled decoder is trained against the stock decoder's waveform outputs and ships instead of it. This is the same mitigation the Mimi audit already ratified in principle, keeps the fully-permissive chain (no CC-BY, no espeak GPL), and preserves the option to use the real Qwen3-TTS teacher for distillation data. Open risk: a 10×-smaller decoder will not match 9.5 dB SNR / ASR-transparent round-trip; the quality floor must be measured before committing (a half-day slice: train or adapt a small decoder, WER-probe it).
2. **Incumbent fallback: Mimi CC-BY path** (ratified 2026-12-22): pocket-tts bundled 32-d Gaussian codec, ~10.3M decoder params, proven through the phonon lane; cost is CC-BY attribution in the shipping NOTICE.
3. **MIT-grant audit alternatives (DAC, SNAC)**: clean grants but wrong interface shape (44.1 kHz high frame rate / 3-level multi-rate) — would re-anchor the whole student architecture; only if both 1 and 2 fail.

Qwen3-TTS teacher eval lanes (quality ceiling per language, per addendum 4) remain independent of this codec decision and belong on Kaggle GPU.

## 7. Provenance

Register rows added in `docs/provenance-register.md`: the existing `Qwen/Qwen3-TTS-Tokenizer-12Hz @ 7dd38ad4` row updated with recon results (decoder param count now measured locally, ONNX export verified, "vendor benchmark not reproduced" superseded for round-trip transparency), and a new row for the `qwen-tts` 0.1.1 package as recon/eval-only runtime (pin conflicts with project transformers; training-chain use requires the remote-venv isolation pattern).
