# M1 runtime slice: kitten-pico int4 in WASM, measured parity

2026-12-22. First slice of Milestone 1. Scope: foreign weights (KittenML/kitten-tts-2-pico at a5632dea, Apache-2.0) running in our runtime shape, parity against the stock runtime through the eval harness, byte budget, native C ABI scaffold.

## Verdict

Parity is within noise for int4 with an fp32 voice pack, in node WASM and in headless Chrome (1 thread and 4 threads).
Two things are not within noise: the fp16 voice pack, and the int8 graph under onnxruntime-web.
The byte gate passes on transferred bytes (6.4 MB brotli, 7.9 MB gzip) and fails on raw bytes (19.4 MB), because stock onnxruntime-web's WASM binary is 14.8 MB raw. Which of those the gate means is a coordinator call; see the budget section.

## What was built

- `runtime/web/src/core.mjs`: ONNX session, voice pack parsing, style lookup by token count, and the post-processing (lead/trail pause trim, 5 ms fades, 0.15 s gaps) ported from `kittenml` `_chunk`. The `ort` module is injected, so one file serves node, a window and a worker.
- `runtime/web/src/worker.mjs`: module WebWorker. Streams one PCM chunk per phoneme chunk with transferable buffers. Reports time to first chunk.
- `runtime/web/src/fetch-cache.mjs`: chunked streaming fetch with progress, persisted in the Cache API. Second load made zero network requests for model and voice (checked in headless Chrome).
- `runtime/web/src/variant.mjs`: SIMD detection and thread selection from cross-origin isolation.
- `runtime/web/src/node_worker.mjs` plus `eval/ttseval/synth/kitten_wasm_adapter.py` (`kitten-wasm:<int4|int8>:<threads>:<fp16|fp32>`): lets `ttseval matrix` score the WASM runtime through the normal ASR lane.
- `runtime/native/tinytts.h`, `tinytts.c`: C ABI v1 scaffold. `tinytts_postprocess_chunk` is real and tested; the runtime handle functions return `TINYTTS_ERR_UNIMPLEMENTED`.
- `runtime/tools/pack_voice.py` (TVP1 fp16, TVP2 fp32), `runtime/tools/byte_budget.mjs`, `runtime/parity/*` (distance metrics, parity runs, browser comparison, WER table).

The English frontend (text to phoneme tokens, G2P) is still upstream Python. Only token ids cross into the WASM runtime. That is the largest piece not yet ported.

## Unknowns resolved

**Does onnxruntime-web WASM handle kitten's opsets?** Yes. The int8 graph is opset 17, the int4 graph is opset 21 (blockwise int4 `DequantizeLinear`). Both load and run on the WASM execution provider in ort-web 1.31.1, in node and in Chrome. No op fails. The graph uses `RandomNormalLike` (vocoder source noise), so synthesis is stochastic and sample-level equality is impossible even for the stock runtime against itself.

**Is cross-origin isolation or threading needed for acceptable RTF?** No. Headless Chrome on this Mac (Apple Silicon), 20 hardtext-en utterances, worker-side synthesis time over audio time:

| mode | threads | RTF |
|---|---:|---:|
| not isolated | 1 | 0.135 |
| COOP/COEP isolated | 4 | 0.079 |

Isolation buys 1.7x here. Both are far under 1.0. This is one arm64 machine; the x86 reference and low-end phones are not measured and could change the answer. Model plus ORT init is about 1.5 s cold and about the same warm (session creation dominates, not download).

**SIMD variants.** onnxruntime-web 1.31.1 ships only SIMD+threaded builds (`ort-wasm-simd-threaded.*`, plus jsep/asyncify/jspi variants that are larger). There is no scalar build, so the variant selector reports "unsupported" without SIMD instead of falling back. The threaded binary runs fine single-threaded when not isolated.

## Parity numbers

Method. For each of the 20 hardtext-en utterances the same phoneme tokens go through the stock path (`kittenml` 0.9.9 on onnxruntime 1.32 CPU) twice and through the WASM runtime once. Stock against stock is the noise floor. Distances: log10-mel L1 (80 mels, 1024 FFT, hop 256, 24 kHz), relative L2, correlation, and length difference. Run with `runtime/parity/run_parity.py`.

Pass criterion, chosen before looking at the browser numbers and stated here so it can be challenged: mean mel L1 within 10% of the floor mean, and no utterance above 1.25 times the floor maximum.

int4, n=20, mean / max:

| metric | stock vs stock (floor) | WASM node, fp32 voice | browser 4 threads, fp32 voice | WASM node, fp16 voice |
|---|---|---|---|---|
| mel L1 | 0.0438 / 0.0570 | 0.0438 / 0.0572 | 0.0437 / 0.0573 | 0.0569 / 0.0767 |
| relative L2 | 0.0222 / 0.0245 | 0.0218 / 0.0249 | 0.0223 / 0.0256 | 0.1074 / 0.3451 |
| correlation | 0.9998 / 0.9998 | 0.9998 / 0.9998 | 0.9998 / 0.9998 | 0.9906 / 0.9995 |
| length diff (samples) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Verdict by criterion: fp32 voice passes (ratio 1.00). fp16 voice fails (mel L1 ratio 1.30, relative L2 about 5x the floor).

Cause of the fp16 divergence, isolated: stock Python with the voice pack rounded to fp16 reproduces the same numbers (mel L1 0.0567, relative L2 0.107), so the WASM runtime itself is not the source. A style-vector error of 2.7e-4 relative moves the audio about 5x further than the model's own noise. Worth knowing for voice compression: quantizing voices is not free, and the voice pack needs its own gate.

int8 on onnxruntime-web is the other failure (`kitten-wasm:int8`, fp32 voice): mel L1 0.2022 mean, 0.7955 max against a 0.0505 floor, correlation as low as 0.80. 8 of 20 utterances are bad, the rest sit near the floor (the bad ones are mostly numbers, long text and currency). Hypothesis, not verified: the quantized int8 kernels in the WASM provider take a different (possibly saturating) path than the CPU provider. The int4 graph, which dequantizes to float math, does not show it. Not pursued further, because int4 is the shipping target.

### ASR lane (harness, faster-whisper small, normalization v3, hardtext-en, n=20)

Rows are in `eval/db/results.jsonl` under run ids `m1-*`, evidence in `eval/runs/m1-*/`.

| run | mean WER | utterances with different WER vs stock-a | max abs dWER | identical hypotheses |
|---|---:|---:|---:|---:|
| m1-stock-int4-a | 0.1581 | 0/20 | 0 | 20/20 |
| m1-stock-int4-b (second stock run) | 0.1581 | 0/20 | 0 | 18/20 |
| m1-wasm-int4-fp32 | 0.1581 | 0/20 | 0 | 19/20 |
| m1-wasm-int4-fp16 | 0.1531 | 1/20 | 0.10 | 18/20 |
| m1-stock-int8 | 0.1504 | n/a (own baseline) | 0 | 20/20 |
| m1-wasm-int8-fp32 | 0.1504 | 0/20 vs stock-int8 | 0 | 18/20 |

WER is within noise for every WASM arm, including the two that fail the audio distance. The ASR lane is blind to the fp16 voice and int8 divergence at n=20. Audio distance is the more sensitive gate; keep both. Hypothesis text differs on 1 to 2 utterances even between two stock runs, which is the stochastic vocoder.

Throughput through the harness (includes the Python frontend for stock, IPC for WASM): stock int4 RTF 0.053, WASM node int4 RTF 0.102. Native CPU is about 2x faster than WASM single-threaded here.

## Byte budget

Exact bytes of what the browser worker loads, from `runtime/tools/byte_budget.mjs`:

| artifact | raw bytes | gzip -9 | brotli q11 |
|---|---:|---:|---:|
| ORT wasm binary (ort-wasm-simd-threaded.wasm) | 14,848,852 | 3,827,372 | 2,449,236 |
| ORT wasm glue (ort-wasm-simd-threaded.mjs) | 24,738 | 9,216 | 8,138 |
| ORT JS API bundle (ort.wasm.min.mjs) | 53,725 | 17,191 | 15,409 |
| own JS (core, variant, fetch-cache, worker) | 8,473 | 3,867 | 3,415 |
| model int4 | 3,969,655 | 3,608,503 | 3,525,128 |
| voice Eleanor fp16 | 261,128 | 215,396 | 200,205 |
| voice Eleanor fp32 | 522,248 | 424,025 | 396,753 |
| **total, int4 + fp16 voice** | 19,166,571 | 7,681,545 | 6,201,531 |
| **total, int4 + fp32 voice** | 19,427,691 | 7,890,174 | 6,398,079 |
| (reference) model int8 | 7,953,526 | 6,915,097 | 6,814,492 |

The 10 MB gate passes on transfer size and fails on raw size. The WASM binary is 76% of the raw total and carries every ORT operator, while kitten needs about 50 distinct op types. A custom minimal ORT build (reduced operator set, no training, no jsep) is the obvious route to a raw total under 10 MB; it was not attempted in this slice. The Cache API currently stores the decompressed bytes, so on-disk persistence costs the raw total unless the cache keeps compressed responses.

Model weights barely compress (int4 packed values), so the voice and model are already near their floor. The model alone is 3.97 MB; the whole 10 MB gate is mostly a question about the runtime binary.

## Tests

- `eval/tests/test_runtime_m1.py` (pytest, 6 tests): C ABI compiled and called through ctypes, compared with a numpy copy of the `kittenml` post-processing and with the JS core run under node on the same inputs; voice pack format; distance metric sanity.
- `runtime/web` `pnpm test` (node:test, 9 tests): core, variant, streaming fetch plus cache logic with a fake cache, int4 inference in WASM, and two headless Chrome tests (non-isolated single thread with Cache API reuse and zero warm network hits; isolated multi-thread). The Chrome tests need `runtime/parity/out/probe.json`, made by `make_probe.py`, and skip without it.
- Package manager: pnpm (the stack doc does not name one for the web side; node/npm are not used, node only executes scripts).

## Defects and oddities found

1. One silent output (all zeros, 154-token chunk) in one headless Chrome single-thread run, while the ASR matrix was loading the CPU. Not reproduced in about 200 later synths (80-run stress of the same utterance, repeat runs of the full set, node). Added a guard in `core.mjs`: a silent chunk is retried once and then throws. Root cause unknown. If the guard ever fires in a run, that is evidence worth chasing.
2. The int8 graph divergence above.
3. Nothing here validates the node adapter's JSON/base64 IPC under load; it is test plumbing only.

## What does not work yet, and what blocks the next slice

- No JS or WASM frontend. G2P (misaki lexicon, CMUdict, 0.75M-param BART fallback, spaCy tagger) is Python. Porting it is the main blocker for a browser demo that takes text. The lexicon is 3.4 MB and the BART model 3.0 MB, so they also count against the 10 MB budget once they ship; the byte table above excludes them.
- Raw byte total needs a custom ORT build or a runtime that owns its kernels.
- Native: only the post-processing is in C. A native inference path needs either linking onnxruntime or our own kernels; the header is the contract.
- WebGPU, audio.cpp and phonon-tts variants are untouched.
- Parity covers one voice (Eleanor), English, n=20, one machine. Phones and the x86 reference are not measured.
- The int8 divergence is unexplained.
