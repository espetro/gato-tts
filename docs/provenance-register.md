# Data provenance register

Every corpus, teacher artifact, voice recording and pretrained component that enters training or shipping is registered here before use. A source without a row does not exist for this project. Status values: `candidate` (unreviewed), `accepted` (license and quality reviewed), `rejected` (with reason), `research-only` (usable in experiments, never in shipped artifacts or their training chain).

Policy, resolved 2026-12-22 by user directive: anything released must be Apache-2.0 or MIT unless a dependency forces more restrictive or mixed licensing; in that case alternatives that avoid the restrictive license must be explored first. Consequences: (1) shipped code and weights target Apache-2.0/MIT. (2) CC-BY 4.0 training data is the tolerated mixed case — usable with attribution machinery — but CC0/public-domain/Apache-licensed alternatives are preferred wherever volume allows, and every CC-BY row carries an explicit why-no-permissive-alternative note before entering a training chain. (3) Whether model weights trained on CC-BY audio inherit attribution obligations is legally unsettled; the conservative project position is to treat them as if they do, which is why preference order matters at data selection time, not at release time. (4) GPL/NC/SA anything never enters a shipping or training chain; eval-only references stay isolated as separate binaries or remote diagnostics.

## Audio corpora

| Dataset | Lang | License | Hours | Speakers | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|---|
| HiFiTTS-2 | en | CC BY 4.0 | ~36.7k | many audiobook readers | publisher-aligned audiobook text | candidate | used by upstream Pocket examples; large enough for teacher training |
| Emilia-YODAS | en/es/fr/de/ko partial | CC BY 4.0 | ~100k total, per-language varies | in-the-wild | machine-generated, needs agreement filtering | candidate | filter hard: DNSMOS, ASR agreement, duration, language id, dedupe |
| MLS (Multilingual LibriSpeech) | es/fr/de (+en) | CC BY 4.0 | ~1k es, ~1k fr, ~2k de | audiobook readers | publisher text | accepted-with-attribution for shard training | license verified 2026-12-22 per docs/research/2026-12-22-multilingual-data-plan.md; anonymous HTTPS dl.fbaipublicfiles.com (OpenSLR-94 mirror); shard kernels es/fr/de running; NOTICE attribution required in shipping chain |
| KSS | ko | CC BY-NC-SA 4.0 | ~12 | 1 | book readings | **rejected for shipping chain** | non-commercial; usable only as eval reference, never training |
| zeroth-korean | ko | CC BY 4.0 | ~52 | 1 primary | read sentences | accepted-with-attribution for shard training | CC-BY-4.0 verified 2026-12-22 per docs/research/2026-12-22-multilingual-data-plan.md; OpenSLR-40 anonymous GCS tarball; thin volume (51.6h) — first-shard proof only, expansion research needed for production ko |
| KsponSpeech | ko | restrictive research license | ~1k | ~2000 | spontaneous speech transcripts | candidate, likely research-only | license permits research; commercial use unclear, must resolve |
| Common Voice (validated) | es/fr/de/ko | CC0 | varies by language and release | crowd | crowd-validated read sentences | candidate | Korean volume thin; audio quality inconsistent, filter hard. First-choice clean corpus for the project; en validated is the preferred pilot/M2 source BUT all CV downloads are auth-walled as of 2026-12-22 (no headless path; HF repos are stubs), so the pilot uses LibriSpeech dev-clean instead — see decisions.md 2026-12-22 |
| LibriSpeech dev-clean | en | CC BY 4.0 | ~5.4 (dev-clean) | 40 (dev-clean) | publisher-aligned audiobook text (LibriVox/Gutenberg, public-domain sources) | accepted for pilot measurement | 337 MB direct anonymous HTTPS (openslr.org/resources/12); chosen for the pilot shard because CV is auth-walled; CC-BY requires attribution in any shipping chain; not registered for other splits yet |

## Teacher and codec artifacts


| Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (+VoiceDesign) | Apache-2.0 (HF metadata + card, verified 2026-12-22) | candidate teacher + eval reference | 1.7B multilingual TTS covering ko/de/fr/es/en + 5 more; teacher for distillation and quality-ceiling reference; not a shipping artifact (size). Tokenizer is Qwen3-TTS-Tokenizer-12Hz (separate row). docs/research/2026-12-22-multilingual-incumbent-landscape.md |
| myshell-ai/MeloTTS-Korean | MIT (HF metadata, verified 2026-12-22) | candidate ko tiny-class baseline | Korean TTS in the tiny class; eval baseline candidate for ko where no other incumbent exists. Training data provenance unverified — eval-only until reviewed. docs/research/2026-12-22-multilingual-incumbent-landscape.md |
| Artifact | License chain | Status | Notes |
|---|---|---|---|
| gradium/phonon-31m-en weights | Apache-2.0 claimed, but built on Pocket TTS + Mimi whose public weights are CC-BY/gated | **research-only until audit resolves** | runtime and quality baseline now; teacher use blocked on audit. Also inference-shaped: missing Mimi encoder and speaker encoder |
| gradium/phonon-31m-en @ 92741c5b07d085ff840e26fea8ce43110b87852f (model.q8.gguf + default-voice.safetensors + tokenizer) | Apache-2.0 per model card; Mimi codec decoder runs inside the ptts runtime, audit still open | research-only | eval baseline measured 2026-12-22 through ptts 0.10.0; teacher use still blocked. Audit 2026-12-22: the pin still resolves but head is now `0a1604157a6c659480e779361a61f809451d0d49` (2026-12-08); model.safetensors at head contains ~10.3M parameters of `mimi.*` decoder tensors under the Apache-2.0 label, and whether Gradium may relicense them is not established (see docs/research/2026-12-22-codec-license-audit.md) |
| ptts CLI v0.10.0 (gradium-ai/xn-ptts GitHub release, aarch64-apple-darwin) | MIT OR Apache-2.0 | accepted | eval runtime for the phonon baseline; cached at ~/.cache/tiny-tts/ptts/ |
| kyutai pocket-tts code | MIT | accepted | training base; pinned at commit `796abfa0037a4172e9334566b3cfbf6df8eec240` (2026-12-18 main), LICENSE file verified present at that commit; integrated as a pinned fork at remote-venue bootstrap, not vendored (docs/decisions.md 2026-12-22) |
| xn-ptts code | MIT OR Apache-2.0 | accepted | runtime base |
| Mimi codec weights (kyutai), generic row, see the two rows below for the actual artifacts | CC-BY 4.0 | accepted-with-attribution, training and shipping chains (user-ratified 2026-12-22) | audit docs/research/2026-12-22-codec-license-audit.md finds the CC-BY 4.0 text has no research-only or non-commercial limit; the label is a project status. Original note: shipped artifact cannot depend on it without audit; decoder distillation or scratch codec training is the mitigation. The pilot kernel downloads them via the English config (`hf://kyutai/pocket-tts/languages/english/model.safetensors@db04f0e653473e5c7333c69686ac92b7460b0c1d`) for venue measurement only; nothing pilot-produced enters a shipping chain (docs/decisions.md 2026-12-22 blocker note) |
| Descript Audio Codec (DAC), descriptinc/descript-audio-codec | MIT code; weights MIT per README ("Weights are released as part of this repo under MIT license"); HF `descript/dac_24khz` and `dac_44khz` cards have no license field | candidate | reference for codec training, not a drop-in replacement: interface is not Mimi-shaped (44.1 kHz at 8 kbps class, high frame rate). Paper training data includes music and general-audio sets (MUSDB, Jamendo, AudioSet) whose licenses were not read; MIT is a grant, not a clean chain. Audit 2026-12-22 |
| SNAC (hubertsiuzdak/snac, `snac_24khz` @ d73ad176a1) | MIT code; MIT weights per HF metadata and card | candidate | 24 kHz speech, 0.98 kbps, 3 RVQ levels at 12/23/47 Hz, 19.8M params; multi-rate, not Mimi-shaped. Training data is an undisclosed "internal dataset" (paper), so grant is clean but chain is opaque. Audit 2026-12-22 |
| kyutai/mimi (stock RVQ codec) @ 89091b3e466eb6a9d11e537bf26b144f194978f7 | weights CC-BY 4.0 (HF metadata and card), ungated; code MIT (Python) and Apache-2.0 (Rust) per moshi README | candidate, audited; recommend accepted-with-attribution as a mixed-license dependency | 24 kHz, 12.5 Hz, 8 RVQ x 2048, 96M params. Attribution (CC-BY 4.0 s3(a)) attaches on Sharing the weights or modified weights, not on training against its latents. Not what pocket-tts loads; see next row. Training data: 7M h "readily available audio", undisclosed sources. docs/research/2026-12-22-codec-license-audit.md |
| kyutai/pocket-tts bundled `mimi.*` tensors (32-d Gaussian VAE, Mimi family) @ 64d365c78d353ddeadadf12dd2a2baaeeb7ae602 | weights CC-BY 4.0 per HF metadata; gated (auto) with an acceptable-use prompt (no impersonation, deception, unlawful content); code MIT | accepted-with-attribution, training and shipping chains (user-ratified 2026-12-22); shipping tensors carries attribution obligation in NOTICE, hybrid scratch-decoder path demoted to optional hardening per user decision | the codec the pilot and pocket-tts actually use; `inner_dim` 32, no RVQ. README not readable without auth, only API metadata read. Acceptable-use prompt is not a research-only or NC term. Latent space defines the interface any shipped decoder must match. docs/research/2026-12-22-codec-license-audit.md |
| kyutai-labs/moshi code | MIT (Python, LICENSE-MIT present), Apache-2.0 (Rust, LICENSE-APACHE present) | accepted | reference for Mimi architecture; weights are CC-BY 4.0, see rows above |
| gradium/phonon-4.5m, 6.8m, 13m, 40m, 40m-multilingual and per-language 40m | CC BY-NC 4.0 per xn-ptts README and phonon-31m-en card | rejected | non-commercial; never in a training or shipping chain |
| Qwen/Qwen3-TTS-Tokenizer-12Hz @ 7dd38ad4e9bad454aae9cd937d0cd577604fe229 | Apache-2.0 (HF metadata and card); QwenLM/Qwen3-TTS LICENSE is Apache-2.0 | candidate | closest permissive match: 24 kHz, 12.5 Hz, 16 RVQ x 2048, Mimi-style, WavLM teacher, 170.6M params, discrete not Gaussian 32-d. Tokenizer training data not stated. Vendor benchmark only (PESQ_WB 3.21 vs Mimi 2.88), not reproduced. docs/research/2026-12-22-codec-license-audit.md |
| WavTokenizer (novateur/WavTokenizer-large-speech-75token) | MIT code, MIT weights per HF metadata | candidate | single codebook at 40 or 75 tokens/s; wrong shape for pocket-tts; mixed 80k h training data. docs/research/2026-12-22-codec-license-audit.md |
| facebook/encodec_24khz and facebookresearch/encodec | code MIT since April 2023 (README quote), weights license unresolved: HF card has no license field, encodec issue 69 "License of the weights?" is open | rejected | README stated CC-BY-NC 4.0 until April 2023; no maintainer statement on weights. Not usable until the weights license is stated. docs/research/2026-12-22-codec-license-audit.md |
| fnlp/SpeechTokenizer | code Apache-2.0; weights license not stated on card | rejected for chain | 16 kHz, 50 Hz, English LibriSpeech; weights license text absent. docs/research/2026-12-22-codec-license-audit.md |
| neuphonic/neucodec and distill-neucodec | Apache-2.0 per HF metadata | candidate, not reviewed | cards are gated and were not read; only API metadata seen. docs/research/2026-12-22-codec-license-audit.md |
| nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps and nanocodec family | NVIDIA Open Model License (`license: other`) | rejected | not Apache-2.0 or MIT; license text not read. 22.05 kHz, 12.5 fps FSQ, multilingual. docs/research/2026-12-22-codec-license-audit.md |
| HKUSTAudio/xcodec2 | CC BY-NC 4.0 per HF metadata | rejected | non-commercial |
| Alethia/BigCodec | CC BY-SA 4.0 per HF metadata | rejected | ShareAlike |
| stabilityai/stable-codec-speech-16k | `license: other` (Stability AI), gated; repo code MIT | rejected | weights license text not read; 16 kHz |
| microsoft/wavlm-large (WavLM teacher used in Mimi and Qwen tokenizer recipes) | HF card has no license field; microsoft/unilm repo LICENSE is MIT | candidate, license not verified | only relevant if we train a codec or VAE ourselves; weight license and its training-data chain still to be read. docs/research/2026-12-22-codec-license-audit.md |

## ASR and evaluation models

| Model | License | Status | Notes |
|---|---|---|---|
| openai/whisper-large-v3 | Apache-2.0 | accepted | primary round-trip recognizer; implementation backend still needs pinning |
| openai/whisper text normalizers (english.py, basic.py) | MIT | accepted | code adapted into eval/ttseval/en_normalize.py for normalization v2; no weights used |
| Systran/faster-whisper-large-v3 | MIT model card, MIT implementation | candidate | practical local Whisper-family backend; pin exact revision before gating |
| Systran/faster-whisper-small | MIT model card, MIT implementation | accepted for evaluation | local CPU lane used for the 2026-12-22 piper baseline; pinned revision 536b0662742c02347bc0e980a01041f333bce120 |
| Qwen/Qwen3-ASR-1.7B and Qwen/Qwen3-ASR-0.6B | Apache-2.0 | accepted for evaluation | independent ASR family covering en/es/fr/de/ko; remote GPU eval dependency, not shipping artifact |
| Qwen/Qwen3-ForcedAligner-0.6B | Apache-2.0 | accepted for evaluation | forced-alignment lane for long-form stability across en/es/fr/de/ko |
| nvidia/canary-1b-v2 | CC-BY-NC? verify | candidate | independent ASR cross-check for en/es/fr/de; verify license before gating on it |
| icefall KsponSpeech Zipformer | check | candidate | independent Korean recognizer, probably superseded by Qwen3-ASR if validation agrees |
| UTMOSv2 | pretrained-weight lineage unclear, VoiceMOS/BVCC-derived risk | research-only diagnostic | soft naturalness signal only, never a hard gate or shipped artifact dependency |
| NISQA pretrained weights | CC BY-NC-SA 4.0 | rejected as a gate | noncommercial weights; diagnostic use requires separate review |
| SCOREQ pretrained weights | CC BY-NC 4.0 | rejected as a gate | noncommercial weights; diagnostic use requires separate review |

## Eval baseline synthesizers

M0 baseline-matrix models. License text reviewed on the Hugging Face model cards and upstream repos 2026-12-22.

| Artifact | License | Status | Notes |
|---|---|---|---|
| KittenML/kitten-tts-2-pico @ a5632deac7d92f6178db814d933eba746a97f2dc | Apache-2.0 (model card: models, voice packs and bundled G2P files; repo code Apache-2.0) | accepted | eval baseline, ONNX int8, 8 MB en graph + voices_en.npz; English voices Eleanor/Edith/Otis/Frank |
| KittenML/kitten-tts-2-nano @ 0843ae614780b04e4260c91b601e374c4b81250d | Apache-2.0 (same terms as pico) | accepted | eval baseline, ONNX int8, 17.4 MB en graph; 10 English voices |
| KittenML/kitten-tts-2 (1.7B) | Stellon Labs Community License, NOT Apache-2.0 | rejected for this project | code repo is Apache-2.0 but the flagship weights carry a separate community license; pico/nano/mini cards are Apache-2.0 and are the ones used |
| en_core_web_sm 3.8.0 (spaCy model, via misaki en.G2P) | MIT | accepted | tokenizer/tagger model downloaded by the kitten frontend on first use |
| misaki us_gold + us_silver lexicons (via kittenml frontend, repacked into g2p_en.bin) | misaki code Apache-2.0; data lineage not yet reviewed | **pending licence review** | pronunciation dictionaries for the browser G2P; do not ship until lineage is confirmed |
| CMUdict in misaki alphabet (cmu_misaki_us.json, repacked into g2p_en.bin) | CMUdict is BSD-style permissive; conversion table from misaki | accepted for prototype | fallback lexicon in the browser G2P |
| onnxruntime-web 1.31.1 (npm, runtime/web dependency) | MIT (package.json license field) | accepted | M1 WASM runtime base; stock WASM binary is 14.8 MB raw, see docs/research/2026-12-22-m1-runtime-slice.md |
| puppeteer-core 26 (npm, dev-only) | Apache-2.0 | accepted | headless Chrome driver for runtime tests; not shipped |
| kyutai/pocket-tts-without-voice-cloning, languages/english @ a7056f505a4a8ca72d8b5fb1440071d6f1a35739 (model.safetensors 219,029,196 bytes + tokenizer.json) | CC-BY 4.0 declared in model card metadata; no standalone LICENSE file in the repo (verified 404 on /raw/main/LICENSE 2026-12-22) — the model card is the license text | research-only | Pocket TTS english weights (flow_lm 6L/d1024 + bundled Mimi decoder), the eval baseline for the project's own architecture. Same safetensors LFS oid as the auth-gated kyutai/pocket-tts copy (@ db04f0e6), so bytes are identical regardless of which repo serves them; carries the same CC-BY/gated-use constraints as the Mimi row above — eval baseline allowed, shipping or teacher chain blocked until the codec audit resolves |
| kyutai/pocket-tts-without-voice-cloning, languages/english/embeddings/alba.safetensors @ 0fc18535ef60b43603130f82832a2b6dbbe6b04b (6,244,152 bytes) | CC-BY 4.0, same repo terms as above | research-only | predefined voice state (precomputed kvcache) for the Pocket TTS eval baseline; the fork's DEFAULT_VOICE_FALLBACK, i.e. the voice a bare `pocket-tts generate` speaks with. Derived upstream from kyutai/tts-voices alba-mackenna/casual.wav |

## Voices

No shipped voices are registered. Every shipped voice needs a signed or otherwise documentable consent chain, and the compression pipeline (PCA/quantization of conditioning latents) must be validated per voice before inclusion. HN feedback on incumbent products was unambiguous: anime-adjacent excited voices read as unusable in business contexts, so voice casting is a product decision, not a leftover.

| Voice | Source | License | Status | Notes |
|---|---|---|---|---|
| en_US-lessac-low (piper) | rhasspy/piper-voices @ 97f2183611472245675bc257b5849a85ad0e853e | license text not yet verified | research-only | eval baseline only, never training or shipping; flagged in decisions.md 2026-12-21 |
| alba (pocket-tts predefined voice) | kyutai/pocket-tts-without-voice-cloning @ 0fc18535ef60b43603130f82832a2b6dbbe6b04b (embedding derived from kyutai/tts-voices alba-mackenna/casual.wav) | CC-BY 4.0 per model card metadata, same row as the pocket weights above | research-only | eval baseline voice for the pocket matrix rows 2026-12-22; never training or shipping |

## Decision log

- 2026-12-21: register created. KSS rejected for training chain on license grounds (CC BY-NC-SA). Phonon weights downgraded to research-only pending audit.
- 2026-12-22: faster-whisper-small accepted for evaluation (local CPU lane, pinned revision). en_US-lessac-low registered research-only as eval baseline; license text still unverified.
- 2026-12-22: codec license audit delivered (docs/research/2026-12-22-codec-license-audit.md). Findings: CC-BY 4.0 on Mimi weights carries attribution only (no research-only or NC limit), the pilot's codec is a 32-d VAE variant inside the gated pocket-tts repo, no permissive codec is a drop-in, and every codec examined has an opaque upstream data chain. Mimi rows keep their old status until the user ratifies the audit's recommended path.
