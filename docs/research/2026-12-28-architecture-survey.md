# Alternative TTS architectures for a sub-10 MB per-language budget

Research date: 2026-12-28. Every number carries its source URL. Anything not confirmed against a
primary source (arXiv abs page, official repo, HF model card) is marked **UNVERIFIED**. Code
licence and weights licence are reported separately, because in this field they almost always differ.

Local context read before writing: `tiny-tts/README.md`, `tiny-tts/AGENTS.md`,
`tiny-tts/docs/research/2026-12-28-technology-comparison.md`,
`tiny-tts/docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`,
`tiny-tts/docs/research/2026-12-22-decoder-probe-verification.md`,
`tiny-tts/docs/research/2026-12-22-codec-license-audit.md`,
`tiny-tts/docs/research/2026-12-22-multilingual-incumbent-landscape.md`,
`tiny-tts/docs/provenance-register.md`, `tiny-tts/training/ipa_ca.py`, `tiny-tts/training/pocket.py`.

Two corrections to the premise that this research surfaced:

- `arXiv 2509.06926` is **"Continuous Audio Language Models"** (the CALM paper). Pocket TTS is the
  TTS instantiation described in it, and the pocket-tts repo links that arXiv id as "Paper", so the
  id is right for Pocket TTS but the paper title is not "Pocket TTS".
  https://arxiv.org/abs/2509.06926
- `arXiv 2309.12599` is a physics paper on kinks in a field theory. **Matcha-TTS is
  `arXiv 2309.03199`**. If `2309.12599` is in our comparison set, it is a wrong id for Matcha.
  https://arxiv.org/abs/2309.03199

Also: `arXiv 2506.00086` is "Does Newtonian dynamics need Euclidean space?" (physics), not
Chatterbox. Chatterbox has no arXiv paper of its own; its technical lineage is documented in the
Chatterbox-Flash paper `arXiv 2605.30748`, which cites Chatterbox-TTS (Resemble AI, 2025) as
"an open-source two-stage zero-shot TTS pipeline" with a Llama-style T3 AR decoder over 25 Hz
codec tokens and a stage-2 flow-matching vocoder.
https://arxiv.org/abs/2605.30748

______________________________________________________________________

## 1. Candidate table

`F` = phoneme/text-conditioned, `A` = acoustic / no G2P. "Fits \<10 MB?" is an honest verdict for
**one language**, after int4/int8, counting the decoder, counting licence friction separately.

| System | arXiv id (verified) | Released params | Released on-disk size | Family | Conditioning | Code licence | Weights licence | Fits \<10 MB per language? |
|---|---|---|---|---|---|---|---|---|
| **Kitten TTS 2 Pico** (our baseline) | n/a (no paper) | 7.2M per language | 8.0 MB int8 / **4.0 MB int4** per language | StyleTTS 2 + iSTFTNet | F (phoneme) | Apache-2.0 (repo) | Apache-2.0 (models, voice packs, bundled G2P) | **Yes, today.** Already ships |
| Kitten TTS 2 Nano | n/a | 17M per language | 17.4 MB int8 / 8.8 MB int4 | StyleTTS 2 + iSTFTNet | F | Apache-2.0 | Apache-2.0 | Marginal at int4 (8.8 MB leaves ~1 MB) |
| **small_tts** | **2612.24460** (verified) | **4.6M** (8 langs, 88 voices) / 5.0M clone variant | 18.5 MB fp32 (`small_tts_voices.pt`), 20 MB clone variants | phoneme encoder + duration/prosody predictors + differentiable source-filter vocoder | F (phoneme) | PolyForm Noncommercial 1.0.0; tiny-voca parts Apache-2.0 | **non-commercial** (`MODEL_LICENSE.md`); commercial needs written agreement with Factory Group | **No as-shipped**: weights are NC, and 18.5 MB fp32 needs int4 to fit. fp32 18.5 MB / int4 ≈ 4.6 MB, so bytes fit, licence does not |
| **Pocket TTS** (CALM) | **2509.06926** (verified) | 100M total (90M gen + 10M codec dec); **18.2M / 6.9M / 1.9M** distilled English variants (decoder included) | 100M model ≈ 137 MB fp32 (community GGUF: 137 MB); `english_2m` GGUF 23.8 MB f16 | CALM: continuous latent, AR/causal transformer + flow sampling head, Mimi-lineage codec | A (no G2P) | MIT | **CC-BY 4.0** (`pocket-tts-without-voice-cloning` card: `license: cc-by-4.0`); gated repo adds a prohibited-use prompt | **Yes, the 6.9M/18.2M variants.** 6.9M includes a **2.62M distilled decoder**; 1.9M includes a **1.04M decoder**. Both English-only |
| **Pocket TTS, distilled** (same paper, later release) | 2509.06926 + https://kyutai.org/blog/2026-10-20-pocket-tts-small/ | 1.9M / 6.9M / 18.2M | 23.8 MB f16 GGUF for the 1.9M model (community conversion) | as above | A | MIT | CC-BY 4.0 (community GGUF sidecar lists per-file licences) | **Yes.** At int4 the 6.9M model ≈ 3.5 MB, 1.9M ≈ 1 MB. Best fit in the set |
| **Supertonic / SupertonicTTS** | **2503.23108** (verified) | **44M** (paper: DP 0.5M + T2F 18.5M + F2S 25M) | paper does not publish on-disk size; Supertonic 3 ONNX assets ≈ **99M params**, ~400 MB fp32 download | flow matching over low-dim continuous latent, ConvNeXt blocks, cross-attention alignment, utterance-level duration predictor | **A** (character-level text, no G2P, no external aligner) | MIT (sample code) | **OpenRAIL-M** (use-based restrictions, not MIT) | **No.** 44M int8 ≈ 44 MB, int4 ≈ 22 MB, plus a 25M vocoder. Overshoots 10 MB by 2-4x. The repo is archived and the service retired |
| Supertonic 3 (successor) | n/a (product release) | ~99M across ONNX assets | ~400 MB download | as above, 31 languages | A | MIT | OpenRAIL-M | No. Language coverage is the attraction (includes el, id, pl), size is not |
| **Kokoro-82M** | StyleTTS 2 `2306.07691` + iSTFTNet `2203.02395` | 82M | ~327 MB fp32 checkpoint | StyleTTS 2 decoder-only + iSTFTNet, misaki phonemes | F | Apache-2.0 (kokoro pkg) | Apache-2.0 (card: "Apache-licensed weights") | **No.** 82M int4 ≈ 41 MB. Also no cloning, 8 languages, no ca/gl/eu/id/ms |
| **Matcha-TTS** | **2309.03199** (verified) | **18.2M** acoustic + **13.9M** HiFi-GAN vocoder = ~32M | icefall ONNX export `model-steps-3.onnx` = **71 MB**; vocos-22khz-univ.onnx = 51 MB | OT-CFM flow matching, phonemized (espeak-ng IPA) | F | MIT (shivammehta25); icefall Apache-2.0 | Apache-2.0 (icefall model card, confirmed by k2-fsa in sherpa-onnx issue #4265) | **No.** 32M int4 ≈ 16 MB. Cleaner licence than most, still over |
| **VITS** | **2106.06103** (verified) | 36.3M (LJSpeech, per Matcha table) | MMS per-language checkpoints ~145 MB fp32 | end-to-end VAE + normalizing flow, stochastic duration predictor, HiFi-GAN decoder | F (phonemes) | MIT | **MMS: CC-BY-NC 4.0** (1107 langs, one model per language) | **No** at fp32; int4 ≈ 18 MB. Piper is the small VITS variant: ~16M/voice, 63 MB fp32, MIT weights |
| **ZipVoice** | **2506.13053** (verified) | **123M** | 123M fp32 ≈ 492 MB | Zipformer text encoder + Zipformer flow-matching vector field, average-upsampling alignment | F (phonemes for Emilia, chars for LibriTTS) | Apache-2.0 | **CC-BY-NC** (HF k2-fsa/ZipVoice: "pre-trained model is licensed under the CC-BY-NC due to constraints from its training data (Emilia)") | **No.** 123M int4 ≈ 61 MB. Weights also NC |
| **F5-TTS** | **2410.06885** (verified) | 335.8M | ≈ 1.34 GB fp32 | DiT + ConvNeXt v2, flow matching, filler-token padding (no duration model, no aligner) | **A** (text-to-speech alignment learned by cross-attention) | MIT | **CC-BY-NC** (HF card `cc-by-nc-4.0`, Emilia data) | **No.** 336M int4 ≈ 168 MB |
| **Voicebox** | **2306.15687** (verified) | 330M audio + 28M/34M duration | n/a (never released) | non-AR flow matching, infilling | F (MFA phonemes + forced alignment) | code not released | **not released** (Meta ethics statement: model and code not publicly available) | **No.** Unavailable in any form |
| **Fish Speech / OpenAudio S1-mini** | **2411.01156** (verified; the requested `2411.01116` is a typo) | S1-mini 0.5B (S1 4B proprietary) | 0.5B bf16 ≈ 1 GB | dual-AR over GFSQ audio tokens, LLM-based linguistic extraction, **no G2P** | **A** | Apache-2.0 (README: "codebase is released under Apache License"; some cards say BSD-3-Clause for fish-speech-1) | **CC-BY-NC-SA-4.0** (HF `fishaudio/s1-mini`) | **No.** 500M int4 ≈ 250 MB. 13 languages incl. pl, ko |
| **Sesame CSM-1B** | n/a (HF + GitHub; CSM paper is `2410.00037` for Moshi) | 1B backbone + 100M depth decoder + Mimi codec | f16 GGUF 3.4 GB, Q8 1.9 GB, Q4_K 1.1 GB | AR over 32-codebook Mimi RVQ tokens, Llama-3.2 backbone | **A** | Apache-2.0 | Apache-2.0 (HF `sesame/csm-1b`, gated) | **No.** ~1.1 GB at Q4. Good licence, wrong size |
| **Orpheus** | n/a (no paper; HF `canopylabs/*`) | 3B (Llama-3.2-3B base); 150M/400M/1B sizes listed as TODO in the repo | 3B fp32 ≈ 12 GB | AR speech LM over codec tokens, Llama backbone | **A** | Apache-2.0 | Apache-2.0 (HF `canopylabs/orpheus-3b-0.1-pretrained`: `license: apache-2.0`) | **No.** 3B int4 ≈ 1.5 GB. Multilingual family: de, es/it, fr, hi, ko, zh |
| **Vevo** | **2502.07243** (verified) | Vq32ToVq8192 480M + PhoneToVq8192 740M + Vq8192ToMels 330M + Vocos vocoder 250M | n/a published | content/content-style VQ-VAE tokenizer + AR transformer + flow-matching acoustic model + Vocos | mixed (phone path is F; content path is A) | n/a published here | **CC-BY-NC-4.0** (HF `Amphion/Vevo`) | **No.** Over 1B in total, NC weights |
| **Dia** | n/a (no paper; the HF card's "Paper 2305.09636" is unrelated) | 1.6B | ~6.4 GB fp32 | encoder-decoder transformer over DAC codec tokens, byte text tokenizer, **no G2P** | **A** | Apache-2.0 | Apache-2.0 | **No.** English-only, huge. DAC decoder is the extra cost |
| **IndexTTS2** | **2506.21619** (verified) | ~1.5B (UNVERIFIED exact count; cascade T2S + S2M + BigVGANv2) | ~4 GB | AR T2S (semantic tokens) + flow-matching S2M (mel) + BigVGANv2 | **A** with explicit duration token count | **bilibili Model Use License Agreement** (repo LICENSE) | same bilibili model licence, plus a DISCLAIMER | **No.** Licence is the blocker as much as size |
| **Parler-TTS** | **2402.01912** (verified; the requested `2406.00061` is wrong) | 2.2B large / 880M mini | ~4 GB / ~1.7 GB | AR LM over DAC tokens, natural-language prompt control | **A** (byte/char text) | Apache-2.0 | Apache-2.0 (card: "permissively licensed under the Apache 2.0 license") | **No.** Largest licence cleanliness, wrong size |
| **XTTS-v2** | n/a (no paper; Coqui repo) | ~467M | ~1.8 GB fp32 | AR over GPT-2-style latent codes, speaker conditioning, per-language GPT | mixed (per-language GPT, no forced aligner) | MPL-2.0 | **Coqui Public Model License** (non-commercial; separate commercial licence) | **No.** 467M int4 ≈ 234 MB. NC weights |
| **Qwen3-TTS** (12Hz/25Hz, 0.6B/1.7B) | **2601.15621** (verified) | 0.6B / 1.7B | 1.7B bf16 ≈ 3.4 GB | discrete multi-codebook LM over Qwen3-TTS-Tokenizer-12Hz / 25Hz codes | **A** | Apache-2.0 | Apache-2.0 | **No.** Reference ceiling / teacher, not a shippable artifact |

**Reading of the table.** Exactly two systems in the comparison set satisfy the byte budget today:
our own Kitten Pico (4.0 MB int4) and Pocket TTS's 6.9M distilled English model. `small_tts` is
byte-feasible (4.6M params) but its weights are explicitly non-commercial, which the arXiv paper's
own text understates: the paper says the *code* is Apache-2.0 for `src/tiny_voca`, while the repo
README and `MODEL_LICENSE.md` put the repository under PolyForm Noncommercial 1.0.0 and the weights
under a non-commercial terms document requiring written agreement with Factory Group for commercial
use. Treat the paper's "Apache-2.0" as covering `src/tiny_voca` only.

______________________________________________________________________

## 2. Acoustic vs phoneme: how the scope changes

### 2.1 What the two stacks actually are

| | Phoneme + explicit duration (StyleTTS 2 / Kitten / small_tts / VITS) | Acoustic / no G2P (flow-matching over mel or latent, codec LM, CALM) |
|---|---|---|
| Input | phoneme string (+ optional text encoder) | characters/bytes or raw text |
| Alignment | explicit: duration predictor expands phonemes to frames | learned: cross-attention (Supertonic, F5) or a frame-level AR/codec model |
| Prosody | explicit: F0 + energy predictors, style vector | implicit in the acoustic model, or explicit as a length/count token (IndexTTS2) |
| G2P | **required at inference** (our rule-based IPA modules) | **not required** |
| Forced aligner | StyleTTS 2 stage 1 uses an ASR-based text aligner; Voicebox uses MFA; small_tts uses its own forced alignment | none needed for the *model*; Supertonic explicitly eliminates "the need for G2P modules and external aligners" |
| Failure mode | G2P errors, missing lexicon entries, duration model stutter | pronunciation errors learned in-weights, repetition/skip loops (Supertonic 3 notes "improves reading stability, reduces repeat/skip failures") |

### 2.2 What the acoustic model has to learn itself

In the acoustic case the model absorbs all three jobs the phoneme stack delegates:

1. **Pronunciation.** The G2P is inside the weights. For a single language that is a fair trade: our
   eight rule-based IPA modules (`training/ipa.py`, `ipa_ca.py`, `ipa_el.py`, `ipa_eu.py`, `ipa_gl.py`,
   `ipa_id.py`, `ipa_nl.py`, `ipa_pl.py`) are an asset in the phoneme stack and *dead weight* in the
   acoustic one. `training/ipa_ca.py` is ~300 lines of Central Catalan spelling rules with a
   hand-built irregular-word table; that is exactly the knowledge an acoustic model must absorb into
   parameters, and the reason a 4.6M acoustic model would need far more data than we have.
1. **Duration / alignment.** Supertonic keeps an explicit utterance-level duration predictor
   (0.5M params) and still needs cross-attention alignment; Matcha-TTS "learns to speak from scratch
   without external alignments" but pays for it with an OT-CFM objective and 500k updates; F5-TTS
   pads text with filler tokens and lets the DiT align, which is why F5's WER on LibriSpeech-PC
   (2.42 at 32 NFE) is respectable but it is a 336M model.
1. **Prosody.** F0/energy modeling is not free in the acoustic case: it has to be learned jointly with
   the acoustics, or steered by a separate controller. Pocket TTS reaches this by distilling a 313M
   teacher (24-layer, d1024) down to a 6-layer student and then shrinking the backbone to width 224
   and 160; the 6.9M model keeps 12.6x realtime CPU speed and 0.90% WER on LibriSpeech test-clean.

### 2.3 Data requirements and trainability on \<100 h of one language

- Phoneme stack: needs a G2P (we have one) and enough data to learn the acoustic model and the
  duration/F0/energy predictors. StyleTTS 2's own fine-tuning recipe is 1 hour of data, 50 epochs,
  ~4 h on 4xA100. Our data is the binding constraint: 23.6 h of Central Catalan Common Voice for ca
  (provenance register), ~3.8 h + 5.3 h of Greek LibriVox, and candidate-only Basque Parliament.
- Acoustic stack: needs the same acoustic data **plus** the ability to learn pronunciation from it.
  Under 100 h of a single language with volunteer microphones, an acoustic model must learn spelling
  to sound from the transcripts alone. This is the core risk. The two systems that show it works at
  small scale do it differently:
  - **Pocket TTS**: trained on 88k hours of English public audiobook data (AMI, EARNINGS22,
    GIGASpeech, SPGISpeech, TED-LIUM, VoxPopuli, LibriHeavy, Emilia) per the technical report, then
    distilled to 6.9M. Its per-language siblings (en/fr/de/pt/it/es/nl) exist only because each was
    trained on more data than we have. The distillation recipe (teacher -> student -> width cuts ->
    retrain to convergence after each cut) is the part we could reproduce.
  - **small_tts**: trained from scratch on **123 hours** of freely licensed recordings across 8
    languages, phoneme-conditioned, one 3.4 h run on one GPU reproduces the reported WER and speaker
    similarity. This is the closest published precedent for our actual data regime, and it is
    phoneme-conditioned, not acoustic.
  - **Supertonic**: 945 h for the T2F stage on LibriSpeech-clean, 44M total. Its paper's own
    ablation compares against VoiceBox trained on 60k h.
- **Conclusion for \<100 h on commodity hardware**: an acoustic (no-G2P) model at our data scale is a
  research project, not a migration. The phoneme-conditioned stack at 4.6M (small_tts) demonstrably
  trains on 123 h in 3.4 GPU-hours. A distillation path (small student on our \<100 h, teacher-supervised
  targets) is the only realistic way to enter the acoustic family, and the teacher must exist per
  language (see section 7: no permissive teacher covers ca, gl, eu, id, ms).

### 2.4 Byte-budget consequence: vocoder vs codec decoder

This is the decisive asymmetry, and it is why the acoustic family cannot simply be adopted.

- **Vocoder (mel -> waveform)**: the mel domain is where the phoneme stack lives. Small vocoders are
  cheap. Vocos mel-24khz is **13.5M** params, MIT code and weights. iSTFTNet (StyleTTS 2 / Kitten /
  Kokoro) is smaller still; our own Kitten Pico ships its whole 7.2M stack, decoder included, at
  4.0 MB int4. Matcha's HiFi-GAN vocoder is 13.9M. A mel vocoder of 13.5M params is ~6.75 MB int4,
  which is already most of our budget, so a small stack needs a small vocoder, which is why every
  working tiny system uses either iSTFTNet or a heavily pruned vocoder.
- **Codec decoder (tokens -> waveform)**: the acoustic family needs a *codec* decoder, and these are
  10-100x bigger than vocoders:
  - Mimi: the pocket-tts bundle's decoder is **10.3M** params (our own measurement, codec audit),
    **2.62M** in the 18.2M/6.9M distilled models and **1.04M** in the 1.9M model
    (kyutai.org/blog/2026-10-20-pocket-tts-small/). Kyutai's stock `kyutai/mimi` checkpoint is 96.2M
    params total (HF model card) - that is the wrong artifact; the 32-d Gaussian VAE inside
    pocket-tts is the usable one.
  - Qwen3-TTS-Tokenizer-12Hz decoder: **114.3M** params (our own measurement, recon doc), 457 MB
    fp32 / 229 MB fp16 / 114 MB int8. Busts the budget by 11x at int8 and needs distillation. This is
    the single most important number in this section.
  - DAC: 76M total, **54M in the decoder** at decoder_dim 1536 (paper section 4.3); decoder_dim 1024
    gives 49M, decoder_dim 512 gives 31M. MIT, but the smallest DAC decoder is still 3x our whole
    budget. (Dia and Parler both use DAC.)
  - Vocos-encodec: 7.9M (Vocos repo model table) - the smallest codec-flavoured decoder in the set,
    and MIT. Worth a look as a codec-side decoder that is actually shippable.
- **Net effect**: switching from mel to codec tokens does not free bytes, it *adds* a 10M+ decoder
  unless you distil it down to 1-3M, which is exactly what Kyutai did (10.3M -> 2.62M -> 1.04M) and
  what our decoder probe did for the Qwen path (xs 3.27M / s 7.02M / m 14.11M, int4 raw 1.63 / 3.51 /
  7.06 MB). The distillation path is proven and licence-clean (the project's own probe trains a
  decoder against the stock decoder's waveform output, not the source audio).

### 2.5 Named systems, classified

| System | Conditioning | Duration mechanism | G2P needed | Decoder | Notes |
|---|---|---|---|---|---|
| Supertonic (2503.23108) | A, character-level, cross-attention | utterance-level duration predictor (0.5M) | **no** | 25M "F2S" (vocoder-ish), UNVERIFIED exact arch | 44M total, 945 h |
| Supertonic-TTS / Supertonic 3 | A | as above | no | ~25M+ | 99M, 31 langs, OpenRAIL-M, archived repo |
| ZipVoice (2506.13053) | F (phoneme) | average upsampling + learned alignment | yes | Vocos (UNVERIFIED size in paper) | 123M, NC weights |
| Matcha-TTS (2309.03199) | F (espeak IPA) | learned via OT-CFM, no external aligner | yes | HiFi-GAN 13.9M | 18.2M acoustic |
| F5-TTS (2410.06885) | A | filler-token padding, no duration model | no | Vocos | 336M, NC weights |
| Voicebox (2306.15687) | F (MFA) | separate 28M/34M duration model | yes | HiFi-GAN | never released |
| Fish Speech (2411.01156) | A, LLM linguistic extraction | implicit in token AR | no | FF-GAN / codec | 0.5B, NC-SA |
| Sesame CSM-1B | A | implicit (token count) | no | Mimi (10.3M class) | Apache-2.0, gated |
| Orpheus | A | implicit | no | codec | 3B, Apache-2.0 |
| Vevo (2502.07243) | A (content path) / F (phone path) | AR content-style tokens | no / yes | Vocos 250M | CC-BY-NC |
| Kokoro | F (misaki IPA) | StyleTTS 2 duration predictor | yes | iSTFTNet | 82M, Apache-2.0, no cloning |
| Chatterbox | A | implicit | no | S3Gen flow vocoder | 500M / Turbo 350M / Nano 110M, MIT, **retired** Aug 2026 |
| Dia | A (byte tokenizer) | implicit | no | DAC 54M | 1.6B, English only, Apache-2.0 |
| IndexTTS2 (2506.21619) | A | **explicit token-count embedding** | no | BigVGANv2 | ~1.5B, bilibili licence |
| Parler-TTS (2402.01912) | A | implicit | no | DAC 54M | 2.2B, Apache-2.0 |
| Pocket TTS (2509.06926) | A | latent CFG + stop head | no | Mimi-lineage, 1.04-10.3M | MIT code / CC-BY 4.0 weights |
| small_tts (2612.24460) | F | explicit duration predictor | yes | differentiable source-filter vocoder (own) | 4.6M, NC weights |
| XTTS-v2 | mixed (per-language GPT) | implicit | partly | codec | 467M, CPML NC |
| StyleTTS 2 (2306.07691) | F | explicit duration + F0 + energy + diffusion style | yes | iSTFTNet | code MIT, **weights have extra use conditions** |
| VITS (2106.06103) | F | stochastic duration predictor | yes | HiFi-GAN in-decoder | 36.3M, MIT code |

______________________________________________________________________

## 3. Smallest viable SOTA-ish families

Ranked by how close they come to under 10 MB for one language, with the specific number that makes
them fit.

1. **Pocket TTS distilled (CALM), 6.9M params, decoder included.** The specific numbers: backbone
   3.4M (8 layers, width 224, 2 KV heads, rank-64 text table, feed-forward 224), sampling head
   0.84M, **codec decoder 2.62M** (distilled from 10.3M). Total 6.9M. int4 raw ≈ 3.45 MB, which fits
   with room for a G2P and runtime. Measured: WER 0.90% and UTMOS 4.356 on LibriSpeech
   test-clean, 12.6x realtime on one CPU thread. At 18.2M (backbone 14.7M + head 0.84M + decoder
   2.62M) int4 ≈ 9.1 MB, still under. The 1.9M model (backbone 0.78M + head 0.10M + **decoder
   1.04M**) is 1 MB at int4 but UTMOS drops to 3.906 and WER to 1.72%. **This is the only released
   system in the set that is an acoustic (no-G2P) model, is under 10 MB, and has a permissive
   (CC-BY 4.0) weight licence.** Constraint: the released variants are English only; the other
   languages are the 24-layer versions (100M class). Our path would be: train a per-language student
   by distilling Kyutai's recipe (teacher 24L d1024 -> 8L d512 -> width cuts), which is the exact
   recipe Kyutai published in the 2026-10-20 blog.
1. **Our own Kitten TTS 2 Pico (StyleTTS 2 family), 7.2M, 4.0 MB int4.** The specific number that
   makes it fit: 7.2M params of which the iSTFTNet decoder is a small fraction, shipped as int4 ONNX
   with QAT from fp32 (95-99% of phoneme durations identical to fp32, speaker-embedding similarity
   0.996-0.999). The per-language stack is phoneme-conditioned, so the G2P and the explicit
   duration/F0/energy predictors are the architecture, not overhead.
1. **small_tts, 4.6M params.** The specific number: 4.6M with the waveform generator included
   (the parent project tiny-voca is 4.54M / 18 MB fp32). int4 ≈ 2.3 MB, comfortably under. The
   constraint is not size but licence (weights non-commercial; repo PolyForm NC) and the 8-language
   set (en, fr, zh, de, es, ru, ar, sr) which does not include ca, gl, eu, pl, id, ms. Its data
   regime (123 h, 3.4 GPU-hours) is the only published precedent that matches ours.
1. **Matcha-TTS, 18.2M acoustic + 13.9M vocoder.** The specific number: 18.2M acoustic model with
   an OT-CFM decoder, 10 NFE, MOS 3.84 on LJSpeech (paper Table 1), 4.8 GiB train RAM. With a
   13.5M Vocos instead of HiFi-GAN the stack is 31.7M; int4 ≈ 16 MB, still over 10 MB. It would
   need the same width-cut treatment Kyutai applied to Pocket TTS to land, and that is unexplored
   territory for Matcha. Worth noting the paper's own numbers: Matcha 18.2M beats VITS 36.3M,
   Grad-TTS 14.8M and FastSpeech2 41.2M on both WER and MOS.
1. **VITS family via Piper, ~16M per voice.** The specific number: Piper's per-voice VITS models are
   ~16M params, MIT code and MIT weights, and they are the only per-language, one-file-per-voice
   models with the widest language coverage of any system (Piper is the practical answer for ca/gl/eu
   coverage). At int4 ≈ 8 MB, right at the edge; fp32 63 MB. Piper's quality is the incumbent bar we
   already measure.

Explicitly *not* in this list and why: Kokoro 82M, Supertonic 44M/99M, ZipVoice 123M, F5 336M,
CSM 1B, Orpheus 3B, Dia 1.6B, IndexTTS2 ~1.5B, Parler 2.2B, XTTS 467M, Qwen3-TTS 0.6B/1.7B. Every
one of these is an order of magnitude or two over budget even at int4.

______________________________________________________________________

## 4. Decoder reality check

| Decoder | Params | fp32 | fp16 | int8 | Licence | Ships under 10 MB? |
|---|---|---|---|---|---|---|
| **Qwen3-TTS-Tokenizer-12Hz decoder** | **114.3M** (our measurement) | 457 MB | 229 MB (measured 228.3) | 114 MB | Apache-2.0 | **No.** Needs distillation to 5-15M; our probe's xs preset is 3.27M (int4 raw 1.63 MB) |
| MiniMax / Qwen 25Hz tokenizer | UNVERIFIED | | | | Apache-2.0 | UNVERIFIED |
| **Mimi codec (kyutai/mimi stock)** | 96.2M total (HF card) | ~385 MB | | | CC-BY 4.0 | No |
| **Mimi-lineage decoder in pocket-tts bundle** | **10.3M** (our measurement) | ~41 MB | | ~10 MB | CC-BY 4.0 (+ gate prompt on the gated repo) | Marginal at int8, yes at int4 |
| **Pocket TTS distilled decoders** | **2.62M** (18.2M/6.9M), **1.04M** (1.9M) | 10.5 / 4.2 MB | | 2.6 / 1.0 MB | CC-BY 4.0 | **Yes** |
| **DAC decoder** | **54M** (dim 1536), 49M (1024), 31M (512) | 216 / 196 / 124 MB | | 54 / 49 / 31 MB | MIT (code and weights) | **No.** Even the smallest DAC decoder is 3x the whole budget |
| Vocos mel-24khz (vocoder, not codec) | 13.5M | 54 MB | | 13.5 MB | MIT | Marginal; usable as a mel-side vocoder |
| Vocos-encodec-24khz (codec mode) | 7.9M | 31.6 MB | | 7.9 MB | MIT | **Yes at int4**, and MIT |
| HiFi-GAN (Matcha/VITS standard) | 13.9M | 55.6 MB | | 13.9 MB | MIT (upstream); icefall Apache-2.0 | Marginal |
| iSTFTNet (StyleTTS 2 / Kitten / Kokoro) | UNVERIFIED standalone count | | | | MIT (istftnet paper 2203.02395) | **Yes**, this is what we already ship |
| Our Qwen decoder-probe students | xs 3.27M / s 7.02M / m 14.11M | 13.1 / 28.1 / 56.5 MB | | 1.63 / 3.51 / 7.06 MB (int4 raw) | from-scratch, our licence | **Yes** (xs/s), but note the packing caveat |

**Verdict on decoders.** Exactly three families are small enough to ship inside a 10 MB budget:
iSTFTNet-style mel vocoders (what we use), the Pocket TTS distilled Mimi-lineage decoders
(2.62M / 1.04M, CC-BY 4.0), and a from-scratch distilled decoder like our own probe students. Of
those, only iSTFTNet and a from-scratch decoder avoid a non-MIT/Apache weight obligation. Vocos
(mel or encodec mode) is MIT and ships, but as a mel vocoder it is 13.5M - too big next to a 7M
acoustic model unless pruned. DAC is MIT but never shippable at any published size.

**Licence note on our own chain.** The project's codec audit found the Mimi licence text carries no
research-only or non-commercial limit (the register's `research-only` label is a conservative
project status, not a reading of CC-BY 4.0), and that CC-BY has no ShareAlike clause, so shipping
the Mimi decoder costs a NOTICE file naming Kyutai. The same audit's preferred mitigation -
train a small decoder from scratch on registered clean data - removes the obligation entirely and
is what our decoder probe already does.

______________________________________________________________________

## 5. Migration cost: top 2 candidates

Context from the repo: `tiny-tts` already trains on a **pinned fork of `kyutai-labs/pocket-tts`
(MIT)**, with our glue in `training/pocket.py` (the only place the pilot touches upstream training
code), a custom IPA front end per language in `training/ipa*.py`, a WORLD-pitch data pipeline
(UNVERIFIED: the repo has no WORLD-specific module - `training/xutt.py` is a cross-utterance voice
prompt loader, and `training/shardprep.py` / `training/yodasprep.py` are corpus prep - so the
owner's "WORLD-pitch data pipeline" appears to live outside this repo or is not yet committed),
an int4/int8 ONNX export path (`training/quant.py`, `training/sizecheck.py`, `training/ptq_probe.py`,
`training/ptq_sweep.py`, `training/qat_spike.py`), and an eval harness (`eval/ttseval/`) that scores
WER/CER with per-language normalizers and an external UTMOS22 lane.

### 5.1 Candidate A: stay in StyleTTS 2 / Kitten family, add small_tts's recipe (lowest risk)

What it would concretely take:

1. **Copy the source-filter decoder idea, not the weights.** small_tts's differentiator is a
   differentiable source-filter vocoder trained end to end, which removes the mel bottleneck and
   is why 4.6M reaches 2.4% WER. We would train our own variant on our own ca/gl/eu/pl/el/id data
   and keep the kit in `training/tinymodel.py`.
1. **Keep the IPA front ends.** They are ours, MIT-clean, and already per-language. No change to
   `training/ipa*.py`; the phoneme vocabulary in `ipa_ca.py` (37 phonemes incl. stress) becomes the
   model's input vocabulary.
1. **Replace the F0/energy predictors with the WORLD-style pitch pipeline** if that is what the
   pipeline already provides - this is the one place the claim is UNVERIFIED against the repo, so it
   must be confirmed before planning.
1. **Reuse the export path almost unchanged.** `training/sizecheck.py` already computes the byte
   budget and the fake-quant grid must match it byte-for-byte (project AGENTS.md, QAT section); a
   source-filter decoder is more conv-heavy and likely int4-friendlier, but the keep-list rule
   (protect input projection, output head, adaLN modulation path) applies.
1. **Eval harness: no change.** WER/CER per language and UTMOS22 are model-agnostic. What *does*
   change: small_tts reports CER for non-English, and our `eval/ttseval` has per-language
   normalizers already for en/de/es/fr/ko plus `ml_normalize_common_v2.py` for the rest - we would
   need the ca/gl/eu/pl/el/id/ms normalizers registered the same way before any comparison is valid.
1. **Licence work.** small_tts's *code* (PolyForm NC) cannot be vendored into a shipping chain. We
   would reimplement from the arXiv paper description (the paper says the code is Apache-2.0 for
   `src/tiny_voca`, the repo says PolyForm NC - a contradiction to resolve with the authors before
   reading their code, and a reason to reimplement rather than copy). The tiny-voca parent is
   Apache-2.0 for code and weights (github.com/n4ze3m/tiny-voca, HF `n4ze3m/tiny-voca`), and small_tts
   was built on it, so tiny-voca itself is a cleaner reference.
1. **Effort estimate**: 2-4 weeks of one agent's work, mostly data plumbing and training-config
   work, with the risk concentrated in "can 4.6M reach naturalness on our corpus", which is exactly
   the question small_tts answers at 2.4% WER with 123 h.

### 5.2 Candidate B: Pocket TTS / CALM family, per-language distilled student (highest upside)

This is the one the repo is already pointed at, which is a large part of why it is attractive:
`training/pocket.py` wraps the pinned upstream fork, `training/xutt.py` already fixes the
continuation-shortcut failure mode by sourcing the voice prompt from a *different* utterance of the
same speaker, and `training/ko_datagen.py` handles corpus generation.

What it would concretely take:

1. **Per-language teacher.** CALM trains a 313M teacher (24-layer, d1024) per language and distils to
   a 6-layer student, then Kyutai's 2026-10 blog shrinks the backbone by width cuts, retraining to
   convergence after each cut. We need the teacher per language. **This is the hard blocker**:
   Kyutai's released teachers are English-only, and no permissive teacher covers ca/gl/eu/pl/el/id/ms
   (section 7). For those languages the teacher must be built by us, and a 313M teacher needs far
   more data than our \<100 h per language.
1. **Codec choice.** Pocket TTS's own codec is a 32-d Gaussian VAE (Mimi-lineage, CC-BY 4.0). Our
   alternative is the Qwen3-TTS-Tokenizer-12Hz path (Apache-2.0, 12.5 Hz) with a distilled decoder,
   which the recon already ranked as the licence-clean endgame, with a measured decoder-probe
   result (xs 3.27M params, 1.63 MB int4, verified causality and chunked==full decode). That probe is
   the most expensive single piece of work in this document and it is already done.
1. **IPA front ends become optional.** In an acoustic student, `training/ipa*.py` is either unused or
   demoted to a teacher-side normalisation tool. The M1 browser G2P prototype (90% exact on
   hardtext-en without BART) is the runtime-side replacement. Net: we stop maintaining eight IPA
   modules for the shipped artifact, but we lose the guarantee that a wrong IPA rule cannot cause a
   wrong pronunciation.
1. **Training data changes.** The acoustic student learns from text + audio pairs directly, so the
   WORLD-pitch pipeline becomes training-time feature extraction for the teacher or a conditioning
   signal rather than a required input to the shipped model. The data pipeline gets simpler; the
   model's data hunger gets worse.
1. **Export path.** Our int4/int8 ONNX path is reusable: `training/quant.py` and
   `training/sizecheck.py` already implement the symmetric per-output-row int4 grid with fp16
   scales that matches Kitten's released graphs. A Pocket-TTS-derived student would need an ONNX
   export for the causal transformer + sampling head + decoder chain, and the decoder would have to
   be exported separately (and packed int4, per the probe's caveat that fp32-storage-plus-brotli of
   a quantized xs is 3.30 MB, over the ~3 MB decoder headroom).
1. **Eval harness.** No change to the scorer. What changes: the acoustic student has no duration
   predictor, so the eval's "utterance-level duration" checks and any prosody-control assertions
   change shape. UTMOS22 is the metric that matters most here, and the project's own conclusion
   (arXiv 2609.13150) is that absolute UTMOS is not comparable across systems - only same-language,
   same-sentence deltas - so every comparison must be run through `eval/ttseval` with our own
   normalization, never against published UTMOS numbers.
1. **Licence work.** Pocket TTS weights are CC-BY 4.0 (permissive with attribution, no NC clause),
   code MIT. The gated repo's prohibited-use prompt is an acceptable-use gate on top; the
   `pocket-tts-without-voice-cloning` repo is ungated with `license: cc-by-4.0` and is the artifact to
   use. A student distilled from CC-BY weights is not obviously a derivative (the audit's reasoning),
   but shipping Kyutai's decoder tensors would be, and our own scratch-trained decoder is the
   mitigation.
1. **Effort estimate**: 1-3 months, and gated on the per-language teacher question. If the teacher
   must be trained from scratch per language on \<100 h, the acoustic student will not be better than
   the phoneme student, because the teacher is where the pronunciation knowledge lives.

**Recommended sequencing.** Do (5.1) first as a same-data A/B against the current Kitten Pico in the
existing harness. Do (5.2) for English only (where Kyutai's teacher exists) to measure whether the
acoustic family is actually better before betting on it for the eight target languages. The
decisive comparison is not WER but UTMOS22 on our own hardtext suites, since the project's own
measurement says our gap to small_tts is "we sound wrong while saying the right thing".

______________________________________________________________________

## 6. Voice cloning for size decomposition

**Does cloning reduce shipped bytes?** No. It moves bytes from the model file into the voice pack,
and it usually *adds* bytes.

- **The model must grow.** A cloned voice is a speaker-conditioned model. Small_tts's cloning
  variant is 5.0M vs 4.6M for the fixed-voice model (+8.7%), and it needs a speaker encoder at
  inference time: `microsoft/wavlm-base-plus-sv` (CC BY-SA 3.0), which is ~94M params (base-plus)
  and is **not in the repository**. small_tts itself documents this: "the speaker embedding comes
  from microsoft/wavlm-base-plus-sv, fetched on first use... those weights are not part of this
  repository and carry their own licence (CC BY-SA 3.0)". A CC BY-SA dependency in the shipping
  chain is a share-alike obligation, which is materially worse than CC-BY.
- **The voice pack is small but not free.** small_tts's clone models are 20 MB vs 18.5 MB for the
  fixed-voice model. Pocket TTS's `export-voice` produces a safetensors voice embedding from a few
  seconds of audio; Kyutai's own note is that you keep the embedding in memory and reuse it.
  A voice embedding is a few hundred KB at most, so the *voice* is cheap, but it is a per-user
  download and it does not reduce the model file.
- **The decoder does not shrink.** Cloning does not change the decoder's parameter count, so the
  1-10 MB decoder cost (section 4) is unchanged. In the acoustic family, cloning costs *extra*:
  the codec encoder (18M params in Pocket TTS) must ship too, because the prompt audio has to be
  encoded. Kyutai's numbers: 90M generative + 10M decoder + 18M encoder for the cloning path.
- **Net verdict.** For a per-language shipping budget, cloning changes the product from "one model
  per language with N voices" to "one model per language plus one speaker encoder plus a voice
  blob per user". It does not reduce the bytes that matter, and it adds a licence surface
  (CC BY-SA 3.0 for wavlm-base-plus-sv if you use small_tts's approach).

**Small systems that support zero-shot cloning at low parameter counts:**

| System | Cloning? | Params | Weights licence | Notes |
|---|---|---|---|---|
| **Pocket TTS** (6.9M/1.9M) | yes, ~5 s of audio, `export-voice` | 1.9M-100M | CC-BY 4.0 | The cheapest credible cloning system. The 1.9M model's SIM is 0.910 (LibriSpeech test-clean) at UTMOS 3.906 |
| **small_tts** clone variant | yes, few seconds; "pulled" variant equalises similarity across languages | 5.0M | **non-commercial** | Speaker similarity 0.38 en / 0.24 other languages for the plain clone (vs 0.57-0.59 / 0.47-0.55 for XTTS-v2 and OmniVoice); "pulled" raises it to 0.40 |
| Kitten TTS 2 Ternary | yes | 1.7B | Apache-2.0 | Far over budget |
| XTTS-v2 | yes, 6 s | 467M | CPML (NC) | The quality reference the small_tts paper compares against |
| ZipVoice | yes | 123M | CC-BY-NC | Over budget |
| Kokoro | **no cloning** | 82M | Apache-2.0 | Card states "no voice cloning" in the Pocket TTS comparison table |

**Quality cost versus a fine-tuned per-language voice.** This is the strongest argument for keeping
the current approach. small_tts reports, on the same sentences: the cloning variant has *lower*
speaker similarity than XTTS-v2 (467M) and OmniVoice (813M) - 0.38 in English and 0.24 in other
languages against 0.57-0.59 and 0.47-0.55 - and its WER is still lower than both. That is the
signature of the acoustic family in miniature: it says the right words better, but the voice is
wrong. Our project has the opposite profile today: intelligibility near a noisy human recording
(Catalan 20.8% female / 20.3% male vs 17.3% human WER) but naturalness below a 4.6M model, and a
fine-tuned per-language voice is exactly the thing that fixes naturalness. Swapping to a cloned
voice before fixing naturalness would trade our remaining strength (stable, correct, per-language
pronunciation) for our weakest (timbre fidelity).
small_tts also notes that fine-tuning on one minute of a new speaker takes four minutes on a GPU
and raises English similarity by a further 0.10 - so if cloning is wanted later, the cheap answer is
**fine-tune our existing per-language model to the new speaker**, which keeps the shipped bytes
unchanged and the licence surface unchanged. That is strictly better than adopting a cloning
architecture under a 10 MB budget.

______________________________________________________________________

## 7. SOTA reference models for listening comparisons

Language coverage for our targets matters more than headline quality. Target languages for this
question: **Catalan (ca), Galician (gl), Basque (eu), Polish (pl), Greek (el), Indonesian (id),
Malay (ms)**.

| Model | ca | gl | eu | pl | el | id | ms | Licence | Runs on M4 24 GB? |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-TTS** (0.6B/1.7B, 12Hz/25Hz) | no | no | no | **yes** | no | no | no | Apache-2.0 | **yes**, bf16 1.7B ≈ 3.4 GB weights; runs on MPS/CPU but slow. Best single reference for **pl** |
| **Chatterbox Multilingual V3** | no | no | no | **yes** | **yes** | no | **yes** | MIT (code), MIT weights | **yes** at 500M (bf16 ≈ 1 GB). Also Turbo 350M and **Nano 110M** (on-device/CPU, 3x realtime on 8 cores). **Repo retired Aug 2026**, archived MIT. Best for **pl, el, ms** |
| **Kokoro-82M** | no | no | no | no | no | no | no | Apache-2.0 | **yes**, CPU-native, 327 MB fp32. Reference for style-vector/voice-pack UX only; no cloning, no coverage for our targets |
| **Orpheus** (multilingual research release) | no | no | no | no | no | no | no | Apache-2.0 | **yes** at 3B (fp16 ≈ 6 GB) but slow; family is de, es/it, fr, hi, ko, zh |
| **Fish Speech / OpenAudio S1-mini** | no | no | no | **yes** | no | no | no | CC-BY-NC-SA-4.0 | **yes** at 0.5B (≈1 GB bf16). Reference for **pl** only among our targets |
| **XTTS-v2** | no | no | no | **yes** | no | no | no | CPML (non-commercial) | **yes** (≈1.8 GB fp32), but NC weights mean eval-only use |
| **ElevenLabs open alternatives** (Eleven v4 / multilingual v2) | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** | proprietary API (no open weights) | **no local weights**; remote API only. **v4 covers 90+ languages including ca, gl, eu, el, id, ms, pl** - the only permissive-coverage reference that spans all seven of our targets |
| **MMS-TTS** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** | **yes** | CC-BY-NC-4.0 | **yes**, 36.3M per language, but NC. The only open-weight system covering all seven targets |
| **VoxCPM2** (openbmb) | no | no | no | **yes** | **yes** | **yes** | **yes** | Apache-2.0 | 2B params; **pl, el, id, ms** yes; ca/gl/eu no. A strong permissive reference for four of seven |
| **Supertonic 3** | no | no | no | **yes** | **yes** | **yes** | no | OpenRAIL-M | **yes**, ONNX CPU-only, 99M, 31 langs incl. el/id/pl. Reference for **pl, el, id** |
| **Pocket TTS** | no | no | no | no | no | no | no | CC-BY 4.0 | **yes**, CPU, 1.9M-100M. en/fr/de/pt/it/es/nl only |
| **small_tts** | no | no | no | no | no | no | no | non-commercial | **yes**. en/fr/zh/de/es/ru/ar/sr only |
| **Dia** | no | no | no | no | no | no | no | Apache-2.0 | **yes**, 1.6B, English only |
| **Sesame CSM-1B** | no | no | no | no | no | no | no | Apache-2.0 | **yes**, 1.1-3.4 GB GGUF; gated HF. English |
| **Parler-TTS** | no | no | no | no | no | no | no | Apache-2.0 | **yes**, 2.2B ≈ 4 GB. English |
| **IndexTTS2** | no | no | no | no | no | no | no | bilibili model licence | **yes**, ~4 GB |

**The coverage problem, stated plainly.** For Catalan, Galician and Basque there is **no permissive
open-weight model at all** except MMS-TTS (CC-BY-NC, low quality, 9.1% WER on the shared test set
where small_tts gets 2.4%). Everything else is either ElevenLabs' proprietary API or nothing. So
for three of the seven target languages the honest reference ceiling is (a) MMS-TTS as a
same-corpus open-weights baseline, and (b) a remote ElevenLabs v4 render for absolute quality
calibration - not a local model, and its output cannot be redistributed. The project should record
this as a reference-availability gap rather than treat "no model found" as "no reference exists".

**Local vs remote on M4 24 GB.** Everything in the table except ElevenLabs fits in 24 GB of unified
memory: the 0.6B Qwen3-TTS (bf16 ≈ 1.2 GB), Chatterbox V3 (500M), Fish S1-mini, CSM-1B (Q4_K
1.1 GB), Orpheus 3B (fp16 ≈ 6 GB), Dia (1.6B), VoxCPM2 (2B), Supertonic 3 (ONNX CPU), MMS-TTS
(36M per language), Kokoro (82M CPU). The M4 runs these comfortably; the practical limits are
sampling speed for AR models, not memory. Where a remote GPU is genuinely needed: teacher-data
generation at shard scale (Qwen3-TTS 1.7B over our shard texts, which the project already
schedules for Kaggle per the incumbent-landscape doc) and any Whisper-large-v3 ASR rescoring at
volume (the Mac lanes use faster-whisper small/medium and a CPU Qwen3-ASR 0.6B).

**ElevenLabs language coverage, verified:** Multilingual v2 supports 29 languages including
Indonesian, Polish, Greek and Malay, but **not** Catalan, Galician or Basque. **Eleven v4 supports
90+ languages including Basque (eu), Catalan (ca), Galician (gl), Greek (el), Indonesian (id),
Malay (ms) and Polish (pl)** - i.e. v4 is the only system that covers all seven of our targets.
https://elevenlabs.io/docs/overview/models

______________________________________________________________________

## UNVERIFIED / open items

1. **WORLD-pitch data pipeline**: no WORLD/DIO/Harvest module exists in `tiny-tts`; `training/xutt.py`
   is a cross-utterance prompt loader. The pipeline the owner describes was not found in this repo.
1. **iSTFTNet standalone parameter count**: not published; only the whole-stack Kitten figures
   (7.2M for Pico) are confirmed.
1. **Supertonic's 25M "F2S" module architecture**: the paper gives the parameter count but not the
   exact vocoder design; the 44M total is confirmed, the on-disk size is not published.
1. **IndexTTS2 exact parameter count** (~1.5B): taken from our own comparison doc, not from the
   paper's table.
1. **ZipVoice's vocoder identity and size**: the paper confirms the total 123M but the decoder split
   was not verified.
1. **Pocket TTS teacher availability per non-English language**: Kyutai's published teachers are
   English; whether a per-language teacher recipe exists for fr/de/pt/it/es/nl at the 313M scale is
   UNVERIFIED. This is the load-bearing unknown for candidate B.
1. **Pocket TTS distilled variants on the Hub**: the 1.9M/6.9M/18.2M English models are documented
   in Kyutai's 2026-10-20 blog and the repo CLI; the exact Hub file sizes are confirmed only for
   community GGUF conversions (23.8 MB f16 for the 1.9M model), not for Kyutai's own files.
1. **Code and weight licence conflict in small_tts**: the arXiv paper says `src/tiny_voca` is
   Apache-2.0 and the repo is PolyForm Noncommercial with non-commercial weights. Treat as NC.
1. **Qwen3-TTS 25Hz tokenizer decoder size**: not measured by us and not found published.
1. **Chatterbox Nano (110M)** appeared in the repo README during 2026; its licence and coverage were
   not read from the model card.

## Bottom line

The set contains exactly two systems that fit under 10 MB per language today: our own Kitten Pico
(4.0 MB int4) and **Pocket TTS's 6.9M distilled English model** (backbone 3.4M + head 0.84M +
**2.62M distilled decoder**, int4 ≈ 3.5 MB, WER 0.90%, 12.6x realtime CPU, CC-BY 4.0 weights, MIT
code). The third, small_tts at 4.6M, fits the bytes but its weights are non-commercial and its
languages miss ours. Everything else in the comparison set is 4x to 1000x over budget.

The acoustic-vs-phoneme question resolves to a data question, not an architecture question: our
\<100 h per language can train a phoneme-conditioned 4.6M model (small_tts: 123 h, 3.4 GPU-hours),
but there is no permissive teacher for ca, gl, eu, pl, el, id or ms, so an acoustic student would
have to learn pronunciation from our own data, which is exactly what our hand-written IPA modules
already encode for free. The acoustic family's real cost is not the decoder (Pocket TTS proved a
2.62M distilled decoder works) but the absence of a teacher.

And on cloning: it does not reduce shipped bytes, it moves them and adds a CC BY-SA 3.0 speaker
encoder. Fine-tuning our existing per-language model to a new speaker takes four minutes and
raises similarity by 0.10 with zero change to the shipped artifact.

______________________________________________________________________

## Source index

Every non-obvious number in this document traces to one of these. Accessed 2026-12-28.

**arXiv abs pages (id verified to exist and to be the right paper):**

- StyleTTS 2: https://arxiv.org/abs/2306.07691
- VITS: https://arxiv.org/abs/2106.06103
- Matcha-TTS: https://arxiv.org/abs/2309.03199
- Voicebox: https://arxiv.org/abs/2306.15687
- F5-TTS: https://arxiv.org/abs/2410.06885
- ZipVoice: https://arxiv.org/abs/2506.13053
- SupertonicTTS: https://arxiv.org/abs/2503.23108
- CALM / Pocket TTS: https://arxiv.org/abs/2509.06926
- Fish Speech: https://arxiv.org/abs/2411.01156
- Vevo: https://arxiv.org/abs/2502.07243
- IndexTTS2: https://arxiv.org/abs/2506.21619
- Parler-TTS: https://arxiv.org/abs/2402.01912
- small_tts: https://arxiv.org/abs/2612.24460
- Qwen3-TTS Technical Report: https://arxiv.org/abs/2601.15621
- DAC: https://arxiv.org/abs/2306.06546
- Moshi/Mimi: https://arxiv.org/abs/2410.00037
- iSTFTNet: https://arxiv.org/abs/2203.02395
- Chatterbox-Flash (for Chatterbox's architecture): https://arxiv.org/abs/2605.30748
- XLS-R (per-language train hours for ca/gl/eu/el/id): https://arxiv.org/abs/2111.09296
- MMS (1,107 languages, per-language WER table): http://www.jmlr.org/papers/volume25/23-1318/23-1318.pdf

**Official repos and model cards:**

- KittenTTS docs (params and int8/int4 sizes per language, int4 CER table): https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md ; model card https://huggingface.co/KittenML/kitten-tts-2-pico
- StyleTTS2 repo (MIT) and licence conditions on weights: https://github.com/yl4579/StyleTTS2 ; https://github.com/yl4579/StyleTTS2/issues/37 ; config https://github.com/yl4579/StyleTTS2/blob/main/Configs/config.yml
- Pocket TTS repo (MIT) and small-model release: https://github.com/kyutai-labs/pocket-tts ; https://kyutai.org/blog/2026-10-20-pocket-tts-small/ ; ungated weights https://huggingface.co/kyutai/pocket-tts-without-voice-cloning (card `license: cc-by-4.0`)
- small_tts repo (PolyForm NC + NC weights) and licences: https://github.com/andrijaster/small_tts
- tiny-voca (Apache-2.0 code and weights, 4.54M): https://github.com/n4ze3m/tiny-voca ; https://huggingface.co/n4ze3m/tiny-voca
- Supertonic (MIT code, OpenRAIL-M weights, archived): https://github.com/supertone-oss-archive/supertonic ; https://huggingface.co/Supertone/supertonic-3
- ZipVoice (Apache-2.0 code, CC-BY-NC weights): https://github.com/k2-fsa/ZipVoice ; https://huggingface.co/k2-fsa/ZipVoice
- F5-TTS (MIT code, CC-BY-NC weights): https://github.com/SWivid/F5-TTS ; https://huggingface.co/SWivid/F5-TTS
- Fish Speech (Apache code, CC-BY-NC-SA weights): https://github.com/fishaudio/fish-speech ; https://huggingface.co/fishaudio/s1-mini
- CSM (Apache-2.0, gated): https://github.com/SesameAILabs/csm ; https://huggingface.co/sesame/csm-1b
- Orpheus (Apache-2.0): https://github.com/canopyai/Orpheus-TTS ; https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained
- Vevo (CC-BY-NC-4.0): https://huggingface.co/Amphion/Vevo
- Kokoro-82M (Apache-2.0, voices list): https://huggingface.co/hexgrad/Kokoro-82M
- Chatterbox (MIT, retired): https://github.com/resemble-ai/chatterbox ; https://huggingface.co/ResembleAI/chatterbox
- Dia (Apache-2.0, DAC decoder): https://github.com/nari-labs/dia ; https://huggingface.co/nari-labs/Dia-1.6B
- IndexTTS2 (bilibili model licence): https://github.com/index-tts/index-tts
- Parler-TTS (Apache-2.0): https://huggingface.co/parler-tts/parler-tts-large-v1
- XTTS-v2 (CPML): https://huggingface.co/coqui/XTTS-v2
- MMS-TTS (CC-BY-NC-4.0, 1107 langs): https://huggingface.co/facebook/mms-tts
- Qwen3-TTS (Apache-2.0) and tokenizer decoder config: https://github.com/QwenLM/Qwen3-TTS ; https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz ; decoder config https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py
- Mimi (CC-BY 4.0, 96.2M): https://huggingface.co/kyutai/mimi ; https://github.com/kyutai-labs/moshi
- DAC (MIT code and weights; 76M total, 54M decoder): https://github.com/descriptinc/descript-audio-codec
- Vocos (MIT; 13.5M mel, 7.9M encodec): https://github.com/charactr-platform/vocos
- Matcha icefall ONNX export sizes and Apache-2.0 weights: https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/matcha.html ; licence confirmation https://github.com/k2-fsa/sherpa-onnx/issues/4265
- VITS repo (MIT): https://github.com/jaywalnut310/vits
- Piper (MIT code and weights): https://github.com/rhasspy/piper/blob/master/LICENSE.md
- VoxCPM2 (Apache-2.0, 30 langs): https://huggingface.co/openbmb/VoxCPM2
- ElevenLabs model list and language coverage: https://elevenlabs.io/docs/overview/models ; https://elevenlabs.io/docs/help-center/other/what-languages-do-you-support/
- sherpa-onnx model registry licence table (per-developer weights licences): https://github.com/AACTools/sherpa-onnx-tts-models/blob/main/overrides.py
- Small CPU TTS benchmark (independent third-party measurements): https://erogol.com/small_tts_bench/

**Project-internal measurements reused (not re-derived here):**

- Qwen3-TTS-Tokenizer-12Hz decoder 114.3M / 457 MB fp32 / 229 MB fp16 / 114 MB int8: `tiny-tts/docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`
- Mimi-lineage decoder 10.3M measured from safetensors headers: `tiny-tts/docs/research/2026-12-22-codec-license-audit.md`
- Decoder-probe presets xs 3.27M / s 7.02M / m 14.11M and the packed-int4 caveat: `tiny-tts/docs/research/2026-12-22-decoder-probe-verification.md`
- Our own WER per language (ca 20.8/20.3, gl 19.0/23.4, eu 39.0/41.4 vs human 17.3/18.2/35.2): `tiny-tts/docs/research/2026-12-28-technology-comparison.md` and `2026-12-27-natural-voices.md`
- Our baseline stack description (7.2M, PL-BERT, explicit duration/F0/energy, 256-dim style split, iSTFTNet, 24 kHz, int8 8.0 MB / int4 4.0 MB): `tiny-tts/docs/research/2026-12-28-technology-comparison.md`
