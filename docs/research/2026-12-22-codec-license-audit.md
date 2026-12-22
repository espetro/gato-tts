# Codec license audit: Mimi and permissive alternatives

Date: 2026-12-22. All web sources below were accessed 2026-12-22 unless stated. This is a measurement and research audit, not legal advice. Nothing here was reviewed by counsel.

## Bottom line

1. The Mimi license is CC-BY 4.0 on the weights and MIT/Apache on the code. The CC-BY 4.0 legal text contains no research-only or non-commercial restriction. The register's `research-only` status for Mimi is a conservative project label, not a reading of the license. It is stricter than the project's own treatment of CC-BY training data.
2. The register row treats "Mimi codec weights" as one artifact. There are two. `kyutai/mimi` is a stock RVQ codec. The codec that pocket-tts and the pilot actually use is a 32-dimensional Gaussian VAE derived from Mimi, shipped inside the gated `kyutai/pocket-tts` repo. Both are CC-BY 4.0, but only the second has an acceptable-use gate on top.
3. Under the license text, attribution is triggered by Sharing the Licensed Material or Adapted Material. Training a model on codec latents is not Sharing. Shipping the Mimi decoder tensors is. A decoder trained from scratch and not initialized from Mimi tensors is not obviously Adapted Material, though that point is unsettled for weights.
4. No permissive codec is a drop-in for the pocket-tts latent interface (24 kHz, 12.5 frames/s, 32-d continuous Gaussian latent). The closest permissive match is `Qwen/Qwen3-TTS-Tokenizer-12Hz` (Apache-2.0, 12.5 Hz, 24 kHz, Mimi lineage), but it is discrete 16-codebook RVQ with a larger decoder, and its training data is not disclosed.
5. Every codec examined, Mimi included, has an opaque or partly non-permissive upstream data chain. A license grant cannot be cleaner than the rights the grantor held. Only a codec trained from scratch on registered clean data has a verifiable chain.
6. Verdict: legally unclear at the edges, cheap to mitigate. Recommended path is a hybrid (section 4). Mimi stays a training-time encoder with attribution recorded, and a small decoder trained from scratch on registered clean audio is what ships. Fallback is shipping the Mimi decoder with attribution.

## 1. Exact terms of Mimi

### 1.1 What was read

| Source | URL | What it says |
|---|---|---|
| Mimi model card, front matter and body (rev `89091b3e466eb6a9d11e537bf26b144f194978f7`, lastModified 2025-07-02, ungated) | https://huggingface.co/kyutai/mimi | `license: cc-by-4.0`; body line `- **License:** CC-BY` |
| Moshi README, License section | https://github.com/kyutai-labs/moshi (README.md at main) | "The present code is provided under the MIT license for the Python parts, and Apache license for the Rust backend." and "The weights for the models are released under the CC-BY 4.0 license." Also in the model list: "All models are released under the CC-BY 4.0 license." |
| Moshi repo files | https://github.com/kyutai-labs/moshi | `LICENSE-MIT` and `LICENSE-APACHE` both present at main; there is no separate weights license file (`LICENSE-CC-BY` returns 404) |
| pocket-tts code | https://github.com/kyutai-labs/pocket-tts | `LICENSE` present at main (MIT; the register already verified it at the pinned commit `796abfa0037a4172e9334566b3cfbf6df8eec240`, committed 2026-12-18T16:20:11Z) |
| `kyutai/pocket-tts` HF repo (rev `64d365c78d353ddeadadf12dd2a2baaeeb7ae602`, lastModified 2026-12-03) | https://huggingface.co/api/models/kyutai/pocket-tts | `license: cc-by-4.0`, `gated: auto`, plus an `extra_gated_prompt` (quoted below). README is not readable without auth (HTTP 401), so only API metadata was read |
| CC BY 4.0 legal code | https://creativecommons.org/licenses/by/4.0/legalcode.en | quoted below |
| Mimi paper (Moshi report) | https://arxiv.org/abs/2410.00037 | architecture and training data statements, quoted below |
| CALM paper | https://arxiv.org/abs/2509.06926 | describes the VAE variant pocket-tts uses |

The Mimi card says nothing about outputs, about training downstream models, about research-only use, or about commercial use. Its only usage language is under Out-of-Scope Use: "The model is not intended to be used to impersonate other people or any malicious use of any kind." On training data it says only "The training data is detailled in the paper."

The gated pocket-tts repo adds this prompt (verbatim from the API `cardData.extra_gated_prompt`): "Prohibited use: Use of our model must comply with all applicable laws and regulations and must not result in, involve, or facilitate any illegal, harmful, deceptive, fraudulent, or unauthorized activity. Prohibited uses include, without limitation, voice impersonation or cloning without explicit and lawful consent; misinformation, disinformation, or deception ...; and the generation of unlawful, harmful, libelous, abusive, harassing, discriminatory, hateful, or privacy-invasive content. We disclaim all liability for any non-compliant use." The same text appears in the pocket-tts README under "Prohibited use". It is an acceptable-use term, not a research-only or non-commercial term. Whether a click-through gate can add terms on top of a CC-BY grant is not settled by the CC text; CC-BY 4.0 section 2(a)(5)(C) restricts what a licensee may impose downstream, and says nothing about a licensor's separate contract. Practical consequence: the account that clicked through the gate accepted that prompt.

### 1.2 Two different artifacts called Mimi

Verified from the pinned pocket-tts commit and the CALM paper:

- `pocket_tts/config/english_2026-10.yaml` sets `mimi.sample_rate: 24000`, `inner_dim: 32`, `outer_dim: 512`, `frame_rate: 12.5`, `quantizer: {dimension: 32, output_dimension: 512}`.
- `pocket_tts/modules/dummy_quantizer.py`: "Simplified quantizer that only provides output projection for TTS. This removes all unnecessary quantization logic since we don't use actual quantization."
- CALM paper section 5.1: "Our VAE is based on Mimi (Défossez et al., 2024b) but enforces gaussian inner latents instead of a categorical distribution." Table 1 text: "our 32-dimensional VAE matches an 8-RVQ Mimi codec on MOSNet".
- Mimi paper: "We use Q = 8 quantizers, each with a codebook size of NA = 2048. At 12.5Hz, this represents a bitrate of 1.1kbps." and "While the latent dimension is 512, we project embeddings to 256 dimensions before applying the RVQ".

So `kyutai/mimi` (96M parameters, RVQ, 256-d quantizer space) and the `mimi.*` tensors inside `kyutai/pocket-tts` (32-d Gaussian VAE, no RVQ) are different trained models that share an architecture family. The register row, the stack doc and the pilot kernel all say "Mimi" for the second one. The weights the pilot fetches are `hf://kyutai/pocket-tts/languages/english/model.safetensors@db04f0e...`, which is the gated repo.

Pocket-tts code detail relevant to swapping: `TTSModel` freezes Mimi in training and does not checkpoint it ("Training freezes Mimi and does not checkpoint it" is a code comment), the loader strips `model.quantizer.vq.*` from stock-layout checkpoints, and a config can point `mimi.weights_path` at other weights (the training args mention a reward-decoder config with its own decoder dims). Whether a stock `kyutai/mimi` checkpoint yields a usable 32-d latent was not tested and is unlikely, since the stock model was not trained with a Gaussian 32-d bottleneck.

### 1.3 Weights vs code vs outputs

| Thing | License | Evidence |
|---|---|---|
| Mimi code (moshi Python) | MIT | Moshi README |
| Mimi/Moshi Rust backend | Apache-2.0 | Moshi README |
| pocket-tts code | MIT | repo LICENSE |
| Mimi weights (`kyutai/mimi`) and Moshi weights | CC-BY 4.0 | HF metadata, card, Moshi README |
| Pocket-tts bundle including `mimi.*` VAE tensors | CC-BY 4.0 plus gate prompt | HF API metadata |
| Audio decoded by Mimi, and latents produced by its encoder | no statement by Kyutai | cards and READMEs are silent; no outputs clause was found anywhere |

On outputs: there is no clause. The latents are a transform of the input audio, so the input audio's own license (CC-BY for HiFiTTS-2, CC0 for Common Voice, and so on) is what governs them in the first place, with or without Mimi.

### 1.4 What the CC-BY 4.0 text attaches to

Quoted from the legal code (accessed 2026-12-22):

- Section 1: "Licensed Material means the artistic or literary work, database, or other material to which the Licensor applied this Public License."
- Section 1: "Adapted Material means material subject to Copyright and Similar Rights that is derived from or based upon the Licensed Material and in which the Licensed Material is translated, altered, arranged, transformed, or otherwise modified in a manner requiring permission under the Copyright and Similar Rights held by the Licensor."
- Section 2(a)(1): the grant is to "reproduce and Share the Licensed Material, in whole or in part; and produce, reproduce, and Share Adapted Material." No field-of-use limitation, no commercial limitation.
- Section 2(a)(2): "where Exceptions and Limitations apply to Your use, this Public License does not apply, and You do not need to comply with its terms and conditions."
- Section 3(a)(1): "If You Share the Licensed Material (including in modified form), You must: retain the following if it is supplied by the Licensor ...: identification of the creator(s) ...; a copyright notice; a notice that refers to this Public License; a notice that refers to the disclaimer of warranties; a URI or hyperlink to the Licensed Material to the extent reasonably practicable; indicate if You modified the Licensed Material ...; and indicate the Licensed Material is licensed under this Public License, and include the text of, or the URI or hyperlink to, this Public License." Section 3(a)(2) lets you meet this "in any reasonable manner based on the medium, means, and context", including by hyperlink.
- Section 3(b): "If You Share Adapted Material You produce, the Adapter's License You apply must not prevent recipients of the Adapted Material from complying with this Public License."

The license has no ShareAlike clause. Worst case, the obligation is a notice, and an Apache-2.0 or MIT license on your own contribution is compatible.

Answers to the specific questions:

- Does CC-BY on the weights attach attribution to models trained ON the codec latents? By the license text, no. The obligation is conditioned on Sharing Licensed Material, and training a model is not Sharing. The trained flow model contains no Mimi tensors. If a shipped product pairs that model with the Mimi decoder, the decoder is Shared and needs the notice. Kyutai's own `pocket-tts` repo and the community (below) ship CC-BY codec weights next to separately licensed models.
- Does it attach to models trained to DISTILL the codec? It depends on whether the student is "derived from or based upon" and "modified in a manner requiring permission under" copyright. A student trained black-box on decoder outputs, or a decoder trained from scratch on (encoder latent, real audio) pairs, copies no tensors. Whether functional imitation is an adaptation of weights is untested in anything read here. A student initialized from Mimi tensors (fine-tuning, pruning, width shrinking) is the clearest Adapted Material case and must carry the notice. I found nothing in the sources that settles the scratch-trained case, so it stays flagged as unsettled.
- What does research-only mean here, and is the register accurate? The CC-BY text does not limit use to research. The word does not appear in the Mimi card, the Moshi README or the CC legal code. The register defines `research-only` as a project status ("usable in experiments, never in shipped artifacts or their training chain"), so the row is internally coherent. But a reader of "CC-BY 4.0 | research-only" will infer a license limit that does not exist. The label is conservative, and it is stricter than the register's own policy, which tolerates CC-BY training data with attribution and says CC-BY needs "attribution machinery" and a why-no-permissive-alternative note. Mimi at CC-BY 4.0 sits in the same tolerated category as HiFiTTS-2. That inconsistency is the finding; the register's text on shipping mixed-license dependencies is the real constraint.
- Gradium's Apache claim: `gradium/phonon-31m-en` is labeled Apache-2.0 on its card ("The weights, tokenizer and voices in this repository are released under Apache 2.0"). I read the safetensors header at the current head (rev `0a1604157a6c659480e779361a61f809451d0d49`, lastModified 2026-12-08) by HTTP range request. It contains `mimi.decoder` (3,974,945 parameters), `mimi.decoder_transformer` (6,297,600), `mimi.quantizer` and `mimi.upsample` (16,384 each), about 10.3M parameters of Mimi-lineage decoder, alongside the 31M flow model. The Gradium launch post says "The same flow-matching head and Mimi decoder are shared by all the Phonon models" (https://gradium.ai/blog/release-phonon-open-weight), and the xn-ptts README FAQ says the 4.5m, 6.8m and 13m models have "a smaller audio decoder". The xn-ptts README says "the Mimi and speaker encoders are not released." Whether those decoder tensors are bit-identical to Kyutai's CC-BY tensors, fine-tuned from them, or independently trained was not determined, because comparing needs the gated pocket-tts weights. Whether Gradium holds the right to relicense them is not stated anywhere I read. Treat the Apache label as unverified for the `mimi.*` tensors. The register's pin (`92741c5b...`) still resolves on the Hub (HTTP 200) but is no longer head.

### 1.5 Provenance of Mimi's own training data

The Mimi paper says (section 4.2): "We use an audio collection of 7 million hours, which we call the unsupervised audio dataset, of readily available audio content, the majority of which contains English speech." It does not enumerate sources. The CALM paper's TTS training data (appendix D) is "AMI Carletta (2007), EARNINGS22 ..., GIGASpeech ..., SPGISpeech ..., TED-LIUM ..., VoxPopuli ..., LibriHeavy ..., and Emilia ... It results into 88k hours of audio." Which of these trained the VAE specifically is not stated in the passages I read. I did not read the license terms of those corpora in this audit; from general knowledge some of them (TED-LIUM, SPGISpeech, original Emilia) carry non-commercial or research terms, which should be verified before anyone leans on that. The point stands independent of the details: Kyutai's CC-BY grant on the codec cannot be cleaner than the rights Kyutai held in the audio, and Kyutai does not disclose that chain. No weights-trained-on-NC-data theory was tested here.

Also note the Mimi recipe distills a WavLM teacher (paper: "we distill non-causal embeddings from WavLM (Chen et al., 2022)"). WavLM's weight license was not verified (the HF card for `microsoft/wavlm-large` has no license field; `microsoft/unilm` has an MIT LICENSE file at the repo level). Any scratch codec or VAE that copies the recipe inherits that question.

## 2. Do weights trained on CC-BY artifacts inherit attribution?

The register's conservative position: treat them as if they do.

What the primary sources support:

- The CC-BY attribution duty is triggered by Sharing the Licensed Material (section 3(a)(1)). Training is not Sharing. A model that contains no copy of the work is not obviously Licensed Material or Adapted Material.
- CC's own guidance (https://creativecommons.org/2023/08/18/understanding-cc-licenses-and-generative-ai/): "we believe there are strong arguments that, in most cases, using copyrighted works to train generative AI models would be fair use in the United States, and such training can be protected by the text and data mining exception in the EU. However, whether these limitations apply may depend on the particular use case." And: "If a work is CC licensed, does that person need to follow the license in order to use the work in AI training? Not necessarily." And: "To the extent your AI training is covered by an exception or limitation to copyright, you need not rely on CC licenses for the use." This lines up with section 2(a)(2) of the license itself.
- I did not survey case law or regulator guidance for this audit (EU AI Act transparency duties, US court decisions on model-as-derivative-work, current as of December 2026). The position above rests on the license text and CC's published view only. Counsel review would be the way to settle it.

Is the conservative position right? Yes as a rule, with a caveat on how it is used.

- It is cheap. CC-BY has no ShareAlike, so the downside it protects against is a notice file naming the datasets and Kyutai. That cost is nearly zero and compatible with Apache-2.0 or MIT on our own weights.
- It correctly puts the leverage at data-selection time. Preferring CC0 and public-domain sources shrinks the notice list for free.
- It is wrong only if it is used to block CC-BY codec weights while accepting CC-BY data under the same policy. The directive (permissive-first, CC-BY with attribution plus written justification, GPL/NC/SA never) already covers Mimi. The honest status for Mimi is "mixed-license dependency, justification needed", not "research-only".
- The conservative position does not address upstream-of-upstream risk (section 1.5). That risk is real for every codec and is unaffected by how we treat our own derivatives.

## 3. Alternatives survey

Target interface for a pocket-tts-shaped stack: 24 kHz mono, 12.5 frames/s, a 32-d continuous (Gaussian) latent, causal and streaming, decoder small enough for browser and phone kernels. Metadata below was read from the HF API and the repos on 2026-12-22.

| Codec | Code license | Weights license | Rate class vs Mimi | Languages / training data | Adoption in TTS | Fit |
|---|---|---|---|---|---|---|
| Mimi, stock (`kyutai/mimi`) | MIT / Apache (Rust) | CC-BY 4.0 | 24 kHz, 12.5 Hz, 8 RVQ x 2048, 1.1 kbps, 96M params | 7M h "readily available audio", mostly English | Moshi, Kyutai TTS (`kyutai/tts-1.6b-en_fr`, CC-BY 4.0 per HF metadata), Sesame CSM-1B and Dia2-2B (both Apache-2.0 models on the Hub; their use of Mimi is from general knowledge, not checked here), pocket-tts | reference |
| Pocket-tts VAE (in `kyutai/pocket-tts`) | MIT | CC-BY 4.0 + gate prompt | 24 kHz, 12.5 Hz, 32-d Gaussian latent | not stated for the VAE | pocket-tts, Phonon (decoder only) | the interface to match |
| Qwen3-TTS-Tokenizer-12Hz | Apache-2.0 (repo LICENSE) | Apache-2.0 (HF metadata and card) | 24 kHz, 12.5 Hz, 16 RVQ x 2048 (1 WavLM-distilled semantic + 15 acoustic), 170.6M params | tokenizer data not stated; the TTS model is trained on 5M+ h in 10 languages incl. en/es/fr/de/ko | Qwen3-TTS | closest permissive match |
| SNAC 24 kHz speech (`hubertsiuzdak/snac_24khz`) | MIT | MIT (HF metadata) | 24 kHz, 0.98 kbps, 3 RVQ levels at 12/23/47 Hz, 19.8M params | "internal dataset", 2,730 h seen in training, speech-only for this checkpoint; data not disclosed | Orpheus TTS (Apache-2.0; its decoder imports `snac`) | architecture mismatch (multi-rate) |
| DAC (`descriptinc/descript-audio-codec`) | MIT | MIT (README: "Weights are released as part of this repo under MIT license") | 44.1 kHz at 8 kbps, 86 Hz class; 24 kHz and 16 kHz variants at much higher frame rates | speech+music+sound: DAPS, DNS Challenge 4, Common Voice, VCTK, MUSDB, Jamendo, AudioSet (paper) | Parler-TTS (its config uses `parler-tts/dac_44khZ_8kbps`) | mismatch (rate, bitrate) |
| EnCodec | MIT (since April 2023) | unresolved | 24 kHz at 1.5 to 24 kbps, 75 Hz | general audio | MusicGen, VALL-E-style | rejected, see below |
| SpeechTokenizer (`fnlp/SpeechTokenizer`) | Apache-2.0 | not stated on the card | 16 kHz, 50 Hz, 8 RVQ | LibriSpeech (English) with HuBERT teacher | USLM line of work | poor fit (16 kHz, English only) |
| WavTokenizer (`novateur/...`) | MIT | MIT (HF metadata) | 24 kHz, single codebook at 40 or 75 tokens/s | LibriTTS and up to 80k h mixed | audio LMs | wrong shape |
| NeuCodec (`neuphonic/neucodec`) | Apache-2.0 | Apache-2.0 per HF metadata | not read (card gated, HTTP 401) | not read | Neuphonic | not reviewed |
| NVIDIA NanoCodec | NeMo | NVIDIA Open Model License (`license: other`) | 22.05 kHz, 12.5 fps FSQ variants | multilingual per card | Magpie TTS | license not Apache/MIT; text not read; excluded |
| X-Codec2 | not examined | CC-BY-NC 4.0 | 50 Hz single codebook | | Llasa | excluded (NC) |
| BigCodec | not examined | CC-BY-SA 4.0 | | | | excluded (SA) |
| Stable-codec speech 16k | MIT (repo) | `license: other` (Stability), gated | 16 kHz | | | excluded; text not read |

Adoption column: Orpheus (imports `snac`), Parler-TTS (config names a DAC audio encoder), Magpie TTS (named on the NVIDIA card), Qwen3-TTS and Phonon were checked against primary sources. The other adoption entries and the DAC and EnCodec frame-rate figures are from general knowledge and were not verified.

### 3.1 Notes that matter

- EnCodec: the repo README says "The code in this repository is released under the MIT license". The weights have no stated license. facebookresearch/encodec issue 69 "License of the weights?" is open, and a 2026-10-15 comment records that "Until April 2023 the README stated that this repository was released under CC-BY-NC 4.0". In issue 49 (closed) the maintainer wrote "The code is now available under the MIT license :)"; a follow-up there asking whether the pretrained weights are also MIT has no maintainer answer (the thread has three comments). Not acceptable under "license text reviewed before use".
- DAC: the license is MIT for code and weights, which resolves the register's "weights license check open". The paper's training data list includes music and general-audio sets (MUSDB, Jamendo, AudioSet). I did not read those dataset licenses here, and from general knowledge some music sets carry non-commercial terms. So the MIT label is a grant, not a clean chain. This is the same shape of problem as Mimi.
- SNAC: the license is MIT for code and speech weights, but the paper says the training set is "our internal dataset" and does not name it. Clean grant, opaque data.
- Qwen3 tokenizer: from `config.json`: `input_sample_rate: 24000`, `output_sample_rate: 24000`, `encode_downsample_rate: 1920` (so 12.5 frames/s), encoder `codebook_dim: 256`, `num_semantic_quantizers: 1`, decoder `latent_dim: 1024`, `decoder_dim: 1536`, `upsample_rates: [8, 5, 4, 3]`. The technical report says it builds "on the semantic-acoustic disentangled quantization strategy of the Mimi architecture" and uses "WavLM ... as a teacher to guide the first semantic codebook layer". Its self-reported Table 4 (16 codebooks, 12.5 fps) is PESQ_WB 3.21, PESQ_NB 3.68, STOI 0.96, UTMOS 4.16, SIM 0.95, against Mimi at 2.88, 3.42, 0.94, 3.87, 0.87. This is a vendor benchmark, not reproduced here. The checkpoint is 170.6M parameters, larger than Mimi, with a heavy decoder, so it is not the tiny-decoder target as shipped.
- Phonon family: the larger models (`phonon-4.5m` to `13m`, `40m`, `40m-multilingual`, per-language 40m) are CC BY-NC 4.0 per the xn-ptts README. They are excluded. Only phonon-31m-en is Apache.

### 3.2 Least surgery

Ranked by how little changes in a pocket-tts-shaped stack:

1. Keep the Mimi-family 32-d VAE latent as the training interface, and replace only the decoder. Nothing in the flow model, tokenizer, data loader or xn-ptts kernel interface changes. This is what the stack doc already plans as "small Mimi decoder distillation".
2. Qwen3-TTS-Tokenizer-12Hz as a base for a new VAE. It matches frame rate and sample rate and has a Mimi-style encoder, so the encoder and recipe are the closest permissive starting point. But it outputs RVQ codes, not a 32-d Gaussian latent. A 32-d Gaussian bottleneck would need to be trained on top, or the whole VAE retrained CALM-style, and the flow model would need to be retrained to the new latent space. It also carries an undisclosed tokenizer data chain.
3. SNAC, DAC, WavTokenizer: representation changes (multi-rate, high frame rate, single codebook). Flow-model retargeting, new loss geometry and new runtime kernels. Not drop-in. The stack doc's statement that DAC and SNAC "do not match Mimi's 32-dimensional, 12.5fps continuous latent interface" holds.

## 4. Verdict and recommended path

Verdict: legally unclear at the margins, cheap to mitigate.

- It is clear that CC-BY 4.0 imposes attribution and nothing else on the codec weights (no NC, no SA, no research-only, no outputs clause).
- It is unclear (untested) whether a from-scratch decoder trained against Mimi encoder latents is Adapted Material, and whether weights count as copyrightable at all.
- It is unclear whether Kyutai's upstream data chain affects the grant.
- It is unclear what Gradium's Apache label on the `mimi.*` tensors rests on.

Recommended path, option (d), a hybrid:

1. Reclassify Mimi in the register from `research-only` to a mixed-license dependency row: CC-BY 4.0, attribution required, written justification attached (no permissive 32-d 12.5 Hz continuous codec exists; this audit is the alternatives exploration the directive asks for). This is a user decision, so the register row records the audit result and keeps the old status until the user ratifies.
2. Unblock M2 flow-model training. Training on latents produced by the frozen pocket-tts VAE encoder attaches no attribution duty under the license text. Record Kyutai in the NOTICE of any model trained this way anyway, per the register's conservative position. Do not initialize anything from Mimi or Phonon tensors.
3. For the shipped decoder, train a small decoder from scratch (random init, not initialized from Mimi or Phonon tensors) on registered clean audio, with inputs from the frozen encoder and real audio as targets. Real audio targets keep the Mimi decoder out of the recipe entirely; distilling from Mimi decoder outputs is cheaper but reopens the black-box-distillation question from section 1.4. The shipped artifact then contains no Kyutai tensors. The stack doc already calls for a smaller decoder to hit the size and browser budget, so the legal mitigation costs little extra work.
4. Fallback if the small decoder fails its quality gate: ship the Mimi decoder with CC-BY notice (option a), as an explicit mixed-license release with the written justification.
5. Only move to a replacement codec (option b) or a full scratch VAE (option c) if one of the verdict-changing items below fires. A full scratch VAE on registered clean data is the only route with a verifiable chain, but it also needs a WavLM-style teacher and about the same data volume Kyutai used, which is far beyond the project's budget today.

Gate for step 3, to be run through the harness only (hard rule 1): round-trip WER and speaker similarity of the small decoder against the Mimi decoder on the registered eval suites, using the compiled artifact, not the source-run path.

### What would change the verdict

- Written statement from Kyutai or Gradium that the Phonon 31m Apache label covers the `mimi.*` tensors and that Gradium may relicense them. That would make Phonon's decoder usable directly. A bitwise or fine-tune-lineage comparison of the Phonon `mimi.decoder` tensors against `kyutai/pocket-tts` would also be informative and needs gated access.
- Counsel advice that CC-BY attaches more than a notice to a decoder trained against codec latents, or any court or regulatory ruling that treats trained weights as derivative works of training data.
- Disclosure showing the Mimi or VAE training data included material whose rightsholders object, in which case every Mimi-derived path weakens and only a scratch codec on clean data remains.
- The from-scratch small decoder failing the quality gate, which pushes toward fallback (a).
- Alibaba disclosing the Qwen tokenizer's training data and a reproduced benchmark showing parity at a small decoder size, which would make option (b) viable.
- Kyutai confirming that the VAE and Mimi weights may be redistributed inside Apache-2.0 bundles.

## 5. Strongest evidence against this recommendation

- The legal work being avoided is small. CC-BY with no ShareAlike costs a notice file, and the project directive already tolerates CC-BY data. Option (a), ship the Mimi decoder with attribution, is likely sufficient and has no engineering risk. The hybrid spends engineering effort to avoid an obligation the policy already accepts for data. The case for the hybrid rests on the "explore alternatives first" wording of the directive and the fact that a smaller decoder is needed anyway, not on a legal necessity.
- The hybrid does not remove the dependency that matters most. The flow model is trained in Mimi's latent space, so the latent geometry stays Kyutai-defined and the model cannot work with any other codec. If the output-as-derivative theory ever prevails, or if Kyutai's own upstream data chain is challenged, the hybrid shares the exposure with option (a) for the flow model. Only a scratch VAE on registered data avoids that, at a cost the project cannot currently pay.
- Training a decoder from scratch to Mimi quality at small size is unproven here. Gradium reports smaller decoders for its small Phonon models, but privately, and with an encoder this project cannot get outside the gated repo.
- The primary-source base is thin on case law and on the real upstream data chain. Several dataset licenses cited as risks (TED-LIUM, SPGISpeech, Emilia, MUSDB, Jamendo) were not read in this audit.

## 6. Artifacts examined

All have rows in `docs/provenance-register.md` (added with this audit). Revisions seen: `kyutai/mimi` `89091b3e466eb6a9d11e537bf26b144f194978f7`, `kyutai/pocket-tts` `64d365c78d353ddeadadf12dd2a2baaeeb7ae602`, `gradium/phonon-31m-en` head `0a1604157a6c659480e779361a61f809451d0d49`, `Qwen/Qwen3-TTS-Tokenizer-12Hz` `7dd38ad4e9bad454aae9cd937d0cd577604fe229`, `hubertsiuzdak/snac_24khz` `d73ad176a1...`. Nothing was downloaded beyond README text, config files, API metadata and one safetensors header (about 21 KB). No weights were fetched and no model was run.

Not examined: `kyutai/tts-voices` per-voice licenses, the gated pocket-tts README, the NeuCodec card, the license texts of NVIDIA Open Model License and Stability's license, and the licenses of the corpora named in section 1.5.
