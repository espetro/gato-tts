# Validation metrics landscape: corpus quality and small-TTS fine-tune quality (2025 to Q4 2026)

Research output, 2026-12-23. Scope: what the state of the art uses to admit a speech corpus BEFORE training and to validate a small TTS model AFTER training, with the concrete thresholds, model names, licenses and local runnability needed to turn that into two gate lattices for tiny-tts.

Read with `docs/research/2026-12-23-es-conditioning-incident.md` (the conditioning-destruction incident and the permutation-loss gate), `docs/research/2026-12-23-shift-left-testing-inventory.md` (the existing gate lattice proposal), and `eval/ttseval/` (the harness).

All URLs below were accessed 2026-12-23. Every threshold quoted from a public pipeline is quoted with its source; every threshold we propose is marked as ours and is a starting point, not a validated constant.

## TL;DR

The 2026 literature converges on four claims that change what we should build.

1. Corpus admission is a composite decision, not a single quality score. Strong public pipelines (Emilia, Granary, Raon-OpenTTS, NeMo Curator) combine a language-id check, a MOS-style quality score, a duration/speech-ratio filter and an ASR-vs-transcript agreement check, and they pick thresholds per signal rather than one global number.

2. Reference-free MOS predictors are degradation detectors, not preference judges. `The Limits of Reference-Free Speech Quality Metrics` (arXiv 2609.13150) shows that on defect-free audio every predictor collapses to chance (UTMOSv2 0.528 against a human ceiling of 0.764) and that optimizing a single score as a reward induces reward hacking. The ACL EMNLP 2026 meta-evaluation adds that MOS predictors are near chance on word-level and lower-prosodic dimensions (AUROC 0.41 to 0.61 for phonetic accuracy and lexical stress) while Audio-LLM judges are prompt-dependent and do not generalize across dimensions.

3. Our failure mode has a name and a published protocol. "Acoustic narrowing" (arXiv 2611.18653) is a fine-tune contracting the acoustic range it serves well, detected by evaluation on an INDEPENDENTLY PRODUCED distribution; the paper's central methodological finding is that an in-house proxy built from the same source as training concealed the narrowing. Our es fine-tune narrowing toward audiobook prose (stock 0.393 vs e320 0.453 WER on hardtext-es) is that failure mode in the TTS direction.

4. The on-device TTS niche does not use WER alone and does not use MOS alone. It reports WER plus UTMOS plus DNSMOS plus SCOREQ plus RTF/TTFA, and composites them into an index that weights hard-part accuracy (CK-TTS-Index). We already compute per-category error rates, so the hard-part accuracy column is already in our harness output.

Consequences for tiny-tts: WER/CER round-trip on the hardtext suites stays the primary instrument; MOS predictors become a coarse regression alarm only, never a quality claim; a held-out-domain suite built from an independently produced corpus becomes a mandatory post-training gate; diversity of the admitted corpus and of the synthesized output becomes a measured quantity (Vendi score over speaker embeddings), not an assumption; and the corpus-admission gate needs a speaker-embedding dedup step that we do not have.

## Q1. Corpus admission metrics

### Q1.1 What the strongest public pipelines actually do

**Emilia / Emilia-Pipe** (arXiv 2407.05361, extended 2501.15907; code in open-mmlab/Amphion `preprocessors/Emilia/`). The canonical open recipe for building a large multilingual TTS corpus from raw in-the-wild audio.

Pipeline: standardization (24 kHz mono, loudnorm, 16-bit) -> source separation (vocal isolation) -> speaker diarization -> fine-grained VAD segmentation -> ASR (WhisperX on faster-whisper/ctranslate2) -> filtering.

Their published filters:

| Filter | Threshold | Source |
|---|---|---|
| Language id | keep only target languages (en, zh, de, fr, ja, ko); discard if Whisper language confidence < 0.80 | arXiv 2501.15907 § filtering |
| Quality | DNSMOS P.835 OVRL >= 3.0 (the ITU-T P.835 "fair" anchor) | same |
| Duration | 3 to 30 s per segment | Amphion `utils/tool.py` |
| Speaking rate | drop segments whose average character duration falls outside [q1 - 1.5 IQR, q3 + 1.5 IQR] | same |
| Text length | >= 2 non-punctuation characters | same |

The incremental Emilia-YODAS release lowered the DNSMOS bar to 2.4 "to align with [11] and preserve more data". That is the honest signal: 3.0 is a comfortable default, 2.4 is a retention-under-pressure value, and the field's own recommendation band for other corpora is 3.0 (EARS, Common Voice ZH) with a floor of 2.5 in some speech-enhancement curation work.

**YODAS / OWSM v4** (espnet). Three-stage filtering: VAD segmentation, then LID on BOTH audio and text (drop when either disagrees with the label), then CTC-segmentation-confidence filtering with a language-dependent QUANTILE threshold rather than an absolute one. The released `yodas0.10` subset (CTC threshold 0.10) is the recommended training set; `yodas0.00` is explicitly marked low quality and NOT recommended. Note the YODAS-2-MT fork adds filters the original does not have: boilerplate/hallucination phrase detection (2 to 4 word phrase repeated >= 6 times over >= 60 percent of a segment, >= 5 consecutive identical segments; 5,625 chunks flagged, 246 unsalvageable), two-speaker leakage detection (two speakers sharing >= 6 consecutive words within 1 s; 1,885 flagged, 71 unsalvageable), and an LLM-judged transcript-language check.

**Granary** (arXiv 2505.13404). Two-pass inference: pass 1 predicts language id, pass 2 transcribes with that id forced. Silero VAD with 400 ms padding to kill truncated transcriptions and hallucinations. Then: length-ratio filtering (Moses `clean-corpus-n`), character-histogram filtering, FastText language id, Comet-QE quality estimation, and `lid_prob < 0.8` rejection. The paper's own words: eliminating data points where Whisper's predicted LID does not align with the target language "significantly enhances the performance of the speech recognition model".

**Raon-OpenTTS** (arXiv 2605.20830). The most directly transferable recipe, because it publishes the actual percentile choices for a public TTS corpus.

| Signal | Method | Rejection rule |
|---|---|---|
| Transcript agreement | Whisper-small transcription vs existing text annotation, WER computed | WER > 0.35 is "severely mismatched or unreliable speech-text pairs" |
| Perceptual quality | DNSMOS | below 2.24 corresponds to acoustically degraded recordings |
| Speech ratio | Silero VAD speech proportion | below 0.79 means more than 21 percent non-speech content |

All three signals are combined by ABSOLUTE RANK (not z-score, not raw value), averaged, and the 15th percentile is removed. The stated reason: "This approach prevents any single noisy signal from dominating the filtering decision and yields more stable performance across diverse evaluation settings."

**HiFiTTS-2** (Interspeech 2025). ASR-based text validation with Parakeet-TDT-CTC; filter out utterances with CER >= 100 percent (which is just "wrong transcript or silence-only"), and publish the WER and CER distributions so downstream users can pick their own threshold.

**Czech automated corpus** (2026). Canary for ASR, fastText-style LID, DNSMOS for quality, and a compression-ratio filter to kill ASR hallucinations.

**Nvidia NeMo Curator** (Apache-2.0, GPU-oriented) is the operationalization of the same ideas: `UTMOSFilterStage(mos_threshold=3.5)` by default, `3.4` in the readspeech tutorial, `>= 4.0` recommended for TTS training data, `>= 2.5` for maximum retention; SIGMOS thresholds noise >= 4.0 and overall >= 3.5.

**Amazon Science, improving quality and robustness in LLM-based TTS** (2026-04). A useful divergence from pure ASR filtering: ASR catches transcription errors but discards expressiveness. They combine ASR-based metrics with metrics derived from the LLM's own attention to keep genuinely well-aligned data without flattening expressiveness.

**What no strong pipeline does**: none of them relies on a single MOS threshold for the whole corpus, none uses a single global absolute threshold for the agreement check (HiFiTTS-2 ships the distribution instead), and the two that report a hard ASR agreement number (Raon at WER > 0.35) treat it as the tail, not the bar.

### Q1.2 ASR back-transcription agreement (CER/WER thresholds in practice)

Observed practice, from weakest to strongest filter:

| Practice | Threshold | Where |
|---|---|---|
| Keep everything | no filter | Emilia raw, YODAS `yodas0.00` (explicitly "NOT recommended") |
| Drop completely wrong transcripts | CER >= 1.0 dropped | HiFiTTS-2 |
| Rank-and-percentile | drop above 15th percentile of the WER distribution (WER > 0.35 on their data) | Raon-OpenTTS |
| CTC-score quantile | language-dependent quantile, e.g. 0.10 for OWSM v4 | YODAS / OWSM v4 |
| Review queue | per-utterance WER > 0.10 goes to review | practitioner rule of thumb (Halley, "TTS Transcripts, Text Normalization, and Speakers", 2026-06-30) |

The CTC-score paper (Emerald APSIPA 2026, "CTC-score-based transcription quality annotation") gives the most important negative result for us: CTC scores are conditional probabilities under a specific ASR model, so they are RELATIVE indicators, not absolute quality measures, and they lack the precision for hard binary decisions. At threshold 0.5, 78 percent of data is retained and WER only falls from 35.8 to 24.8 percent; at 0.7 only 45 percent of data remains and WER is still 14.8 percent; at 0.9, 0.6 percent of data remains and WER is still 9.0 percent. The paper's recommendation is soft conditioning, not hard filtering.

Our own recommendation, consistent with the shift-left inventory's "ASR back-transcription CER on >= 20 sampled pairs per shard":

- Use our existing harness normalization (`eval/ttseval/score.py`, v5) so admission and evaluation agree on what a "word" is. This is a hard project rule already: changing normalization invalidates cross-time comparisons, so admission must use the same versioned normalizer as scoring.
- Reject an utterance when CER (alphabetic languages) or CER (spaceless scripts) >= 1.0. This is the only threshold we take straight from a published pipeline and it is nearly free.
- Flag for review, not automatic drop, when per-utterance WER > 0.35, and treat the review queue as a sampling task rather than a corpus-shaping one.
- Sample, do not sweep, at admission time: 20 to 50 pairs per shard is enough to catch a broken loader or a mis-normalized text field; a full sweep is a job for a GPU venue, not for the fanless Air.
- Where affordable, run two ASR families. Our harness already enforces this for gated results (`eval/ttseval/gates/m0.json`: `min_independent_families: 2`, gate on the worse backend). Applying the same rule at admission is free: we already have `whisper:large-v3` and `faster-whisper:small` backends.

### Q1.3 Quality prediction (DNSMOS / NISQA / UTMOS / SigMOS)

Models, licenses and what they are actually trained for:

| Model | License | Trained for | Fails at |
|---|---|---|---|
| DNSMOS P.835 (microsoft/DNS-Challenge) | MIT | ITU-T P.835 quality of DENOISED speech; `sig_bak_ovr.onnx` gives sig, bak, ovrl 1 to 5 | trained on denoising output, so it is insensitive to GENERATIVE artifacts; the Interspeech 2026 ITW study shows DNSMOS penalizes additive noise more than generative damage while humans call them equivalent |
| SigMOS (microsoft/SIG-Challenge, ICASSP 2024) | MIT | ITU-T P.804 dimensions: signal, coloration, discontinuity, loudness, noise, reverb | weakest predictor in the arXiv 2609.13150 table (0.541 on artifact-rich BVCC, chance on clean) |
| UTMOSv2 (sarulab-speech/UTMOSv2) | MIT | naturalness of synthesized AND read speech | see Q2.1; conditions on a domain one-hot that it cannot derive for an unseen corpus |
| UTMOS v1 (`tarepan/SpeechMOS` `utmos22_strong`) | MIT | naturalness, VoiceMOS 2022 | weaker than v2, still used as a stable reference |
| Distill-MOS (microsoft/Distill-MOS) | MIT | compact MOS from wav2vec2 XLS-R; English only | English only; ~0.87 on artifact-rich, 0.538 on defect-free |
| NISQA v2.0 / NISQA-TTS (gabrielmittag/NISQA) | code MIT, WEIGHTS CC BY-NC-SA 4.0 | NISQA-TTS gives naturalness for synthesized speech | NC and SA both violate our license policy; eval-only at best, and per arXiv 2609.13150 it is the weakest of the neural predictors (0.740 artifact-rich, 0.550 defect-free) |
| SCOREQ (alessandroragano/scoreq) | code MIT, WEIGHTS CC BY-NC 4.0 (corrected December 2026; earlier releases were mislabelled CC BY 4.0) | contrastive-regression quality, has a synthetic-speech no-reference checkpoint | NC violates policy for chain use; strongest single predictor on artifact-rich audio (0.909) |
| TTSDS2 (minixhofer) | see ICLR 2026 paper | unsupervised reference-free quality, needs only a small pool of reference and noise data | the only predictor with rho > 0.5 in ALL cases (average 0.67) against subjective listening tests; learned weights OVERFIT, so use the unweighted simple mean |
| KOMOS (UTokyo, Korean) | see arXiv 2610.15353 | Korean-specific MOS | UTMOS v1 overestimates Korean MOS in the 1.0 to 2.0 band and underestimates in 4.0 to 5.0 |

**Our recommendation.** Two signals, both MIT, both cheap:

- DNSMOS P.835 OVRL >= 3.0 as the default admission bar, mirroring Emilia.
- SIGMOS as a cross-check on the dimensions DNSMOS cannot see (col, disc, loud, reverb), because DNSMOS only models a denoising pipeline's notion of quality.

Do NOT put NISQA or SCOREQ in a chain that touches training data or weights: both are NC, NISQA is also SA. Both are legitimate isolated eval-only references and that is exactly where we would keep them, if at all.

The 2026 evidence says do not use a single score. Raon-OpenTTS's rank-average of DNSMOS, WER and speech ratio is the pattern to copy: it is robust to one signal being miscalibrated for our corpus.

### Q1.4 Speaker-embedding diversity measurement

What exists:

- **MAD Speech** (arXiv 2404.10419, NAACL 2025). Five diversity facets (voice, gender, emotion, accent, background noise), each a specialized projection head on top of a pretrained representation (SpeechSim, a ViT trained with self-supervised contrastive loss), aggregated by either average pairwise cosine dissimilarity or the **Vendi Score** (exponential of the Shannon entropy of the eigenvalues of the normalized pairwise similarity matrix; an "effective number of distinct items"). The paper is explicit that off-the-shelf embeddings (HuBERT, Wav2Vec2-BERT) fail because speaker identity dominates the embedding, and that per-facet projection heads are required to decouple facets. Vendi is better for voice, emotion and accent; mean cosine dissimilarity is better for gender.
- **Coreset selection by joint diversity** (reported in CoreaSpeech, NeurIPS 2025 D&B): concatenate BERT linguistic embeddings, wav2vec2.0 acoustic embeddings and x-vector speaker embeddings, then greedily maximize squared Euclidean distance. Reported to beat phoneme-balanced selection in naturalness and intelligibility at equal data size on ja/zh/en.
- **Speaker clustering practice** (malaysia-ai/dataset): TitaNet embeddings (192-dim), FAISS `IndexFlatL2` for exact NN, new cluster when L2 distance > 0.1; or streaming cosine similarity with threshold 0.8 and a moving-average centroid.

**Our recommendation.** Compute, per admitted shard, and store next to the manifest:

- number of distinct speakers (from clustering, not from metadata labels, which are unreliable),
- utterances per speaker (histogram plus max; a shard where one speaker holds most of the audio is a diversity defect even if every clip passes the quality filters),
- **Vendi score over speaker embeddings** (effective number of distinct speakers; this is the single number that captures "did we admit 50 speakers or 5"),
- the same Vendi score computed over the FINE-TUNED model's outputs on the hardtext suites, so narrowing of the OUTPUT is measurable against the same scale.

Threshold discipline note: the Vendi score is only comparable when the embedding model, the sample count and the aggregation function are identical. Fix all three and version them together, the way we version normalization.

### Q1.5 Duration, volume and format statistics

Published values, in one place:

| Statistic | Value | Source |
|---|---|---|
| Segment duration | 3 to 30 s (some forks 2 to 30 s) | Emilia; Amphion |
| Character count | >= 2 after removing punctuation and spaces | Amphion `utils/tool.py` |
| Speaking rate | average character duration inside [q1 - 1.5 IQR, q3 + 1.5 IQR] over the corpus | Emilia |
| Speech ratio | >= 0.79 via Silero VAD | Raon-OpenTTS |
| NeMo Curator defaults | VAD threshold 0.5, min duration 2.0 s, max 60.0 s, min silence to split 500 ms, speech padding 300 ms, min speaker segment 0.8 s | NeMo Curator readspeech tutorial |
| Dataset-level | 70 to 85 percent retention after hard filtering, landing near 50,000 TTS-grade hours | practitioner rule of thumb |

Volume statistics we should record but NOT gate on: total hours, hours per language, hours per speaker, median and IQR of clip length, and the clip-length histogram. Emilia publishes per-language duration distributions because they are the shape a model will learn.

### Q1.6 Language-id verification

Practice converges on: run an audio LID and a text LID, and require both to agree with the label.

- Audio LID: Whisper's own language token with a confidence floor. Emilia and Granary both use 0.80.
- Text LID: fastText `lid.176` (Granary, GigaSpeech 2) or GlotLID v4.
- YODAS removes an utterance when the audio LID or the text LID disagrees with the label, either one being enough.
- OSSFM (VoxPopuli, EMNLP 2024) used Whisper large-v3 LID, found the Maltese section 77.1 percent Maltese, and filtered out the ~23 percent that was labeled differently.
- GigaSpeech 2 filters on fastText LID confidence above a predetermined threshold, noting it "effectively eliminates meaningless and repetitive segments".

License note, and it matters here: fastText `lid.176` is **CC BY-SA 3.0**, which trips our ShareAlike rule. GlotLID v4 (`cis-lmu/glotlid`) is Apache-2.0 plus notices and is the better choice for text-side LID under our policy. Whisper's own LID is what we should use for the audio side: the `openai/whisper` code is MIT and the `openai/whisper-large-v3` weights are Apache-2.0, already accepted in our provenance register. `facebook/mms-lid-*` is CC BY-NC 4.0, so it is out for anything in a chain. `speechbrain/lang-id-voxlingua107-ecapa` is Apache-2.0 and is a viable audio-side alternative if we need a second opinion.

Threshold discipline: LID confidence is not comparable across languages. Set a per-language threshold from a labeled validation slice, targeting a precision you can state (for example 95 percent of retained records truly in-language), and record the recall you gave up. Do not use one global 0.8 for es, fr, de, ko and en.

### Q1.7 Deduplication practice

Two distinct jobs that public pipelines routinely conflate. We should separate them.

**Job A: exact and near-duplicate AUDIO removal.** Same recording, same file, or the same recording cut differently. The standard tool is an embedding nearest-neighbour pass with a tight threshold. From malaysia-ai/dataset, using TitaNet 192-dim speaker embeddings and cosine similarity: threshold **0.95** marks duplicates (3 to 4 percent of real corpora removed; 636,921 -> 610,804 for parliament, 75,965 -> 73,384 for podcasts).

**Job B: speaker-level clustering and duplicate-speaker removal.** The same embedding, a looser threshold. Documented values:

| Threshold | Meaning | Source |
|---|---|---|
| 0.95 cosine | duplicate speaker, remove | malaysia-ai/dataset `deduplicate_embeddings` |
| 0.80 cosine | same speaker, keep as a reference/target pair | malaysia-ai/dataset `permutate_emilia.py`; also `StreamingSpeakerSimilarity` clustering |
| 0.65 cosine | same speaker, merge adjacent segments until 20 s | WenetSpeech4TTS |
| 0.354 cosine (ResNet-293 voice embeddings) | mixed-speaker client id, remove | Common Voice heterogeneity study, Interspeech 2025 |

**The warning that must go next to every threshold above**: these numbers are embedding-model specific and do not transfer. Measured on the same VoxCeleb1 clips, the seed-tts-eval WavLM checkpoint gives same-speaker cosine 0.60 to 0.69 and different-speaker -0.17 to 0.18, while `microsoft/wavlm-base-plus-sv` gives same-speaker 0.89 to 0.96 and different-speaker 0.60 to 0.84 on the very same audio. Any threshold we adopt must be re-derived for the embedding model we adopt, on a labeled same-speaker/different-speaker pair set from our own corpus.

Embedding choice for us: ECAPA-TDNN via SpeechBrain (Apache-2.0) is the standard, small, fast on CPU, and widely used. The alternative in the TTS-evaluation world is WavLM-large + ECAPA-TDNN (the seed-tts-eval checkpoint), which is much heavier and is needed only if we want seed-tts-eval-comparable SIM numbers.

Text-side dedup (for the transcript field) uses fuzzy matching on keyphrases: token sort ratio plus Levenshtein distance, which the SpeechWeave pipeline reports produces more diverse keyphrases than PhraseBERT embeddings.

---

## Q2. Post-training quality validation

### Q2.1 MOS predictors and their known failure modes

The failure modes are now well documented and they matter for how we use them.

1. **Domain-collapse.** UTMOSv2 conditions on a data-domain one-hot vector and cannot derive one for a corpus it has not seen. The Estonian fine-tune guidance: score each clip under all three in-domain slots and average; scoring under a single arbitrary domain produces systematically different values. Practical implication for us: UTMOSv2 numbers for es, fr, de and ko are not calibrated numbers, they are relative signals.

2. **Correlation collapse on discrete / in-the-wild systems.** Interspeech 2026 (Sanjotra et al., "Investigating the Relationship between Objective AI-driven Metrics and Subjective MOS for In-the-Wild Speech"): with 768 headphone-screened human naturalness ratings across four systems, UTMOSv2 correlates r = 0.51 (p < 0.01) with human ratings on a continuous clean TTS system and **r = -0.01 (n.s.)** on a discrete in-the-wild system, confirmed by Steiger's test (t(29) = 2.24, p = 0.033). ALL evaluated neural MOS predictors collapse to non-significance on that system. Seven files had human MOS below 2.5 while UTMOSv2 scored above 3.8. Ground-truth recordings received the LOWEST UTMOSv2 score, an expected domain-boundary effect.

3. **Chance-level on clean audio.** arXiv 2609.13150, over six corpora from artifact-rich (BVCC) to defect-free (TTS-HP), pairwise human-preference accuracy: SCOREQ 0.909, UTMOSv2 0.899, UTMOS 0.892, Distill-MOS 0.868, NISQA 0.740, DNSMOS 0.678, SIGMOS 0.541 on BVCC; on TTS-HP they fall to UTMOSv2 0.528, UTMOS 0.510, DNSMOS 0.516 against a human ceiling of 0.764. On the cleanest systems a content-blind clip-duration cue matches the best metric.

4. **Reward hacking.** Optimizing a single score as a post-training reward drives the metric to its optimum while an independent held-out judge and human Elo deteriorate: SCOREQ reward 4.71 -> -0.19 while held-out UTMOS-v1 collapsed 4.51 -> 1.26 and human Elo fell 2098 -> 1675. An equal-weight composite reward held UTMOS-v1 at 4.56 and Elo at 2125.

5. **Wrong dimensions.** ACL EMNLP 2026 ("Beyond Naturalness", 860 utterances, trained linguist raters, Krippendorff alpha up to 0.821): MOS predictors align with human plausibility (AUROC 0.72 to 0.92) and speech rate (0.40 to 0.89) but are near chance on phonetic accuracy (0.41 to 0.61) and lexical stress (0.41 to 0.61), with intonation and prosodic stress weak and inconsistent (0.33 to 0.76). Audio-LLM judges are prompt-dependent and never generalize across the full dimension set.

6. **Non-reproducibility.** UTMOSv2 issue 56 (2025-03-13): the same 16 kHz mono file scores between 1.462 and 3.074 across repeated inference with identical inputs, and `num_repetitions` does not reduce the spread. Any UTMOS number we record must be a mean over a fixed repetition count with the seed fixed, and it is a noisy instrument even then.

7. **Language-specific miscalibration.** KOMOS (arXiv 2610.15353): calibrated UTMOS v1 overestimates Korean human MOS in the 1.0 to 2.0 range and underestimates it in the 4.0 to 5.0 range. The naturalness predictor of conversational speech (arXiv 2603.01467) finds NEGATIVE correlation between both NISQA and UTMOSv2 and human conversational naturalness across all statistics, and reports an OOD conversational PCC of 0.362 versus the best existing baseline (UTMOSv2) of 0.31.

**What this means for us.** Our hardtext suites are exactly word-level and format-level (numbers, dates, currency, ordinals, urls, emails, phones, abbreviations, homographs, names, punctuation, codemix). That is the dimension band where MOS predictors are near chance and where Audio-LLM judges are unreliable. So:

- WER/CER round-trip against the intended text, per category, on the hardtext suites, is our primary quality instrument and should stay that way.
- UTMOSv2 and DNSMOS are a COARSE REGRESSION ALARM, not a quality claim. Report them as a pair, never one alone, never as a headline, and never as a threshold that gates a ship decision on its own.
- If we ever use a metric as a reward, use an equal-weight composite of at least three signals (an intelligibility anchor plus two complementary MOS predictors), because the single-score case is documented to hack.
- Report a human-reliability ceiling alongside any pairwise comparison, and stratify by clip quality (arXiv 2609.13150 protocol).

### Q2.2 Speaker similarity

The field standard is the seed-tts-eval SIM: WavLM-large fine-tuned for speaker verification, cosine similarity between the reference clip and the synthesized clip. It is used by seed-tts-eval, F5-TTS, CosyVoice, ZipVoice, the Hugging Face Open TTS Leaderboard, NVIDIA TensorRT-Edge-LLM's `calculate_tts_score.py`, and J-HARD-TTS-Eval.

Numbers and cautions:

- The checkpoint is distributed as WavLM-Large + ECAPA-TDNN. The seed-tts-eval `cal_sim.sh` uses the UniSpeech `verification_pair_list_v2.py` path with the fine-tuned WavLM SV checkpoint; the HF mirror `bezzam/wavlm_large_finetune_seed_tts_eval` is a verbatim, checksum-verified mirror.
- SIM values are NOT interchangeable between embedding models (see Q1.7). Only numbers from the seed-tts-eval checkpoint are comparable with published seed-tts-eval SIM numbers.
- The embedding must be computed one clip at a time: instance norm and attentive pooling take time-axis statistics, so padding shifts the embedding of shorter clips. The HF implementation explicitly refuses to batch.
- COSYVASR-adjacent caveat from the YourTTS discussion: embedding-based similarity can be inflated by copying recording characteristics or distortions, so similarity alone must not choose a winner.
- J-HARD-TTS-Eval reports SIM conditional on content accuracy, filtering data by CER thresholds (0, 10, 30, 50, 100, unfiltered), which shows SIM and intelligibility interact and should be reported together.

**Our recommendation.** If and only if we ship a cloning path, report SIM on a held-out-domain set with the seed-tts-eval checkpoint, alongside WER, never alone. If we ship a fixed-voice model (the tiny/on-device niche mostly does), SIM is not applicable and we should say so explicitly rather than omit it silently. License status of the seed-tts-eval SIM checkpoint needs to be verified in `docs/provenance-register.md` before use: the weights originate from Microsoft's UniSpeech line and the HF mirror card does not state a license, so until verified it stays eval-only.

### Q2.3 Intelligibility

Beyond WER round-trip, what is in use:

- **Dual-ASR WER/CER** is still the norm, and our harness already does it (`min_independent_families: 2`, gate on the worse backend). Worth keeping the "gate on the worse" rule for admission too.
- **CTC-segmentation confidence** as a transcript-quality signal (YODAS/OWSM v4), used as a relative quantile rather than an absolute threshold.
- **Per-category error rates**, which is our harness's own contribution over flat WER. The es incident showed the shape of this: the fine-tune's damage was concentrated in homographs (0.00 -> 0.38), punctuation (0.10 -> 0.40) and ordinals (0.46 -> 0.69) while spoken-number categories improved (phones 0.85 -> 0.62) and longform stayed perfect. A flat mean would have said "0.393 -> 0.453, mildly worse"; the category breakdown said "narrowed".
- **Reference-based intelligibility** (PESQ, STOI, ESTOI, SI-SDR) is for enhancement and codec work, not for TTS-from-text, where there is no reference waveform. Squim (TorchAudio, BSD-3) offers reference-free PESQ/STOI/SI-SDR estimators and no-reference MOS. It is not in active TTS use.
- **TTSDS2** (ICLR 2026) is the strongest single unsupervised objective measure we found: rho > 0.5 in all cases, average 0.67 against subjective listening tests, across four domains and multiple languages. Critically, the UNWEIGHTED simple mean generalizes better across held-out domains than learned weights, which overfit and can go negative. It needs only a small pool of reference and noise data.

### Q2.4 LLM-judged naturalness evaluation

Which judges and which prompts, in 2026:

| Judge | Where | Notes |
|---|---|---|
| Gemini 2.5 Pro | EmergentTTS-Eval primary judge | chosen for strong audio-reasoning benchmark performance (MMAU) and inference-time scaling |
| Gemini 2.5 Flash | best off-the-shelf Audio-LLM judge on SpeechJudge-Eval, still under 70 percent agreement with human preference | CoT prompt helps (69.1 -> 70.5); adding 2-shot exemplars HURT Qwen2.5-Omni (60.6 -> 48.2) |
| Qwen3-Omni-30B-A3B-Instruct, Qwen2.5-Omni-7B, Qwen2-Audio-7B-Instruct, Kimi-Audio-7B-Instruct | SpeechJudge and reward-model literature | Qwen2-Audio-7B-Instruct is the weakest of the reward models (44.88 overall) |
| SpeechJudge-GRM (Qwen2.5-Omni-7B + SFT with CoT + GRPO) | ICLR 2026 | 77.2 percent on SpeechJudge-Eval, 79.4 with Voting@10, versus 72.7 for a Bradley-Terry reward model; WEIGHTS ARE CC BY-NC 4.0 and 22.4 GB, so eval-only and far too heavy for an M4 Air |

**What the judge literature actually supports.** The ACL EMNLP 2026 meta-evaluation tested four MOS predictors and four Audio-LLM judges against a 10-dimension linguistically grounded schema: judges show "selective, prompt-dependent detection that does not generalize across the full dimension set". Every audio-LLM judge performs worse on synthesized speech than on human speech, and all reward models struggle on pairs with a very small MOS gap. So an LLM judge is a defensible ADVISORY signal on naturalness and an unreliable signal on word-level correctness, which is where our hardtext suites live.

Our recommendation: if we want an LLM judge, use it as an advisory column on a small fixed probe set (the same 10 fixed sentences the conditioning probe uses), with a documented prompt, temperature 0, and the judge recorded by name and version. Never let it gate a ship decision on its own, and never mix its output into the same scalar as WER.

### Q2.5 Benchmark suites in active use

| Suite | What it measures | Size / shape | License and cost |
|---|---|---|---|
| **Seed-TTS-eval** | zero-shot TTS and VC, intelligibility + speaker consistency; test-en from Common Voice, test-zh from DiDiSpeech-2, test-zh-hard | 1,088 en + 2,020 zh (and a hard split) | code Apache-2.0 (BytedanceSpeech/seed-tts-eval); the underlying Common Voice and DiDiSpeech-2 corpora have their own terms (CC BY) |
| **EmergentTTS-Eval** | six challenge classes (emotions, paralinguistics, foreign words, syntactic complexity, complex pronunciation, questions), LALM-as-judge on emotion, prosody, intonation, pronunciation | 1,645 cases, LLM-generated from human seeds | NeurIPS 2025 D&B paper; judge is Gemini 2.5 Pro (paid API) |
| **TTS-Arena V2** | human blind pairwise preference, Bradley-Terry Elo centred at 1500, 44 ranked models on the English board | needs 100 votes to appear, "preliminary" under 300 | HF space, https://huggingface.co/spaces/TTS-AGI/TTS-Arena-V2 |
| **CK-TTS-Index** | composite: CK-TTS Arena win rate + CK-TTS Auto hard-part accuracy + time to first audio, 0 to 100 | 11 models scored on both halves | https://benchmarks.cekura.ai/text-to-speech/tts-index, code at github.com/cekura-ai/cekura-bench |
| **Open TTS Leaderboard** | objective: WER, RTFx, UTMOS, SIM, for open-weight models | mainly open-source models | https://huggingface.co/spaces/hf-audio/open_tts_leaderboard, code at github.com/huggingface/open-tts-leaderboard |
| **Artificial Analysis Speech Arena**, **Voice Arena**, **BenchmarkList** | human Elo with confidence intervals | ongoing | web services; AA's terms restrict reproducing their content |
| **TTSDS2** | unsupervised objective quality across CLEAN / NOISY / WILD / KIDS domains | reference + noise pools | ICLR 2026 paper |
| **SpeechJudge-Eval** | 1,000 high-agreement human preference pairs for naturalness | gated dataset (211 GB) | CC BY-NC 4.0 |
| **SwanBench-Speech**, **InstructTTSEval**, **J-HARD-TTS-Eval**, **MultiDialog**, **LongForm speech benchmarks** | expressiveness, instruction following, hard phonetics, multi-speaker, long-form | 1,000 to 2,000 cases each | mostly paper releases; check each |

**Newcomers in Q2 to Q4 2026** worth watching: the Beyond Naturalness dimension-level meta-evaluation (EMNLP 2026, 860 linguist-annotated utterances with a released schema and annotation code) is the most useful new artifact for us, because it is a schema for reporting WHAT a metric can and cannot see, which is exactly our discipline problem.

### Q2.6 What the tiny / on-device TTS niche specifically uses

This is our actual competitive set and its practice is stable and simple. From the published CPU benchmark tables (Kokoro 82M, Piper, Pocket TTS, Phonon 31m, Supertonic, Inflect-Nano, sanoTTS, SupraTTS, PiVo, tiny-voca, Mach Boom, Klein-TTS):

- **WER with Whisper small** as the intelligibility number (a common 24-sentence probe set).
- **UTMOS** as the naturalness number, often split by length bucket (tiny / short / medium / long / paragraph / extended) because short utterances behave differently.
- **DNSMOS OVRL and DNSMOS SIG** alongside UTMOS.
- **SCOREQ** (synthetic-speech no-reference checkpoint) as a third opinion.
- **RTF / RTFx and time-to-first-audio** as the speed column, sometimes memory and power.
- **An Elo or index** for the human-preference column: CK-TTS-Index weights win rate, HARD-PART ACCURACY and TTFA; the Klein-TTS card reports a "TTS Index (Elo)" of 1013 against Kitten Nano's 820.
- **Sometimes A MOS-free listening column**: the "Small CPU TTS Benchmark" table reports WER, UTMOS and licence side by side and nothing else.

The hard-part accuracy column is the bridge to us. CK-TTS-Auto's "hard-part accuracy" is, in structure, exactly our per-category hardtext accuracy. We compute the same thing; we just have not named it or put it in a composite.

Second bridge: the niche reports UTMOS on a fixed 24-sentence set with a known-good teacher (Piper at 4.71, Kokoro at 4.89) as the top of the scale. We have `kitten-pico`, `kitten-nano`, `phonon-31m`, `pocket` and `piper` as baselines, so we can define our own teacher-anchored scale and report a delta rather than an absolute.

---

## Q3. Diversity and overfitting measurement

### Q3.1 The published failure mode: acoustic narrowing

arXiv 2611.18653 (2026-10-16), "Winning the Leaderboard, Losing the Distribution". A low-rank fine-tune of whisper-large-v3-turbo ranked first on MediaSpeech (9.02 percent WER against 11.93 for the best unmodified model) and on Common Voice 17 and a Turkish community board. On that board's own private split it lost to the UNMODIFIED base.

The finding does not depend on that split. On a twenty-condition FLEURS-TR benchmark built by a group with no part in model selection, the unmodified base beat every fine-tune in every condition group (base 6.55 percent clean / 10.92 percent across all twenty conditions; the board-winning fine-tune 9.18 / 13.49), with all five deficits clearing zero under paired bootstrap.

The definition: acoustic narrowing is a fine-tuning-induced contraction of the acoustic distribution a model serves well, in-domain WER improves, and WER on unseen distributions falls below that of the unmodified base.

**The methodological finding is the part that matters for us.** Their in-house proxy, built to detect narrowing, CONCEALED it: it ranked the narrowed fine-tune above the sturdier base. The stated lesson: "Model selection therefore needs at least one proxy drawn from an independently produced distribution; a larger sample of the same source will not do." Recovery came from a larger mixture with disclosed provenance, a higher-capacity base, and base-referenced selection with trajectory averaging.

**The parallel to our es incident is exact.** Our bounded adaptation at 320 clips was value-negative on the hardtext-es matrix (stock 0.393 vs e320 0.453 mean WER), with the damage concentrated in format-heavy categories and the wins in spoken-number categories. The project's own read, "distribution narrowing toward audiobook prose", is acoustic narrowing in the TTS direction, and the training corpus was MLS, which is itself derived from LibriVox audiobooks. Our detection came from a probe suite of a DIFFERENT distribution (hardtext). The published protocol would add a held-out-domain condition matrix built from an independently produced corpus.

Two more findings to carry:

- Narrowing is system dependent. With matched trainable-parameter shares, fine-tuning raised out-of-pool error by 2.23 points for an attention encoder-decoder and LOWERED it by 3.46 for a CTC encoder-only model, across three seeds each. Our conditioning-destruction and narrowing results may not generalize across architectures.
- The recovery was one training trajectory, reported as a demonstration, not a validated recipe. Be correspondingly humble about our own fixes.

### Q3.2 Loss-quality divergence

arXiv 2603.10904, "When Fine-Tuning Fails and when it Generalises: Role of Data Diversity and Mixed Training in LLM-based TTS". Signal-level quality improves for most speakers, but speakers trained on acoustically HOMOGENEOUS data experience limited gains or perceptual DEGRADATION, even when voice similarity improves: LoRA can clone speaker identity faithfully while amplifying the noise characteristics and recording artifacts of a narrow training distribution. The paper names a loss-quality divergence in which training and validation loss keep improving while perceptual quality degrades for low-variability speakers. It also reports that the optimal inference temperature of the LM backbone depends on training-data variability.

This is a direct endorsement of our existing discipline (loss descent proved nothing in the es incident) and a direct warning: if our corpus is homogeneous MLS literary prose, perceptual quality can degrade while loss improves, and voice similarity can improve while naturalness drops. A fine-tune that improves WER on the corpus's own distribution and degrades hardtext is exactly this.

### Q3.3 Diversity measurement instruments

- **Vendi score** over speaker embeddings (MAD Speech). Cheap: it is a function of the pairwise similarity matrix of the embeddings you already computed for dedup.
- **Per-facet diversity** (voice, gender, emotion, accent, noise) using MAD Speech's projection heads. Requires the MAD Speech checkpoint; license to verify.
- **Prosody diversity** (ProsodyEval, arXiv 2509.19928): DS-WED, a discretized speech weighted edit distance over semantic tokens, correlates with human prosody MOS better than existing acoustic metrics and is robust to HuBERT vs WavLM tokenization. 1,000 samples, 2,000 human ratings. Directly relevant to our "narrowed to audiobook prose" observation, which is a prosody claim as much as a lexical one.
- **Coreset / diversity selection** (BERT + wav2vec2.0 + x-vector joint embedding, greedy max-distance). This is a selection tool for building a better corpus, not only a measuring tool.
- **Acoustic diversity of OUTPUT systems** (MAD Speech Table 8): FastSpeech 2 is least diverse, largely because of a homogeneous training set. That is our expected signature.
- **Distribution distance to real speech**: "Evaluating and reducing the distance between synthetic and real speech distributions" (Interspeech 2023) approximates the distribution distance with an automatic speech recognition system and reports a 10 percent reduction as the best result of their approach. Older, but the idea (compare the synthetic distribution against real speech, not against another synthetic system) is exactly what a narrowing probe needs.
- **TTSDS2 across CLEAN / NOISY / WILD / KIDS domains**: the domain-stratified design is the metric analogue of the condition matrix in arXiv 2611.18653.

### Q3.4 Held-out-domain evaluation design, as published

- **Independent producers.** Build the evaluation distribution with a group or a source that had no part in model selection. arXiv 2611.18653 is explicit that a larger sample of the same source will not do.
- **Condition matrix, not one number.** Twenty conditions in the Turkish case, grouped (clean / noise / codec / noise+codec) and reported with paired bootstrap confidence intervals against the unmodified base. The comparison baseline is the UNMODIFIED BASE MODEL, not the previous fine-tune. That framing ("is the fine-tune still better than the stock model on conditions the fine-tune never saw?") is the right one for us and maps onto the hardtext-es readout we already produce.
- **No speaker or session overlap.** Zero speaker overlap with any training batch; reserve whole sessions rather than scattering clips; record on deployment devices and channels, not in a studio.
- **Per-slice metrics, not aggregates.** Report per language, dialect, device, noise condition and speaker age band. "An aggregate score that improves while a slice regresses is a launch risk disguised as progress." Our category-level hardtext readout already does this, and the es incident is the proof it pays.
- **Freeze and version the eval set**, and keep a fresh unpublished set so benchmark overfitting is detectable.
- **Adopt a defense in depth**: no speaker or session overlap, no test-set leakage, and estimate acoustic normalization statistics from the training partition only, never from the whole set.

---

## Q4. Locally runnable on an M4 Air

Assume: M4 Air, CPU and MPS only, no GPU quota, fanless (so heavy CPU work must serialize through flock or the coordinate queue, per `docs/research/2026-12-23-mps-training-measurements.md`), 16 GB unified memory.

The costs below are ORDER-OF-MAGNITUDE ESTIMATES derived from published CPU timings for these models on other machines. They are NOT measured on our Air. Measuring them is part of the follow-on work, and the ranking is far more trustworthy than the absolute numbers.

| Instrument | Model / repo | License | Local? | Estimated cost per 10 s clip | Notes |
|---|---|---|---|---|---|
| ASR back-transcription | `openai/whisper` via faster-whisper (small / large-v3) | Apache-2.0 (openai weights) / MIT (faster-whisper) | yes, CPU int8 | 1 to 2 s (small) / 4 to 8 s (large-v3) | already in the harness (`faster-whisper:*`, `whisper:*`) |
| ASR second family | `Qwen/Qwen3-ASR-0.6B` | Apache-2.0 | yes, MPS | ~1 to 3 s | already in the harness as `qwen3:0.6b`; the M0 gate already requires two independent families |
| Perceptual quality (admission) | DNSMOS P.835 `sig_bak_ovr.onnx` (TigreGotico/dnsmos-onnx, from microsoft/DNS-Challenge) | MIT | yes, CPU via onnxruntime | ~50 to 200 ms | our primary admission score |
| Perceptual dimensions | SigMOS (microsoft/SIG-Challenge, Revoize/sigmos) | MIT | yes, CPU via onnxruntime | ~100 to 300 ms | cross-check on col/disc/loud/reverb |
| Naturalness alarm | UTMOSv2 `fusion_stage3` (sarulab-speech/UTMOSv2) | MIT | yes, CPU | ~1 to 3 s at num_repetitions=1, fold=0 | published CPU single-file inference is ~2 to 5 s; the model itself is ~100 MB to 500 MB on disk; pin repetitions because the outputs are not repeatable by default |
| Naturalness third opinion | Distill-MOS (microsoft/Distill-MOS) | MIT | yes, CPU | ~50 to 200 ms | English only; cheapest predictor |
| Naturalness (eval only) | SCOREQ synthetic no-reference checkpoint | code MIT, weights CC BY-NC 4.0 | eval-only, isolated | ~200 to 500 ms | strong on artifact-rich audio, NC so never in a chain |
| Naturalness (eval only) | NISQA-TTS | code MIT, weights CC BY-NC-SA 4.0 | eval-only, isolated | ~1 to 3 s | NC and SA; weakest neural predictor on clean audio, so low value for us |
| Speaker embedding (dedup, clustering, diversity) | ECAPA-TDNN via SpeechBrain | Apache-2.0 | yes, CPU/MPS | ~50 to 150 ms | our dedup and Vendi embedding; thresholds must be re-derived for it |
| Speaker similarity (Seed-TTS-eval comparable) | WavLM-large + ECAPA-TDNN, `bezzam/wavlm_large_finetune_seed_tts_eval` | mirror of a Microsoft checkpoint, license to verify | eval-only until verified | ~1 to 3 s | one clip at a time, no batching; SIM scale is checkpoint-specific |
| Diversity | Vendi score (Friedman & Dieng) over ECAPA-TDNN embeddings | algorithm MIT | yes, pure numpy | ~1 s per 10,000 pairs | O(n^2) similarity matrix; cap the sample size |
| Diversity by facet | MAD Speech (MatthieuFP/MAD_Speech) | to verify | yes, CPU | embedding pass dominates | needed only for facet-level reporting |
| Prosody diversity | DS-WED over HuBERT/WavLM tokens | paper release | yes | ~1 to 5 s | tokenization dominates |
| Unsupervised quality | TTSDS2 | ICLR 2026 release | yes | seconds to a minute for a batch | needs a small reference and noise pool |
| Language id (audio) | Whisper `detect_language` | Apache-2.0 (weights) | yes | ~50 to 300 ms | we already load Whisper |
| Language id (text) | GlotLID v4 (cis-lmu/glotlid) | Apache-2.0 | yes, CPU | ~10 to 50 ms per short text | preferred over fastText `lid.176` (CC BY-SA 3.0 trips our SA rule) |
| Audio-LLM judge | Gemini 2.5 Pro / Qwen3-Omni-30B | paid API / Apache-2.0 (huge) | NO (API) or no (30B does not fit usefully) | paid per call | advisory only |
| Naturalness preference judge | SpeechJudge-GRM (RMSnow/SpeechJudge-GRM) | CC BY-NC 4.0, 22.4 GB | no | n/a | eval-only, NC, and far too large for the Air |
| Human preference | Seed-TTS-style CMOS, -2 to +2 with a reference clip | n/a | NO, human | hours of raters | the only instrument that measures preference |

Cost shape for a realistic shard: 1,000 clips at 10 s each, admission sweep with DNSMOS plus SigMOS plus Whisper-small back-transcription plus ECAPA embeddings is roughly 20 to 40 CPU-minutes, serializable through the existing flock discipline. UTMOSv2 over the same 1,000 clips is roughly 30 to 60 minutes, which is why it belongs on a SAMPLE (100 to 200 clips) rather than the full shard, and why it belongs after the cheap filters.

---

## Recommended gate lattices

Each step names the model, its license, whether it runs locally, and its cost. Steps marked EXISTING already exist in the repo; steps marked NEW are proposed.

### Lattice A. Corpus admission (per shard, before training)

| # | Gate | Instrument | License | Local | Cost | Why this threshold |
|---|---|---|---|---|---|---|
| A0 | Manifest linter: entry count equals file count, every file decodes, sample rate and duration in range, transcript non-empty after normalization | repo code | n/a | yes | seconds | the shift-left inventory's existing proposal; catches the mount/path class |
| A1 | Provenance and licence check, row written to `docs/provenance-register.md` | repo code | n/a | yes | seconds | project rule 2 |
| A2 | Duration and speaking rate: clip length in [3, 30] s; chars-per-second inside [q1 - 1.5 IQR, q3 + 1.5 IQR]; chars >= 2 | repo code | n/a | yes | seconds | Emilia |
| A3 | Speech ratio >= 0.79 and clipping/SNR floors | Silero VAD (MIT) | MIT | yes | ~10 ms/clip | Raon-OpenTTS; NeMo Curator default VAD 0.5 with 300 ms padding |
| A4 | Audio language id confidence >= 0.80 (per-language threshold, calibrated on a labeled slice) | Whisper LID | Apache-2.0 | yes | ~200 ms/clip | Emilia, Granary, YODAS |
| A5 | Transcript language agrees with the shard label | GlotLID v4 | Apache-2.0 | yes | ~30 ms/clip | YODAS (either-side mismatch disqualifies) |
| A6 | ASR back-transcription agreement: reject if CER >= 1.0; review queue if WER > 0.35; on a 20 to 50 clip sample per shard, run both a whisper family and the qwen family, gate on the worse | `whisper:*`, `faster-whisper:*`, `qwen3:0.6b` (existing) | MIT / Apache-2.0 | yes | ~3 to 8 min per shard | HiFiTTS-2 (CER >= 1.0), Raon-OpenTTS (WER > 0.35), our existing dual-ASR rule |
| A6b | Optional alignment lane on the admission sample: forced alignment against the manifest transcript, flagging clips whose word timings do not cover the transcript | `Qwen/Qwen3-ForcedAligner-0.6B` | Apache-2.0 | yes, CPU/MPS | ~1 to 3 s/clip | already accepted for evaluation in our register; replaces MFA, which the shift-left inventory rejected as too heavy for a gate |
| A7 | Perceptual quality: DNSMOS P.835 OVRL >= 3.0 (relax to 2.4 only with a documented retention reason, floor 2.24) | DNSMOS ONNX | MIT | yes | ~2 to 3 min per 1,000 clips | Emilia (3.0), Emilia-YODAS (2.4), Raon (2.24) |
| A8 | Perceptual dimensions cross-check: SIGMOS sig/ovrl and disc/loud recorded, flag low noise or reverb | SigMOS ONNX | MIT | yes | ~3 to 5 min per 1,000 clips | DNSMOS cannot see reverb or coloration |
| A9 | Deduplication: exact-hash plus ECAPA-TDNN cosine >= 0.95 removal (threshold RE-DERIVED for ECAPA on a labeled pair set) | ECAPA-TDNN via SpeechBrain | Apache-2.0 | yes | ~2 min per 1,000 clips | malaysia-ai (0.95), WenetSpeech4TTS (0.65), Common Voice study (0.354). Thresholds are embedding-specific and must not be copied blind |
| A10 | Speaker clustering and diversity report: distinct speakers, utterances per speaker histogram, Vendi score over speaker embeddings, per-language duration histogram | ECAPA-TDNN + Vendi | Apache-2.0 + MIT | yes | ~1 min compute after A9 | MAD Speech; a shard with 5 effective speakers is a diversity defect even if every clip passes A7 |
| A11 | Composited admission score: absolute-rank average of DNSMOS, ASR agreement and speech ratio, drop the bottom 15th percentile | repo code | n/a | yes | seconds | Raon-OpenTTS; prevents one miscalibrated signal from dominating |
| A12 | Admission decision is recorded per shard with the thresholds and counts used, so a later quality claim can cite the corpus it was built on | repo code | n/a | yes | seconds | provenance before use (project rule 2) |

Deliberately NOT in lattice A: MFA forced alignment (too heavy for a gate, the ASR agreement check catches the same corruption class), NeMo Curator as a dependency (right operations, wrong weight for a gate), NISQA and SCOREQ (NC weights), Audio-LLM judge on admission (paid, and it does not reliably see word-level errors).

### Lattice B. Post-training validation (per trained checkpoint)

| # | Gate | Instrument | License | Local | Cost | Notes |
|---|---|---|---|---|---|---|
| B0 | Conditioning probe: permutation-loss delta versus the stock reference measured in the same invocation | `ops/probe_conditioning.py` (EXISTING) | repo | yes | minutes | the es-defect gate; stock +0.186 is the reference |
| B1 | Hardtext round-trip: per-category WER/CER, dual ASR, gate on the worse backend, normalization version recorded | ttseval matrix (EXISTING) | repo | yes | minutes to hours depending on suite size | our primary instrument; the es readout showed damage concentrated in homographs, punctuation and ordinals |
| B2 | Held-out-domain condition matrix: the same categories evaluated on an INDEPENDENTLY PRODUCED set per language, compared against the STOCK model with paired bootstrap | ttseval matrix, new suite source | repo | yes | same order as B1 | arXiv 2611.18653's core methodological finding; a bigger sample of the same source will not do |
| B3 | Base-referenced readout: every category delta is stock minus fine-tune, and a category is a regression if it worsens | repo code (NEW) | repo | yes | seconds | "base-referenced selection" from the same paper; a flat mean hides narrowing |
| B4 | Output diversity: Vendi score over speaker embeddings of the synthesized outputs, stock versus fine-tune, on the same suites | ECAPA-TDNN + Vendi | Apache-2.0 + MIT | yes | ~5 to 10 min | MAD Speech; catches narrowing that WER alone might not show |
| B5 | Naturalness alarm: UTMOSv2 and DNSMOS OVRL as a PAIR, on a fixed 100 to 200 clip sample, repetitions pinned, reported as a delta against the same sample synthesized by the stock model | UTMOSv2, DNSMOS | MIT | yes | ~5 to 10 min | coarse regression alarm only; never a headline, never a solo threshold (arXiv 2609.13150, Interspeech 2026 ITW study) |
| B6 | Quality stratum: report whether the comparison clips are defect-free or artifact-rich, and the human-reliability ceiling if a pairwise comparison is used | repo code (NEW) | repo | yes | seconds | arXiv 2609.13150 protocol: on clean audio every predictor is near chance |
| B7 | Speaker similarity, only if the shipped model does cloning: seed-tts-eval WavLM checkpoint, one clip at a time, reported alongside WER | WavLM-large + ECAPA-TDNN | verify, eval-only until cleared | yes | ~5 to 10 min | values are checkpoint-specific; similarity alone must not choose a winner |
| B8 | Advisory LLM judge on the fixed 10-sentence conditioning probe set, prompt and judge version recorded, temperature 0 | Gemini 2.5 Pro or Qwen3-Omni | paid / Apache-2.0 | no (API) | paid, small | advisory only; prompt-dependent, does not generalize across dimensions (EMNLP 2026) |
| B9 | Human listening test before any ship claim about naturalness or adaptation value: Seed-TTS-style CMOS with a reference clip, or a two-alternative forced choice | n/a | n/a | no | human hours | the only instrument that measures preference; the quality claims in the es incident were made without one |
| B10 | Loss-quality divergence check: verify that validation loss and perceptual quality move together, and report the case where they do not | repo code + B1/B5 | repo | yes | seconds | arXiv 2603.10904; our es loss descended while content broke |

### The two gates that would have caught the es incident

Both, and cheaply.

- B0 catches the conditioning destruction directly (that was its job).
- B2 plus B3 catch the narrowing: a held-out-domain, base-referenced, per-category readout. Our existing hardtext matrix already produced the category breakdown; what it lacked was the held-out-domain independence and the base reference as the decision rule.

### Where we already stand

Already in the repo and reusable as-is: the versioned normalizer and WER/CER scorer (`eval/ttseval/score.py`), the matrix runner with dual-ASR gating (`eval/ttseval/matrix.py`, `eval/ttseval/gate.py`, `eval/ttseval/gates/m0.json`), the hardtext suites with per-category reporting (`eval/ttseval/suites/`), the ASR backends (`eval/ttseval/asr/`), the harvest-side ear-check gate (`ops/check_train_samples.py`) and the permutation-loss conditioning gate (`ops/probe_conditioning.py`).

Missing: any corpus-admission tooling at all (no dedup, no DNSMOS, no LID, no diversity measurement), any held-out-domain suite sourced independently of the training corpus, any naturalness or similarity measurement, and any composite quality readout.

### Alignment with `docs/provenance-register.md`

The register already anticipates most of this document's license conclusions, and this research does not reopen them. Existing rows that this landscape reinforces:

| Register row | Register status | This document's position |
|---|---|---|
| `openai/whisper-large-v3` (Apache-2.0) | accepted | the audio-side language id and back-transcription instrument |
| `Systran/faster-whisper-small` (MIT) | accepted for evaluation | the cheap admission-side ASR lane |
| `Qwen/Qwen3-ASR-0.6B` (Apache-2.0) | accepted for evaluation | the second ASR family for the dual-ASR agreement check |
| `Qwen/Qwen3-ForcedAligner-0.6B` (Apache-2.0) | accepted for evaluation | the optional alignment lane (A6b), replacing MFA |
| `nvidia/canary-1b-v2` | candidate, license to verify | a possible third ASR family for admission |
| UTMOSv2 | research-only diagnostic, soft signal, never a hard gate | consistent: B5 is a diagnostic alarm, not a threshold gate, and its lineage (VoiceMOS/BVCC-derived) is why it never becomes a dependency |
| NISQA pretrained weights (CC BY-NC-SA 4.0) | rejected as a gate | consistent: eval-only reference at most, and per arXiv 2609.13150 it is the weakest neural predictor on clean audio, so the value is low |
| SCOREQ pretrained weights (CC BY-NC 4.0) | rejected as a gate | consistent: eval-only reference; strong on artifact-rich audio, NC so never in a chain |
| `microsoft/wavlm-large` | candidate, license not verified | the seed-tts-eval SIM checkpoint is in this lineage, which is why B7 stays eval-only until the weight licence is read |
| fastText `lid.176` (CC BY-SA 3.0) | not present | rejected under the SA rule; GlotLID v4 (Apache-2.0) is the proposed text-side replacement |
| DNSMOS, SigMOS, Distill-MOS, ECAPA-TDNN, GlotLID v4, MAD Speech | not present | NEW: each needs a register row with its licence read before it touches a shard, in line with project rule 2 (provenance before use) |

## Open questions

1. **Which held-out-domain source per language?** The requirement is an independently produced corpus per language, not more MLS. Candidates with permissive terms and local availability need checking against `docs/provenance-register.md`: FLEURS (read speech, different production pipeline from LibriVox-derived MLS), Common Voice 17, seed-tts-eval test-en/test-zh-hard, and for ko the possibility that no suitable independent source exists, which would then have to be recorded as a gap rather than papered over.
2. **Our own ECAPA-TDNN dedup and diversity thresholds.** The published 0.95 / 0.8 / 0.65 / 0.354 numbers are embedding-specific. We need a labeled same-speaker / different-speaker pair set from our own corpus to re-derive them, and a stated same-speaker cosine band for the embedding we adopt (the bezzam card shows how wide the spread between checkpoints can be).
3. **Cost measurements on our Air.** Every cost figure in Q4 is an estimate from published CPU timings on other machines. The ranking is trustworthy; the absolute numbers are not. Measuring them is cheap and belongs with the first implementation of lattice A.
4. **UTMOSv2 domain conditioning for es, fr, de, ko.** The model cannot derive a domain for a corpus it has not seen. Either score under all three known slots and average (the Estonian fine-tune guidance), or accept the number as a relative signal only. We need to decide and write it down, because the two produce different values.
5. **Which single naturalness pair to standardize on.** DNSMOS OVRL plus SigMOS ovrl (both MIT, both cheap, both silence on naturalness and say more about channel quality) versus UTMOSv2 (the field default, naturalness-oriented, but noisy, unrepeatable without pinning, domain-conditioned, and unrecalibrated for non-English). Our recommendation is DNSMOS plus SigMOS for the ADMISSION gate and UTMOSv2 for the POST-TRAINING alarm, with the reasoning that the two gates have different jobs, but this needs a decision, not a preference.
6. **Whether to ever accept a MOS-based gate at all.** The 2026 evidence supports MOS predictors as degradation detectors only. If we adopt any MOS threshold as a shipping gate, we should state which failure mode it is guarding against (channel degradation), because a naturalness claim from a MOS predictor is not supportable.
7. **Prosody narrowing.** The es readout showed a shift toward audiobook prose, which is a prosody claim. ProsodyEval's DS-WED is the candidate instrument, and MAD Speech's facet projections would localize the narrowing (voice vs emotion vs accent vs noise). Neither has been costed or license-checked for our use.

## Sources

All accessed 2026-12-23.

Corpus admission and data curation:
- Emilia: an extensive, multilingual, and diverse speech dataset for large-scale speech generation. arXiv 2407.05361 (https://arxiv.org/html/2407.05361) and extended version arXiv 2501.15907 (https://arxiv.org/html/2501.15907v2).
- Emilia-Pipe pipeline code, open-mmlab/Amphion `preprocessors/Emilia/` (https://github.com/open-mmlab/Amphion/blob/main/preprocessors/Emilia/main.py), `utils/tool.py` thresholds (https://github.com/mesolitica/Emilia/blob/005d3282/utils/tool.py#L255), demo page (https://emilia-dataset.github.io/Emilia-Demo-Page).
- YODAS / OWSM v4 filtering and the `yodas0.00` versus `yodas0.10` recommendation, espnet/yodas_owsmv4 (https://huggingface.co/datasets/espnet/yodas_owsmv4).
- YODAS-2-MT hallucination, leakage and LLM language-id filters, BUT-FIT/YODAS-2-MT (https://huggingface.co/datasets/BUT-FIT/YODAS-2-MT).
- Granary: 950,000 hours of speech data for open-source speech foundation model training on EU languages. arXiv 2505.13404 (https://arxiv.org/html/2505.13404v1).
- Raon-OpenTTS: open models and data for robust text-to-speech. arXiv 2605.20830 (https://arxiv.org/html/2605.20830).
- HiFiTTS-2: a large-scale high bandwidth speech dataset. Interspeech 2025 (https://www.isca-archive.org/interspeech_2025/langman25_interspeech.pdf).
- GigaSpeech 2: an evolving, large-scale, multi-domain ASR corpus. ACL 2025 (https://aclanthology.org/2025.acl-long.135.pdf).
- VoxPopuli / OSSFM: 950,000 hours of speech data for open-source speech foundation model training on EU languages. EMNLP 2024 (https://aclanthology.org/2024.emnlp-main.771.pdf).
- Less is more: data curation matters in scaling speech enhancement. arXiv 2506.23859 (https://arxiv.org/html/2506.23859v2).
- Automation of data collection for speech synthesis training (Czech pipeline). 2026 (https://excel.fit.vutbr.cz/submissions/2026/032/32.pdf).
- CTC-score-based transcription quality annotation for stable TTS training on noisy transcriptions. APSIPA Transactions 2026 (https://www.emerald.com/atsip/article-split/15/1/532/1394972/CTC-score-based-transcription-quality-annotation).
- Improving quality and robustness in LLM-based text-to-speech systems. Amazon Science, 2026-04 (https://www.amazon.science/blog/improving-quality-and-robustness-in-llm-based-text-to-speech-systems).
- Nvidia NeMo Curator audio quality filtering: UTMOS (https://docs.nvidia.com/nemo/curator/curate-audio/process-data/quality-filtering/utmos), overview (https://docs.nvidia.com/nemo/curator/curate-audio/process-data/quality-filtering), readspeech tutorial thresholds (https://docs.nvidia.com/nemo/curator/main/curate-audio/tutorials/readspeech), GitHub tutorial README (https://github.com/NVIDIA-NeMo/Curator/blob/main/tutorials/audio/readspeech/README.md).
- WenetSpeech4TTS: a 12,800-hour Mandarin TTS corpus. Interspeech 2024 (https://www.isca-archive.org/interspeech_2024/ma24d_interspeech.pdf).
- Audio deduplication and speaker clustering practice, malaysia-ai/dataset (https://github.com/malaysia-ai/dataset/blob/b3c689f7/speech-instructions/dedup-parliament.ipynb), summary at https://deepwiki.com/malaysia-ai/dataset/2.1-audio-deduplication.
- Quantifying and reducing speaker heterogeneity within the Common Voice corpus for phonetic analysis. Interspeech 2025 (https://www.isca-archive.org/interspeech_2025/zhang25s_interspeech.pdf).
- SpeechWeave: diverse multilingual synthetic text and audio data generation pipeline. ACL Industry 2025 (https://aclanthology.org/2025.acl-industry.51.pdf).
- Language identification for text and speech datasets (model and licence table). (https://globalcorpora.com/blog/language-identification-text-speech-datasets).
- fastText language identification and CC-BY-SA licensing of lid.176 (https://github.com/facebookresearch/fastText/blob/main/docs/language-identification.md).
- TTS transcripts, text normalization, and speakers: the text side of voice data. 2026-06-30 (https://halleywiki.com/blog/machine-learning/training-data/tts-transcription-normalization-and-speakers).

Quality predictors and their failure modes:
- The limits of reference-free speech quality metrics as evaluators and rewards on modern text-to-speech. arXiv 2609.13150 (https://arxiv.org/html/2609.13150).
- Beyond naturalness: probing automated text-to-speech evaluators on linguistically grounded dimensions. EMNLP 2026 (https://aclanthology.org/2026.emnlp-main.1857.pdf).
- Investigating the relationship between objective AI-driven metrics and subjective MOS for in-the-wild speech. Interspeech 2026 (https://www.isca-archive.org/interspeech_2026/sanjotra26_interspeech.pdf).
- Investigating human-model discrepancies in speech quality assessment via acoustic and prosodic perturbations. Interspeech 2026 (https://www.isca-archive.org/interspeech_2026/takagi26_interspeech.pdf).
- From scores to preferences: redefining evaluation paradigm for speech quality reward modeling. Findings of ACL 2026 (https://aclanthology.org/2026.findings-acl.1638.pdf).
- How reliable are predicted MOS for reproducing human system-level preferences in speech enhancement? arXiv 2609.39032 (https://arxiv.org/pdf/2609.39032).
- TTSDS2: robust objective evaluation for human-quality synthetic speech. ICLR 2026 (https://proceedings.iclr.cc/paper_files/paper/2026/file/31888563b194f9bb33ce1aebc7e1551c-Paper-Conference.pdf), SSW 2025 (https://www.isca-archive.org/ssw_2025/minixhofer25_ssw.pdf).
- VERSA: a versatile evaluation toolkit for speech, audio, and music. NAACL 2025 demo (https://aclanthology.org/2025.naacl-demo.19.pdf), repo (https://github.com/wavlab-speech/versa), metric catalog (https://wavlab-speech.github.io/versa/docs/metrics), Distill-MOS adapter (https://github.com/wavlab-speech/versa/blob/main/docs/distill_mos.md).
- DNSMOS: microsoft/DNS-Challenge (https://github.com/microsoft/DNS-Challenge), ONNX export TigreGotico/dnsmos-onnx, licence table at https://raw.githubusercontent.com/TigreGotico/speechonnxmetrics/dev/docs/models.md.
- SigMOS: microsoft/SIG-Challenge (https://github.com/microsoft/SIG-Challenge/tree/main/ICASSP2024/sigmos), packaged at https://github.com/Revoize/sigmos (MIT).
- UTMOSv2: sarulab-speech/UTMOSv2, MIT (https://github.com/sarulab-speech/UTMOSv2), LICENSE (https://github.com/sarulab-speech/UTMOSv2/blob/main/LICENSE), HF model card (https://huggingface.co/sarulab-speech/UTMOSv2), repeatability issue 56 (https://github.com/sarulab-speech/UTMOSv2/issues/56), inference cost notes (https://github.com/sarulab-speech/UTMOSv2/issues/94).
- UTMOSv2 torch-native port (MIT) (https://huggingface.co/prj-beatrice/utmosv2-torch-native).
- Distill-MOS: microsoft/Distill-MOS, MIT (https://github.com/microsoft/Distill-MOS).
- NISQA: gabrielmittag/NISQA, code MIT, weights CC BY-NC-SA 4.0 (https://github.com/gabrielmittag/NISQA), model weights licence (https://github.com/gabrielmittag/NISQA/blob/master/weights/LICENSE_model_weights), ONNX export licence note (https://huggingface.co/TigreGotico/nisqa-onnx).
- SCOREQ: alessandroragano/scoreq, code MIT, weights CC BY-NC 4.0 (https://github.com/alessandroragano/scoreq), Zenodo weights and checkpoints (https://zenodo.org/records/15739280), NeurIPS 2024 paper (https://proceedings.neurips.cc/paper_files/paper/2024/file/bece7e02455a628b770e49fcfa791147-Paper-Conference.pdf).
- KOMOS: automatic mean opinion score estimation for Korean speech. arXiv 2610.15353 (https://arxiv.org/html/2610.15353).
- Conversational speech naturalness predictor. arXiv 2603.01467 (https://arxiv.org/html/2603.01467v1).
- Evaluating objective speech quality metrics for neural audio codecs. Interspeech 2026 (https://www.isca-archive.org/interspeech_2026/lanzendoerfer26_interspeech.pdf).
- How frequency band importance affects neural network predictions and human perception for speech quality assessment. Interspeech 2026 (https://www.isca-archive.org/interspeech_2026/lamba26_interspeech.pdf).

Speaker similarity and evaluation suites:
- Seed-TTS-eval: BytedanceSpeech/seed-tts-eval (https://github.com/BytedanceSpeech/seed-tts-eval), metrics (https://github.com/BytedanceSpeech/seed-tts-eval#metrics), Seed-TTS paper (https://arxiv.org/html/2406.02430).
- WavLM-large + ECAPA-TDNN SIM checkpoint mirror and the scale warning (https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval).
- Open TTS Leaderboard (https://huggingface.co/blog/open-tts-leaderboard), code (https://github.com/huggingface/open-tts-leaderboard), similarity scorer (https://github.com/huggingface/open-tts-leaderboard/blob/main/transformers/score_similarity.py).
- EmergentTTS-Eval: NeurIPS 2025 Datasets and Benchmarks (https://proceedings.neurips.cc/paper_files/paper/2025/file/04970a25af46918606ba2cf0a3d7905d-Paper-Datasets_and_Benchmarks_Track.pdf).
- SpeechJudge: towards human-level judgment for speech naturalness. ICLR 2026 (https://proceedings.iclr.cc/paper_files/paper/2026/file/8acd02d0c55edc3b47a7f9aa42b9cfae-Paper-Conference.pdf), repo AmphionTeam/SpeechJudge (https://github.com/AmphionTeam/SpeechJudge), GRM weights CC BY-NC 4.0 (https://huggingface.co/RMSnow/SpeechJudge-GRM), demo (https://speechjudge.github.io/).
- TTS Arena V2 leaderboard (https://huggingface.co/spaces/TTS-AGI/TTS-Arena-V2), ranking method (https://docs.ttsarena.org/ranking).
- CK-TTS-Index (https://benchmarks.cekura.ai/text-to-speech/tts-index), code (https://github.com/cekura-ai/cekura-bench).
- Voice Arena methodology (https://voicearena.com/tts-methodology), Artificial Analysis TTS leaderboard (https://artificialanalysis.ai/text-to-speech/leaderboard).
- Comprehensive benchmarking of long-form speech generation in diverse scenarios. Findings of ACL 2026 (https://aclanthology.org/2026.findings-acl.112.pdf).
- J-HARD-TTS-Eval (https://github.com/Parakeet-Inc/J-HARD-TTS-Eval).
- ZipVoice speaker similarity implementation (https://github.com/k2-fsa/ZipVoice/blob/master/zipvoice/eval/speaker_similarity/sim.py).
- Nvidia TensorRT-Edge-LLM TTS scoring (https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/examples/accuracy/scripts/calculate_tts_score.py).

Diversity, narrowing and generalization:
- Winning the leaderboard, losing the distribution: diagnosing and mitigating acoustic narrowing in low-resource ASR. arXiv 2611.18653 (https://arxiv.org/abs/2611.18653), HTML (https://arxiv.org/html/2611.18653).
- When does fine-tuning hurt? Cross-domain generalization in low-resource Cantonese ASR. arXiv 2611.41510 (https://arxiv.org/pdf/2611.41510).
- When fine-tuning fails and when it generalises: role of data diversity and mixed training in LLM-based TTS. arXiv 2603.10904 (https://arxiv.org/html/2603.10904).
- MAD Speech: measures of acoustic diversity of speech. NAACL 2025 (https://aclanthology.org/2025.naacl-long.11.pdf), arXiv 2404.10419 (https://arxiv.org/abs/2404.10419), code (https://github.com/MatthieuFP/MAD_Speech).
- CoreaSpeech: Korean speech corpus via Jamo-based coreset selection. NeurIPS 2025 D&B (https://proceedings.neurips.cc/paper_files/paper/2025/file/5b221bc040a287a255a0f311598aec61-Paper-Datasets_and_Benchmarks_Track.pdf).
- Measuring prosody diversity in zero-shot TTS: a new metric, benchmark, and exploration. arXiv 2509.19928 (https://arxiv.org/html/2509.19928v3), project page (https://prosodyeval.github.io/).
- Evaluating and reducing the distance between synthetic and real speech distributions. Interspeech 2023 (https://www.isca-archive.org/interspeech_2023/minixhofer23_interspeech.pdf).
- Which evaluation for which model? A taxonomy for speech model assessment. arXiv 2510.19509 (https://arxiv.org/html/2510.19509v2).
- Fine-tuning TTS without test-set leakage (2026-11-23) (https://www.ttsdialog.com/blog/fine-tuning-tts-without-test-set-leakage).
- Active learning for text-to-speech synthesis with informative sample collection. APSIPA 2025 (https://www.apsipa.org/proceedings/2025/papers/APSIPA2025_P256.pdf).
- Hybrid data sampling for ASR: integrating acoustic diversity and transcription uncertainty. Interspeech 2025 (https://www.isca-archive.org/interspeech_2025/hiruta25_interspeech.pdf).

On-device and tiny TTS practice:
- Kokoro 82M vs Supertonic 3 vs Inflect-Nano-v1 vs Pocket TTS: a real CPU TTS benchmark (2026-07-06) (https://heyneo.com/blog/kokoro-supertonic-inflect-nano-pocket-tts-cpu-benchmark).
- voice-edge-benches: CPU TTS benchmarks on ONNX (https://github.com/omrylcn/voice-edge-benches).
- Jetson TTS benchmark (https://mos-ks.github.io/jetson-tts-benchmark).
- Small CPU TTS Benchmark, November 2026 (http://erogol.com/small_tts_bench).
- Klein-TTS-X1.5-Flash-Lite model card (https://huggingface.co/klein-ml/Klein-TTS-X1.5-Flash-Lite).
- SupraTTS-1.0-Preview model card (https://huggingface.co/SupraLabs/SupraTTS-1.0-Preview).
- Small text-to-speech models on device, Beyond HI Labs (2026-11-25) (http://beyondhilabs.com/blog/slm-tts-on-device).
- Offline TTS eval research, VoicePing (2026-02-15) (https://voiceping.net/en/blog/research-offline-tts-eval).
- What makes a good audio prompt for zero-shot TTS? Learning prompt selection from synthesis outcomes (UTMOS rule and DNSMOS rule) (https://www.alphaxiv.org/de/pdf/2610.40372).
- Torchaudio-Squim (BSD-3) (https://docs.pytorch.org/audio/main/tutorials/squim_tutorial.html).
- TorchMetrics NISQA v2.0 (https://lightning.ai/docs/torchmetrics/stable/audio/non_intrusive_speech_quality_assessment).
