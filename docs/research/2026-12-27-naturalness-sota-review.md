# What SOTA does for naturalness, and what we lack

Date: 2026-12-27. Status: review of external evidence against our own measured state.
Companion to `2026-12-27-natural-voices.md`, which is where our own measurements live.

Every external claim below was checked against the primary source on 2026-12-27. Where a source
is a preprint, that is said. Our own numbers are labelled "ours" and point at the other file.

## Why this review exists

`2026-12-27-natural-voices.md` found four causes for our robotic voices: the decoder blurred by
mel-only training, the sound half of the style vector, pitch holes, and a rhythm 30% flatter than
human speech. It also found one working fix (averaging the decoder back toward Kitten's). This
file asks a different question: what do the systems that people actually call natural do that we
do not, and which of the differences is worth our time at our size.

## The closest published system

**Small Enough for One Core** (arXiv 2612.24460, Petrović et al., preprint, 2026-12-15,
https://arxiv.org/abs/2612.24460, code https://github.com/andrijaster/small_tts) is 4.6M
parameters, eight languages, 123 hours, one CPU core. It is the same order of magnitude as our
7.2M Pico models, it faced the same low-resource problem, and its authors hit the same complaint
we did. Their abstract states the finding directly: "Low voices sounded robotic until an
over-smoothed spectral envelope from the acoustic stack was reduced with a loss on the temporal
spread of cepstral coefficients, a defect that word error did not register and speaker similarity
barely did."

Their Table 10 is the most useful table we have found, because it is a symptom-to-cause-to-fix
map that happens to match our symptoms one for one:

| Heard | Cause | Their fix | Measure before to after |
|---|---|---|---|
| Flutter in low voices | predicted pitch changes direction every few frames | smoothing filter of 7 frames on the predicted pitch | turns per second 20.7-32.9 to 9.0-16.0 (recordings 5.5-9.8) |
| Hum in pauses, long silences | pitch tracker marks pause frames as voiced; untrimmed clips | pauses set unvoiced, clip edges trimmed, outlying pitch masked | voiced frames far below the reader's pitch, worst voices 60-68% to 0-3% |
| Flat intonation | the pitch predictor averages | loss on the spread of the 25-frame moving average of pitch | pitch movement 0.6-0.8 to 0.72-1.07 of recordings |
| Buzz in low voices, even with ideal controls | envelope of 80 cepstral coefficients too coarse | 200 cepstral coefficients (about 120 Hz detail) | fixes the buzz |
| Robotic, dull | acoustic stack returns an over-smoothed envelope | envelope-spread loss, weight 5 | spread 0.68-0.82 to 0.89-0.99 of recordings |

Two details in their Section 6.3 matter for us. First, the loss is not frame-to-frame. They
tried that first and it "also flattens the melody and are not used". Second, they verified the
diagnosis with a post-filter before touching training: multiplying the predicted cepstral
coefficients by 1.25 at synthesis time made a listener prefer it, and 1.5 was too much. That is a
cheap test we can run on our decoder without any training at all.

They also report a negative result we should internalize: the pulse-shape loss "moved its own
measure and changed nothing audible". Our own UTMOS22 moved 0.07 for a change nobody could hear
in the same direction.

## What they do that we do not

**A loss on the temporal spread of the spectral envelope.** Ours (`ops/pico/train.py:284`) is
`5 * mel + adv + 2 * match + 0.5 * dur + 5 * bins + f0 + 0.5 * loud`. Every term is a distance
between two point-wise curves. None of them asks the output to *vary* as much as the target.
This is the classic over-smoothing of statistical parametric synthesis, and they cite it as such:
"a regression trained with an L1 spectral loss returns the average of the envelopes that fit the
input". Our decoder was trained for thousands of steps on exactly such a loss, which is the
mechanism behind the blur we measured.

**Statistics of the pitch curve rather than its values.** Their pitch movement loss compares the
standard deviation of the 25-frame moving average of log pitch over voiced frames against the
recording's. We only have `smooth_l1_loss(f0, target)`, which is point-wise and has no term that
can restore melodic range.

**Durations that are sampled, not regressed.** Their duration loss is squared error on the
logarithm of the durations, but the model samples. VITS (arXiv 2106.06103, Section 2.2.2) makes
the argument explicitly: a deterministic duration predictor "cannot express the way a person
utters at different speaking rates each time", so it uses a stochastic duration predictor. Our
`pico.encode` returns `torch.sigmoid(bins).sum(-1)`, a deterministic number, and our measured
rhythm is 30% flatter than human speech. The mechanism matches our symptom exactly.

**Pitch hygiene before the model.** We already fill pitch holes inside voiced sounds
(`ops/pico/train.py:115` `mend`), which was our fix for one of their problems and it matches
their "Flutter" and "Hum" rows. But they also mask outlying pitch values and set pauses
unvoiced, and they trim clip edges. Our `trim` (`ops/pico/train.py:105`) does trim edges, so we
cover part of it.

## Where the SOTA measurement practice differs from ours

**We measure outside the harness.** `ops/pico/natural.py` computes UTMOS22 plus pitch, jump,
flutter, rough and high probes. `eval/ttseval` computes WER and CER only
(`eval/ttseval/score.py:117`). Our own AGENTS.md rule 1 says "Nothing grades itself. Eval results
come only from the harness path". Right now naturalness is exactly the thing that is not gated.
A release can ship with a collapsed pitch range.

**The metrics we leaned on are weaker than they look, and in a specific way.**
arXiv 2609.13150 ("The Limits of Reference-Free Speech Quality Metrics as Evaluators and
Rewards on Modern Text-to-Speech", preprint, 2026-07-02,
https://arxiv.org/abs/2609.13150) tests UTMOS, DNSMOS and SCOREQ across six human-rated
corpora and finds they reach the human ceiling on artifact-rich speech (0.887) but fall to about
chance on clean commercial TTS (0.50), where the human ceiling is itself only 0.764. This is the
regime we are in: our synthetic speech is clean, our human recordings are noisy, and the
comparison is between those two.

Kyutai's own numbers show the compression. Their published table has the 100M model at UTMOS
4.364 and the 1.9M model at 3.906, and the three best models inside a 0.025 band
(https://kyutai.org/blog/2026-10-20-pocket-tts-small/). Absolute UTMOS thresholds are
meaningless; only per-language deltas against our own baseline are usable. Our own numbers
already show this: Catalan 1.43 to 2.52 is a big relative move that a 4-point scale renders as
0.27.

**A learned metric can be reward-hacked, and it was.** Kyutai report, in the same blog post,
that their reward fine-tuning raised UTMOS while "narrowed the pitch range by about 0.4
semitones, making the voice more monotone". The gain was +0.04 to +0.06 UTMOS. A hard
pitch-range tripwire would have caught that; the learned metric would not.

**The countermeasure that works is deterministic, not a better learned score.**
Spero-1 (arXiv 2612.08475, preprint, 2026-12-05, https://arxiv.org/abs/2612.08475) avoids
learned MOS entirely and uses physical and forensic rewards: an anti-flat penalty on F0 range
outside [4, 24] semitones, pace outside [0.048, 0.115] s/char, an ECAPA hinge to protect
identity, and dual-ASR. Their prosody term is explicitly bounded to plus or minus 0.35 so it can
never override a word drop or a hard defect. Their §7.1 is a zero-training WiSE-FT anchor at
alpha = 0.50 (WiSE-FT itself is arXiv 2109.01903), which cuts hard defects 16.67% to 4.17% with
no gradient steps. That is the same trick as our decoder averaging, applied to the whole model.

**Their reward can be reward-hacked too.** Spero-1's own §10 reports that a "MOS panel" of
learned scorers pointed the opposite way from human listeners on 12 of 13 gating pairs. Their
conclusion is that learned MOS panels are not a usable gate, and they ship deterministic
physical rewards instead.

**Licensing splits the predictors.** UTMOS22, DNSMOS, SIGMOS, PLCMOS and TTSDS2 are MIT.
NISQA weights are CC BY-NC-SA 4.0, SCOREQ and UTMOST weights are CC BY-NC 4.0, and
TorchAudio SQUIM subjective weights are CC BY-NC. UTMOS authors make no statement that BVCC
contains non-commercial Blizzard samples, so UTMOS lineage is an unresolved shipping item. Our
current use is research diagnostics, which is the right posture either way.

**What is available to us on ONNX.** `speechonnxmetrics`
(https://github.com/TigreGotico/speechonnxmetrics, Apache-2.0 for the code) runs UTMOS, DNSMOS,
SIGMOS, MCD, STOI, SI-SDR and ASR on numpy plus onnxruntime only, which fits our runtime exactly.
The individual weight licences are as above. TTSDS2 (arXiv 2506.19441, MIT,
https://github.com/ttsds/ttsds) is the strongest recent metric: of 16 metrics compared it is the
only one with Spearman above 0.50 against all 12 domain-by-subjective pairs, averaging 0.67. It
is heavier and its language coverage for ca/eu/gl/pl is unverified.

**Human protocol.** The rules the field actually uses: at least 30 listeners per condition;
paired CMOS rather than cross-study MOS; scale labels, increments and instruction wording always
reported; Bonferroni-corrected Wilcoxon. Cross-study MOS comparison is not valid. This matters
because our model cards already print a predicted rating next to human word error rates, and a
reader will compare our UTMOS22 numbers against any other project's UTMOS numbers.

## What the limits of the reference paper are

We should not lean on it harder than it leans on itself. Its own §7 says the evaluation "rests
on automatic measures and on the ear of one listener", every model was trained once, the
naturalness predictor "was trained on English listening tests and is not calibrated for the other
languages", and "a small residue of the robotic quality remains in some male voices". Its
naturalness gains are also small: word error was unchanged, speaker similarity moved 0.02, and a
learned predictor moved 0.23 on a five-point scale. That is the honest size of the prize, and it
is much smaller than the 1.09 we measured from decoder averaging. Our decoder averaging is
already the bigger win, and it was free.

## Our prior art risk

Spero-1 §7.1 applies WiSE-FT interpolation at alpha = 0.50 with zero gradient steps. Our decoder
averaging is the same operation restricted to the decoder tensors. The defensible novelty is
decoder-only averaging for low-resource language adaptation, not averaging in general. This was
already noted in our paper planning and it is confirmed by the primary source.

## Sources

- arXiv 2612.24460, Small Enough for One Core, 4.6M multilingual streaming TTS, preprint 2026-12-15. https://arxiv.org/abs/2612.24460 and https://github.com/andrijaster/small_tts
- arXiv 2306.07691, StyleTTS 2, NeurIPS 2023. https://arxiv.org/abs/2306.07691
- arXiv 2106.06103, VITS, ICML 2021. https://arxiv.org/abs/2106.06103
- arXiv 2109.01903, WiSE-FT / Robust fine-tuning of zero-shot models, CVPR 2022. https://arxiv.org/abs/2109.01903
- arXiv 2612.08475, Spero-1, preprint 2026-12-05. https://arxiv.org/abs/2612.08475
- arXiv 2609.13150, The Limits of Reference-Free Speech Quality Metrics, preprint 2026-07-02. https://arxiv.org/abs/2609.13150
- arXiv 2506.19441, TTSDS2, ICLR 2026. https://arxiv.org/abs/2506.19441 and https://github.com/ttsds/ttsds
- arXiv 2509.06926, Continuous Audio Language Models (CALM), ICLR 2026. https://arxiv.org/abs/2509.06926
- Kyutai, Pocket TTS small models, 2026-10-20. https://kyutai.org/blog/2026-10-20-pocket-tts-small/
- arXiv 2410.13357, Enhancing Crowdsourced Audio for TTS (Catalan Common Voice cleanup), IberSPEECH 2024. https://arxiv.org/abs/2410.13357
- https://github.com/TigreGotico/speechonnxmetrics (Apache-2.0 code)
