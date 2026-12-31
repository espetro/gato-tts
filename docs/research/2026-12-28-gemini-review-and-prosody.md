# Review of an external chat about arXiv 2612.24460, and the prosody questions it raised

Date: 2026-12-28. Status: verified against primary sources. Companion to
`2026-12-27-naturalness-sota-review.md` and `2026-12-27-natural-voices.md`.

## What this is

An external AI chat (a shared Gemini conversation, `https://share.gemini.google/pmbbRKPafcoP`,
recorded 2026-12-27/28) discussed arXiv 2612.24460 and then advised on our project. Most of its
architectural claims about that paper are false, and its main advice would have sent us in the
wrong direction. The questions it raised are good ones, so the useful ones are answered here from
primary sources.

## Factual errors in the chat

| Chat claim | Reality, from arXiv 2612.24460 itself |
|---|---|
| "maps text directly into continuous acoustic representations", "bypass the explicit phoneme stage entirely" | False. The paper's Figure 2 is labelled "phonemes + stress" at the input. §3: "Every language has its own converter from text to phonemes: a pronunciation dictionary with a small model..." |
| "embeds prosodic variations implicitly within the continuous acoustic space without needing hard-coded separate predictors" | False. The model is "a phoneme encoder, duration and prosody predictors, an acoustic stack and a differentiable source-filter vocoder". Duration predictor is 0.12M parameters, prosody stack 0.80M. |
| "the model must learn text-to-audio alignment purely from data" | False. §4: every clip is aligned by "a multilingual wav2vec 2.0 phoneme recogniser trained with CTC on eSpeak phoneme labels (wav2vec2-lv-60-espeak-cv-ft)". Forced alignment, exactly as Kitten. |
| "I can't verify the specific dataset size" | It is in the abstract: 123 hours, freely licensed. §4 lists every corpus. |
| "squeezing into 4.6M means trading away micro-prosody and emotional nuance" | Not what the paper reports. Its robotic-voice defect was located, stage by stage, in the acoustic stack's over-smoothed envelope, not in capacity. §6.2 runs one recording through four stages to prove it. Its §7 notes "a small residue of the robotic quality remains in some male voices" after the fix. |
| "KittenTTS Nano sits around 15 million parameters" | Pico is 7.2M, Nano 17M, Mini 82M (Kitten docs). Close enough to be unimportant. |
| "you could realistically expect the uncompressed weight footprint to drop under two megabytes" | Wrong by an order of magnitude. 4.6M parameters at float32 is 18.5 MB, which is the size of the released `small_tts_voices.pt`. |
| "Chatterbox is MIT-licensed and supports over twenty languages" | Licence confirmed MIT. But the Chatterbox repo was archived/retired in August 2026, so it is not a live teacher candidate. |
| "Qwen3-TTS is also Apache 2.0" | Confirmed for the base model card. |

The chat's overall direction, "shift to a direct acoustic mapping", would have us abandon the
explicit duration and F0 predictors we already have and replace them with a pipeline that needs a
large self-supervised teacher. The paper it is describing does not do that at all.

## What the licence situation actually is

`small_tts` (the 2612.24460 code and weights) splits into two:

- **Code**: Apache-2.0 (`LICENSE`, built on `tiny-voca`, Apache-2.0).
- **Weights**: `MODEL_LICENSE.md`, research and other non-commercial use only. Commercial use
  needs written agreement from Factory Group (Belgrade). Derived models, including fine-tunes,
  fall under the same terms.

So the chat's "which ideally I cannot because it's released in a research only license" was right
about the weights and wrong about the code. The code is a usable reference implementation of the
statistic-matching losses, which is the part we want. The weights are not a shipping teacher and
must be recorded as `research-only` in the provenance register if we touch them.

## Question 1: does punctuation reach our model?

The chat and the follow-up research both assumed our front end strips punctuation before the
model sees it, and that this was the highest-leverage zero-retrain fix. **That is false for our
setup**, verified end to end:

- Kitten Pico's `vocab.json` has 119 entries and contains `;` (1), `:` (2), `,` (3), `.` (4), `!`
  (5), `?` (6), space (16), `ˈ` (156), `ˌ` (157), plus `↓` (169), `→` (171), `↗` (172), `↘` (173).
- `training/ipa.py:9` documents the convention: "Digits and punctuation pass through".
- `ops/pico/phonemes.py:94` `tokens()` maps every character present in the vocab, so punctuation
  becomes real token ids.

Measured, on our own converters:

```
es IPA: 'ˈola, ˈesto ˈes ˈuna pɾwˈeβa. kˈe tˈal?'   -> ',' and '.' present
ca IPA: 'ˈɔlə, əʃˈɔ ˈez ˈunə pɾˈɔβə. kˈɛ tˈal?'      -> ',' and '.' present
gl IPA: 'ˈɔla, ˈisto ˈɛ ˈuŋa pɾˈoβa. ke tˈal?'        -> ',' and '.' present
```

So the "restore punctuation" fix would have fixed nothing. **What is worth checking instead** is
what duration the trained duration predictor assigns to those punctuation tokens, because a token
that reaches the model but is assigned one frame is indistinguishable from no token at all. That
is a measurement on our own checkpoints, not a front-end bug.

## Question 2: does our base model sample durations?

No, and neither does StyleTTS 2 itself. This matters because the follow-up research recommended
"replace the L2 duration head with a distributional head", which our base model already has.

Verified in three places:

- Kitten's own runtime docstring: "Durations are round(sum of the sigmoid duration bins / speed),
  at least 1 frame" (`kittenml/kittentts2_tiny/torch_model.py`).
- StyleTTS 2's `train_second.py:748`: `duration = torch.sigmoid(duration).sum(axis=-1)` then
  `pred_dur = torch.round(duration.squeeze()).clamp(min=1)`.
- StyleTTS 2's own `Demo/Inference_LJSpeech.ipynb` uses the same two lines.

So the architecture is already the StyleTTS 2 distributional head, and at inference it takes the
expectation. **Sampling durations is an untested change, not a restore of something we lost.**
StyleTTS 2's prosody diversity comes from style diffusion and SLM adversarial training, not from
duration sampling. Our base model has neither of those two.

## Question 3: is the prosody half of our style vector degenerate?

No. The follow-up research suggested this as the possible reason that swapping the prosody half
does nothing. Measured on Kitten's own voice packs (`kitten/zero/*.voices.npz`, each voice a
`[510, 256]` array indexed by token count):

| Pack | Timbre-half std across voices | Prosody-half std across voices | Prosody-half std within one voice across rows |
|---|---|---|---|
| es, 4 voices | 0.197 to 0.224 | 0.223 to 0.239 | 0.104 |
| en, 4 voices | 0.084 to 0.155 | 0.153 to 0.213 | 0.095 |
| ru, 4 voices | 0.203 to 0.273 | 0.173 to 0.224 | 0.108 |

The prosody half varies as much as the timbre half, both across voices and within a voice across
token counts. It is not collapsed. The correct conclusion is the opposite one: **the prosody half
is live and we are not using it**, because `blend.py` keeps the rhythm half from our own speakers
and the sound half from Kitten's.

## Question 4: why does swapping the prosody half do nothing?

The published answer is in StyleTTS 2's ablation page (https://styletts2.github.io/, section 8),
and it resolves our own observation exactly:

> "No Prosodic Style Encoder: ... The primary impact of this is on the **sound quality** due to the
> divergent gradient from joint training. However, the **prosody and pauses are generally natural**
> due to the use of style diffusion and SLM adversarial training."

> "No Differentiable Upsampler: ... gradients are not propagated back to the duration predictor
> during SLM adversarial training. The primary effect is on the **speech's pauses (duration)**,
> while the prosody remains largely unaffected."

Read together: in StyleTTS 2 the style vector is not what supplies rhythm. Rhythm is the duration
predictor's own conditioning, and it is fragile to how the duration predictor is trained. Our
observation that swapping the prosody half does nothing is therefore **expected behaviour of this
architecture, not a defect we found**. The lever we actually want is the duration predictor, not
the style vector.

One correction to the follow-up research: the paper's reason for the acoustic/prosodic split is a
training-stability reason. §3.2.3 of arXiv 2306.07691: "During joint training, stability issues
emerge from diverging gradients, as the style encoder must encode both acoustic and prosodic
information." It is not a claim that a single style vector cannot represent prosody.

## Question 5: what actually causes pauses to be too short?

The best published evidence is Abbas et al., Interspeech 2022, arXiv 2206.14165
("Expressive, Variable, and Controllable Duration Modelling in TTS"), and it is about duration
regression to the mean:

> "The local minimum converges to the mean of the data ... which can result in monotonous durations
> if any additional conditioning is not provided, thus producing flatter or less expressive
> speech."

Their baseline "does not predict a pause on any word boundary" for one speaker. Their fix is a
separate phrasing model, a binary pause-after-word classifier, whose output conditions the
duration model. Reported statistically significant improvement with 120 listeners. Their Cauliflow
variant uses normalizing flows for durations and supports inference-time pacing control.

Two published statistics worth having in hand: more than 20% of pauses occur at word boundaries
with **no** punctuation, and only about 2.5% of word boundaries are pause sites. So punctuation
alone is a weak signal even when it reaches the model.

## Question 6: Polish data curation at 70-100 hours

Full detail in `/tmp/tts-research/p3-polish-data-curation.md`. The points that change our plan:

**Filter down rather than pad up.** arXiv 2410.13357 (IberSPEECH 2024), verified: on Catalan
Common Voice, NISQA-filtered subsets gave UTMOS 2.82 at 800h, 2.92 at 200h, **2.94 at 100h**, 2.90
at 50h. There is an interior optimum. Common Voice 17.0 Polish has 166.7 valid hours, so filtering
to a speaker-balanced 60-100h is the right move, not padding to 100h with worse sources.

**Speaker balance, not total hours, is our binding constraint.** Common Voice 17.0 Polish is 60%
male, 14% female, 26% unknown. Our current selection is 12 women (4.3h) against 9 men (16.3h).
Mix-and-Match (arXiv 2207.01507, Interspeech 2022) found an interior optimum in speaker count for
naturalness (10 speakers beat 4 and 16 in their setup) and a female-speaker preference. Two
sources to top up female hours: CML-TTS Polish (8.32h female, CC BY 4.0) and the Clarin-PL Studio
Corpus (56h studio read speech, CC BY 3.0). The Clarin-PL licence is 3.0, not 4.0, so it needs its
own provenance row and a check against our register's rule.

**One plausible source is disqualified by our own rules, and one earlier license claim was wrong.** ParlaSpeech-PL is CC BY-SA 4.0, which our provenance register excludes from a shipping chain. VoxPopuli Polish is not CC BY-NC: the upstream README labels "VoxPopuli Data" CC0 and immediately points to the European Parliament legal notice for the raw data. Treat it as a candidate with attribution and source URLs carried, not as pure CC0. Its 111h of formal parliamentary speech is usable only if the audio quality and alignment filter pass.

**Alignment filtering expectation is unknown for Polish and must be measured.** arXiv 2612.24460
Table 17 shows a continuum, not a language-family effect: English 1.5%, French 1.7%, Spanish 2.2%,
German 3.3%, Serbian 4.2%, Arabic 6.6%, Russian 19.1%, Mandarin 25.6%. The driver is recognizer
and corpus quality mismatch. Polish is not in the table. Since we start from the Russian base,
the 19.1% Russian figure is the most relevant prior, and it argues for measuring our own rejection
rate rather than assuming it is small.

**The G2P inventory is a real hazard.** Montreal Forced Aligner's `polish_mfa` phone set (dentals
`t̪/d̪/n̪`, palatalized `bʲ/fʲ/mʲ`) is not the espeak-shaped inventory Kitten uses. Using MFA
alignment output directly as duration targets would put targets on phones the model has no
embedding for. The safe path is: keep our own `training/ipa_pl.py` for the model's text input, use
MFA only for alignment, and bridge the two with one explicit mapping.

## What changed in our own priority list

The naturalness SOTA review's five recommendations were: gate the probes, run the cepstral
post-filter test, add statistic-matching losses, sample durations, run a listener study. After
this round:

- "Sample durations" is **downgraded**. StyleTTS 2 itself does not sample durations, so this is an
  untested idea, and the published reason for style diversity in this family is diffusion and SLM
  adversarial training. It is still cheap to try, but it should be described as an experiment.
- "Restore punctuation" is **removed**. Verified not to be our problem.
- **New, and cheap**: measure what duration the predictor assigns to the punctuation tokens we
  already pass through, and compare against the aligned training distribution. This tests the
  Abbas et al. mechanism directly on our own checkpoints.
- **New**: our prosody half is live and unused by `blend.py`. Ablation: does mixing some of
  Kitten's prosody half into the shipped voices change rhythm? Our previous experiment only tried
  the rhythm half in one direction, and the architecture says that half should not be the lever,
  so a null result there is not informative.

## Sources

- arXiv 2612.24460, Small Enough for One Core. https://arxiv.org/abs/2612.24460, code https://github.com/andrijaster/small_tts. Licence correction, 2026-12-28: the paper says the code is Apache-2.0, but that covers `src/tiny_voca` only. The repository README and `MODEL_LICENSE.md` put the repository under PolyForm Noncommercial 1.0.0 and the weights under non-commercial terms that require written agreement with Factory Group for commercial use. Treat the whole project as research-only. See `2026-12-28-architecture-survey.md` §1.
- arXiv 2306.07691, StyleTTS 2. https://arxiv.org/abs/2306.07691, ablation page https://styletts2.github.io/, code https://github.com/yl4579/StyleTTS2
- arXiv 2206.14165, Expressive, Variable, and Controllable Duration Modelling in TTS (Abbas et al., Interspeech 2022). https://arxiv.org/abs/2206.14165
- arXiv 2106.06103, VITS. https://arxiv.org/abs/2106.06103
- arXiv 2410.13357, Enhancing Crowdsourced Audio for TTS (IberSPEECH 2024). https://arxiv.org/abs/2410.13357
- arXiv 2207.01507, Mix-and-Match speaker selection (Interspeech 2022). https://arxiv.org/abs/2207.01507
- Kitten TTS 2 tiny docs. https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md
- Piper design decisions on punctuation. https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/BUILDING.md and https://github.com/rhasspy/piper/issues/57
- MFA Polish G2P v2.0.0a (CC BY 4.0, PER 0.07%, WER 0.77%). https://mfa-models.readthedocs.io/en/latest/g2p/Polish/Polish%20MFA%20G2P%20model%20v2%5F0%5F0a.html
- Shared Gemini conversation under review: https://share.gemini.google/pmbbRKPafcoP
