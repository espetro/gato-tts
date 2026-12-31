# Corpus scale landscape for es/fr TTS fine-tuning

2026-12-23. Research worker. Doc-only: nothing here is downloaded, trained or
registered. Every claim below was checked against a primary source (HF dataset
card, HF API metadata, OpenSLR resource page, paper) on 2026-12-23; URLs are
given inline with the access date.

## 1. Why this research exists

The es conditioning incident (`docs/research/2026-12-23-es-conditioning-incident.md`)
closed with two measurements that define the corpus requirement:

- The lever space collapses to one axis: epochs of exposure. At 320 clips,
  ~4 epochs survives conditioning, ~12.5 epochs garbles morphology, and lr
  changes nothing (e320 gate ratio 0.78, e1000 and e1000lowlr both 0.51).
- Bounded fine-tuning on 320 narrow MLS clips is value-negative on quality:
  hardtext-es mean WER 0.393 stock vs 0.453 fine-tuned, with degradation
  concentrated in format-heavy categories (homographs 0.00 to 0.38,
  punctuation 0.10 to 0.40, ordinals 0.46 to 0.69). The interpretation in the
  incident doc is distribution narrowing toward audiobook prose.

So we need corpora that are (a) large enough that a fixed step budget does not
force many epochs over a small clip pool, and (b) diverse enough to not narrow
the output distribution further.

Useful scale arithmetic for the shard planning that follows. A training run
consumes `steps x batch` training samples. To stay at or under ~4 epochs of
exposure (the survival region measured in the incident) the shard must supply
at least `steps x batch / 4` distinct clips. At 3000 steps and batch 64 that is
48,000 distinct clips, roughly 80 to 120 hours at 6 to 9 s per clip. Anything
below that re-creates the memorization regime the incident measured; anything
above it buys diversity rather than raw volume. That is the scale this document
targets: a few hundred hours per language, chosen for diversity axes, not
thousands of hours of the same prose.

## 2. Method and caveats

- License status is read from the source's own license statement (HF card
  `license:` field plus card body, OpenSLR resource page, upstream repo
  LICENSE or card text). Where the license lives only in a mirror's metadata,
  the row says so.
- Access paths are classified as: anonymous HTTPS (no login, no token),
  browser-login-required (auth wall), or account-required-but-scriptable
  (Kaggle API token, Hugging Face account).
- Hours and speaker counts are the publishers' numbers, not measured here.
- A corpus only complements the existing base if it adds a diversity axis that
  MLS audiobook prose does not have. A corpus that is a re-segmentation or a
  superset of corpora we already hold is scale theatre: it multiplies bytes,
  not coverage. CML-TTS is the textbook case (section 3.1).
- The register policy (`docs/provenance-register.md`) governs every verdict:
  CC0 / public domain preferred, CC-BY 4.0 tolerated with attribution and an
  explicit why-no-permissive-alternative note, GPL / NC / SA never in a
  training or shipping chain.

## 3. Landscape by family

### 3.1 Read speech beyond MLS

| Corpus | License | Hours | Speakers | Transcript provenance | Quality | Access | Domain | Verdict |
|---|---|---|---|---|---|---|---|---|
| CML-TTS (`ylacombe/cml-tts`, HF; paper arXiv:2306.10097) | CC-BY-4.0 | es ~443 h, fr ~284 h (card: es M 279.15 h + F 164.08 h train; fr M 260.08 h + F 24.04 h train) | es 77 (35 M + 42 F), fr 45 (25 M + 20 F) train | publisher text carried over from MLS | 24 kHz read speech, wav2vec-verified | anonymous HTTPS, ungated, 580 GB total repo | audiobook prose | **not new data** |
| M-AILABS (es_ES, fr_FR) | M-AILABS License, a data-specific BSD 3-Clause (see `imdatceleste/m-ailabs-dataset` README) | es 108 h 34 m, fr 190 h 30 m | es 21, fr unknown | LibriVox / Project Gutenberg, public domain, per-clip transcripts | clean read studio audio, 1 to 20 s clips | anonymous HTTPS from the GitHub mirror and Edinburgh DataShare | audiobook prose, older books, some Latin-American Spanish voices | usable, permissive, small |
| MediaSpeech (OpenSLR-94 site is MLS; MediaSpeech is SLR-108) | CC-BY-4.0 (OpenSLR page) | 10 h per language (es, fr) | n/a (news clips) | manually transcribed YouTube media speech | 16 kHz broadcast | anonymous HTTPS: `openslr.org/108` ES.tgz 555 MiB, FR.tgz 608 MiB; also GitHub releases | broadcast news | usable, tiny, high diversity value per hour |
| Common Voice validated | CC0 | es 458 h, fr 1116 h (live per-language figures recorded 2026-12-22 in the data plan) | crowd, thousands | crowd-validated read sentences | inconsistent, flat by design | **auth-walled** since Oct 2025 (Mozilla Data Collective); HF `mozilla-foundation/common_voice_17_0` tree contains only `.gitattributes` and `README.md` (verified 2026-12-23) | read sentences, crowd, varied accents | usable only through third-party mirrors |

CML-TTS deserves an explicit correction because it is on the "read speech beyond
MLS" shortlist of every TTS survey: the paper abstract states "CML-TTS is based
on Multilingual LibriSpeech (MLS) and adapted for training TTS models"
(arXiv:2306.10097, accessed 2026-12-23). The HF card confirms it, with
`speaker_id`, `transcript_wav2vec` and `levenshtein` curation columns derived
from the same MLS audio. It is an MLS derivative with better packaging, not an
independent corpus. Adding it changes nothing about distribution narrowing.
Treat it as an alternative segmentation of data we already have.

Common Voice state as of 2026-12-23: the Mozilla HF organization publishes only
`common_voice_13_0`, `common_voice_17_0` and `youtube_regrets`; the newest CV
repos in the wild reach 27 (e.g. `thelarryproject/common-voice-27-index-vocoder`,
`q1805/common_voice_26_0_de`, `deepdml/common_voice_26_0` gated manual). The
project cannot use CV headlessly without a third-party mirror. Ungated mirrors
that exist today: `fsicoli/common_voice_22_0` (audio and transcript trees,
ungated, 2025-08), `bookbot/common-voice-23-0-es-ipa-v1` (ungated, es with IPA),
and the Kaggle dumps already listed in the data plan
(`eduardonacimientog/common-voice-24-es`, `huguesfarthouat/common-voice-scripted-speech-27-0-french`).
Mirror bytes are third-party re-uploads and need the sample-verification step
the data plan already defines.

### 3.2 In-the-wild and scaled pipelines

| Corpus | License | Hours | Languages | Transcript provenance | Quality | Access | Domain | Verdict |
|---|---|---|---|---|---|---|---|---|
| YODAS v3 (`espnet/yodas3.1`, card rev 2026-12) | card says cc-by-4.0; card body says the underlying videos were originally released CC-BY-3.0 | 1.1M h total, 100+ languages, 34 above 1000 h | 100+, es and fr present | ~75% has transcripts, ~95% of those have word-level timestamps, ~60% of non-English has English translation; language IDs are file-level and can be wrong | 48 kHz original, in-the-wild | anonymous HTTPS, ungated; audio as WebDataset tars: `data/es` 3.6 TB, `data/fr` 2.0 TB | conversational YouTube, wide topical spread | top candidate |
| YODAS-Granary (`espnet/yodas-granary`) | cc-by-3.0 | YODAS2-based, 192k h across 23 European languages | es and fr present | Whisper-large-v3 two-pass with language-ID verification, NeMo curation, hallucination filtering | 16 kHz, segmented utterances with embedded audio | anonymous HTTPS, ungated; es 3.02 TB (es000 plus es100 to es108), fr 1.39 TB (fr000 plus fr100 to fr103) | conversational YouTube | top candidate |
| Granary v1 (`nvidia/Granary`) | cc-by-4.0 | ~1M h across 25 languages, 1.1M samples per the card's ~1M-hours claim, assembled from YODAS-Granary (192k h) and MOSEL (451k h) | es, fr present | manifests only, audio not in this repo | manifest-level quality tiers, plus `high_quality` flags | anonymous HTTPS for manifests (148 GB); audio must be fetched from YODAS-Granary and MOSEL sources | mixed | index, not a corpus to download |
| Granary v2 (`nvidia/Granary-v2`, 2026-11) | **openmdw-1.1 + cc-by-sa-4.0** | larger, adds FLEURS / MCV / other sources, 50+ languages incl. es and fr | broad | adds context-ASR, speech-QA and translation columns | higher tier | anonymous HTTPS, ungated | mixed | **blocked by the SA component** |
| Granary-HiFi (`nvidia/Granary-HiFi`, 2026-10) | openmdw-1.1 | 111,170 h retained of 354,390 h annotated VoxPopuli (31.4%), 22 languages, 1,009,514 speaker labels in the HiFi subset | es and fr present | VoxPopuli transcripts plus enrichment | UTMOS-filtered, single-speaker labels, IPA, early-cut-off flags, context segments | anonymous HTTPS, manifests only (es 1.25 GB, fr 1.32 GB) | formal political speech | candidate, license text must be read |
| MOSEL (`FBK-MT/mosel`, v2.0) | cc-by-4.0 | es 16,970 h, fr 20,225 h (card table) | 25 languages | Whisper pseudo-labels for VoxPopuli plus YouTube-Commons transcripts, hall-of-shame filtering, English translations | transcripts only, no audio in repo | anonymous HTTPS for TSVs (es/voxpopuli.tsv 1.8 GB, es/ytc.tsv 243 MB) | YouTube + EU parliament | index; audio must come from VoxPopuli and YouTube |
| VoxPopuli (upstream) | Meta labels "VoxPopuli Data" CC0 and points to the European Parliament legal notice for the raw data; treat attribution and source URLs as required | unlabelled es 21.4k h, fr 22.8k h (v2); transcribed es 166 h, fr 211 h | 23 languages | original manual transcripts for a small part, Whisper pseudo-labels for the rest via Granary | clean-ish, parliamentary, some crosstalk | anonymous HTTPS from `dl.fbaipublicfiles.com/voxpopuli` | formal political speech | **attribution-bearing candidate, and a domain we lack** |
| Emilia (original) | **CC-BY-NC-4.0** | 101.7k h, fr 1.4k h | en, zh, de, fr, ja, ko, **no Spanish** | Emilia-Pipe: diarization, VAD segmentation, ASR, filtering | in-the-wild, DNSMOS-gated | gated repo `Amphion/Emilia-Dataset` (gated auto) | conversational and media | **rejected: NC, and auth-walled** |
| Emilia-YODAS | CC-BY-4.0 | 114k h; fr 7.4k h, de 5.6k h, ko 7.3k h; **no Spanish** | en, zh, de, fr, ja, ko | Emilia-Pipe annotations (DNSMOS, duration, speaker id) | filtered | canonical repo is the same gated repo; **ungated mirror `TTS-AGI/emilia-yodas` (cc-by-4.0, 2.1 TB of tars)** | conversational, podcasts, talk shows | top candidate for fr; no es |
| Emilia2 (2026) | **cc-by-nc-4.0** (ModelScope metadata for `Charlesnii/Emilia2`) | 229,388 h, 41 languages, 4.77M style-instruction examples, 933K nonverbal-tag examples | es not confirmed | in-the-wild long-form, multi-speaker dialogue, speaker-attributed transcripts | long-form continuous recordings with native pauses | HF testset `CharlesNi/Emilia2-Testset` is gated auto; full corpus on ModelScope | long-form and dialogue | **rejected: NC, and not on HF** |

Note the asymmetry that decides the shortlist: Emilia has no Spanish at all,
and neither does Emilia-YODAS. For Spanish the entire large-scale permissive
option set is the YODAS / VoxPopuli / Granary family. For French the same
family plus Emilia-YODAS applies.

Granary-v2 needs a careful reading before any use: its license field lists
both `openmdw-1.1` and `cc-by-sa-4.0`. Under the register policy a
ShareAlike component never enters a training or shipping chain, so v2 as a
whole is out until its sources are separable per-corpus and the SA-bearing
subset is excluded.

### 3.3 Crowd and national corpora

| Corpus | License | Hours | Speakers | Transcript provenance | Access | Verdict |
|---|---|---|---|---|---|---|
| CIEMPIESS releases on HF (`tele_con_ciencia`, `voxforge_spanish`, `librivox_spanish`, `tedx_spanish`, `wikipedia_spanish`, `ciempiess_light`) | not verified in this pass | not verified | n/a | telephone-conversation and read sources | anonymous HTTPS, ungated | verify license before use; telephone conversation would be a genuine domain addition |
| OpenSLR regional Spanish: SLR-61 (Argentinian, 5739 recordings), SLR-71 (Chilean), SLR-72 (Colombian), SLR-73 (Peruvian) | **CC-BY-SA-4.0** | hours not verified | crowdsourced | read sentences | anonymous HTTPS | **rejected for the training chain (SA)**; high accent-diversity value as eval-only |
| OpenSLR SLR-67 TEDx Spanish | **CC-BY-NC-ND-4.0** | 24 h | several speakers, male-skewed | lowercase, no punctuation | anonymous HTTPS | **rejected for the training chain (NC, ND)**; eval-only |
| OpenSLR SLR-88 Att-HACK French expressive speech | **CC BY/NC/ND** | 100 phrases x 3 to 5 attitudes | small | orthographic transcripts | anonymous HTTPS | **rejected for training**; ideal expressive eval reference |
| OpenSLR SLR-57 African Accented French | **Apache-2.0** | ~22 h | n/a | transcripts for all recordings | anonymous HTTPS, `African_Accented_French.tar.gz` 1.7 GiB | usable; permissive license, accent diversity |
| Common Voice validated | CC0 | es 458 h, fr 1116 h | crowd | validated read sentences | auth-walled, mirrors only | usable via mirrors after sample verification |

The regional-Spanish block is the sharpest loss in the landscape: the accent
and regional variety axis we most need for Spanish is exactly where the
licenses are ShareAlike or NonCommercial. Plan around it rather than through
it: the fix is speaker and accent diversity from the in-the-wild corpora
(YODAS, VoxPopuli), where hundreds of hours of naturally varied Latin
American and peninsular Spanish exist under CC-BY or CC0.

### 3.4 2025 to 2026 TTS-specific releases

- YODAS v3 (September 2026, Interspeech 2026 paper `chen26d`) explicitly lists
  text-to-speech as a target task and ships word-level timestamps for 95% of
  transcripts. That matters directly: the pocket-tts trainer needs word-level
  alignments, and pre-existing alignments remove the forced-alignment step.
- Granary-HiFi (October 2026) is the first corpus here built with TTS
  metadata rather than ASR metadata: single-speaker labels, UTMOS score, IPA
  transcription, early-cut-off detection, and a context segment per utterance
  with limited text overlap. The context-segment design is worth studying
  because it is a "voice prompt that is not the target" source, which is the
  deployment-shaped prompt pairing the incident doc says the project wants.
- Emilia2 (2026) is the strongest long-form and dialogue corpus, and it is
  CC-BY-NC-4.0. Research-only at best, and it is not on Hugging Face.
- Meta / Seamless: no new open speech corpus. MLS remains the Meta open
  read-speech release.
- Kyutai: pocket-tts training data is undisclosed; no corpus release.
- Coqui legacy: XTTS and friends were trained on an undisclosed multilingual
  mix; no new corpus. The `coqui-ai/open-speech-corpora` repository is a
  directory of pointers, not a corpus.
- NVIDIA: Granary, Granary-v2, Granary-HiFi (above).
- OpenVoiceOS: no new es/fr corpus release in this window.

### 3.5 The synthetic-data angle

2026 practice is clear enough to answer the question directly: fine-tuning a
small TTS model on teacher-synthesized speech at scale is now standard
practice for compact models, and it is not a substitute for real corpus
diversity, it is an amplifier of whatever diversity the real text source has.

Evidence gathered 2026-12-23:

- ZeSTA, "Zero-Shot TTS Augmentation with Domain-Conditioned Training"
  (arXiv:2603.04219): mixing large amounts of synthetic speech with limited
  real recordings degrades speaker similarity; the fix is a lightweight
  domain embedding `d in {real, synthetic}` plus real-data oversampling.
  Naive mixing does improve ASR intelligibility, with a clear speaker-similarity
  trade-off.
- "Training Text-to-Speech Model with Purely Synthetic Data: Feasibility,
  Sensitivity, and Generalization Capability" (arXiv:2512.17356): training a
  Matcha-TTS zero-shot student purely on teacher-generated audio is feasible
  when speaker and text pairs are shuffled so the teacher never saw the
  pairing.
- "Building and Evaluating Fixed-Voice Thai TTS from Synthetic Speech"
  (arXiv:2609.03502): a full synthetic-corpus recipe with quality filtering.
  Rejection rate 23.0% (pronunciation 10.4%, pause placement 11.3%, speaking
  rate 3.0%), then resampling of rejected texts to keep hard-example coverage.
  Corpus scale 17.6 h to 41.8 h.
- "Paradee: Distilling Kokoro-82M into an 8M-Parameter Single-Voice TTS Model"
  (arXiv:2610.06817): 12,000 teacher-synthesized sentences, 23.9 h of audio
  from WikiText-103, distilled with the teacher's own durations and F0.
- "Staged Depth-Pruning Distillation of a Flow-Matching Text-to-Speech Teacher"
  (arXiv:2607.18662): 17.6 h of teacher-generated audio from IndicF5; the
  student is warm-started from the teacher and gated by objective ASR WER.
- "When Fine-Tuning Fails and when it Generalises: Role of Data Diversity and
  Mixed Training in LLM-based TTS" (arXiv:2603.10904): data diversity, not
  data volume alone, is what determines whether a fine-tune improves quality.
  This is the closest published analogue to our own es result.

Implications for tiny-tts:

1. The license posture of synthetic data is the teacher's license plus the
   text license plus the voice-clone consent. A chain of Apache-2.0 teacher
   (Qwen3-TTS, already registered) times public-domain or CC-BY text times
   our own consented voice is the only combination that stays clean, and it
   is the same shape as the registered ko synthetic row.
2. Synthetic data cannot manufacture accent, region, or domain diversity that
   the text source lacks. It can multiply a text distribution. So synthetic
   generation is the right tool for coverage of hard text forms (numbers,
   dates, abbreviations, punctuation-heavy strings), and the wrong tool for
   the diversity narrowing we measured.
3. Synthetic audio is easier to memorize than real audio (cleaner, less
   variable), which is precisely the wrong property when the failure mode is
   teacher-forcing memorization. Any synthetic expansion must therefore be
   mixed with a large, noisy, real corpus and the permutation-loss gate from
   the incident doc must be re-run on the mixture.
4. The published synthetic pipelines all land at tens of hours, not hundreds.
   At that scale they are voice-identity and pronunciation studies, not
   corpus-scale answers.

## 4. Diversity axes and what actually escapes narrowing

The measured failure was distribution narrowing toward audiobook prose, so the
useful axes are the ones along which the existing corpus is degenerate.

| Axis | Current base (MLS es/fr) | Candidate that moves it | Notes |
|---|---|---|---|
| Speaker count | audiobook readers, hundreds | YODAS v3, yodas-granary, VoxPopuli | thousands of speakers, diarization-based ids |
| Register and speaking style | read, formal, literary prose | YODAS v3 / yodas-granary (conversational), VoxPopuli (political speech), MediaSpeech (news broadcast) | three distinct registers |
| Acoustic conditions | studio-clean, no noise | YODAS family (compression, room tone, background music), MediaSpeech | the noise itself is a diversity axis |
| Text domain | literature, pre-20th-century prose | YTC and YouTube (news, tutorials, gaming, vlog), CIEMPIESS telephone, CV read sentences | text domain drives the G2P hard cases |
| Accent and region | mostly peninsular Spanish, standard French | YODAS (natural regional mix), African-accented French, and (rejected) regional Spanish SLRs | for Spanish this axis is largely blocked by licenses |
| Prosody and emotion | flat narrative prosody | YODAS in-the-wild, dialogue views in Emilia2 (NC) | partial coverage only |
| Non-speech events | none | YODAS (occasional), Att-HACK (rejected for training) | weak axis |

Which candidates complement rather than duplicate:

- Duplicates (do not count as scale): CML-TTS (MLS derivative), MLS dev/test
  slices, LibriTTS-R (en only), Emilia original (NC anyway).
- Complements: YODAS v3 and yodas-granary (conversational, noisy, many
  speakers), VoxPopuli (Meta CC0 tag plus EP attribution conditions, formal political register, accent variety),
  MediaSpeech (broadcast), Common Voice via mirror (crowd, short read
  sentences), M-AILABS (different voices and older books, permissive license),
  African Accented French (accent, Apache-2.0).
- Partially complement: Emilia-YODAS fr (conversational, in-the-wild, but no
  Spanish and no speaker metadata in the same quality as a diarized corpus).

The pattern is clear: for Spanish the whole answer is YODAS-family plus
VoxPopuli, and for French it is YODAS-family plus VoxPopuli plus
Emilia-YODAS. Everything else is volume that does not change the distribution.

## 5. Ranked shortlist

### 5.1 Spanish

| Rank | Corpus | Why | Acquisition path | Risk |
|---|---|---|---|---|
| 1 | YODAS v3 es | largest, newest, in-the-wild conversational, word-level timestamps for 95% of transcripts, 48 kHz source | `hf download espnet/yodas3.1 --repo-type dataset --include "data/es/*"` (anonymous, ungated); metadata parquet first, audio tars streamed per shard | file-level language IDs mislabel sentences; 25% of segments lack transcripts; needs the full Emilia-style filter (DNSMOS, ASR agreement, duration, dedupe, per-sentence language id) |
| 2 | YODAS-Granary es | audio already embedded and segmented (16 kHz), NeMo-quality-filtered, 3.02 TB | `hf download espnet/yodas-granary --repo-type dataset --include "data/es000/*" "data/es100/*"` | 16 kHz ceiling, so it must be resampled up and re-encoded, which the project's 24 kHz codec path prefers to avoid |
| 3 | VoxPopuli es (with Granary pseudo-labels) | Meta CC0 tag plus EP attribution conditions, ~21.4k h of parliamentary speech, a register we do not have, natural accent mix | audio from `dl.fbaipublicfiles.com/voxpopuli`, labels from `nvidia/Granary` manifests `es/voxpopuli/*`; carry source URLs from the upstream annotation TSVs | formal register is itself narrow; crosstalk and non-speech events need filtering |
| 4 | Common Voice es (validated) | CC0, crowd read sentences, hard text forms, many speakers | third-party mirror: `fsicoli/common_voice_22_0` (ungated HF) or the Kaggle CV-24-es dump; sample-verify against published CV stats before use | mirror provenance; flat audio quality; the project already flagged this class as needing sample verification |
| 5 | M-AILABS es | BSD-3-style permissive license, 108 h, 21 speakers, public-domain LibriVox books, includes Latin-American Spanish voices | anonymous HTTPS from the `imdatceleste/m-ailabs-dataset` mirror | audiobook domain again, so scale value only, and small |
| 6 | MediaSpeech es | CC-BY-4.0 broadcast news, 10 h | anonymous HTTPS `openslr.org/108` ES.tgz | 10 h only; use as broadcast supplement and eval domain, not as scale |

### 5.2 French

| Rank | Corpus | Why | Acquisition path | Risk |
|---|---|---|---|---|
| 1 | YODAS v3 fr | same as Spanish, 2.0 TB | `hf download espnet/yodas3.1 --include "data/fr/*"` | same as Spanish |
| 2 | YODAS-Granary fr | embedded audio, filtered | `hf download espnet/yodas-granary --include "data/fr000/*" "data/fr100/*"` | 16 kHz ceiling |
| 3 | Emilia-YODAS fr | CC-BY-4.0, 7.4k h, in-the-wild podcasts and talk shows, Emilia-Pipe annotations already computed (DNSMOS, duration, speaker) | ungated mirror `TTS-AGI/emilia-yodas` (cc-by-4.0), tars under `FR/` | third-party mirror of a gated original; the source repo's own terms put Emilia under CC-BY-NC and Emilia-YODAS under CC-BY, so the mirror's clean tag needs a note against the upstream terms |
| 4 | VoxPopuli fr (with Granary pseudo-labels) | Meta CC0 tag plus EP attribution conditions, ~22.8k h, formal political register | `dl.fbaipublicfiles.com/voxpopuli` plus `nvidia/Granary` manifests `fr/voxpopuli/*`; carry source URLs from the upstream annotation TSVs | formal and narrow; crosstalk |
| 5 | Common Voice fr (validated) | CC0, crowd, largest validated CV volume of the two languages (1116 h) | mirrors: `fsicoli/common_voice_22_0` or Kaggle CV-27-fr dump | mirror provenance, sample verification |
| 6 | African Accented French (SLR-57) | **Apache-2.0**, 22 h, accent diversity, transcripts for all | anonymous HTTPS `openslr.org/57` | tiny; accent niche may or may not match the product |
| 7 | M-AILABS fr | permissive BSD-style, 190 h | GitHub mirror / Edinburgh DataShare | audiobook domain again |
| 8 | MediaSpeech fr | CC-BY-4.0 broadcast, 10 h | anonymous HTTPS `openslr.org/108` FR.tgz | tiny |

### 5.3 What is deliberately not on the shortlist, and why

- Emilia (original, 101.7k h): CC-BY-NC-4.0. Never in a training chain.
- Emilia2 (229k h): CC-BY-NC-4.0 and ModelScope-only. Research-only at best.
- Granary-v2: cc-by-sa-4.0 component. Out until separable per source.
- CML-TTS: MLS derivative, no new distribution.
- TEDx Spanish, Att-HACK, regional Spanish SLRs: NC / ND / SA.
- CIEMPIESS: license not yet verified; candidate until the license text is read.

## 6. Drafted provenance-register rows

These are drafts for the register, not register edits. The register itself is
not modified by this research task.

| Dataset | Lang | License | Hours | Speakers | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|---|
| YODAS v3 (`espnet/yodas3.1`, card rev 2026-12-04) | es/fr/100+ | CC-BY-4.0 on the HF card; upstream videos originally CC-BY-3.0 | 1.1M h total; es 3.6 TB, fr 2.0 TB of shards | thousands, file-level ids | ~75% with segment transcripts, 95% of those word-level timestamps, ~60% of non-English with English translation | candidate | Largest 2026 open option and TTS-targeted. Anonymous HTTPS, ungated. Language IDs are file-level, so per-sentence language id is a required filter. 48 kHz source. docs/research/2026-12-23-corpus-scale-landscape.md |
| YODAS-Granary (`espnet/yodas-granary`) | es/fr +21 | CC-BY-3.0 (card) | es 3.02 TB, fr 1.39 TB of shards (HF API tree, 2026-12-23) | thousands | Whisper-large-v3 two-pass with language-ID verification, hallucination and length filtering, NeMo curation | candidate | Audio embedded in parquet, so it is directly consumable headlessly. 16 kHz ceiling is the main friction against the project's 24 kHz path. Same family as YODAS v3 with no overlap in crawled videos. |
| VoxPopuli (upstream) + Granary pseudo-labels (`nvidia/Granary` manifests) | es/fr +21 | Meta CC0 tag plus EP attribution conditions for the audio data; manifest repo cc-by-4.0 | unlabelled es 21.4k h, fr 22.8k h; transcribed es 166 h, fr 211 h | es 305, fr 534 transcribed speakers | manual transcripts for the small transcribed part, Whisper pseudo-labels via Granary for the rest | candidate | The largest permissive parliamentary source in this landscape, but not pure CC0 in practice because the upstream license line points to the EP legal notice. Adds formal political register and a natural accent mix. Anonymous HTTPS. No NC, SA or auth wall. Attribution requires the upstream annotation TSVs because HF parquet rows lack session ids. |
| Emilia-YODAS via `TTS-AGI/emilia-yodas` | fr (no es) | CC-BY-4.0 (mirror card); upstream gate text puts Emilia-YODAS under CC-BY | fr 7.4k h (subset of the 114k h) | thousands | Emilia-Pipe annotations: source separation, diarization, VAD segmentation, ASR, DNSMOS filter | candidate, mirror provenance noted | Third-party mirror of the gated upstream repo. Only the YODAS subset, which is the CC-BY half. No Spanish. |
| Common Voice validated via third-party mirror | es/fr | CC0 for the recordings and transcripts | es 458 h, fr 1116 h validated | crowd, thousands | crowd-validated read sentences | candidate, mirror provenance noted | Mozilla serves CV only through Mozilla Data Collective since Oct 2025; the official HF repos are README stubs (verified 2026-12-23). Any use goes through an ungated third-party dump and needs the sample-verification step the data plan defines. |
| M-AILABS es_ES / fr_FR | es/fr | M-AILABS License (data-specific BSD 3-Clause) | es 108 h 34 m, fr 190 h 30 m | es 21, fr not stated | LibriVox / Project Gutenberg public-domain text, per-clip transcripts | candidate | Permissive license, no auth wall, anonymous HTTPS. Audiobook domain, so it adds speakers and books rather than register. |
| MediaSpeech (OpenSLR SLR-108) | es/fr (+ar, tr) | CC-BY-4.0 (OpenSLR resource page) | 10 h per language | n/a | manually transcribed YouTube media speech | candidate | Broadcast/news register, the one domain nothing else in the permissive set provides. Anonymous HTTPS, small. |
| African Accented French (OpenSLR SLR-57) | fr | Apache-2.0 (OpenSLR resource page) | ~22 h | n/a | transcripts for all recordings | candidate | Permissive and accent-diverse. Small. |

## 7. Open questions and what this does not answer

- Per-language hour and speaker counts for YODAS v3 es and fr are not published
  per language on the card; the per-language byte sizes (es 3.6 TB, fr 2.0 TB)
  were measured from the HF API tree on 2026-12-23 and are a proxy, not hours.
- The Granary-v2 source decomposition (which part is the cc-by-sa-4.0
  component, and whether it is separable) is unresolved and decides whether
  v2 is usable at all.
- Granary-HiFi carries `openmdw-1.1`, which is neither CC nor Apache/MIT. Its
  license text has not been read; until it is, it is a candidate, not an
  accepted row.
- CIEMPIESS releases (especially `tele_con_ciencia`, a telephone-conversation
  corpus) have unverified licenses; telephone conversation would be a genuine
  conversational-register addition for Spanish if the license allows training.
- The es-specific large-scale permissive gap is real: with Emilia and Emilia2
  both NC and Spanish absent from Emilia, YODAS v3, YODAS-Granary and
  VoxPopuli are effectively the whole option set for Spanish scale. If the
  project needs more Spanish than those provide, the mitigations are (a)
  accept the natural regional mix inside them, (b) revisit the SA regional
  Spanish corpora only with a legal opinion, or (c) generate synthetic speech
  over diverse text, which does not fix the diversity axis, only the coverage.
- Filtering cost is unquantified here. The Emilia-style filter stack (DNSMOS,
  ASR agreement, duration bounds, language id, dedupe) has to run on terabytes
  before a shard exists. That is a kernel-side job and belongs to the shard
  planning, not to this document.
- Whether Common Voice mirrors survive the sample-verification gate is
  unknown; the data plan's escalation trigger (mirror bytes failing
  verification against published CV stats) still applies.
