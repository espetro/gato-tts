# Data lanes adversarial POVs: collection, mining, cleaning

2026-12-24. Research worker. Doc-only: nothing here is downloaded, trained or
registered as accepted. Every claim was checked against a primary source on
2026-12-24: archive.org AdvancedSearch/metadata API probes (queries reproduced
inline), Hugging Face dataset API `cardData.license` fields, publisher terms
pages (voanews.com, aihub.or.kr), or the corpus landscape doc
(`docs/research/2026-12-23-corpus-scale-landscape.md`) and media-lanes doc
(`docs/research/2026-12-24-scaled-dataset-media-lanes.md`) where they already
settled a lane. Lanes already adjudicated there (YODAS family, VoxPopuli,
Emilia family, Granary family, MLS, M-AILABS, MediaSpeech, Common Voice,
regional-Spanish SLRs, CIEMPIESS) are not re-litigated; this note covers the
lanes that doc did not: dubbed PD film/TV, USAGM broadcasters, FSI courses,
English spontaneous/large corpora, small permissive read-speech sets, word/
sentence-level Wikimedia and Tatoeba audio, religious free-audio, Korean
government sets, and the mining/cleaning process itself.

The frame: for every lane the strongest case AGAINST it is stated first, then
the use-case-adjusted verdict. "Adjusted for our use case" means the lane is
assigned to the job it can actually do (training scale, training supplement,
eval slice, frontend/G2P reference, or rejected), not the job its headline
hours suggest.

## 1. Dubbed TV/film in public domain / webarchive — CLOSED for training

This was the explicit ask. The evidence says the lane is empty for our
languages, and the legal structure explains why.

### 1.1 What the archive.org probes found (2026-12-24)

- `collection:feature_films AND licenseurl:* AND language:(spanish OR french
  OR german)` -> **43 items**. The sampled items are silent films
  ("French intertitles"), shorts, CC BY-NC-SA items, and one English film with
  French subtitles. No dialogue speech in es/fr/de.
- `mediatype:movies AND language:(spanish OR french OR german) AND
  licenseurl:*` -> es 7,291 / fr 540 / de 17,736 hits, but the top results are
  `archiveteam_videobot` live-TV rips whose `licenseurl` is the broadcaster's
  impressum page (e.g. `http://austria24.tv/impressum/`) — a website contact
  page, **not a content license**. The next block is `opensource_movies` and
  `rompeviento_tv` items under CC BY-NC-ND / BY-NC-SA. No permissive dialogue
  corpus.
- `opensource_movies` license histogram (200-item sample per language):
  es NONE 107, CC0 32, NC-ND ~35, rest NC/SA; fr NONE 132, PDM 17, NC-ND 11;
  de NONE 157; ko NONE 196/200. The permissive trickle is unverified content
  (shorts, music, demos), not a corpus.
- `collection:classic_tv AND licenseurl:* AND language:(es/fr/de)` -> 3 items,
  all Arte documentaries under CC BY-NC-SA.
- `collection:oldtimeradio AND language:(es/fr/de)` -> 0.
- Korean movies with any license tag: 32 items, all NC-ND/NC-SA/CC0 fan-sub
  rips; the one CC0 item is a Russian-subtitled drama episode whose language
  metadata says "Korean" — exactly the metadata-unreliability failure mode.

### 1.2 The legal case against, independent of the metadata

1. **Foreign dubs are derivative works.** A Spanish dub of a public-domain
   American film is a separate copyrighted work owned by the dubbing company.
   The underlying film being PD does not free the dub. This kills the intuitive
   "PD movie + foreign dub = free es speech" idea unless each dub is itself
   PD/CC, which requires per-item archaeology.
2. **URAA restoration.** US copyright in foreign works was restored in 1996
   for works still under copyright in their home country. Most foreign films
   that look "old enough" are still copyrighted in the US. The 563 unlicensed
   es/fr/de `feature_films` items are mostly 1930s-40s German documentaries —
   silent or narrated, dubious URAA status, and the wrong speech register.
3. **The 1930s "Hollywood Latin-language versions" niche is real but
   unlicensed.** Warner/MGM/Universal shot Spanish/French/German versions of
   some films in the early 1930s. Some are PD by non-renewal, but none surfaced
   in the license-tagged IA probes, and finding them means per-item copyright
   research, not corpus mining.
4. **Register mismatch even if found.** Studio-era dialogue is projected,
   overlapped, and noise-bed-heavy — the worst distribution match for a
   modern conversational TTS, and exactly the class the es conditioning
   incident showed narrows the output distribution.

### 1.3 Verdict (revised 2026-12-24, see §16)

**REJECTED for training under the pre-amendment license gate.** No bounded
probe is justified beyond a metadata-only search for `"spanish version"`/
`"french version"` titled items in `feature_films` (one hour, no downloads).
Do not spend STT budget here. The lane stays closed unless a specific
PD-titled item appears.

**Revised by the 2026-12-24 user directive (§16):** unlicensed archive.org
items are now admitted as the `unlicensed` carve-out tier, so this lane
reopens as a probe: the 563 unlicensed es/fr/de `feature_films` items and the
opensource_movies NONE-license dialogue trickle become candidates pending
per-item content verification (dialogue speech, not silent/intertitle). The
legal analysis in §1.2 still stands as risk documentation for the carve-out:
foreign dubs remain derivative works, and URAA restoration means "unlicensed"
here means "no license tag", not "public domain".

**E2b probe result (2026-12-24, media-lanes note §E2b):** the reopened lane
works as designed. 22 unlicensed es/fr/de items through dual-ASR gating:
de 6/7 accept-tier, es/fr ~2/7-8 accept after the gate caught en/fr/Quechua
language mislabels, a silent film and sparse-dialogue items. Viable as
carvable `unlicensed`-tier augmentation, strongest for de, not a scale lane.

## 2. USAGM broadcasters (VOA, RFA) — ko candidate, es/fr dead, de nothing

### 2.1 VOA: public domain confirmed, Korean service live

voanews.com terms (fetched 2026-12-24, `/p/5338.html`): "All text, audio and
video material produced exclusively by the Voice of America is in the public
domain," with an explicit exclusion for AFP/AP/Reuters third-party material.
This is the cleanest government-broadcaster license found in this pass.

- **VOA Korean is live** (voakorea.com, checked 2026-12-24): text articles,
  VOD, radio programs, and podcasts ("VOA 팟캐스트", "VOA 매일영어 플러스").
  News read speech, PD, with article text as backing.
- **VOA Spanish and VOA French are defunct** (both hosts fail to resolve,
  2026-12-24). Their audio survives only in the Wayback Machine — a bounded
  CDX probe could estimate recoverable hours, and PD status carries over
  because the content was VOA-produced. Extraction from Wayback is fragile
  (m3u8 segment replay); treat as a probe, not a plan.
- **No VOA/German service exists.** RFE/RL covers neither de nor our es/fr.

### 2.2 The adversarial case

1. **Article text is edited copy, not a verbatim transcript.** VOA articles
   are rewritten for the web; the audio is the broadcast. Every clip needs the
   dual-STT validation lane (backing-vs-STT CER) before admission — same
   machinery as the archive.org film probe.
2. **Speaker diversity is near zero per service.** One anchor per language
   service. This is a single-voice-per-language corpus: fine as a register
   supplement, useless for the speaker-diversity axis that the es incident
   said matters.
3. **News register is narrow** (politics, North Korea, US affairs). It is a
   genuine register addition (broadcast news, clean studio) but not
   conversational diversity.
4. **RFA is NOT verified PD.** rfa.org/korean exists and has audio+text, but
   RFA's terms were not found to state public-domain status; USAGM grantees
   may retain copyright. Default: assume copyrighted, do not touch without a
   terms read.
5. **Archive depth unknown.** voakorea.com surfaces recent items; the deep
   archive (VOA Korean broadcasts since the 1950s) lives in VOA archives /
   Wayback. Hours-per-day yield is unmeasured.

### 2.3 Verdict

**ko: candidate, bounded probe (E5).** Harvest 20 recent voakorea.com items
with audio, measure text-audio alignment and hours/day, then decide. PD status
is the best found for any ko real-speech source. **es/fr: probe-only via
Wayback (E6).** **de: nothing.** RFA: rejected pending terms.

## 3. FSI/DLI language courses — PD, fragmented, drill-format

### 3.1 What exists

- IA `creator:("Foreign Service Institute") AND mediatype:audio` -> 154 items.
  Korean: 2 audio items + student text, both marked public-domain
  (`FSIKoreanBasicCourseVolume1Unit02`, `FSIKoreanBasicCourseVolume2Unit30`,
  `Fsi-KoreanBasicCourse-StudentText`). Spanish: ~12 items (Basic Course
  volumes/units, FAST course, Programmatic course) with PD marks and PD
  student texts. French: ~11 items (Basic Course Revised, FAST, phonology).
  German: 2 audio items + student texts. Coverage is **unit-fragmented** —
  uploads are individual units, not complete courses.
- Complete FSI courses (audio + student manuals with dialogues/drills) exist
  off-IA (Live Lingua and similar mirrors). FSI materials are US-government
  works; the IA PD marks are consistent with that, but a complete-course
  source needs its own provenance check.

### 3.2 The adversarial case

1. **Drill format is the opposite of conversational speech.** "Repeat after
   me" drills repeat the same sentence 3-5 times; single narrator; formal
   military register; dated audio (1960s-80s for Korean). Distribution
   mismatch is severe.
2. **Repetition poisons diversity metrics.** Deduping drill repetitions is
   mandatory or the shard looks bigger than it is.
3. **Transcript alignment is non-trivial.** Student manuals contain dialogues
   and drills as text; mapping manual pages to audio units is manual work.
4. **Korean course teaches formal polite speech (합쇼체) only** — narrow
   pragmatic coverage, though it matches a polite-product default.

### 3.3 Verdict

**candidate-small for ko/es/fr/de as pronunciation + eval supplement, not
scale.** The numbers/dates/minimal-pair drill content is exactly the hardtext
coverage the MLS shards lack. Requires: complete-course source verification,
dedupe of drill repetitions, and alignment work. Bounded metadata probe (E7)
before any audio moves.

## 4. English spontaneous/large corpora — mostly gated, SA or NC

Checked via HF API `cardData.license` + gated flags, 2026-12-24:

| Corpus | HF id | License (card) | Gated | Verdict |
|---|---|---|---|---|
| GigaSpeech | `speechcolab/gigaspeech` (+2) | apache-2.0 (card) | **auto** | blocked: gated, and the card's Apache grant cannot cover the underlying YouTube/podcast/audiobook audio — license of the audio itself is unstated. en-only anyway |
| SPGISpeech | `kensho/spgispeech` | other | **auto** | blocked: gated, license text unread |
| Earnings-22 | `anton-l/earnings22` (mirror) | **cc-by-sa-4.0** | no | **rejected: SA**; official NVIDIA repo not found on HF; `revdotcom/earnings22` has no license field |
| TED-LIUM | (LIUM distribution) | research terms | — | rejected pending terms; en-only; TED copyright |
| How2 | (How2 dataset) | unverified | — | en-only ~80 h instructional; low value even if clean |
| MuST-C | (LIUM) | research terms (TED-derived) | — | rejected for training; en-de/es/fr but TED copyright |
| CoVoST2 | `facebook/covost2` | **cc-by-nc-4.0** | no | **rejected: NC** |
| Rev16 | (Rev.com) | unverified | — | en-only; license unread; low priority |
| People's Speech | `MLCommons/peoples_speech` | mixed: cc-by-2.0..4.0 **and cc-by-sa-3.0/4.0**, with separable configs `clean`/`dirty` (CC-BY) vs `clean_sa`/`dirty_sa` (SA) | no | **candidate, en-only** — see below |

### 4.1 People's Speech adversarial read

The card (fetched 2026-12-24) says 30,000+ h of English, sourced from
archive.org (government proceedings, spoken histories, speeches), CC-BY-SA
and CC-BY 4.0. The configs separate cleanly: `clean`/`dirty` are the CC-BY
(non-SA) subsets, `clean_sa`/`dirty_sa` are ShareAlike and never enter the
training chain (same rule as Granary-v2). Config sizes: clean train 1,501,271
examples, dirty train 5,476,898 examples — hours not stated per config and
must be measured before any plan.

Against: (1) English only — zero help for es/fr/de/ko, our actual gaps;
(2) 16 kHz; (3) the card itself warns "background noise is not tolerable for
speech synthesis" for the dirty config; (4) the card admits "some
transcriptions are likely to be the output of automatic speech recognition
systems" — pseudo-labels needing the dual-ASR agreement lane; (5) legal/
government register is narrow; (6) same archive.org provenance family as our
film lane — cross-corpus dedupe required.

For: spontaneous formal speech (court, speeches, oral histories) is a
register neither YODAS-conversational nor LibriTTS-audiobook provides; the
CC-BY/SA split is already separable by config, which is cleaner than
Granary-v2.

**Verdict: en candidate-medium.** If pursued: harvest `clean` config only,
measure hours, dual-ASR agreement sample, dedupe vs YODAS/LibriTTS. Not on
the critical path (YODAS is the en scale lane); a supplement at most.

## 5. Small permissive read-speech sets

| Corpus | License (verified) | Hours | Lang | Adversarial note | Verdict |
|---|---|---|---|---|---|
| FLEURS (`google/fleurs`) | CC BY 4.0 (HF card) | ~12 h/lang (paper arXiv:2208.05247), 102 langs incl. all five | all 5 | already used in eval; tiny; read sentences | eval/hardtext audio (already); optional small training supplement |
| LibriTTS (`mythicinfinity/libritts_r` mirror; upstream OpenSLR-60/141) | CC BY 4.0 (card) | 585 h, 24 kHz, 2,456 speakers | en | same audiobook domain as LibriSpeech pilot; LibriTTS is derived from LibriSpeech — dedupe vs pilot shard required; adds speakers/volume, not register | en read-speech complement, candidate |
| VCTK (`CSTR-Edinburgh/vctk`) | CC BY 4.0 (HF card) | ~44 h, 109 speakers, studio | en | tiny; single-accent-ish | candidate-small |
| Thorsten-Voice (`Thorsten-Voice/TV-44kHz-Full`) | **CC0** (HF card) | ~10-24 h (unverified exact) | de | single speaker — zero diversity value for training; excellent single-voice reference | eval/reference voice; candidate-small |
| M-AILABS es/fr | BSD-3-style (landscape doc) | es 108 h, fr 190 h | es/fr | already shortlisted in landscape | unchanged |

None of these change the scale picture. FLEURS is the only one touching all
five languages, and it is eval-grade, not scale.

## 6. Word/sentence-level audio (Tatoeba, Lingua Libre, Spoken Wiki)

- **Tatoeba audio**: sentences are CC BY 2.0 FR (HF `Helsinki-NLP/tatoeba` is
  text-only, cc-by-2.0); user-contributed audio sentences exist on
  tatoeba.org but the audio license text was not retrievable (terms page
  returned HTTP 500 twice). Unverified.
- **Lingualibre**: site fetch returned empty; license text not read.
  Lingua Libre is word/phrase-level pronunciation recordings.
- **Spoken Wiki** (spokenwiki.org): site unreachable from this network;
  license unread. Article-level read speech.

**Verdict: none are training lanes.** Word/sentence-level audio is frontend/
G2P and eval material (number/date/minimal-pair coverage, accent probes), not
continuous-speech training data. Revisit only if a license text is read and a
specific eval gap is named. Lingua Libre is the strongest candidate of the
three for G2P eval because of its scale and language coverage.

## 7. Religious / free-audio (jw.org, Faith Comes By Hearing, LDS)

- **jw.org**: terms page returned HTTP 403. JW publications historically carry
  "you may copy and share" permissions, but those are non-commercial sharing
  grants, not training-chain licenses. Unverified -> rejected pending terms.
- **Faith Comes By Hearing** (free audio Bibles in many languages): terms not
  read; "free to download" is not a license grant. Unverified.
- **LDS Church media**: terms restrict reuse; not PD.

Common failure mode even if a license were found: single-narrator dramatic or
read scripture, religious register bias, and (for JW) an explicit
non-commercial sharing grant that fails the project's training-chain policy.
**Verdict: rejected pending terms; do not pursue.** If Korean real speech ever
needs a scripture-domain supplement, FCBH's Korean audio Bible is the only
plausible item and it needs a legal read first.

## 8. Korean government / research sets

- **AI Hub (aihub.or.kr)**: confirmed live 2026-12-24 with Korean speech
  datasets (오디오·텍스트 categories, e.g. transit trip-chain voice data,
  emotion-classification dialogue speech). This is the **best ko real-speech
  candidate found in this pass**: spontaneous telephone/conversation speech
  with transcripts, potentially hundreds to thousands of hours. Against:
  access requires a Korean account (phone verification) — a human action, not
  automatable; the 이용정책 (terms) page was not read, and AI Hub licenses are
  per-dataset; telephone speech is noisy and disfluent (filtering cost);
  spontaneous ko is exactly the register Zeroth/synthetic-ko lack, so the
  diversity value is real if the license allows training. **Verdict:
  candidate-blocked-on-access.** Escalate to user: account creation is a human
  step; before that, a metadata-only probe of dataset cards (hours, license
  field, transcript format) can run without an account.
- **KsponSpeech**: research license, commercial use unclear — stays
  research-only (register row exists).
- **ClovaCall**: research-release Korean call-center speech; license
  research-only. Rejected for training.
- **KSS**: already rejected (CC BY-NC-SA).

## 9. Podcast mining beyond PodcastFillers

Podcast Index exposes transcripts for a large share of episodes, but episode
audio licenses are overwhelmingly all-rights-reserved; CC-licensed podcasts
are the exception PodcastFillers already harvested. Mining "CC podcasts" via
Podcast Index + license filter would re-derive the PodcastFillers lane with
worse provenance hygiene. **Verdict: defer; no new lane.** The E1b diarization
blocker applies to any podcast lane regardless of source.

## 10. Synthetic / teacher lanes (adjusted)

Already covered in the landscape doc §3.5; adversarial additions from this
pass:

1. **License chain is three links, not one**: teacher weights + source text +
   voice consent. Qwen3-TTS (Apache-2.0) x public-domain/CC-BY text x our own
   consented voice is the only clean chain; any teacher with NC/SA terms
   contaminates everything downstream.
2. **Synthetic audio memorizes easier than real audio** — the wrong property
   when the measured failure is teacher-forcing memorization. Any synthetic
   expansion must be mixed with large noisy real corpora and re-gated with the
   permutation-loss check.
3. **Synthetic multiplies a text distribution, never a speaker/accent
   distribution.** It cannot fix the diversity narrowing the es incident
   measured; it can only cover hard text forms (numbers, dates, abbreviations).
4. **Published synthetic pipelines land at tens of hours**, not hundreds —
   voice-identity studies, not corpus-scale answers.

## 11. Process-level adversarial POVs (mining/cleaning)

These are the failure modes that survive even when every license is clean.

1. **licenseurl is not a license.** The archiveteam_videobot rows carry the
   broadcaster's impressum URL as `licenseurl`. Any IA mining that filters on
   "has licenseurl" imports copyrighted streams. The license gate must read
   the license TEXT per item, not the field's presence.
2. **Mirror bytes are third-party re-uploads.** Kaggle Common Voice dumps,
   `mythicinfinity/libritts_r`, `anton-l/earnings22` — the license attaches to
   the upstream corpus, and the mirror can drift, truncate or mislabel. The
   data plan's sample-verification step is the only mitigation; it must run
   before any mirror row is accepted.
3. **Pseudo-label circularity.** IA auto-ASR captions checked by whisper
   alone would be near-circular (same model family that likely generated
   them). The measured parakeet pair is same-family and optimistic
   (cross-CER 0.029-0.066 vs qwen3-asr 0.087 on the calibration slice). Rule:
   no corpus is validated by a single ASR family; backing-vs-STT and
   STT-vs-STT from independent families both required.
4. **Cross-corpus dedupe and speaker overlap.** MLS ⊂ CML-TTS ⊂ LibriTTS
   (same LibriVox readers); M-AILABS overlaps MLS books; YODAS / Granary /
   Emilia-YODAS may share YouTube videos. Mixing without audio-hash +
   transcript-hash dedupe triple-counts "diversity". Speaker overlap across
   corpora breaks the per-shard speaker-cap assumption (the same narrator in
   MLS and M-AILABS counts as two "speakers").
5. **Normalization drift.** Train transcripts are verbalized forms; eval
   normalization is versioned (v1/v3, multilingual v4 pending). A shard
   built against verbalizer v3 and evaluated under v4 invalidates
   cross-time comparison (hard rule 4). Pin the verbalizer revision in the
   shard provenance sidecar.
6. **Codec latent staleness.** Precomputed Mimi latents are tied to the codec
   revision; any codec update invalidates every latent cache. Pin codec
   revision in the sidecar and treat latent rebuilds as shard rebuilds.
7. **Eval contamination.** Corpus clips must be disjoint from hardtext-suite
   reference audio and from any eval voice. YODAS/People's Speech are
   web-scale; the chance of overlap with eval material is low but the check
   is cheap (audio-hash against eval references) and must run once per corpus
   family.
8. **Selection bias in shard builders.** Single-pass reservoir sampling
   (de shard) inherits corpus order; zeroth seed-0 mixes train/test splits
   (noted 2026-12-22); speaker caps can bias toward short-clip speakers.
   Report `balance_cap_relaxed` in the kernel marker (chore 16) and keep
   split purity for production shards.
9. **Language-ID contamination.** YODAS file-level language IDs mislabel
   sentences; code-switched clips (ko/en, es/en) are the norm in
   conversational corpora. Per-sentence language ID + code-switch filtering
   is a required stage, not a nice-to-have (landscape doc already says this
   for YODAS; it applies to every in-the-wild lane including VOA/RFA/AI Hub).
10. **Revision pinning.** HF repos mutate (YODAS card revs, Granary-v2
    2026-11, People's Speech configs). Pin dataset revisions in the
    provenance sidecar; a shard built from an unpinned repo is not
    reproducible.
11. **Alignment drift on noisy audio.** Word-level timestamps from Whisper on
    16 kHz sources, realigned to 48 kHz originals, drift at segment
    boundaries. Forced alignment on noisy in-the-wild audio fails silently
    (plausible wrong boundaries). Validate alignment CER on a sample before
    cutting training clips.
12. **Distribution-narrowing feedback loop.** Training on corpus C improves
    eval-on-C; the es incident showed exactly this (hardtext-es degraded while
    prose looked fine). Every corpus addition must be evaluated on suites it
    did NOT come from, and the permutation-loss gate re-run on mixtures.
13. **Diversity theatre.** Adding CML-TTS-style derivatives multiplies bytes,
    not coverage. Before any corpus enters a shard plan, state which diversity
    axis it moves (speaker count, register, acoustic conditions, text domain,
    accent, prosody) — if it moves none, it is scale theatre.

## 12. Adjusted-for-use-case summary

| Lane | Best use | Training? | Next step |
|---|---|---|---|
| Dubbed PD film/TV | — | no | closed; metadata-only title search at most |
| VOA Korean | ko news-register supplement | yes, after validation | E5 probe |
| VOA es/fr via Wayback | es/fr news supplement | maybe | E6 CDX probe |
| RFA | — | no | terms unread; assume copyrighted |
| FSI courses | ko/es/fr/de pronunciation + eval | supplement only | E7 metadata probe |
| People's Speech clean | en formal-spontaneous supplement | yes, en-only | measure hours + dual-ASR sample |
| GigaSpeech/SPGISpeech | — | blocked | license read (gated) |
| Earnings-22/CoVoST2/TED-LIUM/MuST-C | — | rejected | SA/NC/research |
| FLEURS | all-5 eval/hardtext audio | tiny supplement | already in eval |
| LibriTTS | en read-speech complement | yes, en-only | dedupe vs LibriSpeech pilot |
| VCTK | en small supplement | yes, tiny | — |
| Thorsten de | de single-voice reference | eval/reference | — |
| Tatoeba/LinguaLibre/SpokenWiki | frontend/G2P eval | no | license reads only if eval gap named |
| jw.org/FCBH/LDS | — | rejected pending terms | — |
| AI Hub Korean | ko spontaneous speech | candidate | escalate: account + license read |
| KsponSpeech/ClovaCall | — | research-only | — |
| Podcast Index CC mining | — | defer | E1b blocker applies |

## 13. Recommended bounded experiments (ordered, cheap first)

- **E5 VOA Korean probe** — 20 recent voakorea.com items with audio; measure
  text-audio verbatim-ness, hours/day, archive depth. Local, half day.
- **E6 Wayback VOA es/fr CDX probe** — query web.archive.org CDX for
  voaspanol.com/voafrench.com audio captures; estimate recoverable hours.
  Metadata-only, one hour.
- **E7 FSI complete-course probe** — locate complete FSI Korean/Spanish/
  French/German courses (Live Lingua, IA); estimate hours; check student-text
  alignment feasibility. Metadata-only, one hour.
- **E8 People's Speech clean-config measure** — HF API tree hours for
  `clean`/`dirty` configs; license decomposition note. Metadata-only.
- **E9 AI Hub metadata probe** — dataset cards for Korean speech sets
  (hours, license field, transcript format) without an account; then escalate
  account creation to the user.
- **E10 opensource_movies CC0/PDM dialogue probe** — 20 permissive-tagged
  items, verify content is dialogue speech. Only if E5-E9 all come back thin.

None of these block `shard-scale-up` (YODAS remains the scale lane). E5 and
E9 are the only ones that could change the ko picture; E6/E7 are es/fr/de
supplements; E8 is en-only.

## 14. Drafted provenance-register rows

Drafts only; the register is not edited by this note. Rows marked
"candidate" still need the license-text review and sample verification the
register policy requires.

| Dataset | Lang | License | Hours | Speakers | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|---|
| VOA Korean (voakorea.com) | ko | public domain (voanews.com terms, fetched 2026-12-24; AFP/AP/Reuters exclusion) | unmeasured | few anchors | article text (edited, not verbatim) + own dual-STT | candidate | PD confirmed; needs E5 probe + dual-STT validation; news register, low speaker diversity |
| VOA es/fr defunct services via Wayback | es/fr | public domain (same terms; VOA-produced) | unmeasured | few anchors | article text + own dual-STT | candidate, probe-only | hosts defunct 2026-12-24; Wayback extraction fragile; E6 CDX probe first |
| FSI language courses (Korean/Spanish/French/German Basic + FAST) | ko/es/fr/de | public domain (US gov works; IA items carry PD marks) | unmeasured, unit-fragmented on IA | 1-2 narrators | student manuals (dialogues/drills) | candidate-small | drill format, repetition dedupe mandatory, dated audio; pronunciation/eval supplement not scale |
| MLCommons People's Speech `clean`/`dirty` configs | en | CC-BY (non-SA configs; SA configs excluded) | unmeasured per config (card: 30k+ h total incl. SA) | many | existing transcripts, partly ASR-generated per card | candidate | en-only; 16 kHz; dirty config noisy; dual-ASR agreement sample required; dedupe vs YODAS/LibriTTS |
| FLEURS (`google/fleurs`) | all 5 | CC BY 4.0 (HF card) | ~12 h/lang | crowd | read sentences, expert+crowd | candidate | eval/hardtext audio (already in use); tiny training supplement at most |
| LibriTTS / LibriTTS-R | en | CC BY 4.0 (HF card; upstream OpenSLR-60/141) | 585 h, 24 kHz | 2,456 | LibriSpeech-derived publisher text | candidate | same audiobook domain as LibriSpeech pilot; dedupe vs pilot shard; en read-speech complement |
| VCTK (`CSTR-Edinburgh/vctk`) | en | CC BY 4.0 (HF card) | ~44 h | 109 | read sentences | candidate-small | studio quality; tiny |
| Thorsten-Voice TV-44kHz-Full | de | CC0 (HF card) | ~10-24 h unverified | 1 | read sentences | candidate-small | single speaker; eval/reference voice, not diversity |
| AI Hub Korean speech datasets | ko | per-dataset, terms unread (Korean) | unmeasured, potentially large | many | spontaneous speech transcripts | candidate-blocked | access requires Korean account (human step); license text unread; telephone speech quality |
| GigaSpeech / SPGISpeech | en | gated + license ambiguity | large | many | existing | rejected-for-now | gated:auto; card Apache grant cannot cover underlying audio; license read required before reconsideration |
| Earnings-22 / CoVoST2 / TED-LIUM / MuST-C / How2 / Rev16 | en (+de/es/fr for MuST-C) | SA / NC / research / unverified | large to small | many | existing | rejected | SA/NC/research-only or unverified; see §4 table |
| jw.org / FCBH / LDS audio | ko/es/fr/de +100 | terms unread / non-commercial sharing | unmeasured | 1-few | scripture read/drama | rejected pending terms | 403/unread; NC-ish grants fail training-chain policy |
| Tatoeba audio / Lingua Libre / Spoken Wiki | all | unverified (terms unread/unreachable) | sentence/word/article level | many | exact text | research-only pending license | frontend/G2P eval material, not training |

## 15. Open questions

- VOA Korean archive depth and hours/day yield (E5).
- Whether Wayback retains usable VOA es/fr audio and at what hour count (E6).
- Complete FSI course availability and alignment feasibility (E7).
- People's Speech per-config hours and the clean/dirty quality split (E8).
- AI Hub per-dataset license text and whether commercial training is allowed
  (E9 + user account).
- Whether any PD-titled "spanish/french version" film exists in `feature_films`
  (one-hour metadata search, no downloads).
- Lingua Libre / Spoken Wiki / Tatoeba audio license texts (only if a named
  eval gap justifies the read).

## 16. Policy amendment 2026-12-24 (user directive): archive.org unlicensed tier

After this note was written, the user directed: archive.org data may be used
unless it is licensed AGAINST the project; unlicensed items are used now,
labeled `unlicensed`, and carved out later if needed. Recorded in
docs/decisions.md (2026-12-24 entry) and docs/provenance-register.md (status
value + policy amendment 5).

Interpretation taken: licenses that prohibit our use (NC/ND/SA/GPL — the
"licensed against" class) remain excluded; only items with NO license tag
change status, from unusable to admitted-as-unlicensed. archiveteam_videobot
rows are explicitly NOT unlicensed: their `licenseurl` is a broadcaster
impressum page, and the underlying streams are broadcaster-copyrighted, so
they are treated as licensed-against by default.

What changes:

- §1 (dubbed PD film/TV) reopens as a probe under the unlicensed tier — see
  the revised §1.3.
- §13 experiment list gains priority for the archive.org unlicensed probes:
  the E2b ~20-item accept-rate probe (backlog item 18) now covers unlicensed
  es/fr/de dialogue items, and a new unlicensed-dialogue census (metadata
  only) should precede any STT spend. E2b RAN 2026-12-24 — results in
  docs/research/2026-12-24-scaled-dataset-media-lanes.md §E2b (de strong,
  es/fr gated by language mislabels); scale-up is E2c, gated on the
  `unlicensed` provenance field landing in shardprep.
- The carve-out obligation is mechanical: shard manifests must carry the
  unlicensed flag per row (provenance sidecar), so a later carve-out is a
  filter, not a rebuild. shardprep needs an `unlicensed` provenance field
  before any unlicensed-tier shard is built.
- Everything else in this note is unchanged: VOA/FSI/AI Hub/People's Speech
  verdicts stand, and the process-level POVs (§11) still bind — in particular
  'licenseurl is not a license' and per-item content verification.
