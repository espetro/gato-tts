# Multilingual data plan: provenance-verified corpora and shard prep for es/fr/de/ko

2026-12-22. Owner: multilingual-data-shards worker. Scope: per-language corpus
verdicts, shard tooling, eval normalization inventory, and the remote
download+shard-build execution plan. Nothing here downloads corpora to the Mac
(AGENTS.md rule 6); downloads and shard builds run in CPU-only kernels.

## 1. Corpus verdicts (first-choice verification)

The provenance register's first choice is Common Voice validated (CC0). Verified
state of that path 2026-12-22:

- **Source is auth-walled.** Since October 2025, Mozilla serves Common Voice
  exclusively through Mozilla Data Collective (login + terms acceptance). The HF
  repos confirm it: `mozilla-foundation/common_voice_17_0` is a README-only stub
  whose description says "Effective October 2025, Mozilla Common Voice datasets
  are now exclusively available through Mozilla Data Collective"; later
  releases return auth errors. No headless path exists: no parquet converts, no
  datasets-server content, no anonymous bucket. The auth needed is a Mozilla
  account + accepted dataset terms + a browser session cookie; presenting that
  from a kernel would mean exporting a personal session credential into a third
  party's VM — not done.
- **Kaggle mirrors exist and are the practical headless path.** They are
  third-party dumps of validated clips, unvetted by Mozilla; provenance risk and
  mitigations in §1.6.
- **Live per-language validated volume** (commonvoice.mozilla.org API,
  2026-12-22): de 1,395 h, fr 1,116 h, es 458 h, **ko 2.6 h**.

| Lang | First choice (register) | Verdict | Fallback (documented, register row) | Verdict |
|---|---|---|---|---|
| es | Common Voice validated (CC0) | Auth-walled; use Kaggle mirror `eduardonacimientog/common-voice-24-es` (CV 24.0 dump, 52 GB) mounted as kernel input, or MLS | MLS Spanish, OpenSLR-94, CC-BY-4.0 | **Clean headless path**: anonymous HTTPS `https://dl.fbaipublicfiles.com/mls/mls_spanish_opus.tar.gz` (14 GB opus / 50 GB flac), ~1.0k h read audiobook speech |
| fr | Common Voice validated (CC0) | Auth-walled; mirrors `huguesfarthouat/common-voice-scripted-speech-27-0-french` (CV 27.0, 31 GB) or `fredrelec/common-voice-french-21-0-2025` (CV 21.0, 30 GB) | MLS French, OpenSLR-94, CC-BY-4.0 | Clean headless path: `mls_french_opus.tar.gz` (16 GB opus / 61 GB flac), ~1.0k h |
| de | Common Voice validated (CC0) | Auth-walled; mirror `rahulbhalley/common-voice-german` (27 GB, 2021 — old release, prefer CV via browser-auth upload if mirror vintage matters) | MLS German, OpenSLR-94, CC-BY-4.0 | Clean headless path: `mls_german_opus.tar.gz` (29 GB opus / 115 GB flac), ~2.0k h |
| ko | Common Voice validated (CC0) | **Rejected as first choice for volume**: 2.6 h validated site-wide is not trainable. Mirror `kimgeunyong/common-voice-scripted-speech-25-0-korean` (CV 25.0, 219 MB) usable only as eval supplement | Zeroth-Korean, OpenSLR-40, CC-BY-4.0 | **Clean headless path** (license verified 2026-12-22 on the [OpenSLR page](https://www.openslr.org/40/)): `https://storage.googleapis.com/zeroth_project/zeroth_korean.tar.gz`, 51.6 h train + 1.2 h test, 105 speakers, read sentences |

Register updates implied (worker does not edit the register; coordinator/user):
- `zeroth-korean` row "check per subset" resolves to **CC-BY-4.0, single
  tarball, anonymous GCS** — same attribution class as MLS.
- `Common Voice (validated)` row: add the live volume numbers (de 1,395 h,
  fr 1,116 h, es 458 h, ko 2.6 h) and the mirror list; ko drops from first
  choice for training volume, stays for eval coverage.

### 1.6 Mirror provenance caveats (apply to every Kaggle CV mirror)

1. Mirrors are third-party re-uploads; Mozilla did not vouch for them.
   Mitigation: kernel smoke step prints corpus release markers (version file,
   TSV row counts); sample-compare a few clip hashes against the CV 21/24/27
   totals where published.
2. CC0 terms attach to the recordings/transcripts; redistribution is allowed,
   so a mirror is license-legal if bytes are faithful. Attribution is still
   recorded in the shard provenance sidecar (register policy: CC0 preferred,
   attribution machinery kept anyway).
3. MLS/Zeroth are CC-BY-4.0: usable in training chains with attribution, per
   the 2026-12-22 licensing directive; CC0 CV stays preferred wherever volume
   allows — which is all of es/fr/de but **not** ko.

## 2. Shard tooling (`training/shardprep.py`, generalized)

The pilot's LibriSpeech-en path is preserved byte-for-byte in behavior; the
module now has a `CorpusSpec` registry keyed by (corpus, lang) with per-corpus
indexers and two kernel-side build paths:

- `build_shard_streaming` — two-pass tar.gz streaming (index transcripts, then
  walk seeded candidates, probe durations from member bytes, extract only
  selected clips). Disk stays ~archive + shard. Used for MLS and Zeroth.
- `build_shard_from_extract` / `build_shard` — extracted or mounted trees
  (LibriSpeech pilot, Common Voice mirror dirs).
- `build_shard_reservoir` — single-pass streaming for corpora that do not fit
  the kernel disk: the corpus is read straight from the HTTP response and the
  shard is sampled while it passes (reservoir sampling, algorithm R), so
  nothing but the shard itself lands on disk. Used for MLS German, whose
  ~29 GB tarball does not fit the 21.0 GB kernel disk; see
  docs/research/2026-12-22-shard-reservoir-de.md.

Properties: selection is seeded and deterministic (same inputs → same shard,
verified by test); output is the upstream pocket-tts manifest schema
(`{"path","duration","transcript"}` JSONL) plus a new
`shard_manifest.provenance.json` sidecar (corpus, release, license, seed).
Layouts verified against upstream recipes: MLS `<split>/transcripts.txt` +
`audio/<spk>/<book>/` ([lhotse mls recipe](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/mls.py)),
Zeroth `<part>/<script>/<reader>/*.flac` + `<reader>_<script>.trans.txt`
([espnet data_prep.sh](https://github.com/espnet/espnet/blob/master/egs2/zeroth_korean/asr1/local/data_prep.sh)),
Common Voice `validated.tsv` + `clips/`.

Tests: `training/tests/test_shardprep.py` — 20 tests, all green locally,
synthetic audio + synthetic tarballs only (no corpus bytes on the Mac).

## 3. Eval-side inventory

### 3.1 What happens to es/fr/de/ko rows today

`eval/ttseval/score.py`: v3 normalizes **English only**; es/fr/de/ko fall back
to v1 (NFC, lowercase, punctuation stripped). Verified 2026-12-22:

```
es |v1: el total es 1 247 unidades a 38 5 euros   (v3 identical)
de |v1: die bestellung umfasst 1 247 artikel      (v3 identical)
ko |v1: 총 주문량은 1 247개입니다                  (v3 identical)
en |v1: the total is 1 247 units at 38 5 euros
 en|v3: the total is 1247 units at 38.5 euros     <- spoken/written alignment
```

So the v3 gains (number normalization, digit-run policy, decimal handling)
apply only to en. Korean scores as CER (space-stripped), es/fr/de as WER.

### 3.2 Per-language normalization gaps (eval work, separate from shards)

| Lang | Gaps in v1 fallback | Suite coverage that exposes them |
|---|---|---|
| es | Thousands separator is `.` and decimal is `,` (inverse of en): "1.247" → tokens `1 247`, "38,5" → `38 5` — same mutilation v1 has for en; no number-word↔digit alignment; € symbol stripped | es-numbers-001/002 (decimal-comma prices, dotted thousands) |
| fr | Same separator inversion; apostrophes preserved (good for elisions) but no number alignment; currency | fr numbers/currency rows |
| de | Same separator inversion; ß/umlauts preserved by NFC+lower; no number alignment | de numbers/currency rows |
| ko | CER primary (good); digits vs Korean number words unaligned; postpositions (개, 명, 시) attach to digit tokens; Hanja rare | ko numbers/dates rows (native-format dates `2027년 3월 3일 오전 9시 45분`) |

Recommendation for the eval backlog: a multilingual normalization v4
(es/fr/de number/decimal-comma alignment; ko digit+particle handling) is a
versioned artifact change under AGENTS.md rule 4 — needs its own migration
note and re-baseline; it is deliberately NOT bundled into this shard task.
The gate thresholds for multilingual rows should be set with v1 behavior in
mind until v4 lands.

### 3.3 Hard-text suites

Suites for es/fr/de/ko already exist (14 utterances each; en has 20): all 13
categories covered, with double weight on numbers (all languages) and dates
(es, ko). Categories: numbers, dates, currency, ordinals, urls, emails,
phones, abbreviations, homographs, names, longform, punctuation, codemix.
Gaps worth an append-mostly addition later: es/fr/de have 1 dates row vs
en/ko 2; no language-specific phenomena beyond the shared taxonomy (es
inverted punctuation ¿¡, de compound nouns, fr liaisons/elisions, ko
honorifics/particles) — propose new ids, never edits (rule 5).

## 4. Ordered execution plan (remote, CPU-only)

All steps are Kaggle CPU kernels (free quota, no GPU). One active session at a
time per the autonomy policy.

1. **Proof kernel (packaged with this doc):** `ops/kaggle/shard_kernel_es/` —
   downloads MLS Spanish opus (14 GB) via anonymous HTTPS, streams two-pass,
   builds a 320-clip shard + provenance sidecar, saves to kernel output.
   Expected wall time ~30–45 min (mostly the download). Validation: manifest
   row count, duration bounds, transcript spot-check in es, provenance sidecar
   license field.
2. **Mirror-path spike for es:** mount `eduardonacimientog/common-voice-24-es`
   as kernel input, index `validated.tsv`, build the same-shape CC0 shard,
   sample-verify against published CV 24.0 es stats. Decides CV-mirror trust
   for the rest.
3. **fr + de shards:** MLS fr/de kernels identical to (1) with the registry
   key swapped (MLS de is 29 GB opus — confirm Kaggle disk headroom; drop to
   flac-partial streaming if the VM disk is tight). CV-mirror shards follow
   step-2's verdict.
4. **ko shard:** Zeroth-Korean kernel (small, ~7 GB tarball) + CV-ko mirror
   clip supplement for eval diversity.
5. **Handoff:** shard directories uploaded as a private Kaggle dataset
   (`tiny-tts-shards-es-fr-de-ko`), provenance sidecars included; eval audio
   coverage work (multilingual eval clips from the same shards) is the
   backlog's eval-audio item.

Escalation triggers preserved: any Kaggle account warning/captcha, or mirror
bytes that fail sample verification against published CV stats.

## 5. Licensing summary (no surprises beyond the known CC-BY class)

- MLS es/fr/de and Zeroth-ko: CC-BY-4.0, attribution machinery required in any
  shipping chain (same class as the accepted LibriSpeech pilot row; register
  notes cover it).
- Common Voice: CC0 (recordings + transcripts) — the preferred class, hence
  first choice; its only problem is access, not license.
- No GPL/NC/SA candidate entered the picture; KsponSpeech stays research-only
  per its unresolved research license; KSS stays rejected (CC BY-NC-SA).
- One item to register: the CV Kaggle mirrors add a *provenance fidelity*
  (not license) risk — third-party bytes needing sample verification.

## Verification addendum 2026-12-22 eve: zeroth layout indexer-compatible

Downloaded the first 20MB of the canonical OpenSLR-40 tarball and inspected:
layout `test_data_01/003/149/149_003_2332.flac` + `149_003.trans.txt` holding
`<stem> <text>` lines whose ids match audio stems exactly — the transtxt
indexer resolves by stem equality, so indexing is compatible with no code
change. Sample transcript lines are fully verbalized Korean (digits spelled
out: "삼십 일 일" for 31st), matching the training-format consistency the
pocket number-void analysis demands. One structural note: test split precedes
train in tar order; seed-0 selection mixes both — acceptable for proof shards,
revisit at scale-up if split purity matters.
