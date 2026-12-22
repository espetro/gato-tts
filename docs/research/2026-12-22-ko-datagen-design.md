# ko teacher-synthesis-to-manifest lane: design and build

Date: 2026-12-22. Builds the data-generation distillation lane decided in
`2026-12-22-distillation-pipeline-design.md` section 5B: scratch ko training
is ruled out (the 400k-step budget does not fit), so the ko path is to
synthesize Korean speech with the Qwen3-TTS teacher and train a
pocket-architecture student on teacher-generated audio. This doc answers
the four design questions with evidence, then describes what was built:
`training/ko_datagen.py` (the lane, unit-tested on CPU with mocks),
`ops/kaggle/ko_datagen/` (push-ready T4 kernel, assembled not pushed), and a
local CPU proof in `ops/probes/ko-datagen-proof-2026-12-22/`.

Inputs: shardprep manifest schema (`training/shardprep.py`), the shard
kernel's zeroth indexing (`index_transtxt_tree`, `build_shard_streaming`),
the es train kernel pattern (`ops/kaggle/es_train/kernel_template.py` via
`assemble.py`), the qwen3-tts baseline lane measurements
(`2026-12-22-qwen3-tts-baseline.md`), the verbalized-teacher probe
(`2026-12-22-verbalized-teacher-probe.md`), and the qwen-tts 0.1.1 package
API (`qwen_tts/inference/qwen3_tts_model.py` in the project venv).

## 1. Source texts: Zeroth-Korean transcripts, harvested in one pass

**Decision: zeroth-korean train transcripts are the text pool.** Hardtext-
style synthetic prompts are rejected.

Evidence:

- Distribution match is the whole point of distillation data. Zeroth
  transcripts are pre-verbalized conversational read Korean — the same
  text distribution the eventual ko student will see at inference, and the
  same corpus the real-speech shard kernels already consume
  (`zeroth_korean` registry row, `training/shardprep.py:113-123`,
  CC-BY-4.0, OpenSLR-40 anonymous HTTPS). The verbalized-teacher probe
  concluded ko raw input is already correct and zeroth-style transcripts
  are the reference shape (`2026-12-22-verbalized-teacher-probe.md`, ko
  verdict: neutral, raw is fine).
- Hardtext suites are adversarial eval items (digits, urls, phones), not a
  training distribution; synthesizing them would teach the student eval
  edge cases at the cost of prose. They stay eval-only.
- Extraction without the full audio corpus is possible and implemented:
  `ko_datagen.harvest_zeroth` streams the ~10.3 GB tarball once
  (`Content-Length: 10339720618`, measured 2026-12-22) and keeps only
  transcript members plus a reservoir sample of audio clips for voice
  refs. The archive never touches disk — the same contract as
  `shardprep.build_shard_reservoir`, which already proved a 29 GB MLS-de
  pass on this venue class. Transcript members are small; the in-memory
  text index for ~52 h of Korean is a few MB.
- Zeroth layout verified against the live tarball 2026-12-22:
  `<part>/<script>/<reader>/<reader>_<script>_<seq>.flac` audio with
  `<reader>_<script>.trans.txt` transcripts; parts include `test_data_01`
  (seen first in stream order) and train parts matched by prefix "train".
  Utterance id `149_003_2332` -> speaker/reader `149`.
- The ko shard kernel (`ops/kaggle/shard_kernel/build-ko`) is independently
  building the real-audio zeroth shard; the datagen kernel does not depend
  on its output — it re-derives texts and refs from the same tarball in
  one pass, so the two lanes can run in either order.

## 2. Voice/speaker diversity: clone refs harvested from zeroth readers

**Decision: N=12 distinct voices for the 320-clip shard, each a
voice-clone reference taken from a different Zeroth-Korean reader.**
CustomVoice presets are a documented fallback, not the primary path.

What qwen3-tts 0.6B offers (verified against the HF model cards and the
installed `qwen_tts` 0.1.1 API on 2026-12-22):

- `Qwen3-TTS-12Hz-0.6B-Base`: `generate_voice_clone(text, language,
  ref_audio, ref_text)` — clones any voice from a reference clip plus its
  transcript. This is the teacher the baseline lanes measured (ko CER
  0.149 at normalization v4, teacher-grade). Unlimited voice count, which
  is what speaker balancing needs.
- `Qwen3-TTS-12Hz-0.6B-CustomVoice`: `generate_custom_voice(text,
  speaker, language)` — 9 preset speakers, but only **one** is
  Korean-native (`Sohee`, warm Korean female); the rest are zh/en/ja
  voices that would be cross-lingual clones for ko, unmeasured. Nine
  speakers cannot staff a 10%-cap shard anyway (need >=10).
- `Qwen3-TTS-12Hz-1.7B-VoiceDesign`: `generate_voice_design(text,
  instruct=...)` synthesizes a novel voice from a natural-language
  description — the cleanest unlimited-voice path, but it is a different
  1.7B checkpoint (2.5x the params, T4 RTF already 2.56 for the 1.7B Base
  lane) and unmeasured for ko. Rejected for v1; noted as the scale-up
  option if clone-ref quality disappoints.

Why zeroth readers as refs: the corpus is already licensed (CC-BY-4.0,
provenance register row "accepted-with-attribution for shard training"),
read speech is clean, each reader id is a distinct speaker, and the
transcript of the ref clip doubles as `ref_text` — no extra alignment or
ASR needed. `refs_to_voices` picks one clip per reader (3-10 s band),
seeded, and the lane caps each voice at the shardprep speaker cap.

Licensing posture of every reference used:

- Zeroth-Korean reader clips: CC-BY-4.0 (OpenSLR-40), attribution required
  in shipping chains — same posture as the real-speech shards; recorded
  in the shard provenance sidecar (`text_source`, `source` per voice).
- Local proof voices (proof only, never shipped): the piper en
  `ref.wav` (LibriSpeech-derived eval artifact) and a MeloTTS-ko eval wav
  (synthetic). Both are probe artifacts under `ops/probes/`, gitignored
  audio; they exist to exercise the lane mechanics, not to define the
  production voice set.
- Teacher outputs: Qwen3-TTS is Apache-2.0; synthetic audio inherits the
  teacher grant. The provenance sidecar records `teacher_model` +
  `teacher_license` per shard (hard rule 2 satisfied at the manifest
  level; a register row for "qwen3-tts synthetic ko shards" should be
  added when the first real shard lands).

Speaker-cap math: `balance_cap(320, 0.10) = 32` clips per voice, so the
shard needs >=10 voices to fill without relaxation; WANT_VOICES=12 gives
headroom for readers whose refs fail or whose clips filter out. With
fewer voices the cap relaxes and reports `balance_cap_relaxed` (same
fallback semantics as `shardprep.select_balanced`).

## 3. The lane: text -> synth -> wav + manifest + provenance + filters

`training/ko_datagen.py` implements the whole lane with injectable
boundaries so tests run on CPU with a mock synthesizer:

1. `load_text_jobs` — jsonl/txt text input (the kernel feeds zeroth
   transcripts; tests and local proofs feed files).
2. `assign_voices` — seeded shuffle + round-robin deal across voices, so
   every voice gets an equal share of attempts up front.
3. `synthesize_job` — one text+voice -> `clips/<job>__<voice>.wav` at the
   model's native rate; failures are recorded, never fatal.
4. `filter_records` — two gates per clip:
   - duration in [1 s, 12 s] (`shardprep.MIN/MAX_DURATION_SEC`, the same
     band every shard builder uses);
   - ASR round-trip: `whisper_transcriber` (faster-whisper-small, the same
     ASR family the lanes scored with) transcribes the clip and
     `simple_cer` compares against the input text. Threshold **CER <=
     0.30**: whisper-small's ko CER on clean teacher audio measured
     ~0.05-0.15 in the lanes, so 0.30 sits ~2-3x above the noise floor —
     it catches gross failures (wrong language, truncation, gibberish,
     the es/fr/de collapse signature) without dropping good clips. The
     check is dependency-free (`simple_cer` is a normalizing Levenshtein,
     NFKC + strip whitespace/punctuation) so the kernel needs no eval
     package; `eval/ttseval` internals are untouched.
5. `balance_shard` — reuses `shardprep.select_balanced` with
   `voice_id` as the speaker group, so the manifest's `speaker` field
   carries the synthetic voice identity and the 10% cap semantics match
   every other shard.
6. `write_datagen_manifest` — `shard_manifest.jsonl` in the exact upstream
   schema (`path`/`duration`/`transcript`/`speaker`, via
   `shardprep.write_manifest`), `shard_manifest.provenance.json`
   (corpus `qwen3-tts-synthetic-ko`, teacher model + license, text
   source, seed, clip count, balance stats), and `datagen_clips.jsonl` —
   a per-attempt sidecar recording job, voice, kept/in_shard, drop
   reason, CER, synth seconds, audio seconds, seed, error. This is the
   provenance trail the task requires.
7. `run_datagen` — orchestrates: deals jobs, synthesizes **incrementally
   and stops as soon as `limit` clips pass the gates** (oversample is a
   ceiling on attempts, not a quota — GPU time stays proportional to
   yield), then balances and writes. Non-shard clips are deleted so the
   output bundle contains only shard audio.

The ko-train kernel consumes `shard_manifest.jsonl` unchanged: same
schema, wav clips (soundfile-readable, 24 kHz — upstream resamples to
Mimi's 24 kHz anyway), `speaker` = voice id. The pending ko-student-shape
decision (cross-language warm start + `reset_text_embedding` + ko
tokenizer) is unaffected; this manifest serves whichever shape lands.

## 4. Scale math: measured RTFs and the 320-clip kernel budget

Measured synthesis RTF (synth seconds / audio seconds) from the existing
lane artifacts:

| lane | model | device/dtype | n | audio | synth | RTF |
|---|---|---|---|---|---|---|
| qwen3-tts-lanes-cpu | 0.6B-Base | CPU fp32 | 76 | 592 s | 4824 s | **8.15** |
| qwen3-tts-lanes-17b | 1.7B-Base | T4 bf16 | 76 | 615 s | 1575 s | **2.56** |

CPU fp32 at RTF ~8 is proof-only: a 320-clip shard (~29 min of audio at
~5.5 s/clip) would take ~4 h of pure synthesis on this Mac — the local
proof therefore synthesizes 6 clips, not a shard.

T4 bf16 for the 0.6B is not yet measured (the GPU lane ran 1.7B). Scaling
from the 1.7B RTF 2.56 by parameter count (~1/3) plus fixed per-call
overhead puts 0.6B T4 bf16 at roughly **RTF 0.8-1.5**; the kernel records
the real number in `run_summary.json.rtf_estimate` on its first run.
Budget at RTF 1.5 worst case: 320 clips x ~5.5 s = 1760 s audio ->
~45 min synthesis; at RTF 0.8 -> ~24 min.

Full kernel budget inside 2 h (Kaggle GPU wall cap is ~12 h; the 2 h
target is the coordinator's sizing ask):

- zeroth harvest: one ~10.3 GB stream pass. The es reservoir kernel
  proved a 29 GB MLS-de pass on this venue; 10 GB should land in
  ~15-25 min (download + gunzip + flac header probes).
- voice build + model load: ~5 min (0.6B bf16 ~1.2 GB weights).
- synthesis: ~25-45 min (above), early-stopped at 320 kept.
- ASR gate (faster-whisper-small, cuda int8): ~35 min of audio ->
  ~5-10 min on T4.
- manifest + publish: seconds.

Total ~50-85 min — inside 2 h with margin. If harvest or synthesis runs
hot, `OVERSAMPLE`, `WANT_VOICES`, and `ASR_CHECK` are kernel constants;
`ASR_CHECK=False` is the escape hatch (duration gate still applies).

## What was built

- `training/ko_datagen.py` — the lane (texts, voices, synthesize, filter,
  balance, manifest, zeroth harvest). `training/tests/test_ko_datagen.py`
  — 9 CPU tests with a mock synthesizer and a synthetic zeroth-shaped
  tarball; all pass.
- `ops/kaggle/ko_datagen/` — `kernel_template.py` + `assemble.py` +
  `tests/` + assembled `build/` (kernel.py embeds committed
  `training/{__init__,shardprep,ko_datagen}.py` as a package; T4 bf16,
  never fp16; GPU metadata). Push-ready, NOT pushed — the coordinator
  owns pushes.
- `ops/probes/ko-datagen-proof-2026-12-22/` — local CPU proof driver:
  6 handwritten ko texts x 2 clone voices (piper-en ref + melotts-ko ref)
  through the real lane with the whisper-small CER gate. Results below.

## Local proof results

`ops/probes/ko-datagen-proof-2026-12-22/run_proof.py` ran the real lane end
to end on this Mac (CPU fp32, Qwen3-TTS-12Hz-0.6B-Base, two clone voices:
the piper-en `ref.wav` and a MeloTTS-ko eval wav as second distinct
voice), 6 handwritten ko texts, whisper-small int8 ASR gate, run
2026-12-22 ~22:57-23:00. **6/6 clips kept, 0 dropped, 194 s wall** (18 s model load, 153 s
synthesis, ~25 s ASR).

Manifest rows (`out/shard/shard_manifest.jsonl`, upstream schema):

| clip | voice | duration | CER |
|---|---|---|---|
| ko-proof-001 | proof-ko-melo | 4.64 | 0.080 |
| ko-proof-002 | proof-en-piper | 4.72 | 0.038 |
| ko-proof-003 | proof-ko-melo | 6.00 | 0.148 |
| ko-proof-004 | proof-ko-melo | 4.96 | 0.000 |
| ko-proof-005 | proof-en-piper | 4.00 | 0.083 |
| ko-proof-006 | proof-en-piper | 4.48 | 0.000 |

Mean CER 0.058, max 0.148 — comfortably inside the 0.30 gate and consistent
with the lane CERs (ko ~0.15 on hardtext). Measured CPU RTF on this Mac:
**5.32** (153 s synth / 28.8 s audio), better than the Kaggle 4-core CPU
lane's 8.15 but still proof-only scale. The two-voice round-robin shows up
in `speaker` as `proof-ko-melo`/`proof-en-piper`; the production kernel
uses 12 zeroth-reader voices instead. Provenance sidecar
(`datagen_clips.jsonl`) records every attempt with voice, CER, timings and
seed; `shard_manifest.provenance.json` records teacher model, license,
text source and builder.
