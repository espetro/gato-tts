# Qwen3-TTS baseline lanes: teacher-quality reference on hardtext suites

Date: 2026-12-22. Measures Qwen3-TTS-12Hz on the five hardtext suites through
the ttseval harness, per the addendum in
`2026-12-22-multilingual-incumbent-landscape.md`. Its per-language scores
define the distillate ceiling for the permissive teacher path.

## Method

- Inference: `qwen-tts` pip package, `Qwen3TTSModel.from_pretrained`,
  `generate_voice_clone`, sdpa attention, 24 kHz output.
- Voice: Base model cloned from a single reference — `ref.wav`, the piper en
  utterance `en-homographs-001` from run `20261222T095947Z-piper-7ea1e7fd`
  (3.5 s, clean read), with its suite reference as `ref_text`. Same voice for
  all five languages; WER is text-faithfulness, not timbre. CustomVoice was
  rejected: its premade speakers cover only en/zh/ja/ko natively, so es/fr/de
  would still need cross-lingual voices, and Base is the fine-tunable
  teacher candidate anyway.
- Lanes: Kaggle script kernels. `tiny-tts-qwen3-tts-lanes-cpu` synthesized
  all 76 utterances with the **0.6B** in fp32 on 4 CPU cores (82.5 min wall,
  zero GPU quota). `tiny-tts-qwen3-tts-lanes-17b` runs the **1.7B** in bf16
  on T4. Sources in `ops/kaggle/qwen3-tts-lanes*/kernel/`, datasets
  `joqsocjoq/tiny-tts-qwen3-eval` (suites + ref) and
  `joqsocjoq/tiny-tts-qwen3-ref` (ref only, used by spikes).
- ASR: faster-whisper-small locally, plus a second opinion from
  Qwen3-ASR-0.6B/1.7B on Kaggle (`ops/kaggle/asr-lane-qwen3tts/`, reusing the
  asr-lane kernel unchanged against a packaged dataset of the lane audio).
- Scoring: `ops/kaggle/qwen3-tts-lanes/import_run.py` builds a standard run
  dir under `eval/runs/` and ingests via `ttseval.ingest` at **normalization
  v4** — the current default, which now includes per-language es/fr/de/ko v1
  normalizers (ko landed mid-task, commit 216d7ff). Korean scores CER, the
  other four WER. Run: `eval/runs/20261222T192954Z-qwen3-tts-0.6b-486fb3bc`.

## Feasibility findings (the T4 answer)

- `qwen-tts` installs and runs on Kaggle: pip install ~30 s, weights
  auto-download, `generate_voice_clone` returns 24 kHz wavs.
- **fp16 is broken on T4 (sm_75)**: `generate_voice_clone` dies with a
  device-side assert, `probability tensor contains either inf, nan or element
  < 0` in multinomial sampling — NaN/inf logits under fp16. **bf16 works**
  (verified end-to-end, correct en+ko round-trip through whisper-small);
  fp32 works everywhere (the CPU lane). Use bf16 on T4, never fp16.
- GPU image facts measured: torch 2.11.0+cu130, **two** Tesla T4 15 GB
  visible per session, `machine_shape: NvidiaTeslaT4` honored.
- GPU queue: batch cap of 2 GPU sessions/account; pushes were refused for
  ~1 h, then slots freed intermittently. Queue waits of 20-40 min observed.
  CPU kernels bypass all of this — the full 76-utterance lane ran CPU-only
  at zero GPU cost.
- Clone reference: peak-normalized copy of the piper wav (model warns above
  1.0; ours peaked at 0.9999 anyway). Voice cloning works cross-lingually
  from a single English reference.

## Results — Qwen3-TTS-12Hz-0.6B-Base, all 5 suites, 76/76 utterances ok

Mean error at normalization v4, three independent ASRs on the same audio:

| lang | metric | faster-whisper-small | qwen3-asr-0.6b | qwen3-asr-1.7b |
|---|---|---|---|---|
| en | WER | **0.0916** | 0.1341 | 0.0964 |
| es | WER | 0.3252 | 0.4707 | 0.3748 |
| fr | WER | 0.4158 | 0.3887 | **0.3227** |
| de | WER | 0.3136 | 0.3833 | **0.2174** |
| ko | CER | **0.1491** | 0.2344 | 0.2037 |

vs tiny incumbents (v4, faster-whisper-small, eval/db): en phonon-31m 0.0681,
pocket 0.0947, piper 0.1005, kitten-nano 0.1230, kitten-pico 0.1427; es
kitten-nano 0.1069, kitten-pico 0.1650, piper 0.7409; fr kitten-pico 0.1535,
kitten-nano 0.1686, piper 0.2614; de kitten-nano 0.1762, kitten-pico 0.2467,
piper 0.3128; ko none.

### Reading

- **en and ko are teacher-grade.** en 0.09 beats or matches every incumbent
  except phonon-31m; errors concentrate in the same hard categories as
  everyone (currency 0.31, dates 0.23, phones/urls 0.22, names 0.15). ko CER
  0.149 is the first ko measurement ever in this harness — fluent, correct
  on dates/ordinals/longform/codemix-adjacent text, weak on phones (0.43),
  urls (0.30), emails (0.27). Korean is NOT broken; it is usable.
- **es/fr/de are visibly degraded — and it is the audio, not the ASR.** All
  three recognizers agree: the same utterances fail everywhere (es-urls,
  es-numbers, fr-numbers/currency/phones, de-numbers-002/names/phones). Hypotheses
  show real synthesis failures, not transcription noise: fr-numbers-001
  collapses into English-ish gibberish ("win-2000 set into set articles"),
  es-ordinals produces word salad ("mil sed el lugar ella en Dospor"), de
  drops the large-number grouping entirely. Common thread: digits, ordinals,
  abbreviations, spelled-out strings — exactly the G2T-hard inputs. Dates,
  longform, punctuation, homographs, codemix are near-clean in all three
  languages.
- Caveat: the clone reference is an English voice. Cross-lingual cloning may
  cost es/fr/de some naturalness, but three-ASR agreement says the failures
  are phonetic, not accent.

## Results — Qwen3-TTS-12Hz-1.7B-Base, all 5 suites, 76/76 utterances ok

Same voice, same suites, bf16 on T4 (28 min wall). faster-whisper-small at
v4, run `eval/runs/20261222T203709Z-qwen3-tts-1.7b-1cf8869a`:

| lang | metric | 0.6B fw-small | 1.7B fw-small |
|---|---|---|---|
| en | WER | 0.0916 | **0.0690** |
| es | WER | 0.3252 | 0.3536 |
| fr | WER | 0.4158 | **0.3486** |
| de | WER | 0.3136 | 0.3600 |
| ko | CER | **0.1491** | 0.1959 |

1.7B is better on en (now beats pocket-tts 0.0947 and nearly matches
phonon-31m 0.0681; currency/phones/ordinals all clean) and fr, worse on
es/de/ko — deltas of ±0.05 are inside ASR noise on n=14. **Scaling does not
fix es/fr/de**: the same categories fail (numbers, phones, urls, emails,
abbreviations) with the same gibberish signature. The es/fr/de weakness is
systematic, not a capacity problem — likely the text frontend's handling of
digit/ordinal/spelled-out input in non-English, possibly compounded by the
English clone voice.

## Verdict

- **en: yes, teacher-grade.** 0.069-0.092 WER across model sizes, at or below
  every incumbent except phonon-31m (which is itself barely better and not
  Apache-clean for this use). Distillate ceiling for en is high.
- **ko: yes — the headline result.** First ko measurement in the harness:
  CER ~0.15 (0.6B) / ~0.20 (1.7B), fluent prose, clean dates/ordinals/
  longform; weak only on phones/urls/emails/codemix-english-mix. Korean goes
  from zero-incumbent to having a permissive teacher whose measured quality
  is usable for distillation. Recommend 0.6B for ko (it scored better and is
  cheaper to run at shard scale).
- **es/fr/de: not on this evidence.** WER 0.31-0.42 across two model sizes
  and three ASRs, vs kitten incumbents at 0.11-0.25 on the same suites and
  the same ASR. The failures are real (three-ASR agreement, gibberish
  hypotheses) and concentrated in alphanumeric hard text. Before Qwen3-TTS
  can be the es/fr/de teacher, either (a) demonstrate the failures don't
  appear on naturalistic shard text — hardtext is adversarial by design and
  distillation corpora are prose — or (b) try a same-language clone
  reference / CustomVoice speaker per language. Do not distill es/fr/de
  students from this configuration expecting teacher-grade alphanumeric
  behavior.
- Practical notes for the distillation plan: bf16 on T4 (never fp16); CPU
  fp32 lane works at ~8x realtime cost (82 min for 76 utts, zero GPU quota —
  viable for small shard batches when GPU queue is saturated); one English
  clone reference transfers to all five languages.
