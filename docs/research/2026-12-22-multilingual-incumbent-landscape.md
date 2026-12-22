# Multilingual incumbent landscape — who even competes per language

Date: 2026-12-22. Measured from the actual artifacts, not marketing claims.

## The matrix

| lang | piper | kitten-tts-2 (nano/pico) | phonon-31m | pocket-tts |
|---|---|---|---|---|
| en | yes (measured) | yes (measured) | yes (measured) | yes (measured) |
| es | yes (voice exists, lane in progress) | yes — config lists es | no (en-only) | no (en-only) |
| fr | yes | yes — config lists fr | no | no |
| de | yes | yes — config lists de | no | no |
| ko | **no voice exists in piper-voices v1.0.0** | **no — not in config** | no | no |

Evidence: piper-voices HF tree probe (ko 404s at the API level); kitten-tts-2-nano config.json languages key verbatim: en, de, es, it, pt, ru, hi, fr (8 languages, ko absent); phonon/pocket English-only per provenance register.

## Consequences for the multilingual delivery goal

1. **Korean has zero incumbents.** No baseline exists to beat — any intelligible ko model we ship is automatically best-in-class for the tiny/permissive niche, but also means no reference measurements and no teacher model from this matrix. Korean teacher search becomes a dedicated research task (candidates outside the matrix: OSK/community models — must go through provenance review; KSS corpus was already rejected for licensing).
2. **es/fr/de have exactly two incumbents each**: piper (GPL binary, eval-only) and kitten-tts-2 (Apache-2.0). The kitten adapter currently hardcodes languages=["en"] despite the model shipping multilingual configs — extending it is pure upside, no new downloads.
3. **The kitten G2P question deepens**: the bundled g2p is g2p_bart_en_us — English-specific. How kitten phonemizes es/fr/de input without a per-language BART is an open measurement question (grapheme fallback? shared lexicon?). The M1 G2P decision must account for multilingual, not just English.
4. The baseline matrix for es/fr/de (piper lanes running now, kitten extension next) measures the actual quality bar. Korean needs both a suite (exists: hardtext-ko) and an open question of what to measure against at all.

## Next actions

- kitten adapter multilingual extension (small task, high value)
- ko teacher/model landscape research (provenance-reviewed)
- G2P decision must be multilingual-aware (steer the in-flight worker)

## Addendum: multilingual measurement validity is NOT established (piper es/fr probe)

piper es lane: WER 0.7032 (n=14); fr lane: 0.3189 — vs en 0.10 with the same ASR. Case evidence (es-numbers-001): ref "El total es 1.247 unidades a 38,5 euros cada una." vs whisper-small hyp "El 12.247 unidades, a 38,5 euros, cada unarlo el aire." Three entangled causes, inseparable with one ASR: (1) normalization v1/v3 are English-only — European number formats (1.247 thousands-dot, 38,5 decimal-comma, which the suites CORRECTLY use) have no alignment rules for es/fr/de spoken forms; (2) whisper-small is plausibly weak in these languages ("cada una" -> "cada unarlo el aire" is gibberish); (3) real synthesis errors may exist but cannot be isolated. Until per-language normalization exists and the qwen lane (Qwen3-ASR is multilingual) covers non-English rows, all multilingual WER numbers are noise-dominated. This is now a critical-path item for the delivery goal: the suites and suites infrastructure are ready, the scoring is not.

## Addendum 2: kitten-tts-2 multilingual synthesis verified working

Direct test (nano int8, language='es'): input "El total es mil doscientas cuarenta y siete unidades." produced 3.85s audio; whisper-small transcription "El total es 1247 unidades." — intelligible, correct Spanish. The adapter's generate() already accepts language; only the class declaration languages=["en"] gates the matrix. Non-en synthesis requires espeakng-loader + phonemizer python packages (installed in .venv today). STRUCTURAL LICENSING FACT: kittenml's non-English G2P routes through espeak-ng (GPL-3.0). This is not a kitten quirk — piper does the same, which means the entire tiny-TTS incumbent ecosystem is espeak-dependent for multilingual phonemization. The G2P licensing decision (in-flight worker) is therefore THE central licensing question for multilingual shipping: accept GPL contamination with isolation, or invest in in-house permissive G2P — and the latter is per-language work.

## Addendum 3: Qwen3-TTS — the permissive multilingual teacher exists (and covers Korean)

Verified from HF API and model card 2026-12-22: **Qwen3-TTS-12Hz-1.7B is Apache-2.0** and covers 10 languages including ALL our targets: Korean, German, French, Spanish, English (plus Chinese, Japanese, Russian, Portuguese, Italian). 1.37M downloads. Streaming-capable, instruction-controlled. Consequences:

1. **Korean is no longer zero-incumbent in the permissive world** — only in the *tiny* class. Qwen3-TTS is the ko reference and teacher candidate.
2. The licensing coherent path exists: Qwen3-TTS teacher (Apache-2.0) + Qwen3-TTS-Tokenizer-12Hz codec (Apache-2.0, already in the codec audit as closest permissive match) — a fully permissive distillation chain with no CC-BY entanglement, though at real re-architecture cost vs the pocket-tts/Mimi path (discrete 16-RVQ vs continuous 32-d).
3. Size note: 1.7B is far outside the tiny class — it cannot be our artifact, but teacher scale is irrelevant for distillation and useful as a quality-ceiling reference in eval.
4. Also found: MeloTTS-Korean (myshell-ai), MIT license, 97k downloads — a tiny-class Korean baseline candidate. Community qwen3-tts Korean finetunes exist (amps93) but with unverified data provenance — rejected for chain use, noted for completeness.

Immediate impact on backlog: the per-language shard plan gains a teacher option per language; the ko story changes from "no reference" to "teacher exists, tiny-class baseline absent". Execution decision (downloads are multi-GB — rule 6) deferred to the training-infrastructure phase; eval-side measurement of Qwen3-TTS quality per language belongs on Kaggle GPU, not this Mac.
