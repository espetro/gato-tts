# First ko incumbent reference: MeloTTS-Korean CER 0.2186

2026-12-22 evening. The zero-incumbent language has its first baseline measurement:
`melotts ko cer/faster-whisper-small: 0.2186 (n=14, max=0.7027)`, run
`20261222T185516Z-melotts-3dcda89c`, CPU, hardtext-ko, normalization v4 + ko v1
(CER because Korean is CJK per the scoring lang param).

## Caveats (read before comparing)

- whisper-small on Korean is weak; 0.22 CER is noise-inflated in unknown proportion.
  Within-language comparisons (future students vs melo, same ASR) are valid;
  cross-language absolute values are not.
- Single-ASR lane: the dual-lane design is en-only for now. qwen ASR coverage of ko
  unknown — registered as a measurement-infrastructure gap.
- melo reads email/phone/codemix text poorly (`dr.kim@research-institute.or.kr`
  comes out as garbled approximations) — visible in the per-utterance hypotheses,
  exactly the hardtext categories the suite exists for. Notably its Korean symbol
  table lacks `@` outright; the synthesis did not crash only because the text
  cleaner drops unknown symbols in some paths (the crash observed in the first two
  attempts was the same utterance hitting the strict path; nondeterminism is in
  melo's sentence splitting, not the harness).

## Harness improvements this lane forced

- matrix.py now records synthesis failures as measurement data instead of dying
  (one bad utterance killed the whole lane twice before the fix).
- torch>=2.13 TorchScript removal shimmed in the adapter; legacy mecab API alias.
- melo install is dependency-hell upstream (broken pypi sdist, Japanese mecab chain
  for a Korean-only lane); documented in the adapter. Eval-only provenance status
  stands (training data undisclosed).

## Meaning for the goal

ko now has a reference floor: any tiny Korean student must beat CER 0.2186 on
hardtext-ko under the same measurement, and the per-category rows show where melo
is weak (numbers/dates/currency formatted text — the normalization-sensitive
categories). Given whisper-small's Korean weakness the true melo quality is better
than 0.22 suggests; treat it as a floor measurement, not a quality verdict.

## Addendum: per-utterance reading — melo is better than CER 0.2186 suggests

ko-longform-001 transcribes near-perfectly; the divergences are whisper-small
orthographic normalization (9시 vs 아홉 시, 17명 vs 열일곱 명 — meaning melo READ
the verbalized Korean numerals correctly) plus isolated consonant errors
(위원자/위원장, 지민/증인). ko-numbers mostly correct including digit groups.
Foreign names degrade gracefully (알렉산들을). Punctuation-only text is clean.

Consequence: melo is a plausible data-generation teacher for narration-style
Korean if the Qwen3-TTS teacher lanes disappoint — with two hard limits:
no symbol/ascii-bearing text (the '@' void) and foreign-name noise. The ko
student's realistic quality ceiling via melo-distillation is "good narration,
weak formatted text"; via Qwen3-TTS it is unknown until lanes land.

## Update: second ASR lane

qwen3-asr-0.6b now covers ko and scores this run at CER 0.2716. Number formatting and Latin-script references limit what the comparison shows; see `2026-12-22-multilingual-dual-asr.md`.
