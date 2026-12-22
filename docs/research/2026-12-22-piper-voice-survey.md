# Piper voice survey: medium/high tiers for the baseline matrix languages

Date: 2026-12-22. Follows `2026-12-22-dual-asr-matrix.md`, which flagged piper es
(0.741 W / 0.909 Q on hardtext-es) and noted the es voice should be checked before
treating piper es as a baseline. All piper voices are eval baselines only — never
shipping or training assets — but licenses are recorded below anyway.

## Catalog survey (rhasspy/piper-voices v1.0.0)

Tiers per language among baseline-matrix languages. Current baseline voices are `-low`.

| lang | voice | tier | notes |
| --- | --- | --- | --- |
| es_ES | carlfm | x_low | — |
| es_ES | **davefx** | **medium** | CC-BY-SA 4.0 ( dataset by davefx, VCTK-style ) |
| es_ES | mls_10246 / mls_9972 | low | current baseline (mls_10246); CC-BY 4.0 (MLS) |
| es_ES | sharvard | medium | CC-BY 4.0 |
| es_MX | ald | medium | — |
| es_MX | claude | high | highest es tier in the catalog |
| es_AR | daniela | high | es-AR accent, not a drop-in for es_ES |
| fr_FR | gilles | low | — |
| fr_FR | mls / mls_1840 | medium / low | CC-BY 4.0 (MLS) |
| fr_FR | **siwis** | low + **medium** | CC BY-NC-SA 4.0 — non-commercial, acceptable for research-only eval |
| fr_FR | tom | medium | — |
| fr_FR | upmc | medium | — |
| de_DE | eva_k | x_low | — |
| de_DE | karlsson / kerstin / pavoque / ramona | low | — |
| de_DE | **mls** | **medium** | CC-BY 4.0 (MLS) |
| de_DE | thorsten | low | current baseline; not in the v1.0.0 catalog listing but distributed by piper |
| en_US / en_GB | many (lessac, amy, arctic, bryce, hfc_*, cori high, vctk, …) | low/medium/high | en baseline (lessac-low) already fine; no re-baseline needed |

License texts were not re-verified file-by-file (the voices.json API now requires
auth); tier/license above is from the catalog metadata as mirrored in the piper
VOICES.md and known dataset provenance. All three voices used are recorded in
`docs/provenance-register.md`.

Downloaded into `~/.cache/tiny-tts/piper/` (old files untouched):
`es_ES-davefx-medium`, `fr_FR-siwis-medium`, `de_DE-mls-medium` (onnx + json, 63/63/77 MB).

No adapter change was needed: the piper spec already takes the model path
(`piper:<model.onnx>`), so the new voices run through the unchanged harness path.

## Ear-check (one hard utterance per new voice, faster-whisper small via stdlib-wave numpy)

| lang | reference (abridged) | low hyp | medium hyp | verdict |
| --- | --- | --- | --- | --- |
| es | "El Dr. García llegó a la Av. de la Constitución aproximadamente a las 5 p. m." | "Y el libro le horred. Le horred si es viejo a la de la constitución… las cinco del mundo." | "El doctor García llegó a la Av de la Constitución aproximadamente a las 5 PM." | medium clearly better; low is the garble seen in run 29beecd1 |
| fr | "La réunion est prévue le 3 mars 2027 à 9 h 45." | "…le 3 mars 2020 à 9 à 45." | "…le 3 mars 2020, c'est à 9 h 45." | tie; same year error both tiers |
| fr | "La population est passée de 2 403 118 à 2 511 006…" | "…de 2,403,118 à 2,6 million…" | "…de 2.403.118 à 2.500.006…" | medium slightly better, not decisive |
| de | "Dr. Müller kam gegen 17 Uhr am Bahnhof an." | "Der Müller kann gegen 17 Uhr am Bahnhof an." | "Aller kam gegen 17 Uhr am Bahnhof ran." | medium worse (drops the name) |
| de | "Die Bevölkerung wuchs … von 2.403.118 auf 2.511.006." | digits correct, rest correct | "die Bevölkerung ucks von 2 Millionen 400 3118…" | medium worse ("wuchs" garbled) |

Decision per the mission's stop rule: only **es is re-baselined** (clearly better).
fr medium is not clearly better than siwis-low on the test utterances; de mls-medium
is actually worse than thorsten-low (an mls-multi-speaker quirk, consistent with the
es mls_10246-low baseline being the broken one). fr and de keep their low voices.
The downloaded fr/de medium voices stay on disk; they cost nothing and are recorded
in the provenance register.

## Re-baseline: piper es with es_ES-davefx-medium

`ttseval matrix --synth piper:~/.cache/tiny-tts/piper/es_ES-davefx-medium.onnx --lang es
--asr faster-whisper:small --asr qwen3:0.6b --runtime piper-1.9.2 --hardware mac
--normalization-version v4`

Run `20261222T213609Z-piper-07ccbbc7`, hardtext-es, 14 utterances, both lanes,
normalization v4. Old run `20261222T173200Z-piper-29beecd1` (mls_10246-low) shown at v4
(the rescore rows; v1 rows also exist in the db and were not touched).

| id | old W | new W | old Q | new Q |
| --- | --- | --- | --- | --- |
| es-abbrev-001 | 1.200 | 0.133 | 1.000 | 0.067 |
| es-codemix-001 | 0.545 | 0.273 | 0.636 | 0.000 |
| es-currency-001 | 1.500 | 0.667 | 1.083 | 0.250 |
| es-dates-001 | 0.312 | 0.000 | 0.750 | 0.000 |
| es-emails-001 | 0.909 | 1.000 | 1.091 | 0.455 |
| es-homographs-001 | 0.462 | 0.077 | 0.231 | 0.000 |
| es-longform-001 | 0.333 | 0.086 | 0.136 | 0.049 |
| es-names-001 | 0.833 | 0.250 | 0.583 | 0.333 |
| es-numbers-001 | 0.600 | 0.000 | 1.500 | 1.000 |
| es-numbers-002 | 0.400 | 0.100 | 1.300 | 1.000 |
| es-ordinals-001 | 1.000 | 0.692 | 0.923 | 0.692 |
| es-phones-001 | 0.077 | 0.154 | 1.308 | 0.154 |
| es-punctuation-001 | 0.950 | 0.200 | 1.100 | 0.000 |
| es-urls-001 | 1.250 | 0.667 | 1.083 | 1.000 |

Aggregate (WER, v4):

| subset | n | W old → new | Q old → new |
| --- | --- | --- | --- |
| all | 14 | 0.741 → 0.307 | 0.909 → 0.357 |
| references with digits | 6 | 0.648 → 0.269 | 1.144 → 0.516 |
| references without digits | 8 | 0.810 → 0.336 | 0.733 → 0.238 |

The remaining no-digit error (0.336 W) is concentrated in ordinals, currency, urls
and emails — written-form references that both ASRs struggle with regardless of
voice (see the dual-asr matrix note), so it is partly scoring, not audio. The
earlier "piper es is poor throughout" finding was the mls_10246-low voice, not
piper-in-es generally: with davefx-medium, piper es sits between pocket and
kitten-pico on the no-digit subset (0.336 vs pocket 0.189, kitten-pico 0.138),
same neighborhood as its fr/de siblings.

## Consequences

- piper es baseline is now run `20261222T213609Z-piper-07ccbbc7`. Old run rows in
  `eval/db` were left untouched; historical comparisons stay valid.
- fr and de piper baselines keep siwis-low and thorsten-low; no re-baseline.
- es_ES-davefx-medium, fr_FR-siwis-medium and de_DE-mls-medium registered in
  `docs/provenance-register.md` as research-only eval assets.
- If a higher es tier is ever wanted, es_MX-claude-high exists; not pursued here.
