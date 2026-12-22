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
