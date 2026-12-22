# Data provenance register

Every corpus, teacher artifact, voice recording and pretrained component that enters training or shipping is registered here before use. A source without a row does not exist for this project. Status values: `candidate` (unreviewed), `accepted` (license and quality reviewed), `rejected` (with reason), `research-only` (usable in experiments, never in shipped artifacts or their training chain).

Policy, resolved 2026-12-22 by user directive: anything released must be Apache-2.0 or MIT unless a dependency forces more restrictive or mixed licensing; in that case alternatives that avoid the restrictive license must be explored first. Consequences: (1) shipped code and weights target Apache-2.0/MIT. (2) CC-BY 4.0 training data is the tolerated mixed case — usable with attribution machinery — but CC0/public-domain/Apache-licensed alternatives are preferred wherever volume allows, and every CC-BY row carries an explicit why-no-permissive-alternative note before entering a training chain. (3) Whether model weights trained on CC-BY audio inherit attribution obligations is legally unsettled; the conservative project position is to treat them as if they do, which is why preference order matters at data selection time, not at release time. (4) GPL/NC/SA anything never enters a shipping or training chain; eval-only references stay isolated as separate binaries or remote diagnostics.

## Audio corpora

| Dataset | Lang | License | Hours | Speakers | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|---|
| HiFiTTS-2 | en | CC BY 4.0 | ~36.7k | many audiobook readers | publisher-aligned audiobook text | candidate | used by upstream Pocket examples; large enough for teacher training |
| Emilia-YODAS | en/es/fr/de/ko partial | CC BY 4.0 | ~100k total, per-language varies | in-the-wild | machine-generated, needs agreement filtering | candidate | filter hard: DNSMOS, ASR agreement, duration, language id, dedupe |
| MLS (Multilingual LibriSpeech) | es/fr/de (+en) | CC BY 4.0 | ~1k es, ~1k fr, ~2k de | audiobook readers | publisher text | candidate | clean read speech, good complement to Emilia's noise |
| KSS | ko | CC BY-NC-SA 4.0 | ~12 | 1 | book readings | **rejected for shipping chain** | non-commercial; usable only as eval reference, never training |
| zeroth-korean | ko | check per subset | ~52 | 1 primary | read sentences | candidate | verify exact license text before any use |
| KsponSpeech | ko | restrictive research license | ~1k | ~2000 | spontaneous speech transcripts | candidate, likely research-only | license permits research; commercial use unclear, must resolve |
| Common Voice (validated) | es/fr/de/ko | CC0 | varies by language and release | crowd | crowd-validated read sentences | candidate | Korean volume thin; audio quality inconsistent, filter hard |

## Teacher and codec artifacts

| Artifact | License chain | Status | Notes |
|---|---|---|---|
| gradium/phonon-31m-en weights | Apache-2.0 claimed, but built on Pocket TTS + Mimi whose public weights are CC-BY/gated | **research-only until audit resolves** | runtime and quality baseline now; teacher use blocked on audit. Also inference-shaped: missing Mimi encoder and speaker encoder |
| kyutai pocket-tts code | MIT | accepted | training base; pinned at commit `796abfa0037a4172e9334566b3cfbf6df8eec240` (2026-12-18 main), LICENSE file verified present at that commit; integrated as a pinned fork at remote-venue bootstrap, not vendored (docs/decisions.md 2026-12-22) |
| xn-ptts code | MIT OR Apache-2.0 | accepted | runtime base |
| Mimi codec weights (kyutai) | CC-BY 4.0 | research-only | shipped artifact cannot depend on it without audit; decoder distillation or scratch codec training is the mitigation |
| Descript Audio Codec (DAC) | MIT code, weights license check open | candidate | reference for codec training, not a drop-in replacement: interface is not Mimi-shaped |
| SNAC | check | candidate | same caveat as DAC |

## ASR and evaluation models

| Model | License | Status | Notes |
|---|---|---|---|
| openai/whisper-large-v3 | Apache-2.0 | accepted | primary round-trip recognizer; implementation backend still needs pinning |
| Systran/faster-whisper-large-v3 | MIT model card, MIT implementation | candidate | practical local Whisper-family backend; pin exact revision before gating |
| Systran/faster-whisper-small | MIT model card, MIT implementation | accepted for evaluation | local CPU lane used for the 2026-12-22 piper baseline; pinned revision 536b0662742c02347bc0e980a01041f333bce120 |
| Qwen/Qwen3-ASR-1.7B and Qwen/Qwen3-ASR-0.6B | Apache-2.0 | accepted for evaluation | independent ASR family covering en/es/fr/de/ko; remote GPU eval dependency, not shipping artifact |
| Qwen/Qwen3-ForcedAligner-0.6B | Apache-2.0 | accepted for evaluation | forced-alignment lane for long-form stability across en/es/fr/de/ko |
| nvidia/canary-1b-v2 | CC-BY-NC? verify | candidate | independent ASR cross-check for en/es/fr/de; verify license before gating on it |
| icefall KsponSpeech Zipformer | check | candidate | independent Korean recognizer, probably superseded by Qwen3-ASR if validation agrees |
| UTMOSv2 | pretrained-weight lineage unclear, VoiceMOS/BVCC-derived risk | research-only diagnostic | soft naturalness signal only, never a hard gate or shipped artifact dependency |
| NISQA pretrained weights | CC BY-NC-SA 4.0 | rejected as a gate | noncommercial weights; diagnostic use requires separate review |
| SCOREQ pretrained weights | CC BY-NC 4.0 | rejected as a gate | noncommercial weights; diagnostic use requires separate review |

## Voices

No shipped voices are registered. Every shipped voice needs a signed or otherwise documentable consent chain, and the compression pipeline (PCA/quantization of conditioning latents) must be validated per voice before inclusion. HN feedback on incumbent products was unambiguous: anime-adjacent excited voices read as unusable in business contexts, so voice casting is a product decision, not a leftover.

| Voice | Source | License | Status | Notes |
|---|---|---|---|---|
| en_US-lessac-low (piper) | rhasspy/piper-voices @ 97f2183611472245675bc257b5849a85ad0e853e | license text not yet verified | research-only | eval baseline only, never training or shipping; flagged in decisions.md 2026-12-21 |

## Decision log

- 2026-12-21: register created. KSS rejected for training chain on license grounds (CC BY-NC-SA). Phonon weights downgraded to research-only pending audit.
- 2026-12-22: faster-whisper-small accepted for evaluation (local CPU lane, pinned revision). en_US-lessac-low registered research-only as eval baseline; license text still unverified.
