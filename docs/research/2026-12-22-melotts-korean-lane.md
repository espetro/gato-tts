# MeloTTS-Korean: first Korean matrix lane

Date: 2026-12-22. Run: `20261222T184829Z-melotts-20880922` (eval/runs, gitignored).
Command: `ttseval matrix --synth melo:KR --lang ko --asr faster-whisper:small --runtime native --hardware mac`.

## Provenance (rule 2, done before the run)

- Weights: `myshell-ai/MeloTTS-Korean` on HF — `license:mit` in card metadata and card text, ungated, weights-only repo (`checkpoint.pth` + `config.json`, ~208 MB). Reviewed and registered: **accepted as eval-only baseline**. Training data is undisclosed anywhere in the repo or card, so the MIT grant covers the weights as released but the data chain is opaque — this never enters a training chain.
- Code: `myshell-ai/MeloTTS` (GitHub, MIT, head 2024-12-24, pip name `melotts`) is the runtime; registered as eval-only. The ja/zh/de/es/fr G2P dependencies it bundles were not individually license-audited because the ko lane loads only the Korean path (jamo + g2pkk + Korean MeCab).
- Eval-only use keeps both rows out of any training chain, documented honestly in docs/provenance-register.md.

## Getting it to run on Python 3.14 / macOS (the package IS broken upstream)

Stock `uv pip install melotts` fails on this stack. Exact failures and the working recipe (also in the adapter docstring):

1. `fugashi==1.3.0` (ja G2P, required by pip metadata) fails to build: needs a MeCab system install. The pinned `transformers==4.27.4` also pulls `tokenizers==0.13.3`, which has no cp314 wheels.
2. `melo.commons` uses `@torch.jit.script`; **torch 2.16 removed `torch.jit.script`** (TorchScript gone) with only a FutureWarning at import, then `AttributeError` at first use. Pin `torch==2.15.0`.
3. `cached_path` needs `google-cloud-storage` and `boto3` as real imports (metadata doesn't declare them strictly enough for our --no-deps path).
4. g2pkk needs Korean MeCab: `brew install mecab-ko mecab-ko-dic`, then `uv pip install python-mecab-ko` with `PATH=/opt/homebrew/opt/mecab-ko/bin:$PATH` so `mecab-config` resolves.
5. Working install: `uv pip install --no-deps "melotts @ git+https://github.com/myshell-ai/MeloTTS.git@20914537..."` plus the KR-path subset: torch==2.15.* torchaudio librosa soundfile scipy transformers num2words anyascii jamo g2pkk gruut pypinyin cn2an jieba g2p_en pykakasi tqdm cached_path huggingface_hub boto3 google-cloud-storage. All module-level imports in melo's `text/cleaner.py` must resolve even though only the KR module runs.
6. Known wart: the interpreter hangs ~2 minutes at exit (libomp thread teardown under py3.14). Results are written before the hang; not a scoring issue.
7. **Upstream bug found and worked around**: MeloTTS-Korean's email normalization emits a literal `@` that is not in the KR symbol table — any text containing `@` dies with `KeyError: '@'` in `cleaned_text_to_sequence`. Affects only ko-emails-001 in the suite. The adapter spells it ` at ` so the lane survives; noted per-utterance in the inspection below. This is a defect of the incumbent, recorded because it is part of what "MeloTTS as ko baseline" means.

No HF-hosted inference path exists for this repo (weights-only, no custom code, card demos assume the `melo` package), so fixing the local install was the only route.

## Scoring configuration

- `score.py` uses **CER for ko** via `CER_PRIMARY_LANGS = {"ko","ja","zh"}` — the correct primary metric for a spaceless script; WER over Korean eojeol whitespace would be dominated by tokenizer choices, not intelligibility.
- Normalization: **v4 with the new ko_normalize_v1 module** (comma-thousands, decimal-dot, phone-dash, won-symbol; committed as 216d7ff while this lane ran — the "ko falls back to v1" caveat from the task brief is already half-resolved in-tree). Validity caveat stands: ko normalization is brand new, has exact-string pins for 8 cases only, and per-language normalization remains in flight; scores below are the first real consumer of ko_normalize_v1 and may shift when it hardens. v1-generic (punctuation-strip NFC lowercase) would have been defensible but weaker on the numbers categories.
- ASR: faster-whisper-small int8 on CPU. whisper-small on Korean is weak (see divergence note in 2026-12-22-asr-divergence-analysis.md for other languages); read the absolute number as an upper bound on synthesis error.

## Results

Mean **CER 0.2091** (n=14, max 0.7021), cer/faster-whisper-small, normalization v4.

| category | CER | note |
|---|---|---|
| dates (2) | 0.000 | both exact, digits and all |
| punctuation (1) | 0.000 | exact (quotes/elisions dropped by normalizer) |
| longform (1) | 0.064 | 6-sentence paragraph, near-clean |
| currency (1) | 0.100 | |
| abbreviations (1) | 0.120 | "KTX를" → hyp "나를": whisper or synth, unresolvable with one ASR |
| phones (1) | 0.133 | digit-string heard with different grouping |
| names (1) | 0.152 | transliterated foreign names |
| numbers (2) | 0.182 / 0.242 | digit-by-digit vs grouped readings |
| ordinals (1) | 0.071 | |
| codemix (1) | 0.485 | hyp writes 소프트웨어/하드웨어 in hangul for ref "software"/"hardware" — likely *correct* Korean reading; CER penalizes the script difference, so this row overstates synthesis error |
| emails (1) | 0.676 | '@'-workaround row; URL/email handling is where every tiny TTS collapses |
| urls (1) | 0.702 | same class of failure |

Performance: mean RTF 1.36 (CPU, synthesis wall clock only; slower than real-time), artifact 207.9 MB (checkpoint.pth).

## Transcript inspection — are hypotheses real Korean?

Yes. Read row by row, the hypotheses are grammatical Korean with errors concentrated exactly where Korean ASR and TTS both struggle: long digit strings, English mixed into Korean text, and URLs/emails. The dates, currency, punctuation and the six-sentence longform row are near-perfect — that is not the signature of a broken synthesizer or of ASR producing garbage. Three error classes are entangled per utterance (synthesis error vs whisper-small-ko weakness vs normalization mismatch) and cannot be separated with one ASR; the qwen ASR lane is the planned second opinion.

## Verdict

MeloTTS-Korean is a **usable tiny-class incumbent reference for Korean quality**: MIT, ungated, real-Korean output, CER ~0.21 under a weak-grader regime that bounds the true synthesis error from above. Two honest caveats for the matrix: (1) at 208 MB it is not tiny in the artifact-size sense — it cannot be our shipping artifact, only the quality bar for one; (2) its text normalization is incomplete (the `@` crash, URL rows), so it is a *lower* bar on hard text than on natural prose. As the first measured ko lane it defines the class: every future ko candidate gets compared against CER ≈ 0.21 (whisper-small regime) and this per-category breakdown.

The qwen3-tts lane (teacher, measured on Kaggle) remains the ko quality ceiling; this lane is the floor.
