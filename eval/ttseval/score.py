"""Scoring: language-aware WER/CER through jiwer.

Korean and other spaceless-script scoring uses CER as the primary metric.
Alphabetic languages use WER with normalization. The normalization is
deliberately minimal and versioned here: if it changes, every historical
result changes with it, so changes require a migration note in docs/.
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

CER_PRIMARY_LANGS = {"ko", "ja", "zh"}
NORMALIZATION_VERSION = "v1"

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def error_rate(reference: str, hypothesis: str, lang: str) -> float:
    ref = normalize(reference, lang)
    hyp = normalize(hypothesis, lang)
    if not ref:
        raise ValueError("empty reference after normalization")
    if lang in CER_PRIMARY_LANGS:
        ref_cmp, hyp_cmp = ref.replace(" ", ""), hyp.replace(" ", "")
        return jiwer.cer(ref_cmp, hyp_cmp)
    return jiwer.wer(ref, hyp)


def metric_name(lang: str) -> str:
    return "cer" if lang in CER_PRIMARY_LANGS else "wer"
