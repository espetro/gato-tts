"""Scoring: language-aware WER/CER through jiwer.

Korean and other spaceless-script scoring uses CER as the primary metric.
Alphabetic languages use WER with normalization. The normalization is
deliberately minimal and versioned here: if it changes, every historical
result changes with it, so changes require a migration note in docs/.

Normalization versions are named artifacts. Every scored row records the
version that produced it, and old versions are never mutated: v1 is frozen
as the behavior that produced the first baseline rows, v2 adds English
spoken-form alignment (see en_normalize.py), v3 fixes over-normalization
and false-error bugs found by the independent audit, v4 adds format-only
spelled-out number fixes (docs/normalization-v4-migration.md), v5 folds es/fr/de/ko
number words to digits (docs/normalization-v5-migration.md). New runs default to
NORMALIZATION_VERSION (v5 since 2026-12-22 after independent review, docs/research/2026-12-22-v5-independent-review.md); old
rows stay comparable only within their own version.
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

CER_PRIMARY_LANGS = {"ko", "ja", "zh"}
NORMALIZATION_VERSION = "v5"
KNOWN_NORMALIZATION_VERSIONS = ("v1", "v2", "v3", "v4", "v5")

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _normalize_v1(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def _normalize_v2(text: str, lang: str) -> str:
    if lang == "en":
        from ttseval.en_normalize import normalize_english_v2

        return normalize_english_v2(text)
    return _normalize_v1(text, lang)


def _normalize_v3(text: str, lang: str) -> str:
    if lang == "en":
        from ttseval.en_normalize_v3 import normalize_english_v3

        return normalize_english_v3(text)
    return _normalize_v1(text, lang)


def _normalize_v4(text: str, lang: str) -> str:
    if lang == "en":
        from ttseval.en_normalize_v4 import normalize_english_v4

        return normalize_english_v4(text)
    # Per-language modules (each versioned on its own, v1 first) live under the v4 epoch.
    if lang == "es":
        from ttseval.es_normalize_v1 import normalize as _es

        return _es(text)
    if lang == "fr":
        from ttseval.fr_normalize_v1 import normalize as _fr

        return _fr(text)
    if lang == "de":
        from ttseval.de_normalize_v1 import normalize as _de

        return _de(text)
    if lang == "ko":
        from ttseval.ko_normalize_v1 import normalize as _ko

        return _ko(text)
    return _normalize_v1(text, lang)


def _normalize_v5(text: str, lang: str) -> str:
    if lang == "es":
        from ttseval.es_normalize_v2 import normalize as _es

        return _es(text)
    if lang == "fr":
        from ttseval.fr_normalize_v2 import normalize as _fr

        return _fr(text)
    if lang == "de":
        from ttseval.de_normalize_v2 import normalize as _de

        return _de(text)
    if lang == "ko":
        from ttseval.ko_normalize_v2 import normalize as _ko

        return _ko(text)
    if lang == "ca":
        from ttseval.ca_normalize_v2 import normalize as _ca

        return _ca(text)
    if lang == "gl":
        from ttseval.gl_normalize_v2 import normalize as _gl

        return _gl(text)
    if lang == "pl":
        from ttseval.pl_normalize_v2 import normalize as _pl

        return _pl(text)
    # English (and anything without a v2 module) is v4 unchanged.
    return _normalize_v4(text, lang)


_NORMALIZERS = {"v1": _normalize_v1, "v2": _normalize_v2, "v3": _normalize_v3, "v4": _normalize_v4, "v5": _normalize_v5}


def normalize(text: str, lang: str, version: str | None = None) -> str:
    version = version or NORMALIZATION_VERSION
    try:
        fn = _NORMALIZERS[version]
    except KeyError:
        raise ValueError(
            f"unknown normalization version {version!r}; known: {', '.join(KNOWN_NORMALIZATION_VERSIONS)}"
        ) from None
    return fn(text, lang)


def error_rate(
    reference: str, hypothesis: str, lang: str, version: str | None = None
) -> float:
    ref = normalize(reference, lang, version)
    hyp = normalize(hypothesis, lang, version)
    if not ref:
        raise ValueError("empty reference after normalization")
    if lang in CER_PRIMARY_LANGS:
        ref_cmp, hyp_cmp = ref.replace(" ", ""), hyp.replace(" ", "")
        return jiwer.cer(ref_cmp, hyp_cmp)
    return jiwer.wer(ref, hyp)


def metric_name(lang: str) -> str:
    return "cer" if lang in CER_PRIMARY_LANGS else "wer"
