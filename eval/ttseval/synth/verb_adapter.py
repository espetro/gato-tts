"""verb:<inner-spec> wrapper: verbalize synth input, delegate to the inner model.

Design: docs/research/2026-12-23-verbalizer-integration-design.md. The
wrapper applies the committed runtime verbalizer to the text before the
model sees it — the same frontend the shipping runtime uses — and records
the verbalized input in the result notes (the matrix writes notes into the
manifest). References are never touched; v5 normalization folds the ASR
hypothesis back to digit form, so scores stay comparable to raw-input rows.
The wrapper's model name carries the ``verb:`` prefix, which makes
raw-vs-verbalized comparisons a database query on the model column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ttseval.synth.base import SynthResult
from ttseval.synth.verbalize_bridge import VerbalizeError, verbalize_text


class Synthesizer(Protocol):
    name: str
    languages: list[str]

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        ...


@dataclass
class VerbalizedSynth:
    inner: Synthesizer

    def __post_init__(self):
        self.name = f"verb:{self.inner.name}"
        self.languages = list(self.inner.languages)
        # fail at construction — before any scoring — when the bridge cannot run
        from ttseval.synth.verbalize_bridge import Verbalizer

        self._probe = Verbalizer()

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        verbalized = verbalize_text(text, lang)
        result = self.inner.synth(verbalized, lang, voice)
        result.notes = {
            **(result.notes or {}),
            "verbalized_input": verbalized,
            "raw_input": text,
        }
        return result

    def seed_synthesis(self, seed: int, key: str) -> None:
        """Forward the seed to the wrapped synthesizer."""
        seeder = getattr(self.inner, "seed_synthesis", None)
        if seeder is not None:
            seeder(seed, key)


__all__ = ["VerbalizedSynth", "VerbalizeError"]
