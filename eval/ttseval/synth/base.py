"""Synthesizer protocol: the uniform interface every evaluated model exposes.

Anything that can turn text into PCM is evaluable: our own artifact, a
competitor baseline, a runtime-in-browser driving through automation, or
a training checkpoint. Adapters are intentionally thin; the harness owns
text selection, timing measurement and scoring so adapters cannot game
the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class SynthResult:
    pcm: np.ndarray
    sample_rate: int
    seconds_to_first_audio: float | None = None
    seconds_total: float = 0.0
    artifact_bytes: int | None = None
    notes: dict = field(default_factory=dict)


class Synthesizer(Protocol):
    name: str
    languages: list[str]

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        ...


def load_synthesizer(spec: str) -> Synthesizer:
    """Spec format: 'kind' or 'kind:arg'. Implemented adapters are added
    here as they land; unknown kinds fail loudly rather than silently
    skipping a baseline."""
    kind, _, arg = spec.partition(":")
    if kind == "piper":
        from ttseval.synth.piper_adapter import PiperSynth

        return PiperSynth(model_path=arg or None)
    if kind == "kitten":
        from ttseval.synth.kitten_adapter import KittenSynth

        parts = arg.split(":") if arg else ["pico"]
        prepack = True
        if parts and parts[-1] == "noprepack":
            prepack = False
            parts.pop()
        return KittenSynth(*parts, prepack=prepack)
    if kind == "kitten-wasm":
        from ttseval.synth.kitten_wasm_adapter import KittenWasmSynth

        parts = arg.split(":") if arg else ["int4"]
        return KittenWasmSynth(*parts)
    if kind == "phonon":
        from ttseval.synth.phonon_adapter import PhononSynth

        return PhononSynth(model=arg or None)
    if kind == "melo":
        from ttseval.synth.melo_adapter import MeloSynth

        return MeloSynth(arg or "KR")
    if kind == "pocket":
        from ttseval.synth.pocket_adapter import PocketSynth, _LANG_TO_POCKET

        # 'pocket' -> english default voice; 'pocket:spanish' -> language variant;
        # 'pocket:alba:spanish' -> explicit voice + language
        # 'pocket:spanish:weights=/path/model.safetensors' evaluates a fine-tuned
        # export (the path itself must not contain a colon)
        parts = [x for x in arg.split(":") if x]
        language_names = set(_LANG_TO_POCKET.values())
        language = next((x for x in parts if x in language_names), "english")
        weights = next((x[len("weights="):] for x in parts if x.startswith("weights=")), None)
        voice = next((x for x in parts if x not in language_names and not x.startswith("weights=")), None)
        return PocketSynth(voice=voice, language=language, weights=weights)
    raise ValueError(f"unknown synthesizer {spec!r}; implemented: piper, kitten, kitten-wasm, phonon, pocket, melo")
