"""Synthesizer protocol: the uniform interface every evaluated model exposes.

Anything that can turn text into PCM is evaluable: our own artifact, a
competitor baseline, a runtime-in-browser driving through automation, or
a training checkpoint. Adapters are intentionally thin; the harness owns
text selection, timing measurement and scoring so adapters cannot game
the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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

    def seed_synthesis(self, seed: int, key: str) -> None:
        """Make this utterance's synthesis deterministic under `seed`.

        `key` identifies the utterance, so the same (seed, key) pair yields
        the same draws regardless of suite order or how many utterances ran
        before it. Adapters whose synthesis is deterministic ignore this;
        adapters that sample from a global RNG implement it so a seeded run
        is actually reproducible.
        """


def load_synthesizer(spec: str) -> Synthesizer:
    """Spec format: 'kind' or 'kind:arg'. Implemented adapters are added
    here as they land; unknown kinds fail loudly rather than silently
    skipping a baseline."""
    kind, _, arg = spec.partition(":")
    if kind == "verb":
        # 'verb:<inner-spec>': verbalize synth input through the committed
        # runtime verbalizer before the inner model sees it (design:
        # docs/research/2026-12-23-verbalizer-integration-design.md). The
        # inner spec keeps its own colons ('verb:pocket:spanish').
        from ttseval.synth.verb_adapter import VerbalizedSynth

        if not arg:
            raise ValueError("verb: spec requires an inner synthesizer spec, e.g. verb:pocket:spanish")
        return VerbalizedSynth(load_synthesizer(arg))
    if kind == "piper":
        from ttseval.synth.piper_adapter import PiperSynth

        return PiperSynth(model_path=arg or None)
    if kind == "kitten":
        from ttseval.synth.kitten_adapter import KittenSynth

        # `graph=<path>` selects a custom exported ONNX graph instead of the
        # model's own file. It is a flag rather than a positional, because
        # the positional slots are the model, the weights and the voice.
        graph = None
        if "graph=" in arg:
            head, _, tail = arg.rpartition("graph=")
            graph = tail
            arg = head.rstrip(":")
        parts = arg.split(":") if arg else ["pico"]
        prepack = True
        while parts and parts[-1] == "noprepack":
            prepack = False
            parts.pop()
        return KittenSynth(*parts, prepack=prepack, graph=graph)
    if kind == "kitten-wasm":
        from ttseval.synth.kitten_wasm_adapter import KittenWasmSynth

        parts = arg.split(":") if arg else ["int4"]
        return KittenWasmSynth(*parts)
    if kind == "pack":
        from ttseval.synth.pack_adapter import PackSynth, _pack_root

        # 'pack' -> the pack for the suite's language is not known here, so the
        # spec must name one: 'pack:ca' or 'pack:<dir>'. The directory form
        # wins when it exists on disk.
        if not arg:
            raise ValueError("pack: spec requires a language or a pack directory, e.g. pack:ca")
        candidate = Path(arg).expanduser()
        if candidate.exists():
            pack_dir = candidate
        else:
            pack_dir = _pack_root() / arg
        return PackSynth(pack_dir)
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
        # 'tokenizer=/path' overrides the derived config's tokenizer_path —
        # required for cross-language fine-tunes whose tokenizer differs from
        # the donor config's (ko: english.yaml arch + ko_tokenizer.json)
        # 'langs=ko' declares which suite langs the artifact serves (default:
        # the langs mapped to the pocket language name)
        parts = [x for x in arg.split(":") if x]
        language_names = set(_LANG_TO_POCKET.values())
        language = next((x for x in parts if x in language_names), "english")
        weights = next((x[len("weights="):] for x in parts if x.startswith("weights=")), None)
        tokenizer = next((x[len("tokenizer="):] for x in parts if x.startswith("tokenizer=")), None)
        langs = next((x[len("langs="):].split(",") for x in parts if x.startswith("langs=")), None)
        voice = next((x for x in parts if x not in language_names
                      and not x.startswith(("weights=", "tokenizer=", "langs="))), None)
        return PocketSynth(voice=voice, language=language, weights=weights,
                           tokenizer=tokenizer, langs=langs)
    raise ValueError(f"unknown synthesizer {spec!r}; implemented: piper, kitten, kitten-wasm, phonon, pocket, melo")
