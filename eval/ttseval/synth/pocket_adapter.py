"""Pocket TTS adapter (Kyutai).

Pocket TTS is both the architecture this project trains on and a baseline
matrix model, so this adapter is the reference for "our own artifact" rows.
It drives the pinned training fork (kyutai-labs/pocket-tts, MIT, checked out
at ~/.cache/tiny-tts/pocket-tts-fork) rather than the PyPI package, so the
evaluated inference path is byte-identical to the training fork pinned in
docs/provenance-register.md.

Measured configuration is the shipping default: language `english`
(config pocket_tts/config/english.yaml, the same weights as english_2026-10,
pinned at hf revision a7056f50 in the config), default generation parameters
from the config (temperature 0.3, sampler_decode_steps 1, eos_threshold -4.0,
fp32, CPU; TTSModel pins torch to one thread), and voice `alba` — the fork's
DEFAULT_VOICE_FALLBACK, i.e. the voice a bare `pocket-tts generate` speaks
with. Weights resolve through the config's weights_path_without_voice_cloning
(the kyutai/pocket-tts repo is auth-gated; both repos carry the identical
model.safetensors LFS object, verified by oid), and the alba voice is the
predefined embedding shipped in the same non-gated repo. No voice cloning is
involved: the embedding is the released default, and has_custom_weights stays
False so predefined voices are legal.

Timing: the model and the voice state load once at adapter construction
(multi-second; a per-utterance subprocess would dwarf synthesis on a 100M
model). Per-utterance seconds_total is the wall clock of generate_audio only
(steady-state generation, copy_state=True so the voice prompt is re-cloned
per call), so RTF is comparable across utterances but excludes model load.
This differs from the piper/phonon adapters, which time a subprocess per
utterance including load; pocket's load cost is reported here instead of
being amortized into every row.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult

_DEFAULT_FORK = "~/.cache/tiny-tts/pocket-tts-fork"
_DEFAULT_LANGUAGE = "english"
_DEFAULT_VOICE = "alba"


def _import_fork():
    """Import pocket_tts from the pinned fork, returning (TTSModel, utils)."""
    fork = Path(os.environ.get("TTSEVAL_POCKET_FORK", _DEFAULT_FORK)).expanduser()
    if not (fork / "pocket_tts" / "__init__.py").exists():
        raise RuntimeError(
            f"pocket-tts fork not found at {fork}; set TTSEVAL_POCKET_FORK to a checkout "
            "of kyutai-labs/pocket-tts (pinned in docs/provenance-register.md)"
        )
    fork_str = str(fork)
    if fork_str not in sys.path:
        sys.path.insert(0, fork_str)
    from pocket_tts import TTSModel
    from pocket_tts.utils import utils as pocket_utils

    return TTSModel, pocket_utils


def _artifact_bytes(model, pocket_utils, language: str, voice: str) -> int | None:
    """On-disk bytes the measured configuration needs: model bundle
    (flow_lm + mimi safetensors) + tokenizer + predefined voice embedding.
    All resolve through the fork's own download helper, which is a no-op
    cache lookup by the time the model and voice state are loaded."""
    try:
        cfg = model.config
        weights_spec = cfg.weights_path if model.has_voice_cloning else cfg.weights_path_without_voice_cloning
        paths = [pocket_utils.download_if_necessary(weights_spec)]
        tokenizer_spec = getattr(cfg.flow_lm, "tokenizer_path", None)
        if tokenizer_spec:
            paths.append(pocket_utils.download_if_necessary(tokenizer_spec))
        # A wav voice prompt is an input, not part of the shipped artifact.
        if not Path(voice).is_file():
            paths.append(
                pocket_utils.download_if_necessary(pocket_utils.get_predefined_voice(language, voice))
            )
        return sum(p.stat().st_size for p in paths)
    except Exception:
        return None


def _derived_config(language: str, weights: str, tokenizer: str | None = None) -> str:
    """Copy the fork's stock <language>.yaml with the safetensors bundle paths
    pointing at a local fine-tuned export. `tokenizer` additionally rewrites
    tokenizer_path — the cross-language case where the fine-tune reset the
    text embedding for a different tokenizer than the donor config ships
    (ko: english.yaml arch + the committed ko_tokenizer.json). Returns the
    derived YAML's path."""
    fork = Path(os.environ.get("TTSEVAL_POCKET_FORK", _DEFAULT_FORK)).expanduser()
    stock = fork / "pocket_tts" / "config" / f"{language}.yaml"
    weights_abs = str(Path(weights).expanduser().resolve())
    if not Path(weights_abs).exists():
        raise RuntimeError(f"fine-tuned weights not found: {weights_abs}")
    tokenizer_abs = None
    if tokenizer is not None:
        tokenizer_abs = str(Path(tokenizer).expanduser().resolve())
        if not Path(tokenizer_abs).exists():
            raise RuntimeError(f"fine-tuned tokenizer not found: {tokenizer_abs}")
    text = stock.read_text()
    lines = []
    for line in text.splitlines():
        if line.startswith("weights_path:") or line.startswith("weights_path_without_voice_cloning:"):
            key = line.split(":", 1)[0]
            lines.append(f"{key}: {weights_abs}")
        elif tokenizer_abs is not None and line.lstrip().startswith("tokenizer_path:"):
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(f"{indent}tokenizer_path: {tokenizer_abs}")
        else:
            lines.append(line)
    # A distilled student has another architecture; its export carries the
    # config edits (training/pocket.py export_safetensors).
    sidecar = Path(weights_abs).with_suffix(".overrides.json")
    if sidecar.exists():
        import json

        import yaml

        raw = yaml.safe_load("\n".join(lines))
        edits = json.loads(sidecar.read_text())
        edits.pop("student_text", None)  # not architecture, see _student_frontend
        for dotted, value in edits.items():
            *parents, leaf = dotted.split(".")
            node = raw
            for key in parents:
                node = node[key]
            node[leaf] = value
        lines = [yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)]
    # Predefined voices resolve by the config file's stem (tts_model.py:1116)
    # and require the config under CONFIGS_DIR, so the derived YAML lives at
    # <configs>/ttseval-finetuned/<language>.yaml — stem stays the language.
    configs_dir = stock.parent
    outdir = configs_dir / "ttseval-finetuned"
    outdir.mkdir(exist_ok=True)
    out = outdir / f"{language}.yaml"
    out.write_text("\n".join(lines) + "\n")
    return str(out)


def _student_frontend(weights: str):
    """The text -> ids function of a student trained on phonemes, else None.
    Loaded by path: the project's `training` package is not importable here
    (the fork has one of the same name)."""
    import importlib.util
    import json

    sidecar = Path(weights).expanduser().with_suffix(".overrides.json")
    name = json.loads(sidecar.read_text()).get("student_text") if sidecar.exists() else None
    if name is None:
        return None
    path = Path(__file__).resolve().parents[3] / "training" / "ipa.py"
    spec = importlib.util.spec_from_file_location("tiny_tts_ipa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FRONTENDS[name.removeprefix("ipa-")]


_LANG_TO_POCKET = {"en": "english", "es": "spanish", "fr": "french", "de": "german"}


class PocketSynth:
    name = "pocket"

    def __init__(self, voice: str | None = None, language: str = _DEFAULT_LANGUAGE,
                 weights: str | None = None, tokenizer: str | None = None,
                 langs: list[str] | None = None):
        self.language = language
        self.languages = langs or [
            code for code, name in _LANG_TO_POCKET.items() if name == language
        ]
        self._voice = voice or _DEFAULT_VOICE
        TTSModel, pocket_utils = _import_fork()
        self._pocket_utils = pocket_utils
        if weights is not None:
            # Fine-tuned artifact lane: the stock language config with both
            # bundle paths swapped for the local exported safetensors, plus
            # an optional tokenizer_path override for cross-language
            # fine-tunes. download_if_necessary passes plain paths through.
            self._config_path = _derived_config(language, weights, tokenizer)
            self._model = TTSModel.load_model(config=self._config_path)
            frontend = _student_frontend(weights)
            if frontend is not None:
                # Only the ids the model reads change; long texts are still
                # split with the stock tokenizer, as for a spelling student.
                import torch

                self._model.flow_lm.conditioner.prepare = (
                    lambda text: torch.tensor([frontend(text)]))
        else:
            if tokenizer is not None or langs is not None:
                raise ValueError(
                    "tokenizer=/langs= spec parts only apply to the weights= "
                    "fine-tuned lane"
                )
            self._model = TTSModel.load_model(language=self.language)
        self._state = self._model.get_state_for_audio_prompt(self._voice)
        self._artifact = _artifact_bytes(self._model, pocket_utils, self.language, self._voice)
        # Decode one latent frame per call, not "every queued frame in one call".
        #
        # The fork's default (max_decoder_frames_per_call=0) drains the latent
        # queue with get_nowait(), so how many frames land in a single Mimi
        # decode call depends on a race against the producer thread. Same
        # latents, different batching, and the convnet's float accumulation
        # order changes: measured max diff ~3e-7 on a handful of near-zero
        # samples. Those sign flips are inaudible but faster-whisper turns
        # them into different WER, which silently destroys the paired
        # comparison the int4 PTQ gate depends on.
        #
        # Pinning this makes a seeded run reproduce bit-identical audio across
        # processes (verified: the same sha256 over repeated fresh-process
        # synthesis). It changes only the batching, not the decoded content,
        # so measured audio is the same up to float rounding.
        self._model.max_decoder_frames_per_call = 1

    @property
    def voice(self) -> str:
        return self._voice

    def seed_synthesis(self, seed: int, key: str) -> None:
        """Seed the sampler deterministically per utterance.

        Pocket's flow_lm samples fresh Gaussian noise per generated token
        from torch's global RNG (flow_lm.py: `torch.nn.init.normal_`), so two
        unseeded runs of the SAME weights produce different audio and any
        WER delta between them mixes sampling noise with the effect under
        test (e.g. an int4 PTQ tax).

        Deriving the per-utterance seed from (seed, key) rather than seeding
        once at construction makes the draw independent of suite order and
        of how many utterances ran before it, so runs can be compared
        utterance-by-utterance. The voice-prompt prefill happens once at
        construction and does not consume this stream.
        """
        import hashlib

        import torch

        digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        torch.manual_seed(int.from_bytes(digest[:8], "big") % (2**31))

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        if lang not in self.languages:
            raise ValueError(
                f"this pocket instance serves {self.languages}, got {lang!r}; "
                "instantiate with the matching language variant"
            )
        if voice is not None and voice != self._voice:
            raise ValueError(
                f"pocket adapter loads one voice state at construction ({self._voice!r}); "
                f"got voice={voice!r}. Instantiate a second adapter for another voice."
            )
        start = time.monotonic()
        audio = self._model.generate_audio(self._state, text)
        elapsed = time.monotonic() - start
        pcm = audio.detach().cpu().numpy().astype(np.float32)
        return SynthResult(
            pcm=pcm,
            sample_rate=int(self._model.sample_rate),
            seconds_total=elapsed,
            artifact_bytes=self._artifact,
        )
