"""Released-pack adapter: the project's own per-language voice packs.

The packs this project ships (`ops/pico/release/<lang>/`) are a Kitten-derived
ONNX decoder plus a `voices.npz` of style vectors and a `model.json` carrying
the language, sample rate and phoneme vocabulary. They are what a user
downloads, so evaluating them is evaluating the product, not a proxy.

This adapter exists because the `kitten` adapter only speaks the eight
languages KittenML publishes (de/en/es/fr/hi/it/pt/ru). The gating languages
of this project are Catalan, Galician and Polish, none of which Kitten ships.
Evaluating our own Catalan release therefore needs an adapter that speaks them.

The inference path is deliberately identical to the shipped `tts.py`: same
ONNX graph, same style vectors, same phoneme conversion (our own rule-based
`ops/pico/phonemes.py`, not espeak-ng), same trailing-silence trimming, same
sentence splitting for long inputs. Only the threading and the seed differ.

Voice names come from the pack's own `voices.npz` keys, so a pack that ships
`female` and `male` evaluates both without a hardcoded list.
"""

from __future__ import annotations

import os
import re
import sys
import time
import json
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult

RATE, FRAME = 24000, 600

# The packs live outside the repository by default; the root is overridable so
# the harness can point at a checkout or a CI cache.
_PACK_ROOT_DEFAULT = "~/.cache/tiny-tts/release"
_PHONEMES_DIR = Path(__file__).resolve().parents[3] / "ops" / "pico"


def _pack_root() -> Path:
    return Path(os.environ.get("TTSEVAL_PACK_ROOT", _PACK_ROOT_DEFAULT)).expanduser()


def _load_phonemes():
    """Import the project's own phoneme converter from ops/pico."""
    if str(_PHONEMES_DIR) not in sys.path:
        sys.path.insert(0, str(_PHONEMES_DIR))
    import phonemes  # noqa: PLC0415

    return phonemes


class PackSynth:
    """One released pack, one language."""

    name = "pack"

    def __init__(
        self,
        pack_dir: str | Path,
        voice: str | None = None,
        threads: int = 2,
        seed: int | None = None,
        postfilter: float | None = None,
        valleys: float = 1.0,
    ):
        import onnxruntime as ort

        self.dir = Path(pack_dir).expanduser()
        if not (self.dir / "model.json").exists():
            raise FileNotFoundError(
                f"no model.json in {self.dir}; a released pack folder has "
                "model.json, model.onnx and voices.npz"
            )
        info = json.loads((self.dir / "model.json").read_text(encoding="utf-8"))
        self.lang = info["lang"]
        self.sample_rate = int(info.get("sample_rate", RATE))
        self.vocab = info["vocab"]

        if seed is not None:
            ort.set_seed(seed)
        self._ort_seed = seed
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._opts = opts
        self._net = ort.InferenceSession(
            str(self.dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        with np.load(self.dir / "voices.npz") as z:
            self._voices = {k: z[k] for k in z.files}
        if not self._voices:
            raise ValueError(f"{self.dir / 'voices.npz'} has no voices")

        self._postfilter = postfilter
        self._valleys = valleys
        self._voice = voice or next(iter(self._voices))
        if self._voice not in self._voices:
            raise ValueError(
                f"voice {self._voice!r} not in {self.dir / 'voices.npz'}; "
                f"available: {', '.join(sorted(self._voices))}"
            )
        self._phonemes = _load_phonemes()
        self._ipa = self._phonemes.LANGS[self.lang]
        self.languages = [self.lang]
        self.name = f"pack-{self.lang}"
        if postfilter:
            tag = f"pf{postfilter:g}" if valleys == 1.0 else f"pf{postfilter:g}v{valleys:g}"
            self.name = f"pack-{self.lang}-{tag}"
        self._artifact = (self.dir / "model.onnx").stat().st_size

    def seed_synthesis(self, seed: int, key: str) -> None:
        """Make this utterance's synthesis deterministic under `seed`.

        The released packs are the same Kitten graph, and it injects Gaussian
        noise through a `RandomNormalLike` node. ONNX Runtime's seed is a
        global stream that a session draws from, so it cannot be reset for
        one run: seeding once at construction makes the first utterance
        reproducible and every later one different. Reproducibility per
        utterance therefore needs a fresh session, and the seed is derived
        from (seed, key) so each utterance draws its own noise and the
        result does not depend on suite order.

        The cost is one session construction per utterance, which is cheap
        relative to synthesis but not free.
        """
        import hashlib

        import onnxruntime as ort

        digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        value = int.from_bytes(digest[:4], "big")
        # The session must be rebuilt even when the seed value is unchanged.
        # The RNG is a global stream that the session advances on every run,
        # so a session that has already run this utterance would draw a
        # different noise realisation the second time. Rebuilding resets the
        # stream, which is what makes the same (seed, key) reproduce.
        ort.set_seed(value)
        self._ort_seed = value
        self._net = ort.InferenceSession(
            str(self.dir / "model.onnx"), self._opts, providers=["CPUExecutionProvider"]
        )

    def _part(self, text: str, voice: str, style=None, speed: float = 1.0) -> np.ndarray:
        ids = self._phonemes.tokens(self._ipa(text), self.vocab)
        vector = self._voices[voice] if style is None else np.asarray(style, dtype=np.float32)
        x, d = self._net.run(
            None,
            {
                "input_ids": np.array([ids], np.int64),
                "style": vector[None].astype(np.float32),
                "speed": np.array([speed], np.float32),
            },
        )
        x = np.clip(x.reshape(-1), -1, 1)
        # drop the trailing silence the duration head reports
        return x[: len(x) - max(0, int(d.reshape(-1)[-1]) - 1) * FRAME]

    def speak(
        self,
        text: str,
        voice: str | None = None,
        style=None,
        speed: float = 1.0,
    ) -> np.ndarray:
        """Samples between -1 and 1 at the pack's sample rate.

        `style` and `speed` override the pack's own voice and speed, which
        the control-response probe needs in order to sweep them.
        """
        voice = voice or self._voice
        if style is None and voice not in self._voices:
            raise ValueError(
                f"voice {voice!r} not in this pack; available: {', '.join(sorted(self._voices))}"
            )
        parts = [text] if len(self._ipa(text)) < 350 else [
            p for p in re.split(r"(?<=[.!?…])\s+", text) if p.strip()
        ]
        long = [p for p in parts if len(self._ipa(p)) > 500]
        if long:
            raise ValueError(f"sentence too long, split it: {long[0][:60]}...")
        chunks = [
            y
            for p in parts
            for y in (self._part(p, voice, style, speed), np.zeros(3600, np.float32))
        ]
        out = np.concatenate(chunks[:-1]) if chunks else np.zeros(0, np.float32)
        if self._postfilter:
            from ttseval.postfilter import postfilter

            out = postfilter(out, self.sample_rate, self._postfilter, valleys=self._valleys)
        return out

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        if lang != self.lang:
            raise ValueError(f"this pack speaks {self.lang!r}, got {lang!r}")
        start = time.monotonic()
        audio = self.speak(text, voice)
        elapsed = time.monotonic() - start
        return SynthResult(
            pcm=np.asarray(audio, dtype=np.float32),
            sample_rate=self.sample_rate,
            seconds_total=elapsed,
            artifact_bytes=self._artifact,
            notes={"voice": voice or self._voice},
        )
