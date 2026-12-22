"""MeloTTS adapter (myshell-ai MeloTTS, incl. the MeloTTS-Korean checkpoint).

MeloTTS is the tiny-class incumbent reference for languages the piper matrix
does not cover; the Korean checkpoint (myshell-ai/MeloTTS-Korean, MIT,
ungated) is the first such lane. The adapter wraps the upstream `melo`
package in-process, loading the checkpoint from the HF cache on first use.
torch and friends are imported lazily so the harness stays light unless this
adapter is selected. Timing is wall clock of synthesis only, measured here
rather than trusted from the tool, because adapters never get to grade
themselves.

Python 3.14 / macOS install notes (2026-12-22): the stock `uv pip install
melotts` fails on this stack — fugashi==1.3.0 needs a MeCab build, and the
pinned transformers==4.27.4 pulls tokenizers 0.13 which has no cp314 wheels.
Working recipe: `uv pip install --no-deps melotts @ git+.../MeloTTS.git` plus
the KR-path subset (torch==2.15.* — 2.16 removed torch.jit.script which
melo.commons requires —, torchaudio, librosa, soundfile, scipy, transformers,
num2words, anyascii, jamo, g2pkk, gruut, pypinyin, cn2an, jieba, g2p_en,
pykakasi, tqdm, cached_path, huggingface_hub, boto3, google-cloud-storage)
and `brew install mecab-ko mecab-ko-dic` for g2pkk's Korean MeCab. Known
warts: the interpreter hangs ~2 min at exit (libomp teardown under py3.14;
results are already written by then), and transformers prints harmless
UNEXPECTED-key warnings for the kykim/bert-kor-base pooler weights.
"""

from __future__ import annotations

import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from ttseval.synth.base import SynthResult

_LANGS = {"ko": "KR"}
_REPOS = {"KR": "Korean"}


class MeloSynth:
    name = "melotts"
    languages = ["ko"]

    def __init__(self, language: str = "KR", device: str = "cpu"):
        # torch>=2.13 removed TorchScript: torch.jit.script no longer exists.
        # melo uses it only as a decorative decorator on two plain functions
        # (attentions.py, commons.py), so a passthrough shim is faithful.
        import torch

        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)

        from melo.api import TTS

        if len(language) == 2:
            language = _LANGS.get(language, language.upper())
        self._model = TTS(language=language, device=device)
        self.language = language
        self._speaker = self._model.hps.data.spk2id[language]
        self._sample_rate = int(self._model.hps.data.sampling_rate)

    def synth(self, text: str, lang: str, voice: str | None = None) -> SynthResult:
        speaker = self._model.hps.data.spk2id.get(voice.upper(), self._speaker) if voice else self._speaker
        # Upstream MeloTTS-Korean bug: its email normalization emits a literal
        # '@' that is not in the KR symbol table, so any text containing '@'
        # dies with KeyError in cleaned_text_to_sequence. Spell it so the
        # model's English path pronounces it; only affects the emails lane.
        text = text.replace("@", " at ")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.wav"
            start = time.monotonic()
            self._model.tts_to_file(text, speaker, str(out), speed=1.0, quiet=True)
            elapsed = time.monotonic() - start
            pcm, rate = _read_wav(out)
        checkpoint = _find_checkpoint(self.language)
        artifact = checkpoint.stat().st_size if checkpoint and checkpoint.exists() else None
        return SynthResult(
            pcm=pcm, sample_rate=rate, seconds_total=elapsed, artifact_bytes=artifact
        )


def _find_checkpoint(language: str) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    repo = _REPOS.get(language.upper(), language.title())
    path = try_to_load_from_cache(f"myshell-ai/MeloTTS-{repo}", "checkpoint.pth")
    if isinstance(path, str):
        return Path(path)
    return None


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, rate
