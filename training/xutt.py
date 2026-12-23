"""Cross-utterance voice prompts: kill the continuation shortcut.

Root-caused in docs/research/2026-12-23-es-conditioning-incident.md: upstream's
aligned-cut loader takes the voice prompt from the SAME utterance as the
target (the audio before the cut). On a small finetune shard the model can
then minimize flow loss by memorizing acoustic continuations instead of
reading text — the permutation-loss delta collapses (stock +0.186, trained
+0.009) and synthesis ignores text entirely.

The fix: the voice prompt comes from a DIFFERENT utterance of the same
speaker. The prompt-target pairing is resampled every epoch, so no acoustic
prompt-content correspondence can be learned; text is the only stable
content-bearing signal. This also matches deployment, where the cloning
prompt and the requested text are unrelated.

Implemented as a DataLoader subclass so upstream's loader stays byte-untouched;
only the latent path is overridden (training runs in latent mode). Entries
without a same-speaker donor (single-clip speakers, missing speaker field)
fall back to upstream behavior — the shard linter should flag their share.
"""

from __future__ import annotations

import json
import logging
import random

logger = logging.getLogger(__name__)


def make_cross_utterance_loader_cls(base_cls):
    """Build a DataLoader subclass overriding voice-prompt provenance.

    A factory (not a plain subclass) because the fork's DataLoader class is
    only importable after the fork root goes on sys.path in load_fork_modules.
    """

    class CrossUtteranceDataLoader(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._speaker_by_path = {}
            self._latents_by_path = {}
            self._paths_by_speaker = {}
            for line in self.entries:
                d = json.loads(line)
                path = d["path"]
                self._speaker_by_path[path] = d.get("speaker")
                self._latents_by_path[path] = d.get("latents_file")
                self._paths_by_speaker.setdefault(d.get("speaker"), []).append(path)
            multi = sum(
                1 for paths in self._paths_by_speaker.values() if len(paths) > 1
            )
            logger.info(
                "cross-utterance voice prompts: %d speaker groups with donors",
                multi,
            )

        def _donor_prompt_latents(self, entry):
            """Latents of a random window of a different same-speaker utterance,
            or None when no donor exists (caller falls back upstream-style)."""
            speaker = self._speaker_by_path.get(entry.path)
            candidates = [
                p for p in self._paths_by_speaker.get(speaker, []) if p != entry.path
            ]
            if not candidates:
                return None
            donor_path = self.rng.choice(candidates)
            latents_file = self._latents_by_path.get(donor_path)
            if latents_file is None:
                return None
            lat = self._load_latents(latents_file)
            cap = (
                max(1, int(self.max_voice_prompt_sec * self.frame_rate))
                if self.max_voice_prompt_sec > 0
                else lat.shape[0]
            )
            if lat.shape[0] <= cap:
                window = lat
            else:
                start = self.rng.randint(0, lat.shape[0] - cap)
                window = lat[start : start + cap]
            return self._trim_prompt_frames(window)

        def _sample_latent(self, entry):
            """Upstream _sample_latent with a cross-utterance donor prompt.

            Cut, target and stitch logic are upstream verbatim; only the
            provenance of the voice prompt changes.
            """
            assert self.stitch_frames > 0, f"{entry.path}: latents entry but no meta file loaded"
            assert entry.latents_file is not None, f"{entry.path}: not a latents entry"
            lat = self._load_latents(entry.latents_file)
            cut_frames, text = self._latent_cut(entry, lat.shape[0])
            tokens = self._tokens(text)
            target_frames = self._latent_target_frames(entry, cut_frames, lat.shape[0])
            stitch_frames = min(self.stitch_frames, target_frames)
            stitch = self._load_window_audio(
                entry,
                entry.start + cut_frames / self.frame_rate,
                stitch_frames / self.frame_rate,
            )
            tail = lat[cut_frames + stitch_frames : cut_frames + target_frames]
            prompt = self._donor_prompt_latents(entry)
            if prompt is None:
                prompt = self._latent_prompt(lat, cut_frames)
            return stitch, tokens, prompt, tail, target_frames

        def _load_window_audio(self, entry, start_sec, duration_sec):
            from training.dataloader import audio  # fork's module (overlay context)

            return audio._load_window(entry.path, start_sec, duration_sec, self.sample_rate)

    return CrossUtteranceDataLoader
