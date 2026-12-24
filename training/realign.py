"""Caption-drift realignment: whisper word-timestamp span recovery.

Validated mechanism (docs/research/2026-12-23-scale-up-integration-plan.md,
2026-12-24 update): YouTube caption timestamps in YODAS drift by seconds in
both offset and duration. The naive cut slices the wrong audio. Realignment
transcribes a generous window with word timestamps and locates the manifest
transcript inside it by fuzzy sequence matching — the true span comes from
the matched words' timestamps, and the match coverage doubles as the
transcript-agreement evidence the admission lattice consumes. This unifies
realignment with the agreement gate: a segment whose caption content does
not occur in the window simply yields no match, which is the correct reject.

Design discipline:
- never trust the caption timing, only the caption text;
- coverage threshold is a floor on matched transcript words in order;
- the tight cut keeps small padding because word timestamps are themselves
  approximate at the edges.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

# generous window padding around the captioned span (seconds each side);
# measured drift is within +-4 s on the validation sample.
WINDOW_PAD_SEC = 4.0
# fraction of transcript words that must match in order for the segment to
# be realigned at all. 0.6 is lenient; the admission lattice's CER lane is
# the strict gate downstream.
MIN_COVERAGE = 0.6
# edge padding kept around the matched span in the final cut
EDGE_PAD_SEC = 0.12


@dataclass
class RealignResult:
    start: float  # window-relative seconds
    end: float
    coverage: float
    matched_words: int
    ref_words: int
    # word-level detail for pause-aware splitting in the consume stage:
    # hypothesis words inside the matched span as (norm, start_s, end_s),
    # the sequence-matcher blocks mapping ref<->hyp positions, and the
    # normalized reference words.
    hyp_words: list | None = None
    blocks: list | None = None
    ref_seq: list | None = None


def norm_word(w: str) -> str:
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ]", "", w)




# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

ULTRA_MODEL_DEFAULT = "/Volumes/Sandisk/agents/cache/transcribe/parakeet-ultra-Q8_0.gguf"
ULTRA_LIBRARY = "/Volumes/Sandisk/agents/cache/transcribe/transcribe-native-macos-arm64-metal/libtranscribe.dylib"


class UltraEngine:
    """parakeet-ultra through transcribe.cpp python bindings. One model load
    serves many clips — instantiate once per batch job. User directive
    2026-12-24: whisper is retired from the acquisition pipeline in favor of
    sub-1B models at much better RTF; ultra measures ~29x realtime warm on
    the M4 Air (whisper-small ~4x) at better es/fr WER (fleurs es 3.06 q8_0).
    """

    def __init__(self, model_path: str = ULTRA_MODEL_DEFAULT):
        import os
        os.environ.setdefault("TRANSCRIBE_LIBRARY", ULTRA_LIBRARY)
        import transcribe_cpp
        self._tc = transcribe_cpp
        self.model = transcribe_cpp.Model(model_path)
        self.session = self.model.session()

    def transcribe_words(self, pcm) -> list:
        """Returns [(normalized_word, start_s, end_s)] like the whisper path."""
        result = self.session.run(pcm)
        words = []
        for w in result.words:
            nw = norm_word(w.text)
            if nw:
                words.append((nw, w.t0_ms / 1000.0, w.t1_ms / 1000.0))
        return words

    def close(self):
        try:
            self.session.close()
            self.model.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class WhisperEngine:
    """Legacy whisper-small engine, retained only for reproduction of earlier
    measurements; not used in the pipeline per the 2026-12-24 directive."""

    def __init__(self):
        from faster_whisper import WhisperModel
        self.model = WhisperModel("small", device="cpu", compute_type="int8")

    def transcribe_words(self, pcm) -> list:
        segs, _info = self.model.transcribe(pcm, beam_size=1, word_timestamps=True)
        words = []
        for s in segs:
            for w in (s.words or []):
                nw = norm_word(w.word)
                if nw:
                    words.append((nw, float(w.start), float(w.end)))
        return words



def realign_window(pcm, transcript: str, model) -> RealignResult | None:
    """Locate transcript inside a pcm window (16k mono float32). ``model`` is
    any engine with transcribe_words(pcm) — UltraEngine in the pipeline.
    Returns None when the content is absent."""
    words = model.transcribe_words(pcm)
    ref = [r for r in (norm_word(t) for t in transcript.split()) if r]
    if len(words) < 3 or len(ref) < 2:
        return None
    hyp_seq = [w[0] for w in words]
    sm = difflib.SequenceMatcher(None, ref, hyp_seq, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
    if not blocks:
        return None
    matched = sum(b.size for b in blocks)
    coverage = matched / len(ref)
    if coverage < MIN_COVERAGE:
        return None
    hyp_idx = sorted((b.b, b.b + b.size) for b in blocks)
    first = min(h[0] for h in hyp_idx)
    last = max(h[1] for h in hyp_idx) - 1
    start = max(0.0, words[first][1] - EDGE_PAD_SEC)
    end = words[last][2] + EDGE_PAD_SEC
    return RealignResult(start=start, end=end, coverage=round(coverage, 3),
                         matched_words=matched, ref_words=len(ref),
                         hyp_words=words[first:last + 1], blocks=blocks,
                         ref_seq=ref)
