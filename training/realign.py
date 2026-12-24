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


def norm_word(w: str) -> str:
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ]", "", w)


def realign_window(pcm, transcript: str, model) -> RealignResult | None:
    """Locate transcript inside a pcm window (16k mono float32) using a
    faster-whisper model instance. Returns None when the content is absent."""
    segs, _info = model.transcribe(pcm, beam_size=1, word_timestamps=True)
    words = []
    for s in segs:
        for w in (s.words or []):
            nw = norm_word(w.word)
            if nw:
                words.append((nw, float(w.start), float(w.end)))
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
                         matched_words=matched, ref_words=len(ref))
