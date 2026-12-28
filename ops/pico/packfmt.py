"""Extra per-frame features for a prepared pack, alongside the existing ones.

The pack format v1 carries three things: `audio.i16` (the samples), `f0.f16`
(pitch in Hz every 300 samples, 0 where unvoiced, harvested by WORLD) and
`rows.jsonl` (the offsets and the tokens).

Format v2 adds five more, each in its own file beside the others, so a v1
pack still loads unchanged:

    energy.f16   per-frame RMS energy in dB, at the same 300-sample hop as f0
    voiced.f16   per-frame voiced probability in [0, 1], same hop
    tilt.f16     per-frame spectral tilt in dB, same hop
    pauses.jsonl one record per pause in a row: where it starts and ends
    f0b.f16      a second pitch estimate, from Praat, same hop as f0

The pause boundaries are stored rather than derived, because the round plan
asks for silence and pause boundaries as pack contents. They are written once
by the writer that measured them, so there is no second copy that can drift.

The second pitch extractor is stored rather than only compared, because
`train.py:mend` repairs octave errors by hand and a stored second opinion is
what lets a later training run decide, per frame, which tracker to believe.
Praat is the extractor: WORLD harvest and Praat autocorrelation fail in
different ways, and the disagreement between them is the signal.

Everything here is additive and optional. A row that names no feature file
simply has no feature, and `Rows` reports that rather than failing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Format versions. Version 1 is the original three-file pack.
FORMAT_VERSION = 2
SUPPORTED_VERSIONS = (1, 2)

# The hop the feature tracks share with f0.f16.
HOP = 300

# The per-frame feature files, and the key each one is stored under in a row.
# These are all at the same hop as the pitch track.
FEATURE_FILES = {
    "energy": "energy.f16",
    "voiced": "voiced.f16",
    "tilt": "tilt.f16",
    "f0b": "f0b.f16",
}

# The file that holds the pause boundaries, one JSON record per pause.
PAUSE_FILE = "pauses.jsonl"

# The per-frame files, as opposed to the per-row pause file.
TRACK_FILES = tuple(FEATURE_FILES.values())


@dataclass(frozen=True)
class Features:
    """The extra tracks for one row, all at the same hop as the pitch track.

    Each array is float32 and may be empty when the row has no such track.
    `pauses` is a list of (start, end) sample positions.
    """

    energy: np.ndarray
    voiced: np.ndarray
    tilt: np.ndarray
    f0b: np.ndarray
    pauses: list[tuple[int, int]] = field(default_factory=list)

    def __len__(self) -> int:
        return max(len(self.energy), len(self.voiced), len(self.tilt), len(self.f0b))


def empty_features() -> Features:
    return Features(
        np.zeros(0, np.float32), np.zeros(0, np.float32),
        np.zeros(0, np.float32), np.zeros(0, np.float32),
    )


def read_version(rows_path: Path) -> int:
    """The format version of a pack, from the first row.

    A pack written before the version existed has no version field and is
    version 1. Reading it must not fail, because every pack already on disk
    is version 1 and the whole point of the change is that those packs keep
    working.
    """
    with Path(rows_path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            version = int(row.get("format_version", 1))
            if version not in SUPPORTED_VERSIONS:
                raise ValueError(
                    f"pack format version {version} is newer than this code supports "
                    f"({SUPPORTED_VERSIONS}); the pack was written by a newer tool"
                )
            return version
    return 1


def feature_offset(row: dict, name: str) -> tuple[int, int]:
    """The (offset, length) of a feature track inside its file.

    The row stores these under the same key the file is named by, so
    `energy` in the row points into `energy.f16`.
    """
    entry = row.get(name)
    if not entry:
        return 0, 0
    off, n = entry
    return int(off), int(n)


def pause_boundaries(energy_db: np.ndarray, voiced: np.ndarray, hop: int = HOP) -> list[tuple[int, int]]:
    """The sample positions where each pause starts and where it ends.

    A pause is a stretch of at least one frame that is neither voiced nor
    loud, bracketed by speech. The boundary is reported in samples rather
    than frames so it can be compared against the audio directly.

    The thresholds are deliberately relative to the row's own loudness rather
    than absolute, because the packs are normalized to one speech level and an
    absolute dB threshold would mean something different in every row.

    This is the measurement the writer makes. The result is stored in the
    pack, so the reader does not have to measure it again.
    """
    if len(energy_db) == 0:
        return []
    e = np.asarray(energy_db, np.float32)
    v = np.asarray(voiced, np.float32)
    n = min(len(e), len(v))
    e, v = e[:n], v[:n]
    if n == 0:
        return []
    # Unvoiced and quiet: the frame is silence or a low-energy consonant.
    loud = float(np.percentile(e, 90))
    quiet = e < (loud - 25.0)
    silent = quiet & (v < 0.5)
    out: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if j - i >= 1 and i > 0 and j < n:
            out.append((i * hop, j * hop))
        i = j
    return out


def write_row_features(row: dict, name: str, offset: int, count: int) -> None:
    """Record a feature track's position in a row."""
    row[name] = [int(offset), int(count)]


def pause_record(index: int, spk: str, text: str, off: int, n: int, start: int, end: int) -> dict:
    """One pause boundary record, as it is written to the pause file.

    The row index and the row's own offsets are both in the record. The
    offsets are the key the reader uses, because they identify the row on its
    own: a caller that read the row straight out of rows.jsonl has the same
    offsets as a caller that went through `Rows`, and both must find the same
    pauses. The index is there for a human reading the file.
    """
    return {"row": int(index), "spk": spk, "text": text,
            "off": int(off), "n": int(n), "start": int(start), "end": int(end)}


def read_pauses(path: Path) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """The pauses of a pack, keyed by the (offset, length) of their row.

    A pack written before the pause file existed has none, and that is not an
    error: the key is simply absent.
    """
    p = Path(path) / PAUSE_FILE
    out: dict[tuple[int, int], list[tuple[int, int]]] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        out.setdefault((int(rec["off"]), int(rec["n"])), []).append(
            (int(rec["start"]), int(rec["end"]))
        )
    return out
