"""Tests for speaker balancing in training/shardprep.py.

The shard builders used to accept clips in whatever order they came, so one
voice could take a third of the shard (measured: 115 of 320 clips on speaker
10246 in the Spanish shard, 98 of 320 on speaker 2422 in the German one).
These tests cover the cap: skewed input, the spread over the books that are
actually available, the fallback when there are too few groups, and the
determinism the rest of the pipeline depends on.

MLS semantics under test: an utterance id is `<speaker>_<book>_<segment>`, so
a clip counts against its speaker and against its book.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from training import shardprep
from training.shardprep import (
    Clip,
    balance_cap,
    balance_groups,
    build_shard_reservoir,
    build_shard_streaming,
    default_balance_fraction,
    get_spec,
    select_balanced,
    select_clips,
)

sf = pytest.importorskip("soundfile")

SPEC = get_spec("mls", "es")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _mls_clip(speaker: str, book: str, index: int, duration: float = 3.0) -> Clip:
    clip_id = f"{speaker}_{book}_{index:06d}"
    return Clip(clip_id=clip_id, path=f"clips/{clip_id}.flac", duration=duration,
                transcript=f"texto de {clip_id}", speaker=speaker)


def _flac_bytes(seconds: float) -> bytes:
    import numpy as np

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000,
             format="FLAC")
    return buffer.getvalue()


def _tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _mls_corpus(groups: dict[tuple[str, str], int], seconds: float = 3.0) -> bytes:
    """An MLS-shaped archive: `audio/<speaker>/<book>/<utt>.flac` + transcripts."""
    audio: list[tuple[str, bytes]] = []
    lines: list[str] = []
    for (speaker, book), count in groups.items():
        for index in range(count):
            utt = f"{speaker}_{book}_{index:06d}"
            audio.append(
                (f"mls_spanish/data/train/audio/{speaker}/{book}/{utt}.flac",
                 _flac_bytes(seconds))
            )
            lines.append(f"{utt}\ttexto de {utt}")
    transcript = ("mls_spanish/data/train/transcripts.txt", "\n".join(lines).encode())
    return _tar_bytes([transcript, *audio])


def _rows(workdir: Path) -> list[dict]:
    return [json.loads(line)
            for line in (workdir / "shard_manifest.jsonl").read_text().splitlines()]


def _speaker_of(row: dict) -> str:
    """The MLS speaker behind a manifest row ("clips/00003_10246_1234_000001.flac")."""
    stem = Path(row["path"]).name.rsplit(".", 1)[0]
    parts = stem.split("_")
    return parts[1]


def _book_of(row: dict) -> str:
    stem = Path(row["path"]).name.rsplit(".", 1)[0]
    return stem.split("_")[2]


# --------------------------------------------------------------------------
# The cap arithmetic and the group keys
# --------------------------------------------------------------------------

def test_balance_cap_is_ten_percent_of_the_shard():
    assert balance_cap(320, 0.10) == 32
    assert balance_cap(100, 0.10) == 10
    # a small shard still admits one clip per group
    assert balance_cap(10, 0.10) == 1
    # no cap at all
    assert balance_cap(320, 0.0) == 320


def test_balance_cap_scales_with_the_shard_size():
    """The cap is a SHARE of the shard, so it scales with it: an 8000-clip
    shard caps a group at 800 clips, the same 10% the 320-clip shard capped
    at 32. The fractional invariant is what keeps the shard's voice mix the
    same at every size (docs/research/2026-12-22-scaleup-shard-plan.md).
    """
    assert balance_cap(8000, 0.10) == 800
    assert balance_cap(6545, 0.10) == 654
    assert balance_cap(13090, 0.10) == 1309
    for limit in (320, 8000, 13090):
        assert balance_cap(limit, 0.10) == int(limit * 0.10)


def test_the_cap_needs_the_same_number_of_groups_at_any_shard_size():
    """A 10% cap is satisfiable with ten distinct groups whatever the shard
    size: the number of voices a shard must draw from does not grow with the
    shard, only the per-voice count does. A larger shard therefore spreads
    over MORE voices only because the corpus offers more of them.
    """
    for limit in (320, 8000, 13090):
        groups_needed = -(-limit // balance_cap(limit, 0.10))  # ceil
        assert groups_needed == 10, limit


def test_balance_groups_carry_the_speaker_and_the_mls_book():
    clip = _mls_clip("10246", "1234", 1)
    assert balance_groups(clip.clip_id, clip.speaker, "mls") == \
        ("spk:10246", "book:1234")
    # other corpora are capped on the speaker axis only
    assert balance_groups("19-198-0000", "19", "transtxt") == ("spk:19",)


def test_mls_is_balanced_by_default_and_the_pilot_is_not():
    """The LibriSpeech pilot shard must stay reproducible, so balancing is an
    MLS default, not a global one."""
    assert default_balance_fraction(get_spec("mls", "de")) == 0.10
    assert default_balance_fraction(get_spec("librispeech", "en")) is None


# --------------------------------------------------------------------------
# Pure selection
# --------------------------------------------------------------------------

def test_select_clips_caps_a_dominant_speaker():
    clips = [_mls_clip("900", "11", i) for i in range(100)]
    for speaker in range(901, 913):
        for index in range(5):
            clips.append(_mls_clip(str(speaker), str(20 + speaker), index))

    selected = select_clips(clips, limit=20, seed=3,
                            balance_fraction=0.10, indexer="mls")
    assert len(selected) == 20
    counts = Counter(c.speaker for c in selected)
    assert max(counts.values()) == 2, counts
    assert counts["900"] == 2, "the dominant speaker must be capped, not dropped"
    assert len(counts) >= 10, counts


def test_select_clips_spreads_over_the_books_that_are_available():
    """Many speakers, few books per speaker: the book axis binds alongside the
    speaker axis, and every book stays under the cap."""
    clips = []
    for speaker in range(10):
        for book in (f"{speaker}a", f"{speaker}b"):
            for index in range(5):
                clips.append(_mls_clip(str(speaker), book, index))

    selected = select_clips(clips, limit=20, seed=1,
                            balance_fraction=0.10, indexer="mls")
    assert len(selected) == 20
    books = Counter(clip.clip_id.split("_")[1] for clip in selected)
    assert max(books.values()) == 2, books
    assert len(books) >= 10


def test_select_clips_falls_back_when_there_are_too_few_groups():
    """One speaker, one book: the cap cannot be honoured, the shard is filled."""
    clips = [_mls_clip("900", "11", i) for i in range(30)]
    selected = select_clips(clips, limit=10, seed=0,
                            balance_fraction=0.10, indexer="mls")
    assert len(selected) == 10
    assert Counter(c.speaker for c in selected) == {"900": 10}


def test_select_clips_under_balancing_is_deterministic():
    clips = [_mls_clip("900", "11", i) for i in range(40)]
    for speaker in range(901, 910):
        for index in range(4):
            clips.append(_mls_clip(str(speaker), str(20 + speaker), index))

    a = select_clips(clips, limit=20, seed=7, balance_fraction=0.10, indexer="mls")
    b = select_clips(clips, limit=20, seed=7, balance_fraction=0.10, indexer="mls")
    assert [c.clip_id for c in a] == [c.clip_id for c in b]
    c = select_clips(clips, limit=20, seed=8, balance_fraction=0.10, indexer="mls")
    assert [x.clip_id for x in a] != [x.clip_id for x in c]


def test_select_balanced_reports_the_relaxed_cap():
    clips = [_mls_clip("900", "11", i) for i in range(10)]
    groups_fn = lambda clip: balance_groups(clip.clip_id, clip.speaker, "mls")
    selected, counts, relaxed = select_balanced(clips, 5, groups_fn, cap=2)
    assert len(selected) == 5
    assert counts["spk:900"] == 5
    assert relaxed is True


def test_select_clips_without_a_fraction_keeps_the_historical_selection():
    """No cap, no fallback: the pilot selection is untouched."""
    clips = [_mls_clip("900", "11", i) for i in range(30)]
    selected = select_clips(clips, limit=10, seed=0)
    assert len(selected) == 10
    assert Counter(c.speaker for c in selected) == {"900": 10}


# --------------------------------------------------------------------------
# Streaming builder
# --------------------------------------------------------------------------

def test_balanced_streaming_build_caps_the_dominant_speaker(tmp_path):
    groups = {("900", "11"): 100}
    for speaker in range(901, 913):
        groups[(str(speaker), str(20 + speaker))] = 5
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "corpus.tar.gz").write_bytes(_mls_corpus(groups))
    result = build_shard_streaming(SPEC, workdir, limit=20, seed=5)
    assert result["clips"] == 20

    rows = _rows(workdir)
    counts = Counter(_speaker_of(row) for row in rows)
    assert max(counts.values()) == 2, counts
    assert counts["900"] == 2
    assert len(counts) >= 10

    prov = json.loads((workdir / "shard_manifest.provenance.json").read_text())
    assert prov["balanced"] is True
    assert prov["balance_cap"] == 2
    assert prov["balance_cap_relaxed"] is False
    assert prov["max_speaker_clips"] == 2
    # the manifest schema is unchanged
    assert set(rows[0]) == {"path", "duration", "transcript", "speaker"}


def test_balanced_streaming_build_is_deterministic(tmp_path):
    groups = {("900", "11"): 60, ("901", "21"): 40, ("902", "31"): 40}
    payload = _mls_corpus(groups)
    outputs = []
    for name in ("a", "b"):
        workdir = tmp_path / name
        workdir.mkdir()
        (workdir / "corpus.tar.gz").write_bytes(payload)
        build_shard_streaming(SPEC, workdir, limit=12, seed=4)
        outputs.append(_rows(workdir))
    assert outputs[0] == outputs[1]


def test_balanced_streaming_build_fills_the_shard_when_groups_are_scarce(tmp_path):
    """One speaker, one book: the cap cannot hold, the shard is still full."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "corpus.tar.gz").write_bytes(_mls_corpus({("900", "11"): 30}))

    result = build_shard_streaming(SPEC, workdir, limit=10, seed=0)
    assert result["clips"] == 10
    prov = json.loads((workdir / "shard_manifest.provenance.json").read_text())
    assert prov["balance_cap_relaxed"] is True


# --------------------------------------------------------------------------
# Reservoir builder
# --------------------------------------------------------------------------

def test_balanced_reservoir_build_caps_the_dominant_speaker(tmp_path):
    groups = {("900", "11"): 200}
    for speaker in range(901, 941):
        groups[(str(speaker), str(20 + speaker))] = 10
    archive = tmp_path / "corpus.tar.gz"
    archive.write_bytes(_mls_corpus(groups))
    workdir = tmp_path / "work"
    result = build_shard_reservoir(SPEC, workdir, limit=20, seed=2,
                                   url=str(archive))
    assert result["clips"] == 20

    rows = _rows(workdir)
    counts = Counter(_speaker_of(row) for row in rows)
    assert max(counts.values()) == 2, counts
    assert counts["900"] == 2
    assert len(counts) >= 10

    prov = json.loads((workdir / "shard_manifest.provenance.json").read_text())
    assert prov["balanced"] is True
    assert prov["balance_cap"] == 2
    assert prov["balance_cap_relaxed"] is False
    assert prov["reservoir_capacity"] == 20 * shardprep.RESERVOIR_OVERSAMPLE
    assert set(rows[0]) == {"path", "duration", "transcript", "speaker"}


def test_balanced_reservoir_build_is_deterministic(tmp_path):
    archive = tmp_path / "corpus.tar.gz"
    archive.write_bytes(_mls_corpus({("900", "11"): 60, ("901", "21"): 40}))
    outputs = []
    for name in ("a", "b"):
        workdir = tmp_path / name
        build_shard_reservoir(SPEC, workdir, limit=8, seed=9, url=str(archive))
        outputs.append(_rows(workdir))
    assert outputs[0] == outputs[1]


def test_balanced_reservoir_build_fills_the_shard_when_groups_are_scarce(tmp_path):
    archive = tmp_path / "corpus.tar.gz"
    archive.write_bytes(_mls_corpus({("900", "11"): 40}))
    workdir = tmp_path / "work"
    result = build_shard_reservoir(SPEC, workdir, limit=8, seed=0,
                                   url=str(archive))
    assert result["clips"] == 8
    prov = json.loads((workdir / "shard_manifest.provenance.json").read_text())
    assert prov["balance_cap_relaxed"] is True


def test_balancing_can_be_switched_off(tmp_path):
    """A zero fraction means "no cap", for corpora where the old shape matters."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "corpus.tar.gz").write_bytes(_mls_corpus({("900", "11"): 30, ("901", "21"): 5}))
    build_shard_streaming(SPEC, workdir, limit=10, seed=0, balance_fraction=0)
    prov = json.loads((workdir / "shard_manifest.provenance.json").read_text())
    assert prov["balanced"] is False
