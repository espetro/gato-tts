"""Tests for training/shardprep.py: pure selection/manifest logic on synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.shardprep import (
    Clip,
    index_librispeech_extract,
    parse_librispeech_transcript,
    select_clips,
    write_manifest,
)

sf = pytest.importorskip("soundfile")


def _clip(clip_id: str, duration: float, speaker: str = "19") -> Clip:
    return Clip(clip_id=clip_id, path=f"clips/{clip_id}.flac", duration=duration,
                transcript=f"transcript of {clip_id}", speaker=speaker)


def test_parse_librispeech_transcript():
    text = "19-198-0000 chapter one\n19-198-0001 the room grew quiet\n\n  19-198-0002  leading spaces "
    parsed = parse_librispeech_transcript(text)
    assert parsed == {
        "19-198-0000": "chapter one",
        "19-198-0001": "the room grew quiet",
        "19-198-0002": "leading spaces",
    }


def test_select_clips_is_deterministic_and_bounded():
    clips = [_clip(f"{i:04d}", duration=1.0 + i * 0.5) for i in range(50)]
    a = select_clips(clips, limit=20, seed=7)
    b = select_clips(clips, limit=20, seed=7)
    assert [c.clip_id for c in a] == [c.clip_id for c in b]
    assert len(a) == 20
    # Duration bounds applied: 1.0 + 22*0.5 = 12.0 is the max eligible.
    assert all(1.0 <= c.duration <= 12.0 for c in a)
    c = select_clips(clips, limit=20, seed=8)
    assert [x.clip_id for x in a] != [x.clip_id for x in c], "different seed, different shard"


def test_select_clips_respects_limit_and_stable_order():
    clips = [_clip(f"{i:04d}", duration=3.0) for i in range(10)]
    selected = select_clips(clips, limit=4, seed=0)
    assert [c.clip_id for c in selected] == sorted(c.clip_id for c in selected)


def test_write_manifest_upstream_schema(tmp_path):
    clips = [_clip("19-198-0000", 2.5), _clip("19-198-0001", 4.0)]
    manifest = write_manifest(clips, tmp_path / "shard_manifest.jsonl")
    lines = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert lines == [
        {"path": "clips/19-198-0000.flac", "duration": 2.5, "transcript": "transcript of 19-198-0000"},
        {"path": "clips/19-198-0001.flac", "duration": 4.0, "transcript": "transcript of 19-198-0001"},
    ]


def test_index_librispeech_extract_on_synthetic_tree(tmp_path):
    """A mini LibriSpeech tree with wav stand-ins exercises the indexing."""
    import numpy as np

    chapter = tmp_path / "LibriSpeech" / "dev-clean" / "19" / "198"
    chapter.mkdir(parents=True)
    for utt, seconds in (("19-198-0000", 2.0), ("19-198-0001", 5.0), ("19-198-0002", 30.0)):
        sf.write(str(chapter / f"{utt}.flac"),
                 np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    (chapter / "19-198.trans.txt").write_text(
        "19-198-0000 hello world\n19-198-0001 a longer utterance\n19-198-0002 too long for the shard\n"
    )
    clips = index_librispeech_extract(tmp_path)
    assert len(clips) == 3
    by_id = {clip.clip_id: clip for clip in clips}
    assert by_id["19-198-0000"].duration == pytest.approx(2.0, abs=0.05)
    assert by_id["19-198-0000"].transcript == "hello world"
    assert by_id["19-198-0000"].speaker == "19"
    selected = select_clips(clips, limit=10, seed=0)
    assert "19-198-0002" not in [c.clip_id for c in selected], "30 s clip exceeds MAX_DURATION_SEC"
