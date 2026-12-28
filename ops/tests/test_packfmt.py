"""The format v2 pack: the extra tracks, and that a v1 pack still loads.

The tests that matter here are the ones about backward compatibility. A
format change that breaks the packs already on disk is not a format change,
it is a data loss, so the v1 cases are written as round trips through the
real reader rather than as assertions about the writer's internals.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pico"))

import features  # noqa: E402
import packfmt  # noqa: E402
import pico  # noqa: E402


def write_v1_pack(path: Path, n_rows: int = 3, samples: int = 3000) -> None:
    """A pack in the original format: audio, pitch and rows, nothing else."""
    path.mkdir(parents=True, exist_ok=True)
    audio, f0 = [], []
    rows = []
    off = nf = 0
    for i in range(n_rows):
        n = samples
        x = (np.sin(np.arange(n) * 0.05) * 0.3 * 32767).astype("<i2")
        frames = n // packfmt.HOP
        f = (np.full(frames, 120.0 + i, np.float32)).astype("<f2")
        audio.append(x)
        f0.append(f)
        rows.append({"off": off, "n": n, "f0": nf, "nf": frames,
                     "spk": f"s{i}", "text": f"line {i}", "tok": [1, 2],
                     "split": "train"})
        off += n
        nf += frames
    (path / "audio.i16").write_bytes(b"".join(a.tobytes() for a in audio))
    (path / "f0.f16").write_bytes(b"".join(f.tobytes() for f in f0))
    (path / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def add_features(path: Path) -> None:
    """Give a pack the v2 feature files, as prepare.py would."""
    rows = [json.loads(x) for x in (path / "rows.jsonl").read_text().splitlines() if x.strip()]
    # Real content: a constant track per row, so the reader can check offsets.
    for name in packfmt.TRACK_FILES:
        buf = bytearray()
        for i, r in enumerate(rows):
            frames = r["n"] // packfmt.HOP
            vals = np.full(frames, 10.0 + i, np.float32).astype("<f2")
            r[name] = [len(buf) // 2, frames]
            buf += vals.tobytes()
        (path / name).write_bytes(bytes(buf))
    for r in rows:
        r["format_version"] = packfmt.FORMAT_VERSION
    (path / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    # The pause file: one pause in the middle row.
    pauses = [{"row": 1, "spk": "s1", "text": "line 1",
               "off": rows[1]["off"], "n": rows[1]["n"], "start": 600, "end": 900}]
    (path / packfmt.PAUSE_FILE).write_text(
        "".join(json.dumps(p) + "\n" for p in pauses), encoding="utf-8"
    )


def test_a_v1_pack_loads_and_reports_version_1(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack")
    assert len(rows) == 3
    assert packfmt.read_version(tmp_path / "pack" / "rows.jsonl") == 1


def test_a_v1_pack_has_no_feature_tracks_and_that_is_not_an_error(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack")
    f = rows.features(rows.rows[0])
    assert len(f.energy) == 0
    assert len(f.voiced) == 0
    assert len(f.tilt) == 0
    assert len(f.f0b) == 0
    assert f.pauses == []


def test_the_v1_audio_and_pitch_are_unchanged_by_the_feature_files(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    before = pico.Rows(tmp_path / "pack")
    wav_before = before.wav(before.rows[1]).copy()
    f0_before = before.f0(before.rows[1]).copy()
    add_features(tmp_path / "pack")
    after = pico.Rows(tmp_path / "pack")
    assert np.array_equal(wav_before, after.wav(after.rows[1]))
    assert np.array_equal(f0_before, after.f0(after.rows[1]))


def test_a_v2_pack_reports_version_2(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    add_features(tmp_path / "pack")
    assert packfmt.read_version(tmp_path / "pack" / "rows.jsonl") == 2


def test_a_v2_pack_returns_its_feature_tracks(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    add_features(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack")
    f = rows.features(rows.rows[1])
    assert len(f.energy) == rows.rows[1]["n"] // packfmt.HOP
    # The fixture gives row 1 the value 11.0.
    assert np.allclose(f.energy, 11.0)
    assert np.allclose(f.voiced, 11.0)
    assert np.allclose(f.tilt, 11.0)
    # The second pitch extractor is a track like the others.
    assert np.allclose(f.f0b, 11.0)


def test_a_v2_pack_returns_its_pause_boundaries(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    add_features(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack")
    assert rows.features(rows.rows[1]).pauses == [(600, 900)]
    # A row with no pause in the file comes back empty, not an error.
    assert rows.features(rows.rows[0]).pauses == []


def test_the_pause_file_survives_a_split_filter(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    add_features(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack", split="train")
    assert len(rows.rows) == 3
    assert rows.features(rows.rows[1]).pauses == [(600, 900)]


def test_the_features_of_different_rows_do_not_overlap(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    add_features(tmp_path / "pack")
    rows = pico.Rows(tmp_path / "pack")
    f0 = rows.features(rows.rows[0])
    f2 = rows.features(rows.rows[2])
    assert np.allclose(f0.energy, 10.0)
    assert np.allclose(f2.energy, 12.0)


def test_an_unknown_future_version_is_refused(tmp_path: Path):
    write_v1_pack(tmp_path / "pack")
    rows = [json.loads(x) for x in (tmp_path / "pack" / "rows.jsonl").read_text().splitlines() if x.strip()]
    rows[0]["format_version"] = 99
    (tmp_path / "pack" / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="newer than this code supports"):
        packfmt.read_version(tmp_path / "pack" / "rows.jsonl")


def test_an_empty_pack_reports_version_1(tmp_path: Path):
    (tmp_path / "pack").mkdir()
    (tmp_path / "pack" / "rows.jsonl").write_text("", encoding="utf-8")
    assert packfmt.read_version(tmp_path / "pack" / "rows.jsonl") == 1


# --- the measured tracks -------------------------------------------------


def test_energy_is_higher_for_loud_audio_than_for_quiet_audio():
    loud = np.sin(np.arange(24000) * 0.05) * 0.5
    quiet = np.sin(np.arange(24000) * 0.05) * 0.01
    e_loud = features.frame_energy_db(loud)
    e_quiet = features.frame_energy_db(quiet)
    assert len(e_loud) == len(e_quiet) == 24000 // packfmt.HOP
    assert e_loud.mean() > e_quiet.mean() + 20.0


def test_energy_of_silence_is_finite_and_very_low():
    silence = np.zeros(24000, np.float32)
    e = features.frame_energy_db(silence)
    assert np.all(np.isfinite(e))
    assert e.max() < -90.0


def test_voiced_is_one_where_the_pitch_tracker_found_a_pitch():
    x = np.sin(np.arange(24000) * 0.05) * 0.3
    f0 = np.full(len(x) // packfmt.HOP, 120.0, np.float32)
    v = features.frame_voiced(x, f0)
    assert v.shape == (len(x) // packfmt.HOP,)
    assert np.all(v > 0.5)


def test_voiced_is_zero_where_there_is_no_pitch_and_no_energy():
    x = np.zeros(24000, np.float32)
    f0 = np.zeros(len(x) // packfmt.HOP, np.float32)
    v = features.frame_voiced(x, f0)
    assert np.allclose(v, 0.0)


def test_tilt_is_positive_for_a_low_frequency_tone():
    # The convention is low-over-high, so a positive tilt means a dark frame.
    low = np.sin(np.arange(24000) * 2 * np.pi * 200 / 24000) * 0.3
    tilt = features.frame_tilt(low)
    assert np.all(tilt > 0.0)


def test_tilt_is_negative_for_a_high_frequency_tone():
    high = np.sin(np.arange(24000) * 2 * np.pi * 6000 / 24000) * 0.3
    tilt = features.frame_tilt(high)
    assert np.all(tilt < 0.0)


def test_a_dark_tone_has_a_higher_tilt_than_a_bright_one():
    low = np.sin(np.arange(24000) * 2 * np.pi * 200 / 24000) * 0.3
    high = np.sin(np.arange(24000) * 2 * np.pi * 6000 / 24000) * 0.3
    assert features.frame_tilt(low).mean() > features.frame_tilt(high).mean()


def test_pause_boundaries_find_the_gap_between_two_speech_stretches():
    # 1 s of speech, 0.5 s of silence, 1 s of speech, at the 300-sample hop.
    speech = np.sin(np.arange(24000) * 0.05) * 0.3
    gap = np.zeros(12000)
    x = np.concatenate([speech, gap, speech])
    energy = features.frame_energy_db(x)
    voiced = features.frame_voiced(x, np.full(len(x) // packfmt.HOP, 120.0, np.float32))
    bounds = packfmt.pause_boundaries(energy, voiced)
    assert bounds == [(24000, 36000)]


def test_pause_boundaries_of_a_row_with_no_features_is_empty():
    assert packfmt.pause_boundaries(np.zeros(0, np.float32), np.zeros(0, np.float32)) == []
