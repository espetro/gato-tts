"""The resume path of prepare.py, tested against the files it writes.

The failure mode this is for is an interrupted build: a pack that stopped
mid-group has a last row whose offsets run past the end of one of the files.
Resuming must cut that row and continue, not read past the end of a memory
map and not lose the extra tracks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pico"))

import packfmt  # noqa: E402
import prepare  # noqa: E402


def make_pack(path: Path, n_rows: int, group: int = 50) -> None:
    """A pack with n_rows rows, each with the audio, pitch and feature tracks."""
    path.mkdir(parents=True, exist_ok=True)
    audio = bytearray()
    f0 = bytearray()
    extra = {name: bytearray() for name in packfmt.TRACK_FILES}
    rows = []
    off = nf = 0
    off_extra = 0
    for i in range(n_rows):
        n = 3000
        frames = n // packfmt.HOP
        audio += np.full(n, 1000, "<i2").tobytes()
        f0 += np.full(frames, 120.0, "<f2").tobytes()
        row = {"off": off, "n": n, "f0": nf, "nf": frames,
               "spk": f"s{i}", "text": f"line {i}", "tok": [1, 2], "split": "train",
               "format_version": packfmt.FORMAT_VERSION}
        for name in packfmt.TRACK_FILES:
            extra[name] += np.full(frames, 1.0, "<f2").tobytes()
            row[name] = [off_extra, frames]
        rows.append(row)
        off += n
        nf += frames
        off_extra += frames
    (path / "audio.i16").write_bytes(bytes(audio))
    (path / "f0.f16").write_bytes(bytes(f0))
    for name, buf in extra.items():
        (path / name).write_bytes(bytes(buf))
    (path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # One pause in every row, so the resume has to cut them too.
    pauses = [{"row": i, "spk": f"s{i}", "text": f"line {i}",
               "off": rows[i]["off"], "n": rows[i]["n"], "start": 600, "end": 900}
              for i in range(n_rows)]
    (path / packfmt.PAUSE_FILE).write_text(
        "".join(json.dumps(p) + "\n" for p in pauses), encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in (path / "rows.jsonl").read_text().splitlines() if x.strip()]


def test_resume_on_a_complete_pack_keeps_all_rows(tmp_path: Path):
    make_pack(tmp_path, 100)
    groups, na, nf, extra = prepare.resume(tmp_path, read_rows(tmp_path))
    assert groups == 2
    assert len(read_rows(tmp_path)) == 100
    assert na == 100 * 3000
    assert extra == 100 * (3000 // packfmt.HOP)


def test_resume_cuts_a_row_whose_audio_runs_past_the_file(tmp_path: Path):
    make_pack(tmp_path, 100)
    rows = read_rows(tmp_path)
    # The last row's audio end is past the actual file size.
    (tmp_path / "audio.i16").write_bytes((tmp_path / "audio.i16").read_bytes()[:-100])
    groups, na, nf, extra = prepare.resume(tmp_path, rows)
    # The last row was cut, and the group-of-50 rule keeps 50 rows.
    assert len(read_rows(tmp_path)) == 50
    assert groups == 1
    # The feature files were truncated to match the kept rows.
    for name in packfmt.FEATURE_FILES.values():
        size = (tmp_path / name).stat().st_size // 2
        assert size == 50 * (3000 // packfmt.HOP)


def test_resume_cuts_a_row_whose_feature_file_is_short(tmp_path: Path):
    make_pack(tmp_path, 100)
    rows = read_rows(tmp_path)
    # Truncate only the energy file, so the last row is incomplete there.
    p = tmp_path / "energy.f16"
    p.write_bytes(p.read_bytes()[:-2])
    groups, na, nf, extra = prepare.resume(tmp_path, rows)
    assert len(read_rows(tmp_path)) == 50
    assert groups == 1
    # The audio file is also truncated to the same 50 rows.
    assert (tmp_path / "audio.i16").stat().st_size // 2 == 50 * 3000


def test_resume_cuts_the_pause_records_of_the_dropped_rows(tmp_path: Path):
    make_pack(tmp_path, 100)
    rows = read_rows(tmp_path)
    (tmp_path / "audio.i16").write_bytes((tmp_path / "audio.i16").read_bytes()[:-100])
    prepare.resume(tmp_path, rows)
    # Only the pauses of the kept rows survive.
    kept = packfmt.read_pauses(tmp_path)
    assert len(kept) == 50
    # The last kept row is row 49, whose audio starts at sample 49 * 3000.
    assert max(off for off, n in kept) == 49 * 3000


def test_resume_on_a_pack_with_no_extra_files_is_version_1(tmp_path: Path):
    make_pack(tmp_path, 100)
    for name in packfmt.TRACK_FILES:
        (tmp_path / name).unlink()
    (tmp_path / packfmt.PAUSE_FILE).unlink()
    rows = read_rows(tmp_path)
    for r in rows:
        for name in packfmt.TRACK_FILES:
            del r[name]
        del r["format_version"]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    groups, na, nf, extra = prepare.resume(tmp_path, rows)
    assert groups == 2
    assert len(read_rows(tmp_path)) == 100
    assert extra == 0


def test_resume_refuses_a_pack_built_from_other_clips(tmp_path: Path):
    make_pack(tmp_path, 100)
    rows = read_rows(tmp_path)
    # A different first row means this is a different pack.
    rows[0]["text"] = "a different sentence"
    with pytest.raises(SystemExit, match="other clips or options"):
        prepare.resume(tmp_path, rows)


def test_resume_on_an_empty_pack_returns_zero(tmp_path: Path):
    (tmp_path / "rows.jsonl").write_text("", encoding="utf-8")
    groups, na, nf, extra = prepare.resume(tmp_path, [])
    assert groups == 0
    assert na == 0 and nf == 0 and extra == 0


def test_resume_on_a_pack_with_no_rows_file_returns_zero(tmp_path: Path):
    groups, na, nf, extra = prepare.resume(tmp_path, [])
    assert groups == 0
    assert na == 0 and nf == 0 and extra == 0


def test_resume_on_a_partial_group_drops_the_whole_group(tmp_path: Path):
    # 30 rows is less than one group of 50, so the resume cuts to zero.
    make_pack(tmp_path, 30)
    groups, na, nf, extra = prepare.resume(tmp_path, read_rows(tmp_path))
    assert groups == 0
    assert len(read_rows(tmp_path)) == 0
    # Every file is truncated to zero, not just the rows file.
    assert (tmp_path / "audio.i16").stat().st_size == 0
    for name in packfmt.TRACK_FILES:
        assert (tmp_path / name).stat().st_size == 0
    # The pause file is cut to nothing as well.
    assert packfmt.read_pauses(tmp_path) == {}


def test_a_malformed_feature_offset_is_named_rather_than_read_past(tmp_path: Path):
    make_pack(tmp_path, 100)
    rows = read_rows(tmp_path)
    rows[-1]["energy.f16"] = [1, 2, 3]  # not a pair
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="malformed"):
        prepare.resume(tmp_path, rows)
