"""Tests for training/shardvalidate.py on synthetic shards, plus a dry-run
check that the Zeroth-Korean (OpenSLR-40) tar layout indexes through the
transtxt streaming path used by the ko kernel.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from training import shardprep, shardvalidate

sf = pytest.importorskip("soundfile")
np = pytest.importorskip("numpy")
if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
    pytest.skip("ffmpeg/ffprobe not installed", allow_module_level=True)


def _wav_bytes(seconds: float, sr: int = 16000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(sr * seconds), dtype=np.float32), sr, format="WAV")
    return buffer.getvalue()


def _shard(tmp_path: Path, rows: list[dict]) -> Path:
    """Write clips/ + shard_manifest.jsonl for the given manifest rows."""
    shard = tmp_path / "shard"
    (shard / "clips").mkdir(parents=True)
    for row in rows:
        (shard / "clips" / Path(row["path"]).name).write_bytes(row.pop("_bytes"))
    with open(shard / "shard_manifest.jsonl", "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return shard


def _row(idx: int, book: int, chapter: int, segment: int, seconds: float,
         transcript: str, sr: int = 16000) -> dict:
    name = f"{idx:05d}_{book}_{chapter}_{segment:06d}.wav"
    return {
        "path": f"clips/{name}",
        "duration": round(seconds, 3),
        "transcript": transcript,
        "_bytes": _wav_bytes(seconds, sr),
    }


def test_valid_shard_passes_clean(tmp_path):
    rows = [
        _row(0, 101, 567, 35, 5.0, "el labrador estaba admirado"),
        _row(1, 102, 568, 36, 7.5, "un artículo concerniente á una sentencia"),
    ]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert report["ok"]
    assert report["hard_failures"] == []
    assert report["warning_count"] == 0
    assert report["speaker_diversity"]["distinct_books"] == 2
    assert report["speaker_diversity"]["distinct_chapters"] == 2


def test_missing_clip_is_hard_failure(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo")]
    shard = _shard(tmp_path, rows)
    (shard / "clips").iterdir().__next__().unlink()
    report = shardvalidate.validate_shard(shard, lang="es", workers=1)
    assert not report["ok"]
    assert any("ffprobe failed" in f for f in report["hard_failures"])


def test_undecodable_clip_is_hard_failure(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo")]
    shard = _shard(tmp_path, rows)
    for clip in (shard / "clips").iterdir():
        clip.write_bytes(b"this is not audio" * 100)
    report = shardvalidate.validate_shard(shard, lang="es", workers=1)
    assert not report["ok"]


def test_duration_drift_warns(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo")]
    rows[0]["duration"] = 9.0  # decoded is 5.0s
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert report["ok"], "drift is a warning, not a hard failure"
    assert any("duration drift" in w["detail"] for w in report["warnings"])


def test_implausible_sample_rate_warns(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo", sr=6000)]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert any("sample rate" in w["detail"] for w in report["warnings"])


def test_transcript_charset_flags_wrong_script(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola 안녕 mundo")]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert any(w["kind"] == "transcript" and "non-latin" in w["detail"]
               for w in report["warnings"])


def test_korean_transcript_accepted_latin_allowed_cyrillic_flagged(tmp_path):
    # Hangul is expected; latin letters/digits are tolerated (loanwords);
    # other scripts (cyrillic here) are flagged.
    rows = [
        _row(0, 3000, 21, 1, 5.0, "안녕하십니까"),
        _row(1, 3000, 21, 2, 5.0, "hello hangul 아님"),
        _row(2, 3000, 21, 3, 5.0, "привет"),
    ]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="ko", workers=1)
    kinds = [(w["clip"], w["detail"]) for w in report["warnings"] if w["kind"] == "transcript"]
    assert len(kinds) == 1
    assert "non-hangul" in kinds[0][1]


def test_control_characters_flagged(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola\x01mundo")]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert any("control" in w["detail"] for w in report["warnings"])


def test_duplicates_detected(tmp_path):
    rows = [
        _row(0, 101, 567, 35, 5.0, "hola mundo"),
        _row(1, 101, 567, 36, 5.0, "hola   MUNDO"),  # same after normalization
    ]
    shared = _wav_bytes(5.0)
    rows[0]["_bytes"] = shared
    rows[1]["_bytes"] = shared
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    assert report["duplicates"]["identical_audio"]
    assert report["duplicates"]["identical_transcripts"]


def test_speaker_diversity_counts(tmp_path):
    rows = [
        _row(i, 101, 567, i, 4.0, f"frase {i}") for i in range(3)
    ] + [
        _row(3, 102, 600, 0, 4.0, "otra frase"),
        _row(4, 102, 601, 0, 4.0, "otra más"),
    ]
    report = shardvalidate.validate_shard(_shard(tmp_path, rows), lang="es", workers=1)
    div = report["speaker_diversity"]
    assert div["distinct_books"] == 2
    assert div["distinct_chapters"] == 3
    assert div["clips_per_book"] == {"min": 2, "max": 3, "mean": 2.5}


def test_lang_detected_from_provenance(tmp_path):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo")]
    shard = _shard(tmp_path, rows)
    (shard / "shard_manifest.provenance.json").write_text(json.dumps({
        "corpus": "Multilingual LibriSpeech (spanish, opus)",
        "license": "CC-BY-4.0",
    }))
    assert shardvalidate.detect_lang(shard, shard / "shard_manifest.jsonl") == "es"
    report = shardvalidate.validate_shard(shard, workers=1)
    assert report["lang"] == "es"


def test_cli_exit_codes(tmp_path, capsys):
    rows = [_row(0, 101, 567, 35, 5.0, "hola mundo")]
    shard = _shard(tmp_path, rows)
    assert shardvalidate.main([str(shard), "--lang", "es", "--workers", "1"]) == 0
    capsys.readouterr()
    (shard / "clips").iterdir().__next__().unlink()
    assert shardvalidate.main([str(shard), "--lang", "es", "--workers", "1"]) == 1


# --------------------------------------------------------------------------
# Zeroth-Korean (OpenSLR-40) dry-run: does the transtxt tar stream index the
# documented zeroth layout?
#
# Assumed layout (per shardprep.index_transtxt_tree docstring and the
# Zeroth-Korean recipe): <part>/<script_id>/<reader>/<reader>_<script_id>_<utt>.wav
# with a sibling <reader>_<script_id>.trans.txt carrying
# '<reader>_<script_id>_<utt> <text>' lines.
#
# RISK (documented, not guess-fixed): the OpenSLR-40 page does not publish the
# in-tar directory nesting, and mirrors of zeroth differ in whether the id
# order is '<reader>_<script>' or '<script>_<reader>'. Indexing survives
# either order (audio resolves by utterance-id stem match), but the speaker
# proxy would silently become the script id instead of the reader id under a
# reversed naming. If the ko harvest comes back with ~3000 "speakers", that is
# the signature of this mismatch and index_transtxt_tree must be revisited
# with the real tar in hand.
# --------------------------------------------------------------------------

def test_zeroth_tar_stream_indexes_documented_layout():
    spec = shardprep.get_spec("zeroth_korean", "ko")
    payload = "21_3000_000001 안녕하십니까\n21_3000_000002 반갑습니다\n"
    wav = _wav_bytes(3.0)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for utt in ("21_3000_000001", "21_3000_000002"):
            member = tarfile.TarInfo(f"zeroth_korean/data/train_data_01/3000/21/{utt}.wav")
            member.size = len(wav)
            tar.addfile(member, io.BytesIO(wav))
        trans = payload.encode("utf-8")
        member = tarfile.TarInfo(
            "zeroth_korean/data/train_data_01/3000/21/21_3000.trans.txt")
        member.size = len(trans)
        tar.addfile(member, io.BytesIO(trans))
    stream.seek(0)

    with tarfile.open(fileobj=stream, mode="r:gz") as tar:
        clips = shardprep.index_tar_stream(tar, spec)

    assert {c.clip_id for c in clips} == {"21_3000_000001", "21_3000_000002"}
    by_id = {c.clip_id: c for c in clips}
    assert by_id["21_3000_000001"].transcript == "안녕하십니까"
    assert by_id["21_3000_000001"].speaker == "21"
    assert by_id["21_3000_000001"].path.endswith(".wav")


def test_streaming_manifest_carries_book_speaker(tmp_path):
    """The mls streaming build writes book-id speakers into the manifest."""
    spec = shardprep.get_spec("mls", "es")
    workdir = tmp_path / "work"
    workdir.mkdir()
    archive = workdir / "corpus.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        lines = []
        for i in range(30):
            utt = f"101_121_{i:06d}"
            lines.append(f"{utt}\tfrase número {i}")
            data = _wav_bytes(2.0 + i * 0.5)
            member = tarfile.TarInfo(f"mls_spanish/data/train/audio/101/121/{utt}.flac")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        payload = "\n".join(lines).encode()
        member = tarfile.TarInfo("mls_spanish/data/train/transcripts.txt")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))

    result = shardprep.build_shard_streaming(spec, workdir, limit=10, seed=5)
    rows = [json.loads(l) for l in Path(result["manifest"]).read_text().splitlines()]
    assert all(row["speaker"] == "101" for row in rows), "MLS book id is the speaker proxy"
