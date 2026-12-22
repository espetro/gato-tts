"""Tests for training/shardprep.py: selection/manifest logic on synthetic data."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from training import shardprep
from training.shardprep import (
    Clip,
    CORPORA,
    build_shard_from_extract,
    get_spec,
    index_common_voice_dir,
    index_librispeech_extract,
    index_mls_extract,
    index_transtxt_tree,
    ordered_candidates,
    parse_common_voice_tsv,
    parse_librispeech_transcript,
    parse_mls_transcripts,
    probe_duration,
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


def test_select_clips_ignores_unknown_durations():
    """Transcript-only clips (duration None) wait for probing; pure selection
    must not let them in untrusted."""
    clips = [_clip("a", 3.0), Clip(clip_id="b", path="clips/b.flac", duration=None, transcript="tb", speaker="s")]
    selected = select_clips(clips, limit=10, seed=0)
    assert [c.clip_id for c in selected] == ["a"]


def test_ordered_candidates_puts_known_durations_first():
    clips = [_clip("a", 3.0)] + [
        Clip(clip_id=f"u{i}", path=f"clips/u{i}.flac", duration=None, transcript=f"t{i}", speaker="s") for i in range(5)
    ]
    order = ordered_candidates(clips, seed=0)
    assert order[0].duration is not None
    assert len(order) == 6
    assert ordered_candidates(clips, seed=0)[1:] == ordered_candidates(clips, seed=0)[1:]
    assert [c.clip_id for c in ordered_candidates(clips, seed=1)[1:]] != \
           [c.clip_id for c in ordered_candidates(clips, seed=0)[1:]]


def test_write_manifest_upstream_schema(tmp_path):
    clips = [_clip("19-198-0000", 2.5), _clip("19-198-0001", 4.0)]
    manifest = write_manifest(clips, tmp_path / "shard_manifest.jsonl")
    lines = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert lines == [
        {"path": "clips/19-198-0000.flac", "duration": 2.5,
         "transcript": "transcript of 19-198-0000", "speaker": "19"},
        {"path": "clips/19-198-0001.flac", "duration": 4.0,
         "transcript": "transcript of 19-198-0001", "speaker": "19"},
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


# --------------------------------------------------------------------------
# Corpus registry
# --------------------------------------------------------------------------

def test_registry_covers_multilingual_languages():
    for lang in ("es", "fr", "de"):
        spec = get_spec("mls", lang)
        assert spec.license == "CC-BY-4.0"
        assert "dl.fbaipublicfiles.com" in spec.url
    assert get_spec("zeroth_korean", "ko").url.endswith("zeroth_korean.tar.gz")
    for lang in ("es", "fr", "de", "ko"):
        assert get_spec("common_voice", lang).url == ""


def test_registry_rejects_unknown_pairs():
    with pytest.raises(ValueError):
        get_spec("mls", "ko")
    with pytest.raises(ValueError):
        get_spec("nope", "en")


def test_pilot_default_shape_unchanged():
    spec = get_spec("librispeech", "en")
    assert spec.url == shardprep.LIBRISPEECH_DEV_CLEAN_URL
    assert spec.provenance["license"] == "CC-BY-4.0"


# --------------------------------------------------------------------------
# Zeroth-Korean (transtxt tree, no duration probe in the pure indexer)
# --------------------------------------------------------------------------

def test_index_transtxt_tree_zeroth_layout(tmp_path):
    import numpy as np

    reader_dir = tmp_path / "train_data_01" / "3000" / "21"
    reader_dir.mkdir(parents=True)
    sf.write(str(reader_dir / "21_3000_000001.flac"),
             np.zeros(16000 * 3, dtype=np.float32), 16000)
    (reader_dir / "21_3000.trans.txt").write_text(
        "21_3000_000001 \uc548\ub155\ud558\uc2ed\ub2c8\uae4c\n"
    )
    clips = index_transtxt_tree(tmp_path)
    assert len(clips) == 1
    assert clips[0].clip_id == "21_3000_000001"
    assert clips[0].speaker == "21"
    assert clips[0].transcript == "\uc548\ub155\ud558\uc2ed\ub2c8\uae4c"
    assert clips[0].duration is None


# --------------------------------------------------------------------------
# MLS
# --------------------------------------------------------------------------

def test_parse_mls_transcripts():
    text = "101_121_000001\thello there\n101_121_000002\tgeneral kenobi\n"
    assert parse_mls_transcripts(text) == {
        "101_121_000001": "hello there",
        "101_121_000002": "general kenobi",
    }


def test_index_mls_extract_on_synthetic_tree(tmp_path):
    import numpy as np

    audio_dir = tmp_path / "mls_spanish" / "data" / "train" / "audio" / "101" / "121"
    audio_dir.mkdir(parents=True)
    split_dir = audio_dir.parents[1]
    for utt, seconds in (("101_121_000001", 2.0), ("101_121_000002", 6.0)):
        sf.write(str(audio_dir / f"{utt}.flac"),
                 np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    (split_dir / "transcripts.txt").write_text(
        "101_121_000001\thola mundo\n101_121_000002\tmás frase larga\n101_121_000003\tsin audio\n"
    )
    clips = index_mls_extract(tmp_path)
    assert {c.clip_id for c in clips} == {"101_121_000001", "101_121_000002"}
    by_id = {c.clip_id: c for c in clips}
    assert by_id["101_121_000001"].duration == pytest.approx(2.0, abs=0.05)
    assert by_id["101_121_000002"].transcript == "más frase larga"
    assert by_id["101_121_000001"].speaker == "101"
    # Re-selects under the same seed are identical.
    a = select_clips(clips, limit=2, seed=3)
    b = select_clips(clips, limit=2, seed=3)
    assert [c.clip_id for c in a] == [c.clip_id for c in b]


# --------------------------------------------------------------------------
# Common Voice
# --------------------------------------------------------------------------

def test_parse_common_voice_tsv():
    tsv = "client_id\tpath\tsentence\tup_votes\tdown_votes\n" \
          "abc\tclips_x.mp3\tHola, ¿qué tal?\t2\t0\n" \
          "def\tother.mp3\tBonjour le monde\t1\t0\n"
    rows = parse_common_voice_tsv(tsv)
    assert rows == [
        ("clips_x.mp3", "Hola, ¿qué tal?", "abc"),
        ("other.mp3", "Bonjour le monde", "def"),
    ]


def test_index_common_voice_dir_on_synthetic_tree(tmp_path):
    import numpy as np

    clips_dir = tmp_path / "cv_es" / "clips"
    clips_dir.mkdir(parents=True)
    sf.write(str(clips_dir / "a.wav"), np.zeros(16000 * 4, dtype=np.float32), 16000)
    sf.write(str(clips_dir / "b.wav"), np.zeros(16000 * 30, dtype=np.float32), 16000)
    (tmp_path / "cv_es" / "validated.tsv").write_text(
        "client_id\tpath\tsentence\nspk1\ta.wav\tHola mundo\nspk1\tb.wav\tMuy larga\n"
    )
    clips = index_common_voice_dir(tmp_path / "cv_es")
    assert len(clips) == 2
    by_id = {c.clip_id: c for c in clips}
    assert by_id["a"].speaker == "spk1"
    assert by_id["a"].duration == pytest.approx(4.0, abs=0.05)
    selected = select_clips(clips, limit=10, seed=0)
    assert [c.clip_id for c in selected] == ["a"]


def test_common_voice_spec_requires_source_dir():
    spec = get_spec("common_voice", "es")
    assert spec.url == ""
    with pytest.raises(FileNotFoundError):
        index_common_voice_dir(Path("/nonexistent"))


# --------------------------------------------------------------------------
# probe_duration + streaming tar build
# --------------------------------------------------------------------------

def test_probe_duration_reads_flac_bytes():
    import numpy as np

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(16000 * 3, dtype=np.float32), 16000, format="FLAC")
    assert probe_duration(buffer.getvalue()) == pytest.approx(3.0, abs=0.05)


def _tiny_tar(path: Path, utts: dict[str, tuple[float, str]]) -> None:
    """A synthetic corpus tarball: MLS-shaped transcripts.txt + flac clips."""
    import numpy as np

    with tarfile.open(path, "w:gz") as tar:
        lines = []
        for utt_id, (seconds, text) in utts.items():
            lines.append(f"{utt_id}\t{text}")
            buffer = io.BytesIO()
            sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000,
                     format="FLAC")
            member = tarfile.TarInfo(f"mls_spanish/data/train/audio/101/121/{utt_id}.flac")
            member.size = len(buffer.getvalue())
            tar.addfile(member, io.BytesIO(buffer.getvalue()))
        payload = "\n".join(lines).encode()
        member = tarfile.TarInfo("mls_spanish/data/train/transcripts.txt")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))


def test_build_shard_streaming_selects_and_proves_provenance(tmp_path):
    spec = get_spec("mls", "es")
    workdir = tmp_path / "work"
    workdir.mkdir()
    archive = workdir / "corpus.tar.gz"
    utts = {f"101_121_{i:06d}": (2.0 + i * 0.5, f"frase número {i}")
            for i in range(30)}  # 2.0..16.5 s; 21 within [1,12]
    _tiny_tar(archive, utts)

    result = shardprep.build_shard_streaming(
        spec, workdir, limit=10, seed=5,
        url=None,  # archive already in place
    )
    assert result["clips"] == 10
    manifest = Path(result["manifest"])
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rows) == 10
    assert all(1.0 <= row["duration"] <= 12.0 for row in rows)
    assert all(row["transcript"].startswith("frase número") for row in rows)
    # Determinism: same seed, same manifest.
    import shutil
    work2 = tmp_path / "work2"
    work2.mkdir()
    shutil.copy(archive, work2 / "corpus.tar.gz")
    result2 = shardprep.build_shard_streaming(
        get_spec("mls", "es"), work2, limit=10, seed=5)
    rows2 = [json.loads(line) for line in Path(result2["manifest"]).read_text().splitlines()]
    assert rows == rows2
    # Provenance sidecar travels with the manifest.
    prov = json.loads((tmp_path / "work" / "shard_manifest.provenance.json").read_text())
    assert prov["license"] == "CC-BY-4.0"
    assert prov["corpus"].startswith("Multilingual LibriSpeech")


def test_build_shard_streaming_fails_when_pool_exhausted(tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    _tiny_tar(workdir / "corpus.tar.gz",
              {f"101_121_{i:06d}": (30.0, f"larga {i}") for i in range(5)})
    with pytest.raises(RuntimeError):
        shardprep.build_shard_streaming(get_spec("mls", "es"), workdir,
                                        limit=10, seed=0)


def test_build_shard_from_extract_uses_spec_indexer(tmp_path):
    import numpy as np

    spec = get_spec("common_voice", "de")
    source = tmp_path / "cv_de"
    (source / "clips").mkdir(parents=True)
    sf.write(str(source / "clips" / "x.wav"), np.zeros(16000 * 3, dtype=np.float32), 16000)
    (source / "validated.tsv").write_text("client_id\tpath\tsentence\ns\tx.wav\tHallo Welt\n")
    result = build_shard_from_extract(spec, source, tmp_path / "work", limit=5, seed=0)
    assert result["clips"] == 1
    rows = [json.loads(l) for l in Path(result["manifest"]).read_text().splitlines()]
    assert rows[0]["transcript"] == "Hallo Welt"
    assert result["provenance"]["license"] == "CC0-1.0"
