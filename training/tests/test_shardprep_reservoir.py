"""Tests for the reservoir shard builder (training/shardprep.py).

The German MLS corpus does not fit the Kaggle kernel disk (21.0 GB total vs a
~29 GB tarball), so the shard is sampled while the corpus streams past. These
tests cover the builder on synthetic MLS-shaped archives, in both transcript
orderings, plus the pure reservoir algorithm.

No network access is needed: the http case is served from a local server.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tarfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from training import shardprep
from training.shardprep import (
    Reservoir,
    build_shard_reservoir,
    get_spec,
    should_use_reservoir,
)

sf = pytest.importorskip("soundfile")

SPEC = get_spec("mls", "de")


def _flac_bytes(seconds: float) -> bytes:
    """A silent FLAC of the given length (soundfile reads it back)."""
    import numpy as np

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000,
             format="FLAC")
    return buffer.getvalue()


def _tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    """A gzip-tar archive with the given members, in the given order."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _mls_corpus(utts: dict[str, tuple[float, str]], *, transcripts_first: bool = True,
                 split: str = "train") -> bytes:
    """An MLS-shaped archive: <split>/audio/<spk>/<book>/<utt>.flac + transcripts.txt."""
    audio = [
        (f"mls_german_opus/{split}/audio/101/121/{utt}.flac", _flac_bytes(seconds))
        for utt, (seconds, _) in utts.items()
    ]
    lines = "\n".join(f"{utt}\t{text}" for utt, (_, text) in utts.items())
    transcript = (f"mls_german_opus/{split}/transcripts.txt", lines.encode())
    members = [transcript, *audio] if transcripts_first else [*audio, transcript]
    return _tar_bytes(members)


def _corpus_utts(count: int = 40) -> dict[str, tuple[float, str]]:
    """Utterances of 2..12 s (all inside the duration bounds)."""
    return {
        f"101_121_{i:06d}": (2.0 + (i % 10), f"text für clip {i}")
        for i in range(count)
    }


def _write(tmp_path: Path, name: str, payload: bytes) -> Path:
    target = tmp_path / name
    target.write_bytes(payload)
    return target


def _rows(workdir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (workdir / "shard_manifest.jsonl").read_text().splitlines()
    ]


def _clip_id(row: dict) -> str:
    """The utterance id behind a manifest row ("00003_101_121_000003.flac")."""
    name = Path(row["path"]).name
    return name.split("_", 1)[1].rsplit(".", 1)[0]


# --------------------------------------------------------------------------
# Pairing, in both transcript orderings
# --------------------------------------------------------------------------

def test_reservoir_pairs_transcripts_when_they_come_first(tmp_path):
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(), transcripts_first=True))
    result = build_shard_reservoir(SPEC, tmp_path / "work", limit=5, seed=3,
                                   url=str(archive))
    assert result["clips"] == 5
    for row in _rows(tmp_path / "work"):
        assert row["transcript"].startswith("text für clip ")
        # the transcript belongs to the clip it is attached to
        assert row["transcript"] == f"text für clip {int(_clip_id(row).split('_')[-1])}"
        assert row["speaker"] == "101"


def test_reservoir_pairs_transcripts_when_they_come_last(tmp_path):
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(), transcripts_first=False))
    result = build_shard_reservoir(SPEC, tmp_path / "work", limit=5, seed=3,
                                   url=str(archive))
    assert result["clips"] == 5
    for row in _rows(tmp_path / "work"):
        assert row["transcript"].startswith("text für clip ")
        assert row["transcript"] == f"text für clip {int(_clip_id(row).split('_')[-1])}"


def test_reservoir_selection_does_not_depend_on_the_transcript_position(tmp_path):
    """A stream cannot be revisited, so pairing must work in either order and
    the sample must not change because of where the transcript member sits."""
    first = _write(tmp_path, "first.tar.gz", _mls_corpus(_corpus_utts(), transcripts_first=True))
    last = _write(tmp_path, "last.tar.gz", _mls_corpus(_corpus_utts(), transcripts_first=False))
    a = build_shard_reservoir(SPEC, tmp_path / "work-a", limit=6, seed=11, url=str(first))
    b = build_shard_reservoir(SPEC, tmp_path / "work-b", limit=6, seed=11, url=str(last))
    assert _rows(tmp_path / "work-a") == _rows(tmp_path / "work-b")


# --------------------------------------------------------------------------
# Filtering, counts, schema
# --------------------------------------------------------------------------

def test_reservoir_filters_by_duration(tmp_path):
    utts = _corpus_utts(10)
    utts["101_121_999001"] = (0.5, "too short")  # below MIN_DURATION_SEC
    utts["101_121_999002"] = (30.0, "too long")  # above MAX_DURATION_SEC
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(utts))
    result = build_shard_reservoir(SPEC, tmp_path / "work", limit=4, seed=0,
                                   url=str(archive))
    rows = _rows(tmp_path / "work")
    assert result["clips"] == 4
    assert all(shardprep.MIN_DURATION_SEC <= row["duration"] <= shardprep.MAX_DURATION_SEC
               for row in rows)
    texts = {row["transcript"] for row in rows}
    assert "too short" not in texts and "too long" not in texts


def test_reservoir_manifest_schema_matches_the_streaming_builder(tmp_path):
    """Same manifest schema as build_shard_streaming, so downstream is unchanged."""
    utts = _corpus_utts(30)
    payload = _mls_corpus(utts)
    archive = _write(tmp_path, "corpus.tar.gz", payload)
    reservoir = build_shard_reservoir(SPEC, tmp_path / "work-a", limit=5, seed=2,
                                      url=str(archive))
    # the download builder wants the archive staged in its workdir
    staged = tmp_path / "work-b"
    staged.mkdir()
    (staged / "corpus.tar.gz").write_bytes(payload)
    streaming = shardprep.build_shard_streaming(SPEC, staged, limit=5, seed=2,
                                                 url=None)
    reservoir_rows = _rows(tmp_path / "work-a")
    streaming_rows = _rows(tmp_path / "work-b")
    assert reservoir_rows and streaming_rows
    assert set(reservoir_rows[0]) == set(streaming_rows[0]) == {
        "path", "duration", "transcript", "speaker"}
    assert all(isinstance(row["duration"], float) for row in reservoir_rows)
    assert all(isinstance(row["transcript"], str) and row["transcript"]
               for row in reservoir_rows)
    assert reservoir["manifest"].endswith("shard_manifest.jsonl")
    assert streaming["manifest"].endswith("shard_manifest.jsonl")
    # clip file naming convention: index prefix plus the member basename
    for row in reservoir_rows:
        assert row["path"].startswith("clips/")
        assert Path(row["path"]).name.split("_")[0].isdigit()


def test_reservoir_provenance_records_selection_and_valid_counts(tmp_path):
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(20)))
    build_shard_reservoir(SPEC, tmp_path / "work", limit=4, seed=1, url=str(archive))
    prov = json.loads((tmp_path / "work" / "shard_manifest.provenance.json").read_text())
    assert prov["license"] == "CC-BY-4.0"
    assert prov["corpus"].startswith("Multilingual LibriSpeech")
    assert prov["builder"] == "reservoir"
    assert prov["selection_count"] == 4
    assert prov["valid_count"] == 20
    assert prov["requested_count"] == 4
    assert prov["audio_members"] == 20


def test_reservoir_never_writes_the_corpus_to_disk(tmp_path):
    """The whole point: the archive must not land on the kernel disk."""
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(10)))
    workdir = tmp_path / "work"
    build_shard_reservoir(SPEC, workdir, limit=3, seed=0, url=str(archive))
    names = sorted(str(p.relative_to(workdir)) for p in workdir.rglob("*"))
    assert "corpus.tar.gz" not in names
    assert "shard_manifest.jsonl" in names
    assert "shard_manifest.provenance.json" in names
    assert all(name == "clips" or name.startswith("clips/") or "manifest" in name
               for name in names)


# --------------------------------------------------------------------------
# Determinism and uniformity
# --------------------------------------------------------------------------

def test_reservoir_is_deterministic_for_the_same_seed(tmp_path):
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(30)))
    a = build_shard_reservoir(SPEC, tmp_path / "work-a", limit=6, seed=9, url=str(archive))
    b = build_shard_reservoir(SPEC, tmp_path / "work-b", limit=6, seed=9, url=str(archive))
    assert _rows(tmp_path / "work-a") == _rows(tmp_path / "work-b")
    assert {k: v for k, v in a.items() if k != "manifest"} == \
        {k: v for k, v in b.items() if k != "manifest"}


def test_reservoir_changes_with_a_different_seed(tmp_path):
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(40)))
    base = build_shard_reservoir(SPEC, tmp_path / "work-a", limit=5, seed=1,
                                  url=str(archive))
    base_ids = [row["path"] for row in _rows(tmp_path / "work-a")]
    differed = False
    for seed in (2, 3, 4, 5, 6):
        build_shard_reservoir(SPEC, tmp_path / f"work-{seed}", limit=5, seed=seed,
                              url=str(archive))
        ids = [row["path"] for row in _rows(tmp_path / f"work-{seed}")]
        if ids != base_ids:
            differed = True
    assert differed, "a different seed must be able to pick different clips"


def test_reservoir_sample_is_uniform():
    """Loose chi-square smoke over the pure algorithm: every item of an
    n-item stream must be picked with probability limit / n."""
    n, limit, runs = 10, 2, 3000
    counts = [0] * n
    for run in range(runs):
        reservoir = Reservoir(limit, seed=run)
        for item in range(n):
            reservoir.offer(item)
        for item in reservoir.items:
            counts[item] += 1
    expected = runs * limit / n
    # every count within 25% of the expectation: a 3000-run smoke, not a proof
    for item, count in enumerate(counts):
        assert abs(count - expected) < 0.25 * expected, (item, count, expected)


def test_reservoir_keeps_the_first_items_until_it_is_full():
    reservoir = Reservoir(3, seed=0)
    for item in range(3):
        reservoir.offer(item)
    assert sorted(reservoir.items) == [0, 1, 2]
    assert reservoir.seen == 3
    assert len(reservoir) == 3


# --------------------------------------------------------------------------
# Failure modes: a broken stream must fail loudly, a partial shard must not ship
# --------------------------------------------------------------------------

def test_reservoir_fails_loudly_when_the_stream_breaks(tmp_path):
    payload = _mls_corpus(_corpus_utts(20))
    broken = _write(tmp_path, "broken.tar.gz", payload[: len(payload) // 2])
    workdir = tmp_path / "work"
    with pytest.raises(RuntimeError, match="broke mid-pass"):
        build_shard_reservoir(SPEC, workdir, limit=5, seed=0, url=str(broken))
    assert not (workdir / "shard_manifest.jsonl").exists(), \
        "a broken stream must not leave a manifest behind"
    assert not list((workdir / "clips").glob("*")) if (workdir / "clips").exists() else True


def test_reservoir_fails_when_the_corpus_has_no_transcripts(tmp_path):
    payload = _tar_bytes([
        ("mls_german_opus/train/audio/101/121/101_121_000001.flac", _flac_bytes(2.0)),
    ])
    archive = _write(tmp_path, "corpus.tar.gz", payload)
    with pytest.raises(RuntimeError, match="no transcript member"):
        build_shard_reservoir(SPEC, tmp_path / "work", limit=1, seed=0,
                              url=str(archive))


def test_reservoir_fails_when_transcripts_do_not_cover_the_clips(tmp_path):
    utts = _corpus_utts(10)
    # the transcripts cover 9 of the 10 utterances; the audio member below is
    # the one without a transcript, so the residents cannot be paired
    lines = "\n".join(f"{utt}\t{text}" for utt, (_, text) in list(utts.items())[:9])
    payload = _tar_bytes([
        ("mls_german_opus/train/audio/101/121/101_121_000009.flac", _flac_bytes(2.0)),
        ("mls_german_opus/train/transcripts.txt", lines.encode()),
    ])
    archive = _write(tmp_path, "corpus.tar.gz", payload)
    with pytest.raises(RuntimeError, match="found a transcript"):
        build_shard_reservoir(SPEC, tmp_path / "work", limit=1, seed=0,
                              url=str(archive))


# --------------------------------------------------------------------------
# The real network path: urlopen -> tarfile stream
# --------------------------------------------------------------------------

def test_reservoir_streams_over_http(tmp_path):
    """The kernel path: the corpus arrives as an HTTP response, not a file."""
    archive = _write(tmp_path, "corpus.tar.gz", _mls_corpus(_corpus_utts(20)))
    handler = SimpleHTTPRequestHandler
    directory = str(tmp_path)

    class Handler(handler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=directory, **kwargs)

        def log_message(self, *args):  # keep the test output quiet
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/corpus.tar.gz"
        result = build_shard_reservoir(SPEC, tmp_path / "work", limit=4, seed=0,
                                        url=url)
    finally:
        server.shutdown()
        server.server_close()
    assert result["clips"] == 4
    assert len(_rows(tmp_path / "work")) == 4


# --------------------------------------------------------------------------
# Real MLS byte format (Ogg Opus), the format the German corpus ships in
# --------------------------------------------------------------------------

def test_reservoir_handles_real_ogg_opus_members(tmp_path):
    """A real Ogg Opus blob (the MLS German member format) probes by duration
    and pairs by utterance id."""
    opus = base64.b64decode(OGG_OPUS_B64)
    payload = _tar_bytes([
        ("mls_german_opus/test/audio/11695/8674/11695_8674_000036.opus", opus),
        ("mls_german_opus/test/transcripts.txt",
         b"11695_8674_000036\tEin Beispielsatz.\n"),
    ])
    archive = _write(tmp_path, "corpus.tar.gz", payload)
    result = build_shard_reservoir(SPEC, tmp_path / "work", limit=1, seed=0,
                                   url=str(archive))
    rows = _rows(tmp_path / "work")
    assert result["clips"] == 1
    assert rows[0]["transcript"] == "Ein Beispielsatz."
    assert rows[0]["speaker"] == "11695"
    assert rows[0]["duration"] == pytest.approx(2.5, abs=0.2)


# --------------------------------------------------------------------------
# Real MLS byte range (opt-in: needs a downloaded byte range of the corpus)
# --------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.environ.get("MLS_DE_HEAD"),
    reason="set MLS_DE_HEAD to a byte range of mls_german_opus.tar.gz",
)
def test_reservoir_on_real_mls_byte_range(tmp_path):
    """The real corpus format and member names, on real bytes.

    MLS_DE_HEAD must point at a gzip fragment of
    https://dl.fbaipublicfiles.com/mls/mls_german_opus.tar.gz (the first
    bytes are enough: a truncated gzip stream cannot be read as a tar, so the
    fragment is repacked into a complete archive with the real member names
    and the real audio bytes).
    """
    import zlib

    raw = Path(os.environ["MLS_DE_HEAD"]).read_bytes()
    decompressed = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    members: list[tuple[str, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(decompressed), mode="r|") as tar:
        for member in tar:
            if member.name.endswith(".opus"):
                members.append((member.name, tar.extractfile(member).read()))
            if len(members) >= 200:
                break
    assert members, "no real opus members in the byte range"

    # the real member names carry the utterance id the transcripts are keyed on
    transcripts = "\n".join(
        f"{name.rsplit('/', 1)[-1].rsplit('.', 1)[0]}\tSatz {index}"
        for index, (name, _) in enumerate(members)
    )
    payload = _tar_bytes([
        *members,
        ("mls_german_opus/transcripts.txt", transcripts.encode()),
    ])
    archive = _write(tmp_path, "corpus.tar.gz", payload)
    result = build_shard_reservoir(SPEC, tmp_path / "work", limit=5, seed=0,
                                   url=str(archive))
    rows = _rows(tmp_path / "work")
    assert result["clips"] == 5
    assert len(rows) == 5
    for row in rows:
        assert row["transcript"].startswith("Satz ")
        assert shardprep.MIN_DURATION_SEC <= row["duration"] <= shardprep.MAX_DURATION_SEC
        assert row["speaker"].isdigit()


# --------------------------------------------------------------------------
# Policy: which corpora need the reservoir builder
# --------------------------------------------------------------------------

def test_reservoir_policy_only_for_corpora_that_do_not_fit_the_kernel_disk():
    assert should_use_reservoir(get_spec("mls", "de")) is True
    assert should_use_reservoir(get_spec("mls", "es")) is False
    assert should_use_reservoir(get_spec("mls", "fr")) is False
    assert should_use_reservoir(get_spec("zeroth_korean", "ko")) is False
    assert shardprep.estimated_corpus_gb(get_spec("mls", "de")) == 29.0


# A 2.5 s Ogg Opus tone (16 kHz mono), the member format of the MLS opus
# tarballs, embedded so the test needs no external tool.
OGG_OPUS_B64 = (
    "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"
)
