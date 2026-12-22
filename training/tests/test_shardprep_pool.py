"""Tests for the fraction-aware candidate pool in training/shardprep.py.

The legacy pool probed `limit * POOL_MULTIPLIER` CANDIDATES and called that a
margin. Measured on MLS, only about 19% of the candidates pass the
[1 s, 12 s] window, so at the 8000-clip scale the legacy pool held about
12200 valid clips against a target of 8000: a 1.5x margin, not 8x, and the
selector had to take 66% of everything it saw under a hard per-group cap.

The fraction-aware pool probes candidates until `limit * POOL_MULTIPLIER`
VALID clips are in hand, or until the corpus stream is exhausted, whichever
comes first. The exhausted case is the normal case for MLS (French has about
46000 valid clips in total, an 64000-clip target is unreachable), so it has to
proceed with what the corpus has and say so loudly.

The 320-clip proof path keeps the legacy pool, because the proof shards
already harvested must reproduce byte for byte.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from training.shardprep import (
    FRACTION_AWARE_MIN_LIMIT,
    POOL_MODE_AUTO,
    POOL_MODE_FRACTION,
    POOL_MODE_LEGACY,
    POOL_MULTIPLIER,
    build_shard_streaming,
    get_spec,
    resolve_pool_mode,
)

sf = pytest.importorskip("soundfile")

SPEC = get_spec("mls", "es")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _flac_bytes(seconds: float) -> bytes:
    import numpy as np

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(16000 * seconds), dtype=np.float32), 16000,
             format="FLAC")
    return buffer.getvalue()


def _tar(members: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def _corpus(groups: dict[tuple[str, str], int], invalid_per_group: int = 0,
            seconds: float = 3.0, long_seconds: float = 20.0) -> bytes:
    """An MLS-shaped archive: `audio/<speaker>/<book>/<utt>.flac` + transcripts.

    Each (speaker, book) pair contributes `count` clips inside the duration
    window and `invalid_per_group` clips outside it (too long).
    """
    audio: list[tuple[str, bytes]] = []
    lines: list[str] = []
    for (speaker, book), count in groups.items():
        for index in range(count + invalid_per_group):
            utt = f"{speaker}_{book}_{index:06d}"
            length = seconds if index < count else long_seconds
            audio.append(
                (f"mls_spanish/data/train/audio/{speaker}/{book}/{utt}.flac",
                 _flac_bytes(length))
            )
            lines.append(f"{utt}\ttexto de {utt}")
    transcript = ("mls_spanish/data/train/transcripts.txt", "\n".join(lines).encode())
    return _tar([transcript, *audio])


def _golden_corpus() -> bytes:
    """The corpus of the byte-identity pin: 12 speakers, two books each, 30
    clips per pair, every second clip outside the duration window."""
    audio: list[tuple[str, bytes]] = []
    lines: list[str] = []
    for speaker in range(900, 912):
        for book in (f"{speaker}a", f"{speaker}b"):
            for index in range(30):
                utt = f"{speaker}_{book}_{index:06d}"
                length = 3.0 if index % 2 == 0 else 20.0
                audio.append(
                    (f"mls_spanish/data/train/audio/{speaker}/{book}/{utt}.flac",
                     _flac_bytes(length))
                )
                lines.append(f"{utt}\ttexto de {utt}")
    transcript = ("mls_spanish/data/train/transcripts.txt", "\n".join(lines).encode())
    return _tar([transcript, *audio])


def _build(tmp_path: Path, payload: bytes, limit: int, seed: int = 0,
           pool_mode: str = POOL_MODE_AUTO, name: str = "work") -> dict:
    workdir = tmp_path / name
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "corpus.tar.gz").write_bytes(payload)
    result = build_shard_streaming(SPEC, workdir, limit=limit, seed=seed,
                                    pool_mode=pool_mode)
    provenance = json.loads(
        (workdir / "shard_manifest.provenance.json").read_text())
    rows = [json.loads(line)
            for line in (workdir / "shard_manifest.jsonl").read_text().splitlines()]
    return {"result": result, "provenance": provenance, "rows": rows,
            "workdir": workdir}


def _speaker_of(row: dict) -> str:
    return Path(row["path"]).name.rsplit(".", 1)[0].split("_")[1]


# --------------------------------------------------------------------------
# Mode resolution
# --------------------------------------------------------------------------

def test_auto_mode_keeps_the_proof_path_on_the_legacy_pool():
    """The proof shards were harvested with the legacy pool. The fraction-aware
    pool changes which candidates are probed, so it must not engage below the
    scale-up size."""
    assert resolve_pool_mode(SPEC, 320) == POOL_MODE_LEGACY
    assert resolve_pool_mode(SPEC, 8000) == POOL_MODE_FRACTION
    assert FRACTION_AWARE_MIN_LIMIT == 1000


def test_an_explicit_mode_wins_over_the_size_rule():
    assert resolve_pool_mode(SPEC, 320, POOL_MODE_FRACTION) == POOL_MODE_FRACTION
    assert resolve_pool_mode(SPEC, 8000, POOL_MODE_LEGACY) == POOL_MODE_LEGACY
    with pytest.raises(ValueError):
        resolve_pool_mode(SPEC, 320, "nonsense")


# --------------------------------------------------------------------------
# Termination semantics
# --------------------------------------------------------------------------

def test_fraction_mode_stops_when_the_valid_target_is_in_hand(tmp_path):
    """The corpus has plenty of valid clips: the probe stops at the target and
    never looks at the rest of the corpus."""
    groups = {(f"90{s}", f"{s}a"): 20 for s in range(12)}
    payload = _corpus(groups, invalid_per_group=20)
    built = _build(tmp_path, payload, limit=20, pool_mode=POOL_MODE_FRACTION)
    prov = built["provenance"]
    target = 20 * POOL_MULTIPLIER
    assert prov["valid_target"] == target
    assert prov["valid_clips_found"] == target
    assert prov["pool_satisfied"] is True
    assert prov["pool_exhausted"] is False
    assert prov["pool_shortfall"] is False
    # the probe stopped early: fewer members were probed than the corpus holds
    assert prov["members_probed"] < prov["pool_candidates"]
    assert prov["pool_candidates"] == 480


def test_fraction_mode_reports_the_exact_boundary_as_satisfied(tmp_path):
    """Exactly `target` valid clips is enough: that is satisfied, not a
    shortfall, and the corpus was not exhausted."""
    groups = {(f"90{s}", f"{s}a"): 20 for s in range(8)}
    payload = _corpus(groups)
    built = _build(tmp_path, payload, limit=20, pool_mode=POOL_MODE_FRACTION)
    prov = built["provenance"]
    assert prov["valid_clips_found"] == 20 * POOL_MULTIPLIER
    assert prov["pool_satisfied"] is True
    assert prov["pool_exhausted"] is False
    assert prov["pool_shortfall"] is False


def test_fraction_mode_proceeds_when_the_corpus_is_exhausted(tmp_path):
    """The unsatisfiable case: the corpus holds fewer valid clips than the
    target asks for. The build must not loop and must not fail; it takes what
    the corpus has and says so."""
    groups = {(f"90{s}", f"{s}a"): 5 for s in range(10)}
    payload = _corpus(groups)
    built = _build(tmp_path, payload, limit=20, pool_mode=POOL_MODE_FRACTION)
    prov = built["provenance"]
    assert prov["valid_clips_found"] == 50
    assert prov["valid_target"] == 20 * POOL_MULTIPLIER
    assert prov["pool_satisfied"] is False
    assert prov["pool_exhausted"] is True
    assert prov["pool_shortfall"] is True
    assert "exhausted" in prov["pool_warning"]
    # the shard is still full
    assert built["result"]["clips"] == 20
    assert len(built["rows"]) == 20


def test_the_shortfall_is_reported_on_the_progress_stream(tmp_path):
    """The warning has to be loud: it goes through the progress callback, which
    the kernel turns into a marker event."""
    groups = {(f"90{s}", f"{s}a"): 5 for s in range(10)}
    payload = _corpus(groups)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "corpus.tar.gz").write_bytes(payload)
    messages: list[str] = []
    build_shard_streaming(SPEC, workdir, limit=20, seed=0,
                          pool_mode=POOL_MODE_FRACTION,
                          on_progress=messages.append)
    assert any("WARNING" in m and "exhausted" in m for m in messages), messages


def test_fraction_mode_is_deterministic(tmp_path):
    groups = {(f"90{s}", f"{s}a"): 20 for s in range(12)}
    payload = _corpus(groups, invalid_per_group=20)
    first = _build(tmp_path, payload, limit=20, pool_mode=POOL_MODE_FRACTION,
                   name="a")
    second = _build(tmp_path, payload, limit=20, pool_mode=POOL_MODE_FRACTION,
                    name="b")
    assert first["rows"] == second["rows"]
    assert first["provenance"] == second["provenance"]


# --------------------------------------------------------------------------
# Composition with the balance cap
# --------------------------------------------------------------------------

def test_the_fraction_pool_composes_with_the_balance_cap(tmp_path):
    """A dominant speaker is capped in the fraction-aware pool too, and the
    shard still fills."""
    groups = {("900", "11"): 60}
    for speaker in range(901, 913):
        groups[(str(speaker), str(20 + speaker))] = 6
    payload = _corpus(groups)
    built = _build(tmp_path, payload, limit=40, pool_mode=POOL_MODE_FRACTION)
    prov = built["provenance"]
    cap = int(40 * 0.10)
    counts = Counter(_speaker_of(row) for row in built["rows"])
    assert built["result"]["clips"] == 40
    assert prov["balance_cap"] == cap
    assert max(counts.values()) <= cap, counts
    assert prov["balance_cap_relaxed"] is False
    assert prov["max_speaker_clips"] <= cap


# --------------------------------------------------------------------------
# The proof path is untouched
# --------------------------------------------------------------------------

def test_the_proof_path_still_probes_the_legacy_pool(tmp_path):
    """Legacy mode probes `limit * POOL_MULTIPLIER` candidates, and its
    provenance carries no fraction-mode keys at all."""
    groups = {(f"90{s}", f"{s}a"): 20 for s in range(12)}
    payload = _corpus(groups, invalid_per_group=20)
    built = _build(tmp_path, payload, limit=20)
    prov = built["provenance"]
    assert prov["pool_candidates"] == 20 * POOL_MULTIPLIER
    assert "pool_mode" not in prov
    assert "valid_target" not in prov
    assert "pool_shortfall" not in prov


def test_the_320_clip_proof_build_is_byte_identical(tmp_path):
    """Pin: the proof-size build reproduces the harvested proof shard byte for
    byte. The golden digest was taken from the pre-change implementation."""
    built = _build(tmp_path, _golden_corpus(), limit=320, seed=0)
    manifest = (built["workdir"] / "shard_manifest.jsonl").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    assert digest == "6279359fc1ef5aa5642201b8b1488fefb3a0212d977a44d7101dbecf8ae36a6c"
    prov = built["provenance"]
    assert prov["clips"] == 320
    assert prov["pool_candidates"] == 720
    assert prov["probed_candidates"] == 360
    assert prov["max_speaker_clips"] == 29
    assert prov["max_book_clips"] == 15
    assert prov["balance_cap_relaxed"] is False
    assert set(prov) == {
        "approx_hours", "balance_cap", "balance_cap_relaxed", "balance_fraction",
        "balance_groups", "balanced", "builder", "clips", "corpus", "license",
        "max_book_clips", "max_speaker_clips", "pool_candidates",
        "probed_candidates", "release", "seed", "url",
    }
