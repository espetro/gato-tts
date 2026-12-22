"""Tests for training/ko_datagen.py: the ko teacher-synthesis lane.

Synthesis is mocked (a tiny sine-wave "voice" per Voice.voice_id); no
qwen-tts, no GPU, no network. The harvest test builds a synthetic zeroth-
shaped tarball in memory.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from training import ko_datagen
from training.ko_datagen import (
    RefClip,
    TextJob,
    Voice,
    assign_voices,
    balance_shard,
    filter_records,
    harvest_zeroth,
    load_text_jobs,
    refs_to_voices,
    run_datagen,
    simple_cer,
    synthesize_job,
)

sf = pytest.importorskip("soundfile")


def _wav_bytes(seconds: float = 2.0, sr: int = 24000, freq: float = 220.0) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _flac_bytes(seconds: float = 2.0, sr: int = 16000, freq: float = 330.0) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, format="FLAC")
    return buf.getvalue()


def _mock_synth(text: str, language: str, voice: Voice):
    """Deterministic 'synthesis': duration grows with text length so the
    duration filter has something to bite on. Returns 24 kHz float32."""
    seconds = min(11.0, max(1.2, len(text) / 30.0))
    sr = 24000
    t = np.arange(int(seconds * sr)) / sr
    freq = 200.0 + (sum(ord(c) for c in voice.voice_id) % 400)
    wav = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return wav, sr


def _voices(n: int) -> list[Voice]:
    return [Voice(voice_id=f"v{i}", kind="clone",
                  ref_audio="/dev/null", ref_text="ref") for i in range(n)]


def _jobs(n: int, prefix: str = "안녕하세요") -> list[TextJob]:
    return [TextJob(job_id=f"{prefix}-{i:03d}", text=f"{prefix} 테스트 문장 {i}입니다.")
            for i in range(n)]


def test_load_text_jobs_txt_and_jsonl(tmp_path):
    txt = tmp_path / "texts.txt"
    txt.write_text("첫 번째 문장\n\n두 번째 문장\n")
    jobs = load_text_jobs(txt)
    assert [j.text for j in jobs] == ["첫 번째 문장", "두 번째 문장"]
    assert jobs[0].job_id == "t00000"

    js = tmp_path / "texts.jsonl"
    js.write_text('{"id": "a", "text": "하나", "source": "zeroth"}\n{"text": "둘"}\n')
    jobs = load_text_jobs(js)
    assert jobs[0].job_id == "a" and jobs[0].source == "zeroth"
    assert jobs[1].job_id == "t00001"


def test_assign_voices_round_robin_balanced():
    jobs = _jobs(10)
    voices = _voices(4)
    pairs = assign_voices(jobs, voices, seed=0)
    counts = {}
    for _, v in pairs:
        counts[v.voice_id] = counts.get(v.voice_id, 0) + 1
    assert sorted(counts.values()) == [2, 2, 3, 3]
    assert len({j.job_id for j, _ in pairs}) == 10


def test_simple_cer():
    assert simple_cer("안녕하세요", "안녕하세요") == 0.0
    assert simple_cer("안녕하세요", "안녕하세용") == pytest.approx(1 / 5)
    assert simple_cer("", "") == 0.0
    # punctuation and spaces are normalized away
    assert simple_cer("안녕 하세요!", "안녕하세요") == 0.0


def test_synthesize_job_writes_clip(tmp_path):
    rec = synthesize_job(_mock_synth, TextJob("j1", "짧은 문장"),
                         _voices(1)[0], tmp_path, "Korean", seed=0)
    assert rec.error == ""
    assert rec.kept is False  # not filtered yet
    assert (tmp_path / rec.path).exists()
    assert rec.duration and 1.0 <= rec.duration <= 12.0
    assert rec.audio_seconds == pytest.approx(rec.duration, abs=0.01)


def test_filter_records_duration_and_asr(tmp_path):
    # one good clip, one too short, one too long, one ASR mismatch
    jobs = [
        TextJob("good", "이 문장은 적당한 길이의 한국어 문장입니다."),
        TextJob("tiny", "가"),
        TextJob("huge", "가" * 400),
        TextJob("bad", "정상적인 문장"),
    ]
    voices = _voices(1)
    records = [synthesize_job(_mock_synth, j, voices[0], tmp_path, "Korean", 0)
               for j in jobs]
    # force durations: mock gives tiny->1.2s (passes), so override via filter
    # on synthetic durations instead: patch records directly.
    for r in records:
        r.duration = {"good": 4.0, "tiny": 0.4, "huge": 13.0,
                      "bad": 3.0}[r.job_id]

    def transcriber(pcm, sr, lang):
        # returns the transcript for 'good', garbage for 'bad'
        return "이 문장은 적당한 길이의 한국어 문장입니다." if pcm is not None else ""

    # simpler: transcriber keyed off nothing; use per-file check via cer
    def transcriber2(pcm, sr, lang):
        return "완전히 다른 문장" if len(pcm) else ""

    filter_records(records, tmp_path, transcriber=None)
    by_id = {r.job_id: r for r in records}
    assert by_id["good"].kept and by_id["good"].drop_reason == ""
    assert by_id["tiny"].drop_reason == "duration"
    assert by_id["huge"].drop_reason == "duration"

    # now with an ASR gate that always mismatches
    records2 = [synthesize_job(_mock_synth, j, voices[0], tmp_path, "Korean", 0)
                for j in jobs]
    for r in records2:
        r.duration = 3.0
    filter_records(records2, tmp_path,
                   transcriber=lambda pcm, sr, lang: "전혀 다른 내용",
                   max_cer=0.30, lang="ko")
    assert all(r.drop_reason == "asr_cer" for r in records2)


def test_balance_shard_caps_voices(tmp_path):
    voices = _voices(4)
    records = []
    for i in range(8):
        rec = synthesize_job(_mock_synth, TextJob(f"j{i}", "문장입니다" * 5),
                             voices[i % 4], tmp_path, "Korean", 0)
        rec.kept = True
        rec.duration = 3.0
        records.append(rec)
    # limit 4, fraction 0.5 -> cap 2 per voice; 4 voices x 2 = 8 >= 4, no relax
    chosen, info = balance_shard(records, limit=4, seed=0,
                                 balance_fraction=0.5)
    assert len(chosen) == 4
    assert info["balance_cap"] == 2
    assert info["balance_cap_relaxed"] is False
    counts = {}
    for r in chosen:
        counts[r.voice_id] = counts.get(r.voice_id, 0) + 1
    assert max(counts.values()) <= 2
    # a shard the voices cannot fill under the cap relaxes rather than
    # shipping short
    chosen2, info2 = balance_shard(records, limit=8, seed=0,
                                   balance_fraction=0.1)  # cap 1, 4 voices -> 4 < 8
    assert len(chosen2) == 8
    assert info2["balance_cap_relaxed"] is True


def test_run_datagen_end_to_end(tmp_path):
    out = tmp_path / "shard"
    jobs = _jobs(12)
    voices = _voices(3)
    result = run_datagen(jobs, voices, out, _mock_synth, limit=6, seed=0,
                         oversample=2.0, balance_fraction=None,
                         teacher_model="mock/teacher", text_source="test")
    assert result["kept"] == 6
    # early stop: attempts halt once the shard fills, so only 6 were tried
    assert result["attempted"] == 6
    manifest = out / "shard_manifest.jsonl"
    rows = [json.loads(l) for l in manifest.read_text().splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert set(row) >= {"path", "duration", "transcript", "speaker"}
        assert (out / row["path"]).exists()
    prov = json.loads((out / "shard_manifest.provenance.json").read_text())
    assert prov["teacher_model"] == "mock/teacher"
    assert prov["builder"] == "ko_datagen"
    sidecar = [json.loads(l) for l in
               (out / "datagen_clips.jsonl").read_text().splitlines()]
    assert len(sidecar) == 6  # every attempt recorded
    assert all(r["in_shard"] for r in sidecar)


def _zeroth_tar_bytes() -> bytes:
    """Synthetic zeroth-shaped tarball: train_data_01/<script>/<reader>/."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        # reader 101, script 001: 3 audio + transcript
        for seq in (100, 101, 102):
            name = f"train_data_01/001/101/101_001_{seq}.flac"
            data = _flac_bytes(seconds=2.0 + seq % 3)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        trans = ("101_001_100 첫 번째 문장입니다.\n"
                 "101_001_101 두 번째 문장입니다.\n"
                 "101_001_102 세 번째 문장입니다.\n").encode()
        info = tarfile.TarInfo("train_data_01/001/101/101_001.trans.txt")
        info.size = len(trans)
        tar.addfile(info, io.BytesIO(trans))
        # reader 102, script 001: 2 audio + transcript
        for seq in (200, 201):
            name = f"train_data_01/001/102/102_001_{seq}.flac"
            data = _flac_bytes(seconds=3.0)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        trans = ("102_001_200 네 번째 문장입니다.\n"
                 "102_001_201 다섯 번째 문장입니다.\n").encode()
        info = tarfile.TarInfo("train_data_01/001/102/102_001.trans.txt")
        info.size = len(trans)
        tar.addfile(info, io.BytesIO(trans))
        # test part must be excluded by part_prefix
        data = _flac_bytes(seconds=4.0)
        info = tarfile.TarInfo("test_data_01/001/101/101_001_999.flac")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf.read()


def test_harvest_zeroth_local_tar(tmp_path):
    archive = tmp_path / "zeroth_korean.tar.gz"
    archive.write_bytes(_zeroth_tar_bytes())
    jobs, refs = harvest_zeroth(str(archive), want_refs=4, seed=0,
                                min_ref_sec=1.5, max_ref_sec=6.0)
    # 5 train transcripts in the 30-200 char? texts are short (<30 chars) so
    # the job filter drops them — check refs instead.
    assert len(refs) == 4  # want_refs cap
    speakers = {r.speaker for r in refs}
    assert speakers == {"101", "102"}
    assert all(r.transcript for r in refs)
    # no test-part clip leaked in
    assert all("test_data" not in r.member_name for r in refs)


def test_refs_to_voices_one_per_speaker(tmp_path):
    archive = tmp_path / "zeroth_korean.tar.gz"
    archive.write_bytes(_zeroth_tar_bytes())
    _, refs = harvest_zeroth(str(archive), want_refs=4, seed=0,
                             min_ref_sec=1.5, max_ref_sec=6.0)
    voices = refs_to_voices(refs, tmp_path / "refs", want=2, seed=0)
    assert len(voices) == 2
    assert len({v.voice_id for v in voices}) == 2
    for v in voices:
        assert v.kind == "clone"
        assert v.ref_audio and Path(v.ref_audio).exists()
        assert v.ref_text
        assert "CC-BY-4.0" in v.source


@pytest.mark.parametrize("budget_calls", [0, 4])
def test_run_datagen_stops_at_deadline(tmp_path, monkeypatch, budget_calls):
    """The wall budget yields a partial, marked shard instead of running on."""
    now = [1000.0]
    monkeypatch.setattr("training.ko_datagen.time.time", lambda: now[0])

    def slow_synth(text, language, voice):
        now[0] += 10.0
        return _mock_synth(text, language, voice)

    out = tmp_path / "shard"
    messages = []
    result = run_datagen(_jobs(12), _voices(3), out, slow_synth, limit=6,
                         balance_fraction=None, teacher_model="mock/teacher",
                         text_source="test", on_progress=messages.append,
                         deadline=1000.0 + 10.0 * budget_calls)
    assert result["wall_budget_exceeded"] is True
    assert result["attempted"] == result["kept"] == budget_calls
    rows = (out / "shard_manifest.jsonl").read_text().splitlines()
    assert len(rows) == budget_calls
    prov = json.loads((out / "shard_manifest.provenance.json").read_text())
    assert prov["wall_budget_exceeded"] is True
    assert any("wall budget exceeded" in m for m in messages)


def test_run_datagen_within_deadline_is_not_marked(tmp_path):
    result = run_datagen(_jobs(4), _voices(2), tmp_path / "shard", _mock_synth,
                         limit=2, balance_fraction=None,
                         deadline=time.time() + 3600)
    assert result["wall_budget_exceeded"] is False
    assert result["kept"] == 2
