"""Korean teacher-synthesis-to-manifest lane (data-generation distillation).

Design: docs/research/2026-12-22-ko-datagen-design.md. Scratch ko training is
ruled out (400k-step budget); the ko path is to synthesize Korean speech with
the Qwen3-TTS teacher and train a pocket-architecture student on the
teacher-generated audio. This module is the only new code that path needs:
text list -> teacher synthesis -> wav clips + a shard manifest in the exact
upstream training schema (path/duration/transcript/speaker, see
training/shardprep.py write_manifest) plus a provenance sidecar.

Everything heavy is injectable so the module unit-tests on CPU with a mock
synthesizer and no qwen-tts install:

- `synthesizer` is a callable ``fn(text, language, voice) -> (wav, sr)``.
  `qwen_clone_synthesizer()` builds the real one lazily (qwen-tts lives in
  its own venv pattern; see docs/provenance-register.md).
- `transcriber`/`scorer` implement the optional ASR round-trip filter; both
  are optional and default to off.

Voice diversity is the point of the `Voice` type: a shard synthesized in one
voice teaches one voice (the pathology speaker balancing exists to avoid,
see shardprep speaker-balancing section). Voices are either voice-clone
references (ref audio + transcript, harvested from Zeroth-Korean readers in
the Kaggle kernel) or CustomVoice preset speakers (Qwen3-TTS-12Hz-0.6B-
CustomVoice ships exactly one Korean-native speaker, "Sohee", so presets
alone cannot staff a multi-voice shard).
"""

from __future__ import annotations

import json
import random
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

from training.shardprep import (
    DEFAULT_SPEAKER_CAP_FRACTION,
    MIN_DURATION_SEC,
    MAX_DURATION_SEC,
    Reservoir,
    Clip,
    balance_cap,
    balance_groups,
    probe_duration,
    select_balanced,
    write_manifest,
)

TEACHER_MODEL_DEFAULT = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
TEACHER_LICENSE = "Apache-2.0"
LANG_NAME = {"ko": "Korean"}

# ASR round-trip gate. Whisper-small's ko CER on clean teacher audio measured
# ~0.05-0.15 in the 2026-12-22 lanes; 0.30 catches gross failures (wrong
# language, truncation, gibberish) while tolerating ASR noise on short clips.
DEFAULT_MAX_CER = 0.30
# Synthesize this much extra so the duration/ASR filters can drop clips and
# still fill the shard.
DEFAULT_OVERSAMPLE = 1.25


@dataclass(frozen=True)
class Voice:
    """One synthetic voice. `kind` selects the teacher call:

    - "clone": voice-clone from `ref_audio` + `ref_text` (Base model).
    - "custom": CustomVoice preset `speaker` name (CustomVoice checkpoint).
    """

    voice_id: str
    kind: str = "clone"
    ref_audio: str | None = None
    ref_text: str | None = None
    speaker: str | None = None
    source: str = ""  # provenance: where the ref came from


@dataclass(frozen=True)
class TextJob:
    job_id: str
    text: str
    source: str = ""  # e.g. "zeroth-korean" or a file path


@dataclass
class SynthRecord:
    """Per-clip provenance row for the datagen sidecar."""

    job_id: str
    voice_id: str
    path: str
    duration: float | None = None
    transcript: str = ""
    kept: bool = False
    drop_reason: str = ""
    cer: float | None = None
    synth_seconds: float = 0.0
    audio_seconds: float = 0.0
    seed: int = 0
    error: str = ""


def load_text_jobs(path: str | Path) -> list[TextJob]:
    """Load synthesis texts.

    `.jsonl`: one {"id"?, "text", "source"?} per line (`id` defaults to the
    line number). `.txt`: one sentence per line, ids `t0000...`. Any other
    suffix is read as UTF-8 text, one sentence per line.
    """
    path = Path(path)
    jobs: list[TextJob] = []
    if path.suffix == ".jsonl":
        for i, line in enumerate(path.read_text().splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            jobs.append(TextJob(
                job_id=str(row.get("id", f"t{i:05d}")),
                text=row["text"].strip(),
                source=row.get("source", str(path)),
            ))
    else:
        for i, line in enumerate(path.read_text().splitlines()):
            text = line.strip()
            if text:
                jobs.append(TextJob(job_id=f"t{i:05d}", text=text, source=str(path)))
    return jobs


def assign_voices(jobs: list[TextJob], voices: list[Voice], seed: int = 0) -> list[tuple[TextJob, Voice]]:
    """Deal jobs across voices: seeded shuffle, then round-robin.

    Round-robin after a seeded shuffle gives every voice an equal share of
    the job list up front; the duration/ASR filters thin it unevenly, so the
    final shard is re-balanced by `balance_shard` before the manifest write.
    """
    if not voices:
        raise ValueError("at least one voice is required")
    order = list(jobs)
    random.Random(seed).shuffle(order)
    return [(job, voices[i % len(voices)]) for i, job in enumerate(order)]


def qwen_clone_synthesizer(model_id: str = TEACHER_MODEL_DEFAULT,
                           device: str | None = None,
                           dtype: str = "auto") -> object:
    """Build the real Qwen3-TTS voice-clone synthesizer.

    Returns ``fn(text, language, voice) -> (wav_float32_ndarray, sample_rate)``.
    dtype: "bf16" on CUDA (fp16 is broken on T4, sm_75 — NaN logits in
    multinomial sampling, measured 2026-12-22), "fp32" on CPU. qwen-tts is
    imported lazily so this module stays importable without it.
    """
    import torch  # noqa: PLC0415 - lazy: qwen-tts venv pattern
    from qwen_tts import Qwen3TTSModel  # noqa: PLC0415

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        dtype = "bf16" if device == "cuda" else "fp32"
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                   "fp32": torch.float32}[dtype]
    model = Qwen3TTSModel.from_pretrained(
        model_id, device_map=device, dtype=torch_dtype,
        attn_implementation="sdpa",
    )

    def synthesize(text: str, language: str, voice: Voice):
        if voice.kind == "custom":
            if voice.speaker is None:
                raise ValueError(f"custom voice {voice.voice_id} has no speaker")
            wavs, sr = model.generate_custom_voice(
                text=text, language=language, speaker=voice.speaker)
        else:
            if not voice.ref_audio or not voice.ref_text:
                raise ValueError(f"clone voice {voice.voice_id} lacks ref_audio/ref_text")
            wavs, sr = model.generate_voice_clone(
                text=text, language=language,
                ref_audio=voice.ref_audio, ref_text=voice.ref_text)
        import numpy as np  # noqa: PLC0415
        wav = (np.concatenate([np.asarray(w, dtype=np.float32) for w in wavs])
               if len(wavs) > 1 else np.asarray(wavs[0], dtype=np.float32))
        return wav, int(sr)

    return synthesize


def simple_cer(reference: str, hypothesis: str) -> float:
    """Character error rate after light normalization.

    ko normalization: NFKC-ish whitespace/punctuation strip, keep hangul,
    digits, latin. Deliberately dumber than ttseval.score.error_rate v4 —
    the round-trip gate only needs to catch gross synthesis failures, and
    keeping it dependency-free means the kernel needs no eval package.
    """
    def norm(s: str) -> str:
        s = unicodedata_normalize(s)
        return "".join(ch for ch in s if not ch.isspace() and ch.isalnum())

    ref, hyp = norm(reference), norm(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    # Levenshtein on characters.
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def unicodedata_normalize(s: str) -> str:
    import unicodedata  # noqa: PLC0415
    return unicodedata.normalize("NFKC", s)


def whisper_transcriber(model_size: str = "small", device: str = "cpu",
                        compute_type: str = "int8", language: str = "ko"):
    """faster-whisper round-trip transcriber: fn(pcm float32, sr, lang) -> text.

    Lazy factory; faster-whisper is a kernel-installed dep, not a project dep.
    """
    from faster_whisper import WhisperModel  # noqa: PLC0415

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(pcm, sr: int, lang: str) -> str:
        audio = pcm
        if sr != 16000:
            # faster-whisper transcribe() on arrays expects 16 kHz mono
            # float32; resample_poly is exact-ratio (24k->16k = 2/3).
            import numpy as np  # noqa: PLC0415
            from scipy.signal import resample_poly  # noqa: PLC0415
            g = __import__("math").gcd(sr, 16000)
            audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
        segments, _ = model.transcribe(audio, language=language, beam_size=5)
        return "".join(seg.text for seg in segments).strip()

    return transcribe


def _write_wav(path: Path, wav, sr: int) -> None:
    import soundfile as sf  # noqa: PLC0415
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr)


def _read_wav_pcm(path: Path):
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=np.float32), int(sr)


def synthesize_job(synthesizer, job: TextJob, voice: Voice, out_dir: Path,
                   language: str, seed: int) -> SynthRecord:
    """One text+voice -> one wav under out_dir/clips/. Never raises: failures
    land in the record so a batch run degrades gracefully."""
    record = SynthRecord(job_id=job.job_id, voice_id=voice.voice_id,
                         path="", transcript=job.text, seed=seed)
    t0 = time.time()
    try:
        wav, sr = synthesizer(job.text, language, voice)
        name = f"{job.job_id}__{voice.voice_id}.wav"
        path = out_dir / "clips" / name
        _write_wav(path, wav, sr)
        record.path = f"clips/{name}"
        record.audio_seconds = float(len(wav) / sr) if sr else 0.0
        record.duration = record.audio_seconds
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        record.error = repr(exc)
    record.synth_seconds = time.time() - t0
    return record


def filter_records(records: list[SynthRecord], out_dir: Path,
                   transcriber=None, max_cer: float = DEFAULT_MAX_CER,
                   lang: str = "ko") -> list[SynthRecord]:
    """Duration + optional ASR round-trip gate. Mutates `kept`/`drop_reason`/`cer`."""
    for rec in records:
        if rec.error:
            rec.drop_reason = "synth_error"
            continue
        if rec.duration is None or not (MIN_DURATION_SEC <= rec.duration <= MAX_DURATION_SEC):
            rec.drop_reason = "duration"
            continue
        if transcriber is not None:
            try:
                pcm, sr = _read_wav_pcm(out_dir / rec.path)
                hyp = transcriber(pcm, sr, lang)
                rec.cer = round(simple_cer(rec.transcript, hyp), 4)
                if rec.cer > max_cer:
                    rec.drop_reason = "asr_cer"
                    continue
            except Exception as exc:  # noqa: BLE001 - a broken ASR drops the clip
                rec.drop_reason = f"asr_error:{exc!r}"[:120]
                continue
        rec.kept = True
    return records


def balance_shard(records: list[SynthRecord], limit: int, seed: int,
                  balance_fraction: float | None = DEFAULT_SPEAKER_CAP_FRACTION
                  ) -> tuple[list[SynthRecord], dict]:
    """Apply the shardprep speaker cap over kept records (voice_id = speaker)."""
    kept = [r for r in records if r.kept]
    rng = random.Random(seed)
    rng.shuffle(kept)
    if balance_fraction is None or balance_fraction <= 0:
        return sorted(kept[:limit], key=lambda r: r.job_id), {"balanced": False}
    cap = balance_cap(limit, balance_fraction)
    groups_fn = lambda r: balance_groups(r.job_id, r.voice_id, "datagen")
    chosen, counts, relaxed = select_balanced(kept, limit, groups_fn, cap)
    speaker_counts = {g: n for g, n in counts.items() if g.startswith("spk:")}
    info = {
        "balanced": True,
        "balance_fraction": balance_fraction,
        "balance_cap": cap,
        "balance_groups": len(counts),
        "max_voice_clips": max(speaker_counts.values(), default=0),
        "balance_cap_relaxed": relaxed,
    }
    return sorted(chosen, key=lambda r: r.job_id), info


def write_datagen_manifest(shard_records: list[SynthRecord],
                           all_records: list[SynthRecord], out_dir: Path,
                           seed: int, teacher_model: str,
                           text_source: str, extra: dict | None = None) -> dict:
    """Write shard_manifest.jsonl (upstream schema) + provenance + sidecar.

    `shard_records` become manifest rows; `all_records` (attempted clips,
    kept or dropped) become the datagen_clips.jsonl sidecar so every
    synthesis attempt keeps its provenance.
    """
    out_dir = Path(out_dir)
    clips = [Clip(clip_id=r.job_id, path=r.path, duration=r.duration,
                  transcript=r.transcript, speaker=r.voice_id)
             for r in shard_records]
    manifest = write_manifest(clips, out_dir / "shard_manifest.jsonl")
    provenance = {
        "corpus": "qwen3-tts-synthetic-ko",
        "license": f"synthetic; teacher {TEACHER_LICENSE}; "
                   f"texts {text_source}",
        "teacher_model": teacher_model,
        "teacher_license": TEACHER_LICENSE,
        "text_source": text_source,
        "seed": seed,
        "clips": len(clips),
        "builder": "ko_datagen",
    }
    if extra:
        provenance.update(extra)
    (out_dir / "shard_manifest.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    shard_ids = {id(r) for r in shard_records}
    with open(out_dir / "datagen_clips.jsonl", "w") as handle:
        for r in all_records:
            handle.write(json.dumps({
                "job_id": r.job_id, "voice_id": r.voice_id, "path": r.path,
                "duration": r.duration, "transcript": r.transcript,
                "kept": r.kept, "in_shard": id(r) in shard_ids,
                "drop_reason": r.drop_reason, "cer": r.cer,
                "synth_seconds": round(r.synth_seconds, 3),
                "audio_seconds": round(r.audio_seconds, 3),
                "seed": r.seed, "error": r.error,
            }, ensure_ascii=False) + "\n")
    return {"manifest": str(manifest), "clips": len(clips)}


def run_datagen(jobs: list[TextJob], voices: list[Voice], out_dir: Path,
                synthesizer, limit: int = 320, seed: int = 0,
                language: str = "Korean", lang: str = "ko",
                transcriber=None, max_cer: float = DEFAULT_MAX_CER,
                oversample: float = DEFAULT_OVERSAMPLE,
                balance_fraction: float | None = DEFAULT_SPEAKER_CAP_FRACTION,
                teacher_model: str = TEACHER_MODEL_DEFAULT,
                text_source: str = "", on_progress=None,
                deadline: float | None = None) -> dict:
    """Full lane: texts x voices -> synth -> filter -> balanced manifest.

    Attempts up to `ceil(limit * oversample)` jobs, stopping early once
    `limit` clips pass the gates. Returns the run summary dict.

    `deadline` is an epoch time (`time.time()` scale). No new attempt starts
    once it has passed; the clips kept so far are written as a partial shard
    and `wall_budget_exceeded` is set in the summary and the provenance
    sidecar. A synthesis call that is already running is not interrupted.
    """
    out_dir = Path(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    pairs = assign_voices(jobs, voices, seed)
    # Synthesize in dealt order, filtering each clip as it lands, and stop as
    # soon as `limit` clips have passed the gates: oversample is a ceiling on
    # attempts, not a quota. This keeps GPU time proportional to yield.
    max_attempts = min(len(pairs), int(limit * oversample + 0.999))
    records: list[SynthRecord] = []
    kept_count = 0
    out_of_time = False
    for i, (job, voice) in enumerate(pairs[:max_attempts]):
        if deadline is not None and time.time() >= deadline:
            out_of_time = True
            if on_progress:
                on_progress(f"wall budget exceeded after {i}/{max_attempts} "
                            f"attempts ({kept_count} kept); writing partial shard")
            break
        rec = synthesize_job(synthesizer, job, voice, out_dir, language, seed)
        filter_records([rec], out_dir, transcriber=transcriber,
                       max_cer=max_cer, lang=lang)
        records.append(rec)
        kept_count += int(rec.kept)
        if on_progress and (i + 1) % 10 == 0:
            on_progress(f"synthesized {i + 1}/{max_attempts} "
                        f"({kept_count} kept)")
        if kept_count >= limit:
            break
    kept_records, balance_info = balance_shard(records, limit, seed,
                                             balance_fraction)
    summary_extra = dict(balance_info)
    summary_extra["wall_budget_exceeded"] = out_of_time
    summary_extra["attempted"] = len(records)
    summary_extra["kept_after_filter"] = sum(1 for r in records if r.kept)
    summary_extra["dropped"] = sum(1 for r in records if not r.kept)
    result = write_datagen_manifest(kept_records, records, out_dir, seed,
                                    teacher_model, text_source,
                                    extra=summary_extra)
    shard_paths = {r.path for r in kept_records}
    for r in records:  # keep the output bundle clean: only shard clips
        if r.path and r.path not in shard_paths:
            (out_dir / r.path).unlink(missing_ok=True)
    result.update({
        "attempted": len(records),
        "kept": len(kept_records),
        "balance": balance_info,
        "wall_budget_exceeded": out_of_time,
        "out_dir": str(out_dir),
    })
    return result


# --------------------------------------------------------------------------
# Zeroth-Korean harvest: texts + voice-clone references in ONE stream pass
# --------------------------------------------------------------------------

_ZEROTH_URL = "https://openslr.org/resources/40/zeroth_korean.tar.gz"


def _looks_like_transcript_member(name: str) -> bool:
    return name.rsplit("/", 1)[-1].endswith(".trans.txt")


def _looks_like_audio_member(name: str) -> bool:
    return name.lower().endswith((".flac", ".opus", ".wav", ".mp3"))


@dataclass
class RefClip:
    """A harvested corpus clip usable as a voice-clone reference."""

    clip_id: str
    member_name: str
    audio: bytes
    duration: float
    transcript: str
    speaker: str


def harvest_zeroth(source: str, want_refs: int, seed: int = 0,
                   min_ref_sec: float = 3.0, max_ref_sec: float = 10.0,
                   part_prefix: str = "train",
                   on_progress=None) -> tuple[list[TextJob], list[RefClip]]:
    """Single streaming pass over the Zeroth-Korean tarball.

    Collects every transcript (the text pool, pre-verbalized read Korean) and
    reservoir-samples `want_refs` audio clips inside [min_ref_sec,
    max_ref_sec] as voice-clone references, paired with their transcripts.
    The archive is never written to disk (same contract as
    shardprep.build_shard_reservoir).

    Layout (verified 2026-12-22 against the live tarball):
    `<part>/<script>/<reader>/<reader>_<script>_<seq>.flac` audio with
    `<reader>_<script>.trans.txt` transcripts, where `<part>` is e.g.
    `train_data_01`/`test_data_01`. `part_prefix` keeps only train parts;
    the reader id (first '_' token of the utterance id) is the speaker.
    """
    from training.shardprep import _open_corpus_stream  # noqa: PLC0415
    from training.shardprep import parse_librispeech_transcript  # noqa: PLC0415

    reservoir = Reservoir(want_refs, seed)
    transcripts: dict[str, str] = {}
    speakers: dict[str, str] = {}
    audio_count = valid_count = 0

    stream = _open_corpus_stream(source)
    try:
        with stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = member.name
                    # keep only the requested corpus part(s), e.g. train_*
                    if not name.split("/", 1)[0].startswith(part_prefix):
                        continue
                    if _looks_like_audio_member(name):
                        audio_count += 1
                        audio = tar.extractfile(member).read()
                        duration = probe_duration(audio, name)
                        if duration is None or not (
                                min_ref_sec <= duration <= max_ref_sec):
                            continue
                        clip_id = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        reservoir.offer(RefClip(
                            clip_id=clip_id, member_name=name, audio=audio,
                            duration=duration, transcript="", speaker=""))
                        valid_count += 1
                        if on_progress and valid_count % 500 == 0:
                            on_progress(f"{valid_count} ref candidates seen")
                        continue
                    if not _looks_like_transcript_member(name):
                        continue
                    payload = tar.extractfile(member).read().decode(
                        "utf-8", "replace")
                    for utt_id, text in parse_librispeech_transcript(payload).items():
                        transcripts.setdefault(utt_id, text)
                        speakers.setdefault(
                            utt_id, utt_id.replace("-", "_").split("_")[0])
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"zeroth stream broke mid-pass ({exc!r}); no harvest written"
        ) from exc

    if on_progress:
        on_progress(
            f"pass complete: {audio_count} audio members, {valid_count} ref "
            f"candidates, {len(transcripts)} transcripts")

    refs: list[RefClip] = []
    for entry in reservoir.items:
        text = transcripts.get(entry.clip_id)
        if not text:
            continue
        refs.append(RefClip(
            clip_id=entry.clip_id, member_name=entry.member_name,
            audio=entry.audio, duration=entry.duration, transcript=text,
            speaker=speakers.get(entry.clip_id,
                                 entry.clip_id.split("_")[0])))
    # Deterministic order; speaker diversity comes from the corpus itself.
    refs.sort(key=lambda r: r.clip_id)

    # Text pool: transcripts whose audio we did NOT necessarily keep. Prefer
    # medium-length utterances (30-200 chars) — long enough to be fluent,
    # short enough to synthesize inside the [1 s, 12 s] clip band.
    jobs = [TextJob(job_id=utt_id, text=text, source="zeroth-korean")
            for utt_id, text in sorted(transcripts.items())
            if 30 <= len(text) <= 200]
    random.Random(seed).shuffle(jobs)
    return jobs, refs


def refs_to_voices(refs: list[RefClip], refs_dir: Path, want: int,
                   seed: int = 0) -> list[Voice]:
    """Pick `want` distinct-speaker refs (one clip per speaker) as Voices.

    The speaker cap math needs >=10 voices for a 320-clip shard at the 10%
    default; pass want>=12 for headroom. Ref audio is written under
    refs_dir/<voice_id>.<ext> so the synthesizer gets a stable path; the
    original member extension is preserved for soundfile.
    """
    refs_dir = Path(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)
    by_speaker: dict[str, RefClip] = {}
    for ref in refs:
        by_speaker.setdefault(ref.speaker, ref)
    speakers = sorted(by_speaker)
    random.Random(seed).shuffle(speakers)
    voices: list[Voice] = []
    for speaker in speakers[:want]:
        ref = by_speaker[speaker]
        ext = Path(ref.member_name).suffix or ".wav"
        target = refs_dir / f"ref_{speaker}{ext}"
        if not target.exists():
            target.write_bytes(ref.audio)
        voices.append(Voice(
            voice_id=f"zeroth-{speaker}", kind="clone",
            ref_audio=str(target), ref_text=ref.transcript,
            source=f"zeroth-korean:{ref.clip_id} (CC-BY-4.0)"))
    return voices
