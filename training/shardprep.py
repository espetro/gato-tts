"""Training data shards: provenance-cleared, deterministic per-language clip selection.

History (docs/decisions.md, 2026-12-22): the M0 measurement pilot shard came from
LibriSpeech dev-clean (OpenSLR-12, CC-BY-4.0) because Mozilla moved all Common
Voice downloads behind an authenticated session in October 2025 (Mozilla Data
Collective) and the HF `mozilla-foundation/common_voice_*` repos are README-only
stubs — no headless path. This module generalizes the pilot's selection logic to
parameterized (corpus, language) pairs for the es/fr/de/ko multilingual push.

Corpus registry (verified 2026-12-22, see docs/research/2026-12-22-multilingual-data-plan.md):

- `librispeech` en — OpenSLR-12, CC-BY-4.0, anonymous HTTPS. Pilot source.
- `mls` es/fr/de — Multilingual LibriSpeech, OpenSLR-94, CC-BY-4.0, anonymous
  HTTPS from dl.fbaipublicfiles.com. Documented CC-BY fallback (attribution
  machinery required in shipping chains) while Common Voice stays first choice.
- `zeroth_korean` ko — OpenSLR-40, CC-BY-4.0, anonymous HTTPS from the zeroth
  GCS bucket. ~52 h read Korean speech; Common Voice Korean validated volume
  (~2.6 h site aggregate 2026-12-22) is not trainable.
- `common_voice` es/fr/de/ko — CC0, first choice per the provenance register,
  but auth-walled at source. Headless use goes through Kaggle dataset mirrors
  (third-party dumps of validated clips) mounted as input directories, or a
  browser-authenticated download uploaded to the venue. Mirror rows need the
  provenance caveats in the research doc before entering a training chain.

The heavy parts (tarball streaming, duration probing, clip extraction) run in
the kernel, not on this Mac. Locally only the pure selection/manifest logic is
unit-tested, on synthetic audio and synthetic archives.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import json
import random
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

# Source of record: https://www.openslr.org/12/ (LibriSpeech, CC-BY-4.0;
# audio and texts public-domain LibriVox/Project Gutenberg, corpus release
# under CC-BY-4.0 per the OpenSLR page). dev-clean: 337 MB, 2703 utterances,
# 40 speakers, read English speech with per-utterance transcripts.
LIBRISPEECH_DEV_CLEAN_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_PROVENANCE = {
    "corpus": "LibriSpeech dev-clean",
    "release": "OpenSLR-12 (2017-10-03 file date)",
    "license": "CC-BY-4.0",
    "url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
}

DEFAULT_CLIP_COUNT = 320
MIN_DURATION_SEC = 1.0
MAX_DURATION_SEC = 12.0

# Candidate pool multiplier for streaming builds: candidates are probed in
# seeded order until `limit` clips pass the duration bounds, so corpora whose
# transcripts lack durations (MLS, Common Voice) still terminate quickly.
POOL_MULTIPLIER = 8


@dataclass(frozen=True)
class CorpusSpec:
    """A downloadable/mountable corpus for one language."""

    key: str  # "librispeech" | "mls" | "zeroth_korean" | "common_voice"
    lang: str  # ISO code used by eval suites and manifests
    license: str  # SPDX-ish label; the register holds the reviewed text
    url: str  # anonymous HTTPS tarball, or "" for directory-mounted corpora
    indexer: str  # "transtxt" | "mls" | "common_voice"
    provenance: dict = field(default_factory=dict)

    def corpus_name(self) -> str:
        return f"{self.key}-{self.lang}"


CORPORA: dict[tuple[str, str], CorpusSpec] = {}


def _register(spec: CorpusSpec) -> None:
    CORPORA[(spec.key, spec.lang)] = spec


_register(CorpusSpec(
    key="librispeech", lang="en", license="CC-BY-4.0",
    url=LIBRISPEECH_DEV_CLEAN_URL, indexer="transtxt",
    provenance=dict(LIBRISPEECH_PROVENANCE),
))

MLS_LANGUAGES = {"es": "spanish", "fr": "french", "de": "german"}
MLS_HOURS = {"es": "~1.0k", "fr": "~1.0k", "de": "~2.0k"}
for _lang, _mls_name in MLS_LANGUAGES.items():
    _register(CorpusSpec(
        key="mls", lang=_lang, license="CC-BY-4.0",
        url=f"https://dl.fbaipublicfiles.com/mls/mls_{_mls_name}_opus.tar.gz",
        indexer="mls",
        provenance={
            "corpus": f"Multilingual LibriSpeech ({_mls_name}, opus)",
            "release": "OpenSLR-94 (2020-12, post-paper update)",
            "license": "CC-BY-4.0",
            "url": f"https://dl.fbaipublicfiles.com/mls/mls_{_mls_name}_opus.tar.gz",
            "approx_hours": MLS_HOURS[_lang],
        },
    ))

_register(CorpusSpec(
    key="zeroth_korean", lang="ko", license="CC-BY-4.0",
    url="https://openslr.org/resources/40/zeroth_korean.tar.gz",
    indexer="transtxt",
    provenance={
        "corpus": "Zeroth-Korean (OpenSLR-40, 51.6 h train + 1.2 h test)",
        "release": "OpenSLR-40 (2018-07-16 content, zeroth_project GCS bucket)",
        "license": "CC-BY-4.0",
        "url": "https://openslr.org/resources/40/zeroth_korean.tar.gz",
    },
))

# Common Voice rows stay source-less on purpose: the Mozilla download is
# auth-walled (Mozilla Data Collective, October 2025). Use them with
# source_dir pointing at a mounted mirror or an uploaded extract.
for _lang in ("es", "fr", "de", "ko"):
    _register(CorpusSpec(
        key="common_voice", lang=_lang, license="CC0-1.0",
        url="", indexer="common_voice",
        provenance={
            "corpus": f"Common Voice validated ({_lang})",
            "release": "Mozilla Common Voice (mirror-dependent, see research doc)",
            "license": "CC0-1.0",
            "url": "https://commonvoice.mozilla.org/en/datasets (auth-walled)",
        },
    ))


def get_spec(corpus: str, lang: str) -> CorpusSpec:
    try:
        return CORPORA[(corpus, lang)]
    except KeyError:
        known = ", ".join(sorted(f"{k}/{l}" for k, l in CORPORA))
        raise ValueError(f"unknown corpus/lang {corpus}/{lang}; known: {known}") from None


@dataclass
class Clip:
    """One utterance in a shard. `duration` may be None until probed."""

    clip_id: str
    path: str  # final audio path (relative to the manifest)
    duration: float | None
    transcript: str
    speaker: str


def parse_librispeech_transcript(transcript_text: str) -> dict[str, str]:
    """Parse a *.trans.txt file: '<utterance-id> <text>' lines (LibriSpeech,
    Zeroth-Korean, and any corpus following that convention)."""
    utterances: dict[str, str] = {}
    for line in transcript_text.splitlines():
        line = line.strip()
        if not line:
            continue
        utt_id, _, text = line.partition(" ")
        utterances[utt_id] = text.strip()
    return utterances


def parse_mls_transcripts(transcripts_text: str) -> dict[str, str]:
    """Parse an MLS transcripts.txt: '<recording_id>\\t<text>' lines."""
    utterances: dict[str, str] = {}
    for line in transcripts_text.splitlines():
        line = line.rstrip("\n")
        if not line.strip():
            continue
        utt_id, _, text = line.partition("\t")
        utterances[utt_id.strip()] = text.strip()
    return utterances


def parse_common_voice_tsv(tsv_text: str) -> list[tuple[str, str, str]]:
    """Parse a Common Voice validated.tsv (or train.tsv).

    Returns (clip_path, transcript, speaker_id) triples. The TSV carries no
    duration column; durations are probed from audio later.
    """
    import csv

    rows: list[tuple[str, str, str]] = []
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    for row in reader:
        path = (row.get("path") or "").strip()
        sentence = (row.get("sentence") or "").strip()
        speaker = (row.get("client_id") or "unknown").strip()
        if path and sentence:
            rows.append((path, sentence, speaker))
    return rows


def ordered_candidates(clips: list[Clip], seed: int = 0) -> list[Clip]:
    """Seeded deterministic candidate order: a stable shuffle.

    Clips with known durations keep the pilot's duration pre-filter; clips
    with unknown durations stay in the pool and are filtered after probing.
    """
    known = [c for c in clips if c.duration is not None]
    pool = [c for c in clips if c.duration is None]
    eligible = [c for c in known if MIN_DURATION_SEC <= c.duration <= MAX_DURATION_SEC]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    rng.shuffle(pool)
    # Known-duration clips first (they pass bounds by construction), then
    # unknown-duration candidates for post-probe filtering.
    return eligible + pool


def select_clips(clips: list[Clip], limit: int, seed: int = 0) -> list[Clip]:
    """Deterministic shard selection: duration-bounded, seeded shuffle, stable order.

    The same inputs always yield the same shard, so a kernel rerun reproduces
    the data stream exactly. Clips with unknown durations are probed by the
    caller; this pure function only sees durations it can trust.
    """
    eligible = [
        clip for clip in clips
        if clip.duration is not None and MIN_DURATION_SEC <= clip.duration <= MAX_DURATION_SEC
    ]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    selected = sorted(eligible[:limit], key=lambda clip: clip.clip_id)
    return selected


def probe_duration(audio: bytes, hint: str = "") -> float | None:
    """Duration of an audio byte blob (flac/opus/wav/mp3), or None if unreadable."""
    try:
        import soundfile as sf

        return float(sf.info(io.BytesIO(audio)).duration)
    except Exception:
        pass
    if hint:
        try:
            import mutagen

            media = mutagen.File(io.BytesIO(audio))
            if media and media.info and media.info.length:
                return float(media.info.length)
        except Exception:
            pass
    return None


def write_manifest(clips: list[Clip], manifest_path: Path) -> Path:
    """Write the upstream training schema: one JSON object per line,
    {"path", "duration", "transcript", "speaker"}. Relative paths keep the
    shard relocatable (the kernel copies clips next to the manifest).

    `speaker` is the speaker proxy the corpus indexer derived from the path
    structure: the MLS utterance id's first token, i.e. the book id (MLS is
    speaker-per-book for most books), or the first '-'/'_'-separated token
    of the utterance id for transtxt corpora (LibriSpeech speaker, Zeroth
    reader id). It is an approximation, not a ground-truth speaker label.
    """
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as handle:
        for clip in clips:
            handle.write(json.dumps({
                "path": clip.path,
                "duration": round(clip.duration, 3),
                "transcript": clip.transcript,
                "speaker": clip.speaker,
            }) + "\n")
    return manifest_path


def write_provenance(spec: CorpusSpec, clips: int, seed: int, path: Path) -> Path:
    """Sidecar record so a shard's provenance travels with the manifest."""
    record = {
        "corpus": spec.provenance.get("corpus", spec.corpus_name()),
        "license": spec.license,
        "seed": seed,
        "clips": clips,
        **{k: v for k, v in spec.provenance.items() if k not in ("corpus", "license")},
    }
    Path(path).write_text(json.dumps(record, indent=2) + "\n")
    return Path(path)


# --------------------------------------------------------------------------
# Indexers (extracted trees / mounted directories)
# --------------------------------------------------------------------------

def index_transtxt_tree(root: Path) -> list[Clip]:
    """Walk a tree of *.trans.txt files ('<utt-id> <text>' per line) into Clips.

    Covers LibriSpeech (dev-clean/<spk>/<chap>/) and Zeroth-Korean
    (<part>/<script_id>/<reader>/ with '<reader>_<script_id>.trans.txt').
    Speaker is the first '-'- or '_'-separated token of the utterance id.
    """
    clips: list[Clip] = []
    for trans_file in sorted(Path(root).rglob("*.trans.txt")):
        utterances = parse_librispeech_transcript(trans_file.read_text())
        audio_dir = trans_file.parent
        for utt_id, transcript in utterances.items():
            audio = None
            for ext in (".flac", ".opus", ".wav", ".mp3"):
                candidate = audio_dir / f"{utt_id}{ext}"
                if candidate.exists():
                    audio = candidate
                    break
            if audio is None:
                continue
            speaker = utt_id.replace("-", "_").split("_")[0]
            clips.append(Clip(
                clip_id=utt_id,
                path=str(audio.relative_to(root)),
                duration=None,
                transcript=transcript,
                speaker=speaker,
            ))
    return clips


def index_librispeech_extract(root: Path) -> list[Clip]:
    """Back-compat wrapper: LibriSpeech tree with durations probed via soundfile.

    Layout: <root>/LibriSpeech/dev-clean/<speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac
    with per-chapter <speaker>-<chapter>.trans.txt.
    """
    import soundfile as sf

    clips: list[Clip] = []
    for trans_file in sorted(Path(root).rglob("*.trans.txt")):
        utterances = parse_librispeech_transcript(trans_file.read_text())
        for utt_id, transcript in utterances.items():
            audio = trans_file.parent / f"{utt_id}.flac"
            if not audio.exists():
                continue
            info = sf.info(str(audio))
            clips.append(Clip(
                clip_id=utt_id,
                path=str(audio.relative_to(root)),
                duration=info.duration,
                transcript=transcript,
                speaker=utt_id.split("-")[0],
            ))
    return clips


def index_mls_extract(root: Path) -> list[Clip]:
    """Walk an extracted MLS tree into Clips (durations probed from audio).

    Layout (lhotse recipe + MLS README): <root>/mls_<name>/data/<split>/
    audio/<spk>/<book>/<recording_id>.flac (or .opus in the opus tarballs)
    with <split>/transcripts.txt lines '<recording_id>\\t<text>'.
    """
    import soundfile as sf

    clips: list[Clip] = []
    root = Path(root)
    for transcripts in sorted(root.rglob("transcripts.txt")):
        split_dir = transcripts.parent
        audio_by_stem: dict[str, Path] = {}
        for ext in (".flac", ".opus"):
            for audio in split_dir.rglob(f"*{ext}"):
                audio_by_stem[audio.stem] = audio
        for utt_id, transcript in parse_mls_transcripts(transcripts.read_text()).items():
            audio = audio_by_stem.get(utt_id)
            if audio is None:
                continue
            try:
                duration = float(sf.info(str(audio)).duration)
            except Exception:
                continue
            clips.append(Clip(
                clip_id=utt_id,
                path=str(audio.relative_to(root)),
                duration=duration,
                transcript=transcript,
                speaker=utt_id.split("_")[0],
            ))
    return clips


def index_common_voice_dir(root: Path, tsv_name: str = "validated.tsv") -> list[Clip]:
    """Index a Common Voice extract or mirror directory.

    Layout: <root>/[<...>/]validated.tsv + clips/ directory (path column is
    relative to clips/). Durations are probed from the audio files.
    """
    import soundfile as sf

    root = Path(root)
    tsv_files = sorted(root.rglob(tsv_name))
    if not tsv_files:
        raise FileNotFoundError(f"no {tsv_name} under {root}")
    clips: list[Clip] = []
    for tsv in tsv_files:
        base = tsv.parent
        for rel_path, transcript, speaker in parse_common_voice_tsv(tsv.read_text()):
            audio = base / "clips" / rel_path
            if not audio.exists():
                continue
            try:
                duration = float(sf.info(str(audio)).duration)
            except Exception:
                continue
            clips.append(Clip(
                clip_id=Path(rel_path).stem,
                path=str(audio.relative_to(root)),
                duration=duration,
                transcript=transcript,
                speaker=speaker,
            ))
    return clips


def index_extract(spec: CorpusSpec, root: Path) -> list[Clip]:
    """Dispatch to the spec's indexer on an extracted/mounted tree."""
    if spec.indexer == "transtxt":
        if spec.key == "librispeech":
            return index_librispeech_extract(root)
        return index_transtxt_tree(root)
    if spec.indexer == "mls":
        return index_mls_extract(root)
    if spec.indexer == "common_voice":
        return index_common_voice_dir(root)
    raise ValueError(f"no indexer for {spec.indexer!r}")


# --------------------------------------------------------------------------
# Tar streaming (kernel-side, disk-bounded)
# --------------------------------------------------------------------------

def _looks_like_transcript_member(name: str, indexer: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    if indexer == "mls":
        return base == "transcripts.txt"
    if indexer == "common_voice":
        return base in ("validated.tsv", "train.tsv")
    return base.endswith(".trans.txt")


def _looks_like_audio_member(name: str) -> bool:
    return name.lower().endswith((".flac", ".opus", ".wav", ".mp3"))


def index_tar_stream(tar: tarfile.TarFile, spec: CorpusSpec) -> list[Clip]:
    """First streaming pass: index transcript members, map audio member names.

    Only small transcript members are read; audio members are recorded by name
    so the second pass can extract just the selected ones.
    """
    clips: list[Clip] = []
    audio_names: set[str] = set()
    for member in tar:
        if not member.isfile():
            continue
        name = member.name
        if _looks_like_audio_member(name):
            audio_names.add(name)
            continue
        if not _looks_like_transcript_member(name, spec.indexer):
            continue
        payload = tar.extractfile(member).read().decode("utf-8", "replace")
        if spec.indexer == "mls":
            for utt_id, transcript in parse_mls_transcripts(payload).items():
                clips.append(Clip(utt_id, f"{utt_id}", None, transcript, utt_id.split("_")[0]))
        elif spec.indexer == "common_voice":
            base = name.rsplit("/", 1)[-1]
            for rel_path, transcript, speaker in parse_common_voice_tsv(payload):
                clips.append(Clip(Path(rel_path).stem, f"clips/{rel_path}", None,
                                  transcript, speaker))
        else:  # transtxt
            for utt_id, transcript in parse_librispeech_transcript(payload).items():
                speaker = utt_id.replace("-", "_").split("_")[0]
                clips.append(Clip(utt_id, f"{utt_id}", None, transcript, speaker))
    # Resolve transcript rows against audio members present in the tar.
    by_stem = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: n for n in audio_names}
    resolved: list[Clip] = []
    for clip in clips:
        member = by_stem.get(clip.clip_id)
        if member is not None:
            resolved.append(Clip(clip.clip_id, member, clip.duration,
                                 clip.transcript, clip.speaker))
    return resolved


def build_shard_streaming(spec: CorpusSpec, workdir: Path, limit: int = DEFAULT_CLIP_COUNT,
                          seed: int = 0, url: str | None = None,
                          on_progress=None) -> dict:
    """Kernel-side two-pass streaming build for tar.gz corpora.

    Downloads (with resume) once, then: pass 1 indexes transcripts, pass 2
    walks candidates in seeded order, probes durations from member bytes, and
    extracts only selected clips. Disk use stays ~ archive size + shard size.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    archive = workdir / "corpus.tar.gz"
    source = url or spec.url
    if source and not archive.exists():
        _download_with_resume(source, archive, on_progress)
    if not archive.exists():
        raise FileNotFoundError(
            f"no archive at {archive}; pass url or place the tarball there"
        )

    clips_dir = workdir / "clips"
    clips_dir.mkdir(exist_ok=True)

    with tarfile.open(archive, "r:gz") as tar:
        candidates = index_tar_stream(tar, spec)
    if on_progress:
        on_progress(f"indexed {len(candidates)} transcript-audio pairs")

    order = ordered_candidates(candidates, seed)
    selected: list[Clip] = []
    wanted = {c.path for c in order[: limit * POOL_MULTIPLIER]}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            audio = tar.extractfile(member).read()
            duration = probe_duration(audio, member.name)
            if duration is None or not (MIN_DURATION_SEC <= duration <= MAX_DURATION_SEC):
                continue
            target = clips_dir / f"{len(selected):05d}_{Path(member.name).name}"
            target.write_bytes(audio)
            selected.append(Clip(
                clip_id=member.name.rsplit("/", 1)[-1].rsplit(".", 1)[0],
                path=f"clips/{target.name}",
                duration=duration,
                transcript=next(c.transcript for c in order if c.path == member.name),
                speaker=next(c.speaker for c in order if c.path == member.name),
            ))
            if on_progress and len(selected) % 50 == 0:
                on_progress(f"selected {len(selected)}/{limit}")
            if len(selected) >= limit:
                break
    if len(selected) < limit:
        raise RuntimeError(
            f"only {len(selected)} clips passed selection; pool too small "
            f"(candidates={len(candidates)}, limit={limit})"
        )

    selected = sorted(selected, key=lambda clip: clip.clip_id)
    manifest = write_manifest(selected, workdir / "shard_manifest.jsonl")
    write_provenance(spec, len(selected), seed, workdir / "shard_manifest.provenance.json")
    return {"manifest": str(manifest), "clips": len(selected), "spec": spec.corpus_name()}


def _download_with_resume(url: str, target: Path, on_progress=None, chunk: int = 1 << 20) -> None:
    target = Path(target)
    have = target.stat().st_size if target.exists() else 0
    request = urllib.request.Request(url)
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request) as response, open(target, "ab" if have else "wb") as out:
        while True:
            data = response.read(chunk)
            if not data:
                break
            out.write(data)
    if on_progress:
        on_progress(f"downloaded {target.stat().st_size / 1e9:.2f} GB")


# --------------------------------------------------------------------------
# Extract-based build (small corpora / local tests) and CLI
# --------------------------------------------------------------------------

def download_and_extract(url: str, workdir: Path) -> Path:
    """Kernel-side: stream-download the tarball and extract it. ~400 MB disk."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    archive = workdir / "dev-clean.tar.gz"
    if not archive.exists():
        _download_with_resume(url, archive)
    extract_root = workdir / "extracted"
    if not extract_root.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extract_root, filter="data")
    return extract_root


def build_shard_from_extract(spec: CorpusSpec, extract_root: Path, workdir: Path,
                             limit: int = DEFAULT_CLIP_COUNT, seed: int = 0) -> dict:
    """Select + copy + manifest from an already-extracted or mounted tree."""
    clips = index_extract(spec, extract_root)
    selected = select_clips(clips, limit, seed)
    clips_dir = Path(workdir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    relocated: list[Clip] = []
    for clip in selected:
        source = extract_root / clip.path
        target = clips_dir / Path(clip.path).name
        if not target.exists():
            target.write_bytes(source.read_bytes())
        relocated.append(Clip(
            clip_id=clip.clip_id,
            path=f"clips/{target.name}",
            duration=clip.duration,
            transcript=clip.transcript,
            speaker=clip.speaker,
        ))
    manifest = write_manifest(relocated, Path(workdir) / "shard_manifest.jsonl")
    write_provenance(spec, len(relocated), seed, Path(workdir) / "shard_manifest.provenance.json")
    return {
        "manifest": str(manifest),
        "clips": len(relocated),
        "provenance": dict(spec.provenance),
    }


def build_shard(workdir: Path, limit: int = DEFAULT_CLIP_COUNT,
                seed: int = 0, url: str = LIBRISPEECH_DEV_CLEAN_URL,
                corpus: str = "librispeech", lang: str = "en") -> dict:
    """Kernel-side end-to-end for the pilot shape: download, extract, select,
    copy clips, manifest. Defaults reproduce the original LibriSpeech pilot."""
    spec = get_spec(corpus, lang)
    extract_root = download_and_extract(url, workdir)
    if spec.indexer == "transtxt" and corpus == "librispeech":
        clips = index_librispeech_extract(extract_root)
        selected = select_clips(clips, limit, seed)
        clips_dir = Path(workdir) / "clips"
        clips_dir.mkdir(exist_ok=True)
        relocated: list[Clip] = []
        for clip in selected:
            source = extract_root / clip.path
            target = clips_dir / Path(clip.path).name
            if not target.exists():
                target.write_bytes(source.read_bytes())
            relocated.append(Clip(
                clip_id=clip.clip_id,
                path=f"clips/{target.name}",
                duration=clip.duration,
                transcript=clip.transcript,
                speaker=clip.speaker,
            ))
        manifest = write_manifest(relocated, Path(workdir) / "shard_manifest.jsonl")
        write_provenance(spec, len(relocated), seed, Path(workdir) / "shard_manifest.provenance.json")
        return {
            "manifest": str(manifest),
            "clips": len(relocated),
            "provenance": dict(LIBRISPEECH_PROVENANCE),
        }
    return build_shard_from_extract(spec, extract_root, workdir, limit, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="librispeech", choices=sorted({k for k, _ in CORPORA}))
    parser.add_argument("--lang", default="en")
    parser.add_argument("--limit", type=int, default=DEFAULT_CLIP_COUNT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workdir", type=Path, default=Path("shard_work"))
    parser.add_argument("--url", default=None, help="override the registry url")
    parser.add_argument("--source-dir", type=Path, default=None,
                        help="mounted/extracted corpus dir (skips download; implies extract-based build)")
    args = parser.parse_args()

    spec = get_spec(args.corpus, args.lang)
    if args.source_dir is not None:
        result = build_shard_from_extract(spec, args.source_dir, args.workdir, args.limit, args.seed)
    elif spec.indexer == "common_voice" and not (args.url or spec.url):
        raise SystemExit(
            f"{spec.corpus_name()} has no anonymous url; pass --source-dir with a "
            "mounted mirror or an uploaded extract (see docs/research/2026-12-22-multilingual-data-plan.md)"
        )
    else:
        result = build_shard_streaming(spec, args.workdir, args.limit, args.seed, args.url)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
