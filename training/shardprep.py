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

Corpora too large for the kernel disk get a second kernel-side path:
`build_shard_reservoir` streams the corpus straight from the HTTP response
and samples the shard while it passes (reservoir sampling), so the archive
never lands on disk (docs/research/2026-12-22-shard-reservoir-de.md).
"""

from __future__ import annotations

import argparse
import io
import math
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

# How the candidate pool is chosen for a streaming build.
#
# "legacy" probes `limit * POOL_MULTIPLIER` CANDIDATES and stops. The
# multiplier reads like a margin but it is a margin on candidates, not on
# usable clips: measured on the MLS corpora, only about 19% of the candidates
# pass the [1 s, 12 s] window (every MLS segment is 10-20 s by construction,
# so the window admits the 10-12 s tail only). At the 8000-clip scale the
# legacy pool holds 64000 candidates, that is about 12200 valid clips, a 1.5x
# margin on the target instead of the 8x the constant promises.
#
# "fraction" probes candidates until `limit * POOL_MULTIPLIER` VALID clips are
# in hand, or until the corpus stream is exhausted, whichever comes first. The
# exhausted case is the normal case for MLS (French has about 46000 valid
# clips in total, an 8x target of 64000 is unreachable), so the build proceeds
# with what the corpus actually has and marks the shortfall in the provenance
# instead of failing or looping.
POOL_MODE_LEGACY = "legacy"
POOL_MODE_FRACTION = "fraction"
POOL_MODE_AUTO = "auto"

# The fraction-aware pool is a scale-up feature. It changes which candidates
# are probed, so the 320-clip proof path keeps the legacy pool: the proof
# shards already harvested (es, fr, de, ko) must reproduce byte for byte.
FRACTION_AWARE_MIN_LIMIT = 1000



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


def select_clips(clips: list[Clip], limit: int, seed: int = 0, *,
                 balance_fraction: float | None = None, indexer: str = "") -> list[Clip]:
    """Deterministic shard selection: duration-bounded, seeded shuffle, stable order.

    The same inputs always yield the same shard, so a kernel rerun reproduces
    the data stream exactly. Clips with unknown durations are probed by the
    caller; this pure function only sees durations it can trust.

    With `balance_fraction` set, no balance group may take more than that
    share of the shard (see `select_balanced`); the cap only reorders within
    the duration-eligible set, it never lets an ineligible clip in.
    """
    eligible = [
        clip for clip in clips
        if clip.duration is not None and MIN_DURATION_SEC <= clip.duration <= MAX_DURATION_SEC
    ]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    if balance_fraction is None or balance_fraction <= 0:
        return sorted(eligible[:limit], key=lambda clip: clip.clip_id)
    cap = balance_cap(limit, balance_fraction)
    groups_fn = lambda clip: balance_groups(clip.clip_id, clip.speaker, indexer)
    selected, _, _ = select_balanced(eligible, limit, groups_fn, cap)
    return sorted(selected, key=lambda clip: clip.clip_id)


# --------------------------------------------------------------------------
# Speaker balancing
# --------------------------------------------------------------------------
#
# A shard dominated by one voice teaches one voice. MLS is a many-speaker
# corpus, but its speakers are not equally represented: the shipped Spanish
# shard put 115 of 320 clips (36%) on speaker 10246 and the shipped German
# reservoir shard put 98 of 320 (31%) on speaker 2422 (measured on the
# manifests in ops/kaggle/shard_kernel/out-es-v2 and out-de, 2026-12-22).
#
# The fix is a cap: no balance group may take more than a configurable
# fraction of the shard, 10% by default (32 clips of a 320-clip shard). The
# cap is applied on top of the duration filter, never instead of it, so the
# duration sweet spot of the existing selection (the [1 s, 12 s] eligibility
# band) is preserved: balancing only reorders within the eligible set.
#
# MLS semantics (verified 2026-12-22 against the real corpus bytes and the
# real `metainfo.txt`, whose columns are SPEAKER | GENDER | PARTITION |
# MINUTES | BOOK ID | TITLE | CHAPTER): an MLS utterance id is
# `<speaker>_<book>_<segment>` and the audio path is
# `audio/<speaker>/<book>/<utterance>.<ext>`. Speaker and book are *not* the
# same thing - the German corpus has 236 speakers and 310 books, and 85 of
# those books are read by more than one speaker - so the shard is capped on
# both axes: the speaker (voice identity, what the manifest records) and the
# book (the shared text source, the axis the original brief called
# "speaker"). Other corpora are capped on the speaker axis only.

# Share of a shard one balance group may take, unless a corpus or a caller
# says otherwise. 10% of a 320-clip shard is 32 clips.
DEFAULT_SPEAKER_CAP_FRACTION = 0.10


def balance_cap(limit: int, fraction: float) -> int:
    """How many clips one balance group may contribute to a `limit`-clip shard.

    `fraction` is the share of the shard the group may take. The result is
    floored (never rounded up) and at least one clip, so a shard of 10 clips
    with a 10% cap still admits one clip per group.
    """
    if limit <= 0:
        return 0
    if fraction is None or fraction <= 0:
        return limit
    return max(1, math.floor(limit * fraction + 1e-9))


def balance_groups(clip_id: str, speaker: str, indexer: str = "") -> tuple[str, ...]:
    """The balance groups a clip counts against.

    Every clip counts against its speaker. MLS clips also count against their
    book, because a book is a text source shared by one or more readers: a
    shard that takes 40 clips out of one book is stylistically narrower than
    its clip count suggests.
    """
    groups = [f"spk:{speaker}"]
    if indexer == "mls":
        parts = clip_id.split("_")
        if len(parts) >= 2 and parts[1]:
            groups.append(f"book:{parts[1]}")
    return tuple(groups)


def select_balanced(candidates: list, limit: int, groups_fn, cap: int) -> tuple[list, dict[str, int], bool]:
    """Greedy balanced selection over `candidates`, in their given order.

    A candidate is taken while every one of its groups is still under `cap`.
    When the groups run out - too few speakers, or too few books, to fill the
    shard without breaking the cap - the remaining candidates are taken
    anyway, in order, and the shard is filled. That fallback is deliberate
    and reported through the returned flag: a short shard is worse than a
    shard that breaks its own cap.

    Returns the selected candidates, the per-group counts and whether the cap
    had to be relaxed to fill the shard.
    """
    selected: list = []
    counts: dict[str, int] = {}
    deferred: list = []

    def take(clip) -> None:
        selected.append(clip)
        for group in groups_fn(clip):
            counts[group] = counts.get(group, 0) + 1

    for clip in candidates:
        if len(selected) >= limit:
            break
        groups = groups_fn(clip)
        if all(counts.get(group, 0) < cap for group in groups):
            take(clip)
        else:
            deferred.append(clip)

    # Fallback: the corpus does not have enough groups to fill the shard
    # under the cap. Take what was held back rather than ship a short shard.
    relaxed = False
    for clip in deferred:
        if len(selected) >= limit:
            break
        relaxed = True
        take(clip)
    return selected, counts, relaxed


def default_balance_fraction(spec: CorpusSpec) -> float | None:
    """The cap fraction a corpus uses when the caller does not pick one.

    MLS shards are balanced by default. Other corpora keep the historical
    selection: the LibriSpeech pilot shard must stay reproducible from the
    same bytes and seed (docs/research/2026-12-22-shard-reservoir-de.md).
    """
    if spec.indexer == "mls":
        return DEFAULT_SPEAKER_CAP_FRACTION
    return None


def resolve_balance_fraction(spec: CorpusSpec, fraction: float | None) -> float | None:
    """Resolve the effective cap fraction.

    `None` means "use the corpus default"; a fraction of zero or less
    disables balancing altogether.
    """
    if fraction is None:
        return default_balance_fraction(spec)
    if fraction <= 0:
        return None
    return fraction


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
    structure: the first '-'/'_'-separated token of the utterance id (the
    MLS speaker, the LibriSpeech speaker, the Zeroth reader id). MLS also
    puts the book id in the utterance id, but it stays out of the manifest;
    the book is a balance-group axis, not a speaker. See the speaker
    balancing section below for the semantics.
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


def write_provenance(spec: CorpusSpec, clips: int, seed: int, path: Path,
                     extra: dict | None = None) -> Path:
    """Sidecar record so a shard's provenance travels with the manifest.

    `extra` carries builder-specific statistics (the reservoir builder records
    its candidate/selection counts here); the base schema is unchanged.
    """
    record = {
        "corpus": spec.provenance.get("corpus", spec.corpus_name()),
        "license": spec.license,
        "seed": seed,
        "clips": clips,
        **{k: v for k, v in spec.provenance.items() if k not in ("corpus", "license")},
    }
    if extra:
        record.update(extra)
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


def resolve_pool_mode(spec: CorpusSpec, limit: int,
                      pool_mode: str = POOL_MODE_AUTO) -> str:
    """Which candidate-pool semantics a streaming build uses.

    "auto" picks the fraction-aware pool for scale-up builds (a shard of at
    least FRACTION_AWARE_MIN_LIMIT clips) and the legacy pool below that, so
    the 320-clip proof path keeps probing exactly the candidates it probed
    when the proof shards were harvested.
    """
    if pool_mode == POOL_MODE_AUTO:
        return (POOL_MODE_FRACTION if limit >= FRACTION_AWARE_MIN_LIMIT
                else POOL_MODE_LEGACY)
    if pool_mode in (POOL_MODE_LEGACY, POOL_MODE_FRACTION):
        return pool_mode
    raise ValueError(
        f"unknown pool mode {pool_mode!r}; known: {POOL_MODE_AUTO}, "
        f"{POOL_MODE_LEGACY}, {POOL_MODE_FRACTION}"
    )


def build_shard_streaming(spec: CorpusSpec, workdir: Path, limit: int = DEFAULT_CLIP_COUNT,
                          seed: int = 0, url: str | None = None,
                          on_progress=None, balance_fraction: float | None = None,
                          pool_mode: str = POOL_MODE_AUTO) -> dict:
    """Kernel-side streaming build for tar.gz corpora.

    Downloads (with resume) once, then indexes the transcripts and walks the
    archive to probe durations and extract the selected clips. Disk use stays
    ~ archive size + shard size.

    With balancing on (the default for MLS) the build takes one more archive
    walk: the candidate pool is probed first (durations only, no audio kept),
    the balanced selection is made in the seeded candidate order, and only
    then are the selected members extracted. The reason is the archive order:
    MLS writes its members book by book, so accepting members as they come
    would fill the shard with the first books of the archive. Selecting in
    the seeded order keeps the shard spread over the corpus.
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
    mode = resolve_pool_mode(spec, limit, pool_mode)
    if mode == POOL_MODE_FRACTION:
        # The whole corpus is the candidate pool: the fraction-aware probe
        # stops when enough VALID clips are in hand, so the pool has to be
        # able to grow to the whole corpus when the target is unreachable.
        pool = order
    else:
        pool = order[: limit * POOL_MULTIPLIER]
    fraction = resolve_balance_fraction(spec, balance_fraction)

    if fraction is None:
        selected, extra = _streaming_extract_unbalanced(
            archive, pool, clips_dir, limit, on_progress)
    else:
        selected, extra = _streaming_extract_balanced(
            archive, pool, clips_dir, limit, spec, fraction, on_progress,
            pool_mode=mode, valid_target=limit * POOL_MULTIPLIER)

    if len(selected) < limit:
        raise RuntimeError(
            f"only {len(selected)} clips passed selection; pool too small "
            f"(candidates={len(candidates)}, limit={limit})"
        )

    selected = sorted(selected, key=lambda clip: clip.clip_id)
    manifest = write_manifest(selected, workdir / "shard_manifest.jsonl")
    write_provenance(spec, len(selected), seed, workdir / "shard_manifest.provenance.json",
                     extra=extra)
    return {"manifest": str(manifest), "clips": len(selected), "spec": spec.corpus_name()}


def _streaming_extract_unbalanced(archive: Path, pool: list[Clip], clips_dir: Path,
                                  limit: int, on_progress=None) -> tuple[list[Clip], dict]:
    """Historical streaming selection: take members as the archive offers them.

    Kept for corpora without balancing (the LibriSpeech pilot shape): the
    first `limit` members of the candidate pool that pass the duration bounds
    win, in archive order.
    """
    by_path = {clip.path: clip for clip in pool}
    selected: list[Clip] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            clip = by_path.get(member.name)
            if clip is None:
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
                transcript=clip.transcript,
                speaker=clip.speaker,
            ))
            if on_progress and len(selected) % 50 == 0:
                on_progress(f"selected {len(selected)}/{limit}")
            if len(selected) >= limit:
                break
    return selected, {"builder": "streaming", "balanced": False}


def _streaming_extract_balanced(archive: Path, pool: list[Clip], clips_dir: Path,
                                 limit: int, spec: CorpusSpec, fraction: float,
                                 on_progress=None,
                                 pool_mode: str = POOL_MODE_LEGACY,
                                 valid_target: int | None = None) -> tuple[list[Clip], dict]:
    """Balanced streaming selection: probe the pool, balance, then extract.

    The pool is probed for durations only (no audio is kept), the balanced
    selection runs over the seeded candidate order, and a final archive walk
    extracts exactly the selected members.

    Two pool semantics live here. The legacy one probes the pool it is given
    and stops. The fraction-aware one probes candidates until `valid_target`
    VALID clips are in hand or the archive ends, whichever comes first, and
    reports which of the two happened.
    """
    by_path = {clip.path: clip for clip in pool}
    durations: dict[str, float] = {}
    probed = 0
    target = limit * POOL_MULTIPLIER if valid_target is None else valid_target
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in by_path:
                continue
            audio = tar.extractfile(member).read()
            duration = probe_duration(audio, member.name)
            probed += 1
            if duration is None or not (MIN_DURATION_SEC <= duration <= MAX_DURATION_SEC):
                continue
            durations[member.name] = duration
            if pool_mode == POOL_MODE_FRACTION and len(durations) >= target:
                # The target is in hand: probing more candidates cannot buy
                # the selector more room than the cap allows it to use.
                break
    if on_progress:
        on_progress(f"probed {len(durations)} of {len(pool)} pool candidates")

    eligible = [clip for clip in pool if clip.path in durations]
    cap = balance_cap(limit, fraction)
    groups_fn = lambda clip: balance_groups(clip.clip_id, clip.speaker, spec.indexer)
    chosen, counts, relaxed = select_balanced(eligible, limit, groups_fn, cap)

    selected: list[Clip] = []
    wanted = {clip.path for clip in chosen}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            clip = by_path[member.name]
            audio = tar.extractfile(member).read()
            target_path = clips_dir / f"{len(selected):05d}_{Path(member.name).name}"
            target_path.write_bytes(audio)
            selected.append(Clip(
                clip_id=member.name.rsplit("/", 1)[-1].rsplit(".", 1)[0],
                path=f"clips/{target_path.name}",
                duration=durations[member.name],
                transcript=clip.transcript,
                speaker=clip.speaker,
            ))
            if on_progress and len(selected) % 50 == 0:
                on_progress(f"selected {len(selected)}/{limit}")
    speaker_counts = {g: n for g, n in counts.items() if g.startswith("spk:")}
    book_counts = {g: n for g, n in counts.items() if g.startswith("book:")}
    extra = {
        "builder": "streaming",
        "balanced": True,
        "balance_fraction": fraction,
        "balance_cap": cap,
        "balance_groups": len(counts),
        "max_speaker_clips": max(speaker_counts.values(), default=0),
        "max_book_clips": max(book_counts.values(), default=0),
        "balance_cap_relaxed": relaxed,
        "pool_candidates": len(pool),
        "probed_candidates": len(durations),
    }
    if pool_mode == POOL_MODE_FRACTION:
        # The two termination conditions, reported side by side: the pool was
        # large enough (`pool_satisfied`) or the corpus ran out
        # (`pool_exhausted`). A shortfall is the loud case: the corpus cannot
        # supply the 8x valid margin the pool mode asks for, so the shard was
        # built from everything the corpus has.
        satisfied = len(durations) >= target
        exhausted = not satisfied and probed >= len(pool)
        extra.update({
            "pool_mode": POOL_MODE_FRACTION,
            "members_probed": probed,
            "valid_clips_found": len(durations),
            "valid_target": target,
            "pool_satisfied": satisfied,
            "pool_exhausted": exhausted,
            "pool_shortfall": not satisfied,
        })
        if not satisfied:
            message = (
                f"valid pool exhausted: {len(durations)} valid clips in the "
                f"whole corpus, target {target}; the shard is built from "
                f"everything the corpus offers"
            )
            if on_progress:
                on_progress(f"WARNING: {message}")
            extra["pool_warning"] = message
    return selected, extra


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
# Reservoir build (single pass, zero corpus disk)
# --------------------------------------------------------------------------
#
# Why this exists: the Kaggle CPU kernel disk is 21.0 GB total
# (docs/research/2026-12-22-kaggle-plumbing.md, measured) and the MLS German
# opus tarball is ~29 GB (docs/research/2026-12-22-multilingual-data-plan.md).
# `build_shard_streaming` materialises the archive on disk before it can
# process it, so the German shard build cannot run on that venue: it fails on
# the download step every time (observed twice). MLS es (14 GB) and fr (16 GB)
# fit, which is why they succeeded.
#
# The fix is to never materialise the corpus. `build_shard_reservoir` streams
# the tarball straight from the HTTP response, probes every audio member it
# meets, and keeps a uniform random sample of `limit` clips (standard
# reservoir sampling, algorithm R) in memory. Peak memory is
# ~limit * clip size plus the transcript index; disk use is the shard itself.
#
# Two deliberate properties, both documented in the research doc:
#
# 1. No early termination. The builder always reads the corpus to the end.
#    Stopping as soon as `limit` clips are in hand would sample the *start* of
#    the tar order (MLS orders members by split and book), which is a biased
#    subset of the corpus, not a random one. A full pass costs one extra
#    download of the corpus (network, not disk) and buys an unbiased sample.
# 2. The output is deterministic for the same corpus bytes and the same seed,
#    because the tar member order is fixed for a given tarball and the
#    reservoir RNG is consumed in that order. It is NOT comparable with
#    `build_shard_streaming` output: that builder samples a seeded prefix of
#    the candidate pool, this one samples the whole corpus uniformly. German
#    has no pre-existing shard, so nothing is invalidated by the change; the
#    es/fr shards keep using the download builder.

# Approximate corpus tarball sizes in GB (measured/observed 2026-12-22):
# MLS es 14 GB, fr 16 GB, de 29 GB (opus; the flac variants are 50/61/115 GB).
MLS_CORPUS_APPROX_GB = {"es": 14.0, "fr": 16.0, "de": 29.0}

# Above this size the corpus tarball cannot fit the kernel disk, so the
# download-then-process builder cannot run there.
RESERVOIR_THRESHOLD_GB = 18.0

# How much the reservoir over-samples when the shard is speaker-balanced.
# A cap only removes clips, so the reservoir needs more than `limit` clips to
# fill the shard after the cap has been applied. Four times the shard is
# enough for the caps seen in practice (a 10% cap on a 320-clip shard needs
# ten distinct groups) and costs a few times the shard size in memory.
RESERVOIR_OVERSAMPLE = 4


def estimated_corpus_gb(spec: CorpusSpec) -> float | None:
    """Rough tarball size of a corpus in GB, or None when unknown."""
    if spec.key == "mls":
        return MLS_CORPUS_APPROX_GB.get(spec.lang)
    return None


def should_use_reservoir(spec: CorpusSpec,
                         threshold_gb: float = RESERVOIR_THRESHOLD_GB) -> bool:
    """Policy: stream-reservoir when the corpus does not fit the kernel disk.

    Only corpora with a known size are eligible; the German MLS corpus
    (29 GB) is, the Spanish (14 GB) and French (16 GB) ones are not.
    """
    size = estimated_corpus_gb(spec)
    return size is not None and size > threshold_gb


@dataclass
class _ReservoirEntry:
    """One audio member held in memory by the reservoir."""

    clip_id: str
    member_name: str
    audio: bytes
    duration: float


class Reservoir:
    """Standard reservoir sampling (algorithm R) over a stream of items.

    The first `limit` items are kept. The i-th item after that replaces a
    uniformly random resident with probability `limit / i`, so every item of
    a finite stream ends up in the sample with the same probability
    `limit / n`. The RNG is seeded, so the sample is reproducible for the
    same stream order and seed.
    """

    def __init__(self, limit: int, seed: int = 0) -> None:
        if limit <= 0:
            raise ValueError("reservoir limit must be positive")
        self.limit = limit
        self._rng = random.Random(seed)
        self._items: list = []
        self.seen = 0

    def offer(self, item) -> None:
        """Offer one item to the reservoir."""
        self.seen += 1
        if len(self._items) < self.limit:
            self._items.append(item)
            return
        slot = self._rng.randrange(self.seen)
        if slot < self.limit:
            self._items[slot] = item

    @property
    def items(self) -> list:
        """The resident sample (insertion order, not sorted)."""
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


def _open_corpus_stream(source: str):
    """Open a corpus as a sequential gzip-tar stream; never write it to disk.

    `source` is an http(s) URL (the registry case) or a local path (tests,
    mounted archives). HTTP responses are consumed sequentially, so the archive
    is read exactly once, top to bottom.
    """
    if "://" in source:
        request = urllib.request.Request(
            source, headers={"User-Agent": "tiny-tts-shardprep/1"})
        return urllib.request.urlopen(request, timeout=300)
    return open(source, "rb")


def _transcript_rows(payload: str, spec: CorpusSpec) -> list[tuple[str, str, str]]:
    """Transcript rows of one transcript member as (key, text, speaker).

    The key is what an audio member is matched on: the utterance id for the
    MLS and transtxt corpora, the file stem (and the relative path) for Common
    Voice.
    """
    rows: list[tuple[str, str, str]] = []
    if spec.indexer == "mls":
        for utt_id, text in parse_mls_transcripts(payload).items():
            rows.append((utt_id, text, utt_id.split("_")[0]))
    elif spec.indexer == "common_voice":
        for rel_path, text, speaker in parse_common_voice_tsv(payload):
            rows.append((Path(rel_path).stem, text, speaker))
            rows.append((rel_path, text, speaker))
    else:  # transtxt
        for utt_id, text in parse_librispeech_transcript(payload).items():
            rows.append((utt_id, text, utt_id.replace("-", "_").split("_")[0]))
    return rows


def _split_of(name: str) -> str | None:
    """The corpus split a member belongs to ("train", "test", ...), if any.

    MLS lays out `<root>/<split>/audio/<spk>/<book>/<utt>.opus`, so the split
    is the segment in front of `audio/`.
    """
    parts = name.split("/")
    if "audio" in parts:
        index = parts.index("audio")
        if index > 0:
            return parts[index - 1]
    return None


def build_shard_reservoir(spec: CorpusSpec, workdir: Path,
                          limit: int = DEFAULT_CLIP_COUNT, seed: int = 0,
                          url: str | None = None, on_progress=None,
                          splits: list[str] | None = None,
                          balance_fraction: float | None = None) -> dict:
    """Kernel-side single-pass reservoir build for corpora too big to stage.

    The corpus is streamed straight from the URL (or a local path) as a
    gzip-tar sequence; it is never written to disk. Every audio member is
    read, its duration probed, and members outside
    [MIN_DURATION_SEC, MAX_DURATION_SEC] dropped. The survivors feed a
    standard reservoir sample (algorithm R): the first `limit` valid clips are
    kept, and the i-th valid clip beyond that replaces a uniformly random
    resident with probability `limit / i`. The RNG is seeded, so the same
    corpus bytes and seed give the same shard.

    Transcript pairing is order-agnostic: transcript members are collected
    into an in-memory index (text only, a few hundred MB for German) as they
    pass by, and the resident clips are paired with their transcript when the
    pass ends. MLS ships the transcripts next to the audio of each split, in
    whatever order the tarball was written, and a stream cannot be revisited.

    The pass always runs to the end of the corpus: stopping early would
    sample the head of the tar order instead of the corpus. If the stream
    breaks mid-pass the build fails loudly and writes nothing, because a
    partial shard is worse than no shard.

    `splits` optionally restricts the sample to named corpus splits
    ("train"); the default keeps every split, matching the download builder.

    With balancing on (the default for MLS) the reservoir keeps
    `limit * RESERVOIR_OVERSAMPLE` clips instead of `limit`. A cap can only
    drop clips, so a reservoir that holds exactly `limit` clips could not
    fill the shard after the cap: the oversample is the material the cap
    spends. The cost is memory (a few times the shard size) and a small loss
    of uniformity: the shard is a balanced subset of a uniform sample of the
    corpus, not a uniform sample of the corpus.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    source = url or spec.url
    if not source:
        raise ValueError(
            f"{spec.corpus_name()} has no url; pass url= with a local archive"
        )

    fraction = resolve_balance_fraction(spec, balance_fraction)
    capacity = limit if fraction is None else limit * RESERVOIR_OVERSAMPLE
    reservoir = Reservoir(capacity, seed)
    transcripts: dict[str, str] = {}
    speakers: dict[str, str] = {}
    valid_count = 0
    audio_count = 0
    transcript_members = 0

    stream = _open_corpus_stream(source)
    try:
        with stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = member.name
                    if _looks_like_audio_member(name):
                        if splits is not None:
                            split = _split_of(name)
                            if split is not None and split not in splits:
                                continue
                        audio_count += 1
                        audio = tar.extractfile(member).read()
                        duration = probe_duration(audio, name)
                        if duration is None:
                            continue
                        if not (MIN_DURATION_SEC <= duration <= MAX_DURATION_SEC):
                            continue
                        clip_id = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                        reservoir.offer(_ReservoirEntry(clip_id=clip_id, member_name=name,
                                                        audio=audio, duration=duration))
                        valid_count += 1
                        if on_progress and valid_count % 5000 == 0:
                            on_progress(
                                f"{valid_count} valid clips seen "
                                f"({audio_count} audio members)"
                            )
                        continue
                    if not _looks_like_transcript_member(name, spec.indexer):
                        continue
                    payload = tar.extractfile(member).read().decode("utf-8", "replace")
                    transcript_members += 1
                    for key, text, speaker in _transcript_rows(payload, spec):
                        transcripts.setdefault(key, text)
                        speakers.setdefault(key, speaker)
    except Exception as exc:  # noqa: BLE001 - a broken stream must fail loudly
        raise RuntimeError(
            f"corpus stream for {spec.corpus_name()} broke mid-pass ({exc!r}); "
            "no shard was written - rerun rather than ship a partial shard"
        ) from exc

    if on_progress:
        on_progress(
            f"pass complete: {audio_count} audio members, {valid_count} valid, "
            f"{len(transcripts)} transcripts, {transcript_members} transcript members"
        )
    if not transcripts:
        raise RuntimeError(
            f"no transcript member found in the {spec.corpus_name()} stream; "
            "the corpus layout does not match the indexer"
        )

    # Pair the residents with their transcripts. Residents whose transcript
    # never showed up are dropped; if that leaves too few clips the build
    # fails rather than shipping a short shard.
    paired: list[tuple[_ReservoirEntry, str, str]] = []
    for entry in reservoir.items:
        text = transcripts.get(entry.clip_id)
        if text is None:
            continue
        speaker = speakers.get(entry.clip_id) or entry.clip_id.split("_")[0]
        paired.append((entry, text, speaker))
    if len(paired) < limit:
        raise RuntimeError(
            f"only {len(paired)} of {limit} reservoir clips found a transcript "
            f"(residents={len(reservoir)}, valid={valid_count}); the corpus and "
            "its transcripts do not cover the same utterances"
        )

    paired.sort(key=lambda item: item[0].clip_id)
    balance_info: dict = {}
    if fraction is None:
        chosen = paired
    else:
        # The reservoir sample is uniform over the corpus, so its groups are
        # distributed like the corpus's. The cap spends that sample: take the
        # groups in a seeded random order (clip-id order would walk the
        # speakers in id order, which is not a random draw) and keep at most
        # `cap` clips per group.
        rng = random.Random(f"{seed}:balance")
        rng.shuffle(paired)
        cap = balance_cap(limit, fraction)
        groups_fn = lambda item: balance_groups(item[0].clip_id, item[2], spec.indexer)
        chosen, counts, relaxed = select_balanced(paired, limit, groups_fn, cap)
        speaker_counts = {g: n for g, n in counts.items() if g.startswith("spk:")}
        book_counts = {g: n for g, n in counts.items() if g.startswith("book:")}
        balance_info = {
            "balanced": True,
            "balance_fraction": fraction,
            "balance_cap": cap,
            "balance_groups": len(counts),
            "max_speaker_clips": max(speaker_counts.values(), default=0),
            "max_book_clips": max(book_counts.values(), default=0),
            "balance_cap_relaxed": relaxed,
            "reservoir_capacity": capacity,
        }

    clips_dir = workdir / "clips"
    clips_dir.mkdir(exist_ok=True)
    selected: list[Clip] = []
    chosen = sorted(chosen, key=lambda item: item[0].clip_id)
    for index, (entry, text, speaker) in enumerate(chosen):
        target = clips_dir / f"{index:05d}_{Path(entry.member_name).name}"
        target.write_bytes(entry.audio)
        selected.append(Clip(
            clip_id=entry.clip_id,
            path=f"clips/{target.name}",
            duration=entry.duration,
            transcript=text,
            speaker=speaker,
        ))

    manifest = write_manifest(selected, workdir / "shard_manifest.jsonl")
    write_provenance(
        spec, len(selected), seed, workdir / "shard_manifest.provenance.json",
        extra={
            "builder": "reservoir",
            "selection_count": len(selected),
            "valid_count": valid_count,
            "requested_count": limit,
            "audio_members": audio_count,
            "transcript_members": transcript_members,
            "stream_url": source,
            **balance_info,
        },
    )
    return {
        "manifest": str(manifest),
        "clips": len(selected),
        "spec": spec.corpus_name(),
        "builder": "reservoir",
        "valid_count": valid_count,
        "selection_count": len(selected),
    }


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
                             limit: int = DEFAULT_CLIP_COUNT, seed: int = 0,
                             balance_fraction: float | None = None) -> dict:
    """Select + copy + manifest from an already-extracted or mounted tree."""
    clips = index_extract(spec, extract_root)
    fraction = resolve_balance_fraction(spec, balance_fraction)
    selected = select_clips(clips, limit, seed,
                             balance_fraction=fraction, indexer=spec.indexer)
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
    extra = {"builder": "extract", "balanced": fraction is not None}
    if fraction is not None:
        extra["balance_fraction"] = fraction
        extra["balance_cap"] = balance_cap(limit, fraction)
    write_provenance(spec, len(relocated), seed, Path(workdir) / "shard_manifest.provenance.json",
                     extra=extra)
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
    parser.add_argument("--builder", default="auto",
                        choices=("auto", "streaming", "reservoir"),
                        help="auto: reservoir when the corpus does not fit the kernel disk")
    parser.add_argument("--speaker-cap-fraction", type=float, default=None,
                        help="max share of the shard one speaker/book may take "
                             "(default: 0.10 for MLS, off for other corpora; "
                             "0 disables balancing)")
    args = parser.parse_args()

    spec = get_spec(args.corpus, args.lang)
    if args.source_dir is not None:
        result = build_shard_from_extract(spec, args.source_dir, args.workdir, args.limit,
                                          args.seed, args.speaker_cap_fraction)
    elif spec.indexer == "common_voice" and not (args.url or spec.url):
        raise SystemExit(
            f"{spec.corpus_name()} has no anonymous url; pass --source-dir with a "
            "mounted mirror or an uploaded extract (see docs/research/2026-12-22-multilingual-data-plan.md)"
        )
    else:
        builder = args.builder
        if builder == "auto":
            builder = "reservoir" if should_use_reservoir(spec) else "streaming"
        if builder == "reservoir":
            result = build_shard_reservoir(spec, args.workdir, args.limit, args.seed,
                                            args.url,
                                            balance_fraction=args.speaker_cap_fraction)
        else:
            result = build_shard_streaming(spec, args.workdir, args.limit, args.seed, args.url,
                                           balance_fraction=args.speaker_cap_fraction)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
