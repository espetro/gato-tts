# Reservoir-sampling shard build: unblocking the German MLS shard

Date: 2026-12-22. Measured, not desk research. The German shard build
(`tiny-tts-shard-build-de`) failed twice on the Kaggle CPU kernel because the
corpus does not fit the kernel disk. This note records the root cause, the
builder that replaces the download-then-process path for corpora that do not
fit, the layout facts verified against real corpus bytes, and the evidence.

## The wall

The Kaggle CPU kernel disk is 21.0 GB total, 20.9 GB free
(docs/research/2026-12-22-kaggle-plumbing.md, measured on the plumbing probe
kernel). The MLS German opus tarball is ~29 GB
(docs/research/2026-12-22-multilingual-data-plan.md). `build_shard_streaming`
downloads the whole archive to `workdir/corpus.tar.gz` before it can index
it, so the German build cannot reach the point where it selects a single
clip: it fails on the download step every time. The same builder succeeds for
Spanish (14 GB) and French (16 GB) because those archives do fit, which is
why the failure looked German-specific while being a disk fact. Zeroth-Korean
is unaffected (its tarball is much smaller).

The fix is not a smaller download. It is a builder that never materialises the
corpus.

## The builder

`training/shardprep.build_shard_reservoir(spec, workdir, limit, seed, on_progress)`
streams the corpus straight from the HTTP response and samples the shard
while it passes:

1. `urllib.request.urlopen` on the corpus URL, then
   `tarfile.open(fileobj=response, mode="r|gz")`. The archive is read once,
   top to bottom, and never written to disk.
2. Every audio member is read into memory, its duration probed with the
   existing `probe_duration` (soundfile, with mutagen as fallback), and
   dropped when it falls outside `[MIN_DURATION_SEC, MAX_DURATION_SEC]`.
3. The survivors feed a standard reservoir sample (algorithm R): the first
   `limit` valid clips are kept, and the i-th valid clip beyond that replaces
   a uniformly random resident with probability `limit / i`. The RNG is
   seeded with the kernel seed, so the same corpus bytes and the same seed
   give the same shard.
4. After the pass the resident clips are written to `workdir/clips/` and the
   manifest and provenance sidecar are written with the same schema and the
   same code path as the download builder, so downstream does not change. The
   provenance sidecar gains the reservoir statistics (`builder`,
   `selection_count`, `valid_count`, `requested_count`, `audio_members`,
   `transcript_members`, `stream_url`).

Peak memory is about `limit * clip size` plus the transcript index, not the
corpus: for the German shard that is roughly 320 opus members (tens of MB)
plus the transcripts of the corpus held as text.

### Why there is no early termination

The pass always runs to the end of the corpus. Stopping as soon as `limit`
clips are in hand would sample the *head* of the tar order, and MLS orders
members by split and book, so that head is a biased subset of the corpus
rather than a random one. The full pass costs one extra read of the corpus
(network, not disk) and buys an unbiased sample. The download builder makes
the opposite trade: it samples a seeded prefix of the candidate pool
(`limit * POOL_MULTIPLIER` candidates) and stops, which is why the Spanish
shard it produced has durations in a narrow band near the upper bound.

A stream that breaks mid-pass fails the build loudly and writes nothing: the
resident clips are held in memory until the pass completes, and only then are
they written out. A partial shard is worse than no shard, because a short
manifest looks like a completed one to everything downstream.

### Determinism

The reservoir output depends on the tar member order, which is fixed for a
given corpus file, and on the seed. Re-running the same corpus with the same
seed therefore reproduces the same shard byte for byte. It is NOT comparable
with `build_shard_streaming` output: that builder samples a seeded prefix of
the candidate pool, this one samples the whole corpus uniformly, so the two
selections differ even for the same corpus. German has no pre-existing
selection, so nothing is invalidated by the change; the Spanish and French
shards keep using the download builder and their existing outputs are
untouched.

## Real layout facts, verified against corpus bytes

The pairing logic was already solved in the streaming indexer
(`index_tar_stream`, which matches audio members to transcript rows by file
stem). A stream cannot be revisited, so the reservoir builder cannot use the
two-pass shape of that builder. Instead it collects transcript members into an
in-memory index (text only) as they pass by and pairs the resident clips when
the pass ends, which makes the builder independent of where the transcript
member sits in the tar order.

What was verified against real bytes (first 20 MB of
`https://dl.fbaipublicfiles.com/mls/mls_german_opus.tar.gz`, fetched with a
range request and unpacked locally):

- Member layout is `mls_german_opus/<split>/audio/<spk>/<book>/<utt>.opus`,
  with a `mls_german_opus/metainfo.txt` (per-chapter speaker and book
  metadata, not transcripts) near the head of the archive.
- The members are Ogg Opus. `soundfile` (libsndfile 1.2.2) reads them and
  agrees with `mutagen` on the duration to the millisecond, so duration
  probing works on the real member format.
- The utterance id in the transcript rows is the audio file stem
  (`11695_8674_000036.opus` pairs with `11695_8674_000036`), which is what
  the stem matching in the existing indexer already assumed.
- German utterances are long: the sampled members run 10.0 s to 16.4 s. With
  `MAX_DURATION_SEC = 12.0` roughly half of the corpus is rejected by the
  duration filter, and the survivors are the 10 s to 12 s band, the same band
  the Spanish shard shows.

The transcript member position inside the archive was not determined, because
the builder does not depend on it: the transcript index is filled as the pass
runs and the residents are paired at the end. A test covers both orderings
(transcripts before the audio, transcripts after the audio) and asserts that
the selection does not change between them.

## Policy and kernel wiring

`shardprep.should_use_reservoir(spec)` is the single policy: corpora with a
known size above 18 GB get the reservoir builder, the rest keep the download
builder. `training/shardprep.MLS_CORPUS_APPROX_GB` holds the observed sizes
(es 14 GB, fr 16 GB, de 29 GB). Only the German corpus crosses the
threshold, so the Spanish, French and Korean kernels are unchanged in
behaviour.

`ops/kaggle/shard_kernel/assemble.py` resolves the builder per language and
writes it into the kernel as `BUILDER = "reservoir"` or `BUILDER = "streaming"`,
so the packaged kernel states its builder explicitly instead of hiding the
choice in a runtime branch. The kernel template keeps an `auto` fallback that
asks the policy function at runtime. The `build-de` kernel directory was
regenerated, and so were `build/`, `build-fr` and `build-ko`, which had
drifted from the current `training/shardprep.py`.

## Evidence

- `training/tests/test_shardprep_reservoir.py`: 18 tests (17 always, 1
  opt-in on a real byte range). Synthetic MLS-shaped archives in both
  transcript orderings, correct pairing, exact clip count, duration
  filtering, manifest schema identical to the download builder's output,
  provenance counts, no archive on disk, determinism per seed, seed
  sensitivity, a uniformity smoke over 3000 runs of the pure algorithm, the
  failure modes (broken stream, missing transcripts, uncovered clips), and
  the real HTTP path through a local server.
- The whole suite: `.venv/bin/pytest eval/tests training/tests -q` gives 304
  passed, 1 skipped.
- The assembled German kernel was dry-run locally against a local HTTP
  server holding a synthetic MLS archive: the kernel reported
  `builder: reservoir`, 320 clips, 400 valid candidates, 400 transcripts
  paired, and wrote no corpus archive.
- The opt-in test on the real 20 MB byte range of the German tarball
  (`MLS_DE_HEAD=<file>`): 200 real opus members with real member names pair
  with their transcripts and probe to durations inside the filter.

## Deviations from the plan

- The plan suggested probing only the members that could still enter the
  sample. That is not possible without knowing the durations, so every audio
  member is read and probed. The cost is CPU and network, not disk, which is
  the axis the kernel is short on.
- The plan suggested holding the transcript index in memory only if the
  transcripts appear after the audio. The implementation always holds it,
  because the order is not known in advance and the memory cost is small.
- The reservoir samples every duration-valid clip, not only the ones that
  have a known transcript at the time they pass. If a resident turns out to
  have no transcript at the end of the pass it is dropped, and the build
  fails if that leaves fewer than `limit` clips. For MLS every utterance
  appears in the transcripts, so the count is unaffected.

## Runtime expectation for the first German kernel run

The Spanish kernel downloaded 14.66 GB in 530 s, so the German corpus is
about 17 minutes of download at that rate, plus the gzip decompression and
the per-member duration probing of roughly 1.4 million members. The kernel
log carries `progress` marks every 5000 valid clips so the run can be
watched. The push is coordinator-owned and was not done here.
