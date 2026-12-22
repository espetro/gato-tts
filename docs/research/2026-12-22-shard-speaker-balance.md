# Speaker-balanced shard selection

Date: 2026-12-22
Scope: `training/shardprep.py` (selection, streaming build, reservoir build)

## The problem, measured

A shard is a training set. A shard that is dominated by one voice teaches one
voice. The MLS shards that were built with the old selection are dominated by
one voice:

| shard | clips | distinct speakers | largest speaker | share | distinct books | largest book |
|---|---|---|---|---|---|---|
| `ops/kaggle/shard_kernel/out-es-v2` (streaming build) | 320 | 34 | `10246` | 115 (35.9%) | 97 | 12 (3.8%) |
| `ops/kaggle/shard_kernel/out-de` (reservoir build) | 320 | 58 | `2422` | 98 (30.6%) | 143 | 10 (3.1%) |

Both numbers are computed from the shipped manifests: the speaker and the
book are the second and third underscore-separated tokens of the clip file
name (`clips/00115_10246_9310_000072.opus`).

The shape of the corpus explains it. MLS is a many-speaker corpus (the German
split alone has 236 speakers and 310 books), but a uniform random sample of
320 clips inherits the corpus's own skew: some speakers read a lot more than
others, and a sample of 320 inherits their proportions. The result is a shard
that is a fair sample of a corpus that is itself fair - and a fair sample of
320 clips is not diverse enough to train a voice.

## What the brief got wrong, and what is right

The brief asked for "speaker balancing" and described MLS speakers as books
("MLS is speaker-per-book for most books"). That description is wrong for
MLS, and the difference matters, so it was checked against the corpus rather
than assumed.

MLS `metainfo.txt` has the columns

```
SPEAKER | GENDER | PARTITION | MINUTES | BOOK ID | TITLE | CHAPTER
```

and the corpus layout is `audio/<speaker>/<book>/<utterance>.<ext>` with
utterance ids `<speaker>_<book>_<segment>`. The German split has 236
speakers and 310 books, and 85 of those books are read by more than one
speaker. So:

- the **speaker** is the voice identity, the first token of the utterance id,
  and it is what the manifest already records in its `speaker` field;
- the **book** is the text source, the second token. Several speakers can read
  the same book.

The brief's "speaker = book" simplification would have capped the wrong axis.
The implementation caps **both**: a clip counts against its speaker (voice
diversity) and against its book (stylistic diversity, a shard that takes 40
clips out of one book is narrower than its clip count suggests). The two
axes are separate, so the cap is enforced on each of them.

The measurement above shows why the speaker axis is the binding one: books
are already spread thin (3.8% and 3.1% for the largest book), speakers are
not (35.9% and 30.6%).

## The design

### The cap

`DEFAULT_SPEAKER_CAP_FRACTION = 0.10`: no balance group may take more than
10% of the shard. For a 320-clip shard that is 32 clips per speaker and per
book. The fraction is configurable per build:

- `--speaker-cap-fraction 0.05` sets a tighter cap,
- `--speaker-cap-fraction 0` switches balancing off,
- leaving it unset uses the corpus default: 0.10 for MLS, off for the other
  corpora.

The other corpora keep the old selection on purpose: the LibriSpeech pilot
shard has to stay reproducible from the same bytes and the same seed
(`docs/research/2026-12-22-shard-reservoir-de.md`), and changing it would
invalidate the pilot's provenance record.

### One shared core

`select_balanced(candidates, limit, groups_fn, cap)` is the only place where
the cap is applied. All three builders funnel into it:

- `select_clips` (pure selection, used by the extract-based build) shuffles
  the duration-eligible clips with the seeded RNG, then balances them,
- `build_shard_streaming` probes the candidate pool, balances the pool in
  seeded order, then extracts exactly the selected members,
- `build_shard_reservoir` balances the reservoir sample.

The cap never overrides the duration filter. Balancing happens *inside* the
duration-eligible set (`[1 s, 12 s]`), so the existing duration preference is
kept: balancing only reorders candidates that were already eligible.

The greedy is deliberately simple: walk the candidates in preference order,
take a candidate while every one of its groups is under the cap, hold the
rest back. It is deterministic, it is a single pass, and it is the same
algorithm for every builder.

### The fallback

A cap can only be honoured if the corpus has enough groups. When it does not
- too few speakers, or too few books - the held-back candidates are taken
anyway, in order, and the shard is filled. A short shard is worse than a
shard that breaks its own cap: the alternative is a training run on 12 clips
instead of 320.

The fallback is not silent. Every builder records `balance_cap_relaxed` in
the provenance sidecar, next to the cap, the number of groups and the
largest group in the shard.

### Why the streaming build takes an extra archive walk

MLS writes its tarball book by book. The old streaming build walked the
archive and took the first `limit` members that passed the duration filter,
which is a random sample only because the candidate pool is a seeded
shuffle. With a cap, "take the first ones that fit" stops being a random
sample: the shard fills up with the first ten books in the archive and never
reaches the rest of the corpus.

So the balanced streaming build probes the pool first (durations only, no
audio kept), makes the selection in the seeded candidate order, and extracts
exactly the selected members in a second walk. The cost is one extra pass
over the archive; the benefit is that the shard is spread over the corpus and
not over the head of the tar order.

### Why the reservoir over-samples

The reservoir builder streams the corpus and keeps a uniform sample
(algorithm R). A cap can only remove clips, so a reservoir that holds exactly
`limit` clips could not fill the shard after the cap was applied - the cap
would have to eat into the shard. The reservoir therefore keeps
`limit * RESERVOIR_OVERSAMPLE` clips (4x by default) and the cap spends that
oversample.

The tradeoffs, stated plainly:

- **Memory.** The reservoir holds 4x the shard in audio bytes. For the German
  corpus that is 1280 opus clips, a few tens of MB, on top of the transcript
  index that was already there.
- **Uniformity.** The reservoir sample is uniform over the corpus. The shard
  is a *balanced subset* of that sample: still an unbiased draw of speech
  (the text and the acoustics are the corpus's), but the group composition is
  deliberately rebalanced rather than proportional to the corpus. A shard
  that mirrors the corpus's speaker proportions would be the old behaviour.
- **Stream order.** The reservoir sees the corpus in tar order and cannot
  revisit it, so per-group sampling is not available: the cap is applied
  after the fact, on the sample, not during the stream. The oversample is
  what makes that workable.

## Verification

Tests live in `training/tests/test_shardprep_balance.py`:

| test | what it pins down |
|---|---|
| `test_balance_cap_is_ten_percent_of_the_shard` | the arithmetic: 320 clips, 10% is 32 |
| `test_balance_groups_carry_the_speaker_and_the_mls_book` | the group keys, and that non-MLS corpora are capped on the speaker only |
| `test_mls_is_balanced_by_default_and_the_pilot_is_not` | MLS balances, the LibriSpeech pilot does not |
| `test_select_clips_caps_a_dominant_speaker` | skewed input: 100 clips of one speaker among 12 speakers, cap held at 2 of 20 |
| `test_select_clips_spreads_over_the_books_that_are_available` | 10 speakers, one book: the book axis binds |
| `test_select_clips_falls_back_when_there_are_too_few_groups` | one speaker, one book: the shard is still filled |
| `test_select_clips_under_balancing_is_deterministic` | same seed, same shard; different seed, different shard |
| `test_select_balanced_reports_the_relaxed_cap` | the fallback is reported, not silent |
| `test_select_clips_without_a_fraction_keeps_the_historical_selection` | balancing off leaves the old selection alone |
| `test_balanced_streaming_build_caps_the_dominant_speaker` | the streaming build caps the speaker and the book, and keeps the manifest schema |
| `test_balanced_streaming_build_is_deterministic` | same corpus bytes and seed, same manifest |
| `test_balanced_streaming_build_fills_the_shard_when_groups_are_scarce` | the fallback path of the streaming build |
| `test_balanced_reservoir_build_caps_the_dominant_speaker` | the reservoir build caps the speaker and reports the oversample |
| `test_balanced_reservoir_build_is_deterministic` | same corpus bytes and seed, same manifest |
| `test_balanced_reservoir_build_fills_the_shard_when_groups_are_scarce` | the fallback path of the reservoir build |
| `test_balancing_can_be_switched_off` | `--speaker-cap-fraction 0` restores the old shape |

The whole suite runs with:

```
.venv/bin/pytest training/tests eval/tests -q
```

Result on 2026-12-22: `321 passed, 1 skipped` (the skip is the opt-in
`MLS_DE_HEAD` byte-range test, unchanged).

## What did not change

- The manifest schema. `shard_manifest.jsonl` still has exactly `path`,
  `duration`, `transcript`, `speaker` per row. The balancing information
  lives in the provenance sidecar (`shard_manifest.provenance.json`), which
  already carried builder-specific statistics.
- The `speaker` field. It still holds the MLS speaker (the first token of the
  utterance id), which is the voice identity, not the book.
- The shipped shards. `out-es-v2` and `out-de` are not regenerated by this
  change; a future rebuild of either will produce a different (balanced)
  shard, and the German shard will have to be rebuilt on the Kaggle kernel
  because its corpus does not fit the kernel disk.
- The provenance register, the eval harness and `eval/`.

## Follow-ups

- The German shard on the Kaggle kernel is the one that matters most: it is
  the corpus that could not be staged, it is 31% one speaker, and it is the
  shard a German model would train on. Rebuilding it needs a kernel run
  (the corpus is 29 GB and only the reservoir builder can stream it).
- The shard validator (`training/shardvalidate.py`) reports "clips per
  book" under the label `speaker_diversity`, with the approximation "MLS
  book id as speaker proxy". That label is wrong for MLS and should be
  corrected together with the next shard rebuild, so the validation output
  says what it measures.
