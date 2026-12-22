# French MLS candidate pool: measured candidates and estimated duration-valid pool

Date: 2026-12-22. Scope: fill the UNMEASURED French row of `docs/research/2026-12-22-scaleup-shard-plan.md` and decide whether French can fill an 8000-clip shard under the 10% speaker/book cap, with Spanish as a cross-check.

## Verdict, up front

- French candidate count is no longer an estimate: it is **measured at 263,055** transcript-audio pairs, read out of the committed French proof-shard build log. The plan row says "not measured" and can be corrected.
- The French duration-valid pool in the `[1 s, 12 s]` band is estimated at **46,000 valid clips, range roughly 42,000 to 51,000** (about 5.5x to 6.4x the 8000-clip need). Pool thinness is not the risk.
- Spanish cross-checks the same way: 225,494 candidates measured, duration-valid pool estimated at **43,000 to 48,000**. Spanish is slightly tighter than French per unit of need.
- **Yes for French and Yes for Spanish on the pool question**, but with one caveat that is more actionable than the pool number itself: the streaming builder probes `limit * POOL_MULTIPLIER` **candidates**, and with a 19% valid fraction a multiplier of 8 yields only about 1.5x the needed *valid* clips, not 8x. See "The binding constraint is the streaming pool multiplier".
- The speaker cap at 10% (800 clips per group at 8000 clips) is satisfiable for French, but with little margin: French needs at least 10 speakers holding 800 valid clips each (17.7 corpus hours each), and the French speaker distribution has roughly 12 such speakers in the LibriVox proxy. The cap will therefore bind on the top 10 to 12 speakers and the shard will be far less speaker-diverse than German's.

## What was measured directly, with no extrapolation

### Candidate counts (measured from committed build logs)

| language | candidate count | source |
| --- | --- | --- |
| fr | 263,055 | `ops/kaggle/shard_kernel/out-fr/tiny-tts-shard-build-fr.log`, "indexed 263055 transcript-audio pairs" |
| es | 225,494 | `ops/kaggle/shard_kernel/out-es-v2/tiny-tts-shard-build-es.log`, same line |
| de | 476,805 audio members / 90,144 duration-valid | `eval/data/shards/mls-de/shard_manifest.provenance.json` (reservoir builder) |

The German numbers are the calibration anchor: they were measured on the full corpus by the reservoir builder, so they can be used to calibrate anything estimated from samples.

### Duration distribution (byte-range probes of the tarball heads)

Method: HTTP `Range` request for the first N bytes of each `mls_<lang>_opus.tar.gz`, then a streaming gzip/tar parse that walks members and reads only the header plus the first pages of each `.opus` file. Durations come from the Ogg Opus granule position (`granulepos / 48000`), which is exact for Opus regardless of the file's nominal rate. `ffprobe` was used as an independent cross-check on 600 French files.

| language | bytes probed | audio members in head | speakers in head | dur mean | dur min | dur max | valid in `[1,12]` | fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fr | 200 MB | 3250 (3249 durations parsed) | 6 | 14.95 s | 10.01 s | 20.01 s | 623 | 19.2% |
| es | 150 MB | 2437 (2436 parsed) | 21 | 14.93 s | 10.01 s | 20.01 s | 517 | 21.2% |
| de | 100 MB | 1628 (1627 parsed) | 15 | 14.90 s | 10.02 s | 20.01 s | 339 | 20.8% |

Cross-check on French: `ffprobe` over 600 files gave mean 14.99 s against 14.95 s from granule positions, and a duration-from-byte-size regression predicted 115 of 600 files valid against 116 measured. Both agree.

The `min` column is the important structural fact: **every** MLS segment is between 10 s and 20 s by construction, in all three languages. The `[1 s, 12 s]` eligibility band in `training/shardprep.py` therefore does not admit "short clips", it admits only the 10 s to 12 s tail, about a fifth of the corpus. The plan's implied assumption that French would behave like a corpus with many short clips does not hold.

Per-speaker French valid fractions in the head sample range from 13.5% to 21.2% across 6 speakers, so the fraction is not a per-speaker constant and any single-speaker extrapolation is unsafe.

### Tarball geometry and the byte-based member estimate

`Content-Length` from the bucket: fr 17,050,067,550 B, es 14,661,858,849 B, de 31,063,916,640 B. Mean audio member size in the head samples: fr 65,193 B, es 65,122 B, de 64,981 B.

Dividing tarball bytes by mean member size gives an independent member-count estimate: fr 261,532, es 225,144, de 478,046. Against the two measured truths that is 0.26% high for German and 0.15% low for Spanish, so the estimate is accurate to about half a percent. Applied to French it predicts 261,500 to 262,000 members, against the measured 263,055. The byte method is therefore trustworthy as an estimator, which matters because French could have been estimated this way before the log was read.

### Random-access probing does not work

40 random 64 KB windows at random offsets into the French tarball returned 0 gzip magic bytes and 0 `ustar` headers. The tarball is a single gzip stream, so there is no index to seek into and any full-corpus statistic has to come from streaming or from the head only. This is why the head sample has to be treated as a sample and calibrated against German.

## Extrapolating French to the full corpus

Two independent routes, both anchored on German.

Route 1, member count times valid fraction. German's true valid fraction is 90,144 / 476,805 = 18.91%. The German head sample read 20.84%, so the head overstates the full-corpus fraction by a factor of 1.102 (true = head x 0.907). Applying the same correction to the French head (19.18%) gives a French valid fraction of 17.4% and 263,055 x 0.174 = 45,800 valid clips. Without the correction the answer would be 263,055 x 0.1918 = 50,500.

Route 2, valid clips per corpus hour. German delivered 90,144 valid clips over 1995.1 corpus hours (measured from the German `metainfo.txt`, which matches the MLS paper's German train figure of 1966.51 h exactly), that is 45.18 valid clips per hour. French train is 1076.58 h per the MLS paper, plus a dev and test split worth about 16 h by German's ratio, so roughly 1092 French corpus hours, giving 1092 x 45.18 = 49,300 valid clips.

The two routes bracket the answer at 45,800 and 49,300, and the uncorrected member route adds 50,500. Central estimate **46,000 valid French clips**, range **42,000 to 51,000**, that is 5.3x to 6.4x the 8000-clip need, central ratio 5.8x.

Spanish by the same arithmetic: 225,494 x 0.212 = 47,900 uncorrected, 43,400 corrected, so **43,000 to 48,000**, ratio 5.4x to 6.0x.

For comparison, German has 90,144 valid clips against the same 8000-clip need, a ratio of 11.3x. **French and Spanish have roughly half of German's headroom in relative terms.** That is worth knowing even though both are comfortably sufficient in absolute terms.

### Error bars and the direction of the bias

The dominant uncertainty is not the duration measurement, it is the head sample's representativeness. The French head contains 6 speakers in 6 contiguous runs and 22 (speaker, book) pairs, because the tarball is ordered by speaker and then by book, so the head is a book-clustered, speaker-clustered sample and not a random one. Consequences:

- Duration-fraction bias: German's head read 10.2% high relative to its true fraction, so the head tends to overstate the valid fraction. Applying that same correction to French biases the estimate **down**, toward 45,800. If the French head happens to sit on faster or slower readers, the correction is wrong in either direction, and the 42,000 floor covers the pessimistic case.
- Speaker-mix bias: 6 speakers cannot represent a 142-speaker French train split. The per-speaker spread (13.5% to 21.2%) is real and large, so a head-weighted fraction carries roughly plus or minus 4 percentage points of speaker-mix uncertainty, which is most of the width of the reported range.
- Sample size: with 3249 French clips the binomial standard error on 19.2% is plus or minus 0.7 percentage points, negligible against the speaker-mix term.

The honest summary of the error bar is that the total French pool is almost certainly between 42,000 and 51,000 valid clips, which is the only thing the downstream decision depends on. The point estimate 46,000 should not be quoted as tighter than plus or minus 4,000.

## The binding constraint is the streaming pool multiplier, not the pool size

`training/shardprep.py` `build_shard_streaming` probes `limit * POOL_MULTIPLIER` candidates, with `POOL_MULTIPLIER = 8`, and only then applies the duration filter and the balance cap. At the 8000-clip scale that is a 64,000-candidate probe.

With a 19% valid fraction, 64,000 candidates contain only about 12,200 valid clips, that is **1.5x the 8000 needed**, not 8x. The shard would have to select 66% of every valid clip the probe happens to see, under a hard per-group cap. The margin is thin, and it is thin for exactly the wrong reason: the multiplier was chosen as if all probed candidates were usable.

The same arithmetic hits Spanish: 64,000 of 225,494 candidates (28%), about 13,600 valid clips, 1.7x the need.

German does not have this problem because the reservoir builder keeps a rolling reservoir over the whole corpus rather than a bounded head pool.

Options, in the order I would try them:

1. Raise `POOL_MULTIPLIER` for the languages whose valid fraction is near 20%, to 32 or more. At 32 the French probe covers 256,000 candidates, which is 97% of the corpus and yields about 48,000 valid clips, a 6x margin over the need, and the balanced selection gets real freedom to spread across speakers and books. For Spanish, 32 would exceed the corpus size, which is fine, it means "probe everything".
2. Make the multiplier adaptive on the measured valid fraction, that is probe until 8x the needed *valid* clips are in hand rather than 8x the candidates. This is the correct fix and it generalizes to any corpus.
3. Keep 8x and accept a higher risk of the relaxed-cap fallback firing, with `balance_cap_relaxed` recorded in the provenance. This is the cheapest option and the worst one for balance, because the fallback exists precisely to break the cap that this task is trying to enforce.

Option 2 is what landed: `training/shardprep.py` now has a fraction-aware pool mode that probes candidates until 8x the target in *valid* clips is in hand or the corpus stream is exhausted, whichever comes first, and records which of the two happened. The scale-up builds (8000 clips) use it; the 320-clip proof path keeps the legacy pool so the harvested proof shards still reproduce. See the plan doc section "The candidate pool: fraction-aware probing".

## Balance-cap feasibility under the 10% cap at 8000 clips

The cap is `floor(limit * 0.10)` = 800 clips per group, and `balance_groups` creates one group per speaker plus one group per MLS book, so the cap applies on both axes.

For a group to be full, it needs 800 valid clips, which at the German rate of 45.18 valid clips per corpus hour is 17.7 corpus hours. A shard of 8000 therefore needs at least 10 speakers with 17.7 h each, and at least 10 books with 17.7 h each.

German, from the measured `metainfo.txt`: 236 speakers and 310 books over 1995.1 h; 18 speakers and 25 books exceed 17.71 h; the top 10 speakers hold 73.6% of train hours. Comfortably feasible, with room for 2x more groups than needed.

French, from the LibriVox API as a proxy (LibriVox `reader_id` values match MLS speaker ids exactly: 11822 = Benelej, 10065 = pejuga, 1649 = Kalynda, 10827 = YasmineHaggag, 11875 = Namousette, 1989 = Sergio Baldelli, 1840 = Bernard, 10246 = Mongope, 2422 = redaer; LibriVox book ids match MLS book ids too). Across the 206 French-language LibriVox books, 1368.8 h and 235 readers: **12 readers above 17.7 h, 10 above 25 h**, and **21 books above 17.7 h**. The top 10 readers hold 74.2% of hours, and the largest book is 51.4 h.

So the French book axis has roughly twice the head-room it needs (21 books for 10 slots), and the French speaker axis has about 12 speakers for 10 slots, which is feasible but has no slack. If one of the top 10 readers fails to deliver 800 valid clips (book gaps, a dropped chapter, a shorter edition), the shard falls to 11 speakers and the cap starts to bind on the remaining ones, and the shard's speaker diversity collapses.

Two structural differences from German make French tighter rather than comfortable: French has 114 speakers over 1333 h (MLS paper Table 1) against German's 244 over 3287 h, so the French average speaker holds about 349 valid clips, well under the 800 needed for one full group, and only the top handful can fill one. And the French top-10 concentration (74.2%) is barely below the German 73.6%, so a French shard under the cap will still be dominated by the same handful of voices.

The 320-clip proof shards show what happens without the cap: French 39 speakers with speaker 1840 (Bernard) at 115 of 320 clips (36%), Spanish 34 speakers with 10246 at 115 (36%), German 58 speakers with 2422 at 98 (31%). The French proof shard is as concentrated as the most concentrated of the three, consistent with the French speaker distribution being tighter.

### Book-axis detail for the French shard

The largest French book (51.4 h) holds about 2300 valid clips in the full corpus, but under the current 8x candidate pool it would contribute only about 560, so no single French book can reach the 800-clip cap from the pool. That is not a problem in itself, the cap is a ceiling rather than a quota, and 224 books with 21 above the threshold supply far more than 10 books worth of clips in aggregate. It does mean the book axis will not be the binding constraint. The speaker axis will.

## What this changes in the plan doc

Rows that can now be filled in `docs/research/2026-12-22-scaleup-shard-plan.md` for French:

- corpus candidates: 263,055 (measured, not estimated)
- duration-valid pool: about 46,000 (range 42,000 to 51,000)
- shard share: 8000 / 263,055 = **3.0% of candidates** but 8000 / 46,000 = **17% of the usable valid pool**. The plan's "about 3.5%" understates the scrap rate: the French shard will consume one sixth of everything usable in the corpus, against one eleventh for German.

Recommended edits, left for the coordinator to apply rather than applied here:

- note the 19% valid fraction and the resulting 1.5x effective pool margin in the streaming builder, and either raise `POOL_MULTIPLIER` for fr and es or make it fraction-aware;
- note that the French balance cap is expected to bind on 10 to 12 speakers and that the relaxed fallback should be treated as a failure signal in the scale-up run, not a normal outcome;
- note that the French tarball at 17.05 GB fits the 21 GB Kaggle disk, so the streaming builder is the right builder for French and the reservoir builder is not needed there. The German reservoir path exists because German is 31 GB and does not fit.

## Reproduction

Probe artefacts are under the session temp directory `/private/var/folders/vd/r3tpq_sj5vs9m0qxqfc07nr80000gn/T/opencode/mlsprobe/` (741 MB on disk, about 470 MB of it corpus bytes):

- `fr_head.gz` (200 MB), `es_head.gz` (150 MB), `de_head.gz` (100 MB), fetched with `curl -r 0-<n>` against `https://dl.fbaipublicfiles.com/mls/mls_<lang>_opus.tar.gz`
- `scan.py` (tar walk, structure), `scan2.py` (duration scan, writes `fr_scan.json`, `es_scan.json`, `de_scan.json`), `oggdur.py` (granule-position duration)
- `de_metainfo.txt` (German speaker/book/hour table), `es_segments.txt` (Spanish segment timings)
- `lvp/` (6050 LibriVox book records), `lvp2/` (the rest of the crawl to 13,550 books)

Total downloaded across every probe in this task is under 1 GB, within the budget.

Probing is cheap and it changed the answer: the French candidate count was sitting in a committed build log, and the byte-range head probe plus the German calibration gave the valid-fraction structure in about 470 MB instead of a 17 GB download.
