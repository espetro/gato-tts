# Scale-up shard plan: es, fr, de

Date: 2026-12-22. Scope: `ops/kaggle/es_train/assemble.py`, `ops/kaggle/es_train/kernel_template.py`, and the shard sizing, build-time and quota math behind the scale-up training kernels. Companion to `docs/research/2026-12-22-shard-speaker-balance.md` (the balance design) and `docs/research/2026-12-22-shard-reservoir-de.md` (the German reservoir builder).

## What this plan is

The first-shard proof kernels train on 320 clips, about 1.0 h of speech. Backlog item 9 (shard-scale-up) wants the real shard shape, sized against the measured build times, the 21 GB Kaggle disk, the 30 h weekly GPU quota and the corpus each language actually has.

This change adds a second kernel variant per language (`--variant scaleup`) and commits the assembled artifacts for `es`, `fr` and `de`. Nothing is pushed: the push stays a coordinator-owned, user-confirmed step.

The proof variant is untouched in shape (320 clips, 3000 steps, 9 h training backstop). The scale-up variant is:

| knob | proof | scale-up | why |
|---|---|---|---|
| shard | 320 clips | 8000 clips | about 24 h of speech per language, inside the 20-40 h band the scale-up brief asks for |
| training steps | 3000 | 10000 | backlog item 9: 10000 steps at the measured 1.09 s/step is 3.0 GPU-h per language |
| training wall backstop | 32400 s (9 h) | 21600 s (6 h) | the scale-up setup is an order of magnitude longer, and a Kaggle GPU session caps at about 12 h wall including setup |
| shard builder | policy-driven | policy-driven | unchanged: the embedded `training/shardprep.py` decides (see below) |
| Kaggle kernel | `tiny-tts-<lang>-train` | `tiny-tts-<lang>-train-scaleup` | a separate kernel, so a scale-up run can never overwrite the proof kernel |

Everything else (corpus, license, seed 0, aligner, model config, train preset, batch 8 x accum 8) is unchanged. The scale-up is more data and more steps, not a different recipe.

## The shard sizes

Clip counts and durations come from the committed proof manifests (`ops/kaggle/shard_kernel/out-es-v2`, `out-fr`, `out-de`): 320 clips each, mean durations 11.00 s (es), 11.03 s (fr), 10.99 s (de), 0.978 h, 0.981 h and 0.977 h of audio.

| language | clips | mean clip | audio hours | corpus (opus tarball) | corpus candidates | builder | duration-valid pool | shard share of the valid pool |
|---|---|---|---|---|---|---|---|---|
| es | 8000 | 11.00 s | 24.4 h | `mls_spanish_opus.tar.gz`, 14.66 GB | 225494 (measured) | streaming | not measured, of the 225494 candidates | about 3.5% of the candidates |
| fr | 8000 | 11.03 s | 24.5 h | `mls_french_opus.tar.gz`, 17.05 GB | not measured | streaming | not measured | about 3.5% (same corpus size class) |
| de | 8000 | 10.99 s | 24.4 h | `mls_german_opus.tar.gz`, 29 GB | 476805 audio members (measured) | reservoir | 90144 clips (measured) | 8.9% of the valid pool |

The Spanish candidate count (225494 transcript-audio pairs) is measured, from the proof run's own log (`ops/kaggle/es_train/out/bootstrap.log`, "indexed 225494 transcript-audio pairs"). The German numbers are measured, from the reservoir provenance sidecar (`ops/kaggle/shard_kernel/out-de/shard/shard_manifest.provenance.json`: `audio_members` 476805, `valid_count` 90144).

Why the same clip count for three languages: the mean clip durations differ by 0.3%, so equal clip counts are equal hours, and the three runs then differ only in corpus and builder. The count is still per language (`LangSpec.scaleup_clip_count`), because German's usable corpus is genuinely thinner: the 12 s duration bound rejects about half of it (German utterances run 10-16 s), so its duration-valid pool is 90144 clips, about 275 h. An 8000-clip German shard is 8.9% of that pool, which is the number to watch, not the nominal "2.0k h" corpus.

The French candidate count is not measured (no French build log is committed). It is expected to be in the same class as Spanish; the scale-up run will report it in the shard provenance sidecar, and a much smaller French pool would show up as a `balance_cap_relaxed` flag or a build failure rather than as a silent short shard.

## Build-time budget

Bandwidth: the plan uses 18 MB/s, the conservative figure. The es proof run actually measured 14.66 GB in 257 s (about 57 MB/s), so the plan is roughly 3x pessimistic on the download. The archive walk cost is measured: the es proof's index pass took 103 s for 14.66 GB (about 142 MB/s of gzip-decompressed archive plus transcript parsing).

| stage | es | fr | de | basis |
|---|---|---|---|---|
| corpus download / stream | 815 s | 947 s | 1611 s | corpus size at 18 MB/s (de is a stream, not a download) |
| index pass | 103 s | 120 s | in the stream | measured (es) |
| balanced probe pass | about 250 s | about 280 s | in the stream | one extra archive walk plus 64000 duration probes |
| extract pass | about 110 s | about 130 s | in the stream | one extra archive walk (the balanced builder walks the archive three times: index, probe, extract) |
| shard build total | about 1280 s | about 1480 s | about 1730 s | sum of the above |
| opus to flac transcode | 390 s | 390 s | 390 s | measured 0.049 s/clip (15.6 s for 320 clips) |
| CTC alignment | 3225 s | 3225 s | 3225 s | measured 0.403 s/clip (129 s for 320 clips) |
| training (10000 steps) | 10900 s | 10900 s | 10900 s | measured 1.09 s/step median at batch 8 x accum 8, fp16, T4 |
| session total | about 4.4 h | about 4.5 h | about 4.5 h | against a 12 h session cap |

Two things drive the shape of this table.

First, the German build is not a bigger download, it is a different builder. `training/shardprep.should_use_reservoir` streams any corpus above 18 GB straight from the HTTP response and samples the shard during the pass, so the 29 GB tarball never lands on the 21 GB disk. The German build's cost is the 29 GB stream (1611 s at 18 MB/s) plus the per-member duration probing of 476805 members, and it does not grow with the shard size: the proof German build took 612 s end to end for 320 clips, and the scale-up build takes the same pass with a bigger reservoir.

Second, the alignment is the largest post-build stage, not the training. At the measured 0.403 s/clip, 8000 clips is 54 minutes on the T4, against 49 minutes of training time for 10000 steps. It is also the least predictable: it was measured on 320 clips, and nothing in the code guarantees linear scaling.

The 6 h training backstop (21600 s) covers the expected 10900 s of training with a 2x margin, and leaves the session total near 4.5 h against the 12 h cap. The proof's 9 h backstop would be a bad fit at this size: 9 h of training plus a 1.5 h setup does not fit a 12 h session.

## Disk and memory budget

The Kaggle kernel disk is 21.0 GB (measured, `docs/research/2026-12-22-kaggle-plumbing.md`).

| language | peak disk | when | margin |
|---|---|---|---|
| es | 15.05 GB | staged archive 14.66 GB + 387 MB of opus clips | 5.9 GB |
| fr | 17.44 GB | staged archive 17.05 GB + 387 MB of opus clips | 3.6 GB |
| de | 0.39 GB | the reservoir never stages the corpus | 20.6 GB |

French is the tight one: 83% of the disk is the staged archive, and only because the archive is deleted before the flac transcode and the latent precompute. If the French tarball grows past about 18.5 GB, French crosses the same threshold German did and needs the reservoir path (the policy threshold is 18 GB, so the switch would be automatic if the size table is updated).

After the archive is deleted, the working set is the transcoded shard (8 x 16000 Hz mono flac at about 190 KB per 11 s clip, so about 1.5 GB, an estimate: the opus to flac ratio is not measured locally because the local libsndfile cannot decode opus), the aligned manifest (about 1.9 MB) and the Mimi latent cache (size not measured). That is about 3.5 GB, comfortably inside the disk.

Memory binds on German, not disk. The reservoir holds `limit * RESERVOIR_OVERSAMPLE` clips in RAM while the cap is applied: 8000 x 4 = 32000 opus clips at 48.4 KB each is about 1.5 GB, plus the transcript index (476805 entries, about 0.2 GB). Peak about 1.7 GB. The CPU session measured 31.3 GB of RAM, but the GPU-shape RAM is still unmeasured, so this is the number to watch in the first German scale-up run: if the GPU session has less RAM than the CPU session, the reservoir is what fails first, and the failure is loud (the build raises rather than writing a short shard).

## Balance caps: what stays invariant

The cap is a fraction, `floor(limit * 0.10)`, applied to both axes (speaker and MLS book). At the proof size that is 32 clips per group; at the scale-up size it is 800.

The invariant is the SHARE, not the absolute count. The cap says "no voice may be more than a tenth of the shard"; the absolute number is a derived quantity that has to grow with the shard, because a fixed 32-clip cap on an 8000-clip shard is 0.4% and would simply stop binding, which is exactly the failure the cap was introduced to fix (the shipped shards were 31% and 36% single-speaker).

What the fractional cap keeps invariant as the shard grows:

- the per-voice share stays at or below 10%,
- the number of distinct groups a shard must draw from stays at ten (ceil(1 / 0.10)), independent of the shard size, so the cap never becomes unsatisfiable just because the shard grew,
- the fallback semantics stay: if the corpus has too few groups, the held-back clips are taken anyway and `balance_cap_relaxed` is recorded in the provenance sidecar rather than the shard silently coming up short.

What changes with the size: the absolute per-group count scales linearly (32 to 800), so 800 clips of one voice is about 2.4 h of one voice. A harder ceiling on per-voice audio would need the fraction to shrink with the shard size, which was rejected: it would make the cap bind against the corpus's real speaker inventory (the German corpus has 236 speakers and 310 books, and its top speaker holds about 30% of the corpus), it would make the shard's composition depend on the shard size in a way that breaks comparison between shards, and it would drive the builders into their relaxed fallback more often.

The reservoir oversample interacts with the cap and scales with it too: the reservoir keeps 4x the shard so the cap has material to spend (32000 clips for an 8000-clip shard). For German that is 35% of the whole duration-valid pool, so the German scale-up shard is a rebalanced subset of a large uniform sample rather than a small one. The uniformity argument in `docs/research/2026-12-22-shard-reservoir-de.md` still holds (the text and the acoustics are the corpus's), but the German shard's group composition is deliberately rebalanced, and the sidecar's `max_speaker_clips`, `max_book_clips` and `balance_cap_relaxed` are the evidence to read after the run.

For es/fr the streaming builder probes `limit * POOL_MULTIPLIER` (8x) candidates before it balances, so the scale-up probes 64000 of the 225494 Spanish candidates and then balances inside the duration-eligible subset.

## Provenance choices

- Corpus, license (CC-BY-4.0), URL and seed (0) are unchanged from the proof. The shard is reproducible from the corpus bytes and the seed, exactly as the proof shard was.
- The builder is not a knob in the kernel: the embedded `training/shardprep.py` resolves it at run time through `should_use_reservoir` (corpus size against the kernel disk). The kernel logs the resolved builder in the `shard_spec` marker and writes it into the run record. This is the same decision point the shard-build kernel uses, and it means a pushed kernel cannot disagree with the module it carries.
- Consequence for German: the de proof kernel previously hard-coded the download builder, which cannot work there (29 GB does not fit the 21 GB disk). It now resolves to the reservoir builder, so the German proof kernel is runnable for the first time. This is the one behavior change in the proof artifacts; es/fr/ko change only in comments and in the extra run-record fields.
- The scale-up shard is NOT the proof shard plus more. The reservoir's sample depends on its capacity, so an 8000-clip reservoir sample and the 320-clip proof sample are different draws, and the streaming builder's pool is 8x the limit instead of 8x 320. The scale-up shard is a new artifact with its own manifest and its own provenance sidecar; the proof shards stay where they are.
- The manifest schema is unchanged (`path`, `duration`, `transcript`, `speaker`). The scale-up manifests will carry the `speaker` field even where the committed es/fr proof manifests do not: those two were built before the field existed.
- The shard's provenance sidecar (`shard_manifest.provenance.json`) now travels with the run, so the corpus, license, seed, clip count, builder, and the balance numbers are collectable from the Kaggle output.
- Nothing audio is committed. At 8000 clips the manifest is about 1.9 MB (240 bytes per row, measured on the proof manifests) and the audio is 387 MB per language. The manifest is the artifact to commit after a run, if at all; the audio is not.

## What is committed

- `ops/kaggle/es_train/assemble.py`: the variant model (`proof`, `scaleup`), per-language scale-up clip counts, the separate kernel slug, and the scale-up build directory.
- `ops/kaggle/es_train/kernel_template.py`: the shard limit, the training length, the wall backstop and the completeness thresholds are variant knobs; the builder is resolved at run time.
- `ops/kaggle/<lang>_train/build-scaleup/` for es, fr, de: the assembled kernels (the pushed artifacts).
- `ops/kaggle/<lang>_train/build/` for es, fr, de, ko: regenerated, because the template changed. es/fr/ko are behavior-identical to the pushed proof kernels; de gains the reservoir builder.

Korean is out of scope: no scale-up variant exists for it, and asking for one is an error rather than a silently proof-sized kernel.

## Risks and open items

- GPU-shape RAM is unmeasured. The German reservoir needs about 1.7 GB; the CPU session measured 31.3 GB.
- Alignment throughput is measured on 320 clips only. If it degrades, alignment is the stage that eats the session, not the training (the training has its own 6 h backstop).
- The Mimi latent precompute cost and size at 8000 clips are unmeasured. The proof run's latent precompute was inside the 500-step training leg, so its cost is bounded by that leg's 604 s.
- The French candidate count is unmeasured; a much thinner French pool would show up as a relaxed balance cap or a build failure, not as a short shard.
- The 20-40 h band is a planning range, not a target the corpora promise. German's usable pool (275 h) is the binding one.
- Follow-up (from the balance doc, still open): the shard validator still labels "clips per book" as `speaker_diversity`. It should be corrected with the next shard rebuild, and the scale-up run is the next rebuild.
