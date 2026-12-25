# Data logistics design: VPS staging, compression, HF dataset home

User directive 2026-12-24. Status: design + arithmetic verified; open measurements listed at the end.

## The arithmetic that inverts the problem

Admitted-corpus sizes at training-form encoding (opus mono, 24-32 kbps — the
mimi input path is 24 kHz mono, so anything beyond 32 kbps mono is waste):

| admitted hours | 24 kbps | 32 kbps |
|---|---|---|
| 80 h (es scale floor) | 0.9 GB | 1.2 GB |
| 200 h | 2.2 GB | 2.9 GB |
| 500 h (both languages, generous) | 5.4 GB | 7.2 GB |

Raw windowed candidates pre-admission (~3x the admitted mass at 33% strict
yield, plus window padding) for a 500 h target: ~22 GB. The 255 GB of source
tars is *streamed, never stored* — that was already the pipeline design.

Consequences:

1. **Local disk (130 GB free) was never the binding constraint.** Even the
   full candidate mass fits ten times over. The final corpus is single-digit GB.
2. **Compression for cloud transfer is a solved non-issue** if — and only if —
   clips are transcoded at extraction time. 7 GB transfers in minutes on any
   venue uplink. zstd on top of opus payloads gains ~nothing (already entropy-coded);
   it is still free wins on manifests/jsonl and worth enabling in tar containers.
3. **The compression decision IS the transcode decision**: extraction outputs
   opus mono 24-32 kbps at 24 kHz directly (one ffmpeg invocation, no wav
   intermediate). Source webm is typically 48 kHz stereo opus at 96-128 kbps,
   so this is a 4-5x reduction with zero training-relevant information loss.
   The bitrate floor question (does 24 vs 32 kbps measurably affect mimi
   encoding quality?) is an open measurement — cheap to run locally, see below.

## Where the VPS actually helps

Not storage. The VPS value proposition is exactly two things:

1. **A clean IP for HF CDN egress.** The egress allowance that actually
   constrains YODAS streaming is per-IP for anonymous access; Kaggle/Colab
   egress IPs are crowded and shared. A VPS IP is unpolluted, and with an
   authenticated free-tier HF token the allowance is per-user anyway.
2. **Always-on unattended running.** No thermal throttle (the Air), no 9-12 h
   session cap (Kaggle). 30 tars at sustained streaming is multi-day work;
   an unattended small box is the natural venue for it.

## Division-of-labor options

| | A: VPS end-to-end | B: VPS harvest, admission later | C: no VPS |
|---|---|---|---|
| VPS work | stream, cut, realign (ASR), admit, upload ~1-7 GB | stream, cut windowed candidates, upload ~22 GB | — |
| VPS needs | transcribe.cpp x86_64 cpu-vulkan build exists (v0.6.0 verified); RTF on unknown VPS CPU is THE open measurement | ffmpeg only — trivial | — |
| downstream | nothing — corpus is final | realign+admit at consumption (Kaggle kernel or local MPS; 1500 windowed hours at 29x realtime MPS ≈ 52 h — too slow local, so Kaggle) | Kaggle does everything (already designed: per-tar checkpointing) |
| failure modes | VPS CPU too slow → pipeline duration balloons | re-streaming never needed (candidates persisted); admission params can be re-tuned without re-download — a real advantage | HF egress throttling on crowded Kaggle IPs |

**Recommendation: B is the robust default.** Persisting windowed candidates
decouples acquisition (network-bound, VPS-shaped) from admission (CPU-bound,
parameter-tunable, Kaggle/local-shaped). Re-tuning admission thresholds —
which the calibration milestone explicitly requires — must never force a
re-download of 255 GB. Option A becomes attractive only if the VPS CPU
measures fast enough that end-to-end is single-pass; measure before choosing.
Option C is the fallback if the VPS turns out unsuitable.

## HF dataset as the corpus home

- One private-then-public dataset repo per language pair, versioned by git:
  `tiny-tts/corpus-es-v1` layout as webdataset-style tars (opus clips +
  manifest.jsonl slices + admission report sidecar per clip batch).
- Provenance: every clip row carries video_id, caption span, realign
  coverage, admission lane scores — the lattice output is part of the corpus,
  not a byproduct. This is what makes re-admission with retuned thresholds a
  pure metadata operation for borderline clips.
- License posture: YODAS v3 is CC-BY-4.0, so the derived corpus carries
  attribution machinery (NOTICE file in the repo, per project policy).
- Upload path: `huggingface_hub.upload_folder` with periodic commits from the
  VPS; resumable, checksummed.

## Open measurements (ordered)

1. VPS specs: CPU cores, RAM, disk, monthly bandwidth cap — needed before any
   option choice. (Question to user, non-blocking.)
2. transcribe.cpp RTF on the VPS x86 CPU with the q8_0 ultra model — one
   10-minute test once specs are known.
3. Opus bitrate floor: encode a validation set at 24 vs 32 kbps, mimi-encode
   both, compare latent reconstruction — decides the final encoding. The
   rehearsal surfaced a second dimension: harvest encodes once and consume
   trims-and-re-encodes, so training clips are TWO opus generations removed
   from the source. The measurement must therefore compare single- vs
   double-generation chains at each bitrate; if double-generation loss is
   audible in the mimi latents, harvest moves to 48 kbps (21.6 MB/h — still
   cheap) or the consume trim switches to frame-aligned cutting without
   re-encode.
4. HF egress behavior under sustained streaming from a clean IP with an
   authenticated free token — measured by the first real tar pull, trivially.


## Rehearsal measurements (2026-12-24, es tar 0000, 200 MB slice)

First harvest rehearsal validated the arithmetic:

- 141 windowed candidates from 15 videos in 0.2 GB of tar stream;
  ~705 candidates and ~4.8 windowed hours per GB of tar. One full 8.5 GB tar
  therefore yields roughly 6000 candidates / 41 windowed hours at ~590 MB of
  persisted storage; 30 tars project to ~18 GB of candidates — slightly better
  than the 22 GB estimate above.
- Persisted encoding measures exactly the 32 kbps design point: 14.4 MB/hour
  windowed, no container waste.
- Window padding inflates duration ~44% over tight captions (26.3 s window vs
  18.3 s caption on the sample row) — the price of never re-downloading, and
  the reason the realign stage is a consumption-time operation.

## Addendum 2026-12-24: storage lifecycle policy (measured)

Measured per-tar footprint on the full es-0000 consume: input ~425 MB windowed opus -> ~2.6 GB tight-clip flac (lossless 24 kHz mono is ~86 MB/h vs 14.4 MB/h for opus-32k, a 6x expansion) + ~100 MB latents. Sandisk has <10 GB free, so the multi-language plan (3 tars x 3 languages) cannot hold all intermediate forms simultaneously. Policy:

1. **Opus harvest windows are the canonical stored form** (small, portable, persist to VPS/HF). Flac clips and latents are disposable pipeline intermediates, regenerable from opus in ~1 h per tar on the Mac.
2. Process serially: consume one tar, train on it, then delete its flac + latents before the next tar's consume. Never hold more than one tar's flac at a time.
3. sphn opus support re-verified absent in moshi 0.2.13 ("unsupported codec" on read) — the flac training form stands. If a future moshi build enables symphonia's opus feature, the 6x expansion vanishes and this policy can be revisited.
4. Long-term persistence target remains an HF dataset home (design above); VPS disk (30 GB) covers the harvest queue in the meantime.

## Addendum 2026-12-25: second volume relaxes the serial lifecycle

KeVagiBe (119 GB, HFS+) mounted and designated for pipeline staging: all
harvest shards rsync there (harvest-<lang>-<tar>-full/), and consume outputs
for new shards should target it as well. The train-then-delete discipline is
no longer capacity-forced, but opus remains the canonical stored form and
flac/latents regenerable intermediates — that part of the policy is cost
hygiene, not just capacity.
