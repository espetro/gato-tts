# ko train kernel verification

Date: 2026-12-22. Scope: `ops/kaggle/ko_train/build` against the crash history and the shard-attachment wiring (e8a52e2). Static checks, local tests and the harvested ko shard only. No Kaggle run, no GPU path, no push.

## Verdict: PUSH-UNBLOCKED

One defect was fixed and the kernel reassembled. The open items below do not stop the push.

## Embedded modules

`kernel.py` equals `assemble.kernel_source("ko")` at HEAD, the metadata matches, and all seven training modules plus `assets/ko/ko_tokenizer.json` byte-match HEAD. `shardprep.py` changed during verification (8830551, fraction-aware pool). That commit's reassembly (a87c306) did not include ko_train; the reassembly here does. The 320-clip path stays on the legacy pool (`FRACTION_AWARE_MIN_LIMIT = 1000`), so the in-kernel fallback selects the same way as the harvested shard did.

## Shard attachment

Fixed: the kernel only probed `/kaggle/input/tiny-tts-shard-build-ko/{shard/,}` and said nothing when neither existed. The shard kernel log shows 7996 s spent on download before selection. Adding that to a 32400 s training budget, alignment and precompute leaves almost no margin in a 12 h session. The kernel now falls back to a recursive search for `shard_manifest.jsonl` under `/kaggle/input`, marks `shard_attach_missing` when nothing is found, and tries the next candidate after a rejected one. The same validation gate applies to whatever it finds.

Checked and fine: a manifest without clips, or with the wrong row count, is rejected before anything is copied. Symlinked clips are followed by both `is_file` and `copytree`, and a dangling one is rejected. The harvested shard is 36 MB with 320 flac clips, so the copy costs next to nothing. Its layout (`shard/{shard_manifest.jsonl, shard_manifest.provenance.json, clips/}`) is what the probe expects. Transcode, align and training all read `SHARD_DIR`, whichever source filled it. Zero-byte or truncated clips are not detected; they would fail in alignment.

## Cross-language training path

`ko-finetune` is an argparse choice and routes to `build_ko_finetune_args`, which sets `reset_text_embedding=True`, `start_from_pretrained=True` and the tokenizer override. The tokenizer is written to `<fork>/training/assets/ko/ko_tokenizer.json`, the path `ko_tokenizer_path()` resolves to. `config_extra` only feeds the run record, and the rendered kernel parses. Ear-check sentences are embedded from `hardtext-ko.jsonl` (numbers, dates, abbreviations) and written to `earcheck_sentences.txt` at run time; no language keeps a standalone file in the repo.

## Crash-history traps

All present: alignment and training run with `cwd=SHARD_DIR`, `model_config` is anchored at the fork, sample synthesis creates its directory, `config_summary` exists on the pocket backend, and transcode runs before align (a no-op for flac).

## Exit paths

On wall-budget exhaustion the pilot saves a checkpoint, exports `model.safetensors`, synthesizes samples, writes the report and exits 3. `publish_artifacts` copies the log, report, weights, samples, manifest and provenance. A failure in transcode or align leaves `bootstrap.log` and the markers, with no `run_summary.json`.

## Open items

1. ko cannot be evaluated yet. `ops/evaluate_es_train.sh <weights> ko` exits 2, and the pocket adapter has no ko mapping. Its derived config swaps only the weight paths, so ko also needs the tokenizer override on `english.yaml`. Harvest is complete for when that lane exists.
2. Resume after a budget exit is not wired. The template comment says to attach the run's own output, but `kernel_sources` lists only the shard kernel and nothing copies the old checkpoints in. A second run would start from step 0.
3. The mount path has not been observed on Kaggle. Check the `shard_source` marker early in the log; `in-kernel-build` means cancel and look, because that session is unlikely to finish.
4. `ops/kaggle/ko_datagen` and `ops/kaggle/pilot` builds went stale after 8830551. At the last check another lane had reassembled both in the working tree, uncommitted, and `ops/kaggle` passed 105 of 105 with those files in place.
