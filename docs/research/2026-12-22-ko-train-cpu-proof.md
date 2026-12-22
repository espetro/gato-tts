# ko train kernel: CPU proofs of the two novel behaviors

Date: 2026-12-22. Scope: close the two execution-unproven gaps flagged in
`docs/research/2026-12-22-ko-student-prerequisites.md` before the ko train
kernel is pushed to Kaggle. Both proofs ran the real upstream code paths on
CPU against the pinned fork (`~/.cache/tiny-tts/pocket-tts-fork`, rev
796abfa) and are pinned as tests in `training/tests/test_ko_cpu_proof.py`.

## Verdict: both proofs PASS

### 1. `reset_text_embedding` warm-start (builders.py:199-220)

Harness: a tmp overlay of the pinned fork (`training/` + `pocket_tts/` +
our `training/` modules + `training/assets/`), the same layout the Kaggle
kernel assembles. The overlay's `pocket_tts/config/english.yaml` got the
kernel's `weights_path` mirror rewrite (kernel_template.py:163-191) so the
gated `kyutai/pocket-tts` URL resolves to the byte-identical public twin,
then `build_ko_finetune_args` produced the real TrainArgs and
`modules.builders.build_models(args)` ran end to end on CPU.

Donor weights: `kyutai/pocket-tts-without-voice-cloning` `languages/english/
model.safetensors` @ `a7056f50` (219 MB, the mirror twin of the gated file).

Observed:

- `build_models` returned `TrainableTTS` + Mimi + Config with no assert
  firing; the `missing <= dropped` strict-load check held.
- `flow_lm.conditioner.embed.weight` has shape `[4001, 1024]` (n_bins 4000
  + 1) and is NOT equal or allclose to the donor tensor: the embedding was
  re-initialized from scratch as intended.
- All other `flow_lm.*` tensors (126 keys) are bit-identical (`torch.equal`
  after fp32 cast; donor file stores bf16) to the safetensors: the warm
  start landed intact.
- `model.flow_lm.conditioner.tokenizer` is a `JsonTokenizer` loaded from
  the embedded `ko_tokenizer.json`; `encode("안녕하세요")` returns 6 ids,
  max 3999 (< 4001), so hangul text reaches the embedding table the reset
  just re-initialized.

### 2. kresnik hangul alignment on real zeroth audio

Audio: three real clips byte-range harvested from
`zeroth_korean.tar.gz` (OpenSLR-40, 10.34 GB, honors Range requests):
`curl -r 0-60000000`, stream-decompressed until the members appeared.
Members `test_data_01/003/149/149_003_{0995,1013,1969}.flac` plus their
transcript lines from `149_003.trans.txt`. FLAC 16 kHz mono, durations
6.2-10.8 s. The clips are committed as fixtures under
`training/tests/fixtures/ko_zeroth/` with `SOURCE.md` (zeroth-korean is
CC BY 4.0, accepted-with-attribution in the provenance register).

Aligner: the real `python -m training.scripts.align_data` from the pinned
fork, `--device cpu --model kresnik/wav2vec2-large-xlsr-korean`, manifest
of the three clips with their transcripts.

Model download: `kresnik/wav2vec2-large-xlsr-korean` is 1.27 GB
(`pytorch_model.bin`) plus `model.safetensors` (~1.27 GB) in the same repo;
`snapshot_download` pulled both before an unrelated xet writer error on a
training-only file (`optimizer.pt`). All inference files
(`config.json`, `vocab.json`, `tokenizer_config.json`,
`preprocessor_config.json`, weights) are complete in the HF cache and the
aligner ran with `HF_HUB_OFFLINE=1`. This is the largest single download
this proof needed; it is a one-time cache fill, not training compute, and
it is exactly the file set the Kaggle kernel fetches on GPU.

Observed:

```
align: 100%|...| ok=3, skipped=0
[22-12 23:26:53 INFO align] done: 3 aligned, 0 skipped
```

- 3/3 utterances aligned, zero skips: no "no alignable words" drops, so
  every transcript's hangul syllables were inside the kresnik vocab
  (the static 100% coverage claim now has an execution check).
- Word boundaries are non-empty and well-formed: 19, 11 and 20 words per
  clip; starts monotonic, every `end > start`, last `end` lands at the
  clip duration (7.88 s, 6.22 s, 10.83 s). Example: `149_003_0995` opens
  `이천 0.00-0.04, 년만 0.12-0.16, 해도 0.26-0.40, 가구주의 0.50-0.92`.

## What this does NOT prove

- The Kaggle kernel itself: CUDA alignment path, `--device cuda` batching,
  dataloader throughput on the full shard, and whether 3000 steps of
  cross-language fine-tuning actually learns Korean. That is what the
  kernel run is for.
- Alignment quality beyond "boundaries exist and are sane": no one listened
  to the boundaries; the MOS/pilot eval decides quality.

## Re-running

```
.venv/bin/pytest training/tests/test_ko_cpu_proof.py -x -q
```

Both tests skip (not fail) when the weights are absent from the HF cache:
english donor via `try_to_load_from_cache` on the pinned revision, kresnik
via `pytorch_model.bin`/`model.safetensors`. Fetch commands:

```
.venv/bin/python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('kyutai/pocket-tts-without-voice-cloning', \
'languages/english/model.safetensors', \
revision='a7056f505a4a8ca72d8b5fb1440071d6f1a35739')"
.venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('kresnik/wav2vec2-large-xlsr-korean', \
allow_patterns=['*.json','*.config','*.safetensors','*.bin','*.model'])"
```
