# Distillation pipeline design for per-language shard training

2026-12-22. Design doc (no implementation). Question: how does tiny-tts get from the existing es shard (320 clips, `ops/kaggle/shard_kernel/out-es-v2/`) to a per-language shard training pipeline that generalizes to fr/de/ko and later to MoE, given the pinned pocket-tts fork (`~/.cache/tiny-tts/pocket-tts-fork`, kyutai-labs/pocket-tts at `796abfa`, see `training/pocket.py:36-37`) and the dual-track codec decision (`docs/decisions.md`, 2026-12-22 codec architecture entry)?

Inputs: fork source at the pin (all upstream citations below are `file:line` into that checkout), the Qwen3-TTS-Tokenizer recon (`docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`), the codec license audit, the pilot glue (`training/pocket.py`), the shard builder (`training/shardprep.py`), and the eval harness (`eval/ttseval`). Pilot v6 measurements (fp16 steps/s, VRAM at batch 8 on T4) are NOT in yet; every cost claim here is parameter-shaped, to be instantiated when the pilot lands.

## 1. What upstream pocket training consumes and produces

### Consumes

Training consumes a jsonl manifest, one JSON object per line, `{"path", "duration", "transcript"}` (`training/dataloader/types.py:1-7`, `training/dataloader/types.py:18-26`). Optional fields per the type are `words` (aligner output) and `latents_file` (precomputed-latents rows) (`types.py:23-25`), but execution proved `words` is effectively MANDATORY: pilot v6 died with `UnalignedEntry: no word alignments; run training/scripts/align_data.py first` (loader.py:153) — correction added post-publication 2026-12-22 eve. align_data.py is upstream's CTC wav2vec2 forced aligner, per-language swappable via --model. Audio is loaded with soundfile and resampled to the Mimi sample rate (24 kHz) if needed (`training/dataloader/audio.py:22-28`), so 16 kHz MLS opus clips are fine. Each training row is one utterance cropped to `max_duration_sec`, tokenized with the config's text tokenizer, plus a voice prompt drawn as a word-boundary prefix window from the same recording (`training/dataloader/loader.py:200-230`, `training/args.py:20-25`).

`build_models` (`training/modules/builders.py:146-237`) assembles three things from a model config (e.g. `pocket_tts/config/spanish.yaml`):

1. The FlowLM: a causal transformer (the released configs are 6 layers, d_model 1024, 16 heads, `spanish.yaml:27-32`) with a lookup-table text conditioner (n_bins 4000, `spanish.yaml:33-37`), a learned `speaker_proj_weight`, a per-frame sampler head `flow_net` (6-layer MLP, dim 512, `spanish.yaml:24-26`), an EOS head, and latent-normalization buffers `emb_mean`/`emb_std`. The head shape depends on the flow objective: LSD has 2 time conditions and keeps the stock head (`builders.py:159-170`).
2. The Mimi codec, built from the same config and always loaded from `weights_path`, which the code requires (`builders.py:172-183`), then frozen: `mimi.eval()`, `disable_grad(mimi)` (`builders.py:228-230`). Mimi is 24 kHz in, 12.5 frames/s, 32-dim latents (`spanish.yaml:40-75`).
3. The flow objective module (`builders.py:159`), `LSD` by default (`training/modules/samplers.py:66-171`).

Per step, the loader batch is Mimi-encoded under `no_grad` into latents and voice-prompt latents (`training/dataloader/encode.py:15-49`), normalized by `emb_mean`/`emb_std`, and run through `TrainableTTS.forward` (`training/modules/model.py:85-156`). The loss is `flow_loss + eos_loss_weight * eos_loss` (`model.py:151`). The flow loss calls the frozen-in-place head `flow_net(z, s, t, x_t)` against noise-to-latent targets (`model.py:133-149`); the EOS loss is a softplus binary loss on the first invalid frame (`model.py:124-131`).

Frozen vs trained, in a plain (non-distillation) run: only Mimi is frozen. Everything in the FlowLM trains, including the head, EOS head, text table (no weight decay on it, `training/train_utils.py:241-243`), and LSD's own learned uncertainty net `w_s_t` (`samplers.py:105-108`). The optimizer is Muon on backbone 2D weights plus AdamW on the rest by default (`train_utils.py:238-332`), AdamW as an option.

Latent stats: `stats_ema_steps > 0` re-estimates `emb_mean`/`emb_std` by EMA over the first N steps (`model.py:49-55`, `args.py:180-183`). This matters when warm-starting: the pretrained stats match the pretrained head's calibration, and the released finetune config keeps re-estimating for 1000 steps (`training/configs/finetune.yaml`), while a teacher-cache run must keep them fixed (`args.py:284-286`).

### Produces

`save_checkpoint` (`training/checkpointing.py:63-98`) writes, per checkpoint:

- `checkpoint_XXXXXXXX.pt`: `{"step", "model": TrainableTTS.state_dict(), "ema": EMA shadow}` (`checkpointing.py:75-83`). The state dict is `flow_lm.*` (backbone, conditioner table, head, EOS head, `speaker_proj_weight`, stats buffers) plus `flow.w_s_t.*` for LSD. The EMA shadow tracks exactly the parameters that required grad (`checkpointing.py:21-27`), so frozen-parts runs save smaller shadows.
- `optim_XXXXXXXX.pt` sidecar with the optimizer state, kept only for the newest checkpoint (`checkpointing.py:84-96`).
- `model.safetensors` in the released pocket-tts format: `flow_lm.*` (EMA-overlaid when an EMA exists) plus `mimi.*` (`checkpointing.py:132-146`). This file is directly loadable by pocket-tts inference via a config's `weights_path`, which is the export path into `eval/ttseval/synth/pocket_adapter.py` and, later, the shipping chain.

The training loop logs loss metrics to a jsonl progress log, synthesizes `sample_sentences` to wav every `sample_freq` steps from the raw weights (`training/train.py:380`, `training/train_utils.py:127-163`), runs validation on `valid_jsonl` (`train.py:383-386`), and updates the EMA every step (`train.py:315-316`).

### Warm-start shapes: what works and what breaks

All released per-language configs are architecturally identical (6 layers, d1024, same Mimi, same head shape; the configs differ only in weights, tokenizer, and `replace_characters`, verified by diffing `pocket_tts/config/spanish.yaml` against `english.yaml`). So:

- Spanish shard from the released Spanish weights: `model_config: pocket_tts/config/spanish.yaml`, `start_from_pretrained: true` (`builders.py:199-220`). Nothing breaks mechanically. This is exactly the upstream `finetune.yaml` recipe (same-language fine-tune, `training/configs/finetune.yaml`).
- Any shard from a different language's weights: same but `reset_text_embedding: true` (`builders.py:204-207`, `args.py:162-165`), because the text table is indexed by a language-specific tokenizer and its rows are vocab-size-shaped; without the reset the strict load fails on the embedding shape. Upstream's `finetune_language.yaml` is the reference (Czech from English weights, `training/configs/finetune_language.yaml`), and upstream `train_tokenizer.py` fits a new-language sentencepiece tokenizer to any manifest's transcripts (`training/scripts/train_tokenizer.py:1-30`).

The honest caveat for a pipeline proof: warm-starting from a fully trained Spanish model means run quality is dominated by the pretrained weights, not by the 320-clip shard, and the eval comparison must baseline against those same released weights through the harness, or the run proves nothing about the pipeline.

## 2. Student-shape options for a tiny per-language shard

### (a) Fine-tune the full released variant

Supported out of the box: `finetune.yaml` (same language) and `finetune_language.yaml` (cross-language with `reset_text_embedding`). Needs only audio + transcripts. Cost driver: full 6L d1024 FlowLM plus head and EOS head all update. Upstream reference points: the Czech fine-tune hit 12% WER by 10k steps where a scratch run was still at 46% (`finetune_language.yaml:1-4`); the same-language recipe uses lr 2e-5 and muon 5e-4, a tenth of the scratch rates (`finetune.yaml:19-23`). Nothing in our glue needs new code: `training/pocket.py` already builds TrainArgs for exactly this stack, and the only deltas from the pilot TrainArgs are values (model_config, start_from_pretrained, precompute, steps, lr), not structure (`training/pocket.py:120-159`).

### (b) Width/depth-reduced FlowLM trained from scratch (or seeded)

Depth reduction is a config override: `model_overrides: {"flow_lm.transformer.num_layers": N}` (`builders.py:31-51`, used by `scratch.yaml` and `depth_distill.yaml`). Width reduction is supported two ways: `training/scripts/shrink_checkpoint.py` seeds a narrower architecture from a wider checkpoint (fewer heads via `narrow_attention`, `shrink_checkpoint.py:77-106`; d_model cuts along configured axes, `shrink_checkpoint.py:109-120`; CLI at `shrink_checkpoint.py:1-23`), and upstream ships released small English models (18.2M, 6.9M, 1.9M parameters including decoder, selected via `english_18m_2026-10.yaml` etc., fork `README.md:57`; the 6.9M model is 8 layers d224 with z_dim 64 and a rank-64 text table, `pocket_tts/config/english_7m_2026-10.yaml`). Needs only audio + transcripts.

What breaks / needs new code: nothing mechanical for training a narrow model from a config, but (1) the per-language released configs are all full-width, so a small Spanish student needs either a new local config file (a fork-overlay config, one path per `builders.py:31-51`) or runtime `model_overrides`; (2) training small from scratch inherits the scratch cost curve (see section 6) and upstream's explicit warning that a direct 6-layer scratch run is worse than the two-step teacher recipe (`training/README.md:149-159`). Seeding a narrow student from a wide teacher is the upstream-blessed shortcut (`shrink_checkpoint.py:1-6`) but converges onto option (c)'s machinery.

### (c) Distillation from a teacher

Two very different shapes, and the design must keep them separate:

1. Pocket-space latent distillation (upstream-native). `distill_cfg_coef > 0` turns training into regressing the student's backbone output z onto a frozen teacher's guidance-combined z (`builders.py:54-128`, `model.py:111-122`, `model.py:158-175`), with the head, EOS head, and flow objective frozen (`builders.py:116-128`). The teacher is either a frozen copy of the student itself (CFG baking, requires `start_from_pretrained`) or a deeper model named by `distill_teacher_config`/`distill_teacher_weights` (`builders.py:72-103`, `args.py:216-227`), optionally seeded into the student by `shrink`/`shrink_width` (`builders.py:85-99`). Data needed: the same audio + transcripts rows; the teacher runs teacher-forced forwards on them, no audio synthesis. `training/scripts/build_teacher_cache.py` precomputes the guided targets once (~3.3x faster steps, `training/README.md:213-216`, `build_teacher_cache.py:1-17`), which is the Kaggle-friendly shape since the student then trains at 27.5 steps/s vs 8.4 on one H100 and tiny VRAM (`training/README.md:213-216`). Fully supported: zero new training code, one data-generation script run.
2. Cross-codec distillation from Qwen3-TTS (data generation, new code). A Qwen3-TTS teacher synthesizes audio in the target language; a pocket-space student trains on Mimi-encoded latents of that audio. Upstream tooling does NOT support this: the loader consumes audio files and transcripts, and the teacher hooks above only read a pocket teacher's z. The new code is a data-generation lane: synthesize with the pinned `qwen-tts` 0.1.1 package (`generate_custom_voice`, `generate_voice_clone`; package layout in the recon venv at `qwen_tts/inference/qwen3_tts_model.py:470,732`), write audio + transcripts into the upstream manifest schema, then run stock training. That glue is small and reuses `shardprep`'s manifest writer shape (`training/shardprep.py:252-265`), but it is new code plus a provenance review of synthetic-data licensing (Apache-2.0 teacher outputs) before anything trains. It also has no logits/latent-matching option at all: Qwen3-TTS's internal z and Mimi latents live in unrelated spaces, so matching would require a learned projection (research code, not training glue). Data generation is the only honest cross-codec distillation shape.

## 3. LSD: what "distillation" means here

LSD's self-distillation term is entirely self-contained: the (s to t) jump of the model's own head must match the instantaneous flow at the endpoint, computed with a jvp through the head and (in the default "minimal" stopgrad) a direct dependence kept differentiable (`samplers.py:119-168`). The code says so explicitly: this is "unrelated to the CFG/depth distillation against a teacher, which logs distill_loss" (`samplers.py:136-137`). Base pocket training therefore needs NO teacher inference at all: audio + transcripts + frozen Mimi are sufficient, and the LSD term runs on the model's own parameters.

Consequence for our vocabulary: "distillation" in this project must always be qualified. LSD self-distillation is on in every run and needs nothing. Teacher distillation is a separate axis with two shapes: latent matching against a pocket-space teacher (section 2c-1; the teacher only does teacher-forced forwards, cacheable, never synthesizes) and data generation from a cross-codec teacher (section 2c-2; the teacher only synthesizes, and the student never sees the teacher's internals). For the Qwen3 code-space strategic track (`docs/decisions.md`, dual-track entry), the shipping-codec side has a third shape from the recon doc: a tiny decoder distilled from the stock Qwen3-TTS-Tokenizer decoder's waveform outputs (`docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`, section 6). That is decoder distillation, orthogonal to acoustic-model training, and equally data-generation-shaped.

## 4. Data flow for the es shard as it exists

The shard is 320 MLS-es clips (CC-BY-4.0, OpenSLR-94), 10-12 s each, about 59 minutes of single-narrator book-style read speech, opus 16 kHz, with per-clip transcripts, in the exact upstream manifest schema (`ops/kaggle/shard_kernel/out-es-v2/shard/shard_manifest.jsonl`, `run_summary.json`, `training/shardprep.py:252-265`). Upstream acceptance:

- Manifest schema: matches `types.py:18-26` exactly (extra provenance sidecar is inert).
- Audio: opus loads through soundfile and resamples to 24 kHz (`audio.py:22-28`).
- Loader sizing: `check_manifest_sizes` fails fast if a loader shard cannot fill its buckets; with 320 rows, `loader_procs: 3`, `num_bucket_batches: 5`, `batch_size: 8`: 320 // 3 = 106 >= 40, OK (`train_utils.py:335-372`).
- Latents: either on-the-fly encoding per batch (`encode.py:24-49`) or one-time precompute into `shard_manifest_latents.jsonl`, keyed by a hash of Mimi's encode weights so stale caches are detected (`train_utils.py:166-235`). For 59 minutes of audio the precompute is minutes, not the ~50 min per 2000 h that upstream cites (`training/README.md:173-184`); either path works, precompute is the upstream default (`args.py:42-45`) and the cheaper steady state.
- Voice prompts come from the same recording as the target (`loader.py:200-230`), so a single-narrator book shard is well-shaped for the voice-prompt mechanism.

Is 320 clips enough? For what, is the honest answer. Upstream's floor statements: 100 hours is a minimum to get something working, 1000+ hours for a strong model (`training/README.md:132`), and the reference recipe measures quality transitions in tens of thousands of steps on hundreds to thousands of hours (`training/README.md:164-186`, `scratch.yaml` header comments). At 320 rows and effective batch 64, one epoch is 5 optimizer steps; a 2000-step proof run is ~400 epochs and will overfit the shard hard. That is fine for its actual purpose: prove manifest-to-checkpoint-to-harness, watch loss and grad-norm behave, produce eval rows. It cannot demonstrate shard-scale quality, and any quality claim from it would be false evidence. Fine-tuning from the released Spanish weights (option 2a) additionally means the acoustic and linguistic prior comes from the pretrained model, which is the right choice for a pipeline proof precisely because it removes data scale from the critical path; it is the wrong choice if the question is "is 59 minutes enough to train Spanish TTS", which nobody should ask of this shard.

## 5. Korean special case

No released pocket-tts Korean variant exists (fork `pocket_tts/config/` has es/fr/de/it/nl/pt configs only; English plus those languages). Two sketches:

A. Korean FlowLM in pocket space, from scratch. Config: any released config supplies Mimi + architecture; fit a Korean tokenizer with `train_tokenizer.py` on Zeroth-Korean transcripts (51.6 h train, CC-BY-4.0, OpenSLR-40, anonymous HTTPS, already in the corpus registry, `training/shardprep.py:107-117`); override `lookup_table.tokenizer_path` (`finetune_language.yaml:6-11` shape but with `start_from_pretrained: false`). Cost reality: the scratch reference is 400k steps at effective batch 64 to reach the quality transition (`scratch.yaml` header, `training/README.md:164-167`), which does not fit a 30 GPU-h/week budget (section 6). A reduced proof run (a few k steps) produces babble-grade Korean and only proves the tokenizer/data path. Honest verdict: viable only as a data/tokenizer proof; not a quality path.

B. Korean student distilled from Qwen3-TTS teacher outputs (data generation). Qwen3-TTS (Apache-2.0) covers Korean, and the teacher lanes in flight measure exactly its per-language quality (`docs/decisions.md`, dual-track entry gate 4). Shape: teacher synthesizes Korean audio from known transcripts (custom-voice cloning from a registered clean prompt voice, `qwen_tts/inference/qwen3_tts_model.py:732`), the pipeline Mimi-encodes the output and writes a training manifest, and a pocket-space FlowLM trains on it with either `start_from_pretrained: false` + Korean tokenizer, or warm-started cross-language with `reset_text_embedding` from the Spanish or English weights (`finetune_language.yaml`). Data needed: teacher outputs (audio + the transcripts they were generated from), not teacher logits; upstream tooling unchanged except the new synthesis-to-manifest lane from section 2c-2. MeloTTS is the fallback teacher with the same shape. Licensing is clean (Apache-2.0 teacher, CC-BY-4.0 corpus prompts) but the synthetic-audio register row and a provenance review are required before training (hard rule 2). Open risk carried from the decisions doc: if the teacher lanes disappoint per language, this path has no teacher worth distilling and Korean stays blocked until a Mimi-side teacher exists.

## 6. Cost model template

Inputs from the pilot when it lands: `s8` = median seconds per optimizer step at micro-batch 8 fp16 on T4 (plus its batch-8 VRAM), from `pilot_report.json` (`docs/training-pilot.md`). Upstream anchors to map from (H100, bf16, effective batch 64; our T4 numbers will be worse by a hardware factor the pilot measures):

- Scratch 24L teacher: 6.3 steps/s on 1 H100 at batch 64, 54 GiB, 200k steps in ~8.8 h (`training/README.md:173-184`). Quality transitions: WER drops from ~15k steps, 1% by ~50k; UTMOS rises to 150k+ (`training/README.md:164-167`). Four knobs gate the transition: lr 2e-4, effective batch >= 64, flow_batch_multiplier 4, lognormal t-sampling (`training/README.md:382-384`).
- Depth distillation (6L student, online teacher): 10.5 steps/s on 1 H100 at batch 64, 9.8 GiB (`training/README.md:186-192`); from a teacher cache 27.5 steps/s and 7.4 GiB (`training/README.md:213-216`). Parity by ~50k steps, sim/UTMOS climb to ~150k (`depth_distill.yaml` header comments).
- Language fine-tune: WER plateau by ~15k steps on 976 h (`finetune_language.yaml:36`); a pipeline proof needs far fewer (loss behaves, samples intelligible) but no upstream number exists for a proof-length run; use 2k-5k steps as the proof envelope, marked as an assumption.

Template (fill in s8 and VRAM8 from the pilot):

- Effective batch: `B_eff = batch_size x grad_accum_steps x world_size`. On one T4: batch 8, accum 8 gives B_eff 64, the upstream quality threshold (`args.py:169-171`); VRAM risk is at micro-batch 8, which the pilot measures.
- Wall hours for S optimizer steps: `H = S x grad_accum_steps x s8 / 3600` (accum replays the micro-step).
- Quota fraction: Kaggle budget is 30 GPU h/week (`docs/decisions.md`, 2026-12-21 venue entry); fraction = H / 30. Sanity anchor from upstream: the 6L student distill at cache speed does 200k steps in ~2 h on one H100 (`training/README.md:188-216`); on a T4 expect several times that, which is still a small fraction of a weekly quota for proof-length runs, while a from-scratch 400k-step teacher run at T4 speeds is multiple weeks and is ruled out by budget, matching section 5.
- Per-session wall limit: Kaggle GPU sessions have a wall-clock cap (historically 12 h); any run must checkpoint-resume across sessions (`docs/decisions.md` batch-execution notes). Verify the current cap before scheduling; the pilot's kill-resume drill exists to prove the resume path (`docs/training-pilot.md`).

Worked placeholders (numbers in angle brackets are pilot-shaped, not measured): a 3000-step es proof fine-tune at B_eff 64 costs `3000 x 8 x <s8> / 3600` h; if s8 is ~1.5-3 s (T4 fp16 vs the H100's 0.095 s at batch 64, scaled by batch and hardware), that is 10-20 GPU h, roughly a third to two thirds of the weekly quota, plus a one-time latent precompute of minutes. A 50k-step cache-distilled student would be ~10x that and must span sessions. These ranges exist only to size the envelope; the pilot replaces them.

## 7. Recommended first-shard-training-es configuration

Concrete, minimal, and justified by the sections above.

What runs: an upstream-native same-language fine-tune of the released Spanish pocket-tts weights on the existing es shard, executed by the existing glue (`training/pocket.py` backend) on Kaggle batch, fp16 + GradScaler per our dtype policy (deviation already in the glue, `training/pocket.py:17-23`).

Config values (TrainArgs deltas from the pilot builder, `training/pocket.py:120-159`):

- `model_config: pocket_tts/config/spanish.yaml`; `start_from_pretrained: true`; no `reset_text_embedding` (tokenizer is the released Spanish one).
- `PILOT_MODEL_OVERRIDES` stays empty: released 6L d1024 architecture unmodified, so pilot steps/s and VRAM apply verbatim to this run (`training/pocket.py:40-43`).
- `data.train_jsonl / valid_jsonl`: `shard_manifest.jsonl` (valid on the same 320 rows; a separate split buys nothing at this scale and upstream needs valid rows to fill a batch, `train_utils.py:335-372`).
- `data.precompute: true`; latent precompute runs once in-kernel (`train_utils.py:166-235`).
- `data.max_duration_sec: 12.0` (clips are 10-12 s; cropping below that throws away target audio), `data.max_voice_prompt_sec: 5.0` (upstream finetune value, leaves >= 5 s of target per clip).
- `flow: lsd` with default kwargs (self-distilling term included; section 3), `flow_batch_multiplier: 4` and `eos_loss_weight: 0.1` per the upstream quality knobs (`training/README.md:382-384`).
- `text_dropout: 0.2`, `voice_dropout: 0.2` (upstream defaults, `args.py:178-179`).
- `optim: type muon, lr 2e-5, muon_lr 5e-4, schedule constant, warmup_steps 100` (the released same-language finetune recipe is lr 2e-5 / muon 5e-4 with warmup 1000 at 20k steps, `finetune.yaml:19-31`; warmup shortened to 100 because the proof run is 2k-5k steps; AdamW remains acceptable but Muon is the upstream default and the quality-recipe default, `args.py:68-73`).
- `batch_size: 8, grad_accum_steps: 8` (B_eff 64; micro-batch 8 is the pilot-measured point on T4; `args.py:169-171`).
- `stats_ema_steps: 0`: keep the pretrained `emb_mean`/`emb_std` (same Mimi codec, same language family); re-estimating on 59 single-narrator minutes would bias the normalization the frozen-calibrated head expects. (Upstream's finetune config re-estimates for 1000 steps on hundreds of hours; on this shard that is the wrong choice. Flagged as a judgment call, not upstream evidence.)
- `max_steps: 3000` (proof envelope, section 6 assumption), `ckpt_freq: 500`, `num_ckpt_keep: 3`, `ema_decay: 0.999`, `sample_sentences`: 3-5 hardtext-es utterances for the in-run ear check (`train.py:380`).
- `compile: false` on this first run (T4 + torch.compile warmup is a wash under a few hours, `args.py:187-190`); a later speed run can flip it.

Producing what artifact: `runs/<run>/model.safetensors` (flow_lm + mimi export, `checkpointing.py:132-146`), registered in `docs/provenance-register.md` as derived-from released Spanish weights (CC-BY-4.0, attribution inherited per the licensing directive) plus MLS-es CC-BY-4.0 data; the checkpoint and export ride back in the Kaggle working-directory artifact bundle like the pilot's.

Measured how: through `eval/ttseval` only (hard rule 1). The pocket adapter path exists (`eval/ttseval/synth/pocket_adapter.py`); add the exported safetensors as a registered synthesizer voice and run the `hardtext-es` suite (14 utterances, `eval/ttseval/suites/hardtext-es.jsonl`) plus, for the gate shape, a second independent ASR family (the m0 gate requires >= 2 ASR families, `eval/ttseval/gates/m0.json`). The decisive comparison is against the released Spanish weights themselves run through the same adapter and suite: the pipeline proof bar is "harness produces valid es rows for a training-produced checkpoint", and the regression bar is "not catastrophically worse than the pretrained weights on hardtext-es WER after 3000 steps of 59-minute fine-tuning", where catastrophic is a visible cliff, not a delta, at this data scale. Artifact bytes and RTF are recorded per the artifact gates. No scores are written by any path outside the harness.

Why this configuration: it uses only upstream-supported machinery (zero new training code), the smallest possible data delta (the shard as committed), the dtype/batch point the pilot measures, and it produces the exact artifact format the eval harness and the shipping chain already consume. It deliberately defers option (b) (small-shape students) and option (c) (latent distillation and Qwen3 data generation) until the pilot numbers land and the teacher lanes report, because both spend budget on shape questions the fine-tune proof does not answer.

## Uncertainties

- Pilot numbers are not in. Every hours/quota figure in section 6 is a placeholder envelope; s8 and VRAM8 must come from `pilot_report.json` before scheduling anything longer than the proof run.
- No upstream evidence exists for proof-length (2k-5k step) fine-tune behavior or for 59-minute shards; the 3000-step envelope and the "no stats EMA" call are judgment calls flagged as such.
- Kaggle's per-session wall-clock cap needs verification at scheduling time; the cost template assumes checkpoint-resume works across sessions, which only the pilot's kill-resume drill demonstrates on the real venue.
- Cross-codec (Qwen3) distillation is data-generation-shaped only; latent matching would need a learned projection that nobody has scoped. If the decoder-distillation floor probe (queued behind this work per the dual-track decision) fails, the strategic track narrows to teacher-data generation for acoustic models only.
- The `qwen-tts` 0.1.1 package pins transformers 4.57.3 and conflicts with the project venv; any teacher lane runs in the isolated remote-venv pattern from the recon (`docs/research/2026-12-22-qwen3-tts-tokenizer-recon.md`, section 1). Teacher quality per language is measured by lanes still in flight; section 5 sketch B inherits that gate.
