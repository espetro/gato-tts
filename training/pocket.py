"""Glue between the pilot loop and the pinned kyutai-labs/pocket-tts fork.

This module is the ONLY place the pilot touches upstream training code. The
fork is a git checkout of kyutai-labs/pocket-tts at an exact commit (pinned
below, recorded in docs/decisions.md); it is cloned at remote-venue bootstrap
and its repo root goes on sys.path, which is how upstream's own `training`
package and `pocket_tts` resolve. Our pilot modules are overlaid into the same
`training` package by the bootstrap (see ops/kaggle/pilot/assemble.py), so
upstream's absolute `from training.x import ...` imports keep working.

License boundary (docs/provenance-register.md): the Mimi codec weights loaded
by this glue (via the model config's weights_path) are CC-BY-4.0 and
research-only. The pilot is a measurement exercise; nothing it produces enters
a shipping chain. Milestone 2 real training is blocked until the codec audit
resolves (docs/decisions.md).

Upstream deviations applied here, per the stack doc's commodity-GPU controls:

- autocast dtype follows OUR compute-capability policy (training/dtypesel.py):
  upstream hard-codes bf16 autocast, which is ~4x slower on T4-class GPUs.
  fp16 on cc < 8 runs with a GradScaler; upstream has no scaler at all.
- everything else (model construction, flow loss, dataloader, optimizer)
  is upstream code called unmodified.

Two entry shapes build TrainArgs here: ``build_train_args`` (the venue
measurement pilot) and ``build_es_finetune_args`` (the first-shard es
fine-tune, design doc section 7). The es preset additionally tracks
upstream's EMA and exports the released pocket-tts safetensors format via
upstream's own checkpointing helpers; the pilot preset keeps its original
measurement shape (no EMA, no export).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

FORK_REPO = "https://github.com/kyutai-labs/pocket-tts"
FORK_PIN = "796abfa0037a4172e9334566b3cfbf6df8eec240"
# Consecutive GradScaler-skipped steps before a run is declared divergent.
MAX_NONFINITE_STREAK = 10
MIT_LICENSE_MARKER = "Permission is hereby granted, free of charge, to any"

# The measurement shape is the released 6-layer d1024 English architecture
# (pocket_tts/config/english.yaml at the pin), unmodified: the pilot measures
# the venue on the architecture real training will use.
PILOT_MODEL_OVERRIDES: dict[str, object] = {}

FORK_PATH_ENV = "POCKET_TTS_FORK"
DEFAULT_FORK_CACHE = Path.home() / ".cache" / "tiny-tts" / "pocket-tts-fork"

RESEARCH_ONLY_NOTE = (
    "Mimi codec weights are CC-BY-4.0 research-only "
    "(docs/provenance-register.md); pilot measurement use only."
)

# The frozen Mimi encoder (mimi.encoder.* + mimi.encoder_transformer.*, 42
# tensors, byte-identical across all released pocket-tts language files).
# kyutai/pocket-tts-without-voice-cloning — the repo the Kaggle kernels
# resolve tokenless — ships every one of these tensors ALL-ZERO (voice
# cloning stripped upstream). builders.py loads it strict=True, which accepts
# zeros, and export_pocket_safetensors dumps mimi.state_dict() verbatim, so
# a run that builds on the twin exports an artifact whose voice-prompt
# encoder is dead (es proof readout 2026-12-23: WER 0.99/1.0, root cause).
# The asset is the real encoder extracted from the gated kyutai/pocket-tts
# weights; provenance: training/assets/mimi_encoder.provenance.json.
MIMI_ENCODER_ASSET = Path(__file__).resolve().parent / "assets" / "mimi_encoder.safetensors"


def resolve_mimi_encoder_asset():
    """The transplant asset path, or None when nowhere resolvable.

    Repo checkouts carry the committed asset; Kaggle kernels cannot embed an
    18.5MB binary through the text embed channel, so the kernel metadata
    attaches the joqsocjoq/tiny-tts-mimi-encoder dataset instead. Kaggle
    mounts dataset sources at /kaggle/input/datasets/<user>/<slug>/ (probe-
    verified 2026-12-23, ops/kaggle attach-probe) — the exact prefix is
    version-dependent, so search recursively rather than hardcode it.
    """
    if MIMI_ENCODER_ASSET.exists():
        return MIMI_ENCODER_ASSET
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = sorted(kaggle_input.rglob("mimi_encoder.safetensors"))
        if matches:
            return matches[0]
    return None


def mimi_encoder_is_zero(mimi) -> bool:
    """True when every frozen encoder tensor is all-zero (the
    without-voice-cloning signature)."""
    import torch

    entries = [(k, v) for k, v in mimi.state_dict().items()
               if k.startswith("encoder")]
    return bool(entries) and all(
        not torch.count_nonzero(v).item() for _, v in entries)


def ensure_mimi_encoder(mimi) -> str:
    """Carry the real frozen encoder through training and export.

    If the loaded mimi is the zeroed twin, transplant the committed stock
    encoder tensors into the live module; the export then dumps real frozen
    weights and the artifact is self-contained. Raises ForkError loudly when
    the encoder is (still) zero — a training run must never ship a dead
    codec silently.
    """
    if not mimi_encoder_is_zero(mimi):
        return "intact"
    asset = resolve_mimi_encoder_asset()
    if asset is None:
        raise ForkError(
            f"mimi encoder is all-zero (voice-cloning-stripped twin weights) "
            f"and the transplant asset is missing everywhere (repo path {MIMI_ENCODER_ASSET}, Kaggle dataset attachment); "
            "extract it per training/assets/mimi_encoder.provenance.json"
        )
    import safetensors.torch

    blob = safetensors.torch.load_file(str(asset))
    incompatible = mimi.load_state_dict(blob, strict=False)
    if incompatible.unexpected_keys:
        raise ForkError(
            f"mimi encoder transplant has unexpected keys: "
            f"{incompatible.unexpected_keys[:5]}"
        )
    if mimi_encoder_is_zero(mimi):
        raise ForkError(
            "mimi encoder transplant did not take: encoder still all-zero"
        )
    return f"transplanted {len(blob)} encoder tensors from {asset.name}"


class ForkError(RuntimeError):
    """The pinned pocket-tts fork is missing, unpinned, or not the MIT repo."""


def resolve_fork(path: str | os.PathLike | None = None) -> Path:
    """Where the fork checkout lives: explicit arg, env var, or local cache."""
    candidate = path or os.environ.get(FORK_PATH_ENV) or DEFAULT_FORK_CACHE
    return Path(candidate).expanduser().resolve()


def validate_fork(path: Path) -> str:
    """Assert the checkout is the pinned upstream repo; return the short rev.

    Raises ForkError with the specific problem. Checks: checkout shape,
    git revision (when .git is present), and the MIT license text.
    """
    if not (path / "training" / "modules" / "builders.py").exists():
        raise ForkError(
            f"{path} does not look like the pocket-tts repo "
            "(training/modules/builders.py missing); clone it: "
            f"git clone {FORK_REPO} && git checkout {FORK_PIN}"
        )
    if (path / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=path, capture_output=True, text=True, timeout=30,
            )
        except Exception as error:  # pragma: no cover - git absent/broken
            raise ForkError(f"cannot run git in {path}: {error}") from error
        if out.returncode != 0 or not out.stdout.strip().startswith(FORK_PIN):
            raise ForkError(
                f"{path} is at {out.stdout.strip() or 'unknown'}, expected the "
                f"pinned fork {FORK_PIN}; run: git -C {path} fetch origin && "
                f"git -C {path} checkout {FORK_PIN}"
            )
    license_text = (path / "LICENSE").read_text(errors="replace")
    if MIT_LICENSE_MARKER not in license_text:
        raise ForkError(f"{path}/LICENSE does not contain the expected MIT text")
    return FORK_PIN[:12]


def load_fork_modules(path: Path) -> SimpleNamespace:
    """Import the fork's training modules. Requires fork deps installed.

    Adds the fork root to sys.path (idempotent) and returns the imported
    modules under short names. Only importable in an environment with the
    fork's runtime deps (torch, numpy>=2, pydantic, sentencepiece, ...).
    """
    validate_fork(path)
    root = str(path)
    if root not in sys.path:
        sys.path.insert(0, root)
    # Portability shim: the fork's precompute_latents.default_decode_workers
    # calls os.sched_getaffinity, which exists only on Linux. macOS and
    # Windows lack it; os is a singleton module object, so installing the
    # fallback here covers every in-process fork code path. The fallback
    # reports all cores as available, which matches the affinity mask's
    # meaning on a machine with no affinity restrictions.
    import os as _os  # noqa: E402

    if not hasattr(_os, "sched_getaffinity"):
        _os.sched_getaffinity = lambda pid=0: range(_os.cpu_count() or 8)  # type: ignore[attr-defined]
    import training.args as fork_args  # noqa: E402  (fork's package, not ours)
    import training.dataloader as fork_dataloader  # noqa: E402
    import training.modules.builders as fork_builders  # noqa: E402
    import training.train_utils as fork_train_utils  # noqa: E402

    return SimpleNamespace(
        args=fork_args,
        dataloader=fork_dataloader,
        builders=fork_builders,
        train_utils=fork_train_utils,
    )


def _loader_cls(modules):
    """DataLoader class for backend construction: upstream's, made resumable
    (training/resumable.py). Cross-utterance voice prompts (training/xutt.py)
    are opt-in via env TINY_TTS_XUTT=1 while the A/B validation runs."""
    from training.resumable import make_resumable_loader_cls

    base = make_resumable_loader_cls(modules.dataloader.DataLoader)
    if os.environ.get("TINY_TTS_XUTT") == "1":
        from training.xutt import make_cross_utterance_loader_cls

        return make_cross_utterance_loader_cls(base)
    return base


def build_train_args(
    modules: SimpleNamespace,
    manifest: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    max_duration_sec: float = 10.0,
    max_voice_prompt_sec: float = 3.0,
    grad_accum_steps: int = 1,
) -> object:
    """A TrainArgs for the pilot: released English config, AdamW, no compile.

    Quality knobs that do not affect measurement are set to cheap values;
    the architecture, flow loss, dataloader and optimizer are upstream.
    """
    fork_args = modules.args
    return fork_args.TrainArgs(
        data=fork_args.DataArgs(
            train_jsonl=manifest,
            valid_jsonl=manifest,
            max_duration_sec=max_duration_sec,
            max_voice_prompt_sec=max_voice_prompt_sec,
            precompute=False,  # the pilot precomputes explicitly, then points here
        ),
        flow=fork_args.FlowArgs(type="lsd", kwargs={}),
        optim=fork_args.OptimArgs(
            lr=lr, schedule="constant", warmup_steps=10, type="adamw"
        ),
        model_config="pocket_tts/config/english.yaml",
        model_overrides=dict(PILOT_MODEL_OVERRIDES),
        start_from_pretrained=False,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=steps,
        seed=seed,
        stats_ema_steps=20,
        ema_decay=0.0,  # measurement shape unchanged: no EMA in the pilot run
        compile=False,
        sample_sentences=[],
        run_dir=Path("runs/pilot"),
    )


FINETUNE_LANG_CONFIGS = {
    "es": "pocket_tts/config/spanish.yaml",
    "fr": "pocket_tts/config/french.yaml",
    "de": "pocket_tts/config/german.yaml",
}


def build_lang_finetune_args(
    lang: str,
    modules: SimpleNamespace,
    manifest: str,
    sample_sentences: list[str],
    run_dir: str | Path,
    steps: int = 3000,
    batch_size: int = 8,
    grad_accum_steps: int = 8,
    seed: int = 0,
) -> object:
    """TrainArgs for the first-shard es fine-tune (design doc section 7,
    docs/research/2026-12-22-distillation-pipeline-design.md).

    Same-language fine-tune of the released Spanish weights on the es shard,
    upstream-native: every knob below exists in the pinned fork's
    training/args.py (citations are file:line into the fork checkout) and the
    values come from the upstream finetune recipe
    (training/configs/finetune.yaml) except where the design doc overrides
    them. Deviations from upstream finetune.yaml, by design-doc decision:

    - warmup_steps 100 instead of 1000 (proof run is 3000 steps, not 20k).
    - stats_ema_steps 0 instead of 1000: keep the pretrained emb_mean/std
      calibration; re-estimating on 59 single-narrator minutes would bias the
      normalization the frozen-calibrated head expects.
    - batch_size 8 x grad_accum_steps 8 (B_eff 64) instead of 64 x 1: the
      T4-class micro-batch our dtype policy measures on.
    - max_duration_sec 12.0 (shard clips are 10-12 s) and max_steps 3000
      (proof envelope).
    - sample_freq 500 (finetune.yaml leaves the upstream default 10000,
      which would never fire at 3000 steps).
    """
    fork_args = modules.args
    return fork_args.TrainArgs(
        data=fork_args.DataArgs(
            train_jsonl=manifest,
            valid_jsonl=manifest,  # design doc section 7: same 320 rows
            max_duration_sec=12.0,  # args.py:19; shard clips are 10-12 s
            max_voice_prompt_sec=5.0,  # args.py:25; upstream finetune value
            precompute=True,  # args.py:42-45; upstream default
        ),
        flow=fork_args.FlowArgs(type="lsd", kwargs={}),  # finetune.yaml:13-15
        optim=fork_args.OptimArgs(
            lr=2e-5,  # finetune.yaml:23 (same-language tenth-of-scratch rate)
            muon_lr=float(os.environ.get('TINY_TTS_MUON_LR', '5e-4')),  # finetune.yaml:24; env override is experiment-only
            schedule="constant",  # finetune.yaml:25
            warmup_steps=100,  # finetune.yaml:26 is 1000; design-doc shortening
            type="muon",  # args.py:68-73, upstream default and quality recipe
        ),
        model_config=FINETUNE_LANG_CONFIGS[lang],
        model_overrides={},
        start_from_pretrained=True,  # args.py:155-158; builders.py:199-220
        reset_text_embedding=False,  # args.py:162-165; released es tokenizer
        batch_size=batch_size,  # args.py:168; T4 micro-batch point
        grad_accum_steps=grad_accum_steps,  # args.py:172; B_eff >= 64
        max_steps=steps,
        seed=seed,
        flow_batch_multiplier=4,  # finetune.yaml:17; upstream quality knob
        eos_loss_weight=0.1,  # finetune.yaml:18
        text_dropout=0.2,  # args.py:178
        voice_dropout=0.2,  # args.py:179
        stats_ema_steps=0,  # args.py:182; design-doc judgment call (above)
        ema_decay=0.999,  # args.py:207; finetune.yaml:33
        compile=False,  # args.py:190; design doc: off on this first run
        sample_sentences=list(sample_sentences),
        sample_cfg_coef=2.0,  # finetune_language.yaml:43; default 1.0 is unguided and produces degenerate babble ear-checks even in healthy runs (es-mps-scaleup-v1 evidence 2026-12-25)
        sample_freq=500,  # fires at each 500-step checkpoint (see above)
        ckpt_freq=500,  # design doc section 7 (glue loop uses --ckpt-every)
        num_ckpt_keep=3,  # design doc section 7 (glue loop uses --keep)
        run_dir=Path(run_dir),
    )


# Narrow students distilled from the released same-language model. d_model is
# the only thing cut on the backbone interface; head dim stays 64 as in the
# teacher (shrink_width requires it) and z stays 1024 so the teacher's flow and
# EOS heads read the student unchanged.
STUDENT_SHAPES = {
    "w512": {"d_model": 512, "hidden_scale": 4},   # 29.5M flow LM
    "w512s": {"d_model": 512, "hidden_scale": 2},  # 23.2M
    "w384": {"d_model": 384, "hidden_scale": 4},   # 21.1M
    "w256": {"d_model": 256, "hidden_scale": 4},   # 15.0M (9.8M of it the flow head)
}


def student_overrides(shape: str) -> dict:
    dims = STUDENT_SHAPES[shape]
    d = dims["d_model"]
    return {
        "flow_lm.transformer.d_model": d,
        "flow_lm.transformer.num_heads": d // 64,
        "flow_lm.transformer.hidden_scale": dims["hidden_scale"],
        "flow_lm.lookup_table.dim": d,
        "flow_lm.lookup_table.rank": 64,
        "flow_lm.z_dim": 1024,
    }


def build_lang_distill_args(
    lang: str,
    shape: str,
    modules: SimpleNamespace,
    fork: str | Path,
    manifest: str,
    sample_sentences: list[str],
    run_dir: str | Path,
    steps: int,
    batch_size: int,
    grad_accum_steps: int,
    seed: int = 0,
) -> object:
    """TrainArgs for width distillation of a released model (upstream
    training/configs/depth_distill.yaml, with the released 6-layer model of the
    same language as teacher instead of a 24-layer one).

    The released model already has guidance baked in, so distill_cfg_coef is
    1.0 (one teacher pass, no null branch) and the student samples at cfg 1.
    The loss regresses the backbone output onto the teacher's; audio is only
    the context both models see, so transcript noise in the harvested corpus
    does not become label noise.
    """
    fork_args = modules.args
    config = str(Path(fork) / FINETUNE_LANG_CONFIGS[lang])
    weights = str(modules.builders.load_model_config(config, {}).weights_path)
    return fork_args.TrainArgs(
        data=fork_args.DataArgs(
            train_jsonl=manifest, valid_jsonl=manifest,
            max_duration_sec=12.0, max_voice_prompt_sec=5.0, precompute=True,
        ),
        flow=fork_args.FlowArgs(type="lsd", kwargs={}),
        optim=fork_args.OptimArgs(
            lr=4e-4,  # depth_distill.yaml; muon_lr keeps the upstream default
            schedule="cosine",
            warmup_steps=min(1000, max(1, steps // 20)),
        ),
        model_config=config,
        model_overrides=student_overrides(shape),
        start_from_pretrained=False,
        distill_cfg_coef=1.0,
        distill_teacher_config=config,
        distill_teacher_weights=weights,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=steps,
        seed=seed,
        text_dropout=0.0,
        voice_dropout=0.0,
        stats_ema_steps=0,
        ema_decay=0.999,
        compile=False,
        sample_sentences=list(sample_sentences),
        sample_cfg_coef=1.0,
        run_dir=Path(run_dir),
    )


def text_frontend(student_text: str):
    """The text -> ids function behind a --student-text value such as "ipa-es"."""
    from training.ipa import FRONTENDS

    return FRONTENDS[student_text.removeprefix("ipa-")]


def student_tokens(flow_lm: object, student_text: str, text_tokens: list) -> list:
    """The loader's (teacher) tokens, turned back into text and phonemised. The
    released tokenizers decode losslessly (checked on 13,561 es transcripts)."""
    import torch

    encode, decode = text_frontend(student_text), flow_lm.conditioner.tokenizer.decode
    return [torch.tensor(encode(decode(t.tolist())), dtype=torch.long) for t in text_tokens]


def install_student_text(model: object, student_text: str) -> None:
    """Feed the student phonemes while the teacher keeps reading spelling.

    Possible because the loss compares the two per audio frame, never per text
    token. Every student pass (step, z fit, validation) goes through backbone_z.
    """
    text_frontend(student_text)  # fail now, not at the first step
    stock = model.backbone_z

    def backbone_z(module, normalized_latents, text_tokens, *args, **kwargs):
        if module is model.flow_lm:
            text_tokens = student_tokens(module, student_text, text_tokens)
        return stock(module, normalized_latents, text_tokens, *args, **kwargs)

    model.backbone_z = backbone_z


def seed_phoneme_embeddings(flow_lm: object) -> None:
    """Start each phoneme's row from the released model's embedding of the letter
    that usually spells it. Phoneme ids reuse the first rows of the text table."""
    import torch
    from training.ipa import SEED_SPELLING, SYMBOLS

    tokenizer = flow_lm.conditioner.tokenizer
    table = flow_lm.conditioner.embed.weight
    rows = []
    for symbol in SYMBOLS:
        spelling = SEED_SPELLING.get(symbol, symbol)
        inner = tokenizer.tokenizer.token_to_id(spelling)  # mid-word piece, no space marker
        rows.append(tokenizer.encode(spelling)[-1] if inner is None else inner)
    with torch.no_grad():
        table[: len(rows)] = table[rows].clone()


def write_overrides(weights: str | Path, overrides: dict, student_text: str | None) -> None:
    """Sidecar the eval adapter reads: the architecture is not the stock config's,
    and "student_text" names the frontend the model was trained with."""
    extra = {} if student_text is None else {"student_text": student_text}
    Path(weights).with_suffix(".overrides.json").write_text(
        json.dumps({**overrides, **extra}, indent=2) + "\n")


def restore_teacher_heads(model: object) -> None:
    """Copy the teacher's flow and EOS heads into a narrow student verbatim.

    Upstream's shrink_width treats the inputs of both heads as d_model axes
    when the teacher has no z bottleneck, narrows them, then drops them on the
    shape mismatch with the student's 1024-wide z. attach_distillation freezes
    whatever is there, i.e. a random projection into the flow head: loss falls
    and the audio can never become speech.
    """
    teacher, student = model.distill_teacher, model.flow_lm
    student.flow_net.load_state_dict(teacher.flow_net.state_dict(), strict=True)
    student.out_eos.load_state_dict(teacher.out_eos.state_dict(), strict=True)


def build_es_finetune_args(
    modules: SimpleNamespace,
    manifest: str,
    sample_sentences: list[str],
    run_dir: str | Path,
    steps: int = 3000,
    batch_size: int = 8,
    grad_accum_steps: int = 8,
    seed: int = 0,
) -> object:
    """Backward-compatible Spanish wrapper around build_lang_finetune_args."""
    return build_lang_finetune_args(
        "es",
        modules,
        manifest,
        sample_sentences=sample_sentences,
        run_dir=run_dir,
        steps=steps,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        seed=seed,
    )


# ko is a CROSS-LANGUAGE fine-tune, upstream's finetune_language.yaml recipe
# (training/configs/finetune_language.yaml in the fork), not the same-language
# shape the es/fr/de presets use: no released korean.yaml exists at the pin,
# so the donor is english.yaml — upstream's own cross-language recipe donors
# English (the Czech run it cites warm-started from english_2026-04_24l.yaml).
# The text embedding resets because the ko tokenizer's ids mean different
# pieces than the donor's English tokenizer (n_bins stays 4000 either way).
# Design: docs/research/2026-12-22-ko-student-prerequisites.md.
KO_MODEL_CONFIG = "pocket_tts/config/english.yaml"
KO_TOKENIZER_REPO_PATH = "training/assets/ko/ko_tokenizer.json"


def ko_tokenizer_path() -> Path:
    """Absolute path of the committed ko tokenizer in this checkout.

    This module is overlaid into <fork>/training/ on the Kaggle kernel, so
    the same expression resolves to <fork>/training/assets/ko/ko_tokenizer.json
    there — where the kernel's EMBEDDED_FILES writes it — and to
    <repo>/training/assets/ko/ko_tokenizer.json in a normal checkout. The
    path is absolute, so the shard-dir cwd of the training subprocess does
    not matter (download_if_necessary passes local paths through).
    """
    return Path(__file__).resolve().parent / "assets" / "ko" / "ko_tokenizer.json"


def build_ko_finetune_args(
    modules: SimpleNamespace,
    manifest: str,
    sample_sentences: list[str],
    run_dir: str | Path,
    steps: int = 3000,
    batch_size: int = 8,
    grad_accum_steps: int = 8,
    seed: int = 0,
) -> object:
    """TrainArgs for the ko proof run: cross-language fine-tune of the
    English donor on the zeroth_korean-ko shard.

    Every knob exists in the pinned fork's training/args.py; values follow
    upstream's finetune_language.yaml except where noted. The two fields
    that make this a language switch rather than a same-language tune:

    - model_overrides points flow_lm.lookup_table.tokenizer_path at the
      committed ko tokenizer (training/assets/ko/ko_tokenizer.json). The
      donor config already says `tokenizer: tokenizers` and n_bins 4000 ==
      the ko vocab size, so the override touches only the path
      (builders.py:31-51 applies the dotted edit before validation;
      text_conditioner.py:92-96 picks JsonTokenizer off the .json suffix).
    - reset_text_embedding=True with start_from_pretrained=True is exactly
      upstream's finetune_language.yaml pair: build_models drops the
      donor's conditioner.embed.* rows before the strict load and asserts
      the only missing keys are the dropped embedding
      (builders.py:199-220). es/fr/de keep reset_text_embedding=False
      because they reuse the released per-language tokenizer.

    LR/stats follow the cross-language recipe, not the same-language
    tenth: lr 2e-4 because the text embedding starts random and the
    backbone has to move with it (finetune_language.yaml comment);
    stats_ema_steps 1000 re-estimates the latent normalization upstream's
    language recipe re-estimates. warmup_steps 100 keeps the es preset's
    proof-envelope shortening (finetune_language.yaml's 1000 targets its
    250k-step run, not a 3000-step proof).
    """
    fork_args = modules.args
    tokenizer_path = ko_tokenizer_path()
    if not tokenizer_path.exists():
        raise ForkError(
            f"ko tokenizer missing at {tokenizer_path}: it must be committed "
            "at training/assets/ko/ and embedded into the kernel "
            "(ops/kaggle/es_train/assemble.py LANG_SPECS['ko'].embedded_assets)"
        )
    return fork_args.TrainArgs(
        data=fork_args.DataArgs(
            train_jsonl=manifest,
            valid_jsonl=manifest,  # same shard rows, as the es preset
            max_duration_sec=12.0,  # args.py:19; zeroth clips are <= 12 s
            max_voice_prompt_sec=5.0,  # args.py:25; upstream finetune value
            precompute=True,  # args.py:42-45; upstream default
        ),
        flow=fork_args.FlowArgs(type="lsd", kwargs={}),  # finetune_language.yaml
        optim=fork_args.OptimArgs(
            lr=2e-4,  # finetune_language.yaml: cross-language rate
            muon_lr=0.005,  # upstream default; finetune_language.yaml leaves it
            schedule="constant",  # finetune_language.yaml
            warmup_steps=100,  # proof-envelope shortening (see docstring)
            type="muon",  # args.py:68-73, upstream default and quality recipe
        ),
        model_config=KO_MODEL_CONFIG,
        model_overrides={
            "flow_lm.lookup_table.tokenizer_path": str(tokenizer_path),
        },
        start_from_pretrained=True,  # args.py:155-158; builders.py:199-220
        reset_text_embedding=True,  # args.py:162-165; new tokenizer ids
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=steps,
        seed=seed,
        flow_batch_multiplier=4,  # finetune_language.yaml
        eos_loss_weight=0.1,  # finetune_language.yaml
        text_dropout=0.2,  # args.py:178
        voice_dropout=0.2,  # args.py:179
        stats_ema_steps=1000,  # finetune_language.yaml; upstream language recipe
        ema_decay=0.999,  # args.py:207; finetune_language.yaml
        compile=False,  # args.py:190; design doc: off on this first run
        sample_sentences=list(sample_sentences),
        sample_freq=500,  # fires at each 500-step checkpoint (proof envelope)
        ckpt_freq=500,
        num_ckpt_keep=3,
        run_dir=Path(run_dir),
    )


@dataclass
class PocketBackend:
    """One-step trainer over the real Pocket-TTS model, loss and dataloader.

    Owns model, Mimi codec, optimizer, loader iterator and scaler state so
    the pilot loop can treat it like the tiny backend: step(), position()
    for checkpoints, restore() for resume.
    """

    model: object  # training.modules.model.TrainableTTS
    mimi: object  # pocket_tts.models.mimi.MimiModel
    optimizer: object
    loader_iter: object
    device: object
    dtype_choice: object
    scaler: object | None
    args: object
    config: object
    modules: object | None = None
    ema: object | None = None  # fork training.checkpointing.EMA, args.ema_decay > 0
    batches_consumed: int = 0
    steps_done: int = 0
    nonfinite_streak: int = 0
    last_metrics: dict = field(default_factory=dict)
    loader: object | None = None  # what loader_iter iterates; restore_position seeks it
    student_text: str | None = None  # "ipa-<lang>": the student reads phonemes

    name = "pocket"

    @classmethod
    def create(
        cls,
        modules: SimpleNamespace,
        train_args: object,
        device: object,
        dtype_choice: object,
        student_text: str | None = None,
    ) -> "PocketBackend":
        import torch

        model, mimi, config = modules.builders.build_models(train_args)
        encoder_state = ensure_mimi_encoder(mimi)
        if encoder_state != "intact":
            import logging

            logging.getLogger(__name__).warning(
                "mimi encoder repaired at load: %s", encoder_state)
        if model.distill_teacher is not None:
            restore_teacher_heads(model)
        if student_text is not None:
            install_student_text(model, student_text)
        optimizer = modules.train_utils.build_optimizer(model, train_args, device, 0)
        mimi.to(device)
        model.to(device)
        loader_cls = _loader_cls(modules)
        loader = loader_cls(
            jsonl=train_args.data.train_jsonl,
            tokenize=model.flow_lm.conditioner.tokenizer.encode,
            batch_size=train_args.batch_size,
            sample_rate=mimi.sample_rate,
            frame_rate=mimi.frame_rate,
            max_duration_sec=train_args.data.max_duration_sec,
            max_voice_prompt_sec=train_args.data.max_voice_prompt_sec,
            rank=0,
            world_size=1,
            seed=train_args.seed,
            shuffle=train_args.data.shuffle,
            num_bucket_batches=train_args.data.num_bucket_batches,
            prompt_trim_max_sec=train_args.data.prompt_trim_max_sec,
            final_punct_dropout=train_args.data.final_punct_dropout,
        )
        # GradScaler on whichever device the dtype policy says needs one:
        # CUDA fp16 (venue path) and MPS fp16 (2026-12-25: torch.amp.GradScaler
        # verified working end-to-end on MPS in torch 2.9.1 — scale/unscale/
        # step cycle completes and autocast emits fp32-reduced losses).
        scaler = (
            torch.amp.GradScaler(device.type)
            if device.type in ("cuda", "mps") and dtype_choice.use_grad_scaler
            else None
        )
        ema = None
        if train_args.ema_decay > 0:
            # Upstream's own EMA (training/checkpointing.py:21-41), updated
            # per step exactly as upstream train.py does. The pilot preset
            # sets ema_decay=0 explicitly so the venue measurement keeps its
            # original shape; the es-finetune preset sets 0.999.
            from training.checkpointing import EMA

            ema = EMA(model, train_args.ema_decay)
        return cls(
            model=model,
            mimi=mimi,
            optimizer=optimizer,
            loader_iter=iter(loader),
            loader=loader,
            device=device,
            dtype_choice=dtype_choice,
            scaler=scaler,
            args=train_args,
            config=config,
            modules=modules,
            ema=ema,
            student_text=student_text,
        )

    def reset_loader(self, modules: SimpleNamespace, jsonl: str) -> None:
        """Point the loader at a (new) manifest, resetting batch position.

        Used after Mimi latent precompute swaps the audio manifest for the
        latent one on the first leg of a run.
        """
        self.args.data.train_jsonl = str(jsonl)
        loader_cls = _loader_cls(modules)
        loader = loader_cls(
            jsonl=str(jsonl),
            tokenize=self.model.flow_lm.conditioner.tokenizer.encode,
            batch_size=self.args.batch_size,
            sample_rate=self.mimi.sample_rate,
            frame_rate=self.mimi.frame_rate,
            max_duration_sec=self.args.data.max_duration_sec,
            max_voice_prompt_sec=self.args.data.max_voice_prompt_sec,
            rank=0,
            world_size=1,
            seed=self.args.seed,
            shuffle=self.args.data.shuffle,
            num_bucket_batches=self.args.data.num_bucket_batches,
            prompt_trim_max_sec=self.args.data.prompt_trim_max_sec,
            final_punct_dropout=self.args.data.final_punct_dropout,
        )
        self.loader = loader
        self.loader_iter = iter(loader)
        self.batches_consumed = 0

    def step(self) -> tuple[float, int]:
        """One optimizer step over ``grad_accum_steps`` micro-batches.

        Mirrors the upstream loop (fork training/train.py) rather than a
        simplification of it. Upstream's optimizer groups carry only
        ``lr_scale``; the learning rate itself is written into the groups by
        the training loop on every step. Until 2026-12-25 this method did
        neither that nor accumulation, so every run trained at the Muon class
        default (0.02, 40x the intended rate) on a single micro-batch
        (docs/research/2026-12-25-optimizer-contract-incident.md).

        Returns (mean micro-batch loss, rows consumed).
        """
        import torch

        accum = self.args.grad_accum_steps
        lr = self.modules.train_utils.lr_at(self.steps_done, self.args)
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)

        # Autocast is enabled whenever the dtype policy picked a half
        # precision on an accelerator: CUDA bf16/fp16 (the venue path,
        # unchanged) and MPS bf16/fp16 (opt-in experiment via --dtype).
        # fp32 anywhere is a null context: torch.autocast validates the
        # dtype argument even when disabled, and fp32 is not a valid
        # autocast dtype on either accelerator.
        use_autocast = (
            self.device.type in ("cuda", "mps") and self.dtype_choice.name != "fp32"
        )
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            batch = next(self.loader_iter)
            self.batches_consumed += 1
            # encode_batch (fork training/dataloader/encode.py:20-43) returns
            # (latents, mask, voice_prompt_latents, num_voice_prompt_frames);
            # text tokens ride on the batch, as upstream train.py unpacks it.
            latents, mask, voice_prompt_latents, num_frames = self.modules_encode(batch)
            autocast_ctx = (
                torch.autocast(
                    device_type=self.device.type,
                    dtype=getattr(torch, self.dtype_choice.torch_dtype),
                    enabled=True,
                )
                if use_autocast
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                loss, _metrics = self.model(
                    latents,
                    mask,
                    batch.text_tokens,
                    voice_prompt_latents,
                    update_stats=self.steps_done < self.args.stats_ema_steps,
                    num_voice_prompt_frames=num_frames,
                )
            scaled = loss / accum
            if self.scaler is not None:
                scaled = self.scaler.scale(scaled)
            scaled.backward()
            total += loss.item()

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.args.optim.max_norm))
        applied = math.isfinite(grad_norm)
        if self.scaler is not None:
            # An occasional overflow is how GradScaler finds its scale: it
            # skips the update and backs off. A run of them is divergence.
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif applied:
            self.optimizer.step()
        self.nonfinite_streak = 0 if applied else self.nonfinite_streak + 1
        limit = MAX_NONFINITE_STREAK if self.scaler is not None else 1
        if self.nonfinite_streak >= limit:
            raise RuntimeError(
                f"non-finite gradient norm for {self.nonfinite_streak} step(s) "
                f"at step {self.steps_done + 1}; loss={total / accum}")
        if applied and self.ema is not None:
            self.ema.update(self.model)
        self.steps_done += 1
        self.last_metrics = {
            "lr": lr,
            "lr_max": max(g["lr"] for g in self.optimizer.param_groups),
            "grad_norm": grad_norm if applied else None,
            "micro_batches": accum,
        }
        return total / accum, self.args.batch_size * accum

    def seed_student(self, cov_batches: int = 8, fit_batches: int = 24) -> float:
        """Seed a narrow student along the principal components of the teacher's
        residual stream (upstream's pca_channels), then fit its z projection.

        build_models seeds by keeping the d_model channels with the largest norm
        gains; at half width that starts worse and was not picking up the text
        after 40 steps, while the PCA seed was (docs/decisions.md, 2026-12-25).
        Returns fit_z_proj's unexplained variance fraction.
        """
        import torch
        from training.scripts.shrink_checkpoint import layer_prefixes, shrink_width

        fl, teacher = self.model.flow_lm, self.model.distill_teacher
        teacher.to(self.device)
        modules = dict(teacher.named_modules())
        norms = [f"{layer}.{n}" for layer in layer_prefixes(teacher.state_dict())
                 for n in ("norm1", "norm2")] + ["out_norm"]
        cov, rows = {}, {}

        def hook(name):
            def capture(_module, inputs):
                x = inputs[0].detach().float()
                x = x.reshape(-1, x.shape[-1])
                x = x - x.mean(-1, keepdim=True)
                x = x / x.square().mean(-1, keepdim=True).clamp(min=1e-12).sqrt()
                cov[name] = cov.get(name, 0) + (x.T @ x).cpu().double()
                rows[name] = rows.get(name, 0) + x.shape[0]
            return capture

        handles = [modules[n].register_forward_pre_hook(hook(n)) for n in norms]
        try:
            with torch.no_grad():
                for _ in range(cov_batches):
                    batch = next(self.loader_iter)
                    self.batches_consumed += 1
                    latents, _mask, voice, nvf = self.modules_encode(batch)
                    x = (latents - fl.emb_mean) / fl.emb_std
                    self.model.teacher_z(x, batch.text_tokens, voice, nvf)
        finally:
            for handle in handles:
                handle.remove()
        cov = {n: cov[n] / rows[n] for n in norms}
        heads = ("flow_net.", "out_eos.")  # already the teacher's, see restore_teacher_heads
        seeded = shrink_width(
            {k: v.cpu() for k, v in teacher.state_dict().items()},
            {k: v.cpu() for k, v in fl.state_dict().items()}, 64, cov)
        result = fl.load_state_dict(
            {k: v for k, v in seeded.items() if not k.startswith(heads)}, strict=False)
        unseeded = [k for k in result.missing_keys if not k.startswith((*heads, "z_proj."))]
        if unseeded or result.unexpected_keys:
            raise RuntimeError(f"PCA seed left tensors unseeded: {unseeded}, "
                               f"unexpected: {result.unexpected_keys}")
        if self.student_text is not None:
            seed_phoneme_embeddings(fl)
        return self.fit_z_proj(fit_batches)

    def fit_z_proj(self, batches: int = 24, ridge: float = 1e-3) -> float:
        """Initialise the student's z projection by ridge regression onto the
        teacher's z (it has no counterpart in the teacher, so it starts random).
        Returns the unexplained variance fraction of the fit."""
        import torch

        fl, teacher = self.model.flow_lm, self.model.distill_teacher
        teacher.to(self.device)
        captured = []
        handle = fl.z_proj.register_forward_pre_hook(
            lambda _m, inputs: captured.append(inputs[0].detach()))
        d, zdim = fl.z_proj.in_features, fl.z_proj.out_features
        hh = torch.zeros(d, d, dtype=torch.float64)
        hz = torch.zeros(d, zdim, dtype=torch.float64)
        zz = 0.0
        self.model.eval()
        with torch.no_grad():
            for _ in range(batches):
                batch = next(self.loader_iter)
                self.batches_consumed += 1
                latents, mask, voice, nvf = self.modules_encode(batch)
                x = (latents - fl.emb_mean) / fl.emb_std
                z = self.model.teacher_z(x, batch.text_tokens, voice, nvf)
                captured.clear()
                self.model.backbone_z(fl, x, batch.text_tokens, voice, nvf, cfg_dropout=False)
                # the hook sees [prefix + audio]; align on the audio positions
                text = batch.text_tokens
                if self.student_text is not None:
                    text = student_tokens(fl, self.student_text, text)
                prefix = [1 + int(n) + len(t) for n, t in zip(nvf, text)]
                t_len = latents.shape[1]
                h = torch.stack([captured[0][b, p:p + t_len] for b, p in enumerate(prefix)])
                h, z = h[mask].cpu().double(), z[mask].cpu().double()  # MPS has no float64
                hh += h.T @ h
                hz += h.T @ z
                zz += float(z.square().sum())
        handle.remove()
        hh += ridge * hh.diagonal().mean() * torch.eye(d, dtype=torch.float64)
        w = torch.linalg.solve(hh, hz)
        residual = zz - 2 * float((w * hz).sum()) + float((w * (hh @ w)).sum())
        with torch.no_grad():
            fl.z_proj.weight.copy_(w.T.to(fl.z_proj.weight.dtype))
        if self.ema is not None:
            from training.checkpointing import EMA

            self.ema = EMA(self.model, self.args.ema_decay)
        self.model.train()
        return residual / zz

    def validate(self, manifest: str, batches: int = 8) -> dict:
        """Held-out check of a distilled student, on fixed batches.

        val_rel_err: squared error against the teacher's z over its variance
        (0 = teacher, 1 = predicting the mean). text_ratio: how far the
        student's z moves when the text is permuted across the batch, relative
        to how far the teacher's moves (0 = ignores text, 1 = teacher-like).
        Measured on the raw weights and leaves the training stream untouched.
        """
        import torch

        stream, consumed = self.loader_iter, self.batches_consumed
        loader = self.loader
        train_jsonl = self.args.data.train_jsonl
        rng = torch.get_rng_state()
        self.reset_loader(self.modules, manifest)
        fl, model = self.model.flow_lm, self.model
        err = var = moved = teacher_moved = 0.0
        model.eval()
        try:
            with torch.no_grad():
                for _ in range(batches):
                    batch = next(self.loader_iter)
                    latents, mask, voice, nvf = self.modules_encode(batch)
                    x = (latents - fl.emb_mean) / fl.emb_std
                    text = list(batch.text_tokens)
                    wrong = text[1:] + text[:1]
                    z_t = model.teacher_z(x, text, voice, nvf)[mask]
                    z_tw = model.teacher_z(x, wrong, voice, nvf)[mask]
                    z_s = model.backbone_z(fl, x, text, voice, nvf, cfg_dropout=False)[mask]
                    z_sw = model.backbone_z(fl, x, wrong, voice, nvf, cfg_dropout=False)[mask]
                    err += float((z_s - z_t).square().sum())
                    var += float((z_t - z_t.mean(0)).square().sum())
                    moved += float((z_s - z_sw).square().sum())
                    teacher_moved += float((z_t - z_tw).square().sum())
        finally:
            model.train()
            self.loader_iter, self.batches_consumed = stream, consumed
            self.loader = loader
            self.args.data.train_jsonl = train_jsonl
            torch.set_rng_state(rng)
        return {"val_rel_err": round(err / var, 4),
                "text_ratio": round(moved / teacher_moved, 4)}

    def modules_encode(self, batch):
        from training.dataloader import encode_batch  # fork's, overlaid package

        return encode_batch(self.mimi, batch, self.device)

    def position(self) -> dict:
        return {"batches_consumed": self.batches_consumed, "steps_done": self.steps_done}

    def config_summary(self) -> dict:
        # pydantic mode="json" keeps the checkpoint payload json-serializable
        # (PosixPath and friends become strings)
        return {"backend": "pocket", **self.config.model_dump(mode="json")}

    def ema_state_dict(self) -> dict | None:
        """EMA shadow for the checkpoint payload (None when EMA is off)."""
        return self.ema.state_dict() if self.ema is not None else None

    def load_ema(self, state: dict | None) -> None:
        """Restore the EMA shadow from a checkpoint payload."""
        if state is None:
            return
        if self.ema is None:
            from training.checkpointing import EMA

            self.ema = EMA(self.model, self.args.ema_decay)
        self.ema.load_state_dict(state)

    def export_safetensors(self, path: str | Path) -> None:
        """Pocket-tts-format export (flow_lm + mimi, EMA overlaid): the exact
        artifact format eval/ttseval's pocket adapter loads via weights_path
        (fork training/checkpointing.py:132-146)."""
        from training.checkpointing import export_pocket_safetensors

        export_pocket_safetensors(Path(path), self.model.flow_lm, self.mimi, self.ema)
        if self.args.model_overrides:
            write_overrides(path, self.args.model_overrides, self.student_text)

    def synthesize_samples(self, out_dir: str | Path, step: int) -> list[str]:
        """In-run ear check: upstream write_samples (train_utils.py:109-140)
        on the current raw weights, voiced with a real shard voice prompt.
        One loader batch is consumed; training-time consumption is a pure
        function of the step count, so synthesis at a given step is
        reproducible across a kill-resume."""
        if not self.args.sample_sentences:
            return []
        from training.train_utils import write_samples

        batch = next(self.loader_iter)
        _, _, voice_prompt_latents, num_frames = self.modules_encode(batch)
        voice = voice_prompt_latents[0, : int(num_frames[0])].detach().clone()
        out_dir = Path(out_dir)
        # upstream write_samples only mkdirs <run_dir>/samples one level deep
        # (train_utils.py:139); the glue's run_dir is es_out/samples/step%08d,
        # which does not exist yet — create it or the first sample write crashes
        # (es-train v3, execution-discovered at step 500).
        out_dir.mkdir(parents=True, exist_ok=True)
        write_samples(
            self.model,
            self.mimi,
            (self.model.flow_lm.conditioner.tokenizer.encode if self.student_text is None
             else text_frontend(self.student_text)),
            self.args,
            out_dir,
            step,
            voice,
            self.device,
        )
        return sorted(str(p) for p in (out_dir / "samples").glob("*.wav"))


    def restore_position(self, position: dict) -> None:
        """Move the loader to a checkpointed batch count: a jump for our own
        loader (training/resumable.py), a replay for anything else."""
        target = position["batches_consumed"]
        if hasattr(self.loader, "seek"):
            self.loader_iter = iter(self.loader.seek(target))
            self.batches_consumed = target
        while self.batches_consumed < target:
            next(self.loader_iter)
            self.batches_consumed += 1
        # The LR schedule reads steps_done. Checkpoints from before 2026-12-25
        # lack it; they consumed exactly one batch per step.
        self.steps_done = position.get("steps_done", target)

    def fingerprint(self) -> str:
        from training.tinymodel import param_sha256

        return param_sha256(self.model)


def precompute_latents(modules: SimpleNamespace, train_args: object,
                       mimi: object, device: object) -> str:
    """Run upstream latent precompute (Mimi encoding) and return the latents manifest path.

    Reimplements upstream ensure_train_latents' freshness check so the encode
    batch size can be 1 instead of upstream's hardcoded 2: the encoder's
    full-rate conv activations are the memory spike (hundreds of MB per clip
    per layer at 24 kHz), and batch-2 encoding OOMed the first scale-up run
    (job 644, 2026-12-25: 10 GiB MPS-allocated against 20 GiB of foreign
    unified-memory pressure). Halving the encode batch halves the spike at a
    small throughput cost; chunk-level skip semantics in precompute_manifest
    mean already-encoded files are never redone either way."""
    import json as _json
    from pathlib import Path as _Path

    train_path = _Path(train_args.data.train_jsonl)
    audio_manifest = train_path
    if train_path.stem.endswith("_latents"):
        audio_manifest = train_path.with_name(
            train_path.stem.removesuffix("_latents") + train_path.suffix
        )
    latents_manifest = audio_manifest.with_name(audio_manifest.stem + "_latents.jsonl")
    meta_path = latents_manifest.with_suffix(".meta.json")
    from training.scripts.precompute_latents import mimi_encode_hash, precompute_manifest
    from training.modules.builders import load_model_config

    current = mimi_encode_hash(mimi)

    def is_fresh() -> bool:
        if not meta_path.exists():
            return False
        if _json.loads(meta_path.read_text()).get("mimi_hash") != current:
            return False
        with latents_manifest.open() as f:
            first = f.readline()
        return bool(first) and "latents_file" in _json.loads(first)

    if not is_fresh():
        config = load_model_config(train_args.model_config, train_args.model_overrides)
        precompute_manifest(
            audio_manifest,
            mimi,
            device,
            1,  # encode batch: upstream passes 2 — see docstring
            0,
            str(config.weights_path),
            worker=0,
            num_workers=1,
        )
    train_args.data.train_jsonl = str(latents_manifest)
    return train_args.data.train_jsonl


class LatentValidityError(RuntimeError):
    """The precomputed latent store is degenerate (the void-training class)."""


# A healthy Mimi latent is a continuous codec output with real variance; the
# void-training incident (docs/research/2026-12-23-void-training-incident.md)
# produced EXACT zeros on every row. Thresholds sit orders of magnitude below
# any plausible healthy scale yet far above the observed failure, so only a
# dead/degenerate encoder or corrupt store can trip them.
LATENT_SMOKE_MIN_MAX_ABS = 1e-4
LATENT_SMOKE_MIN_STD = 1e-5
LATENT_SMOKE_ROWS = 8
LATENT_SMOKE_MIN_HEALTHY = 0.5


def latent_validity_smoke(manifest_path: str | Path,
                          sample_rows: int = LATENT_SMOKE_ROWS) -> dict:
    """Assert the precomputed latents are nonzero and non-degenerate.

    Runs after Mimi latent precompute and before the first optimizer step
    (and again on every resume leg). Loads a small even spread of the
    per-utterance safetensors the upstream precompute writes and requires a
    majority of sampled rows to carry real variance. This is the data-validity
    half of the void-training guard: ensure_mimi_encoder() covers the known
    zeroed-twin encoder at construction time; this smoke covers ANY future
    mechanism that yields degenerate latents (transcode corruption to
    silence, a partial encoder transplant, a stale/corrupt latents store).

    Raises LatentValidityError — pilot exits nonzero before GPU-hours burn.
    Returns the per-row stats for the train log either way.
    """
    import json

    from safetensors.torch import load_file

    path = Path(manifest_path)
    lines = path.read_text().splitlines()
    if not lines:
        raise LatentValidityError(
            f"LATENT_VALIDITY_SMOKE_FAILED: latents manifest {path} is empty")
    n = len(lines)
    if n == 1:
        idxs = [0]
    else:
        idxs = sorted({round(i * (n - 1) / (sample_rows - 1))
                       for i in range(sample_rows)})
    per_row = []
    for i in idxs:
        entry = {"row": i}
        try:
            row = json.loads(lines[i])
            rel = row.get("latents_file")
            if not rel:
                raise ValueError("row has no latents_file")
            tensor = load_file(str(path.parent / rel))
            latents = next(iter(tensor.values())).float()
            entry.update(
                max_abs=round(latents.abs().max().item(), 6),
                std=round(latents.std().item(), 6),
                frames=int(latents.shape[0]) if latents.ndim else 0,
            )
            entry["healthy"] = bool(
                entry["max_abs"] > LATENT_SMOKE_MIN_MAX_ABS
                and entry["std"] > LATENT_SMOKE_MIN_STD)
        except Exception as exc:  # unreadable/missing latent counts against
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["healthy"] = False
        per_row.append(entry)
    healthy = sum(1 for e in per_row if e["healthy"])
    required = max(1, math.ceil(len(per_row) * LATENT_SMOKE_MIN_HEALTHY))
    stats = {
        "rows": n,
        "sampled": len(per_row),
        "healthy": healthy,
        "min_healthy_required": required,
        "per_row": per_row,
    }
    if healthy < required:
        raise LatentValidityError(
            "LATENT_VALIDITY_SMOKE_FAILED: "
            f"{healthy}/{len(per_row)} sampled latent rows healthy "
            f"(need >= {required}); manifest={path} rows={n}; "
            f"per_row={per_row}")
    return stats


def clone_fork(destination: Path, pin: str = FORK_PIN) -> Path:
    """Bootstrap helper: clone the pinned fork (used by venue scripts, not tests)."""
    destination = Path(destination)
    if not (destination / ".git").exists():
        subprocess.run(
            ["git", "clone", FORK_REPO, str(destination)], check=True,
        )
    subprocess.run(["git", "-C", str(destination), "checkout", pin], check=True)
    return destination
