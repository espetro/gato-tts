"""Assemble the Kaggle fine-tune kernels for es/fr/de/ko.

Packaging only: this script builds a kernel directory (kernel.py +
kernel-metadata.json) per language that the coordinator pushes with the
`kaggle` CLI after user confirmation. Nothing here pushes or runs remotely.

Usage: python3 assemble.py <lang> [--variant proof|scaleup] [--out DIR] [--dry-run]

`python3 assemble.py es` regenerates ops/kaggle/es_train/build/ (the
first-shard proof kernel currently running on Kaggle); fr/de/ko land in
ops/kaggle/<lang>_train/build/. One kernel_template.py renders all four
languages: the per-language knobs (corpus, aligner, model config, train
preset, ear-check sentences, output naming) live in LANG_SPECS below and are
substituted as %%TOKENS%%. See
docs/research/2026-12-22-train-kernel-generalization.md.

Two variants exist per language:

- `proof` — the first-shard proof: 320 clips, 3000 steps, the kernel that
  produced the es readout.
- `scaleup` — the scale-up: a shard of LangSpec.scaleup_clip_count clips and
  the 10000-step training length of backlog item 9, in its own kernel
  (`tiny-tts-<lang>-train-scaleup`) so it never overwrites the proof kernel
  on Kaggle. es/fr/de only; Korean is out of scope.

The kernel is self-contained: tiny-tts training modules are embedded at
assembly time and overlaid onto the pinned pocket-tts fork inside the kernel
(the fork owns the `training` package name upstream; see training/pocket.py).
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OPS_KAGGLE_DIR = Path(__file__).resolve().parents[1]
MODULE_DIR = Path(__file__).resolve().parent

# Training modules embedded into the kernel and overlaid onto the fork.
# Order matters only for readability; all land in the fork's training/ package.
EMBEDDED_MODULES = [
    "__init__.py",
    "pilot.py",
    "pocket.py",
    "resumable.py",
    "dtypesel.py",
    "checkpoint.py",
    "tinymodel.py",
    "shardprep.py",
]

# Ear-check categories: the first utterance of each, in this order, one per
# hard category (mirrors the es kernel's numbers/dates/abbrev pick).
EARCHECK_CATEGORIES = ("numbers", "dates", "abbreviations")

# Languages with a scale-up variant. Korean is out of scope: its corpus is
# Zeroth-Korean, not MLS, and its per-language train preset does not exist
# yet (design doc section 5).
SCALEUP_LANGS = ("es", "fr", "de")


@dataclass(frozen=True)
class Variant:
    """One kernel shape: the shard size, the training length, where it lands.

    `min_clips` is the completeness threshold the kernel's transcode and
    alignment checks hold the shard to (98% of the shard, rounded down).
    `train_max_seconds` is the wall backstop for the training subprocess.
    """

    name: str            # "proof" | "scaleup"
    label: str           # human label in the kernel header
    clip_count: int      # clips in the shard the kernel builds
    min_clips: int       # completeness threshold for transcode/align
    train_steps: int     # optimizer steps
    train_max_seconds: str  # wall backstop for the training subprocess
    dir_suffix: str      # build-dir and kernel-slug suffix


# The proof variant: the first-shard kernel that produced the es readout.
# Its numbers are the ones the readout measured (1.09 s/step at batch
# 8x8 fp16 on a T4), so they stay frozen.
PROOF = Variant(
    name="proof",
    label="first-shard",
    clip_count=320,
    min_clips=300,
    train_steps=3000,
    train_max_seconds="32400",
    dir_suffix="",
)

# The scale-up variant: backlog item 9's 10000 steps (3.0 GPU-h per
# language at the measured 1.09 s/step) on a much larger shard. The wall
# backstop is 6 h, not the proof's 9 h: the scale-up setup (corpus download
# or reservoir pass, 8000-clip alignment, latent precompute) is an order of
# magnitude longer, and a Kaggle GPU session caps at ~12 h wall including
# setup (docs/research/2026-12-22-kaggle-plumbing.md).
SCALEUP_STEPS = 10000
SCALEUP_MAX_SECONDS = "21600"


@dataclass(frozen=True)
class LangSpec:
    """Per-language training-kernel knobs (all license-verified; aligners in
    docs/provenance-register.md, corpora in training/shardprep.py)."""

    lang: str                 # two-letter code, also the Kaggle slug segment
    lang_name: str            # English name for comments
    corpus_key: str           # training/shardprep.py registry key
    corpus_size_gb: str       # approximate tarball size, for the template comment
    aligner_model: str        # HF CTC aligner for training.scripts.align_data
    model_config_yaml: str    # fork config the train preset anchors
    train_preset: str         # training/pocket.py preset name
    config_note: str | None   # extra run-record line when the config is nonstandard
    scaleup_clip_count: int = 8000  # clips in the scale-up shard
    # Non-Python files under training/ embedded into the kernel next to the
    # modules (paths relative to training/). The ko tokenizer lands at
    # <fork>/training/assets/ko/ko_tokenizer.json, where
    # training/pocket.py:ko_tokenizer_path resolves it.
    embedded_assets: tuple[str, ...] = ()
    # Header sentence describing the fine-tune shape; None renders the
    # default "same-language fine-tune of the released <lang> weights".
    finetune_desc: str | None = None
    # Extra lines spliced into the run-record dict after
    # "start_from_pretrained" (must be valid inside the dict literal).
    config_extra: str = ""
    # Kaggle kernel id whose /kaggle/working output attaches as a kernel
    # source (kernel_sources in kernel-metadata.json). When set, the kernel
    # prefers that output's shard/ over the in-kernel build and falls back
    # to the build on any validation failure. ko only: its 10 GB corpus
    # download+build is the expensive part of the session and the shard is
    # already harvested (ops/kaggle/shard_kernel/out-ko).
    shard_kernel_id: str | None = None

    @property
    def lang_upper(self) -> str:
        return self.lang.upper()

    @property
    def kernel_slug(self) -> str:
        return f"tiny-tts-{self.lang}-train"

    @property
    def kernel_id(self) -> str:
        return f"joqsocjoq/{self.kernel_slug}"

    @property
    def out_dir_name(self) -> str:
        return f"{self.lang}_out"

    @property
    def run_config_name(self) -> str:
        return f"{self.lang}_train_config.json"

    @property
    def default_build_dir(self) -> Path:
        return OPS_KAGGLE_DIR / f"{self.lang}_train" / "build"


LANG_SPECS: dict[str, LangSpec] = {
    "es": LangSpec(
        lang="es", lang_name="Spanish",
        corpus_key="mls", corpus_size_gb="~14",
        aligner_model="jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
        model_config_yaml="pocket_tts/config/spanish.yaml",
        train_preset="es-finetune", config_note=None,
    ),
    "fr": LangSpec(
        lang="fr", lang_name="French",
        corpus_key="mls", corpus_size_gb="~16",
        aligner_model="jonatasgrosman/wav2vec2-large-xlsr-53-french",
        model_config_yaml="pocket_tts/config/french.yaml",
        # Per-language presets in training/pocket.py are a follow-up once the
        # es proof validates the recipe; the name is the kernel's contract.
        train_preset="fr-finetune", config_note=None,
    ),
    "de": LangSpec(
        lang="de", lang_name="German",
        corpus_key="mls", corpus_size_gb="~29",
        aligner_model="jonatasgrosman/wav2vec2-large-xlsr-53-german",
        model_config_yaml="pocket_tts/config/german.yaml",
        train_preset="de-finetune", config_note=None,
    ),
    "ko": LangSpec(
        lang="ko", lang_name="Korean",
        corpus_key="zeroth_korean", corpus_size_gb="~7",
        aligner_model="kresnik/wav2vec2-large-xlsr-korean",
        # Cross-language fine-tune (design doc
        # docs/research/2026-12-22-ko-student-prerequisites.md): no released
        # korean.yaml exists at the fork pin, so the donor is english.yaml —
        # upstream's own finetune_language.yaml recipe donors English. The
        # preset overrides the lookup-table tokenizer to the embedded ko
        # tokenizer and resets the text embedding.
        # Both novel behaviors are now CPU-proven
        # (docs/research/2026-12-22-ko-train-cpu-proof.md,
        # training/tests/test_ko_cpu_proof.py): build_models ran the real
        # reset path end to end, and the kresnik aligner produced word
        # boundaries on real zeroth clips. What remains unproven is the
        # kernel run itself: CUDA path, dataloader scale, and training
        # dynamics on zeroth audio.
        model_config_yaml="pocket_tts/config/english.yaml",
        train_preset="ko-finetune",
        config_note="cross-language: english.yaml donor + embedded ko "
                   "tokenizer + reset_text_embedding "
                   "(docs/research/2026-12-22-ko-student-prerequisites.md)",
        embedded_assets=("assets/ko/ko_tokenizer.json",),
        finetune_desc="cross-language fine-tune of the English-donor\n"
                      "# pocket-tts weights (english.yaml; ko tokenizer "
                      "override + reset_text_embedding) on the "
                      "zeroth_korean-ko",
        config_extra=(
            '\n    "reset_text_embedding": True,\n'
            '    "model_overrides": {"flow_lm.lookup_table.tokenizer_path": '
            '"training/assets/ko/ko_tokenizer.json"},'
        ),
        shard_kernel_id="joqsocjoq/tiny-tts-shard-build-ko",
    ),
}


def scaleup_variant(lang: str) -> Variant:
    """The scale-up variant of a language (its own shard size, shared steps).

    The clip count is per language so a language whose corpus is thinner
    (German: 90144 duration-valid clips out of a 29 GB tarball) can carry a
    different shard size; the completeness threshold follows the shard at
    98%, so a truncated transcode or alignment still fails loudly.
    """
    count = LANG_SPECS[lang].scaleup_clip_count
    return Variant(
        name="scaleup",
        label="scale-up",
        clip_count=count,
        min_clips=int(count * 0.98),
        train_steps=SCALEUP_STEPS,
        train_max_seconds=SCALEUP_MAX_SECONDS,
        dir_suffix="-scaleup",
    )


def variant_for(lang: str, variant: str = "proof") -> Variant:
    """The variant of a language, by name.

    Korean has no scale-up variant (out of scope), so asking for one is an
    error rather than a silent proof-sized kernel.
    """
    if variant == "proof":
        return PROOF
    if variant == "scaleup":
        if lang not in SCALEUP_LANGS:
            raise ValueError(
                f"no scale-up variant for {lang}: scale-up covers "
                f"{', '.join(SCALEUP_LANGS)} (Korean is out of scope)"
            )
        return scaleup_variant(lang)
    raise ValueError(f"unknown variant {variant!r}; known: proof, scaleup")


def build_dir_for(lang: str, variant: str = "proof") -> Path:
    """Where a variant's committed kernel directory lives."""
    spec = LANG_SPECS[lang]
    resolved = variant_for(lang, variant)
    return OPS_KAGGLE_DIR / f"{lang}_train" / f"build{resolved.dir_suffix}"


def kernel_slug_for(lang: str, variant: str = "proof") -> str:
    """The Kaggle slug of a variant. The scale-up has its own kernel."""
    resolved = variant_for(lang, variant)
    return f"tiny-tts-{lang}-train{resolved.dir_suffix}"


def read_training_file(path: str) -> str:
    """Any file under training/ at git HEAD (modules and assets alike)."""
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"HEAD:training/{path}"],
        capture_output=True, text=True, check=True)
    return result.stdout


def read_module_sources() -> dict[str, str]:
    """Embedded module sources, read from git HEAD — not the working tree.

    The committed build/ dir is the pushed artifact; embedding uncommitted
    edits would ship unreviewed code and break the build-freshness invariant
    (a dirty training/ tree must not silently change what a push runs).
    Commit the training change first, then re-assemble.
    """
    return {name: read_training_file(name) for name in EMBEDDED_MODULES}


def earcheck_sentences(lang: str) -> list[str]:
    """First hardtext-<lang> utterance per EARCHECK_CATEGORIES, in order."""
    suite_path = REPO_ROOT / "eval" / "ttseval" / "suites" / f"hardtext-{lang}.jsonl"
    rows = [json.loads(line) for line in suite_path.read_text().splitlines()]
    sentences = []
    for category in EARCHECK_CATEGORIES:
        match = next((r for r in rows if r["category"] == category), None)
        if match is None:
            raise ValueError(f"hardtext-{lang}.jsonl has no {category!r} row")
        sentences.append(match["text"])
    return sentences


def metadata_dict(lang: str, variant: str = "proof") -> dict:
    spec = LANG_SPECS[lang]
    resolved = variant_for(lang, variant)
    return {
        "id": f"joqsocjoq/{kernel_slug_for(lang, variant)}",
        # slug must exactly resolve to the metadata id or first-creation 400s
        "title": f"tiny-tts {lang} train"
                 + (f" {resolved.label}" if resolved.dir_suffix else ""),
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "enable_tpu": False,
        # the mimi encoder transplant asset: 18.5MB binary cannot ride the
        # text embed channel (void-training incident 2026-12-23)
        "dataset_sources": ["joqsocjoq/tiny-tts-mimi-encoder"],
        "kernel_sources": (
            [spec.shard_kernel_id] if spec.shard_kernel_id else []
        ),
        "model_sources": [],
    }


# Kernel-side code spliced after `SHARD_BUILDER = None` for languages whose
# shard arrives as an attached kernel output (ko only). It contains the
# %%CLIP_LIMIT%% token, substituted by the ordinary replacements pass.
# Empty string for every other language keeps their rendered kernels
# byte-identical to the pre-attachment template.
SHARD_ATTACH_SUPPORT = '''

# --- attached shard input (ko only) -------------------------------------
# kernel-metadata.json attaches the shard-build-ko kernel's /kaggle/working
# output as a kernel source; Kaggle mounts it at /kaggle/input/<slug>/ and
# the shard kernel writes its shard under <working>/shard/. That output is
# the same selection build_shard() would produce (same spec, seed 0, limit
# %%CLIP_LIMIT%%), so a valid attachment skips the ~10 GB corpus download
# and shard build; anything missing or short falls back to the in-kernel
# build, which stays the self-contained path.
SHARD_KERNEL_SLUG = "tiny-tts-shard-build-ko"
ATTACHED_INPUT_ROOT = Path("/kaggle/input")
ATTACHED_SHARD_CANDIDATES = (
    ATTACHED_INPUT_ROOT / SHARD_KERNEL_SLUG / "shard",
    ATTACHED_INPUT_ROOT / SHARD_KERNEL_SLUG,
)


def _attached_shard_valid(shard_dir: Path) -> "tuple[bool, str]":
    """The completeness gate the in-kernel build would face downstream:
    exactly %%CLIP_LIMIT%% schema-valid rows and every clip on disk. A
    truncated attachment falls back to the rebuild, never a short shard."""
    manifest = shard_dir / "shard_manifest.jsonl"
    try:
        rows = [json.loads(line) for line in
                manifest.read_text().splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        return False, f"manifest unreadable: {exc}"
    if len(rows) != %%CLIP_LIMIT%%:
        return False, f"{len(rows)} rows, want %%CLIP_LIMIT%%"
    for i, row in enumerate(rows):
        if not isinstance(row.get("transcript"), str) \\
                or not row["transcript"].strip():
            return False, f"row {i} empty transcript"
        if not isinstance(row.get("path"), str):
            return False, f"row {i} bad path"
        if not (row.get("duration") or 0) > 0:
            return False, f"row {i} bad duration"
        if not (shard_dir / row["path"]).is_file():
            return False, f"row {i} clip missing: {row['path']}"
    return True, f"{len(rows)} rows validated"


def _attached_shard_candidates() -> "list[Path]":
    """The expected mount paths, else any shard manifest under the input
    root: the mount layout is Kaggle's choice, and missing it costs a
    multi-hour rebuild that does not fit the session next to training."""
    found = [c for c in ATTACHED_SHARD_CANDIDATES
             if (c / "shard_manifest.jsonl").exists()]
    if found:
        return found
    return sorted(p.parent for p in
                  ATTACHED_INPUT_ROOT.rglob("shard_manifest.jsonl"))


def acquire_shard() -> None:
    """Shard source: the attached shard-build-ko output when it validates,
    else the in-kernel build (same spec and seed, just the slow path)."""
    global SHARD_BUILDER
    candidates = _attached_shard_candidates()
    if not candidates:
        mark("shard_attach_missing", root=str(ATTACHED_INPUT_ROOT))
    for candidate in candidates:
        ok, detail = _attached_shard_valid(candidate)
        if not ok:
            mark("shard_attach_rejected", dir=str(candidate), reason=detail)
            continue
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        for item in candidate.iterdir():
            if item.name == "clips":
                shutil.copytree(item, SHARD_DIR / "clips", dirs_exist_ok=True)
            else:
                shutil.copy2(item, SHARD_DIR / item.name)
        SHARD_BUILDER = "attached-kernel-output"
        mark("shard_source", source="attached-kernel-output",
             dir=str(candidate), rows=detail)
        return
    build_shard()
    mark("shard_source", source="in-kernel-build")
'''


def kernel_source(lang: str, variant: str = "proof") -> str:
    spec = LANG_SPECS[lang]
    resolved = variant_for(lang, variant)
    template = (MODULE_DIR / "kernel_template.py").read_text()
    sources = read_module_sources()
    for asset in spec.embedded_assets:
        sources[asset] = read_training_file(asset)
    marker = "__EMBEDDED_TRAINING_MODULES__"
    if marker not in template:
        raise RuntimeError(f"template is missing {marker}")
    kernel = template.replace(marker, repr(sources))
    # ko-only shard-attach support, spliced after `SHARD_BUILDER = None`;
    # empty for the other languages so their kernels stay byte-identical.
    kernel = kernel.replace(
        "%%SHARD_ATTACH_SUPPORT%%",
        SHARD_ATTACH_SUPPORT if spec.shard_kernel_id else "",
    )
    finetune_desc = spec.finetune_desc
    if finetune_desc is None:
        finetune_desc = (
            "same-language fine-tune of the released\n"
            f"# {spec.lang_name} pocket-tts weights on the "
            f"{spec.corpus_key}-{spec.lang}"
        )
    replacements = {
        "%%FINETUNE_DESC%%": finetune_desc,
        "%%LANG%%": spec.lang,
        "%%LANG_UPPER%%": spec.lang_upper,
        "%%LANG_NAME%%": spec.lang_name,
        "%%VARIANT_LABEL%%": resolved.label,
        "%%CORPUS_KEY%%": spec.corpus_key,
        "%%CORPUS_SIZE_GB%%": spec.corpus_size_gb,
        "%%ALIGNER_MODEL%%": spec.aligner_model,
        "%%MODEL_CONFIG_YAML%%": spec.model_config_yaml,
        "%%TRAIN_PRESET%%": spec.train_preset,
        "%%OUT_DIR%%": spec.out_dir_name,
        "%%RUN_CONFIG_NAME%%": spec.run_config_name,
        "%%CLIP_LIMIT%%": str(resolved.clip_count),
        "%%CLIP_COUNT_NOTE%%": str(resolved.clip_count),
        "%%MIN_CLIPS%%": str(resolved.min_clips),
        "%%TRAIN_STEPS%%": str(resolved.train_steps),
        "%%TRAIN_MAX_SECONDS%%": resolved.train_max_seconds,
        "%%EARCHECK_SENTENCES%%": json.dumps(earcheck_sentences(lang),
                                             ensure_ascii=False, indent=4),
        "%%CONFIG_NOTE_LINE%%": (
            f'    "model_config_note": {json.dumps(spec.config_note)},\n'
            if spec.config_note else ""
        ),
        "%%CONFIG_EXTRA%%": spec.config_extra,
        # es/fr/de keep the direct build_shard() call; ko routes through
        # acquire_shard() (attached kernel output with in-kernel fallback).
        "%%SHARD_ACQUIRE%%": (
            "acquire_shard()" if spec.shard_kernel_id else "build_shard()"
        ),
    }
    for token, value in replacements.items():
        kernel = kernel.replace(token, value)
    leftovers = [t for t in replacements if t in kernel]
    if leftovers:
        raise RuntimeError(f"unrendered tokens in {lang} kernel: {leftovers}")
    return kernel


def assemble(lang: str, destination: Path, variant: str = "proof") -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source(lang, variant)
    ast.parse(kernel)  # assembly-time syntax check of the rendered kernel
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata_dict(lang, variant), indent=2) + "\n"
    )
    spec = LANG_SPECS[lang]
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel),
            "variant": variant_for(lang, variant).name,
            "clip_count": variant_for(lang, variant).clip_count,
            "train_steps": variant_for(lang, variant).train_steps,
            "embedded": list(read_module_sources())
            + list(spec.embedded_assets)}


def push_command(kernel_dir: Path) -> str:
    return (
        f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
        f"unset KAGGLE_KEY && kaggle kernels push -p ."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=sorted(LANG_SPECS),
                        help="language kernel to assemble")
    parser.add_argument("--variant", default="proof", choices=("proof", "scaleup"),
                        help="kernel shape: the first-shard proof (default) "
                             "or the scale-up (es/fr/de)")
    parser.add_argument("--out", default=None,
                        help="kernel directory to assemble into "
                             "(default: ops/kaggle/<lang>_train/build)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact kernel.py, metadata and push command; write nothing")
    args = parser.parse_args(argv)

    spec = LANG_SPECS[args.lang]
    resolved = variant_for(args.lang, args.variant)
    out = Path(args.out) if args.out else build_dir_for(args.lang, args.variant)

    if args.dry_run:
        print("=== kernel.py (exact contents) ===")
        print(kernel_source(args.lang, args.variant))
        print("=== kernel-metadata.json ===")
        print(json.dumps(metadata_dict(args.lang, args.variant), indent=2))
        print("=== push command (run manually after user confirmation) ===")
        print(push_command(out))
        return 0

    result = assemble(args.lang, out, args.variant)
    print(json.dumps(result, indent=2))
    print(f"\nvariant {resolved.name}: {resolved.clip_count} clips, "
          f"{resolved.train_steps} steps, "
          f"{resolved.train_max_seconds}s training backstop")
    print("push when cleared:")
    print(f"  {push_command(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
