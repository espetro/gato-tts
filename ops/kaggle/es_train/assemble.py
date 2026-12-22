"""Assemble the Kaggle first-shard fine-tune kernels for es/fr/de/ko.

Packaging only: this script builds a kernel directory (kernel.py +
kernel-metadata.json) per language that the coordinator pushes with the
`kaggle` CLI after user confirmation. Nothing here pushes or runs remotely.

Usage: python3 assemble.py <lang> [--out DIR] [--dry-run]

`python3 assemble.py es` regenerates ops/kaggle/es_train/build/ (the kernel
currently running on Kaggle); fr/de/ko land in ops/kaggle/<lang>_train/build/.
One kernel_template.py renders all four languages: the per-language knobs
(corpus, aligner, model config, train preset, ear-check sentences, output
naming) live in LANG_SPECS below and are substituted as %%TOKENS%%. See
docs/research/2026-12-22-train-kernel-generalization.md.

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
    "dtypesel.py",
    "checkpoint.py",
    "tinymodel.py",
    "shardprep.py",
]

# Ear-check categories: the first utterance of each, in this order, one per
# hard category (mirrors the es kernel's numbers/dates/abbrev pick).
EARCHECK_CATEGORIES = ("numbers", "dates", "abbreviations")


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
    config_note: str | None   # extra run-record line when the config is provisional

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
        # No released korean.yaml in the pinned fork (design doc section 5):
        # spanish.yaml anchors Mimi + architecture until the ko preset exists.
        model_config_yaml="pocket_tts/config/spanish.yaml",
        train_preset="ko-finetune",
        config_note="provisional: no released korean.yaml; ko train preset "
                   "not built yet (design doc section 5)",
    ),
}


def read_module_sources() -> dict[str, str]:
    """Embedded module sources, read from git HEAD — not the working tree.

    The committed build/ dir is the pushed artifact; embedding uncommitted
    edits would ship unreviewed code and break the build-freshness invariant
    (a dirty training/ tree must not silently change what a push runs).
    Commit the training change first, then re-assemble.
    """
    sources: dict[str, str] = {}
    for name in EMBEDDED_MODULES:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:training/{name}"],
            capture_output=True, text=True, check=True)
        sources[name] = result.stdout
    return sources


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


def metadata_dict(lang: str) -> dict:
    spec = LANG_SPECS[lang]
    return {
        "id": spec.kernel_id,
        # slug must exactly resolve to the metadata id or first-creation 400s
        "title": f"tiny-tts {lang} train",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "enable_tpu": False,
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def kernel_source(lang: str) -> str:
    spec = LANG_SPECS[lang]
    template = (MODULE_DIR / "kernel_template.py").read_text()
    sources = read_module_sources()
    marker = "__EMBEDDED_TRAINING_MODULES__"
    if marker not in template:
        raise RuntimeError(f"template is missing {marker}")
    kernel = template.replace(marker, repr(sources))
    replacements = {
        "%%LANG%%": spec.lang,
        "%%LANG_UPPER%%": spec.lang_upper,
        "%%LANG_NAME%%": spec.lang_name,
        "%%CORPUS_KEY%%": spec.corpus_key,
        "%%CORPUS_SIZE_GB%%": spec.corpus_size_gb,
        "%%ALIGNER_MODEL%%": spec.aligner_model,
        "%%MODEL_CONFIG_YAML%%": spec.model_config_yaml,
        "%%TRAIN_PRESET%%": spec.train_preset,
        "%%OUT_DIR%%": spec.out_dir_name,
        "%%RUN_CONFIG_NAME%%": spec.run_config_name,
        "%%EARCHECK_SENTENCES%%": json.dumps(earcheck_sentences(lang),
                                             ensure_ascii=False, indent=4),
        "%%CONFIG_NOTE_LINE%%": (
            f'    "model_config_note": {json.dumps(spec.config_note)},\n'
            if spec.config_note else ""
        ),
    }
    for token, value in replacements.items():
        kernel = kernel.replace(token, value)
    leftovers = [t for t in replacements if t in kernel]
    if leftovers:
        raise RuntimeError(f"unrendered tokens in {lang} kernel: {leftovers}")
    return kernel


def assemble(lang: str, destination: Path) -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source(lang)
    ast.parse(kernel)  # assembly-time syntax check of the rendered kernel
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata_dict(lang), indent=2) + "\n"
    )
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel),
            "embedded": list(read_module_sources())}


def push_command(kernel_dir: Path) -> str:
    return (
        f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
        f"unset KAGGLE_KEY && kaggle kernels push -p ."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=sorted(LANG_SPECS),
                        help="language kernel to assemble")
    parser.add_argument("--out", default=None,
                        help="kernel directory to assemble into "
                             "(default: ops/kaggle/<lang>_train/build)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact kernel.py, metadata and push command; write nothing")
    args = parser.parse_args(argv)

    spec = LANG_SPECS[args.lang]
    out = Path(args.out) if args.out else spec.default_build_dir

    if args.dry_run:
        print("=== kernel.py (exact contents) ===")
        print(kernel_source(args.lang))
        print("=== kernel-metadata.json ===")
        print(json.dumps(metadata_dict(args.lang), indent=2))
        print("=== push command (run manually after user confirmation) ===")
        print(push_command(out))
        return 0

    result = assemble(args.lang, out)
    print(json.dumps(result, indent=2))
    print("\npush when cleared:")
    print(f"  {push_command(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
