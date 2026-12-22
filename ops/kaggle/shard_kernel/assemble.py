"""Assemble the CPU shard-build kernel (MLS proof).

Packaging only: this builds a script-kernel directory (kernel.py +
kernel-metadata.json); pushing is a manual, user-confirmed step (autonomy
policy, Kaggle rules of engagement). The kernel embeds the current
`training/shardprep.py` so the pushed bytes are reproducible from this repo;
regenerate `build/` after any shardprep change.

The kernel picks its shard builder by corpus size: the reservoir builder
(streams the corpus, never stages it) for corpora that do not fit the kernel
disk, the download builder for the rest. See `builder_for`.

Plumbing facts reused from ops/kaggle/pilot (docs/research/2026-12-22-kaggle-plumbing.md):
stdout is a JSONL log stream; artifacts go to /kaggle/working; internet works
with enable_internet. CPU-only: no enable_gpu, no machine_shape.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL_DIR = Path(__file__).resolve().parent
KERNEL_SLUG = "tiny-tts-shard-build-es"
KERNEL_ID = f"joqsocjoq/{KERNEL_SLUG}"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.shardprep import get_spec, should_use_reservoir  # noqa: E402

# Modules embedded into the kernel, written to /kaggle/working at kernel start.
EMBEDDED_MODULES = ["shardprep.py"]


def read_module_sources() -> dict[str, str]:
    """Read embedded module sources from git HEAD — not the working tree.

    The committed build/ dir is the pushed artifact; embedding uncommitted
    edits would ship unreviewed code and break the build-freshness
    invariant. Commit the training change first, then re-assemble.
    """
    sources = {}
    for name in EMBEDDED_MODULES:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:training/{name}"],
            capture_output=True, text=True, check=True)
        source = result.stdout
        ast.parse(source)
        sources[name] = source
    return sources


def metadata_dict(lang: str = "es") -> dict:
    slug = f"tiny-tts-shard-build-{lang}"
    return {
        "id": f"joqsocjoq/{slug}",
        "title": f"tiny-tts shard build {lang}",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


LANG_CORPUS = {"es": "mls", "fr": "mls", "de": "mls", "ko": "zeroth_korean"}


def builder_for(lang: str) -> str:
    """Which shard builder the kernel for `lang` uses.

    The reservoir builder streams the corpus and never stages it on disk, so
    it is the only one that can build a shard for a corpus bigger than the
    kernel disk (21.0 GB); the download builder stays for the corpora that
    fit and whose shards already exist.
    """
    corpus = LANG_CORPUS[lang]
    spec = get_spec(corpus, lang)
    return "reservoir" if should_use_reservoir(spec) else "streaming"


def kernel_source(lang: str = "es") -> str:
    template = (KERNEL_DIR / "kernel_template.py").read_text()
    sources = read_module_sources()
    marker = "__EMBEDDED_SHARDPREP__"
    if marker not in template:
        raise RuntimeError(f"template is missing {marker}")
    corpus = LANG_CORPUS[lang]
    template = template.replace('CORPUS = "mls"', f'CORPUS = "{corpus}"', 1)
    template = template.replace('LANG = "es"', f'LANG = "{lang}"', 1)
    template = template.replace('BUILDER = "auto"', f'BUILDER = "{builder_for(lang)}"', 1)
    return template.replace(marker, repr(sources))


def assemble(destination: Path, lang: str = "es") -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source(lang)
    ast.parse(kernel)
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata_dict(lang), indent=2) + "\n"
    )
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel),
            "lang": lang, "builder": builder_for(lang),
            "embedded": list(read_module_sources())}


def push_command(kernel_dir: Path) -> str:
    return (
        f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
        "unset KAGGLE_KEY && kaggle kernels push -p ."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(KERNEL_DIR / "build"),
                        help="kernel directory to assemble into")
    parser.add_argument("--lang", default="es", choices=sorted(LANG_CORPUS),
                        help="language shard to build")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact kernel.py, metadata and push command; write nothing")
    args = parser.parse_args(argv)

    if args.dry_run:
        print("=== kernel.py (exact contents) ===")
        print(kernel_source(args.lang))
        print("=== kernel-metadata.json ===")
        print(json.dumps(metadata_dict(args.lang), indent=2))
        print("=== push command (run manually after user confirmation) ===")
        print(push_command(Path(args.out)))
        return 0
    print(json.dumps(assemble(Path(args.out), lang=args.lang), indent=2))
    print("push (manual, after user confirmation):")
    print(f"  {push_command(Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
