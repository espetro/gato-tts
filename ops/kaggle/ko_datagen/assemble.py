"""Assemble the Kaggle ko teacher-synthesis (datagen) kernel.

Packaging only: builds ops/kaggle/ko_datagen/build/ (kernel.py +
kernel-metadata.json). Pushing is a manual, user-confirmed step — the
coordinator owns pushes. The kernel embeds the committed training modules
(read from git HEAD, same invariant as the shard/train assemblers): a dirty
training/ tree must not silently change what a push runs.

Usage: python3 assemble.py [--out DIR] [--dry-run]
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parent

KERNEL_SLUG = "tiny-tts-ko-datagen"
KERNEL_ID = f"joqsocjoq/{KERNEL_SLUG}"

# Embedded as the `training` package inside the kernel: ko_datagen imports
# training.shardprep, so the package layout must be preserved.
EMBEDDED_MODULES = ["__init__.py", "shardprep.py", "ko_datagen.py"]


def read_module_sources() -> dict[str, str]:
    sources: dict[str, str] = {}
    for name in EMBEDDED_MODULES:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:training/{name}"],
            capture_output=True, text=True, check=True)
        source = result.stdout
        ast.parse(source)
        sources[name] = source
    return sources


def metadata_dict() -> dict:
    return {
        "id": KERNEL_ID,
        "title": "tiny-tts ko datagen",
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


def kernel_source() -> str:
    template = (MODULE_DIR / "kernel_template.py").read_text()
    sources = read_module_sources()
    marker = "__EMBEDDED_TRAINING_MODULES__"
    if marker not in template:
        raise RuntimeError(f"template is missing {marker}")
    return template.replace(marker, repr(sources))


def assemble(destination: Path) -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source()
    ast.parse(kernel)
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata_dict(), indent=2) + "\n")
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel),
            "embedded": list(read_module_sources())}


def push_command(kernel_dir: Path) -> str:
    return (
        f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
        "unset KAGGLE_KEY && kaggle kernels push -p ."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(MODULE_DIR / "build"),
                        help="kernel directory to assemble into")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact kernel.py, metadata and push "
                             "command; write nothing")
    args = parser.parse_args(argv)

    if args.dry_run:
        print("=== kernel.py (exact contents) ===")
        print(kernel_source())
        print("=== kernel-metadata.json ===")
        print(json.dumps(metadata_dict(), indent=2))
        print("=== push command (run manually after user confirmation) ===")
        print(push_command(Path(args.out)))
        return 0
    print(json.dumps(assemble(Path(args.out)), indent=2))
    print("push (manual, after user confirmation):")
    print(f"  {push_command(Path(args.out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
