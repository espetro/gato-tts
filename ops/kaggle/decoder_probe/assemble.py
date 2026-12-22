"""Assemble the Kaggle decoder floor-probe kernel.

Packaging only: writes build/kernel.py + build/kernel-metadata.json. The
coordinator pushes and owns the GPU budget; nothing here runs remotely.

The kernel embeds training/decoder_probe.py and the ttseval scoring subset
from git HEAD, so commit first, then re-assemble.

Usage: python3 assemble.py [--out DIR]
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = Path(__file__).resolve().parent
KERNEL_ID = "joqsocjoq/tiny-tts-decoder-probe"

# repo path -> path under the kernel's source root
EMBEDDED = {
    "training/decoder_probe.py": "training/decoder_probe.py",
    **{
        f"eval/ttseval/{name}": f"ttseval/{name}"
        for name in (
            "__init__.py", "score.py", "en_normalize.py", "en_normalize_v3.py",
            "en_normalize_v4.py", "es_normalize_v1.py", "fr_normalize_v1.py",
            "de_normalize_v1.py", "ko_normalize_v1.py", "ml_normalize_common.py",
            "es_normalize_v2.py", "fr_normalize_v2.py", "de_normalize_v2.py",
            "ko_normalize_v2.py", "ml_normalize_common_v2.py", "ml_spoken_numbers_v1.py",
            "asr/__init__.py", "asr/base.py", "asr/faster_whisper_asr.py", "asr/whisper_asr.py",
        )
    },
}


def read_sources() -> dict[str, str]:
    sources = {"training/__init__.py": ""}
    for repo_path, target in EMBEDDED.items():
        sources[target] = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"HEAD:{repo_path}"],
            capture_output=True, text=True, check=True).stdout
    return sources


def metadata_dict() -> dict:
    return {
        "id": KERNEL_ID,
        "title": "tiny-tts decoder probe",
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
    marker = "__EMBEDDED_SOURCES__"
    if template.count(marker) != 1:
        raise RuntimeError(f"template must contain {marker} exactly once")
    return template.replace(marker, repr(read_sources()))


def assemble(destination: Path) -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    kernel = kernel_source()
    ast.parse(kernel)
    (destination / "kernel.py").write_text(kernel)
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata_dict(), indent=2) + "\n")
    return {"kernel_dir": str(destination), "kernel_bytes": len(kernel)}


def push_command(kernel_dir: Path) -> str:
    return (f"cd {kernel_dir} && set -a && . {REPO_ROOT}/.env && set +a && "
            "unset KAGGLE_KEY && kaggle kernels push -p .")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(MODULE_DIR / "build"))
    out = Path(parser.parse_args(argv).out)
    print(json.dumps(assemble(out), indent=2))
    print(f"push (coordinator only):\n  {push_command(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
