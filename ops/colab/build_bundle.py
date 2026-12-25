#!/usr/bin/env python3
"""Pack everything a Colab GPU session needs to distill a student: one folder to upload to Drive.

Usage:
    .venv/bin/python ops/colab/build_bundle.py es --out /Volumes/KeVagiBe/agents/cache/tiny-tts/colab-es-v1

Writes code.tar (pinned fork with this repo's training modules, manifests, latents,
teacher weights), clips-N.tar (the audio), SHA256SUMS and distill.ipynb.
The audio and the teacher weights are not ours to publish: private Drive folder only.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from distill_mps import FORK, REPO, RUNS  # noqa: E402

ROOT = "/content/tt"  # where run_arms.py unpacks the tars
HUB = Path.home() / ".cache/huggingface/hub"
LANG = {"es": "spanish", "fr": "french", "de": "german"}
CLIP_TARS = 3


def add_text(tar: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def hub_files(lang: str) -> list[tuple[Path, str]]:
    """Cached files the config names by hf:// URL, laid out so an offline hub finds them."""
    out = []
    for line in (FORK / f"pocket_tts/config/{LANG[lang]}.yaml").read_text().splitlines():
        key, _, url = line.strip().partition(": ")
        if key not in ("weights_path", "tokenizer_path") or not url.startswith("hf://"):
            continue
        path, revision = url.removeprefix("hf://").split("@")
        org, repo, name = path.split("/", 2)
        rel = f"models--{org}--{repo}/snapshots/{revision}/{name}"
        out.append(((HUB / rel).resolve(strict=True), f"hub/{rel}"))
    return out


def pack_code(out: Path, lang: str, data: Path, clip_name: dict[str, str]) -> Path:
    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        skip = "__pycache__" in info.name or info.name.startswith("fork/pocket_tts/config/ttseval-finetuned")
        return None if skip or info.name.startswith("fork/training/assets") else info

    target = out / "code.tar"
    with tarfile.open(target, "w") as tar:
        ours = {f.name for f in (REPO / "training").glob("*.py")}
        for child in sorted(FORK.iterdir()):
            if child.name != "training":
                tar.add(child, f"fork/{child.name}", filter=keep)
        for child in sorted((FORK / "training").iterdir()):
            if child.name not in ours or child.name == "train_utils.py":
                tar.add(child, f"fork/training/{child.name}", filter=keep)
        for name in sorted(ours):  # the repo's copy, not whatever the fork last ran
            tar.add(REPO / "training" / name, f"fork/training/{name}")
        tar.add(REPO / "training/assets/mimi_encoder.safetensors",
                "fork/training/assets/mimi_encoder.safetensors")
        tar.add(REPO / "ops/export_ckpt.py", "export_ckpt.py")
        tar.add(Path(__file__).with_name("run_arms.py"), "run_arms.py")
        tar.add(REPO / f"configs/{lang}-sample-sentences.txt", "sample-sentences.txt")
        for src, name in hub_files(lang):
            tar.add(src, name)
        latents: set[str] = set()  # chunks can be shared by train and valid
        for name in ("split_train", "split_valid", "split_train_latents", "split_valid_latents"):
            rows = [json.loads(line) for line in (data / f"{name}.jsonl").open()]
            for row in rows:
                row["path"] = f"{ROOT}/{clip_name[row['path']]}"
            add_text(tar, f"data/{name}.jsonl",
                     "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            meta = data / f"{name}.meta.json"
            if meta.exists():
                tar.add(meta, f"data/{meta.name}")
            latents.update(r["latents_file"] for r in rows if "latents_file" in r)
        for rel in sorted(latents):
            tar.add(data / rel, f"data/{rel}")
    return target


def pack_clips(target: Path, clips: list[tuple[str, str]]) -> Path:
    with tarfile.open(target, "w") as tar:
        for src, name in clips:
            tar.add(src, name)
    return target


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=sorted(LANG))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    args = ap.parse_args()
    data = args.data_dir or RUNS / f"{args.lang}-mps-scaleup-v1"
    args.out.mkdir(parents=True, exist_ok=True)

    clip_name: dict[str, str] = {}
    for split in ("split_train", "split_valid"):
        for line in (data / f"{split}.jsonl").open():
            path = Path(json.loads(line)["path"])
            # consume-es0000-full/clips/x.flac -> clips/consume-es0000-full/x.flac
            clip_name[str(path)] = f"clips/{path.parent.parent.name}/{path.name}"
    if len(set(clip_name.values())) != len(clip_name):
        raise SystemExit("two clips map to the same name in the bundle")
    clips = sorted(clip_name.items(), key=lambda kv: kv[1])
    with ThreadPoolExecutor() as pool:
        jobs = [pool.submit(pack_code, args.out, args.lang, data, clip_name)]
        jobs += [pool.submit(pack_clips, args.out / f"clips-{i}.tar", clips[i::CLIP_TARS])
                 for i in range(CLIP_TARS)]
        tars = [job.result() for job in jobs]
        sums = list(pool.map(sha256, tars))
    (args.out / "SHA256SUMS").write_text(
        "".join(f"{s}  {t.name}\n" for s, t in zip(sums, tars)))
    shutil.copy2(Path(__file__).with_name("distill.ipynb"), args.out / "distill.ipynb")
    for t in tars:
        print(f"{t.name}: {os.path.getsize(t) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
