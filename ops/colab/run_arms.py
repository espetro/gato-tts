"""Runs inside a Colab GPU session: set up from the Drive bundle, time, train, save back.

    python run_arms.py time  --drive DIR                # 50 steps per precision
    python run_arms.py train --drive DIR --dtype fp32   # plain-text arm, then IPA arm

Every finished checkpoint is copied to DIR/runs/<arm>, and a new session continues
from there. Training stops with a checkpoint when --max-seconds runs out.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/content/tt")
FORK = ROOT / "fork"
DEPS = ["numpy>=2", "pydantic", "sentencepiece", "tokenizers", "safetensors", "einops",
        "scipy", "soundfile", "sphn", "huggingface_hub", "requests", "typing_extensions",
        "typer", "fastapi", "uvicorn", "python-multipart", "transformers"]
ARMS = {"text": [], "ipa": ["--student-text", "ipa-es"]}


def setup(bundle: Path) -> None:
    """Copy, check and unpack each tar once per session, in parallel."""
    ROOT.mkdir(parents=True, exist_ok=True)

    def unpack(want: str, name: str) -> None:
        done = ROOT / f".{name}.done"
        if done.exists():
            return
        local = Path("/content") / name
        shutil.copyfile(bundle / name, local)
        got = subprocess.run(["sha256sum", local], check=True, capture_output=True,
                             text=True).stdout.split()[0]
        if got != want:
            raise SystemExit(f"{name}: checksum mismatch, upload it again")
        subprocess.run(["tar", "xf", local, "-C", ROOT, "--no-same-owner"], check=True)
        local.unlink()
        done.touch()

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda line: unpack(*line.split()),
                      (bundle / "SHA256SUMS").read_text().splitlines()))
    subprocess.run(["uv", "pip", "install", "--system", "--quiet", *DEPS], check=True)


def pilot(arm: str, out: Path, dtype: str, *extra: str) -> int:
    cmd = [sys.executable, "-m", "training.pilot", "--device", "cuda", "--dtype", dtype,
           "--model-backend", "pocket", "--fork-path", str(FORK),
           "--train-preset", "es-distill", "--student-shape", "w512",
           "--manifest", str(ROOT / "data/split_train.jsonl"),
           "--valid-manifest", str(ROOT / "data/split_valid_latents.jsonl"),
           "--sample-sentences-file", str(ROOT / "sample-sentences.txt"),
           "--steps", "10000", "--batch-size", "16", "--artifact-dir", str(out),
           *ARMS[arm], *extra]
    # Offline: the bundle holds the exact weights, and the session has no account token.
    env = {**os.environ, "HF_HUB_CACHE": str(ROOT / "hub"), "HF_HUB_OFFLINE": "1"}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stdout.log").open("a") as log:
        return subprocess.run(cmd, cwd=FORK, env=env, stdout=log, stderr=log).returncode


def steps(out: Path) -> list[dict]:
    log = out / "train_log.jsonl"
    if not log.exists():
        return []
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.endswith("}")]
    return [r for r in rows if r.get("event") == "step"]


def tail(out: Path) -> str:
    return "\n".join((out / "stdout.log").read_text().splitlines()[-25:])


def time_arms(drive: Path) -> None:
    report = {}
    for dtype in ("fp32", "fp16"):
        out = ROOT / f"timing-{dtype}"
        shutil.rmtree(out, ignore_errors=True)
        t0 = time.time()
        code = pilot("ipa", out, dtype, "--stop-step", "50", "--ckpt-every", "50", "--keep", "1")
        rows = steps(out)
        report[dtype] = {
            "exit": code, "steps": len(rows), "wall_s": round(time.time() - t0),
            "median_s_per_step": rows and statistics.median(r["s_per_step"] for r in rows[5:]),
            "last_loss": rows and rows[-1]["loss"],
            "peak_vram_mb": rows and max(r["peak_vram_mb"] for r in rows)}
        print(dtype, json.dumps(report[dtype]), flush=True)
        if code:
            print(tail(out), flush=True)
    (drive / "timing.json").write_text(json.dumps(report, indent=1))


def copy_finished(out: Path, dst: Path) -> None:
    """Copy new files to Drive; a checkpoint counts once its .meta.json exists."""
    for src in sorted(p for p in out.rglob("*") if p.is_file()):
        to = dst / src.relative_to(out)
        if src.suffix == ".pt" and not src.with_name(src.name + ".meta.json").exists():
            continue
        part = to.with_name(to.name + ".part")
        try:
            if to.exists() and to.stat().st_size == src.stat().st_size:
                continue
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, part)
        except FileNotFoundError:
            if src.exists():
                raise
            part.unlink(missing_ok=True)
            continue  # the trainer pruned this checkpoint while we were copying
        part.replace(to)


def train(drive: Path, arms: list[str], dtype: str, stop: int, max_seconds: float) -> None:
    deadline = time.time() + max_seconds
    for arm in arms:
        out, dst = ROOT / "runs" / arm, drive / "runs" / arm
        if dst.exists() and not out.exists():
            shutil.copytree(dst, out, ignore=shutil.ignore_patterns("*.part"))
        final = out / f"ckpt_step_{stop:08d}.safetensors"
        if final.exists():
            print(arm, "already finished", flush=True)
            continue
        finished = threading.Event()

        def report() -> None:
            while not finished.wait(60):
                copy_finished(out, dst)
                if rows := steps(out):
                    r = rows[-1]
                    print(f"{arm} step {r['step']}/{stop} loss {r['loss']:.4f} "
                          f"{r['s_per_step']:.2f} s/step", flush=True)

        watcher = threading.Thread(target=report, daemon=True)
        watcher.start()
        code = pilot(arm, out, dtype, "--stop-step", str(stop), "--ckpt-every", "250",
                     "--keep", "8", "--max-seconds", str(max(60, int(deadline - time.time()))))
        finished.set()
        watcher.join()
        if code == 0:
            ckpt = out / "checkpoints" / f"ckpt_step_{stop:08d}.pt"
            subprocess.run([sys.executable, str(ROOT / "export_ckpt.py"), str(ckpt), "--out", str(final),
                            "--shape", "w512", "--fork", str(FORK), *ARMS[arm]], check=True,
                           env={**os.environ, "TINY_TTS_FORK": str(FORK),
                                "HF_HUB_CACHE": str(ROOT / "hub"), "HF_HUB_OFFLINE": "1"})
        copy_finished(out, dst)
        print(arm, "exit", code, flush=True)
        if code:
            print(tail(out), flush=True)
            return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["time", "train"])
    ap.add_argument("--drive", type=Path, required=True)
    ap.add_argument("--arm", choices=list(ARMS), help="train only this arm (default: both)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--stop-step", type=int, default=1000)
    ap.add_argument("--max-seconds", type=float, default=6000)
    args = ap.parse_args()
    t0 = time.time()
    setup(args.drive)
    print(f"setup {time.time() - t0:.0f} s", flush=True)
    if args.action == "time":
        time_arms(args.drive)
    else:
        train(args.drive, [args.arm] if args.arm else list(ARMS), args.dtype, args.stop_step, args.max_seconds)


if __name__ == "__main__":
    main()
