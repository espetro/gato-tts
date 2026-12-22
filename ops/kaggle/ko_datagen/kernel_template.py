"""GPU kernel: ko teacher-synthesis-to-manifest shard (data-gen distillation).

Builds a 320-clip Korean training shard by synthesizing Zeroth-Korean
transcripts with the Qwen3-TTS-12Hz-0.6B-Base teacher (voice cloning), then
writes the upstream manifest schema the ko-train kernel consumes. Design:
docs/research/2026-12-22-ko-datagen-design.md.

Pipeline (all artifacts under /kaggle/working):

1. harvest_zeroth: ONE streaming pass over the ~10 GB zeroth tarball —
   collects every train-part transcript (the text pool) and reservoir-
   samples reader clips as voice-clone references. The archive is never
   written to disk.
2. refs_to_voices: one ref per reader, want >= 12 distinct voices so the
   10% speaker cap holds without relaxation.
3. run_datagen: synthesize limit*oversample text+voice jobs in bf16 on T4
   (NEVER fp16 — NaN logits, measured 2026-12-22), wav clips to clips/.
4. filter: duration [1 s, 12 s] + faster-whisper-small round-trip CER
   gate (<= 0.30), then speaker-cap balancing, then
   shard_manifest.jsonl + shard_manifest.provenance.json +
   datagen_clips.jsonl (per-attempt provenance sidecar).

stdout carries KO-DATAGEN MARK lines only; artifacts are files.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKING = Path("/kaggle/working")
if not WORKING.exists():  # local dry run
    WORKING = Path("build/local-run").resolve()
PKG_DIR = WORKING / "training"
OUT_DIR = WORKING / "shard"
BOOTSTRAP_LOG = WORKING / "bootstrap.log"

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
ZEROTH_URL = "https://openslr.org/resources/40/zeroth_korean.tar.gz"
PART_PREFIX = "train"
LIMIT = 320
SEED = 0
OVERSAMPLE = 1.3
WANT_VOICES = 12
MAX_CER = 0.30
ASR_CHECK = True
MIN_REF_SEC = 3.0
MAX_REF_SEC = 10.0
WALL_BUDGET_S = 8 * 3600  # Kaggle GPU sessions cap ~12 h; stay well under

EMBEDDED_FILES = __EMBEDDED_TRAINING_MODULES__

marker_state = {"t0": time.time()}


def mark(step: str, **fields) -> None:
    record = {"step": step, "t": round(time.time() - marker_state["t0"], 1),
              **fields}
    print("KO-DATAGEN " + json.dumps(record, ensure_ascii=False), flush=True)
    with open(BOOTSTRAP_LOG, "a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(cmd: list[str], check: bool = True) -> None:
    mark("cmd", cmd=" ".join(cmd[:8]) + (" ..." if len(cmd) > 8 else ""))
    with open(BOOTSTRAP_LOG, "a") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                text=True)
    if check and result.returncode != 0:
        mark("cmd_failed", returncode=result.returncode)
        raise SystemExit(f"command failed ({result.returncode}): {cmd[0]}")


def check_gpu() -> None:
    if not shutil.which("nvidia-smi"):
        raise SystemExit("no nvidia-smi: machine_shape did not give us a GPU")


def install_deps() -> None:
    # Same install the qwen3-tts lanes kernel proved on Kaggle (pip ~30 s,
    # weights auto-download). qwen-tts pins transformers==4.57.3; the lane
    # kernels verified that downgrade is safe on the image.
    run([sys.executable, "-m", "pip", "install", "-q",
         "qwen-tts", "soundfile", "scipy"])
    if ASR_CHECK:
        run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"])
    mark("deps_installed", asr_check=ASR_CHECK)


def write_embedded() -> None:
    for name, content in EMBEDDED_FILES.items():
        target = PKG_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    sys.path.insert(0, str(WORKING))
    mark("embedded_ready", modules=sorted(EMBEDDED_FILES))


def harvest() -> tuple[list, list]:
    from training.ko_datagen import harvest_zeroth

    mark("harvest_start", url=ZEROTH_URL, part_prefix=PART_PREFIX,
         want_refs=WANT_VOICES)

    def progress(message: str) -> None:
        mark("harvest_progress", message=message[:200])

    jobs, refs = harvest_zeroth(
        ZEROTH_URL, want_refs=WANT_VOICES * 4, seed=SEED,
        min_ref_sec=MIN_REF_SEC, max_ref_sec=MAX_REF_SEC,
        part_prefix=PART_PREFIX, on_progress=progress)
    mark("harvest_done", texts=len(jobs), ref_clips=len(refs),
         ref_speakers=len({r.speaker for r in refs}))
    if len(refs) < WANT_VOICES:
        raise SystemExit(
            f"only {len(refs)} ref clips with transcripts; need >={WANT_VOICES}")
    return jobs, refs


def build_voices(refs) -> list:
    from training.ko_datagen import refs_to_voices

    voices = refs_to_voices(refs, OUT_DIR / "refs", want=WANT_VOICES,
                            seed=SEED)
    mark("voices_ready", count=len(voices),
         speakers=[v.voice_id for v in voices])
    return voices


def run_synthesis(jobs, voices) -> dict:
    import torch
    from training.ko_datagen import qwen_clone_synthesizer, run_datagen

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # bf16 on T4, fp32 on CPU; fp16 is broken on sm_75 (NaN logits).
    synth = qwen_clone_synthesizer(MODEL_ID, device=device, dtype="auto")
    mark("model_ready", device=device,
         gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")

    transcriber = None
    if ASR_CHECK:
        from training.ko_datagen import whisper_transcriber
        # whisper-small on the same GPU; int8 keeps T4 memory trivial.
        transcriber = whisper_transcriber(
            model_size="small", device="cuda" if device == "cuda" else "cpu",
            compute_type="int8" if device == "cuda" else "int8")
        mark("asr_ready")

    def progress(message: str) -> None:
        mark("synth_progress", message=message[:200])

    t0 = time.time()
    result = run_datagen(
        jobs, voices, OUT_DIR, synth, limit=LIMIT, seed=SEED,
        language="Korean", lang="ko", transcriber=transcriber,
        max_cer=MAX_CER, oversample=OVERSAMPLE,
        teacher_model=MODEL_ID, text_source="zeroth-korean",
        on_progress=progress, deadline=marker_state["t0"] + WALL_BUDGET_S)
    if result["wall_budget_exceeded"]:
        mark("wall_budget_exceeded", budget_s=WALL_BUDGET_S,
             attempted=result["attempted"], kept=result["kept"],
             limit=LIMIT)
    result["synth_wall_seconds"] = round(time.time() - t0, 1)
    mark("datagen_done", **{k: result[k] for k in
                            ("attempted", "kept", "kept_after_filter")
                            if k in result})
    return result


def write_summary(result: dict, exit_code: int = 0) -> None:
    manifest = OUT_DIR / "shard_manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()] \
        if manifest.exists() else []
    sidecar = OUT_DIR / "datagen_clips.jsonl"
    cer_values = []
    if sidecar.exists():
        for line in sidecar.read_text().splitlines():
            row = json.loads(line)
            if row.get("cer") is not None and row.get("in_shard"):
                cer_values.append(row["cer"])
    synth_secs = [r["synth_seconds"] for r in
                  (json.loads(l) for l in sidecar.read_text().splitlines())
                  if r.get("synth_seconds")] if sidecar.exists() else []
    audio_secs = [r["audio_seconds"] for r in
                  (json.loads(l) for l in sidecar.read_text().splitlines())
                  if r.get("audio_seconds")] if sidecar.exists() else []
    summary = {
        "exit_code": exit_code,
        "model": MODEL_ID,
        "limit": LIMIT,
        "seed": SEED,
        "clips": len(rows),
        "wall_budget_exceeded": result["wall_budget_exceeded"],
        "manifest": str(manifest),
        "provenance": str(OUT_DIR / "shard_manifest.provenance.json"),
        "sidecar": str(sidecar),
        "voices": sorted({r["speaker"] for r in rows}),
        "min_duration": min((r["duration"] for r in rows), default=None),
        "max_duration": max((r["duration"] for r in rows), default=None),
        "mean_cer_in_shard": (sum(cer_values) / len(cer_values)
                              if cer_values else None),
        "rtf_estimate": (sum(synth_secs) / sum(audio_secs)
                         if synth_secs and audio_secs else None),
        "total_s": round(time.time() - marker_state["t0"], 1),
        "artifacts": sorted(p.name for p in WORKING.iterdir()),
    }
    (WORKING / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    mark("done", **{k: summary[k] for k in
                    ("clips", "wall_budget_exceeded", "mean_cer_in_shard",
                     "rtf_estimate", "total_s")})


def main() -> int:
    WORKING.mkdir(parents=True, exist_ok=True)
    mark("kernel_start", python=sys.version.split()[0])
    check_gpu()
    install_deps()
    write_embedded()
    jobs, refs = harvest()
    voices = build_voices(refs)
    result = run_synthesis(jobs, voices)
    write_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
