"""Floor probe: how small can a Qwen3-TTS-Tokenizer-12Hz decoder be?

Self-supervised distillation. The stock codec (teacher) encodes speech into
16 codebooks at 12.5 Hz and decodes them back; a small causal student learns
codes -> teacher waveform. No TTS teacher, no labels, just audio. Design and
limits: docs/research/2026-12-22-decoder-probe-design.md.

Student: summed per-codebook embeddings, causal ConvNeXt blocks at 12.5, 25
and 100 Hz, and a strictly causal iSTFT head (frame k only ever writes
samples at or after k*hop), so chunked_decode with left context reproduces the
full decode exactly.

Eval: ASR round-trip WER (faster-whisper-small, ttseval normalization used as
a library; nothing is written to eval/db).

torch and numpy are the only import-time dependencies. The teacher, ASR and
audio libraries are imported where used, so tests run on CPU without them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 1920  # 12.5 frames/s
CODEBOOK_SIZES = (2048,) * 16  # semantic first, then 15 acoustic (all 2048 in the checkpoint)
N_FFT = 960
HOP = 240  # 100 Hz head frames, 8 per code frame
SEGMENT_FRAMES = 64  # 5.12 s
LEFT_CONTEXT = 25  # the stock chunked_decode contract

TEACHER_REPO = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
TEACHER_REVISION = "7dd38ad4e9bad454aae9cd937d0cd577604fe229"
MLS_REPO = "https://huggingface.co/datasets/facebook/multilingual_librispeech"
MLS_REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
MLS_LANGS = {"es": "spanish", "fr": "french", "de": "german"}
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
LIBRISPEECH_EVAL_SPEAKERS = 6


@dataclass(frozen=True)
class Preset:
    name: str
    embed_dim: int
    width: int
    blocks: tuple[int, int, int]  # at 12.5 Hz, 25 Hz, 100 Hz
    mult: int = 3


PRESETS = {
    "xs": Preset("xs", 32, 192, (2, 2, 4)),
    "s": Preset("s", 48, 256, (2, 3, 7)),
    "m": Preset("m", 64, 384, (2, 3, 7)),
}
KERNELS = (5, 7, 7)


# --- student -----------------------------------------------------------------

class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, (self.kernel_size[0] - 1, 0)))


class Block(nn.Module):
    """Causal ConvNeXt block: depthwise conv, LayerNorm, pointwise MLP."""

    def __init__(self, width: int, kernel: int, mult: int):
        super().__init__()
        self.depthwise = CausalConv(width, width, kernel, groups=width)
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * mult)
        self.down = nn.Linear(width * mult, width)
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):  # [B, C, T]
        y = self.depthwise(x).transpose(1, 2)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return x + (y * self.scale).transpose(1, 2)


class Upsample(nn.Module):
    """Causal sub-pixel upsampling: each input step emits `factor` steps."""

    def __init__(self, width: int, factor: int):
        super().__init__()
        self.factor = factor
        self.proj = nn.Linear(width, width * factor)

    def forward(self, x):
        b, c, t = x.shape
        y = self.proj(x.transpose(1, 2)).reshape(b, t * self.factor, c)
        return y.transpose(1, 2)


def istft_basis(n_fft: int = N_FFT) -> torch.Tensor:
    """[2 * bins, 1, n_fft] synthesis filters: windowed irfft as a conv kernel."""
    bins = n_fft // 2 + 1
    eye = torch.eye(bins, dtype=torch.float64)
    real = torch.fft.irfft(eye.to(torch.complex128), n=n_fft)
    imag = torch.fft.irfft(eye.to(torch.complex128) * 1j, n=n_fft)
    window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
    return (torch.cat([real, imag]) * window).float().unsqueeze(1)


class StudentDecoder(nn.Module):
    def __init__(self, preset: Preset):
        super().__init__()
        self.preset = preset
        e, d = preset.embed_dim, preset.width
        offsets = np.concatenate([[0], np.cumsum(CODEBOOK_SIZES)[:-1]])
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long)[None, :, None])
        self.embed = nn.Embedding(sum(CODEBOOK_SIZES), e)
        nn.init.normal_(self.embed.weight, std=0.25)
        self.input = CausalConv(e, d, 3)
        self.stage0 = nn.Sequential(*[Block(d, KERNELS[0], preset.mult) for _ in range(preset.blocks[0])])
        self.up0 = Upsample(d, 2)
        self.stage1 = nn.Sequential(*[Block(d, KERNELS[1], preset.mult) for _ in range(preset.blocks[1])])
        self.up1 = Upsample(d, 4)
        self.stage2 = nn.Sequential(*[Block(d, KERNELS[2], preset.mult) for _ in range(preset.blocks[2])])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * (N_FFT // 2 + 1))
        with torch.no_grad():  # start quiet: log-magnitude around -4
            self.head.weight.mul_(0.1)
            self.head.bias[: N_FFT // 2 + 1].fill_(-4.0)
        self.register_buffer("basis", istft_basis(), persistent=False)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [B, 16, T] -> waveform [B, T * 1920]."""
        x = self.embed(codes + self.offsets).sum(1).transpose(1, 2)
        x = self.input(x)
        x = self.up0(self.stage0(x))
        x = self.up1(self.stage1(x))
        x = self.stage2(x)
        spec = self.head(self.norm(x.transpose(1, 2))).transpose(1, 2).float()
        log_mag, phase = spec.chunk(2, dim=1)
        mag = torch.exp(log_mag.clamp(max=6.0))
        stacked = torch.cat([mag * torch.cos(phase), mag * torch.sin(phase)], dim=1)
        wav = F.conv_transpose1d(stacked, self.basis, stride=HOP)[:, 0]
        # Overlap-add of a periodic Hann window at hop N/4 sums to 2.
        return wav[:, : codes.shape[-1] * SAMPLES_PER_FRAME] / 2.0

    def receptive_field_frames(self) -> int:
        """Code frames of history the output can depend on (rounded up)."""
        blocks = self.preset.blocks
        history = (
            2
            + blocks[0] * (KERNELS[0] - 1)
            + blocks[1] * (KERNELS[1] - 1) / 2
            + blocks[2] * (KERNELS[2] - 1) / 8
            + (N_FFT // HOP - 1) / 8
        )
        return math.ceil(history)

    @torch.no_grad()
    def chunked_decode(self, codes, chunk_size: int = 300, left_context_size: int = LEFT_CONTEXT):
        wavs = []
        start = 0
        while start < codes.shape[-1]:
            end = min(start + chunk_size, codes.shape[-1])
            context = min(left_context_size, start)
            wav = self(codes[..., start - context : end])
            wavs.append(wav[..., context * SAMPLES_PER_FRAME :])
            start = end
        return torch.cat(wavs, dim=-1)

    @torch.no_grad()
    def init_from_codebooks(self, codebooks: list[torch.Tensor]) -> None:
        """Warm-start the tables from the teacher's code vectors.

        Each codebook is [size, D] in the teacher's shared latent space. All of
        them are projected on one common top-e basis, so summing student rows
        matches projecting the teacher's residual sum.
        """
        if [c.shape[0] for c in codebooks] != list(CODEBOOK_SIZES):
            raise ValueError("codebook sizes do not match the 16-codebook layout")
        stacked = torch.cat(codebooks).double()
        _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
        coords = stacked @ vh[: self.preset.embed_dim].T
        coords *= 0.25 / coords.std().clamp(min=1e-8)
        self.embed.weight.copy_(coords.float())


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --- losses ------------------------------------------------------------------

def _magnitude(wav, n_fft):
    window = torch.hann_window(n_fft, device=wav.device)
    spec = torch.stft(wav, n_fft, n_fft // 4, window=window, return_complex=True)
    return spec.abs().clamp(min=1e-5)


def mel_filterbank(n_fft: int = 1024, n_mels: int = 80, sr: int = SAMPLE_RATE) -> torch.Tensor:
    def to_mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    mels = torch.linspace(to_mel(0.0), to_mel(sr / 2), n_mels + 2)
    points = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    lower = (freqs - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    upper = (points[2:, None] - freqs) / (points[2:] - points[1:-1])[:, None]
    return torch.minimum(lower, upper).clamp(min=0)


class ReconstructionLoss(nn.Module):
    """Multi-resolution STFT + log-mel + waveform L1. No adversarial term."""

    def __init__(self, resolutions=(256, 512, 1024, 2048)):
        super().__init__()
        self.resolutions = resolutions
        self.register_buffer("mel", mel_filterbank())

    def forward(self, pred, target):
        stft = 0.0
        for n_fft in self.resolutions:
            p, t = _magnitude(pred, n_fft), _magnitude(target, n_fft)
            stft = stft + torch.linalg.norm(t - p) / torch.linalg.norm(t).clamp(min=1e-5)
            stft = stft + F.l1_loss(p.log(), t.log())
        stft = stft / len(self.resolutions)
        p, t = _magnitude(pred, 1024), _magnitude(target, 1024)
        mel = F.l1_loss((self.mel @ p).clamp(min=1e-5).log(), (self.mel @ t).clamp(min=1e-5).log())
        wave = F.l1_loss(pred, target)
        return stft + mel + wave


# --- data --------------------------------------------------------------------

def segment_audio(wav: np.ndarray, frames: int = SEGMENT_FRAMES) -> list[np.ndarray]:
    """Non-overlapping fixed-length segments; a tail at least half full is padded."""
    size = frames * SAMPLES_PER_FRAME
    out = []
    for start in range(0, len(wav), size):
        piece = wav[start : start + size]
        if len(piece) >= size // 2:
            out.append(np.pad(piece, (0, size - len(piece))).astype(np.float32))
    return out


def resample(wav: np.ndarray, rate: int, target: int) -> np.ndarray:
    if rate == target:
        return wav.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(rate, target)
    return resample_poly(wav, target // g, rate // g).astype(np.float32)


def read_audio(path: Path) -> np.ndarray:
    """Mono float32 at 24 kHz."""
    import soundfile as sf

    wav, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample(wav.mean(axis=1), rate, SAMPLE_RATE)


def _fetch(url: str, target: Path, attempts: int = 4) -> Path:
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt in range(attempts):
        try:
            urllib.request.urlretrieve(url, partial)
            partial.rename(target)
            return target
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def _extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")


def fetch_mls(lang: str, split: str, root: Path, max_archives: int, seed: int = 0) -> list[dict]:
    """Rows {path, transcript, speaker, lang} from the official HF MLS mirror."""
    name = MLS_LANGS[lang]
    base = f"data/mls_{name}/{split}"
    api = f"{MLS_REPO.replace('/datasets/', '/api/datasets/')}/tree/{MLS_REVISION}/{base}/audio"
    with urllib.request.urlopen(api, timeout=60) as response:
        archives = sorted(e["path"] for e in json.load(response) if e["path"].endswith(".tar.gz"))
    random.Random(seed).shuffle(archives)
    resolve = f"{MLS_REPO}/resolve/{MLS_REVISION}"
    local = root / f"mls-{lang}-{split}"
    text = _fetch(f"{resolve}/{base}/transcripts.txt", local / "transcripts.txt").read_text("utf-8")
    transcripts = dict(line.split("\t", 1) for line in text.splitlines() if "\t" in line)
    rows = []
    for member in archives[:max_archives]:
        archive = _fetch(f"{resolve}/{member}", local / Path(member).name)
        folder = local / Path(member).name.removesuffix(".tar.gz")
        _extract(archive, folder)
        archive.unlink()
        for audio in sorted(folder.rglob("*.flac")):
            if audio.stem in transcripts:
                rows.append({"path": str(audio), "transcript": transcripts[audio.stem].strip(),
                             "speaker": audio.stem.split("_")[0], "lang": lang})
    return rows


def fetch_librispeech(root: Path) -> list[dict]:
    local = root / "librispeech"
    archive = _fetch(LIBRISPEECH_URL, local / "dev-clean.tar.gz")
    _extract(archive, local)
    archive.unlink()
    rows = []
    for transcript in sorted(local.rglob("*.trans.txt")):
        for line in transcript.read_text().splitlines():
            clip_id, text = line.split(" ", 1)
            rows.append({"path": str(transcript.parent / f"{clip_id}.flac"),
                         "transcript": text.lower(), "speaker": clip_id.split("-")[0], "lang": "en"})
    return rows


def split_by_speaker(rows: list[dict], held_out: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    speakers = sorted({r["speaker"] for r in rows})
    random.Random(seed).shuffle(speakers)
    chosen = set(speakers[:held_out])
    return ([r for r in rows if r["speaker"] not in chosen],
            [r for r in rows if r["speaker"] in chosen])


def pick_eval_clips(rows: list[dict], count: int, seed: int = 0) -> list[dict]:
    """Round-robin over speakers, 3-15 s clips, deterministic."""
    import soundfile as sf

    rng = random.Random(seed)
    by_speaker: dict[str, list[dict]] = {}
    for row in sorted(rows, key=lambda r: r["path"]):
        by_speaker.setdefault(row["speaker"], []).append(row)
    queues = [by_speaker[s] for s in sorted(by_speaker)]
    for queue in queues:
        rng.shuffle(queue)
    picked: list[dict] = []
    while len(picked) < count and any(queues):
        for queue in queues:
            while queue:
                row = queue.pop()
                if 3.0 <= sf.info(row["path"]).duration <= 15.0:
                    picked.append(row)
                    break
            if len(picked) == count:
                break
    return picked


# --- teacher -----------------------------------------------------------------

class Teacher:
    """The stock codec. Needs qwen-tts==0.1.1 and transformers==4.57.3."""

    def __init__(self, device: str):
        from huggingface_hub import snapshot_download
        from qwen_tts import Qwen3TTSTokenizer

        path = snapshot_download(TEACHER_REPO, revision=TEACHER_REVISION)
        self.model = Qwen3TTSTokenizer.from_pretrained(path, device_map=device).model.eval()
        self.device = device

    @torch.no_grad()
    def encode(self, wavs: torch.Tensor) -> torch.Tensor:
        """Equal-length [B, samples] -> codes [B, 16, T]."""
        wavs = wavs.to(self.device)
        out = self.model.encode(wavs, padding_mask=torch.ones_like(wavs, dtype=torch.long),
                                return_dict=True)
        return torch.stack([c.transpose(0, 1) for c in out.audio_codes])

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(codes.to(self.device))[:, 0]

    @torch.no_grad()
    def codebooks(self) -> list[torch.Tensor]:
        quantizer = self.model.decoder.quantizer
        books = []
        for group in (quantizer.rvq_first, quantizer.rvq_rest):
            for layer in group.vq.layers:
                book = layer._codebook
                vectors = book.embedding_sum / book.cluster_usage.clamp(min=book.epsilon)[:, None]
                vectors = layer.project_out(vectors)
                weight = getattr(group.output_proj, "weight", None)
                if weight is not None:
                    vectors = vectors @ weight[:, :, 0].T
                books.append(vectors.float().cpu())
        return books


def build_pairs(teacher, rows: list[dict], max_hours: float, batch: int = 16,
                max_minutes: float = math.inf, log=print):
    """(codes int16 [N,16,T], teacher wav int16 [N, samples]) in host RAM."""
    size = SEGMENT_FRAMES * SAMPLES_PER_FRAME
    limit = int(max_hours * 3600 * SAMPLE_RATE / size)
    codes, wavs, pending = [], [], []

    def flush():
        c = teacher.encode(torch.from_numpy(np.stack(pending)))
        c = c[..., :SEGMENT_FRAMES]
        w = teacher.decode(c)[:, :size]
        codes.append(c.cpu().to(torch.int16))
        wavs.append((w.clamp(-1, 1) * 32767).round().cpu().to(torch.int16))
        pending.clear()

    total, started = 0, time.time()
    for row in rows:
        # Rows interleave languages, so a wall cap trims all of them equally.
        if total >= limit or (codes and time.time() - started > max_minutes * 60):
            break
        for segment in segment_audio(read_audio(Path(row["path"]))):
            pending.append(segment)
            total += 1
            if len(pending) == batch:
                flush()
                if len(codes) % 25 == 0:
                    log(f"pairs {total}/{limit}")
            if total >= limit:
                break
    if pending:
        flush()
    if not codes:
        raise RuntimeError("no training segments")
    return torch.cat(codes), torch.cat(wavs)


# --- training ----------------------------------------------------------------

def lr_factor(progress: float, step: int, warmup: int = 500) -> float:
    cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return min(1.0, (step + 1) / warmup) * cosine


def train_student(model: StudentDecoder, codes: torch.Tensor, wavs: torch.Tensor, *,
                  minutes: float, max_steps: int = 10**9, batch: int = 16, lr: float = 1e-3,
                  device: str = "cpu", seed: int = 0, log=print, log_every: int = 250) -> dict:
    """Train until the wall budget or max_steps; cosine over whichever ends first."""
    torch.manual_seed(seed)
    model.to(device).train()
    loss_fn = ReconstructionLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    start, step, history = time.time(), 0, []
    while step < max_steps:
        progress = max(step / max_steps, (time.time() - start) / max(minutes * 60, 1e-6))
        if progress >= 1.0:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr * lr_factor(progress, step, warmup=max(1, min(500, max_steps // 10)))
        index = torch.randint(0, len(codes), (min(batch, len(codes)),), generator=generator)
        c = codes[index].to(device).long()
        target = wavs[index].to(device).float() / 32767.0
        loss = loss_fn(model(c), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % log_every == 0:
            record = {"step": step, "loss": round(loss.item(), 4),
                      "elapsed_s": round(time.time() - start, 1)}
            history.append(record)
            log(f"{model.preset.name} {json.dumps(record)}")
        step += 1
    model.eval()
    return {"steps": step, "seconds": round(time.time() - start, 1),
            "final_loss": round(loss.item(), 4) if step else None, "history": history}


# --- evaluation --------------------------------------------------------------

def fake_quantize(model: StudentDecoder, bits: int = 4) -> StudentDecoder:
    """Post-training weight-only quantization, symmetric per output row."""
    quantized = StudentDecoder(model.preset)
    quantized.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    levels = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for p in quantized.parameters():
            if p.dim() < 2:
                continue
            scale = p.abs().flatten(1).amax(1).clamp(min=1e-8) / levels
            scale = scale.reshape(-1, *([1] * (p.dim() - 1)))
            p.copy_((p / scale).round().clamp(-levels, levels) * scale)
    return quantized.eval()


@torch.no_grad()
def cpu_rtf(model: StudentDecoder, seconds: float = 10.0, repeats: int = 3) -> float:
    model = model.to("cpu").eval()
    frames = int(seconds * 12.5)
    codes = torch.stack([torch.randint(0, n, (frames,)) for n in CODEBOOK_SIZES])[None]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model(codes)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(codes)
            times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(threads)
    return round(sorted(times)[len(times) // 2] / (frames / 12.5), 5)


def cuda_asr_works() -> bool:
    """Probe in a child process: a missing cuDNN aborts CTranslate2 outright."""
    probe = (
        "import numpy as np; from faster_whisper import WhisperModel; "
        "m = WhisperModel('small', device='cuda', compute_type='float16'); "
        "list(m.transcribe(np.zeros(16000, dtype=np.float32), language='en')[0])"
    )
    return subprocess.run([sys.executable, "-c", probe]).returncode == 0


def load_asr(device: str = "cpu"):
    """faster-whisper-small, the harness lane; GPU float16 only if it really runs."""
    from ttseval.asr.faster_whisper_asr import FasterWhisperASR

    if device == "cuda":
        if cuda_asr_works():
            return FasterWhisperASR("small", device="cuda", compute_type="float16")
        print("[asr] cuda unavailable, using cpu int8", flush=True)
    return FasterWhisperASR("small")


@torch.no_grad()
def prepare_eval(teacher, rows: list[dict]) -> list[dict]:
    """Attach original audio, codes and the teacher reconstruction to each clip."""
    clips = []
    for row in rows:
        wav = read_audio(Path(row["path"]))
        padded = np.pad(wav, (0, -len(wav) % SAMPLES_PER_FRAME))
        codes = teacher.encode(torch.from_numpy(padded)[None])
        codes = codes[..., : len(padded) // SAMPLES_PER_FRAME]
        clips.append({**row, "wav": wav, "codes": codes.cpu(),
                      "teacher": teacher.decode(codes)[0, : len(wav)].float().cpu().numpy()})
    return clips


@torch.no_grad()
def decode_clips(model: StudentDecoder, clips: list[dict], device: str = "cpu") -> list[np.ndarray]:
    model = model.to(device).eval()
    return [model(c["codes"].to(device).long())[0, : len(c["wav"])].clamp(-1, 1).cpu().numpy()
            for c in clips]


def score_condition(asr, clips: list[dict], audio: list[np.ndarray]) -> dict:
    """Mean per-clip error rate under ttseval normalization, per language and overall."""
    from ttseval.score import error_rate

    rows = []
    for clip, pcm in zip(clips, audio):
        hypothesis = asr.transcribe(pcm, SAMPLE_RATE, clip["lang"])
        rows.append({"clip": Path(clip["path"]).stem, "lang": clip["lang"],
                     "wer": round(error_rate(clip["transcript"], hypothesis, clip["lang"]), 4),
                     "hypothesis": hypothesis})
    by_lang = {
        lang: round(float(np.mean([r["wer"] for r in rows if r["lang"] == lang])), 4)
        for lang in sorted({r["lang"] for r in rows})
    }
    return {"wer": round(float(np.mean([r["wer"] for r in rows])), 4),
            "by_lang": by_lang, "rows": rows}


# --- run ---------------------------------------------------------------------

def manifest_rows(manifest: Path, lang: str) -> list[dict]:
    """Rows from a training/shardprep.py shard manifest (local shard clips)."""
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows.append({"path": str(manifest.parent / row["path"]), "transcript": row["transcript"],
                     "speaker": row.get("speaker", ""), "lang": lang})
    return rows


def gather_data(root: Path, train_archives: int, eval_archives: int, eval_per_lang: int,
                seed: int = 0, log=print) -> tuple[list[dict], list[dict]]:
    """Train on MLS test + LibriSpeech; evaluate on MLS dev + held-out speakers."""
    train, evaluation = [], []
    per_lang_train = {}
    for lang in MLS_LANGS:
        per_lang_train[lang] = fetch_mls(lang, "test", root, train_archives, seed)
        evaluation += pick_eval_clips(fetch_mls(lang, "dev", root, eval_archives, seed),
                                      eval_per_lang, seed)
        log(f"data {lang}: {len(per_lang_train[lang])} train clips")
    english, held_out = split_by_speaker(fetch_librispeech(root), LIBRISPEECH_EVAL_SPEAKERS, seed)
    per_lang_train["en"] = english
    evaluation += pick_eval_clips(held_out, eval_per_lang, seed)
    # Interleave languages so an hours cap cuts all of them equally.
    rng = random.Random(seed)
    for rows in per_lang_train.values():
        rng.shuffle(rows)
    for group in zip(*per_lang_train.values()):
        train.extend(group)
    return train, evaluation


def run(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:7.0f}s] {message}", flush=True)

    # Both models load before the long data phase so a broken venue fails fast.
    teacher = Teacher(device)
    asr = load_asr(device)
    train_rows, eval_rows = gather_data(Path(args.data), args.train_archives, args.eval_archives,
                                        args.eval_per_lang, args.seed, log)
    clips = prepare_eval(teacher, eval_rows)
    codes, wavs = build_pairs(teacher, train_rows, args.train_hours,
                             max_minutes=args.pair_minutes, log=log)
    books = teacher.codebooks()
    del teacher
    if device == "cuda":
        torch.cuda.empty_cache()
    log(f"pairs ready: {len(codes)} segments, {len(clips)} eval clips")

    report = {
        "train_segments": len(codes), "segment_seconds": SEGMENT_FRAMES / 12.5,
        "eval_clips": len(clips), "asr": f"{asr.name} {asr.device} {asr.compute_type}",
        "conditions": {}, "students": {},
    }

    def record(name, audio):
        report["conditions"][name] = score_condition(asr, clips, audio)
        log(f"wer {name}: {report['conditions'][name]['wer']} {report['conditions'][name]['by_lang']}")
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        _save_samples(out / "samples" / name, clips, audio)

    record("original", [c["wav"] for c in clips])
    record("teacher", [c["teacher"] for c in clips])

    for index, name in enumerate(args.sizes):
        model = StudentDecoder(PRESETS[name])
        model.init_from_codebooks(books)
        params = param_count(model)
        log(f"train {name}: {params} params, rf {model.receptive_field_frames()} frames")
        # Split what is left of the wall budget so a slow data phase cannot
        # push the last size past the session limit.
        remaining = args.deadline_minutes - (time.time() - started) / 60
        sizes_left = len(args.sizes) - index
        minutes = max(1.0, min(args.train_minutes, remaining / sizes_left - args.eval_minutes))
        stats = train_student(model, codes, wavs, minutes=minutes, max_steps=args.max_steps,
                              device=device, seed=args.seed, log=log)
        torch.save({"preset": asdict(PRESETS[name]),
                    "state": {k: v.cpu() for k, v in model.state_dict().items()}},
                   out / f"decoder-{name}.pt")
        report["students"][name] = {
            "params": params, "fp32_bytes": params * 4, "int4_bytes": params // 2,
            "rf_frames": model.receptive_field_frames(), "train": stats,
        }
        record(name, decode_clips(model, clips, device))
        record(f"{name}-int4", decode_clips(fake_quantize(model), clips, device))
        report["students"][name]["cpu_rtf_1thread"] = cpu_rtf(model)
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    log("done")
    return report


def _save_samples(folder: Path, clips, audio, count: int = 8) -> None:
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    step = max(1, len(clips) // count)
    for clip, pcm in list(zip(clips, audio))[::step][:count]:
        sf.write(folder / f"{clip['lang']}-{Path(clip['path']).stem}.wav", pcm, SAMPLE_RATE, subtype="PCM_16")


def load_checkpoint(path: Path) -> StudentDecoder:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    preset = dict(payload["preset"])
    preset["blocks"] = tuple(preset["blocks"])
    model = StudentDecoder(Preset(**preset))
    model.load_state_dict(payload["state"])
    return model.eval()


def evaluate_checkpoint(checkpoint: Path, manifests: list[str], out: Path, limit: int = 40) -> dict:
    """Score a harvested checkpoint on local shard clips (LANG=manifest.jsonl)."""
    teacher = Teacher("cpu")
    rows = []
    for spec in manifests:
        lang, path = spec.split("=", 1)
        rows += manifest_rows(Path(path), lang)[:limit]
    clips = prepare_eval(teacher, rows)
    asr = load_asr("cpu")
    model = load_checkpoint(checkpoint)
    report = {
        "checkpoint": checkpoint.name,
        "original": score_condition(asr, clips, [c["wav"] for c in clips]),
        "teacher": score_condition(asr, clips, [c["teacher"] for c in clips]),
        "student": score_condition(asr, clips, decode_clips(model, clips)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output directory (eval report path with --checkpoint)")
    parser.add_argument("--data", default="data/decoder_probe", help="download directory")
    parser.add_argument("--sizes", nargs="+", default=["xs", "s", "m"], choices=sorted(PRESETS))
    parser.add_argument("--train-minutes", type=float, default=28.0, help="cap per student size")
    parser.add_argument("--eval-minutes", type=float, default=6.0, help="reserved per size for scoring")
    parser.add_argument("--deadline-minutes", type=float, default=125.0, help="whole run")
    parser.add_argument("--max-steps", type=int, default=200_000)
    parser.add_argument("--train-hours", type=float, default=6.0, help="audio encoded by the teacher")
    parser.add_argument("--pair-minutes", type=float, default=20.0, help="wall cap on teacher encoding")
    parser.add_argument("--train-archives", type=int, default=12, help="MLS test speaker archives per language")
    parser.add_argument("--eval-archives", type=int, default=8, help="MLS dev speaker archives per language")
    parser.add_argument("--eval-per-lang", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", help="score this checkpoint instead of training")
    parser.add_argument("--eval-manifest", action="append", default=[], help="LANG=shard_manifest.jsonl")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.checkpoint:
        report = evaluate_checkpoint(Path(args.checkpoint), args.eval_manifest, Path(args.out))
        print(json.dumps({k: v["wer"] for k, v in report.items() if isinstance(v, dict)}))
    else:
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
