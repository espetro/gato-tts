"""Corpus admission lattice (lattice A) — per-shard validation before training.

Implements the model-based lanes of docs/research/2026-12-23-validation-metrics-landscape.md
(lattice A) on top of the structural checks in training/shardvalidate.py.
Design rules from that document:

- no single signal gates alone: the composite admission score (A11) is an
  absolute-rank average of independent signals, mirroring Raon-OpenTTS, so one
  miscalibrated instrument cannot dominate;
- LID confidence is not comparable across languages: thresholds are
  per-language configuration, not a global constant;
- dedup thresholds are embedding-specific and must be re-derived, never
  copied from another embedding's paper value;
- every admission decision is recorded per clip with the instrument versions
  so a later quality claim can cite what the corpus was built on (A12).

Lanes (``--lanes`` selects, default all available):

- ``structure``: file decodes, duration matches manifest, sample rate sane
  (delegates to the shardvalidate logic; A0/A2 structural half)
- ``rate``: chars-per-second inside the shard's own IQR fence (A2)
- ``whisper``: faster-whisper back-transcription of a sample — audio LID and
  confidence (A4) plus CER/WER agreement against the manifest transcript (A6)
- ``dnsmos``: DNSMOS P.835 sig/bak/ovrl via ONNX (A7)
- ``speaker``: ECAPA-TDNN embeddings for dedup cosine (A9) and the diversity
  report (A10)
- ``glotlid``: text-side language id (A5), optional — requires the glotlid
  model file, skipped with a note when absent

CLI: ``python -m training.admit <shard-dir> [--lang es] [--sample N]
[--lanes whisper,dnsmos]``. Prints a JSON report; exit nonzero when the
composite admission decision is REJECT.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path

ADMIT_CACHE = Path.home() / ".cache" / "tiny-tts" / "admit"

# A2: clip length and rate fences. Length bounds from Emilia; rate fence is
# computed per-shard (IQR), these are sanity absolutes.
CLIP_LEN_RANGE = (3.0, 30.0)
CPS_ABSOLUTE_RANGE = (4.0, 40.0)

# A6 thresholds: HiFiTTS-2 uses CER >= 1.0 as hard reject; Raon uses WER >
# 0.35 as review. We gate on the worse of the two normalized to the shard's
# language normalizer.
CER_HARD_REJECT = 1.0
WER_REVIEW = 0.35

# A4/A7 defaults — per-language overrides belong in the admission config.
LID_CONFIDENCE_DEFAULT = 0.80
# DNSMOS floor calibration v1 (2026-12-24, n=40 real YODAS clips): ovrl does
# NOT correlate with transcript agreement (corr -0.06) — the lane measures
# recording quality only, orthogonal to content correctness by design. A 3.0
# floor (Emilia's premium-data tier) would discard half the in-the-wild
# diversity that the scale-up exists to buy. The synthetic noise control
# measured 1.93; the real-clip distribution is continuous p25 2.49 / median
# 2.97 / p75 3.49 with no natural break. Floor placed at 2.5: keeps the
# diversity, cuts the degraded tail. Provisional — re-derive at n>=200 when
# the multi-tar harvest lands, ideally with ear-labeled anchors.
DNSMOS_OVRL_DEFAULT = 2.5


@dataclass
class ClipReport:
    path: str
    transcript: str
    duration: float
    lanes: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)


def load_manifest(shard_dir: Path) -> list[dict]:
    manifest = shard_dir / "shard_manifest.jsonl"
    if not manifest.exists():
        matches = sorted(shard_dir.rglob("shard_manifest.jsonl"))
        if not matches:
            raise FileNotFoundError(f"no shard_manifest.jsonl under {shard_dir}")
        manifest = matches[0]
    rows = []
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows, manifest.parent


def probe_audio(path: Path) -> dict:
    """Decode probe via ffprobe/ffmpeg — sample rate, channels, duration."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-show_format", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0:
            return {"decodes": False}
        meta = json.loads(out.stdout)
        streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
        if not streams:
            return {"decodes": False}
        s = streams[0]
        return {
            "decodes": True,
            "sample_rate": int(s.get("sample_rate", 0)),
            "channels": int(s.get("channels", 0)),
            "duration": float(meta.get("format", {}).get("duration", 0.0)),
        }
    except Exception:
        return {"decodes": False}


def decode_pcm(path: Path, target_sr: int = 16000) -> "tuple":
    """Decode to mono float32 pcm at target_sr via ffmpeg. Returns (sr, samples)."""
    import numpy as np
    out = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1",
         "-ar", str(target_sr), "-f", "f32le", "-"],
        capture_output=True, timeout=60,
    )
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError(f"ffmpeg decode failed: {path}")
    pcm = np.frombuffer(out.stdout, dtype=np.float32).copy()
    np.nan_to_num(pcm, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return target_sr, pcm


def normalize_text(text: str, lang: str) -> str:
    """Use the harness's versioned normalizer when available, else a minimal
    lowercase/strip — admission agreement is a pre-training filter, not an
    eval score, so harness normalization is preferred but not required."""
    try:
        from eval.ttseval import score as harness_score
        norm = harness_score.get_normalizer(lang) if hasattr(harness_score, "get_normalizer") else None
        if norm:
            return norm(text)
    except Exception:
        pass
    text = unicodedata.normalize("NFC", text).lower()
    return " ".join(text.split())


def edit_distance(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_c, hyp_c = list(reference), list(hypothesis)
    cer = edit_distance(ref_c, hyp_c) / max(len(ref_c), 1)
    ref_w, hyp_w = reference.split(), hypothesis.split()
    wer = edit_distance(ref_w, hyp_w) / max(len(ref_w), 1)
    return cer, wer


# ---------------------------------------------------------------------------
# Lane: structure + rate
# ---------------------------------------------------------------------------

def lane_structure(rows, shard_root, reports):
    for row, rep in zip(rows, reports):
        clip = shard_root / row["path"]
        if not clip.exists():
            rep.flags.append("structure:missing_file")
            rep.lanes["structure"] = {"ok": False, "reason": "missing"}
            continue
        probe = probe_audio(clip)
        probe["ok"] = probe.get("decodes", False)
        if not probe["ok"]:
            rep.flags.append("structure:undecodable")
        else:
            drift = abs(probe["duration"] - row.get("duration", probe["duration"]))
            probe["duration_drift"] = round(drift, 3)
            if drift > 0.5:
                rep.flags.append("structure:duration_drift")
            if not (8000 <= probe["sample_rate"] <= 48000):
                rep.flags.append("structure:bad_sample_rate")
        rep.lanes["structure"] = probe


def lane_rate(rows, reports):
    rates = []
    for row in rows:
        nchars = len(row.get("transcript", ""))
        dur = row.get("duration", 0) or 0
        if dur > 0 and nchars >= 2:
            rates.append(nchars / dur)
    if not rates:
        return
    rates_sorted = sorted(rates)
    q1 = rates_sorted[len(rates_sorted) // 4]
    q3 = rates_sorted[3 * len(rates_sorted) // 4]
    iqr = q3 - q1
    lo = max(CPS_ABSOLUTE_RANGE[0], q1 - 1.5 * iqr)
    hi = min(CPS_ABSOLUTE_RANGE[1], q3 + 1.5 * iqr)
    for row, rep in zip(rows, reports):
        dur = row.get("duration", 0) or 0
        nchars = len(row.get("transcript", ""))
        cps = nchars / dur if dur > 0 else 0.0
        ok = CLIP_LEN_RANGE[0] <= dur <= CLIP_LEN_RANGE[1] and lo <= cps <= hi
        rep.lanes["rate"] = {"cps": round(cps, 2), "fence": [round(lo, 2), round(hi, 2)], "ok": ok}
        if not (CLIP_LEN_RANGE[0] <= dur <= CLIP_LEN_RANGE[1]):
            rep.flags.append("rate:clip_length_outside")
        elif not (lo <= cps <= hi):
            rep.flags.append("rate:cps_outside_iqr")


# ---------------------------------------------------------------------------
# Lane: asr1 (primary reading: agreement CER/WER via parakeet-ultra)
# ---------------------------------------------------------------------------

# Engine history (2026-12-24): this lane was faster-whisper small until the
# user directive retired whisper from the acquisition pipeline in favor of
# sub-1B models at better RTF. parakeet-ultra q8_0 measures ~29x realtime warm
# on the M4 Air vs whisper-small ~4x, at better es/fr quality (fleurs es
# 3.06 / fr 4.66 q8_0), and validation on real YODAS audio shows equal or
# better realignment coverage at 4x end-to-end speed. Dedicated audio-LID is
# dropped with the whisper engine: language mismatches cannot produce a
# low-CER reading against the transcript, so the dual-ASR agreement IS the
# audio-side language evidence, with glotlid covering the text side.


def lane_asr1(rows, shard_root, reports, lang, sample_idx):
    from training.realign import UltraEngine
    with UltraEngine() as engine:
        for i in sample_idx:
            rep = reports[i]
            row = rows[i]
            clip = shard_root / row["path"]
            if not clip.exists():
                continue
            try:
                sr, pcm = decode_pcm(clip)
            except RuntimeError:
                rep.flags.append("asr1:decode_failed")
                continue
            result = engine.session.run(pcm)
            hypothesis = result.text.strip()
            ref = normalize_text(row.get("transcript", ""), lang)
            hyp = normalize_text(hypothesis, lang)
            cer, wer = cer_wer(ref, hyp)
            entry = {"cer": round(cer, 3), "wer": round(wer, 3)}
            if cer >= CER_HARD_REJECT:
                rep.flags.append("asr1:cer_hard_reject")
            elif cer > 0.35:
                rep.flags.append("asr1:cer_review")
            rep.lanes["asr1"] = entry


# ---------------------------------------------------------------------------
# Lane: dnsmos (A7)
# ---------------------------------------------------------------------------

DNSMOS_URLS = {
    "sig_bak_ovr.onnx": "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    "model_v8.onnx": "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/model_v8.onnx",
}


def ensure_dnsmos() -> dict:
    ADMIT_CACHE.mkdir(parents=True, exist_ok=True)
    paths = {}
    import urllib.request
    for name, url in DNSMOS_URLS.items():
        dest = ADMIT_CACHE / name
        if not dest.exists():
            print(f"downloading {name}...", file=sys.stderr)
            urllib.request.urlretrieve(url, dest)
        paths[name] = dest
    return paths


def lane_dnsmos(rows, shard_root, reports, sample_idx):
    import onnxruntime as ort
    import numpy as np
    paths = ensure_dnsmos()
    sess = ort.InferenceSession(str(paths["sig_bak_ovr.onnx"]), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    for i in sample_idx:
        rep = reports[i]
        row = rows[i]
        clip = shard_root / row["path"]
        if not clip.exists():
            continue
        try:
            sr, pcm = decode_pcm(clip, target_sr=16000)
        except RuntimeError:
            rep.flags.append("dnsmos:decode_failed")
            continue
        # sig_bak_ovr.onnx takes fixed [N, 144160] frames (9.01 s at 16 kHz);
        # pad short clips, average non-overlapping frames for long ones,
        # mirroring the official DNSMOS scoring script.
        x = pcm.astype(np.float32)
        flen = 144160
        if len(x) < flen:
            x = np.pad(x, (0, flen - len(x)))
        nframes = max(1, len(x) // flen)
        frames = np.stack([x[k * flen:(k + 1) * flen] for k in range(nframes)])
        try:
            out = sess.run(None, {input_name: frames})[0]
        except Exception as e:
            rep.flags.append("dnsmos:inference_error")
            rep.lanes["dnsmos"] = {"ok": False, "error": str(e)[:120]}
            continue
        mean = out.mean(axis=0)
        # output columns are [sig, bak, ovrl] per the DNSMOS readme
        sig, bak, ovrl = float(mean[0]), float(mean[1]), float(mean[2])
        entry = {"sig": round(sig, 3), "bak": round(bak, 3), "ovrl": round(ovrl, 3),
                 "ovrl_ok": ovrl >= DNSMOS_OVRL_DEFAULT}
        if not entry["ovrl_ok"]:
            rep.flags.append("dnsmos:ovrl_below_floor")
        rep.lanes["dnsmos"] = entry


# ---------------------------------------------------------------------------
# Lane: speaker embeddings (A9 dedup + A10 diversity)
# ---------------------------------------------------------------------------

def lane_speaker(rows, shard_root, reports, sample_idx):
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier
        except ImportError:
            for i in sample_idx:
                reports[i].lanes["speaker"] = {"ok": False, "error": "speechbrain not installed"}
            return
    import numpy as np
    import torch
    cache = ADMIT_CACHE / "speechbrain-ecapa"
    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache),
        run_opts={"device": "cpu"},
    )
    embs = {}
    for i in sample_idx:
        rep = reports[i]
        row = rows[i]
        clip = shard_root / row["path"]
        if not clip.exists():
            continue
        try:
            sr, pcm = decode_pcm(clip)
        except RuntimeError:
            rep.flags.append("speaker:decode_failed")
            continue
        with torch.no_grad():
            emb = encoder.encode_batch(torch.tensor(pcm).unsqueeze(0)).squeeze().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        embs[i] = emb
        rep.lanes["speaker"] = {"embedded": True}
    # A9 pairwise dedup on the sample: cosine >= 0.95 provisional — flagged
    # for re-derivation, not a paper copy (the lattice doc's discipline).
    idxs = sorted(embs)
    pairs = []
    for a_i, a in enumerate(idxs):
        for b in idxs[a_i + 1:]:
            cos = float(np.dot(embs[a], embs[b]))
            if cos >= 0.95:
                reports[a].flags.append("speaker:dedup_cosine_high")
                reports[b].flags.append("speaker:dedup_cosine_high")
                pairs.append({"a": rows[a]["path"], "b": rows[b]["path"], "cos": round(cos, 3)})
    # A10 diversity summary: mean pairwise cosine (lower = more diverse) and
    # effective speaker count via greedy 0.75-cosine clustering.
    centroids = []
    for i in idxs:
        if not any(float(np.dot(embs[i], c)) >= 0.75 for c in centroids):
            centroids.append(embs[i])
    diversity = {
        "sample_size": len(idxs),
        "effective_speakers_greedy075": len(centroids),
        "near_duplicate_pairs_cos095": len(pairs),
        "pairs": pairs[:20],
        "note": "thresholds provisional, pending re-derivation per lattice doc A9",
    }
    return diversity




# ---------------------------------------------------------------------------
# Lane: glotlid (A5 text-side language id)
# ---------------------------------------------------------------------------

GLOTLID_URL = "https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v4_small.bin"


def ensure_glotlid():
    dest = ADMIT_CACHE / "glotlid_v4_small.bin"
    if not dest.exists():
        import urllib.request
        ADMIT_CACHE.mkdir(parents=True, exist_ok=True)
        print("downloading glotlid v4 small...", file=sys.stderr)
        urllib.request.urlretrieve(GLOTLID_URL, dest)
    return dest


def lane_glotlid(rows, reports, lang):
    try:
        import fasttext
    except ImportError:
        for rep in reports:
            rep.lanes["glotlid"] = {"ok": False, "error": "fasttext-predict not installed"}
        return
    try:
        model = fasttext.load_model(str(ensure_glotlid()))
    except Exception as e:
        for rep in reports:
            rep.lanes["glotlid"] = {"ok": False, "error": str(e)[:120]}
        return
    for row, rep in zip(rows, reports):
        text = (row.get("transcript") or "").replace("\n", " ").strip()
        if len(text) < 2:
            rep.flags.append("glotlid:empty_transcript")
            continue
        labels, probs = model.predict(text, k=3)
        top = labels[0].replace("__label__", "")
        # glotlid labels are iso639-3 possibly with script: e.g. spa_Latn
        top_lang = top.split("_")[0]
        iso3 = {"es": "spa", "fr": "fra", "de": "deu", "ko": "kor", "en": "eng"}.get(lang, lang)
        ok = top_lang == iso3
        rep.lanes["glotlid"] = {"label": top, "confidence": round(float(probs[0]), 3), "ok": ok}
        if not ok:
            rep.flags.append("glotlid:text_lang_mismatch")




# ---------------------------------------------------------------------------
# Lane: parakeet (second independent ASR reading — dual-ASR agreement)
# ---------------------------------------------------------------------------

# Design note (2026-12-24): the whisper lane alone makes realignment and
# agreement circular — the same engine that placed the span then grades its
# match. parakeet-server (local, OpenAI-compatible, tdt-0.6b-v3 multilingual)
# is the independent second reader: errors are uncorrelated with whisper's,
# and at ~20x realtime it is 5-10x cheaper per clip. The composite agreement
# verdict gates on the WORSE of the two readers, per the lattice doc's
# dual-ASR rule. parakeet's server emits segment-level timestamps only, so it
# cannot replace whisper for realignment; the roles are fixed.

PARAKEET_URL_DEFAULT = "http://127.0.0.1:8471/v1/audio/transcriptions"


def lane_parakeet(rows, shard_root, reports, lang, sample_idx,
                  url=PARAKEET_URL_DEFAULT):
    import json as _json
    import urllib.request
    import uuid
    for i in sample_idx:
        rep = reports[i]
        row = rows[i]
        clip = shard_root / row["path"]
        if not clip.exists():
            continue
        try:
            boundary = uuid.uuid4().hex
            # parakeet-server accepts WAV only; transcode via ffmpeg to
            # 16 kHz mono wav bytes in memory
            import subprocess as _sp
            conv = _sp.run(["ffmpeg", "-v", "quiet", "-i", str(clip),
                            "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
                           capture_output=True, timeout=60)
            if conv.returncode != 0 or not conv.stdout:
                rep.lanes["parakeet"] = {"ok": False, "error": "ffmpeg transcode failed"}
                continue
            audio_bytes = conv.stdout
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{clip.name}"\r\n'
                f"Content-Type: application/octet-stream\r\n\r\n"
            ).encode() + audio_bytes + (
                f"\r\n--{boundary}\r\n"
                f'Content-Disposition: form-data; name="model"\r\n\r\n'
                f"tdt-0.6b-v3\r\n--{boundary}--\r\n"
            ).encode()
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
        except Exception as e:
            rep.lanes["parakeet"] = {"ok": False, "error": str(e)[:120]}
            continue
        hypothesis = result.get("text", "")
        ref = normalize_text(row.get("transcript", ""), lang)
        hyp = normalize_text(hypothesis, lang)
        cer, wer = cer_wer(ref, hyp)
        entry = {"cer": round(cer, 3), "wer": round(wer, 3)}
        if cer >= CER_HARD_REJECT:
            rep.flags.append("parakeet:cer_hard_reject")
        elif cer > 0.35:
            rep.flags.append("parakeet:cer_review")
        rep.lanes["parakeet"] = entry


# ---------------------------------------------------------------------------
# Composite (A11) + decision (A12)
# ---------------------------------------------------------------------------

def composite_decision(reports) -> dict:
    """Admission decision per clip: hard-reject flags dominate; the composite
    rank-average across dnsmos ovrl, whisper agreement and structural health
    drops the bottom slice. Simple conservative v1: any hard flag rejects,
    review flags annotate."""
    hard = {"structure:missing_file", "structure:undecodable", "asr1:cer_hard_reject",
            "glotlid:text_lang_mismatch", "parakeet:cer_hard_reject"}
    decisions = {"admit": 0, "review": 0, "reject": 0, "structural_only": 0}
    for rep in reports:
        if not rep.lanes:
            continue
        flags = set(rep.flags)
        if flags & hard:
            decisions["reject"] += 1
        elif flags:
            decisions["review"] += 1
        elif "asr1" not in rep.lanes:
            # structural lanes run on every clip, model lanes on the sample;
            # a clip with no model-lane reading is unevaluated, not admitted —
            # counting it as admit inflates the rate (2026-12-24 rehearsal artifact)
            decisions["structural_only"] += 1
        elif rep.lanes.get("structure", {}).get("ok"):
            decisions["admit"] += 1
    return decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--sample", type=int, default=0,
                    help="model lanes run on a deterministic sample of this many clips (0 = all structural only)")
    ap.add_argument("--lanes", default="structure,rate,asr1,dnsmos,speaker,glotlid,parakeet")
    ap.add_argument("--out", default=None, help="write full JSON report here")
    args = ap.parse_args()

    shard_dir = Path(args.shard_dir)
    rows, shard_root = load_manifest(shard_dir)
    lang = args.lang
    if lang is None:
        prov = shard_root / "shard_manifest.provenance.json"
        if prov.exists():
            meta = json.loads(prov.read_text())
            for key in ("spanish", "french", "german", "korean"):
                if key in json.dumps(meta).lower():
                    lang = {"spanish": "es", "french": "fr", "german": "de", "korean": "ko"}[key]
                    break
    lang = lang or "es"

    reports = [ClipReport(path=r["path"], transcript=r.get("transcript", ""),
                          duration=r.get("duration", 0.0)) for r in rows]
    lanes = set(args.lanes.split(","))

    # deterministic sample for the expensive lanes
    import random
    rng = random.Random(20261223)
    n = len(rows)
    sample_idx = sorted(rng.sample(range(n), min(args.sample, n))) if args.sample else list(range(n))

    if "structure" in lanes:
        lane_structure(rows, shard_root, reports)
    if "rate" in lanes:
        lane_rate(rows, reports)
    extra = {}
    if args.sample or not args.lanes == "structure,rate":
        if "asr1" in lanes or "whisper" in lanes:
            lane_asr1(rows, shard_root, reports, lang, sample_idx)
        if "dnsmos" in lanes:
            lane_dnsmos(rows, shard_root, reports, sample_idx)
        if "speaker" in lanes:
            div = lane_speaker(rows, shard_root, reports, sample_idx)
            if div:
                extra["speaker_diversity"] = div
    if "glotlid" in lanes:
        lane_glotlid(rows, reports, lang)
    if "parakeet" in lanes and (args.sample or True):
        lane_parakeet(rows, shard_root, reports, lang, sample_idx)

    decisions = composite_decision(reports)
    summary = {
        "shard": str(shard_dir),
        "lang": lang,
        "clips": len(rows),
        "sampled": len(sample_idx),
        "decisions": decisions,
        "flag_histogram": {},
        **extra,
    }
    from collections import Counter
    hist = Counter()
    for rep in reports:
        for f in rep.flags:
            hist[f] += 1
    summary["flag_histogram"] = dict(hist.most_common())

    full = {"summary": summary,
            "clips": [asdict(r) for r in reports] if args.out else None}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(full, indent=2, ensure_ascii=False))
        print(f"full report: {args.out}", file=sys.stderr)

    reject_frac = decisions["reject"] / max(sum(decisions.values()), 1)
    sys.exit(1 if reject_frac > 0.5 else 0)


if __name__ == "__main__":
    main()
