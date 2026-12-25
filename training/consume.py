"""Consume stage: harvested candidates -> realigned tight clips -> admission.

Data logistics design 2026-12-24: acquisition (yodasprep harvest) persists
windowed candidates; this module is the consumption-time half. Realignment
and admission are parameter-tunable operations over persisted artifacts —
re-tuning them never touches the network.

Chain per candidate row:

1. decode the windowed opus clip (caption span + padding, drift-covered)
2. realign the caption transcript inside the window with parakeet-ultra word
   timestamps (training.realign) — recovers the TRUE tight span, because
   youtube caption boundaries drift by seconds in both offset and duration
3. trim the window to the tight span and write the final training-form clip
4. write the shard manifest row; admission (training.admit) runs on the
   result as a separate invocation — its lanes are the gate
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def decode_pcm(path, sr: int = 16000) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "-"],
        capture_output=True, timeout=120,
    )
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def write_flac(pcm: np.ndarray, sr: int, out_path):
    """Encode pcm float32 mono to flac at the training-form rate (24k).

    Training-form is flac, not opus: upstream reads audio through moshi's
    sphn (symphonia), which is compiled without the opus feature — measured
    2026-12-24, "core (codec): unsupported codec". flac is lossless over the
    harvest opus decode (no further generation loss) at ~100 MB/h for 24 kHz
    mono speech vs opus 14.4 MB/h; the corpus stays opus-sized only in the
    harvest/candidate layer, and the size arithmetic in the logistics doc
    applies to transfer, not to the training shard itself."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1",
         "-i", "-", "-ar", "24000", "-c:a", "flac", str(out_path)],
        input=pcm.astype(np.float32).tobytes(), capture_output=True, timeout=120,
    )
    return proc.returncode == 0 and Path(out_path).exists() and Path(out_path).stat().st_size > 0


def split_at_pauses(res, transcript: str, max_sec: float = 12.0, min_sec: float = 3.0):
    """Split a realigned span into <=max_sec pieces at the largest inter-word
    gaps, carrying the matching transcript slice per piece.

    Why this exists: youtube captions merge into 14-20 s tight spans but the
    upstream finetune design caps training clips at 12 s — unclipped, 86% of
    the consumed rehearsal data was dropped by the loader. Splitting at pause
    boundaries keeps the realignment quality of long windows while producing
    training-length clips. Transcript mapping walks the original tokens
    against the normalized reference sequence; misalignment residue is caught
    downstream by the admission CER lane, so approximate mapping is safe.
    Returns [(start_s, end_s, transcript_piece, words)] where words is the
    upstream loader alignment schema ({"word","start","end"} seconds relative
    to piece start) — the training loader requires alignments and the
    realignment already knows them, so running upstream's aligner would be
    redundant compute. One entry when no split is needed."""
    if res.hyp_words is None or not res.blocks:
        return [(res.start, res.end, transcript, [])]
    span = res.end - res.start
    words = res.hyp_words
    # choose split hyp-word indices: greedy accumulation with largest-gap
    # backtrack inside each piece
    splits = []  # hyp-word indices (into `words`) where a new piece starts
    piece_start_t = res.start
    cur_piece_first = 0
    i = 0
    while i < len(words):
        if words[i][2] - piece_start_t > max_sec and i > cur_piece_first:
            # find the largest gap within the piece so far, preferring gaps
            # in its latter half so pieces stay close to max_sec
            best_gap, best_at = 0.0, i - 1
            scan_from = cur_piece_first + max(1, (i - cur_piece_first) // 2)
            for j in range(scan_from, i):
                gap = words[j][1] - words[j - 1][2]
                if gap >= best_gap:
                    best_gap, best_at = gap, j
            # progress guard: when the piece holds a single word (scan range
            # empty) best_at stays i - 1 == cur_piece_first, and the loop
            # oscillates forever (the es-0000/fr-0000 "Metal stalls" of
            # 2026-12-25 were this loop, not the decoder — long sparse windows
            # hit it deterministically). A lone overshooting word cannot be
            # split; accept the overshoot and force the piece boundary forward.
            best_at = max(best_at, cur_piece_first + 1)
            splits.append(best_at)
            piece_start_t = words[best_at - 1][2]
            cur_piece_first = best_at
            i = best_at
        else:
            i += 1
    # (no early return here: piece_words is defined below and both the
    # split and unsplit paths format through it)

    # map hyp split indices to ref positions via the matching blocks
    # (blocks are (a=ref, b=hyp, size) with hyp indices relative to the full
    # hypothesis; hyp_words is the matched-span slice — reconstruct the offset
    # from the first block)
    first_hyp = min(b.b for b in res.blocks if b.size > 0)

    def ref_pos(hyp_rel: int) -> int:
        hyp_abs = hyp_rel + first_hyp
        best = 0
        for b in sorted(res.blocks, key=lambda x: x.b):
            if b.size == 0:
                continue
            if hyp_abs < b.b:
                break
            if hyp_abs < b.b + b.size:
                return b.a + (hyp_abs - b.b)
            best = b.a + b.size
        return best

    # align normalized ref positions back to original transcript tokens:
    # walk both sequences; tokens that normalize empty attach forward
    from training.realign import norm_word
    orig_tokens = transcript.split()
    ref_seq = res.ref_seq or []
    tok_for_ref = []  # original token index for each ref position
    j = 0
    for ti, tok in enumerate(orig_tokens):
        nw = norm_word(tok)
        if not nw:
            continue
        if j < len(ref_seq) and nw == ref_seq[j]:
            tok_for_ref.append(ti)
            j += 1
        elif j < len(ref_seq):
            # mismatch (caption vs normalization artifact): advance anyway
            tok_for_ref.append(ti)
            j += 1
    while len(tok_for_ref) < len(ref_seq):
        tok_for_ref.append(len(orig_tokens))

    def piece_words(t0i: int, t1i: int, p_start: float) -> list:
        """Upstream loader schema for the token range: interpolate each
        token's times from the matching blocks."""
        out = []
        last_end = 0.0
        first_hyp = min(b.b for b in res.blocks if b.size > 0)
        for ti in range(t0i, t1i):
            tok = orig_tokens[ti]
            if not norm_word(tok):
                continue
            rpos = sum(1 for t2 in orig_tokens[:ti] if norm_word(t2))
            st = en = None
            for b in sorted(res.blocks, key=lambda x: x.a):
                if b.size and b.a <= rpos < b.a + b.size:
                    hi = b.b + (rpos - b.a) - first_hyp
                    if 0 <= hi < len(words):
                        st, en = words[hi][1], words[hi][2]
                    break
            if st is None:
                st = last_end + 0.02 if out else 0.02
            if en is None or en <= st:
                en = st + 0.08
            rel_st = max(0.0, st - p_start)
            rel_en = max(rel_st + 0.02, en - p_start)
            out.append({"word": tok, "start": round(rel_st, 3), "end": round(rel_en, 3)})
            last_end = en
        return out

    bounds = [0] + splits + [len(words)]
    pieces = []
    for pi in range(len(bounds) - 1):
        w0, w1 = bounds[pi], bounds[pi + 1]
        if w1 - w0 < 1:
            continue
        p_start = max(res.start, words[w0][1] - 0.05) if pi else res.start
        p_end = words[w1 - 1][2] + 0.05
        if p_end - p_start < min_sec and pieces:
            # too short: fold into the previous piece
            prev = pieces[-1]
            pieces[-1] = (prev[0], p_end, prev[2], prev[3])
            continue
        r0 = ref_pos(w0) if pi else 0
        r1 = ref_pos(w1) if pi < len(bounds) - 2 else len(ref_seq)
        t0 = tok_for_ref[r0] if r0 < len(tok_for_ref) else 0
        t1 = tok_for_ref[r1] if r1 < len(tok_for_ref) else len(orig_tokens)
        piece_text = " ".join(orig_tokens[t0:t1]) if t1 > t0 else ""
        pieces.append((p_start, p_end, piece_text, piece_words(t0, t1, p_start)))
    if not pieces and span <= max_sec:
        return [(res.start, res.end, transcript,
                 piece_words(0, len(orig_tokens), res.start))]
    if not splits:
        return [(res.start, res.end, transcript,
                 piece_words(0, len(orig_tokens), res.start))]
    return pieces or [(res.start, res.end, transcript, [])]



def consume(candidates_dir, out_dir, coverage_min: float = 0.7,
            min_tight_sec: float = 3.0, max_tight_sec: float = 12.0,
            bitrate: str = "32k", verbose: bool = True,
            max_candidates: int = 0) -> dict:
    """Realign every candidate and write the tight-clip shard.

    ``coverage_min`` — fraction of normalized transcript words that must be
    matched in the window reading; below it the content is absent or the
    caption wrong, and the candidate drops out here rather than costing
    admission lanes. ``min_tight_sec`` mirrors the lattice A2 floor — a tight
    span under it can never admit, so cutting it is waste."""
    from training.realign import realign_window, UltraEngine

    candidates_dir = Path(candidates_dir)
    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    rows_in = [json.loads(l) for l in open(candidates_dir / "candidates_manifest.jsonl")]

    stats = {"candidates": len(rows_in), "realigned": 0, "no_match": 0,
             "low_coverage": 0, "out_of_band": 0, "written": 0}
    # Checkpoint contract: a candidate is appended to .consumed only AFTER its
    # rows have hit the manifest, and rows append incrementally — so a crash
    # or timeout never strands clips without rows, and a resume redoes only
    # uncompleted candidates. (The first version of this file wrote rows at
    # the end from memory; the es-0000 timeout at 75% proved that design
    # loses every row.)
    done_file = out_dir / ".consumed"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    manifest_path = out_dir / "shard_manifest.jsonl"
    manifest_fh = open(manifest_path, "a", buffering=1)

    RECYCLE_EVERY = 150  # candidates per engine lifetime; see note above
    with UltraEngine() as engine:
        engine.transcribe_words(np.zeros(16000, dtype=np.float32))  # warm the metal compile
        since_recycle = 0
        completed_this_run = 0
        done_at_start = len(done)
        for i, row in enumerate(rows_in):
            clip_rel = row["path"]
            if clip_rel in done:
                continue
            if max_candidates:
                completed_this_run = (sum(1 for _ in open(done_file)) if done_file.exists() else 0) - done_at_start
                if completed_this_run >= max_candidates:
                    if verbose:
                        print(f"max-candidates {max_candidates} reached; exiting for process recycle", flush=True)
                    break
            if since_recycle >= RECYCLE_EVERY:
                engine.close()
                engine = UltraEngine()
                engine.__enter__()
                engine.transcribe_words(np.zeros(16000, dtype=np.float32))
                since_recycle = 0
            since_recycle += 1
            pcm = decode_pcm(candidates_dir / clip_rel)
            if pcm.size == 0:
                stats["no_match"] += 1
                with open(done_file, "a") as df:
                    df.write(clip_rel + "\n")
                continue
            res = realign_window(pcm, row["transcript"], engine)
            if res is None:
                stats["no_match"] += 1
                with open(done_file, "a") as df:
                    df.write(clip_rel + "\n")
                continue
            if res.coverage < coverage_min:
                stats["low_coverage"] += 1
                with open(done_file, "a") as df:
                    df.write(clip_rel + "\n")
                continue
            tight = res.end - res.start
            if tight < min_tight_sec:
                stats["out_of_band"] += 1
                with open(done_file, "a") as df:
                    df.write(clip_rel + "\n")
                continue
            stats["realigned"] += 1
            pieces = split_at_pauses(res, row["transcript"], max_sec=max_tight_sec,
                                     min_sec=min_tight_sec)
            stem = Path(clip_rel).stem
            wrote_any = False
            for pnum, (p_start, p_end, p_text, p_words) in enumerate(pieces):
                if not p_text.strip():
                    continue
                dur = p_end - p_start
                if dur < min_tight_sec:
                    continue
                suffix = f"_p{pnum}" if len(pieces) > 1 else ""
                out_clip = clips_dir / f"{stem}{suffix}.flac"
                s16 = int(p_start * 16000)
                e16 = int(p_end * 16000)
                if not write_flac(pcm[s16:e16], 16000, out_clip):
                    continue
                # absolute paths: upstream precompute_latents uses manifest paths
                # verbatim (no manifest-parent join), so relative paths only
                # resolve when cwd happens to be the shard root. pathlib consumers
                # (admit: shard_root / row["path"]) handle absolute operands
                # correctly, so absolute is strictly safer.
                manifest_fh.write(json.dumps({
                    "path": str(out_clip.resolve()),
                    "duration": round(dur, 2),
                    "transcript": p_text,
                    "yodas_video_id": row.get("yodas_video_id"),
                    "realign_coverage": round(res.coverage, 3),
                    "realign_start_in_window": round(p_start, 3),
                    "realign_end_in_window": round(p_end, 3),
                    "words": p_words,
                }) + "\n")
                stats["written"] += 1
                wrote_any = True
            if not wrote_any:
                stats["out_of_band"] += 1
            with open(done_file, "a") as df:
                df.write(clip_rel + "\n")
            if verbose and stats["written"] % 20 == 0:
                print(f"consumed {i + 1}/{len(rows_in)}: {stats['written']} written", flush=True)

    manifest_fh.close()
    rows_total = sum(1 for _ in open(manifest_path))
    return {"stats": stats, "manifest": str(manifest_path),
            "rows": rows_total}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m training.consume")
    ap.add_argument("candidates_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--coverage-min", type=float, default=0.7)
    ap.add_argument("--max-candidates", type=int, default=0,
                    help="exit cleanly after this many completions (process recycling)")
    args = ap.parse_args(argv)
    result = consume(args.candidates_dir, args.out, coverage_min=args.coverage_min,
                     max_candidates=args.max_candidates)
    print(json.dumps(result["stats"], indent=2))
    print(f"shard manifest: {result['manifest']} ({result['rows']} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
