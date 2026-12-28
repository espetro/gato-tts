#!/usr/bin/env python3
"""Build a runnable paired listener-preference instrument.

    python -m ttseval.listener_runner --lang ca --candidate /path/to/candidate-pack \
        --out eval/ttseval/listener/ca

The runner synthesizes the same sentences through the currently released
pack and through the candidate pack, writes both clips for each sentence,
randomizes which side each pair is on, and writes a self-contained HTML page
plus the pair table.

The output directory is a complete instrument: `page.html` to open,
`clips/*.wav` next to it, `pairs.json` as the answer key, and `manifest.json`
describing what was compared. A listener downloads a JSON file of answers;
`python -m ttseval.listener_analysis` scores it against the key.

The page does not know which side is the candidate. The key does, and it
stays next to the clips rather than inside the page.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from ttseval.listener import (
    GATING_LANGUAGES,
    PAIRS_PER_LISTENER,
    Pair,
    build_page,
    build_pairs,
    write_wav,
)
from ttseval.suite import load_suite
from ttseval.synth.pack_adapter import PackSynth, _pack_root


def resolve_pack(spec: str) -> Path:
    """A pack is either a directory or a language code in the pack root."""
    candidate = Path(spec).expanduser()
    if candidate.exists():
        return candidate
    path = _pack_root() / spec
    if path.exists():
        return path
    raise SystemExit(f"pack {spec!r} not found as a directory and not in {(_pack_root())}")


def pick_sentences(lang: str, suite: str, count: int, seed: int) -> list[tuple[str, str]]:
    """The sentences a listener will judge, as (utterance_id, text).

    The default suite is `plain`, because a listener is judging how the
    speech sounds, not whether it can read out a currency amount. Plain
    prose is the only text where a preference answer means "this sounds more
    natural" rather than "this got the number right".
    """
    utterances = load_suite(lang, suite=suite)
    if not utterances:
        raise SystemExit(f"no utterances in the {suite} suite for {lang!r}")
    rng = np.random.default_rng(seed)
    # Sort first so the selection depends only on the seed and the suite,
    # not on the order the file happens to be read in.
    rows = sorted(utterances, key=lambda u: u.id)
    if count >= len(rows):
        chosen = rows
    else:
        index = rng.choice(len(rows), size=count, replace=False)
        chosen = [rows[i] for i in sorted(index)]
    return [(u.id, u.text) for u in chosen]


def synthesize(
    pack_dir: Path,
    sentences: list[tuple[str, str]],
    voice: str | None,
    seed: int | None = None,
) -> tuple[list[np.ndarray], int]:
    """Speak every sentence through one pack.

    The seed matters: the exported graph carries a `RandomNormalLike` node,
    so the same pack and the same sentence do not produce the same waveform
    twice unless the runtime is seeded. An instrument whose clips change
    every time it is rebuilt cannot be extended with a second listener
    without invalidating the first one's answers, so the runner seeds both
    sides with the same seed.
    """
    synth = PackSynth(pack_dir, voice=voice, seed=seed)
    clips = [synth.speak(text) for _, text in sentences]
    return clips, synth.sample_rate


def build_instrument(
    baseline_dir: Path,
    candidate_dir: Path,
    lang: str,
    out_dir: Path,
    suite: str = "plain",
    count: int = PAIRS_PER_LISTENER,
    seed: int = 7,
    baseline_voice: str | None = None,
    candidate_voice: str | None = None,
    title: str = "Which voice sounds better?",
) -> dict:
    """Synthesize both sides, write the clips, the key and the page."""
    sentences = pick_sentences(lang, suite, count, seed)
    base_clips, base_rate = synthesize(baseline_dir, sentences, baseline_voice, seed=seed)
    cand_clips, cand_rate = synthesize(candidate_dir, sentences, candidate_voice, seed=seed)

    if base_rate != cand_rate:
        raise SystemExit(
            f"the two packs disagree on the sample rate ({base_rate} vs {cand_rate}); "
            "a paired comparison needs the same rate"
        )

    rows = [
        (uid, text, b, base_rate, c, cand_rate)
        for (uid, text), b, c in zip(sentences, base_clips, cand_clips)
    ]
    pairs = build_pairs(rows, seed=seed)

    clips_dir = out_dir / "clips"
    if clips_dir.exists():
        shutil.rmtree(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}
    for p, row in zip(pairs, rows):
        _, _, base_pcm, _, cand_pcm, _ = row
        for side in ("A", "B"):
            # The baseline was randomized onto one of the two sides, so the
            # clip that lands on a side depends on the pair, not on the side.
            pcm = base_pcm if p.baseline_side == side else cand_pcm
            path = clips_dir / f"{p.pair_id}-{side}.wav"
            written[f"{p.pair_id}-{side}"] = write_wav(path, pcm, base_rate)

    # The hashes on the pair must match the files that were written.
    for p in pairs:
        for side in ("A", "B"):
            expected = written[f"{p.pair_id}-{side}"]
            if p.side_hash(side) != expected:
                raise SystemExit(
                    f"hash mismatch for {p.pair_id} side {side}: "
                    f"pair says {p.side_hash(side)}, file says {expected}"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    page = build_page(pairs, lang=lang, title=title)
    (out_dir / "page.html").write_text(page, encoding="utf-8")

    key = {
        "lang": lang,
        "suite": suite,
        "seed": seed,
        "baseline_pack": str(baseline_dir),
        "candidate_pack": str(candidate_dir),
        "baseline_voice": baseline_voice,
        "candidate_voice": candidate_voice,
        "pairs": [p.as_dict() for p in pairs],
    }
    (out_dir / "pairs.json").write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "lang": lang,
        "suite": suite,
        "seed": seed,
        "n_pairs": len(pairs),
        "sample_rate": base_rate,
        "baseline_pack": str(baseline_dir),
        "candidate_pack": str(candidate_dir),
        "baseline_voice": baseline_voice,
        "candidate_voice": candidate_voice,
        "sentences": [{"id": uid, "text": text} for uid, text in sentences],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def rebuild_page(instrument_dir: Path, title: str = "Which voice sounds better?") -> Path:
    """Rebuild the page from an existing instrument, without re-synthesizing.

    A second listener on the same instrument gets the same clips and the same
    key, so the page can be regenerated from `pairs.json` alone.
    """
    key = json.loads((instrument_dir / "pairs.json").read_text(encoding="utf-8"))
    pairs = [Pair(**p) for p in key["pairs"]]
    page = build_page(pairs, lang=key.get("lang", ""), title=title)
    path = instrument_dir / "page.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=list(GATING_LANGUAGES))
    ap.add_argument("--baseline", default=None, help="baseline pack; defaults to the released pack for the language")
    ap.add_argument("--candidate", help="candidate pack directory or language code")
    ap.add_argument("--out", type=Path, help="output directory for the instrument")
    ap.add_argument("--suite", default="plain", help="sentence suite to draw from")
    ap.add_argument("--count", type=int, default=PAIRS_PER_LISTENER)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--baseline-voice")
    ap.add_argument("--candidate-voice")
    ap.add_argument("--title")
    ap.add_argument(
        "--page-from",
        type=Path,
        help="rebuild page.html from an existing instrument directory and exit",
    )
    a = ap.parse_args(argv)

    if a.page_from:
        path = rebuild_page(a.page_from, title=a.title or "Which voice sounds better?")
        print(f"page written: {path}")
        return 0

    if not a.lang or not a.candidate or not a.out:
        raise SystemExit("--lang, --candidate and --out are required")

    baseline = resolve_pack(a.baseline or a.lang)
    candidate = resolve_pack(a.candidate)

    manifest = build_instrument(
        baseline_dir=baseline,
        candidate_dir=candidate,
        lang=a.lang,
        out_dir=a.out,
        suite=a.suite,
        count=a.count,
        seed=a.seed,
        baseline_voice=a.baseline_voice,
        candidate_voice=a.candidate_voice,
        title=a.title or "Which voice sounds better?",
    )
    print(f"instrument written: {a.out}")
    print(f"  {manifest['n_pairs']} pairs, {manifest['suite']} suite, {manifest['sample_rate']} Hz")
    print(f"  baseline: {manifest['baseline_pack']}")
    print(f"  candidate: {manifest['candidate_pack']}")
    print(f"  open: {a.out / 'page.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
