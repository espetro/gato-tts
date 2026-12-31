#!/usr/bin/env python3
"""Score the paired listener-preference responses.

    python -m ttseval.listener_analysis --instrument eval/ttseval/listener/ca \
        --responses eval/ttseval/listener/ca/responses/*.json

The analysis is the part that has to be right, so it is separate from the
instrument and it is the only place a verdict is produced. It takes the
stored responses and the pair key, resolves each answer against the key, and
reports the candidate's preference with an interval.

Three things the analysis refuses to do.

It does not trust the answer file. Every response carries the hashes of the
clips that were played, and every clip file on disk is re-hashed, so a
response about different audio is rejected rather than counted.

It does not drop ties. A tie is an answer, and it is reported as its own
count, because a panel that says "these are the same" is a different result
from a panel that says "the baseline is better".

It does not pool languages. A preference is a per-language number, and the
gate is two of three gating languages. Pooling would let a strong language
carry a weak one.

The interval is a Wilson interval on the candidate's share of the decided
pairs, which behaves correctly near 0 and 1 and near small counts, where a
normal-approximation interval does not.

Ties are excluded from the interval and reported separately, because "the
candidate is preferred over the baseline among decided pairs" is the claim
the gate makes. The tie share is reported next to it so a panel that decided
almost nothing is visible rather than hidden behind a wide interval.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from ttseval.listener import CHOICES, GATING_LANGUAGES, Pair, wav_duration, wav_hash

# The two-sided 95% normal quantile.
Z95 = 1.959963984540054


@dataclass
class Verdict:
    """The preference result for one language."""

    lang: str
    n_responses: int = 0
    n_listeners: int = 0
    n_pairs: int = 0
    n_decided: int = 0
    n_candidate_wins: int = 0
    n_baseline_wins: int = 0
    n_ties: int = 0
    n_rejected: int = 0
    n_other_language: int = 0
    n_duplicate: int = 0
    n_unchecked: int = 0
    candidate_share: float | None = None
    ci95: tuple[float, float] | None = None
    # The page records how long the listener took on each pair. It is not a
    # gate and it is not used to reject answers, but it is the only signal
    # that a panel was run attentively: a median of a few seconds per pair is
    # a panel that did not listen, and discarding the field would hide that.
    timing: dict = field(default_factory=dict)
    # The same timings relative to the length of the audio each answer
    # covers. Reported, never used to reject an answer.
    relative_timing: dict = field(default_factory=dict)
    per_listener: dict[str, dict] = field(default_factory=dict)
    rejections: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "lang": self.lang,
            "n_responses": self.n_responses,
            "n_listeners": self.n_listeners,
            "n_pairs": self.n_pairs,
            "n_decided": self.n_decided,
            "n_candidate_wins": self.n_candidate_wins,
            "n_baseline_wins": self.n_baseline_wins,
            "n_ties": self.n_ties,
            "n_rejected": self.n_rejected,
            "n_other_language": self.n_other_language,
            "n_duplicate": self.n_duplicate,
            "n_unchecked": self.n_unchecked,
            "candidate_share": None if self.candidate_share is None else round(self.candidate_share, 4),
            "ci95": None if self.ci95 is None else [round(v, 4) for v in self.ci95],
            "timing": self.timing,
            "relative_timing": self.relative_timing,
            "per_listener": self.per_listener,
            "rejections": self.rejections,
        }


def wilson_interval(wins: int, n: int, z: float = Z95) -> tuple[float, float]:
    """A Wilson score interval on a proportion.

    The normal approximation is wrong exactly where this instrument lives:
    small counts and proportions near zero or one. Wilson stays inside
    [0, 1] and keeps a sensible width when there are only a handful of
    decided pairs.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize_timing(seconds: list[float]) -> dict:
    """Summarize the per-pair response times the page recorded.

    Only scored answers contribute. A listener who took three seconds per
    pair and one who took thirty are both legitimate panels, but the
    difference is worth seeing, so the summary reports the spread rather
    than a single number. Answers the page did not time are counted, not
    treated as zero.
    """
    valid = sorted(s for s in seconds if isinstance(s, (int, float)) and s >= 0)
    n_missing = len(seconds) - len(valid)
    if not valid:
        return {"n": 0, "n_missing": n_missing}
    mid = len(valid) // 2
    median = valid[mid] if len(valid) % 2 else (valid[mid - 1] + valid[mid]) / 2
    return {
        "n": len(valid),
        "n_missing": n_missing,
        "min": round(valid[0], 3),
        "median": round(median, 3),
        "mean": round(sum(valid) / len(valid), 3),
        "max": round(valid[-1], 3),
    }


def summarize_relative_timing(
    ratios: list[float | None],
    n_no_floor: int = 0,
    floor_supplied: bool = True,
) -> dict:
    """Summarize how long each answer took relative to the audio it covers.

    The recorded time is the time from pressing "Play both" to picking an
    answer, so it includes playing both clips. Its floor is therefore the
    length of the two clips, which on these instruments is between 6 and 10
    seconds. An absolute threshold on that number would be a guess about the
    population; the ratio against the clip durations is a property of the
    instrument, not of the panel.

    A ratio below 1.0 means the answer was recorded in less time than the
    audio it claims to cover, which is the one thing here that is not a
    judgement call. It is counted and reported. It is never used to reject
    an answer, because a threshold that removes answers turns the panel into
    the subset that survived a filter nobody voted for.

    Pairs with no recorded time are counted as missing, not as zero, because
    the page only times the "Play both" path. A listener who used the two
    native players has good answers and no timing at all.

    The `status` field says why the summary is empty when it is empty, so an
    absent floor is never read as an untimed panel. "ok" means there were
    ratios to summarize, "no_timed_answers" means the panel carried no
    timings at all, and "no_audio_floor" means the caller supplied no clip
    lengths to measure against.
    """
    valid = sorted(r for r in ratios if isinstance(r, (int, float)) and r >= 0)
    n_untimed = len(ratios) - len(valid) - n_no_floor
    if valid:
        status = "ok"
    elif floor_supplied:
        status = "no_timed_answers"
    else:
        status = "no_audio_floor"
    if not valid:
        return {
            "status": status,
            "n": 0,
            "n_untimed": n_untimed,
            "n_no_floor": n_no_floor,
            "n_below_audio": 0,
        }
    mid = len(valid) // 2
    median = valid[mid] if len(valid) % 2 else (valid[mid - 1] + valid[mid]) / 2
    return {
        "status": status,
        "n": len(valid),
        "n_untimed": n_untimed,
        "n_no_floor": n_no_floor,
        # Answers recorded in less time than the audio they cover. Counted,
        # not rejected.
        "n_below_audio": sum(1 for r in valid if r < 1.0),
        "min": round(valid[0], 3),
        "median": round(median, 3),
        "mean": round(sum(valid) / len(valid), 3),
        "max": round(valid[-1], 3),
    }


def load_key(path: Path) -> tuple[str, dict[str, Pair]]:
    """The pair key: language and the pairs by id."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = {p["pair_id"]: Pair(**p) for p in data["pairs"]}
    return data.get("lang", ""), pairs


def verify_clips(instrument_dir: Path, pairs: dict[str, Pair]) -> list[dict]:
    """Re-hash the clips on disk and check them against the key.

    A clip that does not match its key hash was changed after the instrument
    was built, and any response about it is about audio that is not the one
    the instrument describes.
    """
    problems: list[dict] = []
    for pair_id, pair in pairs.items():
        for side in ("A", "B"):
            path = instrument_dir / "clips" / f"{pair_id}-{side}.wav"
            if not path.exists():
                problems.append({"pair_id": pair_id, "side": side, "reason": "missing clip file"})
                continue
            try:
                actual = wav_hash(path)
            except Exception as exc:  # noqa: BLE001 - any failure means the clip is unusable
                problems.append({"pair_id": pair_id, "side": side, "reason": f"unreadable: {exc}"})
                continue
            if actual != pair.side_hash(side):
                problems.append(
                    {
                        "pair_id": pair_id,
                        "side": side,
                        "reason": "clip does not match the key hash",
                        "key_hash": pair.side_hash(side),
                        "file_hash": actual,
                    }
                )
    return problems


def load_responses(paths: list[Path]) -> list[dict]:
    """Read the answer files a listener handed back.

    A file is either a single listener's answers or a list of them. The
    listener's own download is a single object with a `responses` list.

    A file that carries no listener id at all is named after the file itself,
    not after a shared "anonymous". Two different people who both leave the
    id blank are two listeners, and folding them into one would drop half of
    their answers as duplicates.
    """
    out: list[dict] = []
    for path in paths:
        fallback = f"anonymous:{Path(path).stem}"
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list):
            # A bare list is a hand-built answer file with no envelope, so
            # the file itself is the only thing that can name the listener.
            out.extend({**row, "listener_id": row.get("listener_id") or fallback} for row in data)
            continue
        if isinstance(data, dict) and "responses" in data:
            fallback = data.get("listener_id", "") or fallback
            for row in data["responses"]:
                out.append({**row, "listener_id": row.get("listener_id") or fallback})
            continue
        if isinstance(data, dict):
            out.append({**data, "listener_id": data.get("listener_id") or fallback})
            continue
        out.append(data)
    return out


def score(
    responses: list[dict],
    pairs: dict[str, Pair],
    lang: str = "",
    clip_problems: list[dict] | None = None,
    audio_floor: dict[str, float] | None = None,
) -> Verdict:
    """Score the responses against the key.

    `audio_floor` maps a pair id to the total length in seconds of the two
    clips that pair plays. It is used only to put the recorded response time
    on a scale that means something, so the analysis can report how long an
    answer took relative to the audio it covers. It never removes an answer.

    Passing `audio_floor=None` means no clip lengths were supplied, and the
    relative-timing summary then reports status "no_audio_floor" rather than
    pretending the panel was untimed. Callers that have an instrument
    directory should prefer `score_instrument`, which reads the delivered
    clips and supplies the floor itself, so it cannot be forgotten. Direct
    callers of this function that have timings to summarize should pass
    `audio_floor=audio_floor(dir, pairs)`.
    """
    verdict = Verdict(lang=lang)
    broken_pairs = {p["pair_id"] for p in (clip_problems or [])}
    floors = audio_floor or {}

    # One listener answers one pair once. The same file handed in twice, or a
    # listener who reloads the page and answers the same pair again, would
    # otherwise be counted twice, and a doubled count is a louder result than
    # the panel produced. The first answer for a (listener, pair) wins and the
    # repeats are counted, not scored.
    seen: set[tuple[str, str]] = set()
    scored_seconds: list[float | None] = []
    scored_ratios: list[float | None] = []
    n_no_floor = 0

    per_listener: dict[str, dict] = {}
    for row in responses:
        pair_id = str(row.get("pair_id", ""))
        choice = str(row.get("choice", "")).strip()
        listener = str(row.get("listener_id", "")) or "anonymous"

        pair = pairs.get(pair_id)
        if pair is None:
            verdict.n_rejected += 1
            verdict.rejections.append({"pair_id": pair_id, "listener_id": listener, "reason": "pair is not in the key"})
            continue
        if choice not in CHOICES:
            verdict.n_rejected += 1
            verdict.rejections.append({"pair_id": pair_id, "listener_id": listener, "reason": f"unknown choice {choice!r}"})
            continue
        if pair_id in broken_pairs:
            verdict.n_rejected += 1
            verdict.rejections.append({"pair_id": pair_id, "listener_id": listener, "reason": "clip does not match the key hash"})
            continue

        # The response carries the hashes of what was played. If they do not
        # match the key, the answer was recorded against different audio.
        #
        # A response with NO hashes at all is counted, because the analysis
        # has to be able to score a hand-built answer, but it is counted
        # separately. The hashes are the integrity mechanism, so an answer
        # that carries none is an answer nobody can check, and a page that
        # silently stopped recording them would otherwise score as if it had
        # not.
        a_hash = str(row.get("a_hash", ""))
        b_hash = str(row.get("b_hash", ""))
        if not a_hash and not b_hash:
            verdict.n_unchecked += 1
        elif a_hash != pair.side_hash("A") or b_hash != pair.side_hash("B"):
            verdict.n_rejected += 1
            verdict.rejections.append(
                {
                    "pair_id": pair_id,
                    "listener_id": listener,
                    "reason": "the hashes in the response do not match the key",
                }
            )
            continue

        key = (listener, pair_id)
        if key in seen:
            verdict.n_duplicate += 1
            verdict.rejections.append(
                {"pair_id": pair_id, "listener_id": listener, "reason": "duplicate answer for this pair"}
            )
            continue
        seen.add(key)

        verdict.n_responses += 1
        seconds = row.get("seconds")
        timed = (
            float(seconds)
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
            else None
        )
        scored_seconds.append(timed)
        floor = floors.get(pair_id)
        # An untimed answer and a timed answer with no floor are different
        # absences and must not be pooled: one is a listener who never
        # started the clock, the other is a caller who supplied no clip
        # lengths to measure against.
        if timed is None:
            scored_ratios.append(None)
        elif floor:
            scored_ratios.append(timed / floor)
        else:
            n_no_floor += 1
            scored_ratios.append(None)
        bucket = per_listener.setdefault(
            listener, {"n": 0, "candidate_wins": 0, "baseline_wins": 0, "ties": 0}
        )
        bucket["n"] += 1
        if choice == "tie":
            verdict.n_ties += 1
            bucket["ties"] += 1
        elif pair.side_is_baseline(choice):
            verdict.n_baseline_wins += 1
            bucket["baseline_wins"] += 1
        else:
            verdict.n_candidate_wins += 1
            bucket["candidate_wins"] += 1

    verdict.per_listener = per_listener
    verdict.n_listeners = len(per_listener)
    verdict.n_pairs = len(pairs)
    verdict.timing = summarize_timing(scored_seconds)
    verdict.relative_timing = summarize_relative_timing(
        scored_ratios,
        n_no_floor=n_no_floor,
        floor_supplied=audio_floor is not None,
    )
    verdict.n_decided = verdict.n_candidate_wins + verdict.n_baseline_wins
    if verdict.n_decided:
        verdict.candidate_share = verdict.n_candidate_wins / verdict.n_decided
        verdict.ci95 = wilson_interval(verdict.n_candidate_wins, verdict.n_decided)
    return verdict


# A language can only count toward the gate when the panel actually decided a
# minimum number of pairs. Without this, a listener who tied on nineteen pairs
# and picked the candidate on one would count as a whole language won, and two
# such languages would report ship=True on two answers.
MIN_DECIDED_PAIRS = 10


def gate(
    verdicts: dict[str, Verdict],
    languages: tuple[str, ...] = GATING_LANGUAGES,
    min_decided_pairs: int = MIN_DECIDED_PAIRS,
) -> dict:
    """The shipping gate: the candidate wins in at least two of the gating languages.

    A language counts as a win when the candidate's share among decided pairs
    is above one half AND the panel decided at least `min_decided_pairs` pairs.
    A language below that floor is reported as "too little data" and does not
    count toward the gate in either direction, because one decided pair is not
    a preference. The interval is reported for every language, so a win on a
    narrow margin is visible as such rather than hidden behind the word "win".
    """
    per_language = {}
    wins = 0
    for lang in languages:
        v = verdicts.get(lang)
        if v is None or not v.n_decided:
            per_language[lang] = {
                "status": "no data",
                "n_decided": 0,
                "n_listeners": 0,
                "candidate_share": None,
                "ci95": None,
            }
            continue
        if v.n_decided < min_decided_pairs:
            per_language[lang] = {
                "status": "too little data",
                "n_decided": v.n_decided,
                "n_listeners": v.n_listeners,
                "min_decided_pairs": min_decided_pairs,
                "n_candidate_wins": v.n_candidate_wins,
                "n_baseline_wins": v.n_baseline_wins,
                "n_ties": v.n_ties,
                "candidate_share": round(v.candidate_share, 4),
                "ci95": [round(x, 4) for x in v.ci95] if v.ci95 else None,
            }
            continue
        won = v.candidate_share > 0.5
        wins += 1 if won else 0
        per_language[lang] = {
            "status": "candidate preferred" if won else "baseline preferred",
            "n_decided": v.n_decided,
            # The listener count travels with the verdict, because a shipping
            # decision resting on two people has to be visible in the gate's
            # own output rather than only in the per-listener breakdown.
            "n_listeners": v.n_listeners,
            "n_candidate_wins": v.n_candidate_wins,
            "n_baseline_wins": v.n_baseline_wins,
            "n_ties": v.n_ties,
            "candidate_share": round(v.candidate_share, 4),
            "ci95": [round(x, 4) for x in v.ci95] if v.ci95 else None,
        }
    return {
        "rule": "the candidate wins in at least two of the three gating languages, with the interval reported, and a language needs at least the minimum decided pairs to count",
        "languages": list(languages),
        "min_decided_pairs": min_decided_pairs,
        "n_won": wins,
        "ship": wins >= 2,
        "per_language": per_language,
    }


def audio_floor(instrument_dir: Path, pairs: dict[str, Pair]) -> dict[str, float]:
    """The total length in seconds of the two clips each pair plays.

    This is the shortest time an honest answer to that pair could take, so
    it is the scale the recorded response time is read against. The lengths
    come from the delivered files, not from the synthesis call, so the floor
    moves with the audio that was actually shipped.
    """
    floors: dict[str, float] = {}
    for pair_id in pairs:
        total = 0.0
        for side in ("A", "B"):
            path = instrument_dir / "clips" / f"{pair_id}-{side}.wav"
            if not path.exists():
                total = 0.0
                break
            try:
                total += wav_duration(path)
            except Exception:  # noqa: BLE001 - an unreadable clip has no floor
                total = 0.0
                break
        if total > 0:
            floors[pair_id] = total
    return floors


def score_instrument(
    instrument_dir: Path,
    response_paths: list[Path],
) -> tuple[Verdict, list[dict]]:
    """Score one instrument directory against its own response files.

    The answer files are shared across languages when the gate is applied to
    all three at once, so the responses are partitioned by the pair they
    are about. A response whose pair is not in this instrument belongs to
    another language and is counted separately, not rejected: a rejection
    means the answer was about audio that cannot be checked, and that is a
    different thing from an answer that is about another language.
    """
    lang, pairs = load_key(instrument_dir / "pairs.json")
    problems = verify_clips(instrument_dir, pairs)
    responses = load_responses(response_paths)
    mine = [r for r in responses if str(r.get("pair_id", "")) in pairs]
    other = len(responses) - len(mine)
    verdict = score(
        mine,
        pairs,
        lang=lang,
        clip_problems=problems,
        audio_floor=audio_floor(instrument_dir, pairs),
    )
    verdict.n_other_language = other
    return verdict, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--instrument",
        type=Path,
        action="append",
        required=True,
        help="the instrument directory; give it once per language to apply the gate",
    )
    ap.add_argument("--responses", nargs="+", type=Path, required=True, help="answer files")
    ap.add_argument("--out", type=Path, help="write the scored result here")
    ap.add_argument("--gate", action="store_true", help="apply the two-of-three shipping gate")
    a = ap.parse_args(argv)

    verdicts: dict[str, Verdict] = {}
    result: dict = {"verdicts": {}, "clip_problems": {}}
    for instrument in a.instrument:
        verdict, problems = score_instrument(instrument, a.responses)
        lang = verdict.lang or instrument.name
        verdicts[lang] = verdict
        result["verdicts"][lang] = verdict.as_dict()
        result["clip_problems"][lang] = problems

        print(f"\nlanguage {lang}")
        print(
            f"  responses {verdict.n_responses} from {verdict.n_listeners} listeners "
            f"over {verdict.n_pairs} pairs"
        )
        print(
            f"  candidate {verdict.n_candidate_wins}, baseline {verdict.n_baseline_wins}, "
            f"ties {verdict.n_ties}, rejected {verdict.n_rejected}, duplicates {verdict.n_duplicate}"
        )
        if verdict.n_unchecked:
            print(
                f"  {verdict.n_unchecked} answers carried no clip hashes, so they "
                f"could not be checked against the audio"
            )
        if verdict.timing.get("n"):
            t = verdict.timing
            print(
                f"  time per pair: median {t['median']:.1f}s, mean {t['mean']:.1f}s, "
                f"range {t['min']:.1f}-{t['max']:.1f}s over {t['n']} timed answers"
            )
        if verdict.relative_timing.get("n"):
            r = verdict.relative_timing
            print(
                f"  time relative to the audio: median {r['median']:.2f}x, "
                f"range {r['min']:.2f}-{r['max']:.2f}x, "
                f"{r['n_below_audio']} answers faster than the audio (reported, not rejected)"
            )
        elif verdict.relative_timing.get("status") == "no_audio_floor":
            print(
                "  no clip lengths were supplied, so the answer times cannot be "
                "compared against the audio they cover"
            )
        if verdict.n_other_language:
            print(f"  {verdict.n_other_language} responses belonged to other languages")
        if verdict.candidate_share is not None:
            lo, hi = verdict.ci95
            print(f"  candidate share {verdict.candidate_share:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        else:
            print("  no decided pairs")
        if problems:
            print(f"  clip problems: {len(problems)}")

    if a.gate:
        g = gate(verdicts)
        result["gate"] = g
        print(f"\ngate: {g['n_won']} of {len(g['languages'])} languages, ship={g['ship']}")
        for lang, row in g["per_language"].items():
            print(
                f"  {lang}: {row['status']}  share={row['candidate_share']}  ci95={row['ci95']}"
                f"  listeners={row.get('n_listeners', 0)}  decided={row.get('n_decided', 0)}"
            )

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
