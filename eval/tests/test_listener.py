"""The paired listener-preference instrument.

The instrument is what produces the shipping measurement, and its failure
modes are quiet: an answer that was never stored, a hash that does not match
the clip, a tie that got dropped. These tests pin the parts that would
silently produce a wrong number.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ttseval.listener import (
    GATING_LANGUAGES,
    PAIRS_PER_LISTENER,
    Pair,
    Response,
    Session,
    build_page,
    build_pairs,
    clip_hash,
    quantize,
    wav_hash,
    write_wav,
)
from ttseval.listener_analysis import (
    Verdict,
    audio_floor,
    gate,
    load_responses,
    score,
    verify_clips,
    wilson_interval,
)
from ttseval.listener_runner import build_instrument, pick_sentences


def _pcm(seed: int, n: int = 4800) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n) * 0.1).astype(np.float32)


def _rows(n: int = 4):
    rows = []
    for i in range(n):
        rows.append((f"u-{i:03d}", f"text {i}", _pcm(i), 24000, _pcm(i + 100), 24000))
    return rows


def test_the_hash_covers_the_samples_and_the_rate():
    a = clip_hash(_pcm(1), 24000)
    b = clip_hash(_pcm(1), 16000)
    assert a != b, "the same samples at a different rate are a different clip"


def test_the_hash_is_stable_for_the_same_audio():
    assert clip_hash(_pcm(3), 24000) == clip_hash(_pcm(3), 24000)


def test_the_hash_survives_the_round_trip_through_a_wav(tmp_path: Path):
    """A verifier re-hashes the delivered file, so the file's hash and the
    recorded hash have to be the same number."""
    pcm = _pcm(5)
    path = tmp_path / "clip.wav"
    written = write_wav(path, pcm, 24000)
    assert written == clip_hash(pcm, 24000)
    assert wav_hash(path) == written


def test_the_quantization_is_the_delivered_quantization():
    pcm = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    q = quantize(pcm)
    assert q.dtype == np.int16
    assert q[0] == 0
    assert q[-1] == -32767


def test_the_pairs_randomize_the_baseline_side():
    rows = _rows(40)
    sides = [p.baseline_side for p in build_pairs(rows, seed=3)]
    assert set(sides) == {"A", "B"}, "both sides have to be used, or the order is not randomized"
    # The same seed gives the same layout, so an instrument is reproducible.
    assert sides == [p.baseline_side for p in build_pairs(rows, seed=3)]


def test_a_pair_knows_which_hash_is_on_which_side():
    rows = _rows(1)
    pair = build_pairs(rows, seed=1)[0]
    assert pair.side_hash(pair.baseline_side) == pair.baseline_hash
    other = "B" if pair.baseline_side == "A" else "A"
    assert pair.side_hash(other) == pair.candidate_hash
    assert pair.side_is_baseline(pair.baseline_side)
    assert not pair.side_is_baseline(other)


def test_the_page_does_not_say_which_side_is_the_candidate():
    rows = _rows(3)
    pairs = build_pairs(rows, seed=2)
    page = build_page(pairs, lang="ca")
    assert "baseline" not in page.lower()
    assert "candidate" not in page.lower()


def test_the_page_carries_both_hashes_of_every_pair():
    pairs = build_pairs(_rows(3), seed=2)
    page = build_page(pairs, lang="ca")
    for p in pairs:
        assert p.side_hash("A") in page
        assert p.side_hash("B") in page


def _page_items(pairs):
    """The page's own PAIRS array, which is what the browser runs on.

    Reading the page rather than the key is the point: a test that builds its
    expectations from the key's own view cannot see a disagreement between the
    page and the checker, and that is exactly where the label bug lived.
    """
    page = build_page(pairs, lang="ca")
    body = page.split("const PAIRS = ", 1)[1].split(";\nconst LANG", 1)[0]
    return json.loads(body)


def test_the_first_button_votes_for_the_clip_that_was_heard_first():
    """The first player plays file A, and the 'First sounds better' button
    sends choice A. Those have to be the same clip.

    The page used to address the first player by the pair's BASELINE side, so
    on every baseline-on-B pair the listener heard the baseline first and the
    button voted for the candidate. That inverted 12 of 20 pairs."""
    pairs = build_pairs(_rows(20), seed=7)
    by_id = {it["pair_id"]: it for it in _page_items(pairs)}
    for p in pairs:
        first_src = by_id[p.pair_id]["a"]["src"]
        first_letter = first_src.rsplit("-", 1)[1].removesuffix(".wav")
        assert first_letter == "A", (
            f"{p.pair_id}: the first player shows {first_src}, but the "
            f"'First sounds better' button is scored as file letter A"
        )


def test_the_hashes_the_page_records_pass_the_checker():
    """The page records the hash of the clip it played, and the checker
    compares those hashes against the key. A listener's own answers must not
    be rejected as uncheckable.

    With the label bug, the 12 baseline-on-B answers of every 20 were
    rejected, so a real panel would have silently lost most of its votes."""
    pairs = build_pairs(_rows(20), seed=7)
    items = _page_items(pairs)
    responses = [
        {
            "pair_id": it["pair_id"],
            "listener_id": "L1",
            "choice": "A",
            "a_hash": it["a"]["hash"],
            "b_hash": it["b"]["hash"],
        }
        for it in items
    ]
    verdict = score(responses, {p.pair_id: p for p in pairs}, lang="ca")
    assert verdict.n_rejected == 0, (
        f"{verdict.n_rejected} of {len(pairs)} answers were rejected even "
        f"though the listener's own page recorded them"
    )
    assert verdict.n_responses == len(pairs)


def test_a_first_clip_always_listener_votes_for_the_first_clip_of_each_pair():
    """A listener who always clicks 'First sounds better' votes for the first
    clip of every pair. The layout is randomized, so that listener splits
    their votes exactly as the first clips split between the two arms.

    If this ever comes out unanimous the page is not randomizing, and if it
    comes out inverted the page and the checker disagree about which clip was
    first."""
    pairs = build_pairs(_rows(20), seed=7)
    items = _page_items(pairs)
    responses = [
        {
            "pair_id": it["pair_id"],
            "listener_id": "L1",
            "choice": "A",
            "a_hash": it["a"]["hash"],
            "b_hash": it["b"]["hash"],
        }
        for it in items
    ]
    verdict = score(responses, {p.pair_id: p for p in pairs}, lang="ca")
    first_clip_is_candidate = sum(1 for p in pairs if p.baseline_side == "B")
    assert verdict.n_candidate_wins == first_clip_is_candidate
    assert verdict.n_baseline_wins == len(pairs) - first_clip_is_candidate
    # A listener who only ever picks the first clip must not look like a
    # panel that prefers one arm; the two arms should split their votes.
    assert 0 < verdict.n_candidate_wins < len(pairs)


def test_the_page_does_not_leak_which_arm_is_the_baseline():
    """The page is handed the pair table without the key, so a listener who
    opens the page source learns nothing about the answer.

    The page used to address each clip by the pair's baseline side, which put
    the answer key into the page: the slot letter said which arm was the
    baseline on that pair."""
    pairs = build_pairs(_rows(6), seed=7)
    items = _page_items(pairs)
    by_id = {it["pair_id"]: it for it in items}
    for p in pairs:
        item = by_id[p.pair_id]
        # The slots are the file letters, not the arm names, so the page
        # carries no field that says which arm is the baseline.
        assert item["a"]["side"] == "A"
        assert item["b"]["side"] == "B"
        assert "baseline_side" not in item
        assert "baseline_hash" not in item
        assert "candidate_hash" not in item


def test_an_instrument_with_two_identical_arms_cannot_be_built():
    """A pair whose two clips are the same audio measures nothing, and every
    integrity check on a pair is symmetric so a null comparison passes all of
    them and looks like a clean result. The guard has to be at build time."""
    import pytest

    pcm = _pcm(1)
    rows = [("u-000", "text", pcm, 24000, pcm, 24000)]
    with pytest.raises(ValueError, match="same"):
        build_pairs(rows, seed=7)


def test_the_page_stores_the_answer_when_a_choice_is_made():
    """The page used to count the answers before pushing the new one, so the
    count was always zero and the answer was never stored."""
    pairs = build_pairs(_rows(2), seed=2)
    page = build_page(pairs, lang="ca")
    assert "answers.push(" in page
    # The push has to come before the progress counter is updated.
    push = page.index("answers.push(")
    counter = page.index("progressEl.value")
    assert push < counter
    # And the guard must not reject the first answer.
    assert "if (pair.answered) return;" in page


def test_the_page_uses_the_same_case_for_the_button_and_the_selector():
    """The page used to look for `[data-side="a"]` while the buttons carried
    `data-side="A"`, so picking an answer threw and nothing was stored."""
    pairs = build_pairs(_rows(2), seed=2)
    page = build_page(pairs, lang="ca")
    assert 'data-side="A"' in page
    assert 'data-side="B"' in page
    # The script must not fold the case of the choice when it compares it
    # against the side it is marking.
    assert "choice.toLowerCase()" not in page


def test_the_page_does_not_fill_the_pressed_button_with_the_page_background():
    """The page used to fill the pressed button with `currentColor` and set
    its text to the `Canvas` system color, which is the page background, so
    the chosen answer was white on white and the listener could not see what
    they had picked."""
    pairs = build_pairs(_rows(2), seed=2)
    page = build_page(pairs, lang="ca")
    assert "color: Canvas;" not in page
    assert "var(--ink)" in page and "var(--surface)" in page


def test_the_page_escapes_a_closing_script_tag_in_the_text():
    rows = [("u-000", "hola </script><script>alert(1)</script>", _pcm(1), 24000, _pcm(2), 24000)]
    pairs = build_pairs(rows, seed=1)
    page = build_page(pairs, lang="ca")
    # The raw closing tag must not survive into the page body.
    body = page.split("const PAIRS = ", 1)[1]
    assert "</script><script>" not in body


def test_a_session_round_trips_through_a_file(tmp_path: Path):
    session = Session(
        session_id="s1",
        listener_id="L1",
        lang="ca",
        pairs=build_pairs(_rows(2), seed=4),
        responses=[Response(pair_id="x", listener_id="L1", choice="A", a_hash="aa", b_hash="bb")],
        metadata={"note": "hi"},
    )
    path = tmp_path / "session.json"
    session.save(path)
    back = Session.load(path)
    assert back.listener_id == "L1"
    assert back.pairs == session.pairs
    assert back.responses == session.responses
    assert back.metadata == {"note": "hi"}


def test_a_stored_response_carries_the_hashes():
    row = Response.from_dict({"pair_id": "p", "listener_id": "L", "choice": "A", "a_hash": "aa", "b_hash": "bb"})
    assert row.a_hash == "aa"
    assert row.b_hash == "bb"


def test_the_wilson_interval_stays_inside_the_unit_range():
    lo, hi = wilson_interval(0, 5)
    assert 0.0 <= lo <= hi <= 1.0
    lo, hi = wilson_interval(5, 5)
    assert 0.0 <= lo <= hi <= 1.0


def test_the_wilson_interval_is_wider_with_fewer_observations():
    narrow = wilson_interval(45, 50)
    wide = wilson_interval(9, 10)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_the_wilson_interval_contains_the_observed_share():
    lo, hi = wilson_interval(30, 40)
    assert lo <= 0.75 <= hi


def test_a_response_for_a_pair_that_is_not_in_the_key_is_rejected():
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=6)}
    verdict = score([{"pair_id": "nope", "listener_id": "L", "choice": "A"}], pairs, lang="ca")
    assert verdict.n_rejected == 1
    assert verdict.n_responses == 0


def test_a_response_with_a_wrong_hash_is_rejected():
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=6)}
    pair_id = next(iter(pairs))
    verdict = score(
        [{"pair_id": pair_id, "listener_id": "L", "choice": "A", "a_hash": "wrong", "b_hash": "wrong"}],
        pairs,
        lang="ca",
    )
    assert verdict.n_rejected == 1
    assert verdict.n_responses == 0


def test_an_unknown_choice_is_rejected():
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=6)}
    pair_id = next(iter(pairs))
    verdict = score([{"pair_id": pair_id, "listener_id": "L", "choice": "maybe"}], pairs, lang="ca")
    assert verdict.n_rejected == 1


def test_a_candidate_win_is_counted_against_the_baseline_side():
    pairs = {p.pair_id: p for p in build_pairs(_rows(6), seed=8)}
    pair = next(p for p in pairs.values() if p.baseline_side == "A")
    verdict = score(
        [{"pair_id": pair.pair_id, "listener_id": "L", "choice": "B", "a_hash": pair.side_hash("A"), "b_hash": pair.side_hash("B")}],
        pairs,
        lang="ca",
    )
    assert verdict.n_candidate_wins == 1
    assert verdict.n_baseline_wins == 0


def test_a_baseline_win_is_counted_for_the_baseline():
    pairs = {p.pair_id: p for p in build_pairs(_rows(6), seed=8)}
    pair = next(p for p in pairs.values() if p.baseline_side == "A")
    verdict = score(
        [{"pair_id": pair.pair_id, "listener_id": "L", "choice": "A", "a_hash": pair.side_hash("A"), "b_hash": pair.side_hash("B")}],
        pairs,
        lang="ca",
    )
    assert verdict.n_baseline_wins == 1
    assert verdict.n_candidate_wins == 0


def test_a_tie_is_counted_and_excluded_from_the_share():
    pairs = {p.pair_id: p for p in build_pairs(_rows(6), seed=8)}
    pair = next(iter(pairs.values()))
    verdict = score(
        [{"pair_id": pair.pair_id, "listener_id": "L", "choice": "tie"}],
        pairs,
        lang="ca",
    )
    assert verdict.n_ties == 1
    assert verdict.n_decided == 0
    assert verdict.candidate_share is None


def test_the_per_listener_breakdown_is_kept():
    pairs = {p.pair_id: p for p in build_pairs(_rows(6), seed=8)}
    ids = list(pairs)[:2]
    rows = [
        {"pair_id": ids[0], "listener_id": "L1", "choice": "A"},
        {"pair_id": ids[1], "listener_id": "L2", "choice": "tie"},
    ]
    verdict = score(rows, pairs, lang="ca")
    assert set(verdict.per_listener) == {"L1", "L2"}
    assert verdict.n_listeners == 2


def test_the_gate_needs_two_of_three_languages():
    def v(share_wins: int, decided: int) -> Verdict:
        out = Verdict(lang="x")
        out.n_candidate_wins = share_wins
        out.n_baseline_wins = decided - share_wins
        out.n_decided = decided
        out.candidate_share = share_wins / decided if decided else None
        return out

    verdicts = {"ca": v(14, 20), "gl": v(12, 20), "pl": v(6, 20)}
    assert gate(verdicts)["ship"] is True
    assert gate(verdicts)["n_won"] == 2

    verdicts = {"ca": v(14, 20), "gl": v(6, 20), "pl": v(6, 20)}
    assert gate(verdicts)["ship"] is False

    verdicts = {"ca": v(10, 20), "gl": v(10, 20), "pl": v(10, 20)}
    assert gate(verdicts)["ship"] is False, "an exact tie is not a preference"


def test_the_gate_does_not_count_a_language_on_one_decided_pair():
    """A listener who tied on nineteen pairs and picked the candidate on one
    has not told us the language prefers the candidate. Without a floor the
    gate would report ship=True on two such answers."""
    def v(wins: int, decided: int) -> Verdict:
        out = Verdict(lang="x")
        out.n_candidate_wins = wins
        out.n_baseline_wins = decided - wins
        out.n_decided = decided
        out.candidate_share = wins / decided if decided else None
        out.ci95 = wilson_interval(wins, decided)
        return out

    verdicts = {"ca": v(1, 1), "gl": v(1, 1), "pl": v(1, 1)}
    result = gate(verdicts)
    assert result["ship"] is False, "one decided pair per language is not a preference"
    assert result["n_won"] == 0
    assert result["per_language"]["ca"]["status"] == "too little data"

    # The same unanimous direction on enough pairs is a real win.
    verdicts = {"ca": v(20, 20), "gl": v(20, 20), "pl": v(20, 20)}
    assert gate(verdicts)["ship"] is True


def test_a_duplicate_answer_for_a_pair_is_counted_once():
    """The same answer file handed in twice, or a listener who answered the
    same pair again, must not double the count. A doubled count is a louder
    result than the panel produced."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(6), seed=8)}
    responses = []
    for p in pairs.values():
        responses.append(
            {
                "pair_id": p.pair_id,
                "listener_id": "L1",
                "choice": p.baseline_side,
                "a_hash": p.side_hash("A"),
                "b_hash": p.side_hash("B"),
            }
        )
    # The listener's file is scored twice.
    verdict = score(responses + responses, pairs, lang="ca")
    assert verdict.n_responses == 6, "the duplicates are not counted as responses"
    assert verdict.n_baseline_wins == 6
    assert verdict.n_duplicate == 6
    assert verdict.n_listeners == 1


def test_the_gate_reports_a_language_with_no_data_as_no_data():
    verdicts = {"ca": Verdict(lang="ca")}
    result = gate(verdicts)
    assert result["per_language"]["ca"]["status"] == "no data"
    assert result["ship"] is False


def test_the_gate_reports_the_interval_for_every_language():
    v = Verdict(lang="ca")
    v.n_candidate_wins, v.n_baseline_wins, v.n_decided = 6, 4, 10
    v.candidate_share = 0.6
    v.ci95 = wilson_interval(6, 10)
    result = gate({"ca": v})
    assert result["per_language"]["ca"]["ci95"] is not None


def test_the_clip_verification_catches_a_changed_clip(tmp_path: Path):
    pairs = build_pairs(_rows(2), seed=9)
    (tmp_path / "clips").mkdir()
    for p in pairs:
        for side in ("A", "B"):
            # A seed that is guaranteed not to be one of the row seeds, so
            # the written clip can never coincide with the key's clip.
            # `hash()` is salted per process, so it is not usable here.
            write_wav(tmp_path / "clips" / f"{p.pair_id}-{side}.wav", _pcm(9000 + ord(side)), 24000)
    # The written clips are not the key's clips, so every one of them is a
    # problem.
    problems = verify_clips(tmp_path, {p.pair_id: p for p in pairs})
    assert len(problems) == 2 * len(pairs)


def test_the_clip_verification_passes_for_an_untouched_instrument(tmp_path: Path):
    rows = _rows(2)
    pairs = build_pairs(rows, seed=9)
    (tmp_path / "clips").mkdir()
    for p, row in zip(pairs, rows):
        _, _, base_pcm, _, cand_pcm, _ = row
        for side in ("A", "B"):
            pcm = base_pcm if p.baseline_side == side else cand_pcm
            write_wav(tmp_path / "clips" / f"{p.pair_id}-{side}.wav", pcm, 24000)
    problems = verify_clips(tmp_path, {p.pair_id: p for p in pairs})
    assert problems == []


def test_the_response_loader_reads_a_listener_download(tmp_path: Path):
    path = tmp_path / "answers.json"
    path.write_text(
        json.dumps(
            {
                "listener_id": "L9",
                "lang": "ca",
                "responses": [{"pair_id": "p1", "choice": "A"}, {"pair_id": "p2", "choice": "tie"}],
            }
        ),
        encoding="utf-8",
    )
    rows = load_responses([path])
    assert len(rows) == 2
    assert all(r["listener_id"] == "L9" for r in rows)


def test_the_response_loader_reads_a_list_of_downloads(tmp_path: Path):
    path = tmp_path / "answers.json"
    path.write_text(
        json.dumps([{"pair_id": "p1", "choice": "A", "listener_id": "L1"}]),
        encoding="utf-8",
    )
    rows = load_responses([path])
    assert len(rows) == 1
    assert rows[0]["listener_id"] == "L1"


def test_the_sentences_come_from_the_plain_suite():
    rows = pick_sentences("ca", "plain", 5, seed=1)
    assert len(rows) == 5
    ids = [uid for uid, _ in rows]
    assert len(set(ids)) == 5


def test_the_sentence_selection_is_reproducible():
    a = pick_sentences("ca", "plain", 5, seed=1)
    b = pick_sentences("ca", "plain", 5, seed=1)
    assert a == b


def test_the_instrument_builds_and_scores(tmp_path: Path, monkeypatch):
    """The whole thing end to end, with a stub pack so no model is needed."""
    import ttseval.listener_runner as runner

    class FakeSynth:
        def __init__(self, pack_dir, voice=None, **kwargs):
            self.pack_dir = Path(pack_dir)
            self.sample_rate = 24000
            self.lang = self.pack_dir.name

        def speak(self, text, voice=None, style=None, speed=1.0):
            # The two arms have to differ: the builder refuses to build an
            # instrument whose two clips are the same audio, because that
            # measures nothing. The pack directory name stands in for the
            # difference between two real packs here.
            n = 1200 + len(text) * 10
            offset = 0.0 if self.pack_dir.name == "base" else 0.03
            return np.sin(np.arange(n) * 0.05 + offset).astype(np.float32) * 0.2

    monkeypatch.setattr(runner, "PackSynth", FakeSynth)
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    out = tmp_path / "instrument"
    manifest = runner.build_instrument(
        baseline_dir=base,
        candidate_dir=cand,
        lang="ca",
        out_dir=out,
        count=3,
        seed=11,
    )
    assert manifest["n_pairs"] == 3
    assert (out / "page.html").exists()
    assert (out / "pairs.json").exists()
    assert len(list((out / "clips").glob("*.wav"))) == 6

    key = json.loads((out / "pairs.json").read_text(encoding="utf-8"))
    pairs = {p["pair_id"]: Pair(**p) for p in key["pairs"]}
    assert verify_clips(out, pairs) == []

    # A listener who always picks the baseline side wins every time.
    responses = []
    for p in pairs.values():
        side = p.baseline_side
        responses.append(
            {
                "pair_id": p.pair_id,
                "listener_id": "L1",
                "choice": side,
                "a_hash": p.side_hash("A"),
                "b_hash": p.side_hash("B"),
            }
        )
    verdict = score(responses, pairs, lang="ca")
    assert verdict.n_baseline_wins == 3
    assert verdict.n_candidate_wins == 0
    assert verdict.candidate_share == 0.0


def test_the_gating_languages_are_the_three_we_gate_on():
    assert GATING_LANGUAGES == ("ca", "gl", "pl")


def test_a_session_holds_twenty_pairs_by_default():
    assert PAIRS_PER_LISTENER == 20


def test_responses_for_another_language_are_not_counted_as_rejected(tmp_path: Path):
    """The gate is applied to all three languages at once, so the answer
    files are shared. A response about another language is not an
    uncheckable answer, it is an answer for a different instrument."""
    from ttseval.listener_analysis import score_instrument

    instrument = tmp_path / "ca"
    instrument.mkdir()
    pairs = build_pairs(_rows(2), seed=21)
    (instrument / "clips").mkdir()
    for p, row in zip(pairs, _rows(2)):
        _, _, base_pcm, _, cand_pcm, _ = row
        for side in ("A", "B"):
            pcm = base_pcm if p.baseline_side == side else cand_pcm
            write_wav(instrument / "clips" / f"{p.pair_id}-{side}.wav", pcm, 24000)
    (instrument / "pairs.json").write_text(
        json.dumps({"lang": "ca", "pairs": [p.as_dict() for p in pairs]}),
        encoding="utf-8",
    )

    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps(
            {
                "listener_id": "L1",
                "responses": [
                    {"pair_id": pairs[0].pair_id, "choice": "A"},
                    {"pair_id": "gl-prose-001-7-00", "choice": "B"},
                ],
            }
        ),
        encoding="utf-8",
    )
    verdict, problems = score_instrument(instrument, [answers])
    assert verdict.n_responses == 1
    assert verdict.n_rejected == 0
    assert verdict.n_other_language == 1
    assert problems == []


def test_the_instrument_is_reproducible(tmp_path: Path, monkeypatch):
    """The exported graph carries a RandomNormalLike node, so the same pack
    and the same sentence do not produce the same waveform twice unless the
    runtime is seeded. An instrument that changes when it is rebuilt cannot
    take a second listener without invalidating the first one's answers."""
    import ttseval.listener_runner as runner

    class FakeSynth:
        def __init__(self, pack_dir, voice=None, seed=None, **kwargs):
            self.sample_rate = 24000
            self.seed = seed
            self.pack_dir = Path(pack_dir)
            self.lang = self.pack_dir.name

        def speak(self, text, voice=None, style=None, speed=1.0):
            # The noise the real graph injects, keyed by the seed.
            rng = np.random.default_rng(self.seed)
            n = 1200 + len(text) * 10
            # The two arms differ, because an instrument whose arms are the
            # same audio measures nothing and the builder refuses to make one.
            offset = 0.0 if Path(self.pack_dir).name == "base" else 0.03
            return (np.sin(np.arange(n) * 0.05 + offset) + rng.normal(size=n) * 0.01).astype(np.float32)

    monkeypatch.setattr(runner, "PackSynth", FakeSynth)
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    outs = []
    for i in (1, 2):
        out = tmp_path / f"instrument{i}"
        runner.build_instrument(
            baseline_dir=base,
            candidate_dir=cand,
            lang="ca",
            out_dir=out,
            count=3,
            seed=13,
        )
        outs.append(json.loads((out / "pairs.json").read_text(encoding="utf-8")))

    assert [p["baseline_hash"] for p in outs[0]["pairs"]] == [
        p["baseline_hash"] for p in outs[1]["pairs"]
    ]
    assert [p["candidate_hash"] for p in outs[0]["pairs"]] == [
        p["candidate_hash"] for p in outs[1]["pairs"]
    ]


def test_the_runner_seeds_both_sides_with_the_same_seed(tmp_path: Path, monkeypatch):
    import ttseval.listener_runner as runner

    seeds = []

    class FakeSynth:
        def __init__(self, pack_dir, voice=None, seed=None, **kwargs):
            seeds.append(seed)
            self.sample_rate = 24000
            self.pack_dir = Path(pack_dir)
            self.lang = self.pack_dir.name

        def speak(self, text, voice=None, style=None, speed=1.0):
            # The two arms differ, because the builder refuses to build an
            # instrument whose two clips are the same audio.
            offset = 0.0 if Path(self.pack_dir).name == "base" else 0.03
            return np.full(1200, offset, dtype=np.float32)

    monkeypatch.setattr(runner, "PackSynth", FakeSynth)
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    runner.build_instrument(
        baseline_dir=base,
        candidate_dir=cand,
        lang="ca",
        out_dir=tmp_path / "instrument",
        count=2,
        seed=17,
    )
    assert seeds == [17, 17]


def test_the_page_can_be_rebuilt_without_re_synthesizing(tmp_path: Path, monkeypatch):
    """A second listener on the same instrument gets the same clips, so the
    page has to be rebuildable from the key alone."""
    import ttseval.listener_runner as runner

    class FakeSynth:
        def __init__(self, pack_dir, voice=None, seed=None, **kwargs):
            self.sample_rate = 24000
            self.pack_dir = Path(pack_dir)
            self.lang = self.pack_dir.name

        def speak(self, text, voice=None, style=None, speed=1.0):
            n = 1200 + len(text) * 10
            # The two arms differ, because the builder refuses to build an
            # instrument whose two clips are the same audio.
            offset = 0.0 if self.pack_dir.name == "base" else 0.03
            return np.sin(np.arange(n) * 0.05 + offset).astype(np.float32)

    monkeypatch.setattr(runner, "PackSynth", FakeSynth)
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    base.mkdir()
    cand.mkdir()
    out = tmp_path / "instrument"
    runner.build_instrument(
        baseline_dir=base,
        candidate_dir=cand,
        lang="ca",
        out_dir=out,
        count=2,
        seed=19,
    )
    page = (out / "page.html").read_text(encoding="utf-8")
    (out / "page.html").write_text("clobbered", encoding="utf-8")
    runner.rebuild_page(out)
    assert (out / "page.html").read_text(encoding="utf-8") == page


def _answer(pairs, listener="L1", choice=None, seconds=None, with_hashes=True):
    """One answer row about one pair."""
    row = {
        "pair_id": pairs[0].pair_id,
        "listener_id": listener,
        "choice": choice or pairs[0].baseline_side,
    }
    if with_hashes:
        row["a_hash"] = pairs[0].side_hash("A")
        row["b_hash"] = pairs[0].side_hash("B")
    if seconds is not None:
        row["seconds"] = seconds
    return row


def test_an_answer_without_hashes_is_counted_but_reported_as_unchecked():
    """A response with no hashes cannot be checked against the audio. It is
    still scored, because the analysis has to be able to score a hand-built
    answer, but it is counted separately so a page that quietly stopped
    recording hashes does not look like a checked panel."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(3), seed=11)}
    plist = list(pairs.values())
    verdict = score([_answer(plist, with_hashes=False)], pairs, lang="ca")
    assert verdict.n_responses == 1
    assert verdict.n_unchecked == 1
    assert verdict.n_rejected == 0


def test_an_answer_with_only_one_hash_is_rejected():
    """Half a hash is not a check. A response with one of the two hashes
    present is treated as a mismatch, because the partial state means the
    page did not record what it is supposed to record."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(3), seed=12)}
    plist = list(pairs.values())
    row = _answer(plist)
    del row["b_hash"]
    verdict = score([row], pairs, lang="ca")
    assert verdict.n_responses == 0
    assert verdict.n_rejected == 1
    assert verdict.n_unchecked == 0


def test_two_anonymous_files_are_two_listeners(tmp_path: Path):
    """Two people who both leave the id blank are two listeners. Folding
    them into one shared "anonymous" would keep one file's answers and
    throw the other's away as duplicates."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(3), seed=13)}
    plist = list(pairs.values())
    for name in ("first", "second"):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "listener_id": "",
                    "lang": "ca",
                    "responses": [
                        {
                            "pair_id": p.pair_id,
                            "listener_id": "",
                            "choice": p.baseline_side,
                            "a_hash": p.side_hash("A"),
                            "b_hash": p.side_hash("B"),
                        }
                        for p in plist
                    ],
                }
            ),
            encoding="utf-8",
        )
    rows = load_responses([tmp_path / "first.json", tmp_path / "second.json"])
    verdict = score(rows, pairs, lang="ca")
    assert verdict.n_listeners == 2
    assert verdict.n_responses == len(plist) * 2
    assert verdict.n_duplicate == 0


def test_the_gate_reports_the_listener_count():
    """A ship decision resting on two people has to be visible in the gate's
    own output, not only in the per-listener breakdown."""
    v = Verdict(lang="ca")
    v.n_candidate_wins, v.n_baseline_wins, v.n_decided = 14, 6, 20
    v.candidate_share = 0.7
    v.ci95 = wilson_interval(14, 20)
    v.n_listeners = 2
    result = gate({"ca": v, "gl": Verdict(lang="gl"), "pl": Verdict(lang="pl")})
    assert result["per_language"]["ca"]["n_listeners"] == 2
    assert result["per_language"]["gl"]["n_listeners"] == 0
    assert result["per_language"]["gl"]["status"] == "no data"


def test_the_response_time_is_kept_and_summarized():
    """The page records how long each answer took. The field is reported,
    not used to reject anything, but a panel that answered in a second per
    pair has to be visible rather than invisible."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(4), seed=14)}
    plist = list(pairs.values())
    responses = [
        _answer([p], listener="L1", seconds=s) for p, s in zip(plist, [2.0, 4.0, 6.0, 8.0])
    ]
    verdict = score(responses, pairs, lang="ca")
    assert verdict.timing["n"] == 4
    assert verdict.timing["median"] == 5.0
    assert verdict.timing["min"] == 2.0
    assert verdict.timing["max"] == 8.0
    assert verdict.timing["n_missing"] == 0


def test_an_untimed_answer_is_counted_as_missing_not_as_zero():
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=15)}
    plist = list(pairs.values())
    responses = [_answer([plist[0]], seconds=3.0), _answer([plist[1]])]
    verdict = score(responses, pairs, lang="ca")
    assert verdict.timing["n"] == 1
    assert verdict.timing["n_missing"] == 1
    assert verdict.timing["median"] == 3.0


def test_the_timing_survives_into_the_verdict_dict():
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=16)}
    plist = list(pairs.values())
    verdict = score([_answer([plist[0]], seconds=1.5)], pairs, lang="ca")
    assert verdict.as_dict()["timing"]["median"] == 1.5


def test_anonymous_bare_files_also_stay_separate(tmp_path: Path):
    """The file-derived id has to cover every shape the loader accepts, not
    just the envelope the page downloads. A bare list of answers or a bare
    answer object is a hand-built file, and two of them are two listeners."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(3), seed=17)}
    plist = list(pairs.values())

    def row(p):
        return {
            "pair_id": p.pair_id,
            "listener_id": "",
            "choice": p.baseline_side,
            "a_hash": p.side_hash("A"),
            "b_hash": p.side_hash("B"),
        }

    for name in ("one", "two"):
        (tmp_path / f"{name}.json").write_text(
            json.dumps([row(p) for p in plist]), encoding="utf-8"
        )
    rows = load_responses([tmp_path / "one.json", tmp_path / "two.json"])
    assert {r["listener_id"] for r in rows} == {"anonymous:one", "anonymous:two"}
    verdict = score(rows, pairs, lang="ca")
    assert verdict.n_listeners == 2
    assert verdict.n_duplicate == 0


def test_the_audio_floor_is_the_length_of_the_two_clips(tmp_path: Path):
    """The floor for one pair is how long its two clips take, so a recorded
    time can be read against the audio it claims to cover."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(3), seed=18)}
    for pair in pairs.values():
        for side in ("A", "B"):
            path = tmp_path / "clips" / f"{pair.pair_id}-{side}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_wav(path, _pcm(1), 24000)
    floors = audio_floor(tmp_path, pairs)
    assert set(floors) == set(pairs)
    for pair in pairs.values():
        # 4800 samples at 24 kHz is 0.2 s per clip, so 0.4 s per pair.
        assert floors[pair.pair_id] == pytest.approx(0.4, rel=1e-6)


def test_an_answer_faster_than_the_audio_is_counted_not_rejected():
    """A ratio below 1.0 means the answer was recorded in less time than the
    audio could take. That is reported. It never removes the answer, because
    a filter on speed changes the panel into the subset that survived it."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=19)}
    plist = list(pairs.values())
    floors = {p.pair_id: 8.0 for p in plist}
    responses = [_answer([plist[0]], seconds=2.0), _answer([plist[1]], seconds=20.0)]
    verdict = score(responses, pairs, lang="ca", audio_floor=floors)
    assert verdict.n_responses == 2
    assert verdict.n_rejected == 0
    assert verdict.relative_timing["n"] == 2
    assert verdict.relative_timing["n_below_audio"] == 1
    assert verdict.relative_timing["min"] == pytest.approx(0.25)
    assert verdict.relative_timing["max"] == pytest.approx(2.5)


def test_the_relative_timing_counts_untimed_answers_as_missing():
    """A listener who used the native players instead of "Play both" has good
    answers and no timing. Missing is not zero."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=20)}
    plist = list(pairs.values())
    floors = {p.pair_id: 8.0 for p in plist}
    responses = [_answer([plist[0]], seconds=16.0), _answer([plist[1]])]
    verdict = score(responses, pairs, lang="ca", audio_floor=floors)
    assert verdict.relative_timing["n"] == 1
    assert verdict.relative_timing["n_untimed"] == 1
    assert verdict.relative_timing["median"] == pytest.approx(2.0)
    assert verdict.relative_timing["status"] == "ok"


def test_a_response_time_with_no_audio_floor_is_not_rated():
    """Without the clip lengths there is nothing to compare against, so the
    ratio is absent rather than invented."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(1), seed=21)}
    plist = list(pairs.values())
    verdict = score([_answer(plist, seconds=5.0)], pairs, lang="ca")
    assert verdict.timing["n"] == 1
    assert verdict.relative_timing["n"] == 0


def test_an_absent_audio_floor_is_distinct_from_an_untimed_panel():
    """The defect the worker found: calling score() without a floor produced
    an empty summary that read exactly like a panel that was never timed.
    A caller who forgot the floor and a listener who never started the clock
    are different situations and the output has to say which one it is."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=22)}
    plist = list(pairs.values())

    # No floor supplied at all, but every answer carries a valid time.
    no_floor = score([_answer([plist[0]], seconds=5.0)], pairs, lang="ca")
    assert no_floor.relative_timing["n"] == 0
    assert no_floor.relative_timing["status"] == "no_audio_floor"

    # A floor supplied, and the panel carried no timings.
    untimed = score(
        [_answer(plist)],
        pairs,
        lang="ca",
        audio_floor={p.pair_id: 8.0 for p in plist},
    )
    assert untimed.relative_timing["n"] == 0
    assert untimed.relative_timing["status"] == "no_timed_answers"

    # The two are not the same reading.
    assert no_floor.relative_timing["status"] != untimed.relative_timing["status"]


def test_a_timed_answer_with_no_floor_is_counted_separately():
    """A floor that covers only some pairs leaves the rest uncounted, and
    they are reported as uncounted rather than folded into the untimed."""
    pairs = {p.pair_id: p for p in build_pairs(_rows(2), seed=23)}
    plist = list(pairs.values())
    floors = {plist[0].pair_id: 8.0}
    responses = [_answer([plist[0]], seconds=16.0), _answer([plist[1]], seconds=16.0)]
    verdict = score(responses, pairs, lang="ca", audio_floor=floors)
    assert verdict.relative_timing["n"] == 1
    assert verdict.relative_timing["n_no_floor"] == 1
    assert verdict.relative_timing["n_untimed"] == 0
    assert verdict.relative_timing["median"] == pytest.approx(2.0)


def test_the_serve_module_collects_only_response_files(tmp_path: Path):
    """The score half reads the answer files the listeners handed back, and
    nothing else. A stray JSON file in an instrument directory must not be
    scored as if it were an answer."""
    from ttseval.listener_serve import collect_responses

    for lang in ("ca", "gl", "pl"):
        d = tmp_path / lang
        d.mkdir(parents=True)
        (d / "pairs.json").write_text("{}", encoding="utf-8")
    (tmp_path / "ca" / "responses").mkdir()
    (tmp_path / "ca" / "responses" / "one.json").write_text("[]", encoding="utf-8")
    (tmp_path / "pl" / "responses").mkdir()
    (tmp_path / "pl" / "responses" / "two.json").write_text("[]", encoding="utf-8")
    found = collect_responses(tmp_path)
    assert {f.name for f in found} == {"one.json", "two.json"}
    # gl has no responses directory, so it contributes nothing and does not
    # raise.
    assert all("gl" not in str(f) for f in found)


def test_the_serve_module_refuses_to_serve_an_incomplete_instrument(tmp_path: Path):
    """A listener who cannot play all 40 clips produces a session with a
    hole in it, and that is cheaper to catch at startup than at scoring."""
    from ttseval.listener_serve import serve

    d = tmp_path / "ca"
    (d / "clips").mkdir(parents=True)
    (d / "page.html").write_text("<html></html>", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        serve("ca", tmp_path, 0)
    assert "40" in str(excinfo.value)
