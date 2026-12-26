import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ops/pico"))
B = pytest.importorskip("book_cut")


def test_phrases_split_after_punctuation_and_mark_sentence_ends():
    got = B.phrases("Έλα εδώ, παιδί\nμου. Πού πας;\n\n — Μακριά έλεγε· μακριά\n\n- Ναι - είπε η κυρα-Μαρία.")
    assert got == [("Έλα εδώ,", False), ("παιδί μου.", True), ("Πού πας;", True), ("Μακριά έλεγε·", True), ("μακριά", True),
                   ("Ναι", False), ("είπε η κυρα-Μαρία.", True)]


@pytest.mark.parametrize("half", [60, 2000])
def test_search_finds_the_text_inside_a_longer_recording(half):
    rng = np.random.default_rng(0)
    t = rng.normal(0, 3, (400, 96))
    dur = rng.integers(1, 9, 400)
    a = np.concatenate([rng.normal(0, 3, (150, 96)), np.repeat(t, dur, 0), rng.normal(0, 3, (90, 96))])
    a = a + rng.normal(0, 1, a.shape)
    d = ((a[:, None] - t[None]) ** 2).sum(2) / 24
    start, stop = B.search(a, t, np.quantile(-d, 0.9, axis=1), half=half)
    # the first token is silence and may begin early; every other boundary must be exact
    assert start[1:].tolist() == (150 + np.cumsum(dur) - dur)[1:].tolist() and stop == 150 + dur.sum()
    assert 140 <= start[0] <= 150
