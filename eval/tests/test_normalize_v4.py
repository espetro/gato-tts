"""Normalization v4 tests: exact strings, not property checks.

Part 1 pins every defect case from docs/research/2026-12-22-asr-divergence-analysis.md
Part 4 with its exact v4 output next to the v3 output it replaces. Part 2 pins the
million-drop constraint from the pocket adjudication: v4 canonicalizes FORMAT only,
so a dropped scale word is a content error and stays one. Part 3 proves v3 behavior
that was correct is unchanged.
"""

import pytest

from ttseval.score import KNOWN_NORMALIZATION_VERSIONS, NORMALIZATION_VERSION, error_rate, normalize


def n4(text: str) -> str:
    return normalize(text, "en", version="v4")


def n3(text: str) -> str:
    return normalize(text, "en", version="v3")


def e4(ref: str, hyp: str) -> float:
    return error_rate(ref, hyp, "en", version="v4")


POP_REF = "The population grew from 2,403,118 to 2,511,006 in one decade."


def test_registry_and_default():
    assert KNOWN_NORMALIZATION_VERSIONS == ("v1", "v2", "v3", "v4", "v5")
    assert NORMALIZATION_VERSION == "v5"  # v5 flipped to default 2026-12-22
    assert normalize("Hello, World", "ko", version="v4") == normalize("Hello, World", "ko", version="v1")


# ---- G1 digit runs --------------------------------------------------------

G1 = [
    ("one four fifteen five five five zero one three two", "1 4 15 5550132", "14155550132"),
    ("one four one fifteen five five five zero one three two", "1 4 1 15 5550132", "141155550132"),
    ("twenty four thirty one fifty two ninety", "24 31 52 90", "24315290"),
]


@pytest.mark.parametrize("text,v3,v4", G1)
def test_g1_digit_runs(text, v3, v4):
    assert n3(text) == v3
    assert n4(text) == v4


def test_g1_phone_reference_matches_spoken_groupings():
    ref = "Call +1 (415) 555-0132 or extension 4407 during office hours."
    assert n4(ref) == "call plus 14155550132 or extension 4407 during office hours"
    hyp = "Call plus one four one five five five five zero one three two or extension four thousand four hundred seven during office hours."
    assert n4(hyp) == n4(ref)
    assert e4(ref, "Call plus one four one fifteen five five five zero one three two or extension four thousand four hundred seven during office hours.") == pytest.approx(1 / 9)
    assert e4(ref, "Call plus one four fifteen five five five zero one three two or extension four thousand four hundred seven during office hours.") == 0.0


def test_g1_does_not_join_quantities():
    assert n4("twelve forty seven") == "12 47"
    assert n4("one two three") == "1 2 3"
    assert n4("two thousand five eleven thousand six") == "2005 11006"


def test_g1_dash_is_still_an_audible_error():
    # a TTS that reads the hyphen of 555-0132 aloud is a content error
    assert n4("one four hundred fifteen five fifty five dash zero one three two") != n4("1 (415) 555-0132")


# ---- G2 spoken decimals ---------------------------------------------------

G2 = [
    ("one thousand twenty-three point forty", "1023 point 40", "1023.4"),
    ("one thousand twenty three point four zero", "1023.4", "1023.4"),
    ("three point one thousand four hundred fifty nine", "3.1 thousand 459", "3.1459"),
    ("three point one forty nine", "3.1 49", "3.149"),
    ("three point one four one five nine", "3.14159", "3.14159"),
    ("three point fifteen", "3 point 15", "3.15"),
]


@pytest.mark.parametrize("text,v3,v4", G2)
def test_g2_decimals(text, v3, v4):
    assert n3(text) == v3
    assert n4(text) == v4


def test_g2_reference_forms_agree():
    assert n4("1,023.40") == "1023.4"
    assert n4("one thousand twenty-three point forty") == n4("1,023.40")
    assert n4("3.14159") != n4("three point one thousand four hundred fifty nine")


# ---- G3 is rejected: the million-drop stays an error ----------------------

def test_g3_missing_million_never_canonicalizes():
    hyp = "two thousand four hundred three thousand one hundred eighteen"
    assert n3(hyp) == "2403 thousand 118"
    assert n4(hyp) == "2403 thousand 118"
    assert n4(hyp) != "2403118"
    hyp_s = "The population grew from two thousand four hundred three thousand one hundred eighteen to two thousand five eleven thousand six in one decade."
    assert n4(hyp_s) == "the population grew from 2403 thousand 118 to 2005 11006 in 1 decade"
    assert n4(POP_REF) == "the population grew from 2403118 to 2511006 in 1 decade"
    assert e4(POP_REF, hyp_s) == pytest.approx(5 / 10)


def test_million_present_does_canonicalize():
    assert n4("two million four hundred three thousand one hundred eighteen") == "2403118"
    hyp = "The population grew from two million four hundred three thousand one hundred eighteen to two million five hundred eleven thousand six in one decade."
    assert n4(hyp) == "the population grew from 2403118 to 2511006 in 1 decade"
    assert n4(hyp) == n4(POP_REF)
    assert e4(POP_REF, hyp) == 0.0


def test_dropped_group_words_never_repair():
    assert n4("two thousand four hundred three one hundred eighteen") == "2403 118"
    assert n4("2 403118") == "2 403118"
    assert n4("2 million 403,118") == "2403118"
    assert e4("2,403,118", "2 403118") > 0.0
    assert e4("2,403,118", "2 403,118") > 0.0


# ---- G4 abbreviations -----------------------------------------------------

def test_g4_abbreviations_fold():
    assert n4("Dr. Smith met Prof. Lee on St. Louis Ave.") == "doctor smith met professor lee on saint louis avenue"
    assert n4("Doctor Smith met Professor Lee on Saint Louis Avenue") == n4("Dr. Smith met Prof. Lee on St. Louis Ave.")
    assert n3("Dr. Smith") == "dr smith"
    assert n4("Dr. Smith") == "doctor smith"


def test_g4_does_not_fold_unrelated_words():
    assert n4("no number") == "no number"
    assert n4("mr smith") == "mr smith"
    assert n4("main street") == "main street"


# ---- G5 scaled number followed by a digit group ---------------------------

G5 = [
    ("2 million 403,118", "2000000403118", "2403118"),
    ("2 million 403 thousand 118", "2000000403000118", "2403118"),
    ("2 million four hundred and three thousand one hundred eighteen", "2000000 403118", "2403118"),
]


@pytest.mark.parametrize("text,v3,v4", G5)
def test_g5_scaled_numbers(text, v3, v4):
    assert n3(text) == v3
    assert n4(text) == v4


def test_g5_needs_the_scale_word_and_a_group():
    assert n4("$5 million and 3") == "5000000 dollars and 3"
    assert n4("5 million 3") == "5000000 3"
    assert n4("2 thousand 5") == "2000 5"


# ---- regression: v3 behavior that was correct is preserved ----------------

PRESERVED = [
    ("$2.07", "2.07 dollars"),
    ("two dollars and seven cents", "2.07 dollars"),
    ("$0.07", "7 cents"),
    ("€5", "5 euros"),
    ("$5 million", "5000000 dollars"),
    ("five million dollars", "5000000 dollars"),
    ("third", "3rd"),
    ("3rd", "3rd"),
    ("1,247", "1247"),
    ("one thousand two hundred forty seven", "1247"),
    ("nineteen ninety nine", "1999"),
    ("twenty twenty six", "2026"),
    ("two thousand twenty six", "2026"),
    ("twenty-five", "25"),
    ("https://a.com/b", "https slash slash a dot com slash b"),
    ("https colon slash slash a dot com", "https slash slash a dot com"),
    ("a@b.com", "a at b dot com"),
    ("9:45 AM", "9 45 am"),
    ("9.45 a.m.", "9 45 am"),
    ("50%", "50 percent"),
    ("+1 (415) 555-0132", "plus 14155550132"),
    ("four four oh seven", "4407"),
    ("1 4 1 15 555 0132", "141155550132"),
    ("three point one four", "3.14"),
    ("1,023.40", "1023.4"),
    ("one two three", "1 2 3"),
    ("twelve forty seven", "12 47"),
    ("Hello, World!", "hello world"),
]


@pytest.mark.parametrize("text,expected", PRESERVED)
def test_v3_correct_behavior_preserved(text, expected):
    assert n3(text) == expected
    assert n4(text) == expected


def test_v3_frozen_outputs_still_available():
    assert n3("Dr. Smith met Prof. Lee") == "dr smith met prof lee"
    assert n3("2 million 403,118") == "2000000403118"


def test_no_internal_marker_in_output():
    for t in ["one four fifteen five five five zero one three two", "2 million 403,118", "point forty", "three point one forty nine",
              "dr st ave prof", "the 3rd of May, two million", "five point"]:
        out = n4(t)
        assert out == out.lower() and "card" not in out.split() and "_" not in out
