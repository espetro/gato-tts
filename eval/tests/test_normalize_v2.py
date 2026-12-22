"""Normalization v2 coverage.

The cases below are the exact reference/hypothesis mismatches observed in
the first piper baseline run (eval/runs/20261222T095947Z-piper-7ea1e7fd):
ASR spoken forms that v1 scored as word errors. v2 must collapse them to
zero, while genuine recognition errors must keep scoring > 0.
"""

import pytest

from ttseval.score import KNOWN_NORMALIZATION_VERSIONS, error_rate, normalize


def test_v1_is_frozen():
    # v1 behavior is the historical baseline; it must not drift.
    assert normalize("Wait... you're serious?", "en", version="v1") == "wait you're serious"
    assert normalize("$1,099.99", "en", version="v1") == "1 099 99"


def test_v2_keeps_v1_base_cases():
    assert normalize("Wait... you're serious?", "en", version="v2") == "wait you're serious"
    assert error_rate("Hello world.", "hello world", "en", version="v2") == 0.0


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        normalize("hello", "en", version="v99")
    assert "v1" in KNOWN_NORMALIZATION_VERSIONS and "v2" in KNOWN_NORMALIZATION_VERSIONS


# --- the observed failure strings -------------------------------------


def test_ordinals_spoken_vs_written():
    ref = "He finished 1st, she came 2nd, and they tied for 3rd and 4th place."
    hyp = "He finished first, she came second, and they tied for third and fourth place."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_currency_comma_and_symbol_forms():
    ref = "The invoice is $1,099.99, payable in euros at 1,023.40 or in yen."
    hyp = "The invoice is $1099.99, payable in euros at 1023.40 or in yen."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_currency_fully_spoken():
    ref = "The total is $2.07."
    hyp = "The total is two dollars and seven cents."
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_dates_ampm_and_ordinal_suffix():
    ref = "The meeting is on March 3rd, 2027 at 9:45 AM."
    hyp = "The meeting is on March 3, 2027 at 9.45 a.m."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_date_slash_spoken_as_word():
    ref = "She was born on 12/25/1999 and moved here on January 1st, 2020."
    hyp = "She was born on 12 slash 25 slash 1999 and moved here on January 1, 2020."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_url_path_slashes():
    ref = "Download it from https://example.com/files/report-2026.pdf before Friday."
    hyp = "Download it from https://example.com slash files slash report-2026.pdf before Friday."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_email_punctuation_only_difference():
    ref = "Write to dr.martinez-lopez@research-institute.org for the dataset."
    hyp = "Write to dr martinez lopez research institute org for the dataset."
    assert error_rate(ref, hyp, "en", version="v1") == 0.0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_spelled_out_cardinals_with_separators():
    ref = "The population grew from 2,403,118 to 2,511,006 in one decade."
    hyp = (
        "The population grew from two million four hundred three thousand "
        "one hundred eighteen to two million five hundred eleven thousand six "
        "in one decade."
    )
    assert error_rate(ref, hyp, "en", version="v1") > 1.0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


def test_spelled_out_decimal():
    ref = "Pi is approximately 3.14159, not 3.15149."
    hyp = "Pi is approximately three point one four one five nine, not three point one five one four nine."
    assert error_rate(ref, hyp, "en", version="v1") > 0
    assert error_rate(ref, hyp, "en", version="v2") == 0.0


# --- what v2 must NOT fix ----------------------------------------------


def test_genuine_asr_errors_still_score():
    # observed hyp: "Sir Sir Ronan and Chewattalajoo offer visited Nui and
    # Spakery in Albuquerque." -- wrong words, not a normalization artifact.
    ref = "Saoirse Ronan and Chiwetel Ejiofor visited Nguyen's bakery in Albuquerque."
    hyp = "Sir Sir Ronan and Chewattalajoo offer visited Nui and Spakery in Albuquerque."
    assert error_rate(ref, hyp, "en", version="v2") == pytest.approx(0.7)


def test_phone_digit_substitution_still_scores():
    # observed hyp garbled "(415) 555-0132" as "1-400-155-0132": real error.
    ref = "Call +1 (415) 555-0132 or extension 4407 during office hours."
    hyp = "Call plus 1 400 155 0132 or extension 4407 during office hours."
    v2 = error_rate(ref, hyp, "en", version="v2")
    assert 0.0 < v2 <= error_rate(ref, hyp, "en", version="v1")


def test_non_english_uses_v1_pipeline():
    # v2's spoken-form passes are English-only; other languages get v1.
    assert normalize("Héllo, wörld!", "es", version="v2") == normalize(
        "Héllo, wörld!", "es", version="v1"
    )
