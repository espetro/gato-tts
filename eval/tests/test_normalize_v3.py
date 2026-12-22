"""Normalization v3 tests.

Exact normalized strings, not just error-rate comparisons. Every concrete
case from the independent audit (/tmp/eval-audit-report.md) is covered, plus
the regression cases from the failed v3 attempt (internal marker tokens
leaking into output, nonsense numbers for spoken phone digits).

v3 is judged against listener semantics, not against v2 output.
"""

import json
import re
from pathlib import Path

import pytest

from ttseval.score import KNOWN_NORMALIZATION_VERSIONS, error_rate, normalize


def n3(text: str) -> str:
    return normalize(text, "en", version="v3")


def e3(ref: str, hyp: str) -> float:
    return error_rate(ref, hyp, "en", version="v3")


def test_registry():
    assert KNOWN_NORMALIZATION_VERSIONS == ("v1", "v2", "v3", "v4", "v5")
    assert normalize("Hello, World", "ko", version="v3") == normalize("Hello, World", "ko", version="v1")


def test_v1_v2_frozen_on_audit_strings():
    assert normalize("$1,099.99", "en", version="v1") == "1 099 99"
    assert normalize("two dollars and seven cents", "en", version="v2") == "2 07"
    assert normalize("third", "en", version="v2") == normalize("three", "en", version="v2")


# ---- audit B / task case 1: currency ----

def test_dollar_amount_symbol_equals_spoken_with_cents():
    assert n3("The total is $2.07.") == "the total is 2.07 dollars"
    assert n3("The total is two dollars and seven cents.") == "the total is 2.07 dollars"
    assert n3("The total is $2.07.") == n3("The total is two dollars and seven cents.")


def test_currency_units_stay_distinct():
    forms = [n3(x) for x in ("$5", "5 euros", "€5", "five pounds", "£5", "five", "five dollars")]
    assert forms == ["5 dollars", "5 euros", "5 euros", "5 pounds", "5 pounds", "5", "5 dollars"]
    assert e3("It costs $5.", "It costs five euros.") > 0
    assert e3("It costs $5.", "It costs five.") > 0
    assert e3("It costs $5.", "It costs five dollars.") == 0


def test_currency_thousands_and_decimals():
    assert n3("The invoice is $1,099.99, payable in euros at 1,023.40 or in yen.") == (
        "the invoice is 1099.99 dollars payable in euros at 1023.4 or in yen"
    )
    assert e3("$1,099.99", "$1099.99") == 0


def test_cents_only_amounts():
    assert n3("$0.07") == n3("seven cents") == "7 cents"


def test_million_consistent():
    assert n3("$5 million") == n3("five million dollars") == "5000000 dollars"
    assert n3("5 million") == n3("five million") == "5000000"


# ---- audit A / task case 2: ordinals vs cardinals ----

def test_ordinal_class_preserved():
    assert n3("March 3rd") == n3("march third") == "march 3rd"
    assert n3("march three") == "march 3"
    assert n3("march three") != n3("march third")
    assert e3("March 3rd", "March three") > 0
    assert e3("He finished 1st.", "He finished one.") > 0


def test_stored_ordinals_row():
    ref = "He finished 1st, she came 2nd, and they tied for 3rd and 4th place."
    hyp = "He finished first, she came second, and they tied for third and fourth place."
    assert n3(ref) == "he finished 1st she came 2nd and they tied for 3rd and 4th place"
    assert e3(ref, hyp) == 0.0


def test_compound_ordinals():
    assert n3("twenty-first") == n3("21st") == "21st"
    assert n3("one hundredth") == n3("100th") == "100th"
    assert n3("eleventh") == n3("11th") == "11th"


def test_stored_dates_row():
    ref = "The meeting is on March 3rd, 2027 at 9:45 AM."
    assert n3(ref) == "the meeting is on march 3rd 2027 at 9 45 am"
    assert e3(ref, "The meeting is on March 3, 2027 at 9.45 a.m.") > 0  # ordinal dropped
    assert e3(ref, "The meeting is on March 3rd, 2027 at 9.45 a.m.") == 0
    assert e3(ref, "The meeting is on march third twenty twenty seven at nine forty five a.m.") == 0
    assert e3(ref, "The meeting is on march third two thousand twenty seven at nine forty five am") == 0


def test_years():
    assert n3("nineteen ninety nine") == n3("1999") == "1999"
    assert n3("nineteen oh five") == "1905"
    assert n3("twenty twenty six") == n3("two thousand twenty six") == "2026"


# ---- audit C: number forms ----

def test_number_forms_not_merged():
    assert n3("1,247") == n3("one thousand two hundred forty seven") == "1247"
    assert n3("twelve forty seven") == "12 47"
    assert n3("twelve forty seven") != n3("1,247")
    assert n3("1 2 3") == n3("one two three") == "1 2 3"


def test_stored_numbers_rows():
    assert n3("The order total is 1,247 items at 38.5 units each.") == (
        "the order total is 1247 items at 38.5 units each"
    )
    assert n3("Pi is approximately 3.14159, not 3.15149.") == "pi is approximately 3.14159 not 3.15149"
    assert n3("two million four hundred three thousand one hundred eighteen") == "2403118"
    assert n3("The population grew from 2,403,118 to 2,511,006 in one decade.") == (
        "the population grew from 2403118 to 2511006 in 1 decade"
    )
    assert n3("three point one four") == "3.14"


def test_longform_hyphenated_numbers():
    assert n3("twenty-five") == n3("twenty five") == n3("25") == "25"
    ref = "bake at three hundred fifty degrees for twenty-five minutes"
    assert e3(ref, "bake at 350 degrees for 25 minutes") == 0
    assert n3("one hundred and five") == "105"
    assert n3("nine o'clock, seventeen witnesses") == "9 o'clock 17 witnesses"


# ---- slash and URLs ----

def test_slash_kept_not_deleted():
    assert n3("12/25/1999") == n3("twelve slash twenty five slash nineteen ninety nine") == "12 slash 25 slash 1999"
    assert e3("She was born on 12/25/1999.", "She was born on 12 25 1999.") > 0


def test_url_and_email():
    ref = "Download it from https://example.com/files/report-2026.pdf before Friday."
    assert n3(ref) == "download it from https slash slash example dot com slash files slash report 2026 dot pdf before friday"
    assert e3(ref, "Download it from https colon slash slash example dot com slash files slash report 2026 dot pdf before friday") == 0
    assert e3(ref, "Download it from https example com files report 2026 pdf before friday") > 0
    assert n3("dr.martinez-lopez@research-institute.org") == "dr dot martinez lopez at research institute dot org"


# ---- phones: digit-run policy ----

PHONE_REF = "Call +1 (415) 555-0132 or extension 4407 during office hours."
PHONE_NORM = "call plus 14155550132 or extension 4407 during office hours"


def test_phone_policy_exact():
    assert n3(PHONE_REF) == PHONE_NORM
    spoken = "Call plus one four one five five five five zero one three two or extension four four oh seven during office hours."
    assert n3(spoken) == PHONE_NORM
    assert e3(PHONE_REF, spoken) == 0.0
    assert e3(PHONE_REF, "Call +1 415 555 0132 or extension 4407 during office hours.") == 0.0
    assert e3(PHONE_REF, "Call plus 1 415-555-0132 or extension 4407 during office hours.") == 0.0
    assert e3(PHONE_REF, "Call 14155550132 or extension 4407 during office hours.") == pytest.approx(1 / 9)  # plus dropped


def test_phone_stored_errors_still_count():
    # piper: 415 -> 400, 555 -> 155; plus read correctly
    hyp = "Call plus 1 400 155 0132 or extension 4407 during office hours."
    assert n3(hyp) == "call plus 14001550132 or extension 4407 during office hours"
    assert e3(PHONE_REF, hyp) == pytest.approx(1 / 9)
    # kitten: digits spoken singly, extension misread as 4000 407
    hyp2 = "Call plus one four one five five five five zero one three two or extension four thousand four hundred seven during office hours."
    assert e3(PHONE_REF, hyp2) == 0.0  # 4407 read as a grouped number is the same quantity
    hyp3 = "Call plus one four one five five five five zero one three two or extension 4000 407 during office hours."
    assert e3(PHONE_REF, hyp3) == pytest.approx(2 / 9)


def test_digit_run_threshold():
    assert n3("one four one five") == "1415"
    assert n3("one two three") == "1 2 3"  # runs under 4 digits stay separate
    assert n3("call oh") == "call oh"  # oh without an adjacent digit is a word


def test_plus_before_digit():
    assert n3("+1") == "plus 1"
    assert n3("plus one") == "plus 1"


# ---- misc audit items ----

def test_percent_and_times():
    assert n3("5%") == n3("five percent") == n3("five per cent") == "5 percent"
    assert n3("9.45 a.m.") == n3("9:45 AM") == "9 45 am"
    assert n3("9:05 PM") == n3("nine oh five pm") == "9 0 5 pm"


def test_real_errors_still_score():
    ref = "Saoirse Ronan and Chiwetel Ejiofor visited Nguyen's bakery in Albuquerque."
    assert e3(ref, "Sir Sir Ronan and Chewattalajoo offer visited Nui and Spakery in Albuquerque.") > 0.5
    assert e3("Hello world.", "hello world") == 0.0
    assert n3("Wait... you're serious? 'perhaps'") == "wait you're serious perhaps"


# ---- no internal marker may reach output ----

DIVERSE = [
    PHONE_REF,
    "Call plus one four one five five five five zero one three two or extension four four oh seven.",
    "The total is $2.07.", "two dollars and seven cents", "€5 or £6 or $7 million",
    "March 3rd, 2027 at 9:45 AM", "march third twenty twenty seven", "1st 2nd 3rd 4th 21st 100th",
    "twelve forty seven and 1,247", "https://example.com/files/report-2026.pdf",
    "dr.martinez-lopez@research-institute.org", "12/25/1999", "twenty-five percent of 38.5",
    "zero oh one", "three hundred fifty degrees", "He said: 'no, no, no!'",
    "card ord mult curr", "one hundred and one dollars and ninety nine cents",
    "Dr. Smith met Prof. Lee on St. Louis Ave. at approximately 5 p.m.", "",
]
_ALLOWED = re.compile(r"^(?:(?:[^\W\d_]|\')+|\d+(?:[.,]\d+)*(?:st|nd|rd|th)?)$")


def test_no_internal_marker_in_output():
    assert len(DIVERSE) >= 20
    for text in DIVERSE:
        out = n3(text)
        assert out == out.lower(), (text, out)
        for tok in out.split():
            assert _ALLOWED.match(tok), (text, out, tok)
    # a literal word "card" in the input is a plain word, nothing else
    assert n3("card ord") == "card ord"


def test_no_marker_over_all_stored_manifests():
    root = Path(__file__).resolve().parents[1] / "runs"
    seen = 0
    for mf in root.glob("*/manifest.jsonl"):
        for line in mf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            texts = [m["reference"]] + [t["hypothesis"] for t in m["transcriptions"]]
            for t in texts:
                for tok in n3(t).split():
                    assert _ALLOWED.match(tok), (t, tok)
                seen += 1
    assert seen == 0 or seen > 20


def test_asr_grouped_digits_merge_when_phone_length():
    # phonon's ASR wrote the phone number as "1 4 1 15 555 0132"
    assert n3("plus 1 4 1 15 555 0132") == "plus 141155550132"
    # short adjacent numbers (misread extension) must not merge
    assert n3("extension 4000 407") == "extension 4000 407"
