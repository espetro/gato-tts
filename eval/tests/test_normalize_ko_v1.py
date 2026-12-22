"""Exact-string pins for the Korean v1 normalizer.

Every rule must pin exact output strings (the v3 lesson: property-only tests
pass on broken implementations). Cases derive from eval/ttseval/suites/hardtext-ko.jsonl.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttseval.ko_normalize_v1 import normalize


def test_comma_thousands_single_group():
    assert normalize("총 주문량은 1,247개이고") == "총 주문량은 1247 개이고"


def test_comma_thousands_multi_group():
    assert (
        normalize("2,403,118명에서 2,511,006명으로")
        == "2403118 명에서 2511006 명으로"
    )


def test_dot_decimal_preserved():
    assert normalize("단가는 38.5입니다.") == "단가는 38.5 입니다"


def test_large_currency_amount():
    assert normalize("청구 금액은 1,099,990원이며") == "청구 금액은 1099990 원이며"


def test_hyphenated_phone_digits_join():
    assert (
        normalize("02-555-0132 또는 내선 4407번으로")
        == "025550132 또는 내선 4407 번으로"
    )


def test_dates_times_pass_through():
    assert (
        normalize("회의는 2027년 3월 3일 오전 9시 45분에 있습니다.")
        == "회의는 2027 년 3 월 3 일 오전 9 시 45 분에 있습니다"
    )


def test_won_symbol_becomes_word_after_digits():
    # currency word follows the digits it binds; trailing counters like 만 keep their place
    assert normalize("₩5,000만") == "5000 원 만"
    assert normalize("₩5,000") == "5000 원"


def test_hangul_number_words_untouched():
    # spoken-number grammar is out of scope for v1: hangul words pass through
    assert normalize("천이백사십칠 개") == "천이백사십칠 개"
