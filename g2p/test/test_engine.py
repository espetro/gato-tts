"""The engine, dist/g2p.wasm, and the build on small rule files. test_packs.py holds the checks of every pack."""

from itertools import product

import pytest
from conftest import engine, load
from gato_build import check_examples, check_phones, check_sources, pack
from gato_rules import PackError, finish, parse_rules, read_word

SOURCE = {"name": "x", "used_for": "y"}


def built(rules: str, **files):
    return load(pack(parse_rules(rules), **files))


def words(letters: str, length: int) -> list[str]:
    return ["".join(w) for w in product(letters, repeat=length)]


def agree(rules: str, samples: list[str]):
    r, g = parse_rules(rules), built(rules)
    assert [g.ipa(w) for w in samples] == [finish(r, read_word(r, w)) for w in samples]
    return g


def spaced(text: str) -> str:
    return " ".join(text.split())


def test_a_letter_that_only_rules_know_still_tells_words_apart() -> None:
    g = built("[sets]\nV = a i\n[rules]\nc -> {S}\ns -> z / <V>_<V>\nx -> k{S}\n[sounds]\na = a / a\ni = i / i\nb = b\n"
              "k = k\ns = s\nz = z\n{S} = s\n[stress]\nsecond\n")
    assert [g.ipa(w) for w in ["basi", "baci", "bax", "bas"]] == ["bˈazi", "bˈasi", "bˈaks", "bˈas"]


def test_starred_negated_and_double_edged_contexts_mean_the_same_to_both() -> None:
    g = agree("[sets]\nV = a o\n[rules]\na -> o / _<^V><^V>*a\nb -> d / #_#\nd -> 0 / <V>_<V>*#\n"
              "[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nlast\n", words("abdko", 5))
    assert [g.ipa(w) for w in ["akka", "b", "bab", "adaa"]] == ["okkˈa", "d", "bˈab", "oaˈa"]


def test_a_letter_without_a_name_of_its_own_is_an_error_not_an_endless_loop() -> None:
    r = parse_rules("[rules]\nq -> q\n[sounds]\na = a / a\nb = b\n[letters]\nvowels = a\nb = ba\n[stress]\nsecond\n")
    with pytest.raises(PackError, match="no sound for letter ç"):
        read_word(r, "ç")


def test_a_quotation_mark_after_a_comma_does_not_swallow_the_space() -> None:
    g = engine("en")
    assert g.ipa("‘Yes,’ he said.") == "jˈɛs, hi sˈɛd."
    assert g.ipa("the dogs’ tails") == "ðə dˈɑɡz tˈeɪlz"


def test_numbers_are_read_by_the_rules_of_cldr() -> None:
    g = built("[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nnone\n[numbers]\ncardinal = %a\nyear = %y 1100 1999\nordinal o = %o\ngroup = .\npoint , = kob\nminus = mon\nunit % = do\nunit $ = od\nunit d$ = ob\nunit dd = da|dab\n", numbers="%a:\n0: nul;\n1: a;\n2: b;\n3: o;\n10: ka[ >>];\n20: <<ka[ >>];\n100: << dak[ >>];\n1000: << bad[ >>];\n%y:\n0: =%a=;\n1100/100: << dak[ >>];\n%o:\n0: =%a=bo;\n")
    said = { "3": "o", "12": "ka b", "20": "bka", "203": "b dak o", "2.003": "b bad o", "1200": "ka b dak", "1.200": "a bad b dak", "2o": "bbo", "3,12": "o kob a b", "-2": "o b", "20%": "bka do", "$3": "o od", "1.2.3": "a b o", "a3b": "a o b", "03": "o", "d$3": "o ob", "3 d$": "o ob", "3dd": "o dab", "1 dd": "a da", "3 ddo": "o ddo", "dd 3": "dd o", "3dd한": "o dab" }
    for text, expected in said.items():
        assert g.ipa(text) == expected, text


def test_a_rule_from_nothing_puts_a_letter_in_the_same_way_in_both() -> None:
    g = agree("[sets]\nV = a o\n[rules]\n0 -> d / <V>_<V>\n0 -> b / o_#\n0 -> k / #_a\n"
              "[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\n[stress]\nnone\n", words("abdko", 4))
    assert [g.ipa(w) for w in ["ao", "oo", "bab", "aoa"]] == ["kadob", "odob", "bab", "kadoda"]


def test_with_accents_and_none_only_a_written_accent_is_stressed() -> None:
    g = agree("[sounds]\na = a / a\ná = a / a\nb = b\n[stress]\naccent á\nnone\n", words("aáb", 5))
    assert [g.ipa(w) for w in ["ba", "bá", "baba", "bába"]] == ["ba", "bˈa", "baba", "bˈaba"]


def test_a_quotation_mark_among_the_signs_belongs_to_a_word_only_between_letters() -> None:
    g = built('[text]\nsigns = "\n[rules]\n" -> d\n[sounds]\na = a / a\nb = b\nd = d\n[stress]\nnone\n')
    assert g.ipa('ab"a') == "abda"
    assert spaced(g.ipa('"ab" a')) == "ab a"


def test_groups_of_two_digits_are_read_the_indian_way() -> None:
    g = built("[sounds]\na = a / a\no = o / o\nb = b\nd = d\nk = k\nn = n\nu = u / u\nl = l\n[stress]\nnone\n[numbers]\ncardinal = %a\ngroup = ,\n", numbers="%a:\n0: nul;\n1: a;\n2: b;\n3: o;\n10: ka[ >>];\n20: <<ka[ >>];\n100: << dak[ >>];\n1000: << bad[ >>];\n100000: << kob[ >>];\n")
    for text, expected in {"1,02,003": "a kob b bad o", "12,01,000": "ka b kob a bad", "2,003": "b bad o", "1,2": "a b",
                           "1,20,3": "a bka o"}.items():
        assert spaced(g.ipa(text)) == expected, text


def test_a_run_of_letters_is_split_into_the_cheapest_words() -> None:
    g = built("[sounds]\na = a / a\nb = b\nd = d\n[stress]\nnone\n[split]\nother = 9\n",
              lexicon="ab\t2\nba\t2\naba\t5\nd\t1\tda\n")
    assert g.ipa("abbad aba b") == "ab ba da aba b"


def test_the_catalan_reference_writes_v_in_vos_and_the_pack_has_no_such_sound() -> None:
    assert engine("ca").ipa("fer-vos") == "fˈeɾbus"


def test_a_source_needs_a_licence_from_the_allowed_list() -> None:
    check_sources({"sources": [{**SOURCE, "license": "CC0-1.0"}]})
    for meta, why in [({}, r"no \[\[sources\]\]"), ({"sources": [SOURCE]}, "no license")]:
        with pytest.raises(PackError, match=why):
            check_sources(meta)
    for licence in ["GPL-3.0-or-later", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "unknown"]:
        with pytest.raises(PackError, match="not on the allowed list"):
            check_sources({"sources": [{**SOURCE, "license": licence}]})


def test_a_wrong_example_and_an_undeclared_phone_are_refused() -> None:
    base = "[sounds]\na = a / a\nb = b\n[stress]\nlast\n"
    with pytest.raises(PackError, match="should be bˈo, is bˈa"):
        check_examples(parse_rules(base + "[tests]\nba bˈo\n"))
    with pytest.raises(PackError, match="missing from pack.toml: b"):
        check_phones(parse_rules(base), {"phones": "a ˈ"})


def test_a_broken_pack_is_refused_with_a_reason() -> None:
    def headed(head: str) -> bytes:
        return len(head.encode()).to_bytes(4, "little") + head.encode()

    for data, why in [(bytes([9, 0, 0, 0]), "pack too short"), (headed('{"text": '), "at byte 9"),
                      (headed("[" * 100_000), "."), (headed('{"text": {"letters": ["ab"]}}'), "letters.*one letter")]:
        with pytest.raises(ValueError, match="pack refused: .*" + why):
            load(data)
