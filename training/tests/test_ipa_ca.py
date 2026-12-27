import pytest

from training.ipa_ca import PHONEMES, PUNCTUATION, catalan_to_ipa, word_to_ipa


@pytest.mark.parametrize("word, ipa", [
    ("casa", "kˈazə"), ("caixa", "kˈaʃə"), ("roig", "rˈɔʧ"), ("mig", "mˈiʧ"),
    ("platja", "plˈaʤə"), ("cotxe", "kˈoʧə"), ("setmana", "sətmˈanə"),
    ("vent", "bˈen"), ("molts", "mˈɔls"), ("temps", "tˈems"), ("banc", "bˈaŋ"),
    ("carrer", "kərˈe"), ("senyor", "səɲˈo"), ("amor", "əmˈoɾ"), ("anar", "ənˈa"),
    ("verd", "bˈɛɾt"), ("maria", "məɾˈiə"), ("gràcies", "ɡɾˈasiəs"),
    ("dinou", "dinˈɔw"), ("heroi", "əɾˈɔj"), ("aigua", "ˈajɡwə"), ("qüestió", "kwəstiˈo"),
    ("exemple", "əɡzˈemplə"), ("col·legi", "kulˈɛʒi"), ("cançó", "kənsˈo"),
    ("teatre", "teˈatɾə"), ("ràpidament", "rˈapidəmˈen"), ("turisme", "tuɾˈizmə"),
])
def test_words(word, ipa):
    assert word_to_ipa(word) == ipa


def test_clitics_join_and_keep_the_infinitive_r():
    assert catalan_to_ipa("L'home va anar-se'n.") == "lˈɔmə bˈa ənˈaɾsən."


def test_linking_voices_a_final_s_only_inside_a_phrase():
    assert catalan_to_ipa("els amics, els dies") == "əlz əmˈiks, əlz dˈiəs"


def test_only_known_symbols_come_out():
    text = "Ĺ’àvia “Çà” diu: 3 l.l, col.legi — GRÀCIES! ŀl 東 www km x"
    assert set(catalan_to_ipa(text)) <= {*PUNCTUATION, *"0123456789", *PHONEMES}
