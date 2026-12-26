"""Polish converter: expected forms follow standard dictionary pronunciation."""
import pytest

from training.ipa_pl import PHONEMES, PUNCTUATION, polish_to_ipa


@pytest.mark.parametrize("text,ipa", [
    ("dzień dobry", "ʥˈɛɲ dˈɔbrɨ"),
    ("przyjaciel", "pʂɨjˈaʨɛl"),
    ("szczęście", "ʂꭧˈɛw̃ɕʨɛ"),
    ("chleb", "xlˈɛp"),
    ("kwiat", "kfjˈat"),
    ("prośba", "prˈɔʑba"),
    ("wszystko", "fʂˈɨstkɔ"),
    ("ząb", "zˈɔmp"),
    ("ręka", "rˈɛŋka"),
    ("pięć", "pjˈɛɲʨ"),
    ("zaczął", "zˈaꭧɔw"),
    ("są", "sˈɔw̃"),
    ("w domu", "vdˈɔmu"),
    ("w Polsce", "fpˈɔlsʦɛ"),
    ("z tobą", "stˈɔbɔw̃"),
    ("fizyka", "fˈizɨka"),
    ("języka", "jɛw̃zˈɨka"),
    ("pracownika", "praʦɔvɲˈika"),
    ("technika", "tˈɛxɲika"),
    ("zrobiliśmy", "zrɔbˈiliɕmɨ"),
    ("rzeka", "ʒˈɛka"),
    ("auto", "ˈawtɔ"),
    ("nauka", "naˈuka"),
    ("jabłko", "jˈapwkɔ"),
    ("żaba , i sam .", "ʒˈaba, i sˈam."),
])
def test_words(text, ipa):
    assert polish_to_ipa(text) == ipa


def test_only_known_symbols():
    out = polish_to_ipa("„Czy to już?” – zapytał Šimon… Québec, wyjście x, 3 km; źdźbło, dżem, Tarzan marznie!")
    assert set(out) <= set("".join(PHONEMES)) | set(PUNCTUATION) | set("0123456789")
