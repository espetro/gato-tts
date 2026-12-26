"""Basque converter: expected forms follow Euskaltzaindia's standard pronunciation."""
import pytest

from training.ipa_eu import PHONEMES, PUNCTUATION, basque_to_ipa


@pytest.mark.parametrize("text,ipa", [
    ("etxea", "eʧˈea"),
    ("zazpi", "sˈaspi"),
    ("sagarra", "ʂaɡˈara"),
    ("atzo", "ˈaʦo"),
    ("hats", "ˈaꭧ"),
    ("xagu", "ʃˈaɡu"),
    ("baina", "bˈaɲa"),
    ("mutila", "mutˈiʎa"),
    ("ilargi", "iʎˈaɾɡi"),
    ("andereño", "andˈeɾeɲo"),
    ("gaur", "ɡˈawɾ"),
    ("euskara", "ewʂkˈaɾa"),
    ("jaun", "ʝˈawn"),
    ("onddo", "ˈonɟo"),
    ("hiriak", "iɾˈiak"),
    ("ez da etorri", "esta etˈori"),
    ("ez zen", "eʦˈen"),
    ("ez naiz", "enˈajs"),
    ("ez, da", "es, da"),
    ("hamaika gara", "amˈajka ɡˈaɾa"),
    ("txiki-ertainak", "ʧˈikieɾtˈaɲak"),
    ("Kaixo , lagun .", "kˈajʃo, lˈaɡun."),
])
def test_words(text, ipa):
    assert basque_to_ipa(text) == ipa


def test_only_known_symbols():
    out = basque_to_ipa("Zer moduz, Josu? «Ondo» esan zuen Iñakik… Québec, Schwarz, x, 3 km, llabur ttipia")
    assert set(out) <= set(PHONEMES) | set(PUNCTUATION) | set("0123456789")
