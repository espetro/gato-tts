"""Galician converter: expected forms follow the standard pronunciation (RAG norms)."""
import pytest

from training.ipa_gl import PHONEMES, PUNCTUATION, galician_to_ipa


@pytest.mark.parametrize("text,ipa", [
    ("unha muller", "ˈuŋa muʝˈeɾ"),
    ("o xoves", "o ʃˈɔbes"),
    ("animais", "animˈajs"),
    ("cantei", "kantˈej"),
    ("partiu", "paɾtˈiw"),
    ("historia", "istˈɔɾja"),
    ("lingüística", "liŋɡwˈistika"),
    ("guerra", "ɡˈɛra"),
    ("queixo", "kˈejʃo"),
    ("exemplo", "eʃˈemplo"),
    ("éxito", "ˈɛksito"),
    ("máximo", "mˈaksimo"),
    ("cidade", "θidˈade"),
    ("aínda", "aˈinda"),
    ("avó", "abˈɔ"),
    ("pan", "pˈaŋ"),
    ("un home", "uŋ ˈɔme"),
    ("un pan", "um pˈaŋ"),
    ("colexio", "kolˈɛʃjo"),
    ("facelo", "faθˈɛlo"),
    ("rapidamente", "rapidamˈente"),
    ("Si , claro .", "si, klˈaɾo."),
])
def test_words(text, ipa):
    assert galician_to_ipa(text) == ipa


def test_only_known_symbols():
    out = galician_to_ipa("¿Que pasou coa ponte vella de Ourense, señor Núñez? «Nada», dixo o Xurxo… 3 km")
    assert set(out) <= set(PHONEMES) | set(PUNCTUATION) | set("0123456789")
