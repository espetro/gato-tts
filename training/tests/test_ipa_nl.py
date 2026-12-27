"""Dutch text to IPA. Expected readings are written from the grammar, not taken from another tool."""
import pytest

from training.ipa_nl import PHONEMES, PUNCTUATION, dutch_to_ipa

WORDS = """
huis hˈœys | schoon sxˈoːn | tijd tˈɛit | trein trˈɛin | goud ɣˈɑut | nieuw nˈiw | eeuwen ˈeːwən | leuk lˈøːk | boek bˈuk
bad bˈɑt | baden bˈaːdən | bakken bˈɑkən | bed bˈɛt | bedden bˈɛdən | weg ʋˈɛx | wegen ʋˈeːɣən | hond hˈɔnt | dag dˈɑx
zingen zˈɪŋən | bank bˈɑŋk | meisje mˈɛiʃə | kopje kˈɔpjə | fysiek fizˈik | wreed vrˈeːt | acht ˈɑxt | logisch lˈoːɣis
verstaan vərstˈaːn | gebruik ɣəbrˈœyk | bekend bəkˈɛnt | bekende bəkˈɛndə | gisteren ɣˈɪstərən | verbeteren vərbˈeːtərən
verandering vərˈɑndərɪŋ | regering reːɣˈeːrɪŋ | betekenis bətˈeːkənɪs | beoordelen bəˈoːrdeːlən | antwoord ˈɑntʋoːrt
aankomen ˈaːnkoːmən | opgesteld ˈɔpxəstɛlt | uitleggen ˈœytlɛɣən | onderzoeken ɔndərzˈukən | overtuigen oːvərtˈœyɣən
voorkomen voːrkˈoːmən | misbruiken mɪzbrˈœykən | ongeluk ˈɔnɣəlʏk | onzeker ɔnzˈeːkər | daarom daːrˈɔm
mogelijk mˈoːɣələk | dagelijkse dˈaːɣələksə | gelijk ɣəlˈɛik | blijken blˈɛikən | gezellig ɣəzˈɛləx | rustige rˈʏstəɣə
eenvoudig eːnvˈɑudəx | geloofwaardig ɣəloːfʋˈaːrdəx | langzaam lˈɑŋzaːm | dankbare dˈɑŋɡbaːrə | overheid oːvərhˈɛit
informatie ɪnfɔrmˈaːtsi | politie poːlˈitsi | positief poːzitˈif | effectieve ɛfɛktˈivə | nationale naːtsjoːnˈaːlə
democratie deːmoːkraːtsˈi | universiteit ynivɛrsitˈɛit | bakkerij bɑkərˈɛi | dramatisch draːmˈaːtis | flexibel flɛksˈibəl
militaire militˈɛrə | percentage pɛrsɛntˈaːʒə | motor mˈoːtɔr | natuur naːtˈyr | geëist ɣəˈɛist | mooier mˈoːjər
bijdrage bˈɛidraːɣə | luchthaven lˈʏxthaːvən | waarschuwen ʋˈaːrsxyʋən | oneens ɔnˈeːns | foto's fˈoːtoːs
"""


@pytest.mark.parametrize("word,ipa", [w.split() for line in WORDS.strip().splitlines() for w in line.split(" | ")])
def test_words(word, ipa):
    assert dutch_to_ipa(word) == ipa


def test_sentence():
    assert dutch_to_ipa("Hoe gaat het met de kinderen?") == "hˈu ɣˈaːt ət mɛt də kˈɪndərən?"
    assert dutch_to_ipa("Dat is zo'n mooi huis – vind je niet?") == "dɑt ɪs zoːn mˈoːj hˈœys - vˈɪnt jə nˈit?"


def test_only_known_symbols():
    text = "'s Ochtends dronk Zoë één kop koffie; daarna las ze \"De Volkskrant\", tv-gids & e-mail… Ça va? 3 euro's, crème brûlée, Curaçao!"
    assert set(dutch_to_ipa(text)) <= {c for p in PHONEMES for c in p} | set(PUNCTUATION) | set("0123456789")


def test_one_stress_per_content_word():
    for w in "verantwoordelijkheid arbeidsomstandigheden kaderrichtlijn onafhankelijkheid televisieprogramma".split():
        assert dutch_to_ipa(w).count("ˈ") == 1
