"""Readings of common written text in Galician, Basque and Catalan. Written by us; no native speaker has checked them."""
from pathlib import Path

import pytest

from gato_g2p import G2P

DIST = Path(__file__).resolve().parent.parent / "dist"

CASES = [
    ("gl", "O prazo remata o 15/3/2027.", "o prazo remata o quince de marzo de dous mil vinte e sete."),
    ("gl", "Pesa 3 kg.", "pesa tres quilos."),
    ("gl", "Envíao a info@exemplo.gal.", "envíao a info arroba exemplo punto gal."),
    ("gl", "Vive no 3º piso, na 2ª porta.", "vive no terceiro piso, na segunda porta."),
    ("eu", "3. solairuan bizi da, 2. atean.", "hirugarren solairuan bizi da, bigarren atean."),
    ("eu", "Etxeak 45. Gero etorri.", "etxeak berrogeita bost. gero etorri."),
    ("eu", "1. eta 5. eta 6. eta 15. aldiz.", "lehen eta bosgarren eta seigarren eta hamabosgarren aldiz."),
    ("eu", "20. eta 21. eta 25. eta 35. mendea.", "hogeigarren eta hogeita batgarren eta hogeita bosgarren eta hogeita hamabosgarren mendea."),
    ("gl", "Teño 2 casas, 21 mesas e 1 porta.", "teño dúas casas, vinte e unha mesas e unha porta."),
    ("gl", "Hai 200 persoas e 2000 mulleres, 2 libros.", "hai duascentas persoas e dúas mil mulleres, dous libros."),
    ("ca", "Tinc 2 cases i 21 taules.", "tinc dues cases i vint-i-una taules."),
    ("ca", "Són 2 homes, 1 hora i 200 persones.", "són dos homes, una hora i dues-centes persones."),
    ("ca", "Són les 9h30, o la 1h05.", "són les nou i trenta, o la una i cinc."),
    ("gl", "Son as 9h30.", "son as nove e trinta."),
    ("eu", "Argia % 12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Argia %12 igo da.", "argia ehuneko hamabi igo da."),
    ("eu", "Trena 18:30ean irteten da eta 21:05ean iristen da.", "trena hemezortzi eta hogeita hamarrean irteten da eta hogeita bat eta bostean iristen da."),
    ("eu", "9:45etan, 14:00etan edo 10:00etan.", "bederatzi eta berrogeita bostetan, hamalauretan edo hamarretan."),
    ("eu", "2027ko martxoaren 3an, 5etik 10era.", "bi mila eta hogeita zazpiko martxoaren hiruan, bostetik hamarrera."),
    ("eu", "2010eko, 2010-eko eta 1985eko.", "bi mila eta hamarreko, bi mila eta hamarreko eta mila bederatziehun eta laurogeita bosteko."),
    ("eu", "2.403.118tik 2.511.006ra handitu da.", "bi milioi laurehun eta hiru mila ehun eta hemezortzitik bi milioi bostehun eta hamaika mila eta seira handitu da."),
    ("eu", "Epea 2027/3/15 egunean amaitzen da.", "epea bi mila eta hogeita zazpiko martxoaren hamabost egunean amaitzen da."),
    ("eu", "2010/12/01ean, 15/3/2027 eta 2027-03-15.", "bi mila eta hamarreko abenduaren batean, bi mila eta hogeita zazpiko martxoaren hamabost eta bi mila eta hogeita zazpiko martxoaren hamabost."),
    ("eu", "Afaria 18,50 euro da, hau 18,50 € eta 64 €-ko.", "afaria hemezortzi koma berrogeita hamar euro da, hau hemezortzi euro eta berrogeita hamar zentimo eta hirurogeita lau euroko."),
    ("eu", "% 20ko jaitsiera, 30 km-ra.", "ehuneko hogeiko jaitsiera, hogeita hamar kilometrora."),
    ("eu", "XXI. mendean, XVI. mendeko, Felipe VI.a eta 3.ean.", "hogeita batgarren mendean, hamaseigarren mendeko, felipe seigarrena eta hirugarrenean."),
    ("eu", "5garren, 3garrena eta 1000ak.", "bosgarren, hirugarrena eta milak."),
    ("eu", "3 eta 4 dira, 5 etxe.", "hiru eta lau dira, bost etxe."),
    ("ca", "Acaba a les 23.59 h.", "acaba a les vint-i-tres i cinquanta-nou."),
    ("ca", "Obre de 8 a 21 h, o a les 9:30 h.", "obre de vuit a vint-i-una hores, o a les nou i trenta."),
    ("ca", "Són 2 h i 1 h, 23.59 euros i 10 homes.", "són dues hores i una hora, vint-i-tres.cinquanta-nou euros i deu homes."),
    ("ca", "Mira a.cat/b?id=7&idioma=ca?", "mira a punt cat barra b interrogant id igual set ampersand idioma igual ca?"),
    ("ca", "L'Aj. de Vic i l'Inst. de Salut.", "l'ajuntament de vic i l'institut de salut."),
    ("gl", "Abre ás 9 h e pecha ás 18.30h.", "abre ás nove horas e pecha ás dezaoito e trinta."),
    ("gl", "Le a.gal/b?id=7&n=2.", "le a punto gal barra b interrogación id igual sete ampersand n igual dous."),
    ("eu", "Garcia dk. etorri da, adib. 9 h barru.", "garcia doktorea etorri da, adibidez bederatzi ordu barru."),
    ("eu", "Ikusi a.eus/b?id=7&n=2.", "ikusi a puntu eus barra b galdera ikurra id berdin zazpi ampersand n berdin bi."),
    ("es", "Abre a las 9 h y son 21 h.", "abre a las nueve horas y son veintiuna horas."),
    ("ca", "El PSC, la UAB, TV3 i l'OTAN.", "el pé essa cé, la ú à bé, té vé tres i l'otan."),
    ("ca", "El DNI en PDF, 10 KM, 5 kg. SR. Puig, CCOO.", "el dé ena í en pé dé efa, deu quilòmetres, cinc quilos. senyor puig, comissions obreres."),
    ("ca", "Emet 3 t de CO2, capítol XV, en XML.", "emet tres t de cé ó dos, capítol xv, en ics ema ela."),
    ("gl", "A UE, a TVG e o IVE.", "a ú é, a té uve gue e o ive."),
    ("eu", "EHUko ikasleak, PDFak eta EAE-ko BEZa.", "e hatxe uko ikasleak, pe de efeak eta e a eko beza."),
    ("eu", "XXI. mendean, ETBn.", "hogeita batgarren mendean, e te ben."),
    ("eu", "CCOOk eta UGTk ETB1en.", "ze ze o ok eta u ge tek e te be baten."),
    ("es", "El DNI y el PSOE en EEUU.", "el dé ene í y el pesoe en estados unidos."),
    ("eu", "Ikusi www.euskadi.eus orria.", "ikusi uve bikoitza uve bikoitza uve bikoitza puntu euskadi puntu eus orria."),
]


@pytest.mark.parametrize("lang,text,reading", CASES)
def test_reading(lang, text, reading):
    assert G2P(DIST / "g2p.wasm", DIST / f"{lang}.pack").words(text) == reading
