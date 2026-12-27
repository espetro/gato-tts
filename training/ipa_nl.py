"""Rule-based Dutch text to IPA.

Own code and own word lists, no espeak-ng (GPL) and no dictionary data. A model
learns this converter's conventions, so training and inference must use this same
module. No torch or package imports.

Conventions: standard Dutch of the Netherlands, broad phonemic, one word at a time.
Long vowels are aː eː oː øː, short ones ɑ ɛ ɪ ɔ ʏ, and i u y carry no length mark. ij/ei,
ui and ou/au are ɛi œy ɑu. ch and final g are x, other g is ɣ, w is ʋ (w after a
vowel in eeuw, nieuw). -en keeps its n. The stress mark sits right before the vowel.
Digits and punctuation pass through: numbers are the verbalizer's job.

How it works: a word is respelled with its structure showing, then read letter by
letter. In a respelling a capital marks the stressed vowel, @ a weak e, and | a
seam between parts ("aangenomen" is "Aan|g@|nom@n").
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

PUNCTUATION = " .,;:?!-\"'…%$€"
PHONEMES = "a e o ø ɑ ɛ ɪ ɔ ʏ ə i u y œ ː p b t d k ɡ f v s z ʃ ʒ ʧ ʤ x ɣ h m n ŋ l r j ʋ w ˈ".split()

_UNIT = r"aai|ooi|oei|eeuw|ieuw|uw(?![aeiou@])|ieu|eau|aa|ee|oo|uu|eu|ie(?!e)|oe|ui|ij|ei|au|ou|[aeiouyäëïöüéèêáàâíìóòôúùûç@]"
_V = re.compile("(?i:" + _UNIT.replace("|ç", "").replace("ç", "") + ")")
_ONSET = re.compile(r"(?:sch[rl]?|s[ptk][rlj]?|sp?l|s[mnjwfx]|zw|[pbkgf][rl]|v[rl]|[td][rwj]|kw|kn|gn|ch[rl]?|wr|th|ph|qu|pn|ps"
                    r"|[bcdfghjklmnpqrstvwxz])?(?=[aeiouyäëïöüéèêáàâ@])")

# Words that carry no stress of their own in running speech.
_WEAK = {"de": "də", "het": "ət", "een": "ən", "te": "tə", "je": "jə", "ze": "zə", "we": "ʋə", "me": "mə", "er": "ər", "'t": "ət",
         "'s": "s", "'n": "ən", "z'n": "zən", "m'n": "mən", "d'r": "dər", "zo'n": "zoːn", "ge": "ɣə", "en": "ɛn", "of": "ɔf",
         "in": "ɪn", "op": "ɔp", "van": "vɑn", "tot": "tɔt", "met": "mɛt", "als": "ɑls", "dan": "dɑn", "dat": "dɑt", "om": "ɔm",
         "aan": "aːn", "bij": "bɛi", "voor": "voːr", "is": "ɪs", "ik": "ɪk"}

# Whole words the rules would misread, as respellings.
_WORDS = dict(p.split("=") for p in """
mijnheer=m@nEEr meneer=m@nEEr bijzonder=biezOnder bijzondere=biezOndere bijzonders=biezOnders vandaag=vandAAg vanavond=van|AAvond
vanmorgen=vanmOrgen vanmiddag=vanmIddag vanwege=vanwEEge vanuit=van|UIt vanaf=van|Af voordat=voordAt omdat=omdAt zodat=zoodAt
totdat=totdAt nadat=naadAt doordat=doordAt opdat=opdAt zoals=zooAls alsof=alsOf zodra=zoodrAA alleen=allEEn allemaal=allemAAl
helemaal=heelemAAl opnieuw=opnIEuw misschien=missgIEn elkaar=elkAAr mekaar=m@kAAr iedereen=ied@rEEn meteen=metEEn
desondanks=desOndanks tenslotte=tenslOtte tenminste=tenmInste alstublieft=alstuublIEft alsjeblieft=alsj@blIEft
inderdaad=ind@rdAAd overal=oov@rAl vooral=voorAl vooraf=voorAf voorbij=voorbIJ vooruit=voorUIt achteruit=achterUIt
natuurlijk=naatUUrl@k natuurlijke=naatUUrl@ke uiteindelijk=uitEInd@l@k uiteindelijke=uitEInd@l@ke onmiddellijk=onmIdd@l@k
onmiddellijke=onmIdd@l@ke mogelijk=mOOg@l@k afzonderlijk=afzOnderl@k tegelijk=teg@lIJk tegelijkertijd=teg@lijkertIJd
gemakkelijk=g@mAkk@l@k tevreden=t@vrEEden ontevreden=On|t@vreeden terug=t@rUg terecht=t@rEcht tegoed=t@gOEd tezamen=t@zAAmen
teneinde=tenEInde tevens=tEEvens tekort=t@kOrt tekorten=t@kOrten teleurgesteld=t@lEUrg@steld teleurstellend=t@lEUrstellend
teleurstelling=t@lEUrstelling tegenover=teeg@nOOver tegemoet=t@g@mOEt telkens=tElkens evenwel=eev@nwEl evenveel=eev@nvEEl
evenmin=eev@nmIn eveneens=eev@nEEns weliswaar=wel|iswAAr welnu=welnUU jazeker=jaazEEker nogal=nogAl nogmaals=nOgmaals
nochtans=nochtAns voortaan=voortAAn voorts=vOOrts aldus=aldUs alweer=alwEEr alvast=alvAst allang=allAng altijd=Altijd
al=Al alhoewel=alhoewEl hoewel=hoewEl hoezeer=hoezEEr hoeveel=hoevEEl zoveel=zoovEEl teveel=t@vEEl zover=zoovEr zolang=zoolAng
zozeer=zoozEEr zowel=zoowEl zomaar=zoomAAr zojuist=zoojUIst zoiets=zoo|IEts zogenaamd=zOOg@naamd zogenaamde=zOOg@naamde
zonet=zoonEt mits=mIts tenzij=tenzIJ sinds=sInds sindsdien=sindsdIEn bovendien=boov@ndIEn indien=indIEn misdaad=mIsdaad misdaden=mIsdaaden
eenmaal=EEnmaal ditmaal=dItmaal wellicht=wellIcht overigens=OOv@r@gens enigszins=EEnegzins geenszins=gEEnszins
integendeel=intEEg@ndeel trouwens=trOUwens immers=Immers zelfs=zElfs welkom=wElkom minister=minIster ministers=minIsters
president=preezidEnt commissaris=commissAAris commissarissen=commissAArissen notulen=nOOtuulen agenda=aagEnda
situatie=situuwAAtsie evaluatie=eevaaluuwAAtsie februari=feebruuwAArie januari=januuwAArie middels=mIddels
europa=eurOOpaa europees=euroopEEs europese=euroopEEse tijdens=tIJdens volgens=vOlgens namens=nAAmens jegens=jEEgens
wereld=wEEreld alternatief=alternaatIEf initiatief=initsiejaatIEf internationaal=int@rnatsjoonAAl internationale=int@rnatsjoonAAle
collega=collEEga collega's=collEEgaas auto=OUtoo auto's=OUtoos regio=rEEgiejoo regio's=rEEgiejoos crisis=crIEzis basis=bAAzis
euro=EUroo euro's=EUroos thema=tEEmaa thema's=tEEmaas programma=proogrAmmaa programma's=proogrAmmaas dilemma=dielEmmaa
internet=Internèt interview=Intervjoew computer=compjOEter computers=compjOEters manager=mÈnn@dzj@r managers=mÈnn@dzj@rs management=mÈnn@dzjment team=tIEm teams=tIEms
website=wEpsajt online=onlAjn baby=bEEbie show=sjOOw film=fIlm shirt=sjUrt jeans=dzjIEns club=clUp weekend=wIEkent
restaurant=restoorAnt niveau=nievOO niveaus=nievOOs bureau=buurOO bureaus=buurOOs cadeau=caadOO plateau=plaatOO milieu=mieljEU
dossier=dosjEE dossiers=dosjEEs premier=pr@mjEE premiers=pr@mjEEs chef=sjEf chauffeur=sjoofEUr machine=maasjIEne
machines=maasjIEnes chocolade=sjookoolAAde douche=dOEsj chinees=sjienEEs chinese=sjienEEse china=sjIEnaa champagne=sjampAnje
journalist=zjoernaalIst journalisten=zjoernaalIsten journaal=zjoernAAl regime=reezjIEm regimes=reezjIEms
bagage=baagAAzje garage=gaarAAzje passage=passAAzje percentage=persentAAzje reportage=reeportAAzje energie=eenerzjIE
strategie=straateegIE budget=budzjEt budgetten=budzjEtten genre=zjAnr@ college=collEEzje colleges=collEEzjes logies=loozjIEs
familie=faamIElie families=faamIElies studie=stUUdie studies=stUUdies premie=prEEmie premies=prEEmies provincie=proovInsie
provincies=proovInsies serie=sEErie series=sEEries olie=OOlie historie=histOOrie financieel=fienansjEEl financiële=fienansjEEle
financiën=fienAnsiej@n officieel=offiesjEEl officiële=offiesjEEle speciaal=speesjAAl speciale=speesjAAle sociaal=soosjAAl
sociale=soosjAAle cruciaal=cruusjAAl cruciale=cruusjAAle commercieel=commersjEEl commerciële=commersjEEle
essentieel=essensjEEl essentiële=essensjEEle potentieel=pootensjEEl potentiële=pootensjEEle artikel=artIEkel artikelen=artIEkelen
professor=proofEssor directeur=dierectEUr direct=dierEct directe=dierEcte materiaal=maateeriejAAl periode=peeriejOOde
periodes=peeriejOOdes idee=iedEE ideeën=iedEEj@n zee=zEE comité=commietEE café=caafEE één=EEn oké=ookEE tv=teevEE
mening=mEEning koning=kOOning honing=hOOning woning=wOOning lening=lEEning zoëven=zooEEven ongeveer=on|g@vEEr
ondertussen=ond@rtUssen intussen=intUssen ondanks=ondAnks onszelf=onszElf zichzelf=zichzElf jezelf=j@zElf mezelf=m@zElf
hemzelf=hemzElf haarzelf=haarzElf uzelf=uuzElf hetzelfde=hetzElfde dezelfde=d@zElfde hetgeen=hetgEEn degene=d@gEEne
degenen=d@gEEnen diegene=diegEEne diegenen=diegEEnen hoogst=hOOgst allereerst=all@rEErst allerlei=all@rlEI beide=bEIde
jongen=jOngen vrouwen=vrOUwen bedrijf=b@drIJf erfenis=Erfenis ergernis=Ergernis betere=bEEtere beters=bEEters
bezem=bEEzem algemeen=alg@mEEn algemene=alg@mEEne succes=suksEs proces=proosEs processen=proosEssen congres=con|grEs adres=aadrEs bezig=bEEzeg bezige=bEEzege enorm=eenOrm enorme=eenOrme helaas=heelAAs persoonlijk=persOOnl@k persoonlijke=persOOnl@ke controle=contrOOle controles=contrOOles zorgvuldig=zorgvUldeg zorgvuldige=zorgvUldege vandaar=vandAAr commentaar=commentAAr details=deetAjs detail=deetAj signaal=sienjAAl signalen=sienjAAlen openbaar=oop@nbAAr openbare=oop@nbAAre concreet=concrEEt concrete=concrEEte versie=vErsie versies=vErsies garanderen=gaarandEEren garandeert=gaarandEErt gegarandeerd=g@gaarandEErd gegarandeerde=g@gaarandEErde reclame=reeclAAme reclames=reeclAAmes
vragenuur=vrAAg@nuur agent=aagEnt agenten=aagEnten agentschap=aagEnt|schap agentschappen=aagEnt|schappen vergen=vErgen vergt=vErgt verse=vErse vers=vErs goedkoop=goedkOOp goedkope=goedkOOpe
goedkoper=goedkOOper goedkoopste=goedkOOpste april=aaprIl reserve=reesErve reserves=reesErves tevoren=t@vOOren volwassen=volwAssen volwassene=volwAssene volwassenen=volwAssenen
dikwijls=dIkw@ls recentelijk=reesEnt@l@k vertel=v@rtEl vertelt=v@rtElt herstel=herstEl herstelt=herstElt terechte=t@rEchte parallel=paarallEl indonesië=indoonEEzieje azië=AAzieje
diabetes=diejaabEEtes remedie=reemEEdie bijeen=bijEEn nederzetting=nEEd@rzetting nederzettingen=nEEd@rzettingen redevoering=rEEd@voering redevoeringen=rEEd@voeringen
affaire=affÈre affaires=affÈres fair=fÈr mail=mEEl email=IEmeel mails=mEEls training=trEEning trainingen=trEEningen trainer=trEEner branche=brAnsj branches=brAnsj@s campagne=campAnje
campagnes=campAnjes enquête=enkÈte enquêtes=enkÈtes route=rOEte routes=rOEtes software=sOftwèr aids=EEds afgevaardigde=Af|g@vaardegd@ afgevaardigden=Af|g@vaardegd@n afgevaardigd=Af|g@vaardegd uiting=UIting uitingen=UItingen concert=consErt concerten=consErten christen=crIsten christenen=crIsten@n
christelijk=crIst@l@k christelijke=crIst@l@ke christendom=crIst@ndom luxe=lUxe lunch=lUnsj algeheel=alg@hEEl algehele=alg@hEEle budgettair=budzjetÈr budgettaire=budzjetÈre redeneren=reed@nEEren redenering=reed@nEEring vanochtend=van|Ochtend
medaille=meedAlje medailles=meedAljes failliet=fajIEt ambtenaar=Amt@naar ambtenaren=Amt@naaren datgene=datgEEne nadelig=nAAdeelig nadelige=nAAdeelige allebei=all@bEI
wederkerig=weed@rkEErig wederkerige=weed@rkEErige protest=prootEst protesten=prootEsten modern=moodErn moderne=moodErne gender=dzjEnder
dientengevolge=dient@n|g@vOlge maatregelen=mAAtreegelen maatregel=mAAtreegel raadplegen=rAAdpleegen raadpleging=rAAdpleeging fantasie=fantaazIE poëzie=poo|eezIE
hypocrisie=hiepoocriezIE galerie=gal@rIE omheen=omhEEn omhoog=omhOOg omlaag=omlAAg omver=omvEr onrechte=on|rEchte precies=preesIEs precieze=preesIEze preciezer=preesIEzer
transport=transpOrt transporten=transpOrten israël=Israajel avond=AAvond avonden=AAvonden avonds=AAvonds gisteravond=gist@r|AAvond antibiotica=antiebiejOOtiecaa
arbeid=Arbeid arbeider=Arbeider arbeiders=Arbeiders overeind=oov@rEInd oekraïne=oekraa|IEne asiel=aasIEl volslagen=vol|slAAgen pensioen=pensjOEn pensioenen=pensjOEnen
respons=respOns impact=Impact kapot=caapOt volgorde=vOlgorde omtrent=omtrEnt vanwaar=vanwAAr nabij=naabIJ nabije=naabIJe douane=doewAAne misplaatst=mis|plAAtst
salaris=saalAAris salarissen=saalAArissen formule=formUUle fatsoenlijk=fatsOEnl@k fatsoenlijke=fatsOEnl@ke clausule=clauzUUle portemonnee=port@monnEE
mariene=maarIEne autonome=autoonOOme autonoom=autoonOOm suggestie=suggEstie suggesties=suggEsties economie=eecoonoomIE industrie=industrIE visserij=viss@rIJ geving=gEEving gevingen=gEEvingen daarentegen=daar@ntEEg@n terdege=t@rdEEge gegeven=g@gEEven gegevens=g@gEEvens
verder=vErder verdere=vErdere creëren=creeEEren creëert=creeEErt creëer=creeEEr creëerde=creeEErde gecreëerd=g@creeEErd gecreëerde=g@creeEErde
reëel=reeEEl reële=reeEEle gedetailleerd=g@deetajEErd gedetailleerde=g@deetajEErde hoofdelijk=hOOfd@l@k hoofdelijke=hOOfd@l@ke efficiënter=effiesjEnter
referendum=reef@rEndum december=deesEmber november=noovEmber september=septEmber oktober=oktOOber augustus=augUstus acceptabel=akseptAAbel
onacceptabel=on|akseptAAbel onontbeerlijk=on|ontbEErl@k nucleair=nuuclee|Èr nucleaire=nuuclee|Ère cohesie=coohEEzie serieus=seeriejEUs serieuze=seeriejEUze
vrijwel=vrijwEl zodanig=zoodAAneg zodanige=zoodAAnege onlangs=onlAngs vanzelf=vanzElf ikzelf=ikzElf ingrijpend=ingrIJpend ingrijpende=ingrIJpende
obstakel=opstAAkel obstakels=opstAAkels overeen=oov@rEEn ongetwijfeld=on|g@twIJfeld onvoldoende=on|voldOEnde waarschijnlijk=waarschIJnl@k
waarschijnlijke=waarschIJnl@ke verantwoordelijk=v@rantwOOrd@l@k verantwoordelijke=v@rantwOOrd@l@ke verantwoordelijken=v@rantwOOrd@l@ken gevend=gEEvend gevende=gEEvende erwt=Ert vertegenwoordig=v@rteeg@nwOOrdeg vertegenwoordiger=v@rteeg@nwOOrdeger
vertegenwoordigers=v@rteeg@nwOOrdegers vertegenwoordigen=v@rteeg@nwOOrdegen vertegenwoordigd=v@rteeg@nwOOrdegd
rijksoverheid=rIJks|ooverheid parlement=parlemEnt kwestie=kwEstie kwesties=kwEsties unie=UUnie gratis=grAAtis
examen=eksAAmen examens=eksAAmens muziek=muuzIEk museum=muuzEEjum musea=muuzEEjaa politie=poolIEtsie politiek=poolietIEk
politici=poolIEtiesie politicus=poolIEtiecus kritisch=krIEties alfabet=alfaabEt hotel=hootEl hotels=hootEls model=moodEl
modellen=moodEllen motel=mootEl kasteel=castEEl kantoor=cantOOr kapitein=caapietEIn sergeant=serzjAnt religie=reelIEgie
kerstmis=kErsmis gauw=gOUw lawaai=laawAAi mooi=mOOi sowieso=soowiesOO per=pEr hem=hEm hen=hEn hebben=hEbben
bed=bEd bedden=bEdden weg=wEg gebed=g@bEd gebeden=g@bEEden pardon=pardOn station=staatsjOn stations=staatsjOns
seizoen=seizOEn citroen=sietrOEn miljoen=miljOEn miljoenen=miljOEnen miljard=miljArd miljarden=miljArden kampioen=campiejOEn
patiënt=paasjEnt patiënten=paasjEnten efficiënt=effiesjEnt efficiënte=effiesjEnte efficiëntie=effiesjEntsie cliënt=cliejEnt
""".split())

# Second halves of compounds whose e would otherwise be read as weak, and other common parts.
_PARTS = """niveau richtlijn richtlijnen bron bronnen sector sectoren verklaringen verschil verschillen verslag schap schappen proces processen procedure procedures gelijk vrij vrije
betaler betalers maatregel maatregelen pleging einde einden maatschappij norm normen zoeker zoekers strijd pact water terrein terreinen bord leden lid vol volle wijde komingen koming vermogen vermogens tekening tekeningen periode snoer snoeren tijd tijden vorming energie wijd beleid stelling stellingen stellen stel steld weg wegen wereld werk werken werker werkers werking recht rechten rechter
rechtelijk spel spelen speler spelers veld velden stem stemmen stemming leven levens nemen nemer nemers neming geven gever gevers
geving deler regel regels regeling regelingen zeker zekerheid zeggen zegging zetten zetting gelegenheid belang belangen gebied gebieden gevend begrip bewijs besluit besluiten verlener verlening vertrouwen verkeer
verhaal verhalen vergadering bedrijf bedrijven beurs beheer gebruik gebruiker gebruikers gebouw gebouwen gever tekst teken
trekken trekking brengen brenger dreven heffing heffingen schepen schepping keten ketens zending gemeenschap
gerecht gericht gerichte bescherming bestrijding verandering veranderingen politiek markt organisatie organisaties
programma programma's economie systeem systemen industrie product producten middelen middel gemeente mensen mens cellen meter meters menigte wetgeving wetten verdrag verklaring verzekering
overeenkomst onderzoek ontwikkeling ontwikkelingen voorziening voorzieningen ondersteuning oplossing kennen kenner kennis
denken denker lezen lezer lezers stedelijk geld heer heren helft hemd vlees feest beest kern kerk sterk sterren verf berg bergen gesprek gesprekken bericht berichten gevecht gevoel gezet genoot genoten ding dingen""".split()
_PART = re.compile(r"^(.*[^\W\d_]{2}?)(" + "|".join(sorted(_PARTS, key=len, reverse=True)) + r")$")

_SEPARABLE = re.compile(
    r"^(aaneen|bijeen|overeen|tegemoet|teleur|voorbij|vooruit|terug|binnen|buiten|achter|boven|samen|tegen|tussen|onder|over|voort|voor|door"
    r"|neer|vast|rond|hoofd|aan|uit|toe|bij|weg(?!en|ing)|los(?!s)|goed(?=g[ae])|vrij(?=g|w)|plaats(?=g|v)|mede|mee(?=[bdghklvw]|ne)|op(?!en|er|tim|tie)|af(?!rik)|om(?=[bdghklrstvwz])"
    r"|in(?=[bdghklrvwz]|st[eora]|sch|sl|sp[are]|c[ah]|p|n[ea]m|t[or])"
    r"|na(?=bij|denk|druk|kom|lat|lev|volg|gaan|streef|strev|tijd|deel|zoek|men))(?=[a-zëïéè|]{3})")
# These carry the stress on what follows the prefix.
_ROOT_STRESSED = re.compile(
    r"^(?:onder(?:zoek(?:en|t|er|ers)|steun|nem|nom|handel|wijzer|wijzen|ga|schat|vind|vond|streep|strepen|teken|brek|broken|schrijv|houden|worpen|mijn|geschikt|drukk|grav)"
    r"|over(?:tuig|leg(?:gen|d)$|weg(?:en|ing|ingen)$|win|won|heid|treff|troff|drijv|dreven|lev|lijd|leden|schrijd|brug|heers|handig|al|eenkom(?:en|t)$|vall|tred|reden)"
    r"|voor(?:kom|zien(?:$|ing)|spel(?:len|d|ling|bar?r|baar)|zichtig|onder|delig|waardelijk|namelijk|treffelijk|al|tduren|tvarend)"
    r"|door(?:brek|broken|sta|gron|zoek|lopen$)|om(?:gev|vat|schrijv|schreven|singel|arm|ringen|helz)|aan(?:vaard|zienlijk|houdend|gaande|wezig|dachtig|trekkelijk)"
    r"|achter(?:halen|haald|volg)|uit(?:voerig|drukkelijk|eraard|stekend|zonderlijk|sluitend|eindelijk|gebreid|gelezen|eenzett)"
    r"|bij(?:gevolg|voorbeeld|zonder)|af(?:hankelijk|wezig|schuwelijk|zonderlijk|zijdig)|in(?:gewikkeld|middels|dringend|gaande)|na(?:drukkelijk|melijk)"
    r"|op(?:recht|merkelijk|enbaar|eens|zettelijk|zichtig|vallend)|tegen(?:over|strijdig|woordig)|samen(?:hangend))")
_FULL = re.compile(r"^(vol(?=doe|ledig|kom|strek|trok|trek|hard|waard|maak|daan|ui)|mis(?=ken|lei|lukk|luk|han|bruiken|bruikt|gun|dra))")
_THERE = re.compile(r"^(daar|hier|waar|er)(aan|af|bij|door|heen|in|langs|mee|mede|na|naar|naast|om|omheen|onder|op|over|tegen|toe|tussen|uit|van"
                    r"|vandaan|voor|boven|binnen|buiten|achter|omtrent|tegenover)$")
_PREFIX = re.compile(r"^((?:be|ge|ver|ont|her|er)(?![eiuy])|ver(?=ei|ee|en|eff|er|ij|ui)|her(?=inner))")
_SOFT_REST = re.compile(r"^[^aeiouyëïéè]*(?:(?:e(?:[nrl]s?|[ms]|rst|rd|rde)?)|(?<![^bdvz])ende)$")

# Endings that take the stress, or put it just before themselves.
_ENDS = "(?:e|en|s|er|ers|es|tje|tjes|n)?$"
_STRESSED_END = re.compile(
    r"(?:(?<=.)(ieel|ueel|aal|iek|ief|iev(?=e)|aat|ist|(?<!tek)(?<!rek)(?<!op)(?<!reg)(?<!zeg)ent(?!je)|ant|eur|euz(?=e)|eus|(?<!l)oos|oon|oor|oir|air|eer|ees|eem|een|eel|ein|[iï]teit|[iï]teiten|iem|ee(?=s?$)"
    r"|uur|(?<![aeou])ier|(?<![aeou])iel|iet|oot|oom|ool|oof|oog|uut|uum|uus|aan|(?<!z)aam|eet|eek|eeg|ees|esk|ek|et(?=t)|es(?=s)|el(?=l)|(?:(?<=ur)|(?<=nt)|(?<=on)|(?<=u)|(?<=in)|(?<=ct)|(?<=rm)|(?<=i)|(?<=rs)|(?<=or))el(?=e)|(?<=pl)ex(?=e)|orm|èr|ern(?=e)|ers(?=e)|(?<=cr)et(?=e)|(?<=pl)et(?=e)|(?<=..[ts])or(?=en)|ij|act|ect|ict|uct|ept|ond|(?<![wm])oord|act|asm(?=e)|[iï]sm(?=e)"
    r"|ion(?=n)|(?<=[tsknm])age(?=$|s$)|ad(?=e)|od(?=e)|id(?=e)|in(?=e$|es$)|ur(?=e)|ut(?=e)|os(?=e)|al(?=e)|an(?=e)|at(?=e)|ot(?=e)|on(?=e)|(?<!b)ar(?=e)|es(?=e)|em(?=e)"
    r"|er(?=en$|end|ing)|ig(?=er)))" + "[lst]?(?:e|en|s|er|ers|es|end|ende|ing|ingen|ere|n|t|te|den|d|de)?$")
_NATIVE_EREN = re.compile(
    r"(?:and|ham|folt|rund|volk|gad|ord|koest|lemm|wijd|held|gist|kind|vord|hind|mind|wond|zond|luist|bet|lev|off|inn|schild|hand|zek|eig|ouder|oud|goed|lied|ei|blad|rad|vold|klu|kleed|kled|been|spijk|tov|"
    r"kett|wat|waa|duist|schitt|fluist|stott|klett|klapp|nad|red|lad|vlagg|donk|verh|zeil|nieuw|sluim|dond|blunt|ijv|huiv|veij|ad|slinge|sling|"
    r"open|uit|bov|bink|broed|vad|moed|zust|dochter|docht|mee?st|leid|spel|werk|schrijv|bak|bouw|koffi|bez|jong|nad|ord|wijz|cijf|ett|twijf|weig|hong|dring|schad|foet|hak|dichtst|verst|kleu|rand|zon|dien|lijd|bied|leed|hop|huld|poed|knabb|zuiv|laat|lat|zwanger|vaak|ond|verg|lekk)er(?:en|ing|ingen|end|ende|t|d|de|den|aars?)$")


def _units(s: str) -> list[re.Match]:
    return list(_V.finditer(s))


def _mark(s: str, m: re.Match) -> str:
    """Capitalise one vowel, and weaken every plain e after it that is not held up by a cluster."""
    head, v, tail = s[:m.start()], m.group(), s[m.end():]

    def weak(x: re.Match) -> str:
        rest = tail[x.end():]
        if re.match(r"([bdfgklmnprst])\1|ch|ng(?!$)|nk|[lr][mpkfg]|st[aeiou]|[ck]t|x", rest):
            return x.group()
        return "@"
    tail = re.sub(r"(?<![aeio@])e(?![eiu])|(?<=[ie])ë|(?<=ij)e|(?<=[aeou]i)e|(?<=oe)e|(?<=ie)e|(?<=[ao]u)e", weak, tail)
    return head + v[0].upper() + v[1:] + tail


def _finish(s: str) -> str:
    """A hand-written respelling names the stressed vowel only; weak e after it follows the usual rule."""
    m = next(m for m in _units(s) if m.group()[0].isupper())
    return _mark(s, m)


def _endings(w: str) -> str:
    """Respell endings whose letters do not say how they sound."""
    w = re.sub(r"(?<!^)(?<!b)(?<!^ge)(?<!verge)(?<!onge)(?<!tege)(?<!^be)lijk(?=(?:e|er|ere|s|se|en|st|ste|heid|heden|erwijs|erwijze)?$)", "l@k", w)
    w = re.sub(r"(?<=[^aeou])(?<=..)ig(?=(?:e|en|er|ere|s|st|ste|heid|heden|d|de|den|t|end|ende|ing|ingen|er|ers|heids|jes)?$)", "@g", w)
    w = re.sub(r"heden$", "heeden", w)
    w = re.sub(r"ement(?=(?:en|s|air|aire|eel|ele)?$)", "@ment", w)
    w = re.sub(r"enis(?=(?:sen)?$)", "@nis", w)
    w = re.sub(r"(?<=..)air(?=e?$)", "èr", w)
    w = re.sub(r"(?<=[^aeiou])erij(?=(?:en)?$)", "@rij", w)
    w = re.sub(r"iër(?=en$|end|ing)", "iejeer", w)
    w = re.sub(r"(n?)ti(?:eel|ël)(?=e?$)", lambda m: "nsjeel" if m[1] else "sjeel", w)
    w = re.sub(r"iële$", "iejeele", w)
    w = re.sub(r"(?<=[^aeiou])elo(?=os|ze)", "@lo", w)
    w = re.sub(r"(?<=[aeiou])(.*?)(?<!dr)(?<!vr)(?<!tr)(?<!kl)(?<!est)(?<!erl)age(?=s?$)", r"\1aazj@", w)
    w = re.sub(r"ernij(?=(?:en)?$)", "@rnij", w)
    w = re.sub(r"(?<=ie|ee)ën$", "@n", w)
    w = re.sub(r"tieu(?=s$|ze)", "tsjeu", w)
    w = re.sub(r"ieu(?=s$|ze)", "iejeu", w)
    w = re.sub(r"([aou])tie(?=[bghjmprwz]|v(?!e[rn]?$))", r"\1\1tsie", w)
    w = re.sub(r"(?<=[cp])tie(?=[bghjmprwz]|v(?!e))", "sie", re.sub(r"(?<=n)tie(?=[bghjmprwz]|v(?!e[rn]?$))", "tsie", w))
    w = re.sub(r"([aeiou])ti(?=[aou]|e(?:s?$|nt|l))", lambda m: ("ie" if m[1] == "i" else m[1] * 2) + "tsi", w)
    w = re.sub(r"(?<=n)ti(?=[aou]|es?$)", "tsi", w)
    w = re.sub(r"(?<=[cp])ti(?=[aou]|es?$)", "si", w)
    w = re.sub(r"isch(?=(?:e|en|er|ere|t)?$)", "ies", w)
    return w


def _simple(w: str, stressed: bool = True) -> str:
    """Respell one part without separable prefixes."""
    p = None if _NATIVE_EREN.match(w) else _PREFIX.match(w)
    if p and _ONSET.match(w[p.end():]) and _V.search(w[p.end():]) and not _SOFT_REST.match(w[p.end():]):
        pre = {"be": "b@", "ge": "g@", "ver": "v@r"}.get(p.group(), p.group())
        rest = w[p.end():]
        return pre + "|" + _respell({"ï": "i", "ë": "e"}.get(rest[0], rest[0]) + rest[1:])
    s = _endings(w)
    u = _units(s)
    if not u:
        return s
    k = 0
    if len(u) > 1:
        end = _STRESSED_END.search(s)
        before = re.search(r"(?:ies(?:@|e|er|ere|t)?|[tks]?[st]ies?|ries?|[aeou]gies?|ic[aiu]s?|i[aou]s?|eum)$", s)
        if re.search(r"isch(?:e|en|er|ere|t)?$", w) or re.search(r"(?:[tcpksnaeiou]s|st|er)ies?$", s) and not re.search("craties?$", w) and len(u) > 2 - ("sie" in s):
            pos = s.rfind("ies") if "isch" in w else before.start() if before else len(s)
            k = max([i for i, m in enumerate(u) if m.start() < pos and m.end() <= pos] or [0])
        elif _NATIVE_EREN.search(w):
            k = 0
        elif re.search(r"[^aeiou][ai]bele?r?$", s) and len(u) > 2:
            k = max(i for i, m in enumerate(u) if m.end() <= s.rfind("bel"))
        elif re.search(r"tor$", s):
            k = len(u) - 2
        elif end:
            k = max([i for i, m in enumerate(u) if m.start() <= end.start(1) or m.start() == end.start(1)] or [0])
            k = max([k] + [i for i, m in enumerate(u) if end.start(1) <= m.start() < end.end(1)][-1:])
        elif re.search(r"[^aeiou]ie(?:s|ën)?$", w):
            k = len(u) - (2 if w.endswith("ën") else 1)
        elif re.search(r"[aeiou][^aeiou]*i[aou][sm]?$", s) and len(u) > 2:
            k = len(u) - 3
        elif re.search(r"(?<![aeiou])[aoiuy](?:'?s)?$", s):
            k = len(u) - 2
    while k and u[k].group() == "@":
        k -= 1
    return _mark(s, u[k])


# Stems with a full second vowel that keep the stress in front in every inflection.
_FRONT = [(re.compile(r"^oorde(?:el|l(?=[ei]))"), "OOrdeel"), (re.compile(r"^antwoord(?!elijk)"), "Antwoord")]
# Compound adjectives in -ig are stressed on the syllable before -ig: eenvOUdig, geloofwAArdig.
_IG = re.compile(r"^(.{2,})((?:v(?:oud|uld|aard|all)|keur|wicht|waard|kund|mat|aard|red|bod|zinn|macht|kracht|lop|zijd|zicht|dur|zal|dal|bar|nekk|stand|schal|tal|stemm|hart|jar|will)ig[a-z]*)$")
_ON_ROOT = re.compile(r"^on(?:juist|zeker|gelijk|waar|eens|even)|(?:lijk|baar|bare|ig)(?:e|er|ere|s|st|ste|heid|heden)?$")


def _lower_stress(s: str) -> str:
    """Drop the stress of a part but keep its full vowels."""
    s = re.sub(r"(?<![aeiouAEIOU])E(?=([bcdfghjklmnpqrstvwxz])(?!\1)(?:[aeiou@]|[rl][aeiou@]))", "ee", s)
    return s.lower()


@lru_cache(maxsize=None)
def _respell(w: str) -> str:
    if w in _WORDS:
        return _finish(_WORDS[w])
    for stem, out in _FRONT:
        m = stem.match(w)
        if m:
            return _finish(out + w[m.end():])
    m = re.match(r"^(.{3,}(?<!c))(heid|heden|heids)$", w)
    if m and m.group(1) != "over" and _V.search(m.group(1)):
        return _respell(m.group(1)) + "|" + m.group(2).replace("heden", "heed@n")
    m = _IG.match(w)
    if m and _V.search(m.group(1)) and m.group(1) not in ("on", "be", "ge", "ver", "her") and not re.match("on(?!der|t)", w):
        return _lower_stress(_respell(m.group(1))) + "|" + _respell(m.group(2))
    m = _HEAD.match(w)
    if m:
        return _respell(m.group(1)) + (m.group(2) or "") + "|" + _lower_stress(_respell(m.group(3)))
    m = re.match(r"^(inter|tele)(?=[^aeiou])(?!n[eï]?$|ne$|nen|net|nist|vie)(.{3,})$", w)
    if m and _V.search(m.group(2)):
        return {"inter": "int@r", "tele": "teel@"}[m.group(1)] + "|" + _respell(m.group(2))
    m = _THERE.match(w)
    if m:
        second = _respell(m.group(2))
        return ("ɛr" if m.group(1) == "er" else m.group(1)) + "|" + second
    if re.match(r"^on(?!t|s|z|d|i|e|n|l|k?$|a|o)", w) and len(w) > 5 or re.match(r"^on(?:aan|af|op|om|uit|over|eer|der?h|derg|dub|een|even|dui|deug|zek|zin|zicht|zorg|eind|eff|enig|juist|lang|leef|lees|no|na)", w) \
            and not re.match(r"^onder", w):
        rest = _respell(w[2:])
        return "on|" + rest if _ON_ROOT.search(w) else "On|" + _lower_stress(rest)
    m = re.match(r"^(.{3,})(baar|bare|loos|loze|zaam|zame)$", w)
    if m and _V.search(m.group(1)) and w not in ("barbaar",):
        return _respell(m.group(1)) + "|" + re.sub("e$", "@", m.group(2))
    m = _FULL.match(w)
    if m:
        return m.group(1) + "|" + _respell(w[m.end():])
    m = _SEPARABLE.match(w)
    if m and _V.search(w[m.end():]) and _ONSET.match(w[m.end():]):
        pre, rest = m.group(1), w[m.end():]
        inner = _respell(rest)
        lead = {"achter": "Achter", "terug": "t@rUg", "teleur": "t@lEUr", "voorbij": "voorbIJ", "vooruit": "voorUIt", "tegemoet": "t@g@mOEt",
                "aaneen": "aanEEn", "bijeen": "bijEEn", "overeen": "oov@rEEn", "mede": "mEEd@"}.get(pre) or _mark(pre, _units(pre)[0])
        if _ROOT_STRESSED.match(w):
            return {"over": "oov@r", "tegen": "teeg@n", "samen": "saam@n", "achter": "acht@r", "onder": "ond@r"}.get(pre, pre) + "|" + inner
        return lead + "|" + _lower_stress(inner)
    p = None if _NATIVE_EREN.match(w) else _PREFIX.match(w)
    if p and _ONSET.match(w[p.end():]) and _V.search(w[p.end():]) and not _SOFT_REST.match(w[p.end():]):
        return _simple(w)
    m = _PART.match(w)
    if m and len(m.group(1)) > 2 and _V.search(m.group(1)):
        head, tail = m.groups()
        link = re.match(r"^(.{3,}(?:[^s]|ss))s$", head)
        head_out = _respell(link.group(1)) + "s" if link and link.group(1) in _KNOWN_HEADS else _respell(head)
        return head_out + "|" + _lower_stress(_respell(tail))
    return _simple(w)


# Loans that open many compounds and read wrongly when run together with what follows.
_HEAD = re.compile(r"^(energie|strategie|politie|provincie|familie|premie|studie|controle|milieu|initiatief|auto(?!ma|no|ri|bi|cr|di|ch)|bureau|machine|programma|muziek|station"
                   r"|miljoen|chocolade|parlement|industrie|economie|crisis|visserij|asiel|vrede|proces|commissie|informatie|voetbal|computer|internet|arbeid|gezondheid)"
                   r"(s)?((?:[abcdfghjklmnoprtvwz]|sch|st|sp|sl|sn|sm)[a-zëïéè]{3,}|uur)$")
_KNOWN_HEADS: set[str] = {"land", "leven", "arbeid", "bedrijf", "gezondheid", "veiligheid", "volk", "overheid"}


_READ = [(re.compile(p), out) for p, out in (
    (r"aai", "aːj"), (r"ooi", "oːj"), (r"oei", "uj"), (r"eeuw", "eːw"), (r"ieuw", "iw"), (r"uw(?![aeiou@])", "yw"), (r"ieu", "ijøː"),
    (r"eau", "oː"), (r"aa|á", "aː"), (r"ee|é|ê(?=$)", "eː"), (r"oo|ó", "oː"), (r"uu|ú", "y"), (r"eu", "øː"), (r"ie(?!e)|í", "i"),
    (r"oe", "u"), (r"ui", "œy"), (r"ij|ei", "ɛi"), (r"[ao]uw?(?=$|[^aeiouw@])", "ɑu"), (r"[ao]u", "ɑu"),
    (r"[èê]", "ɛ"), (r"@", "ə"), (r"ɛ", "ɛ"),
    (r"sch(?=$|\|)", "s"), (r"sch", "sx"), (r"ch", "x"), (r"sj", "ʃ"), (r"zj", "ʒ"), (r"tj", "ʧ"), (r"dzj", "ʤ"),
    (r"ng", "ŋ"), (r"nk", "ŋk"), (r"nc(?=[^eiyh@])", "ŋk"), (r"qu", "kʋ"), (r"ph", "f"),
    (r"(?<=ch)th", "th"), (r"th", "t"), (r"cc(?=[eiy@])", "ks"), (r"c(?=[eiyéè@])", "s"), (r"ck?", "k"), (r"x", "ks"), (r"ç", "s"),
    (r"([bdfgklmnprstz])\1", None), (r"w(?=r)", "v"), (r"b", "b"), (r"d", "d"), (r"f", "f"), (r"g", "ɣ"), (r"h", "h"), (r"j", "j"),
    (r"k", "k"), (r"l", "l"), (r"m", "m"), (r"n", "n"), (r"p", "p"), (r"q", "k"), (r"r", "r"), (r"(?<=[^aeiou][aeiouy])s(?=[aeiouy])|(?<=^[aeiou])s(?=[aeiouy])", "z"), (r"s", "s"), (r"t", "t"), (r"v", "v"),
    (r"w", "ʋ"), (r"z", "z"))]
_LONG = {"a": "aː", "e": "eː", "i": "i", "o": "oː", "u": "y", "y": "i"}
_SHORT = {"a": "ɑ", "e": "ɛ", "i": "ɪ", "o": "ɔ", "u": "ʏ", "y": "i"}
_PLAIN = str.maketrans("äëïöüàâìòôùû", "aeiouaaioouu")
_OPEN = re.compile(r"(?:$|\||[bcdfghjklmnprstvwz](?=[aeiouyäëïöüéèê@])|(?:[pbkgfvc][rl]|[td]r|kw|qu|th|ph|sj|zj)(?=[aeiouyéè@])|[aeiouyäëïöü@])", re.I)
_VOICELESS = dict(zip("bdvzɣʒʤɡ", "ptfsxʃʧk", strict=True))
_VOICED = {"p": "b", "t": "d", "k": "ɡ", "f": "v", "s": "z", "x": "ɣ"}
_VOWELS = set("aeoøɑɛɪɔʏəiuyœ")


def _read(s: str) -> list[str]:
    """Respelling to phonemes; "|" stays in place for the voicing step."""
    out: list[str] = []
    low = s.lower()
    i = 0
    while i < len(s):
        mark = "ˈ" if s[i].isupper() else ""
        c = low[i]
        if c in "'|-":
            out += ["|"] if c == "|" else []
            i += 1
            continue
        unit = None
        if c in "aeiouyäëïöüàâìòôùû":
            two = low[i:i + 2]
            if not re.match(_UNIT.split("|[")[0], low[i:]) or (two == "ie" and low[i + 2:i + 3] == "e"):
                b = c.translate(_PLAIN)
                after = low[i + 1:]
                open_ = _OPEN.match(after) and not re.match(r"ch|x", after)
                v = _LONG[b] if open_ else _SHORT[b]
                if b in "iy" and re.match(r"[aeouëéè@]", after):  # radio, sociaal
                    v = "ij" if out and mark or not out or out[-1] not in "stln" else "j"
                elif b == "u" and re.match(r"[aeiëéè@]", after):
                    v = "yʋ"
                elif b == "e" and out and out[-1] == "ː" and c == "ë":
                    v = "jə" if re.match(r"n?$", after) else "eː" if open_ else "ɛ"
                out += list(mark + v)
                i += 1
                continue
        for rx, val in _READ:
            m = rx.match(low, i)
            if m:
                unit = m
                if val is None:
                    val = next(v for r, v in _READ if v and r.fullmatch(m.group(1)))
                out += list(mark + val)
                i = m.end()
                break
        if unit is None:
            i += 1
    return out


def _voice(ph: list[str]) -> list[str]:
    """Final devoicing, voicing agreement inside clusters, no double consonants."""
    seams, flat = set(), []
    for p in ph:
        if p == "|":
            seams.add(len(flat))
        else:
            flat.append(p)
    out = list(flat)
    for k in range(len(out) - 1, -1, -1):
        p = out[k]
        nxt = flat[k + 1] if k + 1 < len(out) else ""
        if p in _VOICELESS and (nxt == "" or k + 1 in seams or (nxt not in _VOWELS and nxt not in "ˈlrʋjwmn")):
            out[k] = _VOICELESS[p]
        if out[k] in _VOICED and out[k + 1:k + 2] in (["b"], ["d"]) and k + 2 < len(flat) and any(q in _VOWELS for q in flat[k + 1:]):
            out[k] = _VOICED[out[k]]
    for k in range(1, len(out)):
        if out[k] in "vzɣ" and out[k - 1] in "ptkfsxʃʧ":
            out[k] = _VOICELESS[out[k]]
    res: list[str] = []
    for p in out:
        if res and p == res[-1] and p not in _VOWELS and p not in "ˈː":
            continue
        res.append(p)
    return res


def word_to_phones(word: str) -> list[str]:
    w = unicodedata.normalize("NFC", word.lower())
    if w in _WEAK:
        return list(_WEAK[w])
    w = "".join(c if re.match(r"[a-zäëïöüéèêáàâíìóòôúùûç']", c) else unicodedata.normalize("NFD", c)[0] for c in w)
    w = re.sub(r"[áíóúàâìòôùû]", lambda m: unicodedata.normalize("NFD", m.group())[0], w)
    w = re.sub("éé|eé|ée", "ee", w)
    w = re.sub(r"[^a-zäëïöüéèêç']", "", w)
    if not w.strip("'"):
        return []
    if not re.search(r"[aeiouyäëïöüéèê]", w):  # abbreviations are spelled out
        names = dict(zip("bcdfghjklmnpqrstvwxz'", "bEE sEE dEE Ef gEE hAA jEE kAA El Em En pEE kUU Er Es tEE vEE wEE Iks zEt |".split(), strict=True))
        return [p for c in w for p in _voice(_read(names[c]))]
    s = _respell(w[:-2]) + "|s" if w.endswith("'s") and w not in _WORDS else _respell(w).replace("'", "")
    if not re.search("[A-ZÈ]", s) and _units(s):
        s = _mark(s, _units(s)[0])
    return _voice(_read(s))


def dutch_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub("[’‘`´]", "'", text)
    text = re.sub("[“”„«»]", '"', text)
    text = re.sub("[—–]", "-", text)
    text = re.sub(r"\s+(?=[,.;:?!…])", "", text)
    text = re.sub(r"(?<=\w)-(?=\w)", " ", text)
    out = []
    for word, digit, other in re.findall(r"((?:'(?=[stn]\b))?[^\W\d_]+(?:'[^\W\d_]+)*)|(\d)|(.)", text, flags=re.S):
        out.append("".join(word_to_phones(word)) if word else digit if digit else other if other in PUNCTUATION else " ")
    return re.sub(r"\s+", " ", "".join(out)).strip()
