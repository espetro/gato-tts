"""Rule-based Indonesian text to IPA.

Own code, no espeak-ng (GPL) and no dictionary data. Spelling gives every sound
but one: e is either ə or e. Prefixes have ə, the last syllable of a root has e,
loanwords have e, and `_E_ROOTS` lists the common roots the rules get wrong. A
model learns this converter's conventions, so training and inference must use
this same module. No torch or package imports.

Conventions: standard Indonesian, broad phonemic. Final k is ʔ and final b d g
lose their voice. Two a's in a row have ʔ between them. The stress mark sits right
before the vowel of the second-to-last syllable, or the last one if that is ə.
Digits and punctuation pass through: numbers are the verbalizer's job.
"""

from __future__ import annotations

import re
import unicodedata

PUNCTUATION = " .,;:?!¿¡-\"'…%$€"
PHONEMES = "a e ə i o u j w p b t d k ɡ ʔ f s z ʃ x h ʧ ʤ m n ɲ ŋ l r ɾ ˈ".split()

_VOWELS = "aeiouéə"
_TWO = {"ng": "ŋ", "ny": "ɲ", "sy": "ʃ", "sh": "ʃ", "kh": "x", "ch": "ʧ", "ph": "f", "th": "t", "ck": "k"}
_ONE = {"b": "b", "c": "ʧ", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
        "p": "p", "q": "k", "s": "s", "t": "t", "v": "f", "w": "w", "x": "ks", "y": "j", "z": "z", "'": "ʔ"}
_LETTER_NAMES = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "a bé cé dé é éf gé ha i jé ka él ém én o pé ki ér és té u fé wé éks yé zét").split(), strict=True))
_WORDS = {"the": "de", "and": "én", "new": "nyu", "yg": "yang", "dgn": "dengan"}  # common foreign words and short forms
_UNSTRESSED = set("di ke dan yang dari pada untuk dengan atau si para per".split())

# Roots whose e is not ə although no rule says so; é marks it, a plain e is ə.
_E_ROOTS = """
 mérah méja désa bésok ésok béda séhat péndék sepéda keréta geréja pésta énak sépak léwat léhér ékor bébas déwan déwa
 déwi déwasa séwa sémi séri hémat remaja lébar témbok témbak séndok bendéra jendéla mentéga béla mérek kéju péta péna
 péntas pénsil télat kécap kémah keméja lésu bélok bébék hébat héwan jéjér jénggot lélé lémpar lélang mélodi médali
 mémang nékat pendéta pérak répot rékan rékam réla réda sébar sérét sétan témpé témpo ténis ténda téngok tétés térong
 débat déret émbér éncér énténg éjék éja géléng génténg gésék génre légenda léntéra ségel sérsan beréng merdéka meréka
 bénsin béton bérés béo bécak jérman jénderal jéndral éropa amérika swédia indonésia méksiko ménu météor métodé méter
 kaméra indépéndén kaméramén
 mésum mémori télepon téléfon télévisi présidén prémiér séntral sénter sénior sékretaris sékrétariat sérius sérial
 séntimeter kilométer réstoran rédaksi réformasi réferénsi réputasi républik résép rél rélasi réalitas rékor rékréasi
 énérgi élémén élit émosi épisodé éra és étika étnis ékspor éksperimén ékonomi ékologi ékstra éfék éféktif édisi édit
 déposito désain désémber détail défisit démo démokrat démokrasi départemén députi diréktur dékan dékade délta désis
 génerasi génerik génetik géometri géografi gélatin céko céndéra hérbal héro hélikopter hérmes idéal idéntitas idéntik
 inténsif intérnét insidén instrumén kaféin karét kafé komédi komité komérsial kompléks konférénsi konséntrasi
 konsép konsér kontéks kongrés koréa koréksi koléksi korésponden kolésterol lénsa lésbian libéral lémbér matéri
 matématika mékanik mékanisme médis média médium méga mésjid mérk migrén modérn modél momén monumén nétral négatif
 novémber objék orkéstra oténtik parlemén patén pédal pélikan péntagon période pérsia pérsonél pérspektif planét
 poténsi prédiksi prémium préstasi proséntase prosés protés protéin réaksi réaktor régional régu rémaja réséptor
 réspons résolusi révolusi séktor sélébriti séminar sénat sénator sékuel séks sérum sési sérvis séssi spésial spésies
 spésifik suksés supérmarkét skéma téater téknik téknis téknologi téks téma téori térapi términal térmos tésis
 trén téléskop univérsal univérsitas véktor vérsi vértikal vétéran zébra ténor téras térakota pérnis pérkusi éléktrik
 éléktronik ékspansi éksklusif éksprés ékspor éksis ékspedisi évakuasi évaluasi évolusi réklame rékening rénovasi
 réproduksi réspék rétorika féderal féderasi fénomena féstival fémınin gén génre génus génius kénnédy bénua léréng
 nénék kakék célah pélak pénak bélé réwél réwel cérét dédikasi séni_ pésimis péntil bénténg méwah pélét pésék béngkok
 béngkel béngkak bélang_ séng gérobak_ hékto léngah léngkung_ léngkéng léndir_ lénsa lépéh lét ngobrol ogah pélor
 péséng répéh réyot sémpoyong sémpréng séok sérong téko témbang tébet toréh wédang péndopo séngkéta senggol_ wéwénang
 séléksi kérén lécét léngsér mélék néndang mérem ngérém rém rékaman gém gélandang_ késéhatan kétimun_ konkrét diskrét
 pérsépsi réséptif aspék apél intélijén profésor profésional konsékuénsi séksi sékte sékutu_ sérat_ kelénténg métro
 météorologi mésin_ létnan jénazah kolonél léver lévél médan énsiklopedi héktar hém hélm karéta sénsus dén bégitu_
 sén konsérvatif altérnatif ritél prosédur présiden prakték objéktif subjék subjéktif kontémporér kréatif kréasi sérbia
 kariér krédit métropolitan bonéka tosérba aréna primér mistéri opéra début téoréma akadémik éspéranto satélit galéri
 minéral katégori intérior régulér métal intéléktual baktéri énzim rékayasa skénario argéntina swéter éstonia péron
 métodis atlétik éspérantis éléktoral glétser pérforasi éksponénsial makédonia ékonom légiun mékanis mékanika artéri
 désainer émail héran éndémik méridian strobéri modérat prosésor énsiklopédia torpédo génder homoséksual artiléri
 liniér yésus manajér karéna meréka
 telah belah lelah kena kenal pesan sesal kemis selah letak lepas dengar benar besar kelas tepat cepat dekat jelas keras
"""
_E = {}
for _w in _E_ROOTS.split():
    if not _w.endswith("_"):
        _w = _w.replace("ı", "i")
        _E[_w.replace("é", "e")] = _w

_PREFIX = re.compile(r"(?:(?:se|ke|di|ku|kau)?(?:member|memper|menge|mem|men|meng|meny|me|di|ber|be|ter|te|per|pember|pem|"
                     r"pen|peng|peny|pel|pe|se|ke|nge)?|keber|kese|kete|keter|seke|sepe|sepeng|sepen|sepem|berke|berpe|"
                     r"berpen|berpeng|menye|penye|dise|dike|diper|diber|teper|penge)")
_SUFFIX = re.compile(r"(?:kan|an|i|wan|wati|isasi)?(?:ku|mu|nya)?(?:lah|kah|pun|tah)?")
_NASAL = {"m": "p", "n": "t", "ng": "k", "ny": "s"}
_LOAN = re.compile(r"(?:[aeiou]nsi|[^t]asi|[lrntk]asi|[aeio][kp]?si|usi|isme|itas|logi|grafi|nomi|istik|ional|tif|sif|torium|"
                   r"ium|ektor|ektur|iter|atis|oid|ika|ium|eum|gram|metri|sfer|fon|skop|[fvx].*)$")
_DIPHTHONG = re.compile(r"(?:[pm]akai|nilai|capai|sampai|nyampai|ramai|lantai|pantai|sungai|lesai|belai|cerai|bagai|rantai|"
                        r"lambai|damai|santai|andai|tunai|balai|untai|(?<!c)intai|urai|tirai|semai|nyemai|(?<!c)tuai|nuai)$")
_CLITIC = r"(?=(?:kan|an|nya|lah|kah|ku|mu|pun)*$)"


def _splits(w: str):
    """Every way to read w as prefixes + root + endings, longest root first."""
    out = []
    for i in range(0, min(len(w), 9)):
        pre = w[:i]
        if not _PREFIX.fullmatch(pre):
            continue
        for j in range(len(w), max(i + 1, len(w) - 10) - 1, -1):
            if _SUFFIX.fullmatch(w[j:]):
                out.append((i, j))
    return sorted(out, key=lambda x: (x[0] - x[1], x[0]))


def _mark_e(w: str) -> str:
    """Write é where e is not ə."""
    if "e" not in w or "é" in w:
        return w
    splits = _splits(w)
    for i, j in splits:
        root = w[i:j]
        if root in _E:
            return w[:i] + _E[root] + w[j:]
        if w[:i].endswith(("me", "pe")):  # menyewa is meny + sewa
            for nasal, first in _NASAL.items():
                known = _E.get(first + root[len(nasal):])
                if root.startswith(nasal) and known:
                    return w[:i] + nasal + known[1:] + w[j:]
    # The reading with the most affixes that leaves a root of two syllables.
    i, j = 0, len(w)
    for a, b in splits:
        if len(re.findall("[aeiou]+", w[a:b])) >= 2 and b - a >= 4 and (a - b) >= (i - j):
            i, j = a, b
    if _LOAN.search(w[i:]) and not re.match(r"(?:me[mn]|ber|ter|se|ke)", w[:i] or w):
        return w[:i] + w[i:].replace("e", "é")
    root = w[i:j]
    root = re.sub(r"e(?=[aou])", "é", root) if not re.match(r"(?:se|ke|be)[aou]", root) else root
    root = re.sub(r"e(?!r$)(?=[^aeiou]*$)", "é", root)  # last syllable
    return w[:i] + root + w[j:]


def _normalize(word: str) -> str:
    out = []
    for c in unicodedata.normalize("NFC", word.lower().replace("’", "'")):
        out.append(c if c == "é" or c.isascii() else unicodedata.normalize("NFD", c)[0])
    return "".join(c for c in out if "a" <= c <= "z" or c in "é'").strip("'")


def word_to_ipa(word: str) -> str:
    w = _normalize(word)
    w = _WORDS.get(w) or re.sub(r"(?<!^s)(?<!^k)ee", "i", w).replace("oo", "u")  # names: Lee, Moore
    if not w:
        return ""
    if not any(c in "aeiouyé" for c in w) or (len(w) == 1 and w not in "aeiou") or (len(word) > 1 and word.isupper() and len(w) < 4):
        return " ".join(word_to_ipa(_LETTER_NAMES[c]) for c in w if c in _LETTER_NAMES) if len(w) > 1 else _sounds(_LETTER_NAMES.get(w, w))
    return _sounds("per" if w == "per" else w if w in ("ke", "se") else _mark_e(w), stress=w not in _UNSTRESSED)


def _sounds(w: str, stress: bool = True) -> str:
    hiatus = re.match(r"(?:me|di).*ai(?:nya|lah|kah|ku|mu)?$", w) and not _DIPHTHONG.search(re.sub(r"(?:nya|lah|kah|ku|mu)$", "", w).replace("é", "e"))
    if not hiatus:
        w = re.sub("ai" + _CLITIC, "aY", w)
    w = re.sub("au" + _CLITIC, "aW", w)
    w = re.sub("oi$", "oY", re.sub("[eé]i$", "éY", re.sub(r"^au(?=[^aeiou])", "aW", w)))
    w = w.replace("ngg", "ŋg").replace("nny", "nɲ")
    w = re.sub(r"kk(?=an(?:nya|lah|kah|ku|mu)?$)", "ʔk", w)  # masuk + kan
    w = re.sub(r"n(?=k(?:an|ah)(?:nya|lah|kah|ku|mu)?$)", "N", w) if len(w) > 6 else w  # main + kan
    w = re.sub(r"([bcdfgjklmnpqrstvwxyz])\1", r"\1", w)
    w = re.sub(r"(?<!n)k(?=(?:nya|lah|kah|ku|mu|pun)?$)", "ʔ", w) if len(w) > 2 else w
    w = re.sub(r"[bdg](?=(?:nya|lah|kah|ku|mu|pun)?$)", lambda m: {"b": "p", "d": "t", "g": "k"}[m[0]]
               if not w[: m.start()].endswith("n") or m[0] != "g" else m[0], w)
    w = w.replace("aa", "aʔa")
    phones, nuclei, i = [], [], 0
    while i < len(w):
        c, two = w[i], w[i:i + 2]
        if c in _VOWELS:
            nuclei.append(len(phones))
            phones.append({"e": "ə", "é": "e"}.get(c, c))
        elif c in "YW":
            phones.append({"Y": "j", "W": "w"}[c])
        elif two in _TWO:
            phones.append(_TWO[two])
            i += 1
        elif c == "N":
            phones.append("n")
        elif c == "n" and w[i + 1:i + 2] in ("k", "q", "g"):
            phones.append("ŋ")
        elif c == "r":
            phones.append("ɾ" if i else "r")
        elif c == "y" and w[i + 1:i + 2] not in tuple(_VOWELS):  # names: Henry
            nuclei.append(len(phones))
            phones.append("i")
        elif c == "x" and not i:
            phones.append("s")
        else:
            phones.append(_ONE.get(c, c))
        i += 1
    if stress and nuclei:
        at = nuclei[-2] if len(nuclei) > 1 and phones[nuclei[-2]] != "ə" else nuclei[-1]
        phones.insert(at, "ˈ")
    return "".join(phones)


def indonesian_to_ipa(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[“”„«»]", '"', text).replace("‘", "'")
    text = re.sub(r"\s*[–—]\s*|\s+-\s+", ", ", text)
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", text)  # toko-toko
    out = re.sub(r"[^\W\d_]+(?:['’][^\W\d_]+)*", lambda m: word_to_ipa(m[0]), text)
    out = "".join(c for c in out if c in PUNCTUATION or c.isdigit() or c in PHONEMES)
    return re.sub(r"\s+([.,;:?!])", r"\1", re.sub(r"\s+", " ", out)).strip()
