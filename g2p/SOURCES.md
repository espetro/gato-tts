# Data behind the language packs

Our rule for accepting data: the licence must allow commercial use and must not be copyleft. Attribution is fine. GPL, LGPL, ShareAlike and NonCommercial data stay out of packs, out of net training and out of everything we ship. Data without a clear licence counts as not allowed.

What each pack uses is in its `pack.toml`, and `node src/build.ts` writes the notices to `dist/<language>.NOTICE`. This page adds the reasons, and lists what was turned down so that a decision can be reversed.

## Used

| Data | Licence | Used for | Notes |
|---|---|---|---|
| Own rules, word lists, number rules and the converters in `training/` | Apache-2.0 | all languages | The converters also teach packs: words that a pack reads differently become exceptions (`data/teach.py`). |
| CLDR number rules (`common/rbnf`) | Unicode-3.0 | numbers in most languages | Not for Arabic: several forms there are misspelled, so its rules are ours. |
| Common Voice sentence collection | CC0-1.0 | test words, word counts, some vowelled Arabic, plain Arabic for the net | 38,113 of the Arabic sentences have no vowels. An earlier, larger net of ours added them (`data/label.py`). |
| CMUdict | BSD-2-Clause | English | |
| Viëtor, Deutsches Aussprachewörterbuch, 1921, transcribed as data | CC0-1.0 | German net and exceptions | Old pronunciations are changed to modern ones by our own code. |
| OpenTaal word list 2.20.23 | BSD-3-Clause | Dutch net | Words only. Their pronunciations come from our own `training/ipa_nl.py`. |
| Global Voices v2018q4, through OPUS | CC-BY-4.0 | word counts for Greek, Indonesian, Dutch, Hebrew, Arabic and Urdu | Decides which words get an exception. No text is copied. |
| Phonikud `knesset_nikud_v6` | MIT (dataset card) | Hebrew net | The CC BY 4.0 licence of the project's repository covers only its code, it says. The vowels were written by Dicta's tool, then corrected by the authors. |
| IsraParlTweet | CC-BY-4.0 | text under the Phonikud set | |
| Van Dyck Bible, 1865, vowelled | public domain | Arabic net | |
| MSA-25k sentences | CC-BY-4.0 | Arabic net | Its card says GPT-4o-mini wrote the sentences. If that becomes a problem, train again without it: `data/ar.py`. |
| Aksharantar, Urdu and Hindi | CC-BY-4.0, CC0 | Urdu net | Rows that come from Dakshina are removed (ShareAlike). |
| Darija Open Dataset, commit `4729fa8b05` | MIT | Darija net | Pinned to 2021. Versions from 2024 on are NonCommercial. It asks for a fixed sentence and a link, which the notice has. |
| PyThaiNLP `words_th`, `syllables_th`, `tnc_freq` | CC0-1.0 | Thai words and syllables | Readings are ours. |
| pinyin-data `kMandarin`, `kMandarin_8105` and phrase-pinyin-data `phrase_pinyin.txt` | MIT | Chinese readings | |
| Unihan | Unicode-3.0 | Chinese readings | |
| jieba `dict.txt` | MIT | Chinese word splitting | |
| *Noli Me Tangere*, Tagalog by P. H. Poblete, 1909, Gutenberg 20228 | public domain | Filipino stress and last glottal stops | The book marks accents. Its Spanish spelling is modernised by `data/tl.py`. |
| Good Sicilian in the NLLB, Project Napizia | ODC-By-1.0 | Sicilian words | |
| Multilingual LibriSpeech, Spanish | CC-BY-4.0 | Spanish test words | |

Allowed and looked at, but not needed so far: Britfone (MIT), ClArTTS and the Arabic Speech Corpus of Halabi (CC-BY-4.0), ICU `thaidict` (Unicode-3.0), Wikidata lexemes (CC0, too few pronunciations).

## Turned down

| Data | Reason |
|---|---|
| WikiPron, Wiktionary | ShareAlike. WikiPron only scores finished packs, and rule authors see totals, not entries. |
| CC-CEDICT, phrase-pinyin-data `large_pinyin.txt` | ShareAlike; the second merges the first and zdic, whose terms are unknown. |
| Dakshina | ShareAlike |
| Montreal Forced Aligner dictionaries, Lexique, FestCat | ShareAlike |
| Good Sicilian from WikiMatrix, Project Napizia | Text from Wikipedia, ShareAlike |
| Thai lists of personal names in PyThaiNLP | ShareAlike |
| Morph-it! | ShareAlike and LGPL, and has no stress |
| Tashkeela and everything made from it (Abdou/arabic-tashkeel-dataset, DIA2-Tashkeela-Gold, Fadel's set, the models libtashkeel, CATT and Shakkala) | GPL. Some copies carry a more open licence, but the text under them is Tashkeela's. |
| gruut and Zamia lexicons | LGPL origin |
| espeak-ng | GPL. It may show where a pack disagrees; its answers are never copied. |
| Sadeed (Arabic) | NonCommercial |
| Darija Open Dataset from 2024 on | NonCommercial |
| TigreGotico Portuguese lexicon | NonCommercial, ShareAlike |
| Leipzig Corpora | Licence could not be confirmed on their site. |
| elazarg/hebrew_diacritized, mahwizzzz/urdu-g2p | No licence |
| Phonikud `phonikud-phonemes-data` | The card says only "cc". |
| PyThaiNLP `thai-g2p-v4`, `thai-w2p` | Made from Wiktionary, or origin not stated |
| Roman-Urdu-Parl copies | Copies of a set whose own terms do not cover them |
| vocallab/italian-tts-stress | Terms unclear |
| atlasia/DODa-audio-dataset | Needs an access request |
| tinyg2p language packs | Origin of their data is not stated. Its test files only score finished packs. |
| falabrasil `dicts-br` | Allowed, but written by their own tool; our Portuguese rules did not need it. |
| Gutenberg 27157 | Not the book it was listed as |
