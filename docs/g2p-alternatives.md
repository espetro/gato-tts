# Other libraries that turn text into phones

A live list: licence, size and accuracy of the alternatives to our `g2p/`. When you change our packs or find a new library, run the command under the table and add what you learned below. Last read through: 2026-12-27.

## Accuracy, size and licence

Words read wrong per 100 words, lower is better. The five languages are those of tinyg2p's benchmark (502 sentences each from news and Wikipedia). Stress counts too, except in French and for systems that write none (CharsiuG2P and gruut in Spanish, gruut in German, DeepPhonemizer, epitran), which makes their score look better than it is. The Hebrew column comes from another benchmark, heb-g2p-benchmark (249 sentences), and cannot be compared with the others.

<!-- table -->
| | licence of code | licence of data | to ship | Spanish | English | French | German | Mandarin | Hebrew |
|---|---|---|---|---|---|---|---|---|---|
| g2p (this repository) | Apache-2.0 | permissive, listed per pack | engine 176 kB, a language 2 to 1,300 kB | 1.80 | 4.77 | 3.87 | 7.35 | 2.20 | 35.0 |
| tinyg2p | MIT | not named in its README | 5.6 MB for 11 languages | 0.61 | 1.31 | 0.85 | 1.72 | 0.72 |  |
| espeak-ng | GPL-3.0 | GPL-3.0 | 12.7 MB for all | 1.71 | 6.84 | 4.08 | 14.41 | 3.31 | 100.5 |
| goruut | MIT | from WikiPron (ShareAlike) | 96 MB for all | 36.75 | 24.81 | 29.30 | 36.76 | 63.81 | 35.5 |
| epitran | MIT | MIT | 0.3 MB, needs Python | 10.95 |  | 32.84 | 38.50 |  |  |
| gruut | MIT | MIT | 3 to 31 MB per language | 1.89° | 6.06° | 4.29° | 25.18° |  |  |
| CharsiuG2P | MIT | from WikiPron and espeak-ng | 83 MB to 1.2 GB | 10.99° | 12.90° | 6.95° | 33.44° | 19.73° |  |
| misaki | Apache-2.0 | Apache-2.0 | 3.8 MB |  | 3.74° |  |  | 2.77° |  |
| g2p_en | Apache-2.0 | CMUdict (BSD) | 3.1 MB |  | 5.61° |  |  |  |  |
| DeepPhonemizer | MIT | MIT | 30 kB and a model |  | 3.64° |  |  |  |  |
| pypinyin | MIT | MIT | 0.9 MB |  |  |  |  | 2.52° |  |
| g2pM | Apache-2.0 | Apache-2.0 | 1.7 MB |  |  |  |  | 3.56° |  |
| g2pW | Apache-2.0 | Apache-2.0 | 0.3 MB and a model |  |  |  |  | 4.27° |  |
| ReNikud | CC-BY-4.0 | CC-BY-4.0 | 20 MB |  |  |  |  |  | 12.6 |
| Phonikud | CC-BY-4.0 | MIT | not measured |  |  |  |  |  | 22.0 |
| Dicta (DictaBERT) | CC-BY-4.0 | not stated | 1.2 GB |  |  |  |  |  | 44.8 |
<!-- /table -->

Figures with ° are the ones that tinyg2p publishes. The others were run here. For tinyg2p, espeak-ng and epitran our run gave exactly the published figures, so we take the ones with ° as sound. The gruut row is published because its German pack took 8 minutes for one pass here. In the Hebrew column only our row was read by us: the answers of the others come with the benchmark, and its own script scores all of them. An empty cell means that the library does not have the language or nobody measured it. espeak-ng gets more than 100 in Hebrew because extra words count as mistakes too.

Sizes are what a user downloads: the engine or wheel with its data, compressed. Where a cell says "and a model" the model comes on top and we did not measure it. Our packs of the languages in the table, gzipped: Spanish 3 kB, French 9 kB, German 496 kB, English 499 kB, Mandarin 1,020 kB, Hebrew 1,301 kB.

To run it again (`GORUUT` is the path of goruut's program; name only the systems you want):

`cd g2p && GORUUT=<path> python3 test/compare.py <tinyg2p checkout> <heb-g2p-benchmark checkout> ours tinyg2p espeak epitran goruut he`

The script prints and stores totals only (`g2p-alternatives.json`). Do not open the reference readings of either benchmark: whoever writes our rules must not have seen them.

## What the table says

- tinyg2p is more accurate than we are in all five languages. It has 11 languages, we have 26. Our Spanish, French and English read about as well as espeak-ng, Mandarin and German better.
- German is our weakest of the five, at 7.35. tinyg2p makes 1.72.
- In Hebrew, ReNikud (12.6) and Phonikud (22.0) are far ahead of us (35.0). We are level with goruut (35.5) and better than Dicta and Nakdimon. The benchmark writes a stress on short words such as `et` and `ʃel`, where our packs leave it out on purpose. With a stress on them we would be at 30.3; the table keeps the stricter figure.
- goruut also goes from phones back to spelling, the only one here where that works (Epitran has code for it but no usable tables). In our test on 2026-12-27 it got its own reading of a frequent word back to the right spelling for 88% of Spanish, 79% of English, 81% of German, 90% of Dutch and 49% of French words, and for 95%, 81%, 74%, 54% and 48% of rare ones. We leave that direction out: it would need its own rules and tests for every language, and reading text aloud never asks for it.
- goruut covers the most languages of those measured (136 to 142 by its own count) but reads a quarter to two thirds of the words wrong. Some of that is a different notation. We mapped what we saw, but it also reads "de mi" as `be mi`.

- uccharan (1.3.0, Apache-2.0, 73 languages, Rust with Python, JavaScript and C packages, read on 2026-12-27) is not measured here yet. Its npm package unpacks to 18 MB, and most languages add a pack of 8.5 KB to 1.2 MB. It publishes how far it is from espeak-ng, not how often it is right: 0.54% for Spanish, 0.53% for Italian, 0.95% for German, 1.44% for Catalan. Many of its word tables, Catalan and German among them, were built from espeak-ng's output, which we do not do. A few optional packs are ShareAlike.

## Languages that no benchmark of sentences covers

WikiPron has word lists for these. It is ShareAlike, so we use it for totals and for nothing else. Words read right per 100. Each library's letters were first mapped to WikiPron's one by one, with a table learned from the other half of the words. Such a table can swap a sign but not add or drop one, so a habit of notation can still cost a library points:

| | ours | epitran |
|---|---|---|
| Polish | 97.0 | 86.2 |
| Spanish | 89.5 | 75.9 |
| Italian | 83.5 | 55.9 |
| Thai | 82.8 | 48.8 |
| Dutch | 68.7 | 37.5 |
| Vietnamese | 64.2 | 48.0 |
| Catalan | 60.8 | 41.5 |
| Korean | 53.5 | 21.1 |
| Urdu | 52.9 | 9.8 |
| Malayalam | 45.4 | 34.4 |

For Filipino, Indonesian and Malay that method misled us: an earlier version of this page said that Epitran wins there. WikiPron writes a glottal stop before a first vowel in Filipino and a trill where we write a tap, and the figures mostly counted that. With the same notation for both:

| | ours | epitran |
|---|---|---|
| Filipino | 77.1 | 74.2 |
| Malay | 76.8 | 60.7 |
| Malay, e and ə counted as one | 81.9 | 93.5 |
| Malay, also final k as k, final b d g voiced or not, final a as ə or a | 95.3 | 95.0 |
| Indonesian | 76.5 | 75.8 |
| Indonesian, e and ə counted as one | 87.7 | 91.2 |
| Indonesian, also final k as k, final b d g voiced or not | 92.9 | 92.3 |

The spelling of Malay and Indonesian does not show whether e is e or ə, and Epitran does not try to tell them apart. Counting both as one forgives that and leaves three choices of ours that WikiPron often does not share: a final k is a glottal stop, final b, d and g lose their voice, and a final a is ə in Malay. A native speaker still has to say whether we chose well. Without those the two are level. Epitran's files for these languages are plain tables of one sound per letter, with nothing in them for us to take.

## Other libraries, not measured

| | licence | what it is |
|---|---|---|
| [phonemizer](https://github.com/bootphon/phonemizer) | GPL-3.0 | Python front of espeak-ng and others |
| piper-tts | GPL-3.0 since it holds espeak-ng | 34.8 MB wheel, a speech program |
| espeak-ng-rs | MIT or Apache-2.0 code, GPL data | Rust version of espeak-ng. The data is what we would need, and that is GPL |
| [transphone](https://github.com/xinjli/transphone) | MIT | one model for about 7,500 languages, 13% to 31% of phones wrong by its paper |
| [NRC-ILT g2p](https://github.com/NRC-ILT/g2p) | MIT | rule tables, 2.2 MB, mostly Indigenous languages of Canada |
| [ipa-dict](https://github.com/open-dict-data/ipa-dict) | MIT, sources vary by language | word lists only |
| [Phonetisaurus](https://github.com/AdolfVonKleist/Phonetisaurus) | BSD-3-Clause | trains a model from a dictionary, has no languages of its own |

## Benchmarks that others made

| | languages | size | may we use it |
|---|---|---|---|
| tinyg2p `benchmark/` | de en-US en-GB fr es it pt-BR ko zh yue ja | 502 sentences each | to test: part of the text is CC BY-SA |
| [heb-g2p-benchmark](https://github.com/thewh1teagle/heb-g2p-benchmark) | Hebrew | 250 sentences | to test: no licence stated |
| UGTPHON ([2609.27205](https://arxiv.org/abs/2609.27205)) | en vi ko, text as users type it | 18,373 sentences | English for research only, Vietnamese not commercial, Korean Apache-2.0 |
| WikiPron and the SIGMORPHON tasks | over 100 | words without sentences | to test: ShareAlike |

Papers with their own test sets, which we have not tried: Levantine Arabic ([2610.01427](https://arxiv.org/abs/2610.01427)), Thai ([2608.12814](https://arxiv.org/abs/2608.12814)), Filipino ([2609.09974](https://arxiv.org/abs/2609.09974)), Persian ([2612.06464](https://arxiv.org/abs/2612.06464)), and language models as readers ([2612.22457](https://arxiv.org/abs/2612.22457)).

### What is wrong with them

- The author of tinyg2p made both the model and the benchmark that it wins. Its lead is probably real, but the references follow the conventions that its model learned, and a system with other habits loses points for them.
- Our own scores there are not neutral either: we looked at the totals many times while we wrote the packs, so they flatter us a little.
- The sentences are news and Wikipedia. A voice will read messages, prices, names and abbreviations.
- WikiPron counts one accepted reading per entry, by many hands with many conventions. A score of 60 there can be a good reader with another notation. Look at the order of the systems, not at the number.
- All of them count wrong words the same. Wrong stress on a rare name and a wrong common verb cost one point each, but a listener notices the verb.
- Of our 26 languages, 9 have a benchmark of sentences that we may run. Catalan, Galician, Basque, Polish, Greek, Sicilian, Dutch, Indonesian, Malay, Telugu, Malayalam, Urdu and Darija are among those for which we found none.

### Our own benchmark

So we are making a small one of our own; nobody else seems to have one for all these languages. `g2p/bench/` has the tools and the sentences for all 26. So far one speaker has corrected the Spanish ones: our pack reads 2.5% of 402 words wrong, 0.4% in ordinary sentences, 9.9% in those with numbers and 1.1% in those with names. That counts the open half only.

- 100 sentences per language: 60 ordinary ones (written for this purpose in 11 languages, drawn at random from Common Voice's CC0 sentences in 15), 20 with numbers, dates, prices and abbreviations, 20 with names, loanwords and words with two readings.
- A native speaker corrects our pack's reading of each, in about an hour. Twenty sentences have a mistake we put in, and a sheet counts only if the speaker finds at least 15 of them.
- The score is the share of wrong words and the share of different words that were wrong at least once. It prints totals only, and half of the sentences stay sealed until a release.
- Sentences and readings are CC0, so that the authors of other libraries can run them and object.
