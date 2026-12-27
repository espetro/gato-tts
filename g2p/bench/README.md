# Benchmark

A hundred sentences per language, with the readings of a native speaker. It exists because most benchmarks for text to phonemes test single dictionary words, have readings from a program, or have a licence we cannot use, and 13 of our languages have none at all.

- `sentences/<language>.txt`: 60 ordinary sentences, 20 with numbers, dates, prices and abbreviations, 20 with names, loanwords and words that have two readings. We chose them before looking at how any program reads them. They are free of rights (CC0 1.0).
  - Under `[everyday]` we wrote the 60 ordinary sentences ourselves: ary, ca, de, en, es, eu, fr, it, ms, pt, scn.
  - Under `[drawn]` they are a random draw from the sentences people gave to Common Voice (CC0 1.0): ar, el, gl, he, id, ko, ml, nl, pl, te, th, tl, ur, vi, zh. We took 72 and left out the 12 that were most broken, vulgar or about living politicians. The style differs by language: speeches for Dutch, an old children's novel for Greek, poems for Vietnamese. So compare programs within a language, not one language with another. Some of our word lists count words in the same collection, which helps our packs a little with common words.
- `readings/<language>.tsv`: the sentence's name and its reading as the speaker left it, also CC0 1.0. So far: Spanish, all hundred sentences, by one speaker who found 18 of 20 mistakes. That speaker told us that centuries in Roman numerals and prices with two decimals were read wrongly, and we then changed the rules for them, so later Spanish figures for numbers are a little too good.

## How a language gets its readings

1. The speaker opens [phonebench](../../phonebench/README.md), listens to each sentence and corrects the words that are wrong. It shows 40 of the sentences, always the same ones, about half of them sealed. One sentence in five gets a wrong sound on purpose. The app says so, but not where. If a number or name is read wrongly, the speaker types how it is said, and our pack finds the symbols.
2. At the end the app says how many of our mistakes the speaker found and saves a file. Under three in four it offers a second look: the corrections stay, the mistakes are new.
3. `python bench/take.py <answers.tsv>` prints the same count and the speaker's note, and writes the readings. Under three in four it writes nothing.

The first sheets were single pages made by `bench/sheet.py` and spoken by espeak-ng through `bench/listen.py`. Their answers need the list of our mistakes as well: `python bench/take.py <answers.tsv> <page.html.planted.json>`. With `--again <readings.tsv>` the corrected readings go to a file from which phonebench starts a second look. espeak-ng has no Italian or Catalan voice without changed sounds, and speakers missed more with it, mostly weak vowels and word endings. The pages stay for languages without a phonebench voice (`sheet.py --all` has every sentence).

`python bench/test_bench.py` tests these steps. They need Python with `wasmtime`, like `py/`.

## Scoring

`python bench/score.py <language>` scores our pack, and `--lines <file>` any other program, from a file with its reading of each sentence. It prints the share of wrong words, of different words that were wrong at least once, without stress, and in a broad notation that ignores habits such as `ts` for `ʦ`. Compare other programs in the broad notation. In Chinese, Thai and Vietnamese the words are syllables, because every program joins them its own way. The broad notation leaves out tones, since programs write them in different ways, so look at both figures there.

It prints totals only, because whoever writes rules should not learn which words are wrong. For the same reason half of the sentences are sealed: they count only with `--release`, once per release.

## What it cannot tell

The speaker corrects our reading instead of writing one from nothing. That makes a short page enough, but where two readings are fine, ours stays, so the score favours us a little over other programs. The planted mistakes measure the rest of this effect: a speaker who finds 18 of 20 leaves about a tenth of our mistakes in.
