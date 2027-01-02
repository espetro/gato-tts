# gato-g2p

Turns text into phones. G2P stands for grapheme-to-phoneme: from written letters to speech sounds. One WASM file (0.46 MB, 0.17 MB gzipped) reads every language, and each language is a pack built from text files. A language is only data: the engine names none, so a new one needs no change to its code unless it asks for a kind of rule that no language has needed yet. Everything is ours or permissively licensed; there is no GPL or ShareAlike data in it. Where the data comes from, and what was turned down and why: `SOURCES.md`.

## Use

Every binding has the same two steps: load the engine with a pack, then turn text into phones.

| Where | Binding | Engine |
|---|---|---|
| Browser, Node | `src/g2p.ts`, web standards only | `dist/g2p.wasm` |
| Python | `py/gato_g2p.py` | `dist/g2p.wasm` with the package `wasmtime`, or the native library with nothing else |
| C and anything that calls C | `dist/g2p.h` | `dist/libg2p.dylib` or `.so`, 0.65 MB, from `engine/build.sh native` |

The native library is tested on macOS (arm64) and Linux (x86_64). `test/native.py` checks that it reads every pack as the WASM file does.

Try a language from the shell, with text on stdin:

`echo "Hola, són les 3" | uv run --with wasmtime test/say.py ca`

The engine needs WASM SIMD, which browsers have had since 2021 (Safari since 2023).

How it compares with other libraries, with their licences and sizes: `../docs/g2p-alternatives.md`.

`dist/<language>.NOTICE` has the credits and licence texts that must go with a pack and with `g2p.wasm`. Ship it beside them.

## Languages

| How it reads | Languages |
|---|---|
| Rules, with exceptions where spelling is irregular | Spanish, Catalan, Galician, Basque, Portuguese, Italian, French, Sicilian, Polish, Greek, Korean, Vietnamese, Indonesian, Malay, Filipino, Telugu, Malayalam |
| A small net, a table of exceptions and rules | English, German, Dutch, Urdu, Darija |
| Splits text into words with a word list, then reads them | Mandarin, Thai |
| A net that reads whole sentences, because vowels are not written | Hebrew, Arabic |

All of them read numbers. Most packs are drafts: they agree with our converters or score well on lists of words, but no native speaker has read their output. Spanish is the first that a speaker has corrected (`bench/README.md`). `status` in `pack.toml` says which. Have a speaker read a sample before you train a voice on a draft, since a voice learns the mistakes of its pack.

## A pack

- `rules.txt`: spelling rules, sounds, stress, word lists and examples. An example after `|` must hold or the build fails.
- `pack.toml`: dialect, phones, and the source and licence of everything used. The build refuses a licence that is missing or not on its list. `text` names a file in `licences/` for licences that ask for their text to be passed on, and `credit` is the line that a source asks for.
- `numbers.txt`: number rules in the notation of CLDR. The `[numbers]` section of `rules.txt` says which of them to use for years, ordinals, decimals, units, clock times, dates and fractions. `price = sign last` says 3,75 € as "three euros seventy-five", `decimals = pairs` reads two decimals as one number, and `roman-after` and `roman-before` list the words beside which Roman numerals are numbers (`siglo XX`).
  - `after <words> = %set` picks the set by the word before a number (`las` asks for the feminine in Spanish).
  - `time = %hour|join|%minute|zero` reads `21:30`, `time-h = yes` also reads `9h30` and `23.59 h`, and `time-after <words>` does so after those words. `date = %day|join|%year` reads `03/05/2027` and `2027-05-03`, with the twelve names in a `months` line above it.
  - `spell @ = word` says the marks of email and web addresses. A longer entry is an abbreviation (`spell dr. = doctor`, `spell c/ = carrer`), the ending of a domain (`spell .com = punt com`), or letters in an address that are read their own way (`spell pdf = pe de efa`). `fraction 4 = %set one|more` reads `3/4`.
  - `name p = pé` names a letter, and words in capitals without a vowel are then spelled (`PSC`). `capitals dni ue = spelled` lists others to spell, and `capitals ccoo = comissions obreres` says what to read instead. Words such as `OTAN` stay words.
  - A unit or cent with four forms, `one|few|many|fraction`, follows the Polish rule for plurals.
- `exceptions.tsv`: words that the rules or the net read wrong, with their phones.
- `lexicon.tsv`: words with a price, to split text that has no spaces.
- `net.json`, `net.bin`: a net that `training/tag.py` trained, stored in 8 bits, and `sample.tsv` with what it answered in training. The engine must repeat those answers.
- `words.txt`: words to compare the engine with the interpreter in `py/gato_rules.py`. They say nothing about whether the pronunciation is right.
- `frozen.tsv`: output of a Python converter in `training/` that voices were trained on, which the pack must repeat: Spanish, Catalan, Galician, Basque and Polish. `test/freeze.py` writes it; when a converter changes, freeze again and change the pack.

## Writing rules

- `[text]` prepares the raw text. `replace a = b` changes letters before anything else, and `U+0C4D` names a character that is hard to type. `signs` lists the characters inside words that are not letters.
- `[rules]` run from top to bottom: `from -> to / left_right`. `#` is the word edge (one per rule) and `<V>` is a set, `<V>*` any number of its letters. `0 -> x / a_b` puts in a letter and `x -> 0` takes one out. A rule sees what earlier rules wrote, so if `e` became `{@}`, the context has to say `{@}`.
- `{name}` is a private letter. Use one when a spelling needs a sound that no plain letter has. A rule cannot turn one letter into two; give the pair a private letter and two sounds.
- `[sounds]` gives each letter its phones, and after `/` its phones under stress.
- `[stress]` gives the default place and the endings that move it. `accent` lists the letters that carry it; the last one in a word wins. With `none`, only written accents are stressed.
- `[words]` lists whole words, as phones or as `@another spelling`. `[unstressed]` lists words without stress, and `[letters]` the names of letters.
- `[links]` changes sounds between words, and `[after]` has rules on the finished phones of the words between two marks. `[line]` has rules on the whole text once it is read, marks included, so they also see across a hyphen or an apostrophe.
- `[split]` belongs to `lexicon.tsv`.
- `[tests]` and `[texts]` hold more examples: words, and whole sentences.
- `extends = "id"` in `pack.toml` starts from another pack, as Malay does from Indonesian. `ca-kitten`, `gl-kitten` and `eu-kitten` only change the symbols, to those that our Kitten TTS 2 voices were trained on; `test/freeze_kitten.py` writes what they must repeat.
- Indic scripts: the engine drops combining signs, so `[text]` turns each vowel sign into a full letter after the marker `ꞏ`. See `packs/te/rules.txt`.

`py/gato_rules.py` is a plain interpreter that defines what the rules mean. The engine in `engine/` ([Blood](https://blood-lang.org/)) must agree with it on every word of `words.txt`.

## Adding a language

1. Write `pack.toml` and `rules.txt`, and take `numbers.txt` from CLDR with `py/gato_cldr.py` if its rules are right for the language.
2. Is the spelling regular? Then stop at rules and exceptions. `data/teach.py` finds exceptions if there is a converter to learn from.
3. If not, write a script like those in `data/` that makes a table with one label per letter from permissive data, train with `training/tag.py`, and let `data/exceptions.py` list the frequent words that the net gets wrong.
4. Compare with data that was not used to build the pack, and look at totals only, or the score stops meaning anything. ShareAlike lists such as WikiPron may be used here and nowhere else.
5. Have a native speaker read a sample.

A pack should stay under 100 kB compressed with regular spelling, 500 kB with a net or many exceptions, and 1.5 MB for Mandarin, Thai and Hebrew.

## Build and test

The engine is written in Blood 0.0.24 without any package. `engine/unicode.py` writes its Unicode tables.

Language authors need neither compiler, only `dist/g2p.wasm`. To build it, install Blood 0.0.24 and Clang 16 or later with `wasm-ld`, then run `engine/build.sh`. Then `uv run --python 3.13 py/gato_build.py <languages>` builds packs (all of them without a name), and `uv run --python 3.13 --with wasmtime --with pytest --with pytest-xdist --with num2words python -m pytest -n 4 test` tests them (`num2words` is a second opinion on number readings, used by tests only); `-k "[es]"` tests one language. `pnpm test` covers `src/g2p.ts`, the binding for browsers, and needs `dist/es.pack`.

## Review sheets

`review/make.py <language> <text file, one sentence per line> <out.html> [espeak-ng voice]` writes one web page for a speaker of the language: words, sentences and numbers with the reading of the pack, buttons for right, wrong and not sure, and room for notes. The page works offline and saves the answers to a file. With a voice, half of the words are ones that espeak-ng reads differently. The page does not mark them and never shows the other reading. The script needs Python with `wasmtime`, like `py/`.

`bench/` has our own benchmark: a hundred sentences per language that a native speaker corrects on a similar page. `bench/README.md` says how.

## Known differences from the Python converters

`test/known.tsv` lists the frozen inputs that differ, with the pack's answer.

- Spanish: `8:45` is read with `y` between hour and minutes (`las ocho y cuarenta y cinco`).
- Basque: n does not become m across a hyphen (`bikain-bikaina`).
- Polish: letter names do not change each other's voicing (`tzw`), and `z` before a spelled word keeps its space (`z km`).
- Three equal letters are read as one: `viii` is read as `vi`. Roman numerals have to be written out before this step.
- In Catalan `-vos` the Python converter leaves a `v`, which is not one of its phones. The pack says `b`.
- Catalan words without a vowel letter (`dvd`) are read as bare consonants, as in Python, but do not voice a final s before the next word.
