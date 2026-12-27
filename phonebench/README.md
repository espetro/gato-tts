# Phonebench

An app in which native speakers check how a program reads their language aloud. They listen to 40 sentences and correct the words that are wrong. It runs in the browser, on a phone too, and needs no server and no espeak-ng.

- `core/`: the reusable part, for Svelte 5. Rules without a user interface (`sheet.ts`, `ipa.ts`), the state of a session (`session.svelte.ts`), the components, and `voice.ts`, the interface for anything that can say sound symbols.
- `app/`: our app on top of it, with Kitten TTS 2 voices (Apache-2.0) and our Catalan one, run by onnxruntime-web (MIT) in a worker. `notation.ts` turns our symbols into those each voice was trained on. The voices ship the same rules in Python, so a change here belongs there too.

## Running it

It needs Node 24.11 or later, pnpm, uv, and the engine and packs in `g2p/dist`.

```sh
pnpm install
pnpm assets --kitten <dir with the Kitten Pico int4 files> --ca <dir with our Catalan voice>
pnpm dev        # or pnpm build, then pnpm preview
pnpm test && pnpm check
```

`pnpm assets --starts <dir>` adds second looks from readings that `g2p/bench/take.py --again` wrote. Everything it collects goes to `app/public/data`, which is not in git: 34 MB for seven languages, of which a speaker loads about 5 MB and, once, the 15 MB runtime (4 MB compressed).

## Adding a language

It needs a pack, a file of sentences in `g2p/bench/sentences`, and a voice in `VOICES` in `app/scripts/assets.py`. If the voice was trained on other symbols than ours, add a rule to `notation.ts`. For another kind of voice, implement `Voice`.

## What it cannot tell

A voice says the symbols as it learned them, so two close sounds can come out alike. We checked that a wrong sound changes the audio in Spanish, Catalan and English, not that every sound is good in every language. The planted mistakes show what a speaker could hear.
