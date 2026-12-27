# GatoTTS

Small text-to-speech voices that run on a CPU and in the browser, and the engine that turns text into phonemes for them.

| Folder | What it is |
|---|---|
| [`g2p/`](g2p/README.md) | Text to phonemes for 26 languages: one engine (176 kB gzipped) and a data pack per language, from 2 kB to 1.3 MB. For browsers, Node, Python and C |
| [`phonebench/`](phonebench/README.md) | A web app in which native speakers listen to our readings and correct them |
| [`training/`](training) | The rule converters that voices were trained on, and the trainer for the small nets in some packs |
| [`docs/g2p-alternatives.md`](docs/g2p-alternatives.md) | How the engine compares with other libraries: accuracy, size, licence |

The voices are on Hugging Face as [`espetro/gato-tts-<language>`](https://huggingface.co/espetro). Their training code will follow in this repository.

## Phonemes and voices

A voice only understands the phonemes it was trained on. The published Catalan, Basque and Galician voices carry their own converter, so use the one in their package. The packs for those three languages in `g2p/` repeat the converters in `training/`, and the known differences are listed in [`g2p/README.md`](g2p/README.md#known-differences-from-the-python-converters). The Dutch pack was improved after its converter and reads some words differently.

## Status

The engine passes its tests on all 26 languages, but it is not on npm or PyPI yet. Every run of the [workflow](.github/workflows/g2p.yml) attaches the built engine and packs. Spanish is the only language that a native speaker has corrected so far, so treat the other packs as drafts.

To add a language, write a folder of text files in `g2p/packs/`. [Adding a language](g2p/README.md#adding-a-language) has the steps.

## Licence

Apache-2.0. The data in the packs is permissively licensed too, and [`g2p/SOURCES.md`](g2p/SOURCES.md) names every source. Nothing in the packs is GPL or ShareAlike.
