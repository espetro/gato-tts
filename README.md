<p align="center">
  <img src="assets/logo.svg" alt="GatoTTS" width="280">
</p>

<h1 align="center">GatoTTS</h1>

<p align="center"><b>Tiny voices for the languages that big releases skip.</b><br>
Text to speech in Catalan, Basque, Galician, Polish and Dutch. 5 MB per language, no GPU, no server.</p>

<p align="center">
  <a href="https://huggingface.co/spaces/espetro/gato-tts-demo"><img src="https://img.shields.io/badge/Demo-try%20it%20in%20your%20browser-orange" alt="Demo"></a>
  <a href="https://huggingface.co/espetro"><img src="https://img.shields.io/badge/Models-Hugging%20Face-yellow" alt="Models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="Apache-2.0"></a>
  <a href="https://github.com/espetro/gato-tts/actions/workflows/g2p.yml"><img src="https://github.com/espetro/gato-tts/actions/workflows/g2p.yml/badge.svg" alt="CI"></a>
</p>

**[Try the voices in your browser](https://huggingface.co/spaces/espetro/gato-tts-demo).** The page downloads one 5 MB file and speaks on your own machine. Your text goes nowhere.

- **Small.** A whole language fits in 5 MB, about a twelfth of a Piper voice.
- **Fast on a plain CPU.** One thread of an Apple M4 makes 7 seconds of speech in about one.
- **Runs where ONNX runs.** Desktop, phone, browser or a small Linux board. No PyTorch and no espeak-ng.
- **Free to ship.** Code and weights are Apache-2.0, trained only on speech whose licence allows it. [Every source is listed](docs/data.md).

## Voices

| Language | Download | Size | Words wrong, female / male | Human recordings | Piper, 63 MB |
|---|---|---|---|---|---|
| Catalan | [gato-tts-ca](https://huggingface.co/espetro/gato-tts-ca) | 5 MB | 20.8% / 20.3% | 17.3% | 18.6% |
| Basque | [gato-tts-eu](https://huggingface.co/espetro/gato-tts-eu) | 5 MB | 39.0% / 41.4% | 35.2% | 32.4% |
| Galician | [gato-tts-gl](https://huggingface.co/espetro/gato-tts-gl) | 5 MB | 19.0% / 23.4% | 18.2% | no voice |
| Polish | [gato-tts-pl](https://huggingface.co/espetro/gato-tts-pl) | 5 MB | 5.0% / 4.0% | 7.0% | 2.9% |
| Dutch | [gato-tts-nl](https://huggingface.co/espetro/gato-tts-nl) | 5 MB | 11.9% / 16.2% | 4.4% | 3.8% |

A speech recogniser writes down 100 sentences and we count its mistakes, so lower is better. It mishears people too, which is what the human column shows. [How we measured, how natural the voices sound, and how they compare with other open and commercial systems](docs/results.md).

These are early releases. You can understand them, but they still sound synthetic, the rhythm is flatter than a person's, digits must be written as words, and no native speaker has reviewed them yet. If you speak one of these languages, [tell us what sounds wrong](https://github.com/espetro/gato-tts/issues).

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
uvx hf download espetro/gato-tts-ca --local-dir gato-tts-ca
cd gato-tts-ca
uv run --python 3.13 --with onnxruntime --with numpy tts.py "Bon dia, com estàs?" hello.wav --voice female
```

Or from Python, inside that folder:

```python
from tts import TTS

audio = TTS().speak("Bon dia, com estàs?", voice="male")  # numpy samples at 24 kHz
```

There is no package to install yet. The folder you download has everything: the model, the voices, the pronunciation rules and a 70-line script.

## Use it on your platform

| Platform | Runtime | State |
|---|---|---|
| macOS, Linux, Windows | ONNX Runtime for Python, Node, C, C++, C#, Java or Rust | Works on macOS, others should |
| Browser | ONNX Runtime Web | Works, see [`demo/`](demo) |
| iOS, Android | ONNX Runtime Mobile | Not tried yet |
| Raspberry Pi and similar | ONNX Runtime for arm64 | Not tried yet |
| Custom chips | Standard ONNX operators, no extensions | [What to watch for](docs/running.md#custom-chips-and-small-devices) |

[`docs/running.md`](docs/running.md) has the exact inputs and outputs, so a port needs that page and one short script.

## Text to phonemes for 26 languages

The voices read phonemes, not letters. [`g2p/`](g2p/README.md) is our engine for that step: one 176 kB WASM file (gzipped) plus a data pack per language, from 2 kB to 1.3 MB, for browsers, Node, Python and C. You can use it with other speech models too. It has no GPL code or data, and [this is how it compares with the alternatives](docs/g2p-alternatives.md).

The published voices still carry their own converters, because a voice only understands the phonemes it was trained on. The [known differences](g2p/README.md#known-differences-from-the-python-converters) are listed.

Spanish is the only pack that a native speaker has corrected. Treat the others as drafts, and use [`phonebench/`](phonebench/README.md), our review app, to correct them.

## Train your own language

One Mac and 14 to 24 hours of open recordings per language were enough. We fine-tune [Kitten TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) and publish the whole recipe:

- [How the voices are made](docs/training.md), with the commands, what worked and what didn't
- [Where the data comes from](docs/data.md) and how we clean it
- [`training/pico/`](training/pico), the code
- [Adding a language to the text-to-phoneme engine](g2p/README.md#adding-a-language)

## Licence and credits

Apache-2.0 for the code and the weights. The voices are modified versions of [Kitten TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) by KittenML, also Apache-2.0. This project is not affiliated with KittenML.

The speech comes from the volunteers of [Mozilla Common Voice](https://commonvoice.mozilla.org) (CC0), [The MC Speech Dataset](https://huggingface.co/datasets/czyzi0/the-mc-speech-dataset) (CC0) and [CRPIH_UVigo-GL-Voices](https://doi.org/10.5281/zenodo.8027725) by CRPIH and the University of Vigo (CC BY 4.0). The word lists behind the language packs are credited in [`g2p/SOURCES.md`](g2p/SOURCES.md).
