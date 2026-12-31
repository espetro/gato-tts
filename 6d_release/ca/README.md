---
license: apache-2.0
language: [ca]
library_name: onnx
pipeline_tag: text-to-speech
base_model: KittenML/kitten-tts-2-pico
datasets: [xaviviro/common_voice_16_1_ca_up_5]
tags: [text-to-speech, onnx, on-device]
---
# gato-tts-ca: Catalan text to speech, 5.1 MB

An early Catalan (Central accent) checkpoint, made by fine-tuning the Spanish Kitten TTS 2 Pico. It is a reference to improve on, not a finished product.

Two voices, `female` and `male`, 24 kHz, runs on CPU. How each voice sounds comes from two of Kitten's Spanish voices, averaged. Its rhythm and melody are an average of our Catalan volunteers. It copies nobody in particular.

## Listen

Bon dia, com estàs?

female <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/female-1.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/male-1.wav"></audio>

Avui fa molt bon temps i anirem a passejar per la platja.

female <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/female-2.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/male-2.wav"></audio>

La ciutat de Girona té un barri antic molt bonic.

female <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/female-3.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-ca/resolve/main/samples/male-3.wav"></audio>

## Use

```bash
uv run --python 3.13 --with onnxruntime --with numpy tts.py "Bon dia, com estàs?" out.wav --voice female
```

```python
from tts import TTS
audio = TTS().speak("Bon dia, com estàs?", voice="male")  # numpy samples at 24 kHz
```

`model.onnx` takes phoneme numbers, not text. `g2p/` turns text into phonemes with hand-written rules and has no dependencies.

## How well it works

A speech recogniser writes down what it hears and we count the wrong words. Lower is better. The recogniser makes mistakes of its own, so compare with the human row.

| 100 Catalan sentences | word error rate |
|---|---|
| Human recordings | 17.3% |
| This model, `female` | 20.8% |
| This model, `male` | 20.3% |
| Piper `ca_ES-upc_ona-medium`, a 63 MB voice, for comparison | 18.6% |

Sentences are Common Voice test sentences kept out of training. Many follow a pattern that also occurs in training ("On Monday X goes to Y"); on the 41 that share no four words in a row with it, the error rates are 11.1% for the human recordings, 12.8% for the female voice, 10.9% for the male voice and 9.2% for Piper. The recogniser is Whisper large-v3-turbo. This measures whether words can be understood, not whether the voice sounds natural. No listeners have rated it yet.

## Known problems

- Digits are skipped, so write numbers as words. Abbreviations such as `Sr.` or `c/` are not expanded.
- Foreign names and words are read as if they were Catalan.
- Personal articles run into the name that follows: `na Gina` can sound like one word.
- Only the Central accent was trained.
- The first release sounded more robotic but was slightly clearer: its female voice got 18.2% of the words wrong. It is still in this repository's history.
- The training recordings come from volunteers' own microphones, so some room noise may carry over.

## How it was made

Fine-tuned for 9,000 steps on 23.6 hours of Common Voice 16.1 Catalan (19,524 clips, 18 speakers, CC0), mixed with synthetic Spanish from the base model. Text becomes phonemes through our own rules. Training had blurred the part that makes the sound, so it was averaged with the original again: 60% Kitten, 40% ours. It is stored in 8 bits and the rest is packed smaller.

The base model's authors do not say what it was trained on, so we cannot vouch for that part.

## Licence

Apache-2.0. See `NOTICE` for the sources.
