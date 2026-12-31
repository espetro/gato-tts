---
license: apache-2.0
language: [pl]
library_name: onnx
pipeline_tag: text-to-speech
base_model: KittenML/kitten-tts-2-pico
datasets: [fsicoli/common_voice_17_0, czyzi0/the-mc-speech-dataset]
tags: [text-to-speech, onnx, on-device]
---
# gato-tts-pl: Polish text to speech, 5.1 MB

An early Polish checkpoint, made by fine-tuning the Russian Kitten TTS 2 Pico. It is a reference to improve on, not a finished product.

Two voices, `female` and `male`, 24 kHz, runs on CPU. How each voice sounds comes from two of Kitten's Russian voices, averaged. Its rhythm and melody are an average of our Polish speakers. It copies nobody in particular.

## Listen

Dzień dobry, jak się masz?

female <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/female-1.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/male-1.wav"></audio>

Dzisiaj jest ładna pogoda i pójdziemy na spacer do parku.

female <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/female-2.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/male-2.wav"></audio>

Kraków to bardzo stare miasto.

female <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/female-3.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-pl/resolve/main/samples/male-3.wav"></audio>

## Use

```bash
uv run --python 3.13 --with onnxruntime --with numpy tts.py "Dzień dobry, jak się masz?" out.wav --voice female
```

```python
from tts import TTS
audio = TTS().speak("Dzień dobry, jak się masz?", voice="male")  # numpy samples at 24 kHz
```

`model.onnx` takes phoneme numbers, not text. `g2p/` turns text into phonemes with hand-written rules and has no dependencies.

## How well it works

A speech recogniser writes down what it hears and we count the wrong words. Lower is better. The recogniser makes mistakes of its own, so compare with the human row.

| 100 Polish sentences | word error rate |
|---|---|
| Human recordings | 7.0% |
| This model, `female` | 5.0% |
| This model, `male` | 4.0% |
| Piper `pl_PL-gosia-medium`, a 63 MB voice, for comparison | 2.9% |

Sentences are Common Voice sentences read by people whose recordings were kept out of training. The recogniser is Whisper large-v3-turbo. This measures whether words can be understood, not whether the voice sounds natural. No listeners have rated it yet.

## Known problems

- Digits are skipped, so write numbers as words.
- Foreign names and words are read as if they were Polish.
- The male voice sounds rougher and more robotic than the female one, although its words come out just as clearly.
- Most of the training speech is male.
- The training recordings come from volunteers' own microphones, so some room noise may carry over.

## How it was made

Fine-tuned for 3,500 steps on 22.3 hours of Polish: Common Voice 17.0 (21 speakers, CC0) and The MC Speech Dataset (one speaker, CC0), mixed with synthetic speech from the Spanish Kitten TTS 2 Pico. We started from the Russian model because, after the same 1,000 steps, a start from the Spanish one got two to three times as many words wrong. Text becomes phonemes through our own rules. Training had blurred the part that makes the sound, so it was averaged with the original again: 70% Kitten, 30% ours. It is stored in 8 bits and the rest is packed smaller.

The base model's authors do not say what it was trained on, so we cannot vouch for that part.

## Licence

Apache-2.0. See `NOTICE` for the sources.
