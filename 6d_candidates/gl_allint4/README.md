---
license: apache-2.0
language: [gl]
library_name: onnx
pipeline_tag: text-to-speech
base_model: KittenML/kitten-tts-2-pico
datasets: []
tags: [text-to-speech, onnx, on-device]
---
# gato-tts-gl: Galician text to speech, 5.1 MB

An early Galician checkpoint, made by fine-tuning the Spanish Kitten TTS 2 Pico. It is a reference to improve on, not a finished product.

Two voices, `female` and `male`, 24 kHz, runs on CPU. How each voice sounds comes from two of Kitten's Spanish voices, averaged. The female voice takes its rhythm and melody from an average of Sabela and Icía, the male voice from Iago, all from the corpus named below.

## Listen

Bos días, como estás?

female <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/female-1.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/male-1.wav"></audio>

Hoxe vai moi bo tempo e imos pasear pola praia.

female <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/female-2.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/male-2.wav"></audio>

Santiago é unha cidade moi antiga.

female <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/female-3.wav"></audio>
male <audio controls src="https://huggingface.co/espetro/gato-tts-gl/resolve/main/samples/male-3.wav"></audio>

## Use

```bash
uv run --python 3.13 --with onnxruntime --with numpy tts.py "Bos días, como estás?" out.wav --voice female
```

```python
from tts import TTS
audio = TTS().speak("Bos días, como estás?", voice="male")  # numpy samples at 24 kHz
```

`model.onnx` takes phoneme numbers, not text. `g2p/` turns text into phonemes with hand-written rules and has no dependencies.

## How well it works

A speech recogniser writes down what it hears and we count the wrong words. Lower is better. The recogniser makes mistakes of its own, so compare with the human row.

| 100 Galician sentences | word error rate |
|---|---|
| Human recordings | 18.2% |
| This model, `female` | 19.0% |
| This model, `male` | 23.4% |

The human recordings are by Sabela and Icía, the two women the model learned from, but these sentences were kept out of training. There are none by the male reader, so his row has no direct human counterpart. Nine of them read out a phone number, a pattern that also occurs in training with other numbers. The recogniser is Whisper large-v3-turbo. This measures whether words can be understood, not whether the voice sounds natural. No listeners have rated it yet.

## Known problems

- Digits are skipped, so write numbers as words.
- Foreign names and words are read as if they were Galician.
- The male voice is clearly weaker than the female one. It had about one hour of speech to learn from, and it sometimes swaps or blurs consonants.
- The first release sounded much more robotic and is still in this repository's history.

## How it was made

Fine-tuned for 5,000 steps on 16.2 hours of the CRPIH_UVigo-GL-Voices corpus (11,979 clips, 3 speakers, CC BY 4.0), mixed with synthetic Spanish from the base model. Room noise was removed from the pauses of two speakers, Icía and Iago, with DPDFNet2; their speech was left as recorded. Text becomes phonemes through our own rules. Training had blurred the part that makes the sound, so it was averaged with the original again: 70% Kitten, 30% ours. It is stored in 8 bits and the rest is packed smaller.

The base model's authors do not say what it was trained on, so we cannot vouch for that part.

## Licence

Apache-2.0. See `NOTICE` for the sources.
