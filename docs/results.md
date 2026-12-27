# How the voices compare

Measured on 2026-12-27. Everything here comes from machines: no listener has rated the voices yet.

## How we measure

**Words wrong.** Each system reads the same 100 sentences. Whisper large-v3-turbo writes down what it hears, and we count the wrong words per sentence and take the mean. The recogniser makes mistakes on people too, so the row that matters is the human one. Where that is high, as in Basque, small differences mean little.

**Predicted rating.** UTMOS22 guesses the score from 1 to 5 that listeners would give. It learned mostly from English, so compare systems within one language only. It rewards clean studio sound, and the human recordings are volunteers at home. That is why some systems beat the humans.

We scored the ONNX file that people download, not the weights it was made from. [`score.py`](../training/pico/score.py) and [`natural.py`](../training/pico/natural.py) repeat both measurements. A repeat does not land on exactly the same number: the Catalan female voice got 18.2%, then 18.1% from the same audio and 17.9% from newly made audio. Read a difference of less than a point as no difference.

## Results

Words wrong on 100 sentences, for the voices that are on Hugging Face today:

| Language | Human recordings | GatoTTS female / male, 5 MB | Piper, 63 MB |
|---|---|---|---|
| Catalan | 17.3% | 18.2% / 20.0% | 18.6% |
| Basque | 35.2% | 38.4% / 40.8% | 32.4% |
| Galician | 18.2% | 19.3% / 25.7% | no voice |

They are clear but sound robotic: on 12 sentences the predicted rating was 1.41 and 1.26 for Catalan, and 1.83 for the female Galician voice, where the Galician recordings got 3.66. The next release fixes much of that, as [training.md](training.md#what-we-learned) explains. Its scores will replace these.

## Other systems for these languages

We looked for every system that speaks the same language, open or not. "Not scored" means that we list it but haven't run it on our sentences, so we make no claim about how it sounds next to ours.

### Open weights

| Language | System | Size | Licence | Scored |
|---|---|---|---|---|
| Catalan | [Piper `upc_ona`](https://huggingface.co/rhasspy/piper-voices/tree/main/ca/ca_ES/upc_ona/medium) | 63 MB | Trained on CC BY-SA 3.0 ES recordings | yes |
| Catalan | [Matxa multi-accent](https://huggingface.co/projecte-aina/matxa-tts-cat-multiaccent) | 141 MB | GPL-3.0. The card asks for permission from the voice artists for commercial use | no |
| Catalan | [Matxa v2 multi-accent](https://huggingface.co/BSC-LT/matxa-tts-v2-ca-multiaccent-graphemes) | 273 MB | Research-only, non-commercial OpenRAIL-M | no |
| Catalan | [MMS](https://huggingface.co/facebook/mms-tts-cat) | 145 MB | CC BY-NC 4.0 | no |
| Basque | [Piper `maider`](https://huggingface.co/rhasspy/piper-voices/tree/main/eu/eu_ES/maider/medium) | 63 MB | Trained on CC BY 4.0 recordings | yes |
| Basque | HiTZ [Maider](https://huggingface.co/HiTZ/TTS-eu_maider) and [Antton](https://huggingface.co/HiTZ/TTS-eu_antton) | 114 MB each | Apache-2.0 | no |
| Basque | [Pocket TTS Basque](https://huggingface.co/itzune/pocket-tts-basque) | 438 MB | CC BY 4.0 | no |
| Basque | [MMS](https://huggingface.co/facebook/mms-tts-eus) | 145 MB | CC BY-NC 4.0 | no |
| Galician | HiTZ [Sabela](https://huggingface.co/HiTZ/TTS-gl_sabela), [Iago](https://huggingface.co/HiTZ/TTS-gl_iago) and four more, some trained on the same recordings as ours | 60 MB each | Apache-2.0 | no |
| Galician | Proxecto Nós [Celtia](https://huggingface.co/proxectonos/Nos_TTS-celtia-vits-graphemes) and others | 998 MB checkpoint | Apache-2.0, some behind a form | no |
| Polish | [Piper `gosia`](https://huggingface.co/rhasspy/piper-voices/tree/main/pl/pl_PL/gosia/medium) | 63 MB | Trained on CC0 recordings | yes |
| Polish | [Supertonic 3](https://huggingface.co/Supertone/supertonic-3), 31 languages in one model | 400 MB | OpenRAIL-M | no |
| Polish | [MMS](https://huggingface.co/facebook/mms-tts-pol) | 145 MB | CC BY-NC 4.0 | no |
| Polish | [XTTS v2](https://huggingface.co/coqui/XTTS-v2) | 1.9 GB | Coqui licence, non-commercial | no |

Kitten TTS 2 itself speaks none of these four languages in its Pico size, which is why this project exists.

### Commercial services

These run on somebody else's server and are paid by use. They are the bar for quality, and we have not scored them.

| Service | Catalan | Basque | Galician | Polish |
|---|---|---|---|---|
| [Azure Speech](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts) | Joana, Enric, Alba | Ainhoa, Ander | Sabela, Roi | Agnieszka, Marek, Zofia |
| [Google Cloud](https://docs.cloud.google.com/text-to-speech/docs/list-voices-and-types) | one standard voice | one standard voice | one standard voice | Chirp 3 HD and others |
| [Amazon Polly](https://docs.aws.amazon.com/polly/latest/dg/available-voices.html) | Arlet | none | none | Ola, Ewa, Maja, Jacek, Jan |
| [ElevenLabs](https://elevenlabs.io/docs/overview/models) | v3 and v4 | v4 only | v3 and v4 | all models |

Voices and models as listed on the linked pages on 2026-12-27.

## Speed and memory

On an Apple M4 that was busy with other work, one thread made 7.1 seconds of speech in 1.1 seconds, and four threads in 0.33. The process peaked at 186 MB with one thread and 286 MB with four, of which about 80 MB was Python and its libraries.

## What these numbers don't say

- **Whether a native speaker would accept the voice.** None has heard them in a proper test. That is the next thing we need.
- **Whether the accent is right.** The recogniser forgives a foreign accent.
- **How the voices read long texts.** The test sentences are short, and our rhythm is flatter than human.
