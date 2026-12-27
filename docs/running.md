# Running a voice anywhere

A voice is a folder with one 5 MB ONNX file, a small table of voices and the code that turns text into phonemes. There is no server and no Python-only format, so any platform with an ONNX runtime can speak.

## What you need to port

1. **Text to phonemes.** Each published voice carries its own Python converter in `g2p/`. For other languages use the [`g2p/`](../g2p/README.md) engine in this repo, which runs in browsers, Node, Python and C. Read [which one to use](../g2p/README.md#known-differences-from-the-python-converters) first: a voice only understands the phonemes it was trained on.
2. **Phonemes to numbers.** Look each symbol up in `vocab` in `model.json`, and put `0` in front and `10, 0` at the end.
3. **Run the model.**

| Input | Type | Shape | Meaning |
|---|---|---|---|
| `input_ids` | int64 | [1, T] | phoneme numbers, up to about 500 |
| `style` | float32 | [1, 256] | one row of `voices.npz` |
| `speed` | float32 | [1] | 1.0 is normal |

| Output | Type | Shape | Meaning |
|---|---|---|---|
| `waveform` | float32 | [N] | mono audio at 24 kHz, between -1 and 1 |
| `durations` | int64 | [T] | length of each phoneme in units of 600 samples (25 ms) |

4. **Trim the end.** Drop `(durations[T-1] - 1) * 600` samples of trailing silence. `durations` also tells you when each sound is spoken, which is enough for lip sync or highlighting words.

Split long text into sentences and leave 0.15 seconds between them. [`tts.py`](../training/pico/release/tts.py) does all of this in 70 lines and is a good starting point for a port. [`demo/worker.js`](../demo/worker.js) is the same for the browser.

## Platforms

| Platform | How | Tested |
|---|---|---|
| macOS, Linux, Windows | `onnxruntime` for Python, Node, C, C++, C#, Java or Rust | macOS with Python |
| Web | `onnxruntime-web` (WASM). The [demo](https://huggingface.co/spaces/espetro/gato-tts-demo) runs entirely in the page | Chrome |
| iOS, Android | ONNX Runtime Mobile, with its Swift, Kotlin/Java or React Native packages | no |
| Raspberry Pi and similar boards | `onnxruntime` for arm64 | no |
| Custom chips | see below | no |

If you get one of the untested ones to work, or to fail, please open an issue.

On an Apple M4 that was busy with other work, one thread made 7.1 seconds of speech in 1.1 seconds. The whole process peaked at 186 MB of memory with one thread and 286 MB with four, about 80 MB of which was Python and its libraries.

## Custom chips and small devices

The graph uses 50 standard ONNX operators (opset 21) and no vendor extensions. Three things matter when converting it:

- **Weights are stored in 4 and 8 bits, the maths is float32.** `DequantizeLinear` unpacks them. A converter without 4-bit support needs them unpacked first, which makes the file about 29 MB.
- **Shapes depend on the text.** The number of samples follows from the predicted durations. A compiler that needs fixed shapes has to split the graph where durations are applied and pad both halves.
- **The unusual operators** are five LSTMs, `ConvTranspose`, `Sin` in the decoder and one `RandomNormalLike`. If the chip lacks a random source, feed noise in from outside.

It is too big for microcontrollers such as the ESP32. Think of a Linux-class board with 256 MB of free memory as the floor, until somebody measures less.

## With Kitten's own engine

The network is Kitten TTS 2 Pico's, so the `kittenml` package can load the weights. Its text side can't read Catalan, Basque or Galician: it asks espeak-ng for phonemes and has no voice listed for those languages. For Polish it would produce phonemes our voice never learned. So we ship our own converters, and you don't need `kittenml`, PyTorch or espeak-ng.
