#!/usr/bin/env python3
"""Pack one exported language into a folder that works on its own.

    uv run --project training/pico python training/pico/release.py training/pico/release/LANG.json MODEL.onnx OUT

LANG.json holds the facts for the model card: step, data, licence, scores, limits.
The packed script is then run in a clean environment on the card's example
sentences, and its audio must match what the scored code path makes.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pico  # noqa: E402
import score  # noqa: E402

VOICES = {"female": "mixf", "male": "mixm"}


def card(c, mb):
    rows = "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in c["scores"])
    base = f"https://huggingface.co/espetro/gato-tts-{c['lang']}/resolve/main/samples"
    listen = "\n\n".join(f'{text}\n\n' + "\n".join(f'{v} <audio controls src="{base}/{v}-{i}.wav"></audio>' for v in VOICES)
                         for i, text in enumerate(c["examples"], 1))
    return f"""---
license: apache-2.0
language: [{c['lang']}]
library_name: onnx
pipeline_tag: text-to-speech
base_model: KittenML/kitten-tts-2-pico
datasets: [{', '.join(c['datasets'])}]
tags: [text-to-speech, onnx, on-device]
---
# gato-tts-{c['lang']}: {c['name']} text to speech, {mb:.1f} MB

{c['intro']}

Two voices, `female` and `male`, 24 kHz, runs on CPU. {c['voices']}

## Listen

{listen}

## Use

```bash
uv run --python 3.13 --with onnxruntime --with numpy tts.py "{c['examples'][0]}" out.wav --voice female
```

```python
from tts import TTS
audio = TTS().speak("{c['examples'][0]}", voice="male")  # numpy samples at 24 kHz
```

`model.onnx` takes phoneme numbers, not text. `g2p/` turns text into phonemes with hand-written rules and has no dependencies.

## How well it works

A speech recogniser writes down what it hears and we count the wrong words. Lower is better. The recogniser makes mistakes of its own, so compare with the human row.

| {' | '.join(c['score_header'])} |
|{'---|' * len(c['score_header'])}
{rows}

{c['score_note']}

## Known problems

{chr(10).join('- ' + x for x in c['limits'])}

## How it was made

{c['made']}

The base model's authors do not say what it was trained on, so we cannot vouch for that part.

## Licence

Apache-2.0. See `NOTICE` for the sources.
"""


def main():
    facts, model, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    c = json.loads(facts.read_text(encoding="utf-8"))
    lang = c["lang"]
    if "PENDING" in facts.read_text(encoding="utf-8"):
        raise SystemExit("the card still has PENDING entries")
    if out.exists():
        raise SystemExit(f"{out} exists")
    (out / "g2p").mkdir(parents=True)
    shutil.copy(model, out / "model.onnx")
    z = np.load(model.with_suffix(".voices.npz"))
    np.savez(out / "voices.npz", **{k: z[v] for k, v in VOICES.items()})
    (out / "model.json").write_text(json.dumps({"lang": lang, "step": c["step"], "sample_rate": pico.SR, "vocab": pico.VOCAB},
                                               ensure_ascii=False), encoding="utf-8")
    shutil.copy(HERE / "release/tts.py", out)
    shutil.copy(HERE / "phonemes.py", out / "g2p")
    shutil.copy(HERE.parent / f"ipa_{lang}.py", out / "g2p")
    shutil.copy(pico.KITTEN / "src-tts/LICENSE", out / "LICENSE")
    (out / "NOTICE").write_text(c["notice"] + "\n", encoding="utf-8")
    (out / "README.md").write_text(card(c, (out / "model.onnx").stat().st_size / 1e6), encoding="utf-8")
    (out / "samples").mkdir()
    with tempfile.TemporaryDirectory() as t:  # run it away from this repo and its environment
        for voice, own in VOICES.items():
            for i, text in enumerate(c["examples"], 1):
                ort.set_seed(1)  # the model adds noise, so both sides start from the same seed
                ref = score.Pico(lang, own, model)
                wav = (out / f"samples/{voice}-{i}.wav").resolve()
                subprocess.run(["uv", "run", "-q", "--no-project", "--python", "3.13", "--with", f"onnxruntime=={ort.__version__}", "--with", "numpy", "python",
                                str((out / "tts.py").resolve()), text, str(wav), "--voice", voice, "--seed", "1"], cwd=t, check=True)
                with wave.open(str(wav)) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
                y = ref.synth(text)
                gap = np.abs(x - y).max() if len(x) == len(y) else np.inf
                print(voice, i, f"{len(x) / pico.SR:.2f} s, largest difference from the scored path {gap:.5f}")
                if gap > 0.001:
                    raise SystemExit("the package does not sound like the scored model")
    shutil.rmtree(out / "g2p/__pycache__", ignore_errors=True)
    print("OK", out, f"{sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
