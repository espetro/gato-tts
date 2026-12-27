---
title: Gato TTS
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.13"
app_file: app.py
license: apache-2.0
short_description: Small voices for Catalan, Basque and Galician
models:
  - espetro/gato-tts-ca
  - espetro/gato-tts-eu
  - espetro/gato-tts-gl
---

# Gato TTS

Pick a language, type a sentence and hear it. The page runs on CPU.

Run it locally with `uv run --python 3.13 --with gradio==6.34.0 --with-requirements requirements.txt app.py`.

Check a running copy with `uv run check.py http://127.0.0.1:7860`. It asks every language and voice for audio and fails if any of them returns silence, the wrong sample rate or an odd length.

To add a language, add one entry to `LANGUAGES` in `app.py` and add its repository to `models` above.
