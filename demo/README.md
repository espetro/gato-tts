---
title: Gato TTS
sdk: static
app_file: index.html
license: apache-2.0
short_description: Small voices for Catalan, Basque, Galician and more
models:
  - espetro/gato-tts-ca
  - espetro/gato-tts-eu
  - espetro/gato-tts-gl
  - espetro/gato-tts-nl
  - espetro/gato-tts-pl
---

# Gato TTS

Pick a language, type a sentence and hear it. Everything runs in your browser: the text is not sent anywhere.

The page is plain HTML, CSS and JavaScript with no build step. The model runs on onnxruntime-web, and each model repository's own Python files turn text into phonemes through Pyodide. Both are loaded from jsDelivr at fixed versions and checked against a hash before they run. Model files are fetched from Hugging Face at fixed revisions and kept in the browser's cache.

To try it locally, serve this folder with any static file server, for example `python3 -m http.server 7860`, and open http://127.0.0.1:7860.

Check a running copy with `python3 check.py URL`. It needs `playwright-cli`, drives the page for every language and voice, and fails if any of them returns silence, the wrong sample rate or an odd length.

To add a language, add one entry to `languages.json` and add its repository to `models` above.
