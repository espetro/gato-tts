"""Gato TTS demo: pick a language, type a sentence, hear it."""
import importlib.util
import re
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
from huggingface_hub import constants, snapshot_download

# One entry per language. Keep it a plain literal: check.py reads it without importing this file.
# Each needs four example sentences. The word error rates are copied from each model page.
LANGUAGES = [
    {
        "code": "ca",
        "name": "Catalan",
        "repo": "espetro/gato-tts-ca",
        "revision": "49625706e8205c5a5063743efd416b53527f5fea",
        "wer": {"human": "17.3%", "female": "18.2%", "male": "20.0%", "piper": "18.6%"},
        "problems": "Abbreviations are not expanded, a personal article can run into the name after it, and only the Central accent was trained.",
        "examples": [
            "Bon dia! Avui fa un sol esplèndid i anirem a passejar per la platja.",
            "La biblioteca del barri obre a les tardes i sempre hi ha algú llegint.",
            "Em pots dir on és l'estació de tren més propera?",
            "Aquest vespre farem una sopa de verdures amb pa torrat.",
        ],
    },
    {
        "code": "eu",
        "name": "Basque",
        "repo": "espetro/gato-tts-eu",
        "revision": "a00fc05f14e9f05ad6e2c71a991f81a04b338d9f",
        "wer": {"human": "35.2%", "female": "38.4%", "male": "40.8%", "piper": "32.4%"},
        "problems": "Only central and Navarrese accents were trained. The speech recogniser is weak at Basque, so small differences in the table mean little.",
        "examples": [
            "Egun on! Gaur eguraldi ederra dago eta mendira joango gara.",
            "Nire amonak oso zopa goxoa prestatzen du neguan.",
            "Non dago hurbilen dagoen tren geltokia?",
            "Arratsaldean liburutegira joango naiz ikastera.",
        ],
    },
    {
        "code": "gl",
        "name": "Galician",
        "repo": "espetro/gato-tts-gl",
        "revision": "6bd404848c49da1037c3f56958e40e5550d2c1db",
        "wer": {"human": "18.2%", "female": "19.3%", "male": "25.7%", "piper": None},
        "problems": "The male voice is clearly weaker and sometimes swaps or blurs consonants. The human recordings are by women only, so the male voice has no direct human comparison.",
        "examples": [
            "Bos días! Hoxe vai un sol estupendo e imos pasear pola praia.",
            "A miña avoa fai o mellor caldo de toda a aldea.",
            "Podes dicirme onde está a estación de tren máis próxima?",
            "Pola tarde choveu moito, pero agora o ceo está despexado.",
        ],
    },
]

BY_CODE = {lang["code"]: lang for lang in LANGUAGES}
MAX_CHARS = 500
CSS = """
.gradio-container { max-width: 760px !important; margin: 0 auto !important; }
#results table { width: 100%; }
#results th, #results td { overflow-wrap: normal; word-break: normal; }
@media (max-width: 480px) { #results th, #results td { padding: 4px; font-size: 12px; } }
.example { white-space: normal; text-align: left; justify-content: flex-start; }
"""


def load_tts(lang, seed=None):
    """Load one repository's own tts.py. Every repository calls its modules `tts` and
    `phonemes`, so each gets a private module name and a fresh `phonemes` import."""
    # Real files, not cache symlinks: tts.py resolves its own path to find g2p/.
    folder = Path(snapshot_download(
        lang["repo"], revision=lang["revision"],
        local_dir=Path(constants.HF_HOME) / "gato" / f"{lang['code']}-{lang['revision'][:12]}",
        allow_patterns=["tts.py", "g2p/*.py", "model.onnx", "model.json", "voices.npz"],
    )).resolve()
    path = list(sys.path)
    sys.modules.pop("phonemes", None)
    try:
        spec = importlib.util.spec_from_file_location(f"tts_{lang['code']}", folder / "tts.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not Path(module.phonemes.__file__).resolve().is_relative_to(folder):
            raise RuntimeError(f"{lang['code']} loaded another repository's phonemes module")
    finally:
        sys.modules.pop("phonemes", None)
        sys.path[:] = path
    tts = module.TTS(folder, seed=seed)
    tts.ipa("a")  # the converter is imported on first use: do it now, before there are threads
    return tts


MODELS = {}


def load_all():
    for lang in LANGUAGES:
        MODELS[lang["code"]] = load_tts(lang)


def synthesize(code, voice, text, speed):
    text = " ".join((text or "").split())  # a bare newline would glue two words together
    if not text:
        raise gr.Error("Type a sentence first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"The text has {len(text)} characters. The limit is {MAX_CHARS}.")
    if code not in MODELS or voice not in ("female", "male"):
        raise gr.Error("Pick a language and a voice.")
    tts = MODELS[code]
    ipa = tts.ipa(text)
    has_digits = bool(re.search(r"\d", text))
    if not any(c.isalpha() and c not in "ˈˌːʰʲ" for c in ipa):
        if has_digits:
            raise gr.Error("Digits are skipped, so there is nothing left to say. Write numbers as words.")
        raise gr.Error(f"There is nothing to pronounce in this text. Write words in {BY_CODE[code]['name']}.")
    if has_digits:
        gr.Warning("Digits are skipped. Write numbers as words.")
    start = time.perf_counter()
    try:
        samples = tts.speak(text, voice, float(speed))
    except ValueError as error:
        if not str(error).startswith("sentence too long"):
            raise
        raise gr.Error("A sentence is too long. Split it with full stops.") from None
    took = time.perf_counter() - start
    audio = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    info = f"{len(audio) / 24000:.1f} s of audio, made in {took:.2f} s."
    return (24000, audio), info, ipa


def pick_language(code):
    examples = BY_CODE[code]["examples"]
    return [examples[0], None, "", "", *examples]


def model_link(lang):
    return f"[{lang['name']}](https://huggingface.co/{lang['repo']})"


def results_table():
    rows = ["| Language | Human | Female | Male | Piper |", "|---|---|---|---|---|"]
    for lang in LANGUAGES:
        w = lang["wer"]
        rows.append(f"| {model_link(lang)} | {w['human']} | {w['female']} | {w['male']} | {w['piper'] or 'none'} |")
    return "\n".join(rows)


def about():
    problems = "\n".join(f"- {model_link(lang)}: {lang['problems']}" for lang in LANGUAGES)
    return f"""## How well they work

{results_table()}

The table shows word error rates for human recordings, our two voices and Piper. Word error rate is the share of words a speech recogniser gets wrong when it writes down what it hears, so lower is better, and it makes mistakes on human recordings too. No listeners have rated these voices yet. Piper is another open text to speech system, with voices of 63 MB against about 5 MB here. Each language name links to its model page, which says how the numbers were measured.

## Known problems

All voices skip digits and read foreign words as if they were native.

{problems}
"""


def build():
    first = LANGUAGES[0]
    with gr.Blocks(title="Gato TTS", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# Gato TTS\n\nSmall text to speech voices that run on a CPU. The models are fine-tuned from "
            "[Kitten TTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico)."
        )
        with gr.Row():
            language = gr.Dropdown([(lang["name"], lang["code"]) for lang in LANGUAGES], value=first["code"],
                                   label="Language", filterable=False)
            voice = gr.Radio(["female", "male"], value="female", label="Voice")
        text = gr.Textbox(first["examples"][0], label=f"Text (up to {MAX_CHARS} characters)", lines=3, max_length=MAX_CHARS)
        speed = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Speed")
        button = gr.Button("Speak", variant="primary")
        audio = gr.Audio(label="Audio", type="numpy", interactive=False)
        info = gr.Markdown()
        phonemes = gr.Textbox(label="Phonemes given to the model", lines=2, interactive=False)
        gr.Markdown("Example sentences")
        # Buttons, because gradio's example widgets cut long sentences off.
        examples = [gr.Button(sentence, size="sm", elem_classes="example") for sentence in first["examples"]]
        gr.Markdown(about(), elem_id="results")

        language.change(pick_language, language, [text, audio, info, phonemes, *examples], api_visibility="private")
        for example in examples:
            example.click(lambda sentence: sentence, example, text, api_visibility="private")
        button.click(synthesize, [language, voice, text, speed], [audio, info, phonemes], api_name="speak")
    return demo


if __name__ == "__main__":
    load_all()
    build().launch(ssr_mode=False, css=CSS)
