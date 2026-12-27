#!/usr/bin/env python3
"""Download what training starts from into models/ (about 250 MB, ignored by git).

    uv run --project training/pico python training/pico/setup.py [--mos]

models/kitten  Kitten TTS 2 Pico weights and voices, and the network code of its engine (Apache-2.0)
models/mos     with --mos: the listener-score predictor that natural.py uses (MIT)
Set KITTEN_DIR or MOS_DIR to keep them elsewhere.
"""
import io
import sys
import tarfile
import urllib.request

from huggingface_hub import snapshot_download

from paths import KITTEN, MOS

WEIGHTS = "KittenML/kitten-tts-2-pico", "a5632deac7d92f6178db814d933eba746a97f2dc"
CODE = "https://codeload.github.com/KittenML/KittenTTS/tar.gz/{}"
CODE_REV = "7dbd28f8d5183a2c1657675977813c91fb6d2c0c"
MOS_CODE = "https://codeload.github.com/tarepan/SpeechMOS/tar.gz/refs/tags/v1.2.0"
MOS_NET = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"


def unpack(url, out, strip):
    if out.exists():
        return
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=io.BytesIO(r.read())) as t:
        for m in t.getmembers():
            m.name = m.name.split("/", strip)[-1] if strip else m.name
            if m.isfile():
                t.extract(m, out, filter="data")


def main():
    unpack(CODE.format(CODE_REV), KITTEN / "src-tts", 1)
    snapshot_download(WEIGHTS[0], revision=WEIGHTS[1], local_dir=KITTEN / "pico")
    if "--mos" in sys.argv:
        unpack(MOS_CODE, MOS / "src", 0)
        net = MOS / "utmos22_strong.pt"
        if not net.exists():
            urllib.request.urlretrieve(MOS_NET, net)
    print("ready:", KITTEN)


if __name__ == "__main__":
    main()
