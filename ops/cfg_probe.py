#!/usr/bin/env python3
"""Teacher-quality probe: generate with the training-time path at several
cfg_coef values from a checkpoint, write wavs. Unguided (cfg 1) generation is
degenerate by design for non-distilled models; the teacher verdict is whether
guided generation tracks the input text.

Usage: .venv/bin/python ops/cfg_probe.py <ckpt.pt> --voice <voice.wav> --out <dir> [--lang es]
"""
import argparse
import sys
from pathlib import Path

FORK_DEFAULT = "/Volumes/Sandisk/agents/cache/tiny-tts/pocket-tts-fork"
fork_hint = Path(__import__("os").environ.get("TINY_TTS_FORK", FORK_DEFAULT))
sys.path.insert(0, str(fork_hint))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from training import pocket as glue  # noqa: E402

SENTS = [
    "El niño juega en el parque.",
    "¿Dónde está la biblioteca?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--voice", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="es")
    ap.add_argument("--cfgs", default="1.0,2.0,3.0")
    ap.add_argument("--fork", default=FORK_DEFAULT)
    args = ap.parse_args()

    import os
    os.chdir(args.fork)
    modules = glue.load_fork_modules(Path(args.fork))
    train_args = glue.build_lang_finetune_args(
        args.lang, modules, manifest="unused", sample_sentences=[],
        run_dir="/tmp/cfg-probe", steps=1, batch_size=1, grad_accum_steps=1,
    )
    model, mimi, _config = modules.builders.build_models(train_args)
    glue.ensure_mimi_encoder(mimi)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = payload["model"] if "model" in payload else payload
    model.load_state_dict(state, strict=False)
    # EMA weights are the ones export uses; apply them for a fair comparison
    if payload.get("ema"):
        shadow = payload["ema"].get("shadow", {})
        own = model.state_dict()
        n = 0
        for k, v in shadow.items():
            kk = k.removeprefix("flow_lm.")
            target = "flow_lm." + kk if "flow_lm." + kk in own else kk
            if target in own and own[target].shape == v.shape:
                own[target].copy_(v); n += 1
        print(f"ema applied to {n} tensors")
    model.eval()

    device = torch.device("cpu")
    mimi.to(device); model.to(device)

    import subprocess as sp
    raw = sp.run(["ffmpeg", "-v", "quiet", "-i", args.voice, "-ac", "1",
                  "-ar", str(mimi.sample_rate), "-f", "f32le", "-"],
                 capture_output=True, timeout=60).stdout
    pcm = np.frombuffer(raw, dtype=np.float32)
    voice_audio = torch.from_numpy(pcm[: mimi.sample_rate * 5])[None, None, :].to(device)
    with torch.no_grad():
        voice_lat = mimi.encode_to_latent(voice_audio)[0]  # [Tv, C]
    print(f"voice latents {tuple(voice_lat.shape)}")

    tokenize = model.flow_lm.conditioner.tokenizer.encode
    from pocket_tts.modules.stateful_module import init_states
    import soundfile

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in [float(x) for x in args.cfgs.split(",")]:
        tokens = [torch.tensor(tokenize(s), dtype=torch.long) for s in SENTS]
        with torch.no_grad():
            outs = model.generate(tokens, [voice_lat] * len(tokens),
                                  temp=0.3, cfg_coef=cfg)
        ratio = round(mimi.encoder_frame_rate / mimi.frame_rate)
        for i, latents in enumerate(outs):
            if latents.shape[0] < 8:
                print(f"cfg {cfg} s{i}: empty generation"); continue
            state = init_states(mimi, 1, (latents.shape[0] + 8) * ratio)
            audio = mimi.decode_from_latent(latents[None].to(device), state)[0, 0]
            p = out_dir / f"cfg{cfg}_{i}.wav"
            soundfile.write(str(p), audio.float().cpu().numpy(), mimi.sample_rate)
            print(f"cfg {cfg} s{i}: {latents.shape[0]/12.5:.1f}s -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
