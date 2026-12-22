"""Qwen3-ASR worker process, run by the isolated qwen-asr interpreter.

qwen-asr pins transformers 4.57 while the project venv is on 5.x, so this
script never imports ttseval. Protocol: one JSON request per stdin line
({"audio": <npy path>, "sample_rate": int, "language": str}), one JSON
response per line on the original stdout. Library chatter goes to stderr.

Run with `python -I`: without it this directory lands on sys.path and the
sibling qwen_asr.py shadows the qwen_asr package.
"""

import json
import os
import sys


def main() -> None:
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def reply(payload: dict) -> None:
        protocol.write(json.dumps(payload, ensure_ascii=False) + "\n")
        protocol.flush()

    try:
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        model = Qwen3ASRModel.from_pretrained(
            sys.argv[1],
            dtype=torch.float32,
            device_map="cpu",
            max_inference_batch_size=1,
            max_new_tokens=1024,
        )
    except Exception as exc:
        reply({"error": f"{type(exc).__name__}: {exc}"})
        return
    reply({"ready": True})

    for line in sys.stdin:
        try:
            request = json.loads(line)
            results = model.transcribe(
                audio=(np.load(request["audio"]), request["sample_rate"]),
                language=request["language"],
                return_time_stamps=False,
            )
            reply({"text": results[0].text.strip()})
        except Exception as exc:
            reply({"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
