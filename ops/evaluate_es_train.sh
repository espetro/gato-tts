#!/bin/sh
# Post-train evaluation for the first-shard es run, one command once the
# harvest has landed in ops/kaggle/es_train/out/. Usage:
#   sh ops/evaluate_es_train.sh [path-to-model.safetensors]
# Runs the trained artifact through the hardtext-es suite on both ASR lanes
# exactly like the incumbent matrix rows it will be compared against.
set -eu
cd "$(dirname "$0")/.."

WEIGHTS="${1:-ops/kaggle/es_train/out/model.safetensors}"
[ -f "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS" >&2; exit 1; }
WEIGHTS_ABS="$(cd "$(dirname "$WEIGHTS")" && pwd)/$(basename "$WEIGHTS")"

# weights paths contain no colons on this machine; the spec parser splits on ':'
SPEC="pocket:spanish:weights=$WEIGHTS_ABS"

echo "== lane 1/2: faster-whisper-small =="
.venv/bin/ttseval matrix --synth "$SPEC" --lang es \
  --asr faster-whisper:small --runtime kaggle-t4-finetune --hardware mac

echo "== lane 2/2: qwen3-asr-0.6b (dual-ASR confound control) =="
RUN_DIR=$(ls -td eval/runs/*pocket* 2>/dev/null | head -1)
echo "run dir: $RUN_DIR"
.venv/bin/ttseval transcribe "$RUN_DIR" --asr qwen3:0.6b
.venv/bin/ttseval ingest-asr "$RUN_DIR" "$RUN_DIR/transcripts-qwen3-asr-0.6b.jsonl" \
  --backend qwen3-asr-0.6b --normalization-version v4

echo "== done; compare against es incumbents: kitten-nano 0.1069 / kitten-pico 0.1650 / piper 0.7409 (wer/faster-whisper-small v4) =="
