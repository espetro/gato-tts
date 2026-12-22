#!/usr/bin/env bash
# Isolated venv for the local Qwen3-ASR lane. qwen-asr pins transformers 4.57,
# which conflicts with the project venv. Usage: setup_qwen_asr_venv.sh [DIR]
# (default <repo>/.venv-qwen-asr; elsewhere, export TTSEVAL_QWEN_ASR_PYTHON).
set -euo pipefail

DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)/.venv-qwen-asr}"
uv venv --python 3.12 "$DIR"
uv pip install --python "$DIR/bin/python" qwen-asr==0.0.6
echo "interpreter: $DIR/bin/python"
