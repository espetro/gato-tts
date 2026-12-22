#!/usr/bin/env bash
# Push the Qwen3-TTS lanes kernel after its dataset is READY (same trap as
# ops/kaggle/asr-lane/push.sh: a kernel pushed while the dataset is still
# processing keeps an empty /kaggle/input for the whole run).
set -euo pipefail

LANE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$LANE/../../.." && pwd)"
cd "$REPO"

set -a
# shellcheck disable=SC1091
. ./.env
set +a
unset KAGGLE_KEY

DATASET="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["dataset_sources"][0])' "$LANE/kernel/kernel-metadata.json")"

echo "waiting for dataset $DATASET to be ready..."
status=""
for _ in $(seq 1 120); do
    status="$(kaggle datasets status "$DATASET" 2>&1 | tr -d '[:space:]' || true)"
    echo "  $status"
    [ "$status" = "ready" ] && break
    sleep 10
done
if [ "$status" != "ready" ]; then
    echo "dataset $DATASET never became ready (last status: $status); refusing to push" >&2
    exit 1
fi

kaggle kernels push -p "$LANE/kernel"
