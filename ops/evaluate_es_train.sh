#!/bin/sh
# Post-train evaluation for a shard training run, one command once the
# harvest has landed. Usage:
#   sh ops/evaluate_es_train.sh [path-to-model.safetensors] [es|fr|de|ko]
# (es is the default for backward compatibility; the name is historical)
# Runs the trained artifact through the hardtext-es suite on both ASR lanes
# exactly like the incumbent matrix rows it will be compared against.
set -eu
cd "$(dirname "$0")/.."

LANG="${2:-es}"
export EVAL_LANG="$LANG"
case "$LANG" in
  es) POCKET_LANG=spanish;;
  fr) POCKET_LANG=french;;
  de) POCKET_LANG=german;;
  *) echo "lang $LANG not yet mapped (ko has no pocket variant)" >&2; exit 2;;
esac
WEIGHTS="${1:-ops/kaggle/${LANG}_train/out/model.safetensors}"
[ -f "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS" >&2; exit 1; }
WEIGHTS_ABS="$(cd "$(dirname "$WEIGHTS")" && pwd)/$(basename "$WEIGHTS")"

# weights paths contain no colons on this machine; the spec parser splits on ':'
SPEC="pocket:$POCKET_LANG:weights=$WEIGHTS_ABS"

echo "== step 0: ear-check samples (in-run quality signal) =="
if ls ops/kaggle/${LANG}_train/out/samples/*.wav >/dev/null 2>&1; then
  .venv/bin/python - <<'PYEOF'
import json, glob, os
lang = os.environ["EVAL_LANG"]
try:
    from faster_whisper import WhisperModel
except ImportError:
    print("faster-whisper not in venv; skipping sample transcription")
    raise SystemExit(0)
samples = sorted(glob.glob("ops/kaggle/" + lang + "_train/out/samples/*.wav"))
sentences_file = "ops/kaggle/" + lang + "_train/out/earcheck_sentences.txt"
refs = [l.strip() for l in open(sentences_file) if l.strip()] if os.path.exists(sentences_file) else []
import soundfile as sf
m = WhisperModel("small", device="cpu", compute_type="int8")
for wav in samples:
    pcm, rate = sf.read(wav)  # arrays, not paths: av.open in fw 1.2.1 is broken with av>=15
    segs, _ = m.transcribe(pcm, language=os.environ.get("EVAL_LANG", "es"))
    hyp = " ".join(s.text for s in segs).strip()
    print(f"{os.path.basename(wav)}: {hyp[:110]}")
print("references were:")
for r in refs: print("  ref:", r[:110])
print("(ear-check is eyeballed, not harness-scored: in-run samples use shard voices, not alba)")
PYEOF
else
  echo "no samples dir in harvest (training may have died before step 500)"
fi

echo "== lane 1/2: faster-whisper-small =="
.venv/bin/ttseval matrix --synth "$SPEC" --lang "$LANG" \
  --asr faster-whisper:small --runtime kaggle-t4-finetune --hardware mac \
  --checkpoint "$WEIGHTS_ABS" --normalization-version v4

echo "== lane 2/2: qwen3-asr-0.6b (dual-ASR confound control) =="
RUN_DIR=$(ls -td eval/runs/*pocket* 2>/dev/null | head -1)
echo "run dir: $RUN_DIR"
.venv/bin/ttseval transcribe "$RUN_DIR" --asr qwen3:0.6b
.venv/bin/ttseval ingest-asr "$RUN_DIR" "$RUN_DIR/transcripts-qwen3-asr-0.6b.jsonl" \
  --backend qwen3-asr-0.6b --normalization-version v4

echo "== done; compare against es incumbents: kitten-nano 0.1069 / kitten-pico 0.1650 / piper 0.7409 (wer/faster-whisper-small v4) =="
