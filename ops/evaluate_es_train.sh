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
SPEC_EXTRA=""
case "$LANG" in
  es) POCKET_LANG=spanish;;
  fr) POCKET_LANG=french;;
  de) POCKET_LANG=german;;
  ko) POCKET_LANG=english
      # Cross-language fine-tune: english.yaml donor architecture, but the
      # text embedding was reset for the committed ko tokenizer, so the
      # derived eval config must carry it (tokenizer=) and the artifact
      # serves the ko suite (langs=ko). See training/pocket.py
      # build_ko_finetune_args.
      KO_TOKENIZER_ABS="$(cd "$(dirname "$0")/../training/assets/ko" && pwd)/ko_tokenizer.json"
      [ -f "$KO_TOKENIZER_ABS" ] || { echo "ko tokenizer not found: $KO_TOKENIZER_ABS" >&2; exit 1; }
      SPEC_EXTRA=":tokenizer=$KO_TOKENIZER_ABS:langs=ko";;
  *) echo "lang $LANG not yet mapped" >&2; exit 2;;
esac
WEIGHTS="${1:-ops/kaggle/${LANG}_train/out/model.safetensors}"
[ -f "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS" >&2; exit 1; }
WEIGHTS_ABS="$(cd "$(dirname "$WEIGHTS")" && pwd)/$(basename "$WEIGHTS")"

# weights paths contain no colons on this machine; the spec parser splits on ':'
SPEC="pocket:$POCKET_LANG:weights=$WEIGHTS_ABS$SPEC_EXTRA"
# Verbalized twin of the raw spec: same weights through the committed
# runtime verbalizer before the model sees the text (verb: wrapper,
# eval/ttseval/synth/verb_adapter.py; design docs/research/2026-12-23-
# verbalizer-integration-design.md). References stay digit-form; the
# normalization below folds the spoken hypothesis back.
SPEC_VERB="verb:$SPEC"

# All lanes score at v5 (the pinned default): the v4 flags this script used
# to carry are stale after the v5 flip, the migration note forbids
# v4-vs-v5 comparison, and the verbalized lane REQUIRES the v5 fold —
# without it the spoken hypothesis scores against digit references and the
# numbers void reopens. Incumbent references in the final echo are v5 too.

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

echo "== lane 1/3: faster-whisper-small (raw input) =="
.venv/bin/ttseval matrix --synth "$SPEC" --lang "$LANG" \
  --asr faster-whisper:small --runtime kaggle-t4-finetune --hardware mac \
  --checkpoint "$WEIGHTS_ABS"
RAW_RUN_DIR=$(ls -td eval/runs/* | head -1)

echo "== lane 2/3: qwen3-asr-0.6b on the raw run (dual-ASR confound control) =="
echo "run dir: $RAW_RUN_DIR"
.venv/bin/ttseval transcribe "$RAW_RUN_DIR" --asr qwen3:0.6b
.venv/bin/ttseval ingest-asr "$RAW_RUN_DIR" "$RAW_RUN_DIR/transcripts-qwen3-asr-0.6b.jsonl" \
  --backend qwen3-asr-0.6b

echo "== lane 3/3: faster-whisper-small through the verbalizer (verb:$SPEC) =="
.venv/bin/ttseval matrix --synth "$SPEC_VERB" --lang "$LANG" \
  --asr faster-whisper:small --runtime kaggle-t4-finetune --hardware mac \
  --checkpoint "$WEIGHTS_ABS"
VERB_RUN_DIR=$(ls -td eval/runs/* | head -1)

echo "== lane 3b: qwen3-asr-0.6b on the verbalized run =="
echo "run dir: $VERB_RUN_DIR"
.venv/bin/ttseval transcribe "$VERB_RUN_DIR" --asr qwen3:0.6b
.venv/bin/ttseval ingest-asr "$VERB_RUN_DIR" "$VERB_RUN_DIR/transcripts-qwen3-asr-0.6b.jsonl" \
  --backend qwen3-asr-0.6b

echo "== readout: trained raw vs trained verbalized vs incumbents (v5) =="
export READOUT_LANG="$LANG" READOUT_CHECKPOINT="$WEIGHTS_ABS"
.venv/bin/python - <<'PYEOF'
import json, os
from collections import defaultdict

lang = os.environ["READOUT_LANG"]
checkpoint = os.environ["READOUT_CHECKPOINT"]
rows = [json.loads(l) for l in open("eval/db/results.jsonl") if l.strip()]
newest = {}
for r in rows:
    if r.get("kind") != "utterance" or r.get("lang") != lang:
        continue
    if r["extra"].get("normalization_version") != "v5":
        continue
    metric = r["metric"]
    if not (metric.startswith("wer/faster-whisper-small") or metric.startswith("wer/qwen3-asr-0.6b")):
        continue
    key = (r["model"], metric, r["utterance_id"], r.get("checkpoint"))
    if key not in newest or r["timestamp"] > newest[key]["timestamp"]:
        newest[key] = r

def mean(model, metric, ckpt=None, ckpt_exclude=None):
    vals = [r["value"] for (m, me, _, c), r in newest.items()
            if m == model and me == metric
            and (ckpt is None or c == ckpt)
            and (ckpt_exclude is None or c != ckpt_exclude)]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

metrics = (["cer/faster-whisper-small", "cer/qwen3-asr-0.6b"] if lang == "ko"
           else ["wer/faster-whisper-small", "wer/qwen3-asr-0.6b"])
print(f"lang={lang}  normalization=v5  (newest row per model/metric/utterance)")
hdr = f"{'model':<28}" + "".join(f"{m.replace('wer/','').replace('cer/',''):>26}" for m in metrics)
print(hdr)
for label, model, ckpt in [
    ("trained raw (this harvest)", "pocket", checkpoint),
    ("trained verbalized", "verb:pocket", checkpoint),
    ("stock pocket", "pocket", "EXCLUDE_TRAINED"),
    ("kitten-nano (incumbent)", "kitten-nano", None),
    ("kitten-pico (incumbent)", "kitten-pico", None),
    ("piper (incumbent)", "piper", None),
]:
    cells = []
    for m in metrics:
        if ckpt == "EXCLUDE_TRAINED":
            v, n = mean(model, m, ckpt_exclude=checkpoint)
        else:
            v, n = mean(model, m, ckpt=ckpt)
        cells.append(f"{v:>16.4f} (n={n})" if v is not None else f"{'—':>16} (n=0)  ")
    print(f"{label:<28}" + "".join(cells))
print("stock-pocket/incumbent cells exclude this harvest's checkpoint;")
print("trained cells are filtered to it.")
PYEOF

case "$LANG" in
  ko) echo "== done; ko has no incumbent rows yet — first readout sets the baseline ==";;
  *)  echo "== done; incumbent reference values are the v5 cells printed above ==";;
esac
