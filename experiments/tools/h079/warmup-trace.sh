#!/bin/bash
# H079 (dgx-christos): 24 forward-only updates from real 8064, then the H078 opening trace on the warmed
# weights (same microbatch, keys and step: a fresh 8064 conversion with the warmed model.bpk grafted in),
# then the same trace on unchanged 8064 (null diagnostic). Per-update status lines go to OUT/status.txt.
# usage: bash experiments/tools/h079/warmup-trace.sh OUT_DIR
# environment: H077_BIN, H077_OPTIONS as in experiments/tools/h077/common.sh.
source "$(dirname "$0")/../h077/common.sh"
OUT=$1
W=24
# Projected warm-up: 24 x 157.5 s (H077 tier 2) + 70 s setup + 24 x 4.8 s checkpoints = about 66 min; hang
# timeout twice that.
WARMUP_TIMEOUT=7920
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
status "h079 start W=$W warm-up timeout ${WARMUP_TIMEOUT}s"
# Per-update status line from the trainer's metrics: step, seconds, loss, count NLL, gradient norm.
(
  seen=0
  while true; do
    if [ -f "$OUT/warm/metrics.jsonl" ]; then
      jq -c 'select(.kind=="step") | {step,seconds,loss,count_nll:.denoising.denoising_pass.count_nll,gradient_norm,
        own_documents:.denoising.denoising_pass.own_documents,peak:.cuda_memory.peak_committed_bytes}' "$OUT/warm/metrics.jsonl" 2>/dev/null \
        | tail -n +$((seen + 1)) | while read -r line; do status "update $line"; done
      seen=$(jq -c 'select(.kind=="step")' "$OUT/warm/metrics.jsonl" 2>/dev/null | wc -l)
    fi
    sleep 30
  done
) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT
h077_run "$OUT/warm" "$WARMUP_TIMEOUT" 8064 "$W" $((8064 + W))
status "warm-up ended: $(cat "$OUT/warm/train.json" | tr -d '\n')"
kill $WATCH 2>/dev/null || true
jq -e 'select(.kind=="step") | select(.step=='$((8064 + W))')' "$OUT/warm/metrics.jsonl" > /dev/null \
  || { status "warm-up did not reach step $((8064 + W)); no trace"; exit 3; }
H077_MODEL_FROM="$OUT/warm/latest" h077_run "$OUT/trace-warm" 300 0 0
status "warmed trace ended: $(wc -l < "$OUT/trace-warm/opening-trace.jsonl") trace lines"
h077_run "$OUT/trace-base" 300 0 0
status "8064 null trace ended: $(wc -l < "$OUT/trace-base/opening-trace.jsonl") trace lines"
