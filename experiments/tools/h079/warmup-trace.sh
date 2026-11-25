#!/bin/bash
# H080 (dgx-christos): 24 forward-only updates from real 8064, then the H078 opening trace on the warmed
# weights (same microbatch, keys and step: a fresh 8064 conversion with the warmed model.bpk grafted in),
# then the same trace on unchanged 8064 (comparison base and noise check). Per-update status lines go to
# OUT/status.txt; the final checkpoint's model.bpk sha256 goes to OUT/warm/final-model.sha256.
# The warm-up stops itself when an update takes more than 2 x 157.5 s three times in a row or a loss or
# gradient norm is not finite.
# usage: bash experiments/tools/h079/warmup-trace.sh OUT_DIR
# environment: H077_BIN, H077_OPTIONS as in experiments/tools/h077/common.sh.
source "$(dirname "$0")/../h077/common.sh"
OUT=$1
W=24
# Projected warm-up: 24 x 157.5 s (H077 tier 2) + 70 s setup + 24 x 4.8 s checkpoints = about 66 min; hang
# timeout twice that.
WARMUP_TIMEOUT=7920
SLOW=315
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
status "h080 start W=$W warm-up timeout ${WARMUP_TIMEOUT}s"
# Per-update status line from the trainer's metrics, and the stop rule.
(
  set +e
  seen=0 slow=0
  while true; do
    if [ -f "$OUT/warm/metrics.jsonl" ]; then
      jq -c 'select(.kind=="step") | {step,seconds,loss,count_nll:.denoising.denoising_pass.count_nll,gradient_norm,
        own_documents:.denoising.denoising_pass.own_documents,peak:.cuda_memory.peak_committed_bytes}' "$OUT/warm/metrics.jsonl" 2>/dev/null \
        > "$OUT/warm/updates.jsonl.tmp" && mv "$OUT/warm/updates.jsonl.tmp" "$OUT/warm/updates.jsonl"
      total=$(wc -l < "$OUT/warm/updates.jsonl")
      while [ "$seen" -lt "$total" ]; do
        seen=$((seen + 1))
        line=$(sed -n "${seen}p" "$OUT/warm/updates.jsonl")
        status "update $line"
        # serde_json writes a non-finite float as null, so finite means a JSON number here.
        if [ "$(echo "$line" | jq '((.loss|type)=="number") and ((.gradient_norm|type)=="number")')" != true ]; then
          status "STOP: non-finite loss or gradient norm"; pkill -TERM -f "prod_train --config $OUT/warm/options.json"; exit 0
        fi
        if [ "$(echo "$line" | jq ".seconds > $SLOW")" = true ]; then slow=$((slow + 1)); else slow=0; fi
        if [ "$slow" -ge 3 ]; then
          status "STOP: three updates in a row over ${SLOW}s"; pkill -TERM -f "prod_train --config $OUT/warm/options.json"; exit 0
        fi
      done
    fi
    sleep 20
  done
) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT
h077_run "$OUT/warm" "$WARMUP_TIMEOUT" 8064 "$W" $((8064 + W))
sleep 25
kill $WATCH 2>/dev/null || true
status "warm-up ended: $(tr -d '\n' < "$OUT/warm/train.json")"
if grep -q '^.* STOP:' "$OUT/status.txt"; then status "stopped by the stop rule; no trace"; exit 3; fi
jq -e 'select(.kind=="step") | select(.step=='$((8064 + W))')' "$OUT/warm/metrics.jsonl" > /dev/null \
  || { status "warm-up did not reach step $((8064 + W)); no trace"; exit 3; }
sha256sum "$OUT/warm/latest/model.bpk" | cut -d' ' -f1 > "$OUT/warm/final-model.sha256"
H077_MODEL_FROM="$OUT/warm/latest" h077_run "$OUT/trace-warm" 300 0 0
status "warmed trace ended: $(wc -l < "$OUT/trace-warm/opening-trace.jsonl") trace lines"
h077_run "$OUT/trace-base" 300 0 0
status "8064 rerun trace ended: $(wc -l < "$OUT/trace-base/opening-trace.jsonl") trace lines"
