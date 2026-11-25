#!/bin/bash
# H082 (H081 with the critic's R1 and R2; dgx-christos): one profiled training update under the registered 0.5 own/forward mix from H080's
# warmed checkpoint (step 8088). The warmed bundle is copied into OUT/latest (the source is only read) and
# the trainer resumes from the copy with --stop-at-step 8089 under the hang timeout of 1,260 s.
# The options are H080's saved warm-up options with only the output changed: the trainer refuses a resume
# whose warm-up options differ from the saved ones, and the saved window 8064-8087 has ended, so step 8088
# runs the registered mix. One status line per exposure call and the final update line go to OUT/status.txt.
# usage: bash experiments/tools/h081/mixed-update.sh OUT_DIR
# environment: H077_BIN as in experiments/tools/h077/common.sh.
source "$(dirname "$0")/../h077/common.sh"
OUT=$1
WARM=$R5/h080/warm
LIMIT=1260
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
status "h081 start from $WARM/latest (model.bpk sha256 $(cat "$WARM/final-model.sha256")) hang timeout ${LIMIT}s"
(
  set +e
  seen=0 done_update=0
  while true; do
    if [ -f "$OUT/train.err" ]; then
      grep '"kind":"exposure_call"' "$OUT/train.err" 2>/dev/null \
        | jq -c '{call,rows_advancing,widest_slots,total_slots,operations,seconds}' > "$OUT/calls.tmp"
      total=$(wc -l < "$OUT/calls.tmp")
      while [ "$seen" -lt "$total" ]; do
        seen=$((seen + 1))
        status "exposure call $(sed -n "${seen}p" "$OUT/calls.tmp")"
      done
    fi
    if [ "$done_update" -eq 0 ] && [ -f "$OUT/metrics.jsonl" ]; then
      line=$(jq -c 'select(.kind=="step") | {step,seconds,loss,gradient_norm,count_nll:.denoising.denoising_pass.count_nll,
        own_documents:.denoising.denoising_pass.own_documents,peak:.cuda_memory.peak_committed_bytes}' "$OUT/metrics.jsonl" 2>/dev/null | head -1)
      if [ -n "$line" ]; then status "update $line"; done_update=1; fi
    fi
    sleep 10
  done
) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT
H077_OPTIONS="$WARM/options.json" H077_BUNDLE_FROM="$WARM/latest" h077_run "$OUT" "$LIMIT" 8064 24 8089
sleep 15
kill $WATCH 2>/dev/null || true
rm -f "$OUT/calls.tmp"
status "trainer ended: $(tr -d '\n' < "$OUT/train.json")"
