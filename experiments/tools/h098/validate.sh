#!/bin/bash
# H098 tier 3 (dgx-christos): one validation of H096 final-A (step 8094, fitted v17 count network) with the futility stop,
# eval_modes --modes proposed on the frozen 20-document report cohort with the trusted inventory, in ONE run.
# The bundle is only read (eval_modes writes nothing beside it), so it is used in place. No per-document
# deadline file: the run-level kill rule (rule.sh) bounds the cost.
# After the first progress line the projection for the whole cohort goes to OUT/status.txt and
# OUT/projection.json. The run stops (COST_TOO_HIGH) if no batch finished after 1,500 s or the projection
# exceeds 120 minutes; otherwise it runs to the end under a hang timeout of 2 x the projection.
# One status line per progress line goes to OUT/status.txt.
# usage: bash experiments/tools/h098/validate.sh OUT_DIR   (fresh, under slot-born-opbench/h098)
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
source "$(dirname "$0")/rule.sh"
BIN=$R5/h098/build/bin/eval_modes
BIN_SHA256=a1d0685bc323e20623f4254ab2f6ba9e67979383fe6ef06ce62e1a56919f14b9
BUNDLE=$R5/h096/run/final-A
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
# Outer bound only: the first-batch limit plus twice the largest allowed projection.
OUTER=$((H084_FIRST_BATCH_LIMIT + 2 * H084_PROJECTION_LIMIT))
OUT=$1
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
status "h098 start: bundle $BUNDLE optimizer_steps $(jq .optimizer_steps "$BUNDLE/manifest.json") model.bpk $(jq -r '.files[]|select(.file=="model.bpk")|.sha256' "$BUNDLE/manifest.json")"
ARGS=(--bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 8192
  --documents 20 --cohort "$COHORT" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256"
  --modes proposed --threads 1)
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
cd "$SRC/rust"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1
began=$(date +%s.%N)
set +e
timeout -s TERM -k 60 "$OUTER" "$BIN" "${ARGS[@]}" > "$OUT/eval.out" 2> "$OUT/eval.err" &
PID=$!
seen=0 first="" first_at="" hang="" stopped=""
since() { echo "$(date +%s.%N) - $began" | bc; }
while kill -0 "$PID" 2>/dev/null; do
  grep -E '^ProposedEntities [0-9]+/[0-9]+ documents' "$OUT/eval.err" > "$OUT/progress.tmp" 2>/dev/null
  total=$(wc -l < "$OUT/progress.tmp")
  while [ "$seen" -lt "$total" ]; do
    seen=$((seen + 1))
    line=$(sed -n "${seen}p" "$OUT/progress.tmp")
    status "progress $line"
    if [ -z "$first" ]; then first=$line first_at=$(since); fi
  done
  read -r action a b <<< "$(h084_rule "$(since)" "$first" "$first_at")"
  if [ "$action" = continue ] && [ -z "$hang" ]; then
    hang=$b
    jq -n --arg line "$first" --argjson at "$first_at" --argjson projection "$a" --argjson hang "$b" \
      '{first_progress_line:$line,seconds_since_start:$at,projected_seconds:$projection,hang_seconds:$hang}' > "$OUT/projection.json"
    status "projection ${a}s for the cohort; hang timeout ${b}s from the start"
  fi
  if [ "$action" = stop ]; then
    stopped=$a
    [ -n "$b" ] && jq -n --arg line "$first" --argjson at "$first_at" --argjson projection "$b" \
      '{first_progress_line:$line,seconds_since_start:$at,projected_seconds:$projection}' > "$OUT/projection.json"
    status "STOP ($a${b:+, projection ${b}s}): COST_TOO_HIGH"; kill -TERM "$PID"; break
  fi
  if [ -n "$hang" ] && awk -v n="$(since)" -v h="$hang" 'BEGIN{exit !(n > h)}'; then
    stopped=hang_timeout; status "STOP: hang timeout ${hang}s reached"; kill -TERM "$PID"; break
  fi
  sleep 5
done
wait "$PID"; rc=$?
set -e
rm -f "$OUT/progress.tmp"
jq -n --argjson exit "$rc" --argjson seconds "$(since)" --arg stopped "$stopped" \
  '{exit:$exit,seconds:$seconds,stopped:(if $stopped=="" then null else $stopped end)}' > "$OUT/run.json"
status "eval ended: $(tr -d '\n' < "$OUT/run.json")"
