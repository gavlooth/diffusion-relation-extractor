#!/bin/bash
# H091 tier 2 (dgx-christos): read trusted training documents' pre-opening states from the frozen 8094
# model, fit the count law's three layers, re-read the own rollouts under each first fit, fit on the
# union, and read the 200 reporting documents under each final copy with key sets A and B.
#   split      count_fit select: fit 100, stopping 50, reporting 200 (pinned order, cohort refused)
#   round 1    8094 law, key set A: forward and own states of the fit and stopping parts
#   first fit  seeds A (1) and B (2) on round 1 -> fit1-A, fit1-B (copies of 8094)
#   round 2    own states of the fit and stopping parts under fit1-A and fit1-B (key set A)
#   union fit  each seed on round 1 plus its round 2 -> final-A, final-B (copies of 8094)
#   report     reporting part, forward and own, under final-A and final-B, key sets A and B
# Limits: a status line per read microbatch and per fit pass in OUT/status.txt; no new line in any
# output for 15 minutes stops the run (HANG); after round 1's first 3 own microbatches a projected
# total above 165 minutes stops it (COST_TOO_HIGH). Both locks are held for the whole run.
# usage: bash experiments/tools/h091/run.sh OUT_DIR      (OUT_DIR fresh, under slot-born-opbench/h091)
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
START=$R5/h087/train/latest
BIN=$R5/h091/build/bin
FIT_SHA256=dc13d73239c9d56b4320f42c46c259089c00d9082c91e3f477ad514127aba3ec
MODEL_SHA256=e2531eff1f78badea10e89bec878e26a21916eaef6186402c93e8537ffb1f88b
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
PREPARED=/home/christos/data/dre/relations/prepared
# BATCH: documents per read microbatch (run 1 at 16 read forward states at ~4.8 s per document with the GPU ~40% busy).
OWN_ROLLOUTS=1250 REPORT_FORWARD_DOCUMENTS=800 COST_LIMIT_MINUTES=165 HANG_SECONDS=900 BATCH=32
case "$OUT" in "$R5"/h091/*) ;; *) echo "OUT must be under $R5/h091" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
[ "$(sha256sum "$BIN/count_fit" | cut -d' ' -f1)" = "$FIT_SHA256" ] || { status "count_fit sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$INVENTORY" | cut -d' ' -f1)" = "$INVENTORY_SHA256" ] || { status "trusted inventory differs; not run"; exit 3; }
model=$(sha256sum "$START/model.bpk" | cut -d' ' -f1); steps=$(jq .optimizer_steps "$START/manifest.json")
echo "$model" > "$OUT/start-model.sha256"
[ "$model" = "$MODEL_SHA256" ] && [ "$steps" = 8094 ] || { status "start is not the 8094 model ($steps, $model); not run"; exit 3; }
status "h091 start from $START (optimizer_steps $steps, model.bpk $model), count_fit $FIT_SHA256"
STARTED=$(date +%s)
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1

# Watchdog: HANG when no output grows for HANG_SECONDS; COST_TOO_HIGH from round 1's first 3 own microbatches.
(
  set +e
  exec 8>&- 9>&-   # the locks belong to the run, not to the watchdog
  checked=0 shown=""
  while true; do
    sleep 30
    newest=$(find "$OUT" -type f -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1)
    if [ $(( $(date +%s) - newest )) -gt "$HANG_SECONDS" ]; then
      status "HANG: no output for ${HANG_SECONDS}s"; echo HANG > "$OUT/stopped"; pkill -TERM -f "count_fit .*$OUT/"; exit 0
    fi
    latest=$(ls -t "$OUT"/*.jsonl "$OUT"/*-log.jsonl 2>/dev/null | head -1)
    if [ -n "$latest" ]; then
      progress=$(grep -E '"kind":"(read_progress|fit_pass)"' "$latest" | tail -1)
      [ -n "$progress" ] && [ "$progress" != "$shown" ] && { shown=$progress; status "progress $(basename "$latest" .jsonl) $progress"; }
    fi
    if [ "$checked" = 0 ] && [ -f "$OUT/r1-own.jsonl" ] && [ "$(grep -c '"kind":"read_progress"' "$OUT/r1-own.jsonl")" -ge 3 ]; then
      checked=1
      line=$(grep '"kind":"read_progress"' "$OUT/r1-own.jsonl" | sed -n 3p)
      # Elapsed, plus the own rollouts left at round 1's own rate, plus the report's forward reads at round 1's forward rate.
      forward_rate=$(jq -s 'map(select(.kind=="read_complete"))[0] | .seconds / .documents' "$OUT/r1-forward.jsonl")
      projected=$(echo "$line" | jq --argjson elapsed $(( $(date +%s) - STARTED )) --argjson total "$OWN_ROLLOUTS" \
        --argjson forward "$forward_rate" --argjson report "$REPORT_FORWARD_DOCUMENTS" \
        '($elapsed + .seconds / .documents_done * ($total - .documents_done) + $forward * $report) / 60')
      status "cost projection after 3 own microbatches: $projected minutes (limit $COST_LIMIT_MINUTES)"
      if [ "$(echo "$projected > $COST_LIMIT_MINUTES" | bc)" = 1 ]; then
        status "COST_TOO_HIGH"; echo COST_TOO_HIGH > "$OUT/stopped"; pkill -TERM -f "count_fit .*$OUT/"; exit 0
      fi
    fi
  done
) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT

stopped() { [ -e "$OUT/stopped" ]; }
read_states() {  # name bundle parts branch key_set
  local name=$1
  status "read $name: $2 parts $3 $4 key set $5"
  set +e
  timeout -s TERM -k 30 $((COST_LIMIT_MINUTES * 60)) "$BIN/count_fit" read --bundle "$2" --inventory "$INVENTORY" --prepared "$PREPARED" \
    --split "$OUT/split.json" --parts "$3" --branch "$4" --key-set "$5" --batch "$BATCH" --out "$OUT/$name.jsonl" 2> "$OUT/$name.err" \
    | tee -a "$OUT/$name.done" > /dev/null
  local rc=${PIPESTATUS[0]}
  set -e
  stopped && exit 3
  [ "$rc" = 0 ] || { status "read $name failed ($rc): $(tail -1 "$OUT/$name.err")"; echo FAILED > "$OUT/stopped"; exit 4; }
  status "read $name: $(jq -c '{states,documents,seconds,peak:.cuda_memory.peak_committed_bytes}' "$OUT/$name.done")"
}
fit_layers() {  # name states seed
  status "fit $1: states $2 seed $3"
  set +e
  timeout -s TERM -k 30 3600 "$BIN/count_fit" fit --bundle "$START" --states "$2" --seed "$3" --out "$OUT/$1" --log "$OUT/$1-log.jsonl" \
    2> "$OUT/$1.err" > "$OUT/$1.done"
  local rc=$?
  set -e
  stopped && exit 3
  [ "$rc" = 0 ] || { status "fit $1 failed ($rc): $(tail -1 "$OUT/$1.err")"; echo FAILED > "$OUT/stopped"; exit 4; }
  status "fit $1: $(jq -c '{passes,model_sha256}' "$OUT/$1.done") chosen $(jq -c 'select(.kind=="fit_chosen")' "$OUT/$1-log.jsonl")"
}

"$BIN/count_fit" select --inventory "$INVENTORY" --seed h091 --sizes 100,50,200 --refuse "$COHORT" --out "$OUT/split.json" > "$OUT/split.done"
status "split: $(cat "$OUT/split.done")"
read_states r1-forward "$START" fit,stopping forward A
read_states r1-own "$START" fit,stopping own A
for seed in A B; do
  number=$([ "$seed" = A ] && echo 1 || echo 2)
  fit_layers "fit1-$seed" "$OUT/r1-forward.jsonl,$OUT/r1-own.jsonl" "$number"
done
for seed in A B; do read_states "r2-own-$seed" "$OUT/fit1-$seed" fit,stopping own A; done
for seed in A B; do
  number=$([ "$seed" = A ] && echo 1 || echo 2)
  fit_layers "final-$seed" "$OUT/r1-forward.jsonl,$OUT/r1-own.jsonl,$OUT/r2-own-$seed.jsonl" "$number"
done
for seed in A B; do
  for key in A B; do
    read_states "report-$seed-$key-forward" "$OUT/final-$seed" reporting forward "$key"
    read_states "report-$seed-$key-own" "$OUT/final-$seed" reporting own "$key"
  done
done
status "h091 tier 2 reads and fits ended after $(( ($(date +%s) - STARTED) / 60 )) minutes"
