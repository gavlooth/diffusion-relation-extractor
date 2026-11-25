#!/bin/bash
# H095 tier 2 (dgx-christos), H093's design with one count network reading every state input:
#   convert    8094 (v15, read only) into the v16 form: convert_bundle count-inputs, seed 95 -> start-v16
#              (count_first widened by zero rows, zero gates: the 8094 law); every read and fit uses it
#   split      count_fit select, seed h092: fit 300, stopping 100, reporting 200 (pinned order, cohort refused)
#   forward    the 600 documents' forward states, read once under the converted 8094 (key set A)
#   round 1    own rollouts of the first 80 fit and 30 stopping documents under the converted 8094 (key set A)
#   first fit  seeds A (1) and B (2) on forward + round 1 -> fit1-A, fit1-B (copies of start-v16; each fit starts
#              from a fresh count network under its seed)
#   round 2    own rollouts of the 80 fit documents under each first fit, each capped at its round-1 calls
#   union fit  each seed on forward + round 1 + its round 2 -> final-A, final-B (copies of start-v16)
#   report     own rollouts of the first 60 reporting documents under each final copy (capped at the largest
#              round-1 count); each final copy's law on the forward reporting states and on the stopping
#              states (own and forward) from their written inputs (count_fit law)
# Limits: a status line per read microbatch and per fit pass in OUT/status.txt; no new output for 15 minutes
# stops the run (HANG); after round 1's first own microbatch a projected total above 115 minutes (1.5 x the
# registered 76.5) stops it (COST_TOO_HIGH). Both locks are held for the whole run; the watchdog holds none.
# usage: bash experiments/tools/h095/run.sh OUT_DIR      (OUT_DIR fresh, under slot-born-opbench/h095)
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=$1
START=$R5/h087/train/latest
BIN=$R5/h095/build/bin
FIT_SHA256=f761e7f7af130dfd172172c8207b87933bbaad0afd1e7b5c50dbde79c4215273
CONVERT_SHA256=c5b6df778e12c2da2e6edeaa5ac4a5d5d1c16a0df57ac40a214052de42b12356
MANIFEST_SHA256=6fb15487585e56ad0a8ff612e197e05e00d501ef50b5b2d138406cae23c06310
MODEL_SHA256=e2531eff1f78badea10e89bec878e26a21916eaef6186402c93e8537ffb1f88b
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
PREPARED=/home/christos/data/dre/relations/prepared
# Own documents read in all: round 1 (80 + 30), round 2 (2 x 80), report (2 x 60).
OWN_DOCUMENTS=390 FIXED_MINUTES=10 COST_LIMIT_MINUTES=115 HANG_SECONDS=900 BATCH=32
case "$OUT" in "$R5"/h095/*) ;; *) echo "OUT must be under $R5/h095" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
[ "$(sha256sum "$BIN/count_fit" | cut -d' ' -f1)" = "$FIT_SHA256" ] || { status "count_fit sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$BIN/convert_bundle" | cut -d' ' -f1)" = "$CONVERT_SHA256" ] || { status "convert_bundle sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$START/manifest.json" | cut -d' ' -f1)" = "$MANIFEST_SHA256" ] || { status "start manifest differs; not run"; exit 3; }
[ "$(sha256sum "$INVENTORY" | cut -d' ' -f1)" = "$INVENTORY_SHA256" ] || { status "trusted inventory differs; not run"; exit 3; }
model=$(sha256sum "$START/model.bpk" | cut -d' ' -f1); steps=$(jq .optimizer_steps "$START/manifest.json")
echo "$model" > "$OUT/start-model.sha256"
[ "$model" = "$MODEL_SHA256" ] && [ "$steps" = 8094 ] || { status "start is not the 8094 model ($steps, $model); not run"; exit 3; }
status "h095 start from $START (optimizer_steps $steps, model.bpk $model), count_fit $FIT_SHA256, convert_bundle $CONVERT_SHA256"
STARTED=$(date +%s)
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1

(
  set +e
  exec 8>&- 9>&-   # the locks belong to the run, not to the watchdog
  checked=0 shown=""
  while true; do
    sleep 30
    newest=$(find "$OUT" -type f -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1)
    if [ $(( $(date +%s) - newest )) -gt "$HANG_SECONDS" ]; then
      status "HANG: no output for ${HANG_SECONDS}s"; echo HANG > "$OUT/stopped"; pkill -TERM -f "(count_fit|convert_bundle) .*$OUT/"; exit 0
    fi
    latest=$(ls -t "$OUT"/*.jsonl 2>/dev/null | head -1)
    if [ -n "$latest" ]; then
      progress=$(grep -E '"kind":"(read_progress|fit_pass)"' "$latest" | tail -1)
      [ -n "$progress" ] && [ "$progress" != "$shown" ] && { shown=$progress; status "progress $(basename "$latest" .jsonl) $progress"; }
    fi
    if [ "$checked" = 0 ] && [ -f "$OUT/r1-own.jsonl" ] && grep -q '"kind":"read_progress"' "$OUT/r1-own.jsonl"; then
      checked=1
      line=$(grep '"kind":"read_progress"' "$OUT/r1-own.jsonl" | head -1)
      # Elapsed, plus every own document left at round 1's first-microbatch rate, plus fits and starts.
      projected=$(echo "$line" | jq --argjson elapsed $(( $(date +%s) - STARTED )) --argjson total "$OWN_DOCUMENTS" --argjson fixed "$FIXED_MINUTES" \
        '($elapsed + .seconds / .documents_done * ($total - .documents_done)) / 60 + $fixed')
      status "cost projection after round 1's first own microbatch: $projected minutes (limit $COST_LIMIT_MINUTES)"
      if [ "$(echo "$projected > $COST_LIMIT_MINUTES" | bc)" = 1 ]; then
        status "COST_TOO_HIGH"; echo COST_TOO_HIGH > "$OUT/stopped"; pkill -TERM -f "(count_fit|convert_bundle) .*$OUT/"; exit 0
      fi
    fi
  done
) &
WATCH=$!
trap 'kill $WATCH 2>/dev/null || true' EXIT

stopped() { [ -e "$OUT/stopped" ]; }
run_step() {  # name, then count_fit arguments
  local name=$1; shift
  status "$name: count_fit $*"
  set +e
  timeout -s TERM -k 30 $((COST_LIMIT_MINUTES * 60)) "$BIN/count_fit" "$@" 2> "$OUT/$name.err" > "$OUT/$name.done"
  local rc=$?
  set -e
  stopped && exit 3
  [ "$rc" = 0 ] || { status "$name failed ($rc): $(tail -1 "$OUT/$name.err")"; echo FAILED > "$OUT/stopped"; exit 4; }
  status "$name: $(cat "$OUT/$name.done")"
}
read_args() { echo --inventory "$INVENTORY" --prepared "$PREPARED" --split "$OUT/split.json" --key-set A --batch "$BATCH"; }

status "convert: convert_bundle count-inputs $START $OUT/start-v16"
set +e
timeout -s TERM -k 30 1200 "$BIN/convert_bundle" count-inputs "$START" "$OUT/start-v16" "$MANIFEST_SHA256" 95 > "$OUT/convert.done" 2> "$OUT/convert.err"
rc=$?
set -e
stopped && exit 3
[ "$rc" = 0 ] || { status "convert failed ($rc): $(tail -1 "$OUT/convert.err")"; echo FAILED > "$OUT/stopped"; exit 4; }
status "convert: $(jq -c '{output, model: .loaded.model}' "$OUT/convert.done")"
BUNDLE=$OUT/start-v16

run_step split select --inventory "$INVENTORY" --seed h092 --sizes 300,100,200 --refuse "$COHORT" --out "$OUT/split.json"
run_step fwd read --bundle "$BUNDLE" $(read_args) --parts fit,stopping,reporting --branch forward --out "$OUT/fwd.jsonl"
run_step r1-own read --bundle "$BUNDLE" $(read_args) --parts fit,stopping --first fit=80,stopping=30 --branch own --out "$OUT/r1-own.jsonl"
for seed in A B; do
  number=$([ "$seed" = A ] && echo 1 || echo 2)
  run_step "fit1-$seed" fit --bundle "$BUNDLE" --states "$OUT/fwd.jsonl,$OUT/r1-own.jsonl" --seed "$number" --out "$OUT/fit1-$seed" --log "$OUT/fit1-$seed-log.jsonl"
done
for seed in A B; do
  run_step "r2-own-$seed" read --bundle "$OUT/fit1-$seed" $(read_args) --parts fit --first fit=80 --branch own \
    --call-caps "$OUT/r1-own.jsonl" --cap per-document --out "$OUT/r2-own-$seed.jsonl"
done
for seed in A B; do
  number=$([ "$seed" = A ] && echo 1 || echo 2)
  run_step "final-$seed" fit --bundle "$BUNDLE" --states "$OUT/fwd.jsonl,$OUT/r1-own.jsonl,$OUT/r2-own-$seed.jsonl" --seed "$number" \
    --out "$OUT/final-$seed" --log "$OUT/final-$seed-log.jsonl"
done
for seed in A B; do
  run_step "report-$seed-own" read --bundle "$OUT/final-$seed" $(read_args) --parts reporting --first reporting=60 --branch own \
    --call-caps "$OUT/r1-own.jsonl" --cap largest --out "$OUT/report-$seed-own.jsonl"
  run_step "report-$seed-forward" law --bundle "$OUT/final-$seed" --states "$OUT/fwd.jsonl" --part reporting --out "$OUT/report-$seed-forward.jsonl"
  run_step "stop-$seed-forward" law --bundle "$OUT/final-$seed" --states "$OUT/fwd.jsonl" --part stopping --out "$OUT/stop-$seed-forward.jsonl"
  run_step "stop-$seed-own" law --bundle "$OUT/final-$seed" --states "$OUT/r1-own.jsonl" --part stopping --out "$OUT/stop-$seed-own.jsonl"
done
status "h095 tier 2 reads and fits ended after $(( ($(date +%s) - STARTED) / 60 )) minutes"
