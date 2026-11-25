#!/bin/bash
# Shared by the H077 GPU tiers on dgx-christos: a fresh conversion of faithful-run-2 step 8064 into
# OUT/latest with the production options and the given exposure schedule, then one trainer process
# with the component profile on (opening traces and exposure calls on stderr), both locks held.
# usage (sourced): h077_run OUT TIMEOUT_SECONDS WARMUP_START WARMUP_UPDATES
# environment: H077_OPTIONS (production options JSON; default slot-born-opbench/train3/options.json),
#              H077_BIN (directory holding prod_train and convert_bundle built from this commit).
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SNAPSHOT=/home/christos/dre-scratch/experiments/faithful-run-2/snapshots/8064
SNAPSHOT_MANIFEST=b49113b133e04d5a4cf0a3edb9d561267da2e01742623265425a586fbf38a906
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
h077_run() {
  local out=$1 limit=$2 start=$3 updates=$4
  local options=${H077_OPTIONS:-$R5/train3/options.json} bin=${H077_BIN:-$R5/target/release}
  if [ -e "$out/latest" ]; then echo "$out/latest exists; use a fresh OUT" >&2; return 2; fi
  mkdir -p "$out"
  jq --arg out "$out" --argjson start "$start" --argjson updates "$updates" \
    '.output=$out | .exposure_own_probability=0.5 | .exposure_warmup_start_step=$start | .exposure_warmup_updates=$updates' \
    "$options" > "$out/options.json"
  source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
  exec 8<>/tmp/dre-gpu.lock; flock -x 8
  cd "$SRC"
  "$bin/convert_bundle" faithful "$SNAPSHOT" "$out/latest" "$out/options.json" "$SNAPSHOT_MANIFEST" 20261015 > "$out/convert.log" 2>&1
  export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
  local began rc
  began=$(date +%s.%N)
  set +e
  timeout -s TERM -k 60 "$limit" "$bin/prod_train" --config "$out/options.json" --stop-at-step 8065 > "$out/train.out" 2> "$out/train.err"
  rc=$?
  set -e
  jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N)-$began" | bc)" --argjson limit "$limit" \
    '{exit:$exit,seconds:$seconds,timeout_seconds:$limit,timed_out:($exit==124)}' > "$out/train.json"
  grep '"kind":"opening_trace"' "$out/train.err" > "$out/opening-trace.jsonl" || true
  grep '"kind":"exposure_call"' "$out/train.err" > "$out/exposure-calls.jsonl" || true
}
