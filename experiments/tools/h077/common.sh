#!/bin/bash
# Shared by the H077-H081 GPU runs on dgx-christos: a fresh conversion of faithful-run-2 step 8064 into
# OUT/latest (or a copy of a saved bundle) with the production options and the given exposure schedule,
# then one trainer process with the component profile on (opening traces, exposure calls and component
# profiles on stderr), both locks held (taken here unless the caller holds them and sets LOCKS_HELD=1).
# usage (sourced): h077_run OUT TIMEOUT_SECONDS WARMUP_START WARMUP_UPDATES [STOP_AT_STEP, default 8065]
# environment: H077_OPTIONS (production options JSON; default slot-born-opbench/train3/options.json),
#              H077_BIN (directory holding prod_train and convert_bundle built from this commit),
#              H077_MODEL_FROM (optional bundle directory: its model.bpk replaces the converted one and the
#              manifest's sha256 for model.bpk is updated, so the run keeps 8064's loader, step and keys),
#              H077_BUNDLE_FROM (optional saved bundle directory copied as OUT/latest instead of the
#              conversion; the source is only read, and the trainer resumes from the copy).
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SNAPSHOT=/home/christos/dre-scratch/experiments/faithful-run-2/snapshots/8064
SNAPSHOT_MANIFEST=b49113b133e04d5a4cf0a3edb9d561267da2e01742623265425a586fbf38a906
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
h077_run() {
  local out=$1 limit=$2 start=$3 updates=$4 stop=${5:-8065}
  local options=${H077_OPTIONS:-$R5/train3/options.json} bin=${H077_BIN:-$R5/target/release}
  if [ -e "$out/latest" ]; then echo "$out/latest exists; use a fresh OUT" >&2; return 2; fi
  mkdir -p "$out"
  jq --arg out "$out" --argjson start "$start" --argjson updates "$updates" \
    '.output=$out | .exposure_own_probability=0.5 | .exposure_warmup_start_step=$start | .exposure_warmup_updates=$updates' \
    "$options" > "$out/options.json"
  source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
  if [ -z "${LOCKS_HELD:-}" ]; then
    exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
    exec 8<>/tmp/dre-gpu.lock; flock -x 8
  fi
  cd "$SRC/rust"
  if [ -n "${H077_BUNDLE_FROM:-}" ]; then
    cp -a "$H077_BUNDLE_FROM" "$out/latest"
    echo "bundle copied from $H077_BUNDLE_FROM; model.bpk sha256 $(sha256sum "$out/latest/model.bpk" | cut -d' ' -f1)" > "$out/convert.log"
  else
    "$bin/convert_bundle" faithful "$SNAPSHOT" "$out/latest" "$out/options.json" "$SNAPSHOT_MANIFEST" 20261015 > "$out/convert.log" 2>&1
  fi
  if [ -n "${H077_MODEL_FROM:-}" ]; then
    cp "$H077_MODEL_FROM/model.bpk" "$out/latest/model.bpk"
    local model_sha
    model_sha=$(sha256sum "$out/latest/model.bpk" | cut -d' ' -f1)
    jq --arg sha "$model_sha" '(.files[] | select(.file=="model.bpk") | .sha256) |= $sha' "$out/latest/manifest.json" > "$out/manifest.tmp"
    mv "$out/manifest.tmp" "$out/latest/manifest.json"
    echo "model.bpk from $H077_MODEL_FROM sha256 $model_sha" >> "$out/convert.log"
  fi
  export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
  local began rc
  began=$(date +%s.%N)
  set +e
  timeout -s TERM -k 60 "$limit" "$bin/prod_train" --config "$out/options.json" --stop-at-step "$stop" > "$out/train.out" 2> "$out/train.err"
  rc=$?
  set -e
  jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N)-$began" | bc)" --argjson limit "$limit" \
    '{exit:$exit,seconds:$seconds,timeout_seconds:$limit,timed_out:($exit==124)}' > "$out/train.json"
  grep '"kind":"opening_trace"' "$out/train.err" > "$out/opening-trace.jsonl" || true
  grep '"kind":"exposure_call"' "$out/train.err" > "$out/exposure-calls.jsonl" || true
  grep '"kind":"component_profile"' "$out/train.err" > "$out/component-profile.jsonl" || true
}
