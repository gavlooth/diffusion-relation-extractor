#!/usr/bin/env bash
# H126 tier 3 (tests[2]): the same two training updates from one copy of the stopped run's latest bundle, under
# the pinned prod_train (control) and under H126's (treatment). Same options, loader cursor and seed, so both arms
# train on the same batches. The run must be stopped: the script refuses a running driver and takes runner.lock
# without waiting.
set -euo pipefail

X=/home/christos/dre-scratch/experiments
RUN_DIR=${RUN_DIR:-$X/slot-born-run-1}
H126_ROOT=${H126_ROOT:-$X/H126}
UPDATES=${UPDATES:-2}
OPTIONS=$RUN_DIR/options.json
KERNEL_SRC=$RUN_DIR/src/rust
OUT=${OUT:-$H126_ROOT/tier3}
READ_MJS=${READ_MJS:-$X/work/src/experiments/tools/h126/read.mjs}
FAST_CORES=5-9,15-19

if systemctl --user is-active -q dre-joint-run@slot-born-run-1; then echo "the run's driver is active" >&2; exit 2; fi
exec 9<>"$X/runner.lock"
flock -n 9 || { echo "runner.lock is held" >&2; exit 2; }

[ ! -e "$OUT" ] || { echo "$OUT exists; a test writes a new directory and removes no earlier result" >&2; exit 2; }
mkdir -p "$OUT/kernel-environment/target" "$OUT/source"
cp "$KERNEL_SRC/burn.toml" "$KERNEL_SRC/cubecl.toml" "$OUT/kernel-environment/"
: > "$OUT/kernel-environment/Cargo.toml"
if [[ -d "$KERNEL_SRC/target/environment" ]]; then
  cp -a --reflink=auto "$KERNEL_SRC/target/environment" "$OUT/kernel-environment/target/environment"
fi

cp -a --reflink=auto "$RUN_DIR/run/latest" "$OUT/source/latest"
SOURCE_MANIFEST_SHA=$(sha256sum "$OUT/source/latest/manifest.json" | cut -d' ' -f1)
START_STEP=$(jq .next_step "$OUT/source/latest/resume.json")
STOP_STEP=$((START_STEP + UPDATES))
SOURCE_SKIPPED=$(jq '(.skipped_batches // []) | length' "$OUT/source/latest/resume.json")

export BURN_DEVICE=cuda
export DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
export DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export CUDA_CACHE_MAXSIZE=8589934592
export CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
export RUST_MIN_STACK=16777216
export RUST_BACKTRACE=1

run_arm() {
  local arm=$1 bin=$2
  mkdir -p "$OUT/$arm"
  cp -a --reflink=auto "$OUT/source/latest" "$OUT/$arm/latest"
  jq --arg output "$OUT/$arm" '.output = $output' "$OPTIONS" > "$OUT/$arm-options.json"
  echo "[$(date -Is)] H126 tier 3 $arm updates $((START_STEP + 1))..$STOP_STEP"
  local started=$(date +%s) rc=0
  timeout --verbose --signal=TERM --kill-after=30 570 \
    taskset -c "$FAST_CORES" env -C "$OUT/kernel-environment" \
    "$bin" --config "$OUT/$arm-options.json" --stop-at-step "$STOP_STEP" \
    > "$OUT/$arm-train.log" 2>&1 || rc=$?
  jq -n --argjson exit "$rc" --argjson wall_seconds "$(( $(date +%s) - started ))" \
    --arg prod_train_sha256 "$(sha256sum "$bin" | cut -d' ' -f1)" \
    '{exit:$exit,wall_seconds:$wall_seconds,prod_train_sha256:$prod_train_sha256}' > "$OUT/$arm-exit.json"
}

run_arm control "$RUN_DIR/bin/prod_train"
run_arm treatment "$H126_ROOT/bin/prod_train"

jq -n \
  --arg source_bundle "$RUN_DIR/run/latest" \
  --arg source_manifest_sha256 "$SOURCE_MANIFEST_SHA" \
  --arg control_source "$(tail -1 "$RUN_DIR/binaries.sha256")" \
  --arg treatment_source "$(tail -1 "$H126_ROOT/bin/built.sha256")" \
  --argjson start_step "$START_STEP" --argjson stop_step "$STOP_STEP" \
  --argjson source_skipped_batches "$SOURCE_SKIPPED" \
  --argjson memory_limit_bytes "$DRE_CUDA_MEMORY_LIMIT_BYTES" \
  --slurpfile control "$OUT/control-exit.json" --slurpfile treatment "$OUT/treatment-exit.json" \
  '{source_bundle:$source_bundle,source_manifest_sha256:$source_manifest_sha256,
    control_source:$control_source,treatment_source:$treatment_source,start_step:$start_step,stop_step:$stop_step,
    source_skipped_batches:$source_skipped_batches,memory_limit_bytes:$memory_limit_bytes,
    control:$control[0],treatment:$treatment[0]}' > "$OUT/meta.json"

"$HOME/.bun/bin/bun" "$READ_MJS" tier3 "$OUT"
rm -rf "$OUT/kernel-environment" "$OUT/source" "$OUT/control/latest" "$OUT/treatment/latest"
