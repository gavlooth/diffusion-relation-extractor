#!/usr/bin/env bash
# H126 tier 2 (tests[1]): same-snapshot paired extraction, the pinned binary against the H126 binary.
# Control: the driver's saved validations of the same snapshots (RUN_DIR/validation/STEP, written by the pinned
#   library-tests). RERUN_DOCS of RERUN_STEP run again under the pinned binary, to measure how exactly a rerun
#   reproduces a saved validation.
# Treatment: the same snapshots under H126's library-tests with the driver's environment and limits, one document
#   per process, one process at a time.
# The run must be stopped: the script refuses a running driver and takes runner.lock without waiting.
set -euo pipefail

X=/home/christos/dre-scratch/experiments
RUN_DIR=${RUN_DIR:-$X/slot-born-run-1}
H126_ROOT=${H126_ROOT:-$X/H126}
STEPS=${STEPS:-"9438 9486 9534"}
QUICK_DOCS=${QUICK_DOCS:-"16 4 17 18"}
SMALL_STEP=${SMALL_STEP:-9534}
SMALL_DOCS=${SMALL_DOCS:-"2 3 5 6 14 29"}
RERUN_STEP=${RERUN_STEP:-9534}
RERUN_DOCS=${RERUN_DOCS:-"4 17"}
CONTROL_BIN=$RUN_DIR/bin/library-tests
TREATMENT_BIN=$H126_ROOT/bin/library-tests
OPTIONS=$RUN_DIR/options.json
KERNEL_SRC=$RUN_DIR/src
OUT=${OUT:-$H126_ROOT/tier2}
READ_MJS=${READ_MJS:-$X/work/src/experiments/tools/h126/read.mjs}
FAST_CORES=5-9,15-19
NATIVE54_TEST='eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu'

if systemctl --user is-active -q dre-joint-run@slot-born-run-1; then echo "the run's driver is active" >&2; exit 2; fi
exec 9<>"$X/runner.lock"
flock -n 9 || { echo "runner.lock is held" >&2; exit 2; }

rm -rf "$OUT"
mkdir -p "$OUT/kernel-environment/target"
cp "$KERNEL_SRC/burn.toml" "$KERNEL_SRC/cubecl.toml" "$OUT/kernel-environment/"
: > "$OUT/kernel-environment/Cargo.toml"
if [[ -d "$KERNEL_SRC/target/environment" ]]; then
  cp -a --reflink=auto "$KERNEL_SRC/target/environment" "$OUT/kernel-environment/target/environment"
fi

export BURN_DEVICE=cuda
export DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
export DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export CUDA_CACHE_MAXSIZE=8589934592
export CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
export RUST_MIN_STACK=16777216
export RUST_BACKTRACE=1
export DRE_TEST_GPU=1
export DRE_COMPONENT_PROFILE=1
export DRE_INTEGRATION_OPTIONS="$OPTIONS"
export DRE_NATIVE54_TRAJECTORIES=$(jq .validation.trajectories "$RUN_DIR/run.json")
export DRE_MAX_SLOTS=$(jq .validation.max_slots "$RUN_DIR/run.json")
export DRE_MAX_CALLS=$(jq .validation.max_calls "$RUN_DIR/run.json")

run_doc() {
  local arm=$1 bin=$2 step=$3 doc=$4
  mkdir -p "$OUT/$arm/$step"
  echo "[$(date -Is)] H126 tier 2 $arm step=$step doc=$doc"
  DRE_INTEGRATION_BUNDLE="$RUN_DIR/snapshots/$step" DRE_NATIVE54_DOCUMENTS="$doc" \
    timeout --verbose -k 30 420 \
    taskset -c "$FAST_CORES" env -C "$OUT/kernel-environment" \
    "$bin" --ignored --exact --nocapture "$NATIVE54_TEST" \
    > "$OUT/$arm/$step/doc-$doc.log" 2>&1
}

START_EPOCH=$(date +%s)
for doc in $RERUN_DOCS; do run_doc control-rerun "$CONTROL_BIN" "$RERUN_STEP" "$doc"; done
for step in $STEPS; do
  for doc in $QUICK_DOCS; do run_doc treatment "$TREATMENT_BIN" "$step" "$doc"; done
done
for doc in $SMALL_DOCS; do run_doc treatment "$TREATMENT_BIN" "$SMALL_STEP" "$doc"; done
END_EPOCH=$(date +%s)

jq -n \
  --arg run_dir "$RUN_DIR" \
  --arg steps "$STEPS" --arg quick_docs "$QUICK_DOCS" \
  --arg small_step "$SMALL_STEP" --arg small_docs "$SMALL_DOCS" \
  --arg rerun_step "$RERUN_STEP" --arg rerun_docs "$RERUN_DOCS" \
  --arg control_bin_sha256 "$(sha256sum "$CONTROL_BIN" | cut -d' ' -f1)" \
  --arg treatment_bin_sha256 "$(sha256sum "$TREATMENT_BIN" | cut -d' ' -f1)" \
  --arg control_source "$(tail -1 "$RUN_DIR/binaries.sha256")" \
  --arg treatment_source "$(tail -1 "$H126_ROOT/bin/built.sha256")" \
  --arg options_path "$OPTIONS" \
  --argjson wall_seconds "$((END_EPOCH - START_EPOCH))" \
  'def ints: split(" ") | map(tonumber);
   {run_dir:$run_dir,steps:($steps|ints),quick_docs:($quick_docs|ints),small_step:($small_step|tonumber),
    small_docs:($small_docs|ints),rerun_step:($rerun_step|tonumber),rerun_docs:($rerun_docs|ints),
    control_bin_sha256:$control_bin_sha256,treatment_bin_sha256:$treatment_bin_sha256,
    control_source:$control_source,treatment_source:$treatment_source,
    options_path:$options_path,wall_seconds:$wall_seconds}' > "$OUT/meta.json"

"$HOME/.bun/bin/bun" "$READ_MJS" tier2 "$OUT"
rm -rf "$OUT/kernel-environment"
