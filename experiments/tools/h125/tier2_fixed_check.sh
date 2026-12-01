#!/usr/bin/env bash
# H125 Tier 2 (tests[1]): same-checkpoint paired 4-doc GPU extraction on source-9298
# Control: unmodified source-9298 under pre-H120 binary (fcf9f53e)
# Treatment: H125-converted source-9298 under H125 binary
# Documents: 16, 4, 17, 18 with gold-likelihood on, identical decoding settings.
set -euo pipefail

RUN_DIR=${RUN_DIR:-/home/christos/dre-scratch/experiments/slot-born-run-1}
SOURCE_BUNDLE=${SOURCE_BUNDLE:-$RUN_DIR/deploy-75ec227ede19e255f100a2fc9c0e2d5b2c2e37ef/source-9298}
SOURCE_MANIFEST_SHA=${SOURCE_MANIFEST_SHA:-88f3e725a7e87ca0df8553669d837cd9d5eee0466ac1abf9d1257baed92fe879}
CONTROL_BIN=${CONTROL_BIN:-$RUN_DIR/deploy-75ec227ede19e255f100a2fc9c0e2d5b2c2e37ef/previous/bin/library-tests}
H125_ROOT=${H125_ROOT:-/home/christos/dre-scratch/experiments/H125}
H125_BIN_DIR=${H125_BIN_DIR:-$H125_ROOT/bin}
H123_TIER2_JSON=${H123_TIER2_JSON:-$H125_ROOT/src/experiments/results/H123/tier-2.json}
H124_TIER2_JSON=${H124_TIER2_JSON:-$H125_ROOT/src/experiments/results/H124/tier-2.json}
OPTIONS=${OPTIONS:-$RUN_DIR/options.json}
KERNEL_SRC=${KERNEL_SRC:-$RUN_DIR/src}
OUT=${OUT:-$H125_ROOT/tier2}
READ_MJS=${READ_MJS:-$H125_ROOT/src/experiments/tools/h125/read.mjs}
FAST_CORES=5-9,15-19
NATIVE54_TEST='eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu'

rm -rf "$OUT"
mkdir -p "$OUT/control" "$OUT/treatment" "$OUT/kernel-environment/target"

cp "$KERNEL_SRC/burn.toml" "$KERNEL_SRC/cubecl.toml" "$OUT/kernel-environment/"
: > "$OUT/kernel-environment/Cargo.toml"
if [[ -d "$KERNEL_SRC/target/environment" ]]; then
  cp -a --reflink=auto "$KERNEL_SRC/target/environment" "$OUT/kernel-environment/target/environment"
fi

ACTUAL_SHA=$(sha256sum "$SOURCE_BUNDLE/manifest.json" | cut -d' ' -f1)
[[ "$ACTUAL_SHA" == "$SOURCE_MANIFEST_SHA" ]] || { echo "source manifest mismatch: $ACTUAL_SHA" >&2; exit 2; }
cp -a --reflink=auto "$SOURCE_BUNDLE" "$OUT/.source-copy"
"$H125_BIN_DIR/convert_bundle" objective "$OUT/.source-copy" "$OUT/converted-9298" "$SOURCE_MANIFEST_SHA" > "$OUT/conversion.json"
rm -rf "$OUT/.source-copy"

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
export DRE_NATIVE54_TRAJECTORIES=1
export DRE_MAX_SLOTS=256
export DRE_MAX_CALLS=320

run_arm() {
  local arm=$1 bundle=$2 bin=$3
  for doc in 16 4 17 18; do
    echo "[$(date -Is)] H125 Tier 2 $arm doc=$doc"
    DRE_INTEGRATION_BUNDLE="$bundle" DRE_NATIVE54_DOCUMENTS="$doc" \
      timeout --verbose -k 30 300 \
      taskset -c "$FAST_CORES" env -C "$OUT/kernel-environment" \
      "$bin" --ignored --exact --nocapture "$NATIVE54_TEST" \
      > "$OUT/$arm/doc-$doc.log" 2>&1
  done
}

START_EPOCH=$(date +%s)
run_arm control "$SOURCE_BUNDLE" "$CONTROL_BIN"
run_arm treatment "$OUT/converted-9298" "$H125_BIN_DIR/library-tests"
END_EPOCH=$(date +%s)

jq -n \
  --arg source_bundle "$SOURCE_BUNDLE" \
  --arg source_manifest_sha256 "$SOURCE_MANIFEST_SHA" \
  --arg converted_manifest_sha256 "$(sha256sum "$OUT/converted-9298/manifest.json" | cut -d' ' -f1)" \
  --arg control_bin_sha256 "$(sha256sum "$CONTROL_BIN" | cut -d' ' -f1)" \
  --arg treatment_bin_sha256 "$(sha256sum "$H125_BIN_DIR/library-tests" | cut -d' ' -f1)" \
  --arg options_path "$OPTIONS" \
  --argjson wall_seconds "$((END_EPOCH - START_EPOCH))" \
  '{source_bundle:$source_bundle,source_manifest_sha256:$source_manifest_sha256,
    converted_manifest_sha256:$converted_manifest_sha256,
    control_bin_sha256:$control_bin_sha256,treatment_bin_sha256:$treatment_bin_sha256,
    options_path:$options_path,wall_seconds:$wall_seconds}' > "$OUT/meta.json"

"$HOME/.bun/bin/bun" "$READ_MJS" tier2 "$OUT" "$H123_TIER2_JSON" "$H124_TIER2_JSON"
rm -rf "$OUT/kernel-environment"
