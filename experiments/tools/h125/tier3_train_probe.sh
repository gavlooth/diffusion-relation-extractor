#!/usr/bin/env bash
# H125 Tier 3 (tests[2]): 3-update GPU training probe on a converted copy of source-9298
set -euo pipefail

RUN_DIR=${RUN_DIR:-/home/christos/dre-scratch/experiments/slot-born-run-1}
SOURCE_BUNDLE=${SOURCE_BUNDLE:-$RUN_DIR/deploy-75ec227ede19e255f100a2fc9c0e2d5b2c2e37ef/source-9298}
SOURCE_MANIFEST_SHA=${SOURCE_MANIFEST_SHA:-88f3e725a7e87ca0df8553669d837cd9d5eee0466ac1abf9d1257baed92fe879}
H120_METRICS=${H120_METRICS:-$RUN_DIR/run/metrics.jsonl}
H125_ROOT=${H125_ROOT:-/home/christos/dre-scratch/experiments/H125}
H125_BIN_DIR=${H125_BIN_DIR:-$H125_ROOT/bin}
OPTIONS=${OPTIONS:-$RUN_DIR/options.json}
KERNEL_SRC=${KERNEL_SRC:-$RUN_DIR/src/rust}
OUT=${OUT:-$H125_ROOT/tier3}
READ_MJS=${READ_MJS:-$H125_ROOT/src/experiments/tools/h125/read.mjs}
FAST_CORES=5-9,15-19

rm -rf "$OUT"
mkdir -p "$OUT/probe-run" "$OUT/kernel-environment/target"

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

cp "$OUT/converted-9298/manifest.json" "$OUT/converted-manifest.json"
cp -a --reflink=auto "$OUT/converted-9298" "$OUT/probe-run/latest"
SOURCE_SKIPPED=$(jq '(.skipped_batches // []) | length' "$OUT/converted-9298/resume.json")
jq --arg output "$OUT/probe-run" '.output = $output' "$OPTIONS" > "$OUT/probe-options.json"

export BURN_DEVICE=cuda
export DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
export DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export CUDA_CACHE_MAXSIZE=8589934592
export CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
export RUST_MIN_STACK=16777216
export RUST_BACKTRACE=1

START_EPOCH=$(date +%s)
set +e
timeout --verbose --signal=TERM --kill-after=30 900 \
  taskset -c "$FAST_CORES" env -C "$OUT/kernel-environment" \
  "$H125_BIN_DIR/prod_train" --config "$OUT/probe-options.json" --stop-at-step 9301 \
  > "$OUT/train.log" 2>&1
TRAIN_RC=$?
set -e
END_EPOCH=$(date +%s)

jq -n \
  --arg source_bundle "$SOURCE_BUNDLE" \
  --arg source_manifest_sha256 "$SOURCE_MANIFEST_SHA" \
  --arg converted_manifest_sha256 "$(sha256sum "$OUT/converted-manifest.json" | cut -d' ' -f1)" \
  --arg prod_train_sha256 "$(sha256sum "$H125_BIN_DIR/prod_train" | cut -d' ' -f1)" \
  --arg convert_bundle_sha256 "$(sha256sum "$H125_BIN_DIR/convert_bundle" | cut -d' ' -f1)" \
  --argjson source_skipped_batches "$SOURCE_SKIPPED" \
  --argjson trainer_exit "$TRAIN_RC" \
  --argjson wall_seconds "$((END_EPOCH - START_EPOCH))" \
  '{source_bundle:$source_bundle,source_manifest_sha256:$source_manifest_sha256,
    converted_manifest_sha256:$converted_manifest_sha256,
    prod_train_sha256:$prod_train_sha256,convert_bundle_sha256:$convert_bundle_sha256,
    source_skipped_batches:$source_skipped_batches,trainer_exit:$trainer_exit,wall_seconds:$wall_seconds}' > "$OUT/meta.json"

"$HOME/.bun/bin/bun" "$READ_MJS" tier3 "$OUT" "$H120_METRICS"
rm -rf "$OUT/kernel-environment" "$OUT/converted-9298" "$OUT/probe-run/latest"
