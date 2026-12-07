#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || "${1:-}" != --run || "${DRE_H162_TEST1_RELEASE:-}" != step-11232-window-approved ]]; then
  printf '%s\n' 'H162 Test 1 requires an explicitly released GPU window.' >&2
  exit 2
fi

work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
experiments="$(cd -- "$work/../.." && pwd -P)"
inputs="$experiments/H162-converging-coupled-revision/inputs/test-1"
env_work="$work/env_work"
binary="$work/bin/h162-test1-cuda"
verifier="$work/verify_test1.mjs"
archive="$experiments/slot-born-v24-wave5"
candidate="$inputs/candidate.json"
receipts="$inputs/raw_receipts.jsonl"

cd "$work"
sha256sum --strict --check test1-inputs.sha256
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
export CUDA_CACHE_PATH="$env_work/cuda-driver-cache" CUDA_CACHE_MAXSIZE=8589934592
cache_db="$env_work/target/environment/${CUBECL_ENVIRONMENT}-dre-cuda-ieee-f32-v1.db"
if [[ ! -s "$env_work/Cargo.toml" || ! -s "$env_work/burn.toml" || ! -s "$env_work/cubecl.toml" ||
      ! -s "$cache_db" || ! -w "$env_work/target/environment" ||
      ! -d "$CUDA_CACHE_PATH" || ! -w "$CUDA_CACHE_PATH" ||
      ! -x "$binary" || ! -s "$verifier" ]]; then
  printf '%s\n' "Missing Test 1 build, verifier or warm runtime files in $work." >&2
  exit 1
fi

export DRE_H162_TEST1_SCHEMA_PIN="$inputs/schema-pin.json"
export DRE_H162_TEST1_BASELINE="$inputs/baseline.json"
export DRE_INTEGRATION_BUNDLE="$archive/snapshots/11232"
export DRE_INTEGRATION_OPTIONS="$archive/options.json"
export DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
export DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export RAYON_NUM_THREADS=1 RUST_MIN_STACK=16777216
export BURN_DEVICE=cuda DRE_TEST_GPU=1 DRE_COMPONENT_PROFILE=1
bun_bin="$HOME/.bun/bin/bun"
test -x "$bun_bin"

exec 8<"$experiments/runner.lock"
flock -x 8
exec 9<>/tmp/dre-gpu.lock
flock -x 9

if [[ -e "$candidate" || -e "$receipts" ]]; then
  printf '%s\n' "Test 1 output already exists in $inputs." >&2
  exit 1
fi
run="$(mktemp -d "$work/test1-window-XXXXXXXX")"
printf '%s\n' "$run"
export DRE_H162_TEST1_OUTPUT="$run"

cd "$env_work"
unset CUDA_VISIBLE_DEVICES
timeout --signal=TERM --kill-after=2s 585s \
  taskset -c 5-9,15-19 bash -euo pipefail -c '
    binary=$1
    bun_bin=$2
    verifier=$3
    run=$DRE_H162_TEST1_OUTPUT
    "$binary" --exact --ignored --nocapture --test-threads=1 \
      eval::modes::h162_test1::h162_test1_replay_gpu > "$run/replay.log" 2>&1
    "$bun_bin" "$verifier" "$DRE_H162_TEST1_BASELINE" \
      "$run/candidate.json" "$run/raw_receipts.jsonl" > "$run/verification.md"
  ' bash "$binary" "$bun_bin" "$verifier"
sha256sum -- "$run/candidate.json" "$run/raw_receipts.jsonl" > "$run/reports.sha256"
ln -- "$run/raw_receipts.jsonl" "$receipts"
ln -- "$run/candidate.json" "$candidate"
