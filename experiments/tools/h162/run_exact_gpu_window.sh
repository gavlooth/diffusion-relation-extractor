#!/usr/bin/env bash
set -euo pipefail

work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
usage() {
  printf '%s\n' "Usage: $0 --check | --run | --capture-only | --cost-only <exact-rosters.json>" >&2
  exit 2
}
mode="${1:-}"
case "$mode" in
  --check | --run | --capture-only) [[ $# == 1 ]] || usage ;;
  --cost-only)
    [[ $# == 2 ]] || usage
    roster_input="$(realpath -e -- "$2")"
    [[ -f "$roster_input" ]] || usage
    ;;
  *) usage ;;
esac

cd "$work"
sha256sum --strict -c roster-capture/artifacts.sha256
env_work="$work/env_work"
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
export CUDA_CACHE_PATH="$env_work/cuda-driver-cache" CUDA_CACHE_MAXSIZE=8589934592
cache_db="$env_work/target/environment/${CUBECL_ENVIRONMENT}-dre-cuda-ieee-f32-v1.db"
if [[ ! -s "$env_work/Cargo.toml" || ! -s "$env_work/burn.toml" || ! -s "$env_work/cubecl.toml" ||
      ! -s "$cache_db" || ! -w "$env_work/target/environment" ||
      ! -d "$CUDA_CACHE_PATH" || ! -w "$CUDA_CACHE_PATH" ]]; then
  printf '%s\n' "Missing or unwritable runtime environment in $env_work" >&2
  exit 1
fi
if [[ "$mode" == --check ]]; then
  printf '%s\n' "Warmed runtime files verified in $env_work"
  exit 0
fi

run="$(mktemp -d "$work/exact-window-XXXXXXXX")"
printf '%s\n' "$run"
export DRE_H162_WORK="$work"
export DRE_H162_EXACT_ROSTER_OUTPUT="$run/exact-rosters.json"
export DRE_H162_REPORT_DIR="$run/cost"
export DRE_H162_CPU_TEST_LOG="$work/cuda-binary-cpu.log"
export DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000
export DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export DRE_H162_HARDWARE='DGX Spark GB10'
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=16777216
export BURN_DEVICE=cuda DRE_TEST_GPU=1

pin_roster() {
  jq -e '.evidence_gaps == [] and (.cases | type == "array" and length == 12)' \
    "$DRE_H162_EXACT_ROSTER_OUTPUT" >/dev/null
  sha256sum -- "$DRE_H162_EXACT_ROSTER_OUTPUT" > "$run/exact-rosters.sha256"
  export DRE_H162_ROSTER_MANIFEST="$DRE_H162_EXACT_ROSTER_OUTPUT"
  read -r DRE_H162_ROSTER_SHA256 _ < "$run/exact-rosters.sha256"
  export DRE_H162_ROSTER_SHA256
}

if [[ "$mode" == --cost-only ]]; then
  cp --reflink=auto -- "$roster_input" "$DRE_H162_EXACT_ROSTER_OUTPUT"
  pin_roster
fi

runner_lock="$work/../../runner.lock"
exec 8<"$runner_lock"
flock -x 8
exec 9<>/tmp/dre-gpu.lock
flock -x 9

cd "$env_work"
unset CUDA_VISIBLE_DEVICES
if [[ "$mode" != --cost-only ]]; then
  timeout --foreground --signal=TERM --kill-after=5s 360s \
    env -u DRE_COMPONENT_PROFILE \
    taskset -c 5-9,15-19 "$work/bin/h162-roster-capture-cuda" \
    --exact --ignored --nocapture --test-threads=1 \
    train::production_loop::h162_roster_capture::replay::capture_h162_roster_gpu \
    > "$run/roster.log" 2>&1
  pin_roster
fi
if [[ "$mode" == --capture-only ]]; then
  exit 0
fi

# The 8.5-minute cost window follows roster preparation.
timeout --foreground --signal=TERM --kill-after=2s 495s \
  env DRE_COMPONENT_PROFILE=1 \
  taskset -c 5-9,15-19 "$work/bin/h162-test0-cuda" \
  --exact --ignored --nocapture --test-threads=1 h162_test0::report::h162_cost_probe_gpu \
  > "$run/cost.log" 2>&1
jq -e '.synthetic_cost_evidence.complete' "$DRE_H162_REPORT_DIR/candidate.json" >/dev/null
sha256sum "$DRE_H162_REPORT_DIR/baseline.json" "$DRE_H162_REPORT_DIR/candidate.json" > "$run/reports.sha256"
