#!/usr/bin/env bash
set -euo pipefail

work="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$work"
if [[ $# -ne 1 || ( "$1" != --check && "$1" != --run ) ]]; then
  printf '%s\n' "Usage: $0 --check | --run" >&2
  exit 2
fi
sha256sum --strict -c roster-capture/artifacts.sha256
if [[ "$1" == --check ]]; then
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
unset CUDA_VISIBLE_DEVICES

# The experiment runner also uses exclusive creation of this path.
runner_lock="$work/../../runner.lock"
runner_entry="$run/runner-entry.json"
printf '{"pid":%s,"start":"%s","batch":"H162 Test 0 exact roster"}\n' "$$" "$(date -u +%FT%TZ)" > "$runner_entry"
ln -T -- "$runner_entry" "$runner_lock"
trap 'if [[ "$runner_entry" -ef "$runner_lock" ]]; then rm -- "$runner_lock"; fi' EXIT

# The registered 8.5 minutes includes both measurements and report checks.
flock -xn "$runner_lock" \
  flock -xn /tmp/dre-gpu.lock \
  timeout --signal=TERM --kill-after=3s 506s bash -se <<'WINDOW'
set -euo pipefail
run="$(dirname "$DRE_H162_EXACT_ROSTER_OUTPUT")"
timeout --foreground --signal=TERM --kill-after=1s 29s \
  env -u DRE_COMPONENT_PROFILE CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24 \
  taskset -c 5-9,15-19 "$DRE_H162_WORK/bin/h162-roster-capture-cuda" \
  --exact --ignored --nocapture --test-threads=1 \
  train::production_loop::h162_roster_capture::replay::capture_h162_roster_gpu \
  > "$run/roster.log" 2>&1
jq -e '.evidence_gaps == [] and (.cases | length == 12)' "$DRE_H162_EXACT_ROSTER_OUTPUT" >/dev/null
sha256sum "$DRE_H162_EXACT_ROSTER_OUTPUT" > "$run/exact-rosters.sha256"
export DRE_H162_ROSTER_MANIFEST="$DRE_H162_EXACT_ROSTER_OUTPUT"
read -r DRE_H162_ROSTER_SHA256 _ < "$run/exact-rosters.sha256"
export DRE_H162_ROSTER_SHA256
timeout --foreground --signal=TERM --kill-after=2s 495s \
  env DRE_COMPONENT_PROFILE=1 CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24 \
  taskset -c 5-9,15-19 "$DRE_H162_WORK/bin/h162-test0-cuda" \
  --exact --ignored --nocapture --test-threads=1 h162_test0::report::h162_cost_probe_gpu \
  > "$run/cost.log" 2>&1
jq -e '.synthetic_cost_evidence.complete' "$DRE_H162_REPORT_DIR/candidate.json" >/dev/null
sha256sum "$DRE_H162_REPORT_DIR/baseline.json" "$DRE_H162_REPORT_DIR/candidate.json" > "$run/reports.sha256"
WINDOW
