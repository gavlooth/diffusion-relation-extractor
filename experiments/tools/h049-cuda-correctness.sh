#!/usr/bin/env bash
# Run only inside a GPU window approved and managed by Main. This script never pauses services.
set -euo pipefail
: "${H049_GPU_WINDOW:?Set H049_GPU_WINDOW=approved only inside a Main-approved scheduled window}"
[[ $H049_GPU_WINDOW == approved ]] || exit 2
R=${1:?usage: h049-cuda-correctness.sh ABSOLUTE_BUILD_DIRECTORY OUTPUT_DIRECTORY}
O=${2:?output directory required}
[[ $R == /* && $O == /* ]] || exit 2
mkdir -p "$O"
status=${H049_STATUS_FILE:-$O/status}
export DRE_TEST_GPU=1
export LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
# The build writes hashes after both binaries and CUDA tests finish; never use stale artifacts.
(cd "$R" && sha256sum -c executables.sha256) > "$O/provenance.log"
cp "$R/source-commit" "$O/source-commit"
[[ $(head -n 1 "$R/build3.status") == "source=$(cat "$R/source-commit")" && $(tail -n 1 "$R/build3.status") == complete ]]
(cd "$R/source" && sha256sum -c "$R/source-files.sha256") > "$O/source-provenance.log"
main= relations=
while read -r package executable; do
  case $package in diffusion_relation_extractor) main=$executable;; dre_relations) relations=$executable;; esac
done < "$R/test-executables"
[[ -x $main && -x $relations ]] || { echo 'Missing compiled CUDA test executable' >&2; exit 2; }
active_name= active_start=0 active_limit=
step(){
  local name=$1 limit=$2; shift 2
  local start=$SECONDS rc=0 result=PASS
  active_name=$name active_start=$SECONDS active_limit=$limit
  printf 'test=%s result=RUNNING seconds=0 limit=%s\n' "$name" "$limit" >> "$status"
  /usr/bin/time -v -o "$O/$name.resources" timeout --foreground --signal=TERM --kill-after=30s "$limit" "$@" > "$O/$name.log" 2>&1 || rc=$?
  if (( rc == 124 )); then result=TIMEOUT; elif (( rc != 0 )); then result=FAIL; fi
  printf 'test=%s result=%s rc=%s seconds=%s limit=%s\n' "$name" "$result" "$rc" "$((SECONDS-start))" "$limit" >> "$status"
  active_name=
  return "$rc"
}
# Exact names prevent a filter typo from silently running zero tests.
run(){
  local executable=$1 name=$2 limit=$3
  if ! "$executable" --list | grep -Fx "$name: test" > /dev/null; then
    printf 'test=%s result=MISSING seconds=0 limit=%s\n' "$name" "$limit" >> "$status"
    return 2
  fi
  step "$name" "$limit" "$executable" "$name" --exact --ignored --nocapture --test-threads=1
}
start=$SECONDS
# Sample global GPU memory without changing GPU state; preserve raw observations, not a claimed per-process allocator peak.
nvidia-smi --query-gpu=timestamp,memory.used --format=csv --loop-ms=200 > "$O/gpu-memory.csv" &
monitor=$!
finish(){
  local rc=$1
  if [[ -n $active_name ]]; then
    printf 'test=%s result=INCOMPLETE rc=%s seconds=%s limit=%s\n' "$active_name" "$rc" "$((SECONDS-active_start))" "$active_limit" >> "$status"
  fi
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
}
trap 'finish "$?"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
rc=0
run "$main" counted::tests::reverse_calls_open_and_close_slots_from_the_count_state_gpu 10m || rc=1
run "$main" train::production_loop::source_training::triplet::tests::count_objective_ignores_packing_and_matches_cpu_gpu 20m || rc=1
run "$main" train::production_loop::source_training::triplet::tests::count_tuple_auxiliary_matches_extraction_and_gradient_gpu 15m || rc=1
run "$relations" triplet_head::triplet_completion::tests::canonical_completion_conditional_histogram_and_sampled_log_r_gpu 15m || rc=1
printf 'total_seconds=%s\n' "$((SECONDS-start))" >> "$status"
exit "$rc"
