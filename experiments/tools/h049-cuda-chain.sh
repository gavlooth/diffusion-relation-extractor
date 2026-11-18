#!/usr/bin/env bash
# One operator-owned admission pause after H047 pause B; never runs registered experiments.
set -euo pipefail
: "${H049_GPU_CHAIN:?Set H049_GPU_CHAIN=approved for the scheduled chain}"
[[ $H049_GPU_CHAIN == approved ]] || exit 2
E=/home/christos/dre-scratch/experiments
R=$E/H049-diffused-slot-count
B=$R/build
P=$E/H047-in-circuit-completion-prior
O=${1:?usage: h049-cuda-chain.sh NEW_ABSOLUTE_OUTPUT_DIRECTORY}
[[ $O == "$R/"* && $O != *'/../'* ]] || exit 2
mkdir "$O"
STATUS=$O/status
LOCK=$E/runner.lock
UNIT=dre-shared-scorer-20261101.service
METRICS=/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261118-a945044-teacher7992-best7992-20261118T050535Z/run/metrics.jsonl
REV=a110ae96beffc2cf7a88d749f741e4665dc65c36
MAIN=$B/target/release/deps/diffusion_relation_extractor-3fec6df689bbebcd
RELATIONS=$B/target/release/deps/dre_relations-9ce8da04799223fb
MAIN_SHA=5aa14ee899904a0aaf5aec01f993c01d38ff900be501c6165f19ae9231bf4078
RELATIONS_SHA=5617a2869dbeb1b7186ae00dfe6549380e191f4e9b6982eed1b9aa967f071769
export PATH=/home/christos/.bun/bin:/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export RUST_BACKTRACE=1 RUST_MIN_STACK=16777216
export BURN_DEVICE=cuda DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000 DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export CUDA_CACHE_MAXSIZE=8589934592 CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
unset DRE_COMPLETION_TEACHER
owned=0 child= pause_start=
lock_content=$(printf '{"pid":%s,"start":"%s","batch":"H049-cuda-correctness","owner":"%s"}' "$$" "$(date -u +%FT%TZ)" "$O")
record(){ printf '%s %s\n' "$(date -Is)" "$*" >> "$STATUS"; }
steps(){ grep -c '"kind":"step"' "$METRICS" || [[ $? == 1 ]]; }
cleanup(){
  local rc=$1 restart_rc=0 before after end
  trap - EXIT
  trap '' TERM INT
  set +e
  # EXIT and signals all enter here; this file makes service recovery exactly once.
  (set -C; : > "$O/restart.once") 2>/dev/null || exit "$rc"
  # A signal can land between exclusive creation and setting the in-memory flag.
  if [[ $(cat "$LOCK" 2>/dev/null) == "$lock_content" ]]; then owned=1; fi
  if (( ! owned )); then
    record "complete result=NOT_RUN rc=$rc lock_owned=false service_untouched=true"
    exit "$rc"
  fi
  if [[ -n $child ]]; then
    record "terminating owned_test_group=$child"
    kill -TERM -- "-$child" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 -- "-$child" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$child" 2>/dev/null
    wait "$child" 2>/dev/null
  fi
  if [[ $(cat "$LOCK" 2>/dev/null) == "$lock_content" ]]; then
    rm -- "$LOCK"
    record 'released own runner.lock'
  else
    record 'WARNING runner.lock ownership changed; did not remove it'
    (( rc == 0 )) && rc=1
  fi
  before=$(steps)
  record "restarting production previous_step_lines=$before tests_rc=$rc"
  systemctl --user start "$UNIT" || restart_rc=$?
  end=$(date +%s)
  if [[ -n $pause_start ]]; then
    jq -nc --arg start "$(date -u -d "@$pause_start" +%FT%TZ)" --arg end "$(date -u -d "@$end" +%FT%TZ)" \
      --argjson minutes "$(awk -v a="$pause_start" -v b="$end" 'BEGIN {print (b-a)/60}')" \
      '{start:$start,end:$end,minutes:$minutes,entries:[{entry:"H049-diffused-slot-count",implementation_check:"CUDA correctness"}]}' >> "$E/budget.jsonl"
  fi
  if (( restart_rc != 0 )); then
    record "complete result=FAIL tests_rc=$rc restart_rc=$restart_rc production_step=UNCONFIRMED"
    exit "$restart_rc"
  fi
  for _ in $(seq 1 120); do
    sleep 30
    after=$(steps)
    if (( after > before )) && systemctl --user is-active --quiet "$UNIT"; then
      if (( rc == 0 )); then
        record "complete result=PASS tests_rc=0 production_step_lines=$before->$after registered_tests=NOT_RUN"
      else
        record "complete result=FAIL tests_rc=$rc production_step_lines=$before->$after registered_tests=NOT_RUN"
      fi
      exit "$rc"
    fi
  done
  record "complete result=FAIL tests_rc=$rc restart_rc=0 production_step=UNCONFIRMED deadline_seconds=3600"
  exit 2
}
trap 'cleanup "$?"' EXIT
trap 'cleanup 143' TERM
trap 'cleanup 130' INT
baseline=$(steps)
record "armed pid=$$ baseline_step_lines=$baseline waiting_for=H047_pause_B_done,runner_lock_absent,new_production_step"
# This wait is the authorized unattended schedule, not a second experiment runner.
while :; do
  if grep -q '^done' "$P/pause-b.status" 2>/dev/null && [[ ! -e $LOCK ]] && \
      systemctl --user is-active --quiet "$UNIT" && (( $(steps) > baseline )); then
    # Noclobber is an atomic exclusive create, matching runner.mjs's open(..., 'wx').
    if (set -C; printf '%s\n' "$lock_content" > "$LOCK") 2>/dev/null; then
      owned=1
      break
    fi
  fi
  sleep 30
done
record 'acquired own runner.lock after all three schedule gates'
[[ $(cat "$B/source-commit") == "$REV" ]]
main_sha=$(sha256sum "$MAIN"); main_sha=${main_sha%% *}
relations_sha=$(sha256sum "$RELATIONS"); relations_sha=${relations_sha%% *}
record "tested_revision=$REV"
record "binary=$MAIN sha256=$main_sha"
record "binary=$RELATIONS sha256=$relations_sha"
[[ $main_sha == "$MAIN_SHA" && $relations_sha == "$RELATIONS_SHA" ]]
record "stopping production; provenance recorded before stop; current_step_lines=$(steps)"
pause_start=$(date +%s)
systemctl --user stop "$UNIT"
! systemctl --user is-active --quiet "$UNIT"
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
record 'running CUDA correctness only; per-test limits=10m,20m,15m,15m; CPU histogram remains INCOMPLETE'
setsid flock -n /tmp/dre-gpu.lock env H049_GPU_WINDOW=approved H049_STATUS_FILE="$STATUS" \
  taskset -c 5-9,15-19 bash "$R/h049-cuda-correctness.sh" "$B" "$O" >> "$O/tests.log" 2>&1 &
child=$!
rc=0
wait "$child" || rc=$?
child=
record "CUDA correctness exited rc=$rc"
exit "$rc"
