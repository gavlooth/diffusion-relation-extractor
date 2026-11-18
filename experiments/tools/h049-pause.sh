#!/usr/bin/env bash
# One Main-approved H049 production pause for a registered tier. Stops production, runs one job, restarts
# production once and confirms a step newer than the stop.
#   controls: H043 unchanged and frozen-teacher windows (snapshot 8040, endpoint 8064) with the deployed
#             eval_modes through window-report.mjs, written to H049/unchanged-window and H049/teacher-window.
#   tests:    runner.mjs on BATCH (H049 tests 0 and 1) with --service-owned-by-caller.
# Usage: H049_PAUSE=approved bash h049-pause.sh controls|tests NEW_ABSOLUTE_OUTPUT_DIRECTORY [BATCH]
# The first call detaches itself with setsid and returns at once; progress goes to OUTPUT/status.
set -euo pipefail
: "${H049_PAUSE:?Set H049_PAUSE=approved only after Main approves the pause}"
[[ $H049_PAUSE == approved ]] || exit 2
E=/home/christos/dre-scratch/experiments
R=$E/H049-diffused-slot-count
B=$R/build
JOB=${1:?usage: h049-pause.sh controls|tests NEW_ABSOLUTE_OUTPUT_DIRECTORY [BATCH]}
O=${2:?output directory required}
BATCH=${3:-}
[[ $JOB == controls || ( $JOB == tests && $BATCH == /* ) ]] || exit 2
[[ $O == "$R/"* && $O != *'/../'* ]] || exit 2
if [[ ${H049_PAUSE_DETACHED:-} != 1 ]]; then
  mkdir "$O"
  H049_PAUSE_DETACHED=1 setsid nohup bash "$(realpath "$0")" "$JOB" "$O" "$BATCH" > "$O/pause.log" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "$O/pause.pid"
  printf 'detached pid=%s status=%s/status\n' "$!" "$O"
  exit 0
fi
STATUS=$O/status
LOCK=$E/runner.lock
UNIT=dre-shared-scorer-20261101.service
METRICS=/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261118-a945044-teacher7992-best7992-20261118T050535Z/run/metrics.jsonl
REPO=$E/repo
REPO_HEAD=c7c9161f9d0b090415097ecc17d4babd246d2893
REV=ba22a88f48f03dfcdcce9b4180598d0bcba21c96
PROD_TRAIN_SHA=ca7ce2c5ccab589817ed78f53aec0777a3b8e8d3405f167f2298021cc4ea4e57
EVAL_MODES_SHA=a3d235d59786774a55472982f244b6fcce7fa1747202e7dffd815b1d6a7823e2
DEPLOYED_EVAL=/home/christos/dre-scratch/frozen-teacher-deployment-20261118/bin/eval_modes
DEPLOYED_EVAL_SHA=0f071bb61e08aa9b79de0acdb4028134a8e8b31a429585ec614fa3b879081384
H043=$E/H043-frozen-completion-teacher
export PATH=/home/christos/.bun/bin:/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export RUST_BACKTRACE=1 RUST_MIN_STACK=16777216
# The runner's GPU_ENV (experiments/tools/runner.mjs); the runner sets it again for its own commands.
export BURN_DEVICE=cuda DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000 DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000
export CUDA_CACHE_MAXSIZE=8589934592 CUDA_CACHE_PATH=/home/christos/dre-scratch/cubecl/cuda-driver-v8-ce5733ab24576ef9ab4ab702b7ab0420072f41f5
export CUBECL_ENVIRONMENT=triplet-exact-output-20261031-radius24
unset DRE_COMPLETION_TEACHER
service_stopped=0 child= pause_start= stopped_at= stopped_steps=
lock_content=$(printf '{"pid":%s,"start":"%s","batch":"H049-%s","owner":"%s"}' "$$" "$(date -u +%FT%TZ)" "$JOB" "$O")
record(){ printf '%s %s\n' "$(date -Is)" "$*" >> "$STATUS"; }
steps(){ grep -c '"kind":"step"' "$METRICS" || [[ $? == 1 ]]; }
newest_step_time(){ grep '"kind":"step"' "$METRICS" | tail -n 1 | jq -r '.unix_time // 0'; }
sha(){ local value; value=$(sha256sum "$1"); printf '%s' "${value%% *}"; }
release_lock(){
  if [[ $(cat "$LOCK" 2>/dev/null) == "$lock_content" ]]; then rm -- "$LOCK"; record 'released own runner.lock'; fi
}
cleanup(){
  local rc=$1 restart_rc=0 before since after newest end
  trap - EXIT
  trap '' TERM INT
  set +e
  # EXIT and signals all enter here; this file makes service recovery exactly once.
  (set -C; : > "$O/restart.once") 2>/dev/null || exit "$rc"
  if [[ -n $child ]]; then
    record "terminating owned_job_group=$child"
    kill -TERM -- "-$child" 2>/dev/null
    # runner.mjs gives its detached trainer up to 30 min (STOP_TIMEOUT) to save before it kills that group.
    for _ in $(seq 1 2160); do
      kill -0 -- "-$child" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$child" 2>/dev/null
    wait "$child" 2>/dev/null
  fi
  if (( service_stopped )); then
    for _ in $(seq 1 60); do
      [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] && break
      sleep 5
    done
    [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || record 'WARNING GPU compute processes remain after the job; restarting production anyway'
  fi
  release_lock
  # A signal can land between the stop command and setting the flag: an inactive unit with our pause start
  # counts as stopped by us.
  if (( ! service_stopped )) && [[ -n $pause_start ]]; then service_stopped=1; fi
  if (( ! service_stopped )); then
    record "complete result=NOT_RUN rc=$rc service_untouched=true"
    exit "$rc"
  fi
  # The baseline is taken after the service stopped: a line written while stopping is not a restart step.
  before=${stopped_steps:-$(steps)}
  since=${stopped_at:-$(date +%s)}
  record "restarting production step_lines_after_stop=$before stopped_unix_time=$since job_rc=$rc"
  systemctl --user start "$UNIT" || restart_rc=$?
  end=$(date +%s)
  jq -nc --arg start "$(date -u -d "@$pause_start" +%FT%TZ)" --arg end "$(date -u -d "@$end" +%FT%TZ)" \
    --argjson minutes "$(awk -v a="$pause_start" -v b="$end" 'BEGIN {print (b-a)/60}')" --arg job "$JOB" \
    '{start:$start,end:$end,minutes:$minutes,entries:[{entry:"H049-diffused-slot-count",pause_job:$job}]}' >> "$E/budget.jsonl"
  if (( restart_rc != 0 )); then
    record "complete result=FAIL job_rc=$rc restart_rc=$restart_rc production_step=UNCONFIRMED"
    exit "$restart_rc"
  fi
  for _ in $(seq 1 120); do
    sleep 30
    after=$(steps)
    newest=$(newest_step_time)
    if (( after > before )) && awk -v t="$newest" -v s="$since" 'BEGIN {exit !(t > s)}' && \
        systemctl --user is-active --quiet "$UNIT"; then
      if (( rc == 0 )); then result=PASS; else result=FAIL; fi
      record "complete result=$result job_rc=$rc production_step_lines=$before->$after newest_step_unix_time=$newest"
      exit "$rc"
    fi
  done
  record "complete result=FAIL job_rc=$rc restart_rc=0 production_step=UNCONFIRMED deadline_seconds=3600"
  exit 2
}
trap 'cleanup "$?"' EXIT
trap 'cleanup 143' TERM
trap 'cleanup 130' INT
record "armed pid=$$ job=$JOB revision=$REV waiting_for=runner_lock_absent,production_active limit=60m"
deadline=$((SECONDS + 3600))
while :; do
  # Noclobber is an atomic exclusive create, matching runner.mjs's open(..., 'wx').
  if [[ ! -e $LOCK ]] && systemctl --user is-active --quiet "$UNIT" && \
      (set -C; printf '%s\n' "$lock_content" > "$LOCK") 2>/dev/null; then
    break
  fi
  if (( SECONDS >= deadline )); then
    record 'runner.lock or inactive production persisted for 60 min; nothing touched'
    exit 3
  fi
  sleep 30
done
record 'acquired own runner.lock'
# Provenance before the stop.
[[ $(git -C "$REPO" rev-parse HEAD) == "$REPO_HEAD" && -z $(git -C "$REPO" status --porcelain -- experiments/ledger experiments/tools) ]]
record "repo=$REPO head=$REPO_HEAD window_report_sha256=$(sha "$REPO/experiments/tools/window-report.mjs") runner_sha256=$(sha "$REPO/experiments/tools/runner.mjs") decide_sha256=$(sha "$REPO/experiments/tools/decide.mjs") ledger_sha256=$(sha "$REPO/experiments/ledger/H049-diffused-slot-count.json")"
if [[ $JOB == controls ]]; then
  [[ $(sha "$DEPLOYED_EVAL") == "$DEPLOYED_EVAL_SHA" ]]
  record "deployed_eval_modes=$DEPLOYED_EVAL sha256=$DEPLOYED_EVAL_SHA"
  for probe in "$H043/test-0/treatment/probe-LdvM6o" "$H043/test-1/treatment/probe-VusA3c"; do
    for bundle in "$probe/snapshot-8040" "$probe/latest"; do
      record "checkpoint=$bundle next_step=$(jq .next_step "$bundle/resume.json") model_sha256=$(sha "$bundle/model.bpk") manifest_sha256=$(sha "$bundle/manifest.json")"
    done
  done
  for name in unchanged-window teacher-window; do [[ ! -e $R/$name ]]; done
else
  [[ $(cat "$B/source-commit") == "$REV" && $(head -n 1 "$B/build3.status") == "source=$REV" && $(tail -n 1 "$B/build3.status") == complete ]]
  [[ $(sha "$B/target/release/prod_train") == "$PROD_TRAIN_SHA" && $(sha "$B/target/release/eval_modes") == "$EVAL_MODES_SHA" ]]
  record "tested_revision=$REV prod_train_sha256=$PROD_TRAIN_SHA eval_modes_sha256=$EVAL_MODES_SHA"
  record "start=$R/start-7992 manifest_sha256=$(sha "$R/start-7992/manifest.json") emit_log_odds_offset=$(jq '.guidance.emit_log_odds_offset' "$R/start-7992/config.json")"
  record "batch=$BATCH $(jq -c . "$BATCH")"
  for name in unchanged-window teacher-window; do
    [[ -s $R/$name/report.json ]]
    record "control=$R/$name/report.json sha256=$(sha "$R/$name/report.json")"
  done
fi
record 'stopping production; provenance recorded before stop'
pause_start=$(date +%s)
systemctl --user stop "$UNIT"
service_stopped=1
for _ in $(seq 1 60); do
  systemctl --user is-active --quiet "$UNIT" || break
  sleep 2
done
if systemctl --user is-active --quiet "$UNIT"; then
  record 'production still active 120 s after stop'
  exit 1
fi
stopped_at=$(date +%s)
stopped_steps=$(steps)
record "production stopped; step_lines_after_stop=$stopped_steps saved_next_step=$(jq .next_step "$(dirname "$METRICS")/latest/resume.json")"
if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
  record 'GPU still has compute processes after the stop'
  exit 1
fi
cd "$REPO"
rc=0
if [[ $JOB == controls ]]; then
  for pair in "unchanged-window:$H043/test-0/treatment/probe-LdvM6o" "teacher-window:$H043/test-1/treatment/probe-VusA3c"; do
    name=${pair%%:*} probe=${pair#*:}
    mkdir "$R/$name"
    record "evaluating $name window 8040,8064 from $probe limit=60m"
    start=$SECONDS
    setsid flock -n /tmp/dre-gpu.lock taskset -c 5-9,15-19 /usr/bin/time -v -o "$R/$name/resources.txt" \
      timeout --foreground --signal=TERM --kill-after=60s 60m bun "$REPO/experiments/tools/window-report.mjs" \
      --bundle "$probe/latest" --output "$R/$name/report.json" --documents 54 --modes proposed --bootstrap 200 \
      --threads 1 --window 8040,8064 --eval-modes "$DEPLOYED_EVAL" > "$R/$name/eval.log" 2>&1 &
    child=$!
    wait "$child" || rc=$?
    child=
    record "$name exit rc=$rc seconds=$((SECONDS-start))"
    (( rc == 0 )) || break
    record "$name report sha256=$(sha "$R/$name/report.json")"
  done
else
  # The runner takes runner.lock itself; release ours just before it starts.
  release_lock
  record 'running registered tests through runner.mjs limit=300m'
  start=$SECONDS
  setsid flock -n /tmp/dre-gpu.lock taskset -c 5-9,15-19 timeout --foreground --signal=TERM --kill-after=35m 300m \
    bun "$REPO/experiments/tools/runner.mjs" --batch "$BATCH" --service-owned-by-caller >> "$O/runner.log" 2>&1 &
  child=$!
  wait "$child" || rc=$?
  child=
  record "runner exit rc=$rc seconds=$((SECONDS-start))"
fi
exit "$rc"
