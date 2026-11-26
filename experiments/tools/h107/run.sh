#!/bin/bash
# H107 tests[2] runner (dgx-christos): one arm over one set of singleton shards, in shard order, under both locks
# and the rolling wall budget. Pins come from PINS (experiments/tools/h107/pins.json for the registered run):
# binaries with their sha256 and source commits, bundles with their model and config sha256, the shard list and
# its sha256, the deadline map, the trusted inventory, the lock files, the budget file and its 24-hour cap, and the
# environment file sourced before the locks (PATH and the CUDA library path, each pinned by sha256).
#   ARM control         control binary, final-A (seed 20261015); on the decision set it saves terminal frames
#                       (DRE_TERMINAL_FRAMES) for the presence reading
#       control_seed4   control binary, the derived seed-4 bundle (sensitivity only); decision set only
#       candidate       candidate-1 binary, final-A
#       replay_control  control binary --replay-frames on each control decision shard's frames
#       replay_candidate candidate-1 binary --replay-frames on the same frames
#   SET decision (the 47) or cohort (the 20 report-cohort documents, reproduction and description only)
# Every extraction shard runs eval_modes with the registered flags (--max-slots 256 --max-calls 320
# --max-padded-tokens 1 --documents 1 --gold-likelihood on --modes proposed --threads 1, the 600000-ms deadline map,
# the trusted inventory), DRE_COMPONENT_PROFILE=1, under `timeout` of WRAPPER seconds (pins.wrapper_seconds).
# Budget: before a shard starts, the minutes in the budget file's last 24 hours (a line spanning the window's start
# counts its part inside) plus this shard's reserve (pins.shard_reserve_minutes) must not exceed pins.budget_minutes;
# otherwise the run pauses (paused.json) and later invocations carry only unrun shards. Hard ceiling: before a
# shard starts, every minute the budget file charges to this entry's test 2 (all lines, any window) plus the shard's
# reserve must not exceed pins.budget.test_ceiling_minutes (tests[2].cost_minutes); otherwise the arm stops
# (paused.json, reason "test ceiling") and no later invocation runs past it. Each shard appends its
# lock-held minutes to the budget file at its end, so overruns and terminated work are charged. A shard with a
# directory is never run again: one with run.json is done (admitted or not); one without it was cut off and is
# marked terminated. Records per shard: provenance.json, status.txt, eval.out, eval.err, report.json (or
# replay.jsonl), run.json; frames/ for the control decision arm.
# usage: DRE_SOURCE_COMMIT=SHA bash experiments/tools/h107/run.sh PINS ARM SET OUT_ROOT   (writes OUT_ROOT/ARM-SET/NN)
set -euo pipefail
PINS=$(realpath "$1") ARM=$2 SET=$3 ROOT=$(realpath -m "$4")
pin() { jq -er "$1" "$PINS"; }
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
case "$SET" in decision|cohort) ;; *) echo "SET must be decision or cohort" >&2; exit 2;; esac
case "$ARM" in
  control|candidate) BUNDLE=$(pin .bundles.final_a.dir); BUNDLE_MODEL=$(pin .bundles.final_a.model_sha256); BUNDLE_CONFIG=$(pin .bundles.final_a.config_sha256);;
  control_seed4) [ "$SET" = decision ] || { echo "control_seed4 runs on the decision set only" >&2; exit 2; }
    BUNDLE=$(pin .bundles.seed4.dir); BUNDLE_MODEL=$(pin .bundles.seed4.model_sha256); BUNDLE_CONFIG=$(pin .bundles.seed4.config_sha256);;
  replay_control|replay_candidate) [ "$SET" = decision ] || { echo "replays run on the decision set's control frames" >&2; exit 2; };;
  *) echo "ARM must be control, control_seed4, candidate, replay_control or replay_candidate" >&2; exit 2;;
esac
case "$ARM" in control|control_seed4|replay_control) BINARY=control;; *) BINARY=candidate;; esac
BIN=$(pin ".binaries.$BINARY.path") BIN_SHA256=$(pin ".binaries.$BINARY.sha256") BIN_COMMIT=$(pin ".binaries.$BINARY.source_commit")
SHARDS_DIR=$(pin .shards.dir) SHARDS_SHA256=$(pin .shards.sha256)
DEADLINES=$(pin .deadlines.path) DEADLINES_SHA256=$(pin .deadlines.sha256)
INVENTORY=$(pin .trusted_inventory.path) INVENTORY_SHA256=$(pin .trusted_inventory.sha256)
RUNNER_LOCK=$(pin .locks.runner) GPU_LOCK=$(pin .locks.gpu) BUDGET=$(pin .budget.file) CAP=$(pin .budget.minutes)
RESERVE=$(pin .budget.shard_reserve_minutes) WRAPPER=$(pin .wrapper_seconds) ENTRY_ID=$(pin .entry)
CEILING=$(pin .budget.test_ceiling_minutes)
ENV_FILE=$(pin .environment_file.path) ENV_FILE_SHA256=$(pin .environment_file.sha256)
# burn and CubeCL read burn.toml, cubecl.toml and CubeCL's compiled-kernel and autotune database (target/environment)
# from the working directory, and the database decides kernel choices and so float rounding. Each arm runs from its
# own copy of the pinned read-only base (pins.kernel_environment), made fresh when the arm first starts and shared by
# that arm's singleton processes; its files' sha256, sizes and mtimes are listed when the copy is made
# (kernel-environment-before.txt) and whenever an invocation of the arm ends (kernel-environment-after.txt,
# appended); the grown copy is kept.
KERNEL_BASE=$(pin .kernel_environment.base)
OUT=$ROOT/$ARM-$SET
mkdir -p "$OUT"
WORKDIR=$OUT/kernel-environment
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
[ "$(sha "$SHARDS_DIR/shards.json")" = "$SHARDS_SHA256" ] || { status "shards.json differs from its pin; not run"; exit 3; }
[ "$(sha "$BIN")" = "$BIN_SHA256" ] || { status "$BINARY binary differs from its pin; not run"; exit 3; }
[ "$(sha "$DEADLINES")" = "$DEADLINES_SHA256" ] || { status "deadline map differs from its pin; not run"; exit 3; }
[ "$(sha "$INVENTORY")" = "$INVENTORY_SHA256" ] || { status "trusted inventory differs from its pin; not run"; exit 3; }
if [ -n "${BUNDLE:-}" ]; then
  [ "$(sha "$BUNDLE/model.bpk")" = "$BUNDLE_MODEL" ] || { status "bundle model differs from its pin; not run"; exit 3; }
  [ "$(sha "$BUNDLE/config.json")" = "$BUNDLE_CONFIG" ] || { status "bundle config differs from its pin; not run"; exit 3; }
fi
mapfile -t SHARDS < <(jq -r --arg set "$SET" '.shards[] | select(.set == $set) | "\(.index) \(.file) \(.sha256) \(.record_sha256)"' "$SHARDS_DIR/shards.json")
[ "${#SHARDS[@]}" -gt 0 ] || { status "no $SET shards"; exit 3; }
# Minutes in the budget file's last 24 hours, a line spanning the window's start prorated.
used() {
  python3 - "$BUDGET" <<'PY'
import json, sys, time
from datetime import datetime
now = time.time(); window = now - 86400; total = 0.0
try:
    lines = open(sys.argv[1]).read().splitlines()
except FileNotFoundError:
    lines = []
for line in filter(str.strip, lines):
    pause = json.loads(line)
    start, end = (datetime.fromisoformat(pause[k].replace('Z', '+00:00')).timestamp() for k in ('start', 'end'))
    if end <= window:
        continue
    total += pause['minutes'] * (end - window) / (end - start) if start < window else pause['minutes']
print(total)
PY
}
# Minutes the budget file charges to this entry's test 2, over all its lines.
charged() {
  python3 - "$BUDGET" "$ENTRY_ID" <<'PY'
import json, sys
try:
    lines = open(sys.argv[1]).read().splitlines()
except FileNotFoundError:
    lines = []
print(sum(p['minutes'] for p in map(json.loads, filter(str.strip, lines))
          if any(e.get('entry') == sys.argv[2] and e.get('test') == 2 for e in p.get('entries', []))))
PY
}
[ "$(sha "$ENV_FILE")" = "$ENV_FILE_SHA256" ] || { status "environment file differs from its pin; not run"; exit 3; }
# The base holds exactly the pinned files with their pinned sha256.
(cd "$KERNEL_BASE" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) \
  && jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$KERNEL_BASE" && sha256sum -c --quiet - > /dev/null 2>&1) \
  || { status "kernel environment base differs from its pin; not run"; exit 3; }
listing() { (cd "$WORKDIR" && find . -type f | sed 's#^\./##' | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done); }
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname): arm $ARM set $SET, ${#SHARDS[@]} shards"
exec 9<>"$RUNNER_LOCK"; flock -x 9
exec 8<>"$GPU_LOCK"; flock -x 8
status "both locks held; tools $DRE_SOURCE_COMMIT; $BINARY binary $BIN_SHA256 from $BIN_COMMIT"
if [ ! -e "$WORKDIR" ]; then
  cp -a "$KERNEL_BASE" "$WORKDIR" && chmod -R u+w "$WORKDIR"
  jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$WORKDIR" && sha256sum -c --quiet - > /dev/null 2>&1) \
    || { status "kernel environment copy differs from its pin; not run"; rm -rf "$WORKDIR"; exit 3; }
  { echo "$(date -Is) copied from $KERNEL_BASE"; listing; } > "$OUT/kernel-environment-before.txt"
  status "kernel environment: fresh copy of the pinned base at $WORKDIR"
fi
trap '{ echo "$(date -Is) invocation $$ ended"; listing; } >> "$OUT/kernel-environment-after.txt"' EXIT
for line in "${SHARDS[@]}"; do
  read -r index file shard_sha256 record <<< "$line"
  D=$OUT/$(printf %02d "$index")
  if [ -e "$D/run.json" ]; then continue; fi
  if [ -e "$D" ]; then
    jq -n '{terminated:true,exit:null,note:"directory without run.json: cut off by an earlier invocation; not run again"}' > "$D/run.json"
    status "shard $index terminated earlier; not run again"; continue
  fi
  spent=$(charged)
  if jq -e -n --argjson spent "$spent" --argjson need "$RESERVE" --argjson ceiling "$CEILING" '$spent + $need > $ceiling' > /dev/null; then
    jq -n --arg at "$(date -Is)" --argjson spent "$spent" --argjson ceiling "$CEILING" --argjson next "$index" \
      '{reason:"test ceiling",paused_at:$at,charged_minutes:$spent,ceiling_minutes:$ceiling,next_shard:$next}' > "$OUT/paused.json"
    status "stopped before shard $index: $spent minutes charged to test 2, ceiling $CEILING, $RESERVE reserved per shard"; exit 0
  fi
  remaining=$(jq -n --argjson cap "$CAP" --argjson used "$(used)" '$cap - $used')
  if jq -e -n --argjson r "$remaining" --argjson need "$RESERVE" '$r < $need' > /dev/null; then
    jq -n --arg at "$(date -Is)" --argjson remaining "$remaining" --argjson next "$index" '{reason:"rolling budget",paused_at:$at,remaining_minutes:$remaining,next_shard:$next}' > "$OUT/paused.json"
    status "paused before shard $index: $remaining budget minutes left, $RESERVE reserved per shard"; exit 0
  fi
  rm -f "$OUT/paused.json"
  mkdir -p "$D"
  SHARD=$SHARDS_DIR/$file
  [ "$(sha "$SHARD")" = "$shard_sha256" ] || { jq -n '{exit:null,refused:"shard file differs from shards.json"}' > "$D/run.json"; status "shard $index file differs; refused"; continue; }
  ENVIRONMENT=(CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1)
  case "$ARM" in
    replay_*)
      FRAMES=$ROOT/control-decision/$(printf %02d "$index")/frames
      ARGS=(--replay-frames "$FRAMES")
      if ! ls "$FRAMES"/*.frame > /dev/null 2>&1; then
        jq -n '{exit:null,no_frames:true}' > "$D/run.json"; status "shard $index: control saved no frames; nothing to replay"; continue
      fi;;
    *)
      ARGS=(--bundle "$BUNDLE" --output "$D/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1 --cohort "$SHARD"
        --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" --deadlines "$DEADLINES"
        --gold-likelihood on --modes proposed --threads 1)
      if [ "$ARM-$SET" = control-decision ]; then mkdir -p "$D/frames"; ENVIRONMENT+=(DRE_TERMINAL_FRAMES="$D/frames"); fi;;
  esac
  jq -n --arg arm "$ARM" --arg set "$SET" --argjson index "$index" --arg shard "$SHARD" --arg shard_sha256 "$shard_sha256" --arg record "$record" \
    --arg binary "$BIN" --arg binary_sha256 "$BIN_SHA256" --arg source_commit "$BIN_COMMIT" --arg tools_commit "$DRE_SOURCE_COMMIT" \
    --arg bundle "${BUNDLE:-}" --arg model_sha256 "${BUNDLE_MODEL:-}" --arg config_sha256 "${BUNDLE_CONFIG:-}" \
    --arg deadlines_sha256 "$DEADLINES_SHA256" --arg inventory_sha256 "$INVENTORY_SHA256" --arg environment "${ENVIRONMENT[*]}" \
    --arg args "${ARGS[*]}" --argjson wrapper "$WRAPPER" --arg pins_sha256 "$(sha "$PINS")" --arg working_directory "$WORKDIR" \
    --arg kernel_base "$KERNEL_BASE" \
    '{arm:$arm,set:$set,index:$index,shard:$shard,shard_sha256:$shard_sha256,record_sha256:$record,binary:$binary,binary_sha256:$binary_sha256,
      source_commit:$source_commit,tools_commit:$tools_commit,bundle:$bundle,model_sha256:$model_sha256,config_sha256:$config_sha256,
      deadlines_sha256:$deadlines_sha256,inventory_sha256:$inventory_sha256,environment:$environment,args:$args,wrapper_seconds:$wrapper,pins_sha256:$pins_sha256,
      working_directory:$working_directory,kernel_environment_base:$kernel_base}' > "$D/provenance.json"
  status "shard $index start ($record)"
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  if [ "${ARM#replay_}" != "$ARM" ]; then
    (cd "$WORKDIR" && env "${ENVIRONMENT[@]}" timeout -s TERM -k 30 "$WRAPPER" "$BIN" "${ARGS[@]}") > "$D/replay.jsonl" 2> "$D/eval.err"
  else
    (cd "$WORKDIR" && env "${ENVIRONMENT[@]}" timeout -s TERM -k 30 "$WRAPPER" "$BIN" "${ARGS[@]}") > "$D/eval.out" 2> "$D/eval.err"
  fi
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" '{exit:$exit,seconds:$seconds,gpu_minutes:($seconds/60),timed_out:($exit==124 or $exit==137)}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$ENTRY_ID" --arg note "H107 tests[2] $ARM $SET shard $index, both locks held by run.sh" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:2}],note:$note}' >> "$BUDGET"
  status "shard $index ended: $(jq -c . "$D/run.json")"
done
status "every $SET shard of $ARM has run"
