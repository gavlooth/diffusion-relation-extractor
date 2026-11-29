#!/usr/bin/env bash
# H120 operations, "Before-window first-slot law", on dgx-christos: call 1 of every before-window
# full validation is measured again from its kept snapshot with a library test binary that writes
# gold_likelihood.calls[].first_slot_relation_law, into the files read.mjs report reads:
#   OUT/first-frame/STEP/document-INDEX.log   one process per document, the driver's validation process
#   OUT/first-frame/STEP/repeat-INDEX.log     the second run of one snapshot and document (its difference
#                                             from the first measures the check's tolerance)
#   OUT/first-frame/STEP/conversion.json      the sha256 of the snapshot manifest converted and of the
#                                             converted manifest, and the max slots the processes ran with
# One invocation is one hold of at most 1200 s. It measures the documents still to be measured (of
# the STEPs named, or of the whole before-window) and exits 124 when its timer ends first: run it
# again until it exits 0. Files already written are kept, so several short holds finish the window.
# Inputs: RUN_DIR is the read-only /home/christos/dre-scratch/experiments/slot-born-run-1;
# CONVERSION_STEP is the step whose bundle was converted at deployment; COMMIT is 75ec227e or a
# later commit; OUT is the directory read.mjs report is given.
# Build (first invocation only): the library test binary and convert_bundle from COMMIT in a
# temporary detached worktree, release/offline/features=cuda, at -j 6 while it holds runner.lock,
# into the caller's CARGO_TARGET_DIR, within 1200 s of that grant; both are kept under
# OUT/first-frame-tool/bin with their sha256 in provenance.json.
# Bundles: each snapshot is copied with cp -a --reflink=auto and convert_bundle objective runs on
# the copy with its pinned manifest sha256; weights, Adam state, inventory and resume file are
# compared with the snapshot's byte for byte. This is CPU work outside both locks. A snapshot whose
# manifest sha256 is not the one its saved validation logs record, or a run.json whose max slots
# are not theirs, is not measured again (its documents stay to be measured, and read.mjs report
# leaves the before-window NOT_MEASURED).
# Hold: runner.lock, then /tmp/dre-gpu.lock; the 1200 s start when both are granted and every
# document's timer ends END_RESERVE seconds before them. The processes run from
# OUT/first-frame-tool/kernel-environment, a private copy of the run's burn.toml, cubecl.toml and
# compiled-kernel store, with the driver's validation environment and a call ceiling of 2: call 1
# is then not the call at the ceiling, and the binary has no way to stop after call 1, so each
# document costs its setup, call 1, the capped call 2 and the gold measurement of both.
# No file under RUN_DIR is written. Bundle copies, the kernel store copy and the worktree are
# removed on every exit; the hold's minutes are appended to experiments/budget.jsonl.
# Exit: 0 every named document is written and reproduces its saved validation; 124 the timer ended
# with documents left; 4 a written document does not reproduce the saved one or ran on another
# bundle or setting (read.mjs report then returns NOT_MEASURED for the window); 1 a process failed,
# or a snapshot is not kept or is not the one its validation used; 2 or 3 the inputs or the setup.
# usage: CARGO_TARGET_DIR=SHARED_TARGET bash experiments/tools/h120/first-frame.sh RUN_DIR CONVERSION_STEP COMMIT OUT [STEP...]
#   (PATH holds cargo, bun and jq)
set -euo pipefail

RUN_DIR=$(realpath "$1")
CONVERSION_STEP=$2
OUT=$(realpath -m "$4")
REPO=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
COMMIT=$(git -C "$REPO" rev-parse --verify "$3^{commit}") || { echo "commit $3 unavailable" >&2; exit 2; }
shift 4
NAMED_STEPS=("$@")
# The first commit whose gold measurement writes first_slot_relation_law.
FIELD_COMMIT=75ec227ede19e255f100a2fc9c0e2d5b2c2e37ef
ROOT=/home/christos/dre-scratch/experiments
RUNNER_LOCK=$ROOT/runner.lock
GPU_LOCK=/tmp/dre-gpu.lock
BUDGET=$ROOT/budget.jsonl
LIMIT=1200
# A document's timer ends this many seconds before LIMIT: timeout's 1 s kill grace and the time a
# killed process takes to give the GPU back, before the hold is recorded and the locks released.
END_RESERVE=10
# The smallest call ceiling above 1 (the entry: never 1, because the call at the ceiling opens slots by another rule).
CALL_CEILING=2
# scripts/joint_run.ts, the driver's validation process.
FAST_CORES=5-9,15-19
NATIVE54_TEST='eval::modes::tests::native54_real_bundle_step_diagnostics_and_document_cost_gpu'
READER=$REPO/experiments/tools/h120/read.mjs

[[ $CONVERSION_STEP =~ ^[0-9]+$ ]] || { echo 'CONVERSION_STEP must be a step' >&2; exit 2; }
for step in "${NAMED_STEPS[@]}"; do [[ $step =~ ^[0-9]+$ ]] || { echo "STEP $step is not a step" >&2; exit 2; }; done
[[ -f $RUN_DIR/run.json ]] || { echo "no run.json in $RUN_DIR" >&2; exit 2; }
git -C "$REPO" merge-base --is-ancestor "$FIELD_COMMIT" "$COMMIT" || { echo "COMMIT must be $FIELD_COMMIT or later: earlier binaries do not write the law" >&2; exit 2; }
case $OUT/ in "$RUN_DIR"/*) echo 'OUT must lie outside RUN_DIR' >&2; exit 2;; esac

WORK=$OUT/first-frame-tool
LOGS=$OUT/first-frame
mkdir -p "$WORK/bin" "$LOGS"
STATUS=$WORK/status.txt
status() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$STATUS"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
exec 7> "$WORK/invocation.lock"
flock -n 7 || { echo 'another invocation is running on this OUT' >&2; exit 2; }

WORKTREE=$WORK/.build-source
KERNELS=$WORK/kernel-environment
RUNNING=$WORK/.running.log
BUILD_ACTIVE=0
RUNNER_LOCKED=0
GPU_LOCKED=0
GRANT_EPOCH=
CHILD_PID=
# Records the hold in budget.jsonl and releases both locks; safe to call twice.
end_hold() {
  if [[ -n $GRANT_EPOCH ]]; then
    local end_epoch elapsed
    end_epoch=$(date +%s.%N)
    elapsed=$(awk -v start="$GRANT_EPOCH" -v end="$end_epoch" 'BEGIN {printf "%.3f", end-start}')
    printf '{"start":"%s","end":"%s","minutes":%.4f,"entries":[{"entry":"H120-forward-draw-places-facts","operation":"before-window first-slot law"}],"note":"H120 call 1 measured again on kept snapshots; both locks held"}\n' \
      "$(date -d "@${GRANT_EPOCH%.*}" -Is)" "$(date -d "@${end_epoch%.*}" -Is)" "$(awk -v seconds="$elapsed" 'BEGIN {print seconds/60}')" >> "$BUDGET" \
      || { status 'budget append failed'; BUDGET_FAILED=1; }
    printf '{"granted":"%s","seconds":%s}\n' "$(date -d "@${GRANT_EPOCH%.*}" -Is)" "$elapsed" >> "$WORK/holds.jsonl"
    status "hold ended after $elapsed s"
    GRANT_EPOCH=
  fi
  if [[ $GPU_LOCKED -eq 1 ]]; then flock -u 8; GPU_LOCKED=0; fi
  if [[ $RUNNER_LOCKED -eq 1 ]]; then flock -u 9; RUNNER_LOCKED=0; fi
}
BUDGET_FAILED=0
cleanup() {
  rc=$?
  set +e
  trap - EXIT INT TERM HUP
  end_hold
  rm -rf "$WORK"/.source-* "$WORK"/.converted-* "$KERNELS/target" "$RUNNING"
  if [[ $BUILD_ACTIVE -eq 1 && -d $WORKTREE ]]; then git -C "$REPO" worktree remove --force "$WORKTREE" >/dev/null 2>&1; fi
  if [[ $BUDGET_FAILED -eq 1 && $rc -eq 0 ]]; then rc=1; fi
  status "exiting rc=$rc"
  exit "$rc"
}
trap cleanup EXIT
trap 'if [[ -n $CHILD_PID ]]; then kill -TERM -- "-$CHILD_PID" 2>/dev/null; wait "$CHILD_PID" 2>/dev/null; fi; exit 130' INT
trap 'if [[ -n $CHILD_PID ]]; then kill -TERM -- "-$CHILD_PID" 2>/dev/null; wait "$CHILD_PID" 2>/dev/null; fi; exit 143' TERM HUP

settings=$RUN_DIR/run.json
options_path=$(jq -er .options "$settings")
source_dir=$(jq -er .source "$settings")
max_slots=$(jq -er .validation.max_slots "$settings")
trajectories=$(jq -er .validation.trajectories "$settings")
[[ -f $options_path && -f $source_dir/burn.toml && -f $source_dir/cubecl.toml ]] || { status 'run options or backend files missing'; exit 3; }
status "commit=$COMMIT conversion step=$CONVERSION_STEP; source run is read-only"

# The documents still to be measured, of the named steps or of the whole before-window.
state() { "$(command -v bun)" "$READER" first-frame "$RUN_DIR" "$CONVERSION_STEP" "$OUT"; }
state > "$WORK/state.json" || { status 'the reader could not list the before-window'; exit 3; }
named=$(printf '%s\n' "${NAMED_STEPS[@]}" | jq -Rn '[inputs | select(length > 0) | tonumber]')
unknown=$(jq -r --argjson named "$named" '($named - .before) | join(" ")' "$WORK/state.json")
[[ -z $unknown ]] || { status "not before-window full validations: $unknown"; exit 2; }
mapfile -t PENDING < <(jq -r --argjson named "$named" '.documents[] | select(.state == "pending" and (($named | length) == 0 or (.step as $s | $named | index($s)))) | "\(.step) \(.index)"' "$WORK/state.json")
status "${#PENDING[@]} documents to measure"

if [[ ${#PENDING[@]} -gt 0 ]]; then
  # Build once: a clean detached checkout pins both executables to COMMIT (its files are newer than
  # everything in the shared target directory, so cargo compiles this repository's crates from it).
  if [[ ! -x $WORK/bin/library-tests || ! -x $WORK/bin/convert_bundle || $(jq -r .commit "$WORK/provenance.json" 2>/dev/null) != "$COMMIT" ]]; then
    [[ -n ${CARGO_TARGET_DIR:-} ]] || { status 'CARGO_TARGET_DIR must name the shared target directory'; exit 2; }
    rm -f "$WORK/provenance.json"
    git -C "$REPO" worktree add --detach "$WORKTREE" "$COMMIT" >> "$STATUS" 2>&1
    BUILD_ACTIVE=1
    status 'waiting for runner lock to build'
    exec 9> "$RUNNER_LOCK"
    flock -x 9
    RUNNER_LOCKED=1
    status "runner lock acquired for the build; $LIMIT s limit"
    (
      cd "$WORKTREE"
      timeout --signal=TERM --kill-after=30 "$LIMIT" sh -c 'cargo build -j 6 --release --offline --features cuda --bin convert_bundle \
        && cargo test -j 6 --release --offline --features cuda -p diffusion-relation-extractor --lib --no-run --message-format=json > "$0"' "$WORK/build-artifacts.json"
    ) > "$WORK/build.log" 2>&1 || { status 'build failed or passed its limit (build.log)'; exit 3; }
    mapfile -t executables < <(jq -r 'select(.reason == "compiler-artifact" and .profile.test == true and .executable != null) | .executable' "$WORK/build-artifacts.json")
    [[ ${#executables[@]} -eq 1 ]] || { status "expected one library test executable, found ${#executables[@]}"; exit 3; }
    cp "${executables[0]}" "$WORK/bin/library-tests"
    cp "$CARGO_TARGET_DIR/release/convert_bundle" "$WORK/bin/convert_bundle"
    [[ $(git -C "$WORKTREE" rev-parse HEAD) == "$COMMIT" ]] || { status 'build worktree commit mismatch'; exit 3; }
    jq -n --arg commit "$COMMIT" --arg library_tests_sha256 "$(sha "$WORK/bin/library-tests")" --arg convert_bundle_sha256 "$(sha "$WORK/bin/convert_bundle")" \
      '{commit:$commit,library_tests_sha256:$library_tests_sha256,convert_bundle_sha256:$convert_bundle_sha256}' > "$WORK/provenance.json"
    flock -u 9
    RUNNER_LOCKED=0
    git -C "$REPO" worktree remove --force "$WORKTREE" >/dev/null 2>&1
    BUILD_ACTIVE=0
    status "pinned build complete $(jq -c . "$WORK/provenance.json"); runner lock released"
  fi
  [[ $(sha "$WORK/bin/library-tests") == "$(jq -er .library_tests_sha256 "$WORK/provenance.json")" \
    && $(sha "$WORK/bin/convert_bundle") == "$(jq -er .convert_bundle_sha256 "$WORK/provenance.json")" ]] || { status 'a kept executable differs from provenance.json'; exit 3; }

  # A converted private copy of every snapshot with documents to measure; the snapshots are not written.
  UNAVAILABLE=0
  declare -A CONVERTED=()
  for step in $(printf '%s\n' "${PENDING[@]}" | cut -d' ' -f1 | sort -un); do
    snapshot=$RUN_DIR/snapshots/$step
    if [[ ! -f $snapshot/manifest.json ]]; then status "snapshot $step is not kept: its validation cannot be measured again"; UNAVAILABLE=1; continue; fi
    manifest_sha=$(sha "$snapshot/manifest.json")
    # The bundle and setting the saved validation used: its logs' manifest sha256 and max slots.
    saved_sha=$(jq -r --argjson step "$step" '.validations[] | select(.step == $step) | .manifest_sha256 | if length == 1 then .[0] // "" else "" end' "$WORK/state.json")
    saved_slots=$(jq -r --argjson step "$step" '.validations[] | select(.step == $step) | .max_slots | if length == 1 then .[0] // "" | tostring else "" end' "$WORK/state.json")
    if [[ $manifest_sha != "$saved_sha" ]]; then
      status "snapshot $step: manifest sha256 $manifest_sha is not ${saved_sha:-a single value}, the one its saved validation logs record: not measured again"; UNAVAILABLE=1; continue
    fi
    if [[ $max_slots != "$saved_slots" ]]; then
      status "snapshot $step: run.json max slots $max_slots are not ${saved_slots:-a single value}, the saved validation's: not measured again"; UNAVAILABLE=1; continue
    fi
    copy=$WORK/.source-$step; converted=$WORK/.converted-$step
    cp -a --reflink=auto "$snapshot" "$copy"
    [[ $(sha "$copy/manifest.json") == "$manifest_sha" ]] || { status "snapshot $step: the copy's manifest differs"; exit 3; }
    "$WORK/bin/convert_bundle" objective "$copy" "$converted" "$manifest_sha" > "$WORK/conversion-$step.json" || { status "snapshot $step: conversion failed"; exit 3; }
    for member in model.bpk optimizer.bpk optimizer_inventory.json resume.json; do
      cmp -s "$snapshot/$member" "$converted/$member" || { status "snapshot $step: conversion changed $member"; exit 3; }
    done
    [[ $(jq -er .report.source_manifest_sha256 "$WORK/conversion-$step.json") == "$manifest_sha" ]] || { status "snapshot $step: conversion receipt names another manifest"; exit 3; }
    # The record read.mjs report checks each document against; documents measured in an earlier
    # hold ran on the conversion it already holds, so a different one stops here.
    record=$LOGS/$step/conversion.json
    mkdir -p "$LOGS/$step"
    jq -n --arg source_manifest_sha256 "$manifest_sha" --arg converted_manifest_sha256 "$(sha "$converted/manifest.json")" --arg model_sha256 "$(sha "$converted/model.bpk")" \
      --argjson max_slots "$max_slots" --argjson call_ceiling "$CALL_CEILING" \
      '{source_manifest_sha256:$source_manifest_sha256,converted_manifest_sha256:$converted_manifest_sha256,model_sha256:$model_sha256,
        byte_identical:["model.bpk","optimizer.bpk","optimizer_inventory.json","resume.json"],max_slots:$max_slots,call_ceiling:$call_ceiling}' > "$converted-record.json"
    if [[ -f $record ]] && ! cmp -s "$record" "$converted-record.json"; then status "snapshot $step: this conversion differs from $record, the one its earlier documents ran on"; exit 3; fi
    mv "$converted-record.json" "$record"
    rm -rf "$copy"
    CONVERTED[$step]=$converted
    status "snapshot $step copied and converted; weights, Adam state, inventory and resume file byte-identical"
  done

  # The driver's CUDA environment, from the run's own source directory as its validations take it.
  GPU_ENV_FILE=$WORK/.gpu-env.sh
  H120_RUNNER="$source_dir/experiments/tools/runner.mjs" "$(command -v bun)" -e 'const {GPU_ENV}=await import(process.env.H120_RUNNER); for (const [key,value] of Object.entries(GPU_ENV)) console.log(`export ${key}=${JSON.stringify(value)}`)' > "$GPU_ENV_FILE"

  status 'waiting for runner lock'
  exec 9> "$RUNNER_LOCK"
  flock -x 9
  RUNNER_LOCKED=1
  # A private copy of the run's backend files and compiled-kernel store, made while the run is
  # paused. CubeCL keeps its store in the outermost directory above the working directory that
  # holds a Cargo.toml; the empty one keeps it here.
  rm -rf "$KERNELS/target"
  mkdir -p "$KERNELS/target"
  cp "$source_dir/burn.toml" "$source_dir/cubecl.toml" "$KERNELS/"
  : > "$KERNELS/Cargo.toml"
  cp -a --reflink=auto "$source_dir/target/environment" "$KERNELS/target/environment" || { status 'kernel store copy failed'; exit 3; }
  status 'waiting for GPU lock'
  exec 8> "$GPU_LOCK"
  flock -x 8
  GPU_LOCKED=1
  GRANT_EPOCH=$(date +%s.%N)
  status "both locks granted; $LIMIT s wall limit starts now"
  # shellcheck disable=SC1090
  source "$GPU_ENV_FILE"

  # One document's process into OUT/first-frame/STEP/NAME-INDEX.log. Returns 124 when the hold's
  # timer has ended or ends it, 1 when the process fails or leaves no measurement.
  measure() {
    local step=$1 index=$2 name=$3 remaining rc started
    remaining=$(awk -v start="$GRANT_EPOCH" -v now="$(date +%s.%N)" -v limit="$((LIMIT-END_RESERVE))" 'BEGIN {left=limit-(now-start); if (left > 0) printf "%.3f", left}')
    [[ -n $remaining ]] || return 124
    started=$(date +%s.%N)
    setsid timeout --verbose --signal=TERM --kill-after=1 "$remaining" taskset -c "$FAST_CORES" env -C "$KERNELS" \
      RUST_MIN_STACK=16777216 RUST_BACKTRACE=1 DRE_TEST_GPU=1 DRE_COMPONENT_PROFILE=1 \
      DRE_INTEGRATION_BUNDLE="${CONVERTED[$step]}" DRE_INTEGRATION_OPTIONS="$options_path" DRE_NATIVE54_TRAJECTORIES="$trajectories" \
      DRE_MAX_SLOTS="$max_slots" DRE_MAX_CALLS="$CALL_CEILING" DRE_NATIVE54_DOCUMENTS="$index" \
      "$WORK/bin/library-tests" --ignored --exact --nocapture "$NATIVE54_TEST" > "$RUNNING" 2>&1 &
    CHILD_PID=$!
    rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=
    printf '{"step":%s,"index":%s,"file":"%s","exit":%s,"seconds":%s}\n' "$step" "$index" "$name" "$rc" \
      "$(awk -v start="$started" -v now="$(date +%s.%N)" 'BEGIN {printf "%.3f", now-start}')" >> "$WORK/documents.jsonl"
    if grep -q '^timeout: sending signal' "$RUNNING"; then rm -f "$RUNNING"; return 124; fi
    if [[ $rc -eq 0 ]] && grep -q '^test result: ok\. 1 passed' "$RUNNING" \
      && grep '^NATIVE54_DOCUMENT_COST ' "$RUNNING" | head -n 1 | cut -d' ' -f2- | jq -e --argjson index "$index" 'any(.measurements[]; .index == $index)' > /dev/null; then
      mkdir -p "$LOGS/$step" && mv "$RUNNING" "$LOGS/$step/$name-$index.log" && return 0
      status "step $step document $index ($name): the log could not be stored"
      return 1
    fi
    mv "$RUNNING" "$WORK/failed-$step-$name-$index-$(date +%s).log"
    status "step $step document $index ($name): exit $rc without a passed measurement; log kept under first-frame-tool"
    return 1
  }
  # The repeat's two numbers are both real (a document whose cost-matched sum is −∞ measures no difference).
  measures_tolerance() {
    local step=$1 index=$2 file
    for file in "$LOGS/$step/document-$index.log" "$LOGS/$step/repeat-$index.log"; do
      grep '^NATIVE54_DOCUMENT_COST ' "$file" | head -n 1 | cut -d' ' -f2- \
        | jq -e '.measurements[0].gold_likelihood.calls[0].cost_matched_log_p_sum | type == "number"' > /dev/null || return 1
    done
  }

  TIMER_ENDED=0
  FAILED=0
  REPEAT_NEEDED=$(jq -r 'if .repeat_difference == null then 1 else 0 end' "$WORK/state.json")
  for pair in "${PENDING[@]}"; do
    read -r step index <<< "$pair"
    [[ -n ${CONVERTED[$step]:-} ]] || continue
    code=0
    measure "$step" "$index" document || code=$?
    if [[ $code -eq 124 ]]; then TIMER_ENDED=1; break; fi
    if [[ $code -ne 0 ]]; then FAILED=1; continue; fi
    if [[ $REPEAT_NEEDED -eq 1 ]]; then
      code=0
      measure "$step" "$index" repeat || code=$?
      if [[ $code -eq 124 ]]; then TIMER_ENDED=1; break; fi
      if [[ $code -ne 0 ]]; then FAILED=1; elif measures_tolerance "$step" "$index"; then REPEAT_NEEDED=0; fi
    fi
  done
  end_hold
fi

# The closing check: every written document against its saved validation. Never a silent pass.
state > "$WORK/state.json" || { status 'the reader could not check the written documents'; exit 3; }
summary=$(jq -c '{repeat_difference, tolerance, largest_difference_between_saved_and_remeasured,
  states: (.documents | group_by(.state) | map({(.[0].state): length}) | add),
  not_reproduced: [.documents[] | select(.state == "not reproduced" or .state == "written without the law" or .state == "another bundle or setting") | "\(.step)/\(.index)"]}' "$WORK/state.json")
status "check: $summary"
left=$(jq -r --argjson named "$named" '[.documents[] | select(.state == "pending" and (($named | length) == 0 or (.step as $s | $named | index($s))))] | length' "$WORK/state.json")
bad=$(jq -r '[.documents[] | select(.state == "not reproduced" or .state == "written without the law" or .state == "another bundle or setting")] | length' "$WORK/state.json")
no_tolerance=$(jq -r 'if .tolerance == null and ([.documents[] | select(.state != "pending" and .state != "saved in the validation log")] | length) > 0 then 1 else 0 end' "$WORK/state.json")
if [[ ${TIMER_ENDED:-0} -eq 1 ]]; then status "the hold's timer ended with $left documents left: run again"; exit 124; fi
if [[ $no_tolerance -eq 1 ]]; then status 'no repeat with two real numbers yet, so the check has no tolerance: run again'; exit 1; fi
if [[ $bad -gt 0 ]]; then status "$bad written documents do not reproduce their saved validation or ran on another bundle or setting: the before-window is NOT_MEASURED while they stand"; exit 4; fi
if [[ ${FAILED:-0} -eq 1 || ${UNAVAILABLE:-0} -eq 1 || $left -gt 0 ]]; then
  status "not finished: $left documents left (a failed process, or a snapshot not kept or not the one its validation used)"; exit 1
fi
status 'every named document is written and reproduces its saved validation'
