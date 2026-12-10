#!/usr/bin/env bash
# H120 tests[1] on dgx-christos. Inputs: RUN_DIR is the read-only
# /home/christos/dre-scratch/experiments/slot-born-run-1 (or its exact copy); STEP is a positive
# snapshot hint; the newest kept snapshot with three saved updates and a complete following piece
# is selected under runner.lock. COMMIT is the implementation commit; OUT is a fresh directory
# under /home/christos/dre-scratch/experiments/H120-forward-draw-places-facts.
# The runner builds prod_train and convert_bundle from COMMIT in a temporary detached worktree,
# release/offline/features=cuda, at -j 6 while it holds runner.lock (the machine's rule for CPU
# builds), into the caller's CARGO_TARGET_DIR (the shared target directory: only this repository's
# crates are compiled), within 1200 s of that grant; the lock is released after the build, so the
# saved run takes its turn. Copy and conversion happen in a second hold of runner.lock, before the
# GPU lock. The 1200 s hold starts only when both locks are granted; the trainer's timer ends
# END_RESERVE seconds before it, so the locks are released inside the 1200 s.
# The run options, source directory, data and selected snapshot come from RUN_DIR/run.json and
# RUN_DIR/snapshots/<selected step>. The trainer runs from OUT/kernel-environment, a private copy
# of the run's burn.toml, cubecl.toml and compiled-kernel store. Updates +1..+3 of its saved piece
# are the paired arm. No file under RUN_DIR is written. Bundle copies, the kernel store copy and
# the temporary worktree are removed on every exit.
# usage: CARGO_TARGET_DIR=SHARED_TARGET bash experiments/tools/h120/probe.sh RUN_DIR SNAPSHOT_STEP IMPLEMENTATION_COMMIT OUT
#   (PATH holds cargo, bun and jq)
set -euo pipefail

RUN_DIR=$(realpath "$1")
STEP=$2
COMMIT=$3
OUT=$(realpath -m "$4")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
REPO=$TOOLS
ROOT=/home/christos/dre-scratch/experiments
RUNNER_LOCK=$ROOT/runner.lock
GPU_LOCK=/tmp/dre-gpu.lock
BUDGET=$ROOT/budget.jsonl
LIMIT=1200
# The trainer's timer ends this many seconds before LIMIT: timeout's 1 s kill grace and the time a
# killed trainer takes to give the GPU back, before the hold is recorded and the locks released.
END_RESERVE=10
FAST_CORES=5-9,15-19

[[ $STEP =~ ^[0-9]+$ && $STEP -gt 0 ]] || { echo 'SNAPSHOT_STEP must be a positive integer' >&2; exit 2; }
[[ -d $RUN_DIR/snapshots/$STEP && -f $RUN_DIR/snapshots/$STEP/manifest.json ]] || { echo "missing snapshot $RUN_DIR/snapshots/$STEP" >&2; exit 2; }
[[ ! -e $OUT ]] || { echo "$OUT exists" >&2; exit 2; }
[[ -n ${CARGO_TARGET_DIR:-} ]] || { echo 'CARGO_TARGET_DIR must name the shared target directory' >&2; exit 2; }
mkdir -p "$OUT"
mkdir -p "$OUT/bin"
STATUS=$OUT/status.txt
status() { printf '%s %s\n' "$(date -Is)" "$*" >> "$STATUS"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

WORKTREE=$OUT/.build-source
TARGET=$CARGO_TARGET_DIR
SOURCE_COPY=$OUT/.source-bundle
CONVERTED=$OUT/.converted-bundle
TRAIN_DIR=$OUT/changed
OPTIONS=$OUT/changed-options.json
KERNELS=$OUT/kernel-environment
BUILD_ACTIVE=0
RUNNER_LOCKED=0
GPU_LOCKED=0
GRANT_EPOCH=
TRAIN_RC=not_started
BUDGET_WRITTEN=0
cleanup() {
  rc=$?
  set +e
  trap - EXIT INT TERM HUP
  if [[ -n ${GRANT_EPOCH:-} && $BUDGET_WRITTEN -eq 0 ]]; then
    end_epoch=$(date +%s.%N)
    elapsed=$(awk -v start="$GRANT_EPOCH" -v end="$end_epoch" 'BEGIN {printf "%.3f", end-start}')
    printf '%s\n' "$elapsed" > "$OUT/hold-seconds.txt"
    printf '%s\n' "$TRAIN_RC" > "$OUT/trainer-exit.txt"
    if ! printf '{"start":"%s","end":"%s","minutes":%.4f,"entries":[{"entry":"H120-forward-draw-places-facts","test":1}],"note":"H120 probe at step %s; both locks held"}\n' \
      "$(date -d "@${GRANT_EPOCH%.*}" -Is)" "$(date -d "@${end_epoch%.*}" -Is)" "$(awk -v seconds="$elapsed" 'BEGIN {print seconds/60}')" "$STEP" >> "$BUDGET"; then
      status 'budget append failed'; rc=1
    fi
    BUDGET_WRITTEN=1
  fi
  if [[ $GPU_LOCKED -eq 1 ]]; then flock -u 8; fi
  if [[ $RUNNER_LOCKED -eq 1 ]]; then flock -u 9; fi
  rm -rf "$SOURCE_COPY" "$CONVERTED" "$TRAIN_DIR/latest" "$TRAIN_DIR/.latest.tmp" "$KERNELS/target"
  if [[ $BUILD_ACTIVE -eq 1 && -d $WORKTREE ]]; then git -C "$REPO" worktree remove --force "$WORKTREE" >/dev/null 2>&1; fi
  if [[ -f $STATUS ]]; then status "exiting rc=$rc trainer_rc=$TRAIN_RC"; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'if [[ -n ${TRAIN_PID:-} ]]; then kill -TERM -- "-$TRAIN_PID" 2>/dev/null; wait "$TRAIN_PID" 2>/dev/null; fi; exit 130' INT
trap 'if [[ -n ${TRAIN_PID:-} ]]; then kill -TERM -- "-$TRAIN_PID" 2>/dev/null; wait "$TRAIN_PID" 2>/dev/null; fi; exit 143' TERM HUP

status "preparing commit=$COMMIT step=$STEP; source run is read-only"
git -C "$REPO" cat-file -e "$COMMIT^{commit}" || { status "commit unavailable"; exit 3; }

# A clean detached checkout pins both executable artifacts to COMMIT: its files are newer than
# everything in the shared target directory, so cargo compiles every crate of this repository from it.
git -C "$REPO" worktree add --detach "$WORKTREE" "$COMMIT" >> "$STATUS" 2>&1
BUILD_ACTIVE=1
status "waiting for runner lock to build"
exec 9>"$RUNNER_LOCK"
flock -x 9
RUNNER_LOCKED=1
status "runner lock acquired for the build; $LIMIT s limit"
(
  cd "$WORKTREE/rust"
  timeout --signal=TERM --kill-after=30 "$LIMIT" cargo build -j 6 --release --offline --features cuda --bin prod_train --bin convert_bundle
) > "$OUT/build.log" 2>&1 || { status 'build failed or passed its limit (build.log)'; exit 3; }
cp "$TARGET/release/prod_train" "$OUT/bin/prod_train"
cp "$TARGET/release/convert_bundle" "$OUT/bin/convert_bundle"
PROD_SHA=$(sha "$OUT/bin/prod_train")
CONVERT_SHA=$(sha "$OUT/bin/convert_bundle")
[[ $(git -C "$WORKTREE" rev-parse HEAD) == "$COMMIT" ]] || { status 'build worktree commit mismatch'; exit 3; }
flock -u 9
RUNNER_LOCKED=0
status "pinned build complete prod_train=$PROD_SHA convert_bundle=$CONVERT_SHA; runner lock released"
status "waiting for runner lock before selecting the newest complete saved snapshot"
flock -x 9
RUNNER_LOCKED=1
status "runner lock acquired; saved run is paused"
settings=$RUN_DIR/run.json
options_path=$(jq -er .options "$settings")
source_dir=$(jq -er .source "$settings")
[[ -f $options_path && -f $source_dir/rust/burn.toml && -f $source_dir/rust/cubecl.toml ]] || { status 'run options or backend files missing'; exit 3; }
STEP=$(H120_RUN_DIR="$RUN_DIR" "$(command -v bun)" -e '
  import { readFileSync, readdirSync, statSync } from "node:fs";
  import { join } from "node:path";
  const run=process.env.H120_RUN_DIR;
  const settings=JSON.parse(readFileSync(`${run}/run.json`, "utf8"));
  const output=JSON.parse(readFileSync(settings.options, "utf8")).output;
  const metrics=readFileSync(`${output}/metrics.jsonl`, "utf8").trim().split("\n").filter(Boolean).map(JSON.parse);
  const metricSteps=new Set(metrics.filter(row=>row.kind==="step").map(row=>row.step));
  const events=readFileSync(`${run}/driver.jsonl`, "utf8").trim().split("\n").filter(Boolean).map(JSON.parse);
  const completed=new Set(events.filter(row=>row.kind==="piece_done"&&row.code===0&&row.reached===row.target&&row.reached>=row.start+3).map(row=>row.start));
  const snapshots=readdirSync(join(run,"snapshots"),{withFileTypes:true})
    .filter(entry=>entry.isDirectory()&&/^[0-9]+$/.test(entry.name))
    .map(entry=>Number(entry.name))
    .filter(start=>statSync(join(run,"snapshots",String(start),"manifest.json"),{throwIfNoEntry:false})
      &&completed.has(start)&&[1,2,3].every(n=>metricSteps.has(start+n)));
  if (!snapshots.length) throw Error("no kept snapshot has three completed saved updates");
  process.stdout.write(String(Math.max(...snapshots)));
')
printf '%s\n' "$STEP" > "$OUT/snapshot-step.txt"
status "selected newest complete saved snapshot step=$STEP"
source_bundle=$RUN_DIR/snapshots/$STEP
SOURCE_MANIFEST_SHA=$(sha "$source_bundle/manifest.json")

# The saved run is paused, and bundle manipulation stays on private copies before the GPU lock.
cp -a --reflink=auto "$source_bundle" "$SOURCE_COPY"
[[ $(sha "$SOURCE_COPY/manifest.json") == "$SOURCE_MANIFEST_SHA" ]] || { status 'snapshot copy manifest differs'; exit 3; }
"$OUT/bin/convert_bundle" objective "$SOURCE_COPY" "$CONVERTED" "$SOURCE_MANIFEST_SHA" > "$OUT/conversion.json"
checks='[]'
for member in model.bpk optimizer.bpk optimizer_inventory.json resume.json; do
  cmp -s "$source_bundle/$member" "$CONVERTED/$member" || { status "conversion changed $member"; exit 3; }
  checks=$(jq --arg member "$member" --arg source_sha256 "$(sha "$source_bundle/$member")" \
    --arg converted_sha256 "$(sha "$CONVERTED/$member")" '. + [{member:$member,source_sha256:$source_sha256,converted_sha256:$converted_sha256,equal:($source_sha256==$converted_sha256)}]' <<< "$checks")
done
printf '%s\n' "$checks" > "$OUT/.conversion-byte-checks.json"
cp "$CONVERTED/manifest.json" "$OUT/.converted-bundle-manifest.json"
[[ $(jq -er '.ablation_switches.completion_policy' "$CONVERTED/manifest.json") == slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2 ]] || { status 'converted completion identity differs'; exit 3; }
[[ $(jq -er '.ablation_switches.report_policy' "$CONVERTED/manifest.json") == slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2 ]] || { status 'converted report identity differs'; exit 3; }
conversion_sha=$(jq -er '.report.source_manifest_sha256' "$OUT/conversion.json")
[[ $conversion_sha == "$SOURCE_MANIFEST_SHA" ]] || { status 'conversion source manifest receipt differs'; exit 3; }
jq -n --arg commit "$COMMIT" --arg prod_train_sha256 "$PROD_SHA" --arg convert_bundle_sha256 "$CONVERT_SHA" \
  --arg source_bundle "$source_bundle" --arg source_manifest_sha256 "$SOURCE_MANIFEST_SHA" \
  --arg converted_manifest_sha256 "$(sha "$CONVERTED/manifest.json")" \
  --arg completion_policy "$(jq -er '.ablation_switches.completion_policy' "$CONVERTED/manifest.json")" \
  --arg report_policy "$(jq -er '.ablation_switches.report_policy' "$CONVERTED/manifest.json")" \
  '{implementation_commit:$commit,prod_train_sha256:$prod_train_sha256,convert_bundle_sha256:$convert_bundle_sha256,
    source_bundle:$source_bundle,source_manifest_sha256:$source_manifest_sha256,converted_manifest_sha256:$converted_manifest_sha256,
    completion_policy:$completion_policy,report_policy:$report_policy}' > "$OUT/provenance.json"
mkdir -p "$TRAIN_DIR"
cp -a --reflink=auto "$CONVERTED" "$TRAIN_DIR/latest"
jq --arg output "$TRAIN_DIR" '.output=$output' "$options_path" > "$OPTIONS"
# The trainer runs from a private copy of the run's backend files and compiled-kernel store: it
# reads the saved side's burn.toml, cubecl.toml and kernel choices and writes nothing under RUN_DIR.
# CubeCL keeps its store in the outermost directory above the working directory that holds a
# Cargo.toml; the empty one keeps it here.
mkdir -p "$KERNELS/target"
cp "$source_dir/rust/burn.toml" "$source_dir/rust/cubecl.toml" "$KERNELS/"
: > "$KERNELS/Cargo.toml"
cp -a --reflink=auto "$source_dir/rust/target/environment" "$KERNELS/target/environment" || { status 'kernel store copy failed'; exit 3; }


status "waiting for GPU lock; bundle copy and conversion completed outside GPU hold"
exec 8>"$GPU_LOCK"
flock -x 8
GPU_LOCKED=1
GRANT_EPOCH=$(date +%s.%N)
status "both locks granted; 1200 s wall limit starts now"

# Match the driver's exact CUDA environment and process placement; only the changed arm runs here.
GPU_ENV_FILE=$OUT/.gpu-env.sh
H120_RUNNER="$WORKTREE/experiments/tools/runner.mjs" "$(command -v bun)" -e 'const {GPU_ENV}=await import(process.env.H120_RUNNER); for (const [key,value] of Object.entries(GPU_ENV)) console.log(`export ${key}=${JSON.stringify(value)}`)' > "$GPU_ENV_FILE"
# worktree remains until cleanup, so the pinned runner module above is available.
# shellcheck disable=SC1090
source "$GPU_ENV_FILE"
set +e
mkdir -p "$TRAIN_DIR"
: > "$OUT/changed/train.log"
remaining=$(awk -v start="$GRANT_EPOCH" -v now="$(date +%s.%N)" -v limit="$((LIMIT-END_RESERVE))" 'BEGIN {left=limit-(now-start); if (left > 0) printf "%.3f", left}')
if [[ -n $remaining ]]; then
  setsid timeout --verbose --signal=TERM --kill-after=1 "$remaining" taskset -c "$FAST_CORES" env -C "$KERNELS" RUST_MIN_STACK=16777216 RUST_BACKTRACE=1 \
    "$OUT/bin/prod_train" --config "$OPTIONS" --stop-at-step "$((STEP+3))" > "$OUT/changed/train.log" 2>&1 &
  TRAIN_PID=$!
  wait "$TRAIN_PID"
  TRAIN_RC=$?
  # The trainer finishes its update on SIGTERM, so the timer has to kill it and timeout reports 137;
  # an end by the timer is 124 for the reader, whatever signal ended the trainer.
  if grep -q '^timeout: sending signal' "$OUT/changed/train.log"; then TRAIN_RC=124; fi
  TRAIN_PID=
else
  TRAIN_RC=124
fi
set -e
status "trainer exit=$TRAIN_RC"
exit 0
