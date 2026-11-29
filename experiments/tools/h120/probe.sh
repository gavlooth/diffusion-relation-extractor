#!/usr/bin/env bash
# H120 tests[1] on dgx-christos. Inputs: RUN_DIR is the read-only
# /home/christos/dre-scratch/experiments/slot-born-run-1 (or its exact copy); STEP is a kept
# snapshot whose live run has a complete saved piece starting there; COMMIT is the implementation
# commit; OUT is a fresh directory under /home/christos/dre-scratch/experiments/H120-forward-draw-places-facts.
# The runner builds prod_train and convert_bundle from COMMIT in a temporary detached worktree,
# release/offline/features=cuda. Build is before the locks; no build time is charged to the 1200 s
# hold. The remote checkout must have the locked Cargo dependencies cached and CUDA build support.
# The run options, source directory (burn.toml and cubecl.toml), data, and snapshot manifest come
# from RUN_DIR/run.json and RUN_DIR/snapshots/STEP. The saved piece's updates +1..+3 are its paired
# arm. No file under RUN_DIR is written. The source snapshot is copied with cp -a --reflink=auto;
# convert_bundle objective runs only on that copy. All bundle copies and the temporary worktree
# are removed on every exit. The GPU hold is at most 1200 s from grant of both locks.
# usage: bash experiments/tools/h120/probe.sh RUN_DIR SNAPSHOT_STEP IMPLEMENTATION_COMMIT OUT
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
FAST_CORES=5-9,15-19

[[ $STEP =~ ^[0-9]+$ && $STEP -gt 0 ]] || { echo 'SNAPSHOT_STEP must be a positive integer' >&2; exit 2; }
[[ -d $RUN_DIR/snapshots/$STEP && -f $RUN_DIR/snapshots/$STEP/manifest.json ]] || { echo "missing snapshot $RUN_DIR/snapshots/$STEP" >&2; exit 2; }
[[ ! -e $OUT ]] || { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT"
mkdir -p "$OUT/bin"
STATUS=$OUT/status.txt
status() { printf '%s %s\n' "$(date -Is)" "$*" >> "$STATUS"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

WORKTREE=$OUT/.build-source
TARGET=$OUT/.build-target
SOURCE_COPY=$OUT/.source-bundle
CONVERTED=$OUT/.converted-bundle
TRAIN_DIR=$OUT/changed
OPTIONS=$OUT/changed-options.json
BUILD_ACTIVE=0
LOCKED=0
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
  if [[ $LOCKED -eq 1 ]]; then flock -u 8; flock -u 9; fi
  rm -rf "$SOURCE_COPY" "$CONVERTED" "$TRAIN_DIR/latest" "$TRAIN_DIR/.latest.tmp"
  if [[ $BUILD_ACTIVE -eq 1 && -d $WORKTREE ]]; then git -C "$REPO" worktree remove --force "$WORKTREE" >/dev/null 2>&1; fi
  rm -rf "$TARGET"
  if [[ -f $STATUS ]]; then status "exiting rc=$rc trainer_rc=$TRAIN_RC"; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'if [[ -n ${TRAIN_PID:-} ]]; then kill -TERM -- "-$TRAIN_PID" 2>/dev/null; wait "$TRAIN_PID" 2>/dev/null; fi; exit 130' INT
trap 'if [[ -n ${TRAIN_PID:-} ]]; then kill -TERM -- "-$TRAIN_PID" 2>/dev/null; wait "$TRAIN_PID" 2>/dev/null; fi; exit 143' TERM HUP

status "preparing commit=$COMMIT step=$STEP; source run is read-only"
git -C "$REPO" cat-file -e "$COMMIT^{commit}" || { status "commit unavailable"; exit 3; }
settings=$RUN_DIR/run.json
options_path=$(jq -er .options "$settings")
source_dir=$(jq -er .source "$settings")
[[ -f $options_path && -f $source_dir/burn.toml && -f $source_dir/cubecl.toml ]] || { status 'run options or backend files missing'; exit 3; }
source_bundle=$RUN_DIR/snapshots/$STEP
SOURCE_MANIFEST_SHA=$(sha "$source_bundle/manifest.json")

# A clean detached checkout and separate target directory pin both executable artifacts to COMMIT.
git -C "$REPO" worktree add --detach "$WORKTREE" "$COMMIT" >> "$STATUS" 2>&1
BUILD_ACTIVE=1
(
  cd "$WORKTREE"
  CARGO_TARGET_DIR="$TARGET" cargo build --release --offline --features cuda --bin prod_train --bin convert_bundle
)
cp "$TARGET/release/prod_train" "$OUT/bin/prod_train"
cp "$TARGET/release/convert_bundle" "$OUT/bin/convert_bundle"
PROD_SHA=$(sha "$OUT/bin/prod_train")
CONVERT_SHA=$(sha "$OUT/bin/convert_bundle")
[[ $(git -C "$WORKTREE" rev-parse HEAD) == "$COMMIT" ]] || { status 'build worktree commit mismatch'; exit 3; }
status "pinned build complete prod_train=$PROD_SHA convert_bundle=$CONVERT_SHA"

# All bundle manipulation is on private copies and occurs before either lock is requested.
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

# Confirm the live saved continuation exists before a GPU pause is requested.
H120_RUN_DIR="$RUN_DIR" H120_STEP="$STEP" "$(command -v bun)" -e '
  import { readFileSync, readdirSync, statSync } from "node:fs";
  import { join } from "node:path";
  const run=process.env.H120_RUN_DIR, step=Number(process.env.H120_STEP);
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
  const newest=Math.max(...snapshots);
  if(step!==newest) throw Error(`SNAPSHOT_STEP must be newest eligible snapshot ${newest}`);
  for (let n=1;n<=3;n++) if (!metricSteps.has(step+n)) throw Error(`saved metrics lack step ${step+n}`);
  const queued=events.findLast(row=>row.kind==="piece_queued"&&row.start===step);
  if (!queued) throw Error(`no saved piece starts at ${step}`);
  const done=events.findLast(row=>row.kind==="piece_done"&&row.start===step&&row.target===queued.target);
  if (!done||done.code!==0||done.reached!==queued.target||done.reached<step+3) throw Error(`saved piece starting at ${step} did not complete`);
'

status "waiting for runner and GPU locks; build, copy and conversion complete outside the hold"
exec 9>"$RUNNER_LOCK"
flock -x 9
exec 8>"$GPU_LOCK"
flock -x 8
LOCKED=1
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
remaining=$(awk -v start="$GRANT_EPOCH" -v now="$(date +%s.%N)" 'BEGIN {left=1200-(now-start); if (left > 0) printf "%.3f", left}')
if [[ -n $remaining ]]; then
  setsid timeout --verbose --signal=TERM --kill-after=1 "$remaining" taskset -c "$FAST_CORES" env RUST_MIN_STACK=16777216 RUST_BACKTRACE=1 \
    "$OUT/bin/prod_train" --config "$OPTIONS" --stop-at-step "$((STEP+3))" > "$OUT/changed/train.log" 2>&1 &
  TRAIN_PID=$!
  wait "$TRAIN_PID"
  TRAIN_RC=$?
  TRAIN_PID=
else
  TRAIN_RC=124
fi
set -e
status "trainer exit=$TRAIN_RC"
exit 0
