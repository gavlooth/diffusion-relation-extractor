#!/bin/bash
# H110 tests[1] on dgx-christos: one paired look, treatment (the change) against its implementation parent (both
# carry the logging commit), five seen report-cohort documents in registered order, final-A at seed 20261015, gold
# likelihood off, the H107 look's flags and environment (DRE_COMPONENT_PROFILE=1). One wall limit of LIMIT seconds
# from the moment both locks are held covers both builds, setup, both arms and scoring; publication (fetching and
# committing the results) follows at once and is charged to the same 20 minutes in the entry's record.
#   1. Build eval_modes at CONTROL, then at TREATMENT, in SRC (cuda, release, -j 6); copy each binary with sha256.
#   2. Size the roster before either arm runs: the longest prefix of the registered order whose expected time fits one
#      arm's share of what is left after the scoring reserve; expected time = the H107 look's candidate-arm seconds of
#      those documents plus that look's process start. No document fits: nothing starts (incomplete).
#   3. Treatment, then control: one process each over the pinned prefix, timeout = one arm's share; each from its own
#      fresh private copy of the pinned kernel environment with the empty Cargo.toml marker. The first process is
#      also the check that the copy's database is the one held open (/proc/PID/fd) and that the user cache is
#      unchanged; a failed check stops before the control arm.
#   4. Autotune audit; report.mjs over both arms into OUT/result.json.
# usage: DRE_SOURCE_COMMIT=TOOLS bash look.sh PINS SRC TREATMENT CONTROL OUT   (PINS: experiments/tools/h107/pins.json;
#   SRC: a clean git checkout holding both commits, not the one this script runs from; OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") SRC=$(realpath "$2") TREATMENT=$3 CONTROL=$4 OUT=$(realpath -m "$5")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
# 1200 s: the owner's rule that an experiment is readable within 20 minutes.
LIMIT=1200
# 60 s: report.mjs reads two reports and two logs in seconds; the rest covers the audit and writing the result.
SCORING=60
# The H107 look's candidate arm (experiments/results/H107-look; chunk reports of 2026-11-26): seconds per document
# in registered order, and one process start = chunk-1's 400.15 s minus its five documents' 383.62 s.
ORDER=("Tartu" "Carey Business School" "Ocean Waves (film)" "Siberia Governorate" "Glandularia")
EXPECTED=(112.72 24.99 24.94 30.15 20.52)
START=16.5
pin() { jq -er "$1" "$PINS"; }
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT/bin"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
SHARDS_DIR=$(pin .shards.dir) BUNDLE=$(pin .bundles.final_a.dir) KERNEL_BASE=$(pin .kernel_environment.base)
INVENTORY=$(pin .trusted_inventory.path) INVENTORY_SHA256=$(pin .trusted_inventory.sha256) DEADLINES=$(pin .deadlines.path)
BUDGET=$(pin .budget.file) ENV_FILE=$(pin .environment_file.path) BUN=$(pin .bun)
check() { [ "$(sha "$1")" = "$2" ] || { status "$1 differs from its pin; not run"; exit 3; }; }
check "$BUNDLE/model.bpk" "$(pin .bundles.final_a.model_sha256)"
check "$BUNDLE/config.json" "$(pin .bundles.final_a.config_sha256)"
check "$SHARDS_DIR/shards.json" "$(pin .shards.sha256)"
check "$INVENTORY" "$INVENTORY_SHA256"
check "$DEADLINES" "$(pin .deadlines.sha256)"
check "$ENV_FILE" "$(pin .environment_file.sha256)"
(cd "$KERNEL_BASE" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) \
  && jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$KERNEL_BASE" && sha256sum -c --quiet - > /dev/null 2>&1) \
  || { status "kernel environment base differs from its pin; not run"; exit 3; }
cd "$SRC/rust"
[ -z "$(git status --porcelain)" ] || { status "$SRC is not clean; not run"; exit 3; }
[ "$(git rev-parse "$TREATMENT^")" = "$(git rev-parse "$CONTROL")" ] || { status "$CONTROL is not the parent of $TREATMENT; not run"; exit 3; }
# The registered documents' singleton shards, in registered order.
SHARD_FILES=()
for id in "${ORDER[@]}"; do
  line=$(jq -r --arg id "$id" '.shards[] | select(.set == "cohort" and .id == $id) | "\(.file) \(.sha256)"' "$SHARDS_DIR/shards.json")
  [ -n "$line" ] || { status "no cohort shard for $id; not run"; exit 3; }
  read -r file shard_sha256 <<< "$line"; check "$SHARDS_DIR/$file" "$shard_sha256"; SHARD_FILES+=("$SHARDS_DIR/$file")
done
listing() { (cd "$1" && find . -type f | sed 's#^\./##' | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done); }
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname); tools $DRE_SOURCE_COMMIT; treatment $TREATMENT; control $CONTROL"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
T0=$(date +%s.%N)
status "both locks held; wall limit $LIMIT s from now"
left() { echo "$LIMIT - ($(date +%s.%N) - $T0)" | bc | cut -d. -f1; }
for pair in "control $CONTROL" "treatment $TREATMENT"; do
  set -- $pair; arm=$1 commit=$2
  git checkout -q --detach "$commit"
  # Incremental: the second build recompiles only what the change touches, leaving time for the arms; both arms are
  # built the same way (codegen partitioning only, no change to floating-point operations).
  rc=0; CARGO_INCREMENTAL=1 timeout -s TERM -k 30 "$(left)" cargo build -j 6 --release --offline --features cuda --bin eval_modes > "$OUT/build-$arm.log" 2>&1 || rc=$?
  status "$arm build at $commit exit $rc; $(left) s left"
  [ "$rc" = 0 ] || { status "build failed; stopped (incomplete)"; exit 5; }
  cp "$CARGO_TARGET_DIR/release/eval_modes" "$OUT/bin/eval_modes-$arm"
  echo "$(sha "$OUT/bin/eval_modes-$arm") $commit" > "$OUT/bin/eval_modes-$arm.sha256"
done
git checkout -q --detach "$TREATMENT"
# The roster, before either arm runs.
SHARE=$(echo "($(left) - $SCORING) / 2" | bc | cut -d. -f1)
COUNT=0 NEED=$START
for ((i = 0; i < ${#ORDER[@]}; i++)); do
  NEED=$(echo "$NEED + ${EXPECTED[$i]}" | bc)
  [ "$(echo "$NEED <= $SHARE" | bc)" = 1 ] && COUNT=$((i + 1)) || break
done
jq -n --argjson share "$SHARE" --argjson count "$COUNT" --argjson start "$START" --argjson limit "$LIMIT" --argjson scoring "$SCORING" \
  --arg control "$(cat "$OUT/bin/eval_modes-control.sha256")" --arg treatment "$(cat "$OUT/bin/eval_modes-treatment.sha256")" \
  --arg control_commit "$CONTROL" --arg treatment_commit "$TREATMENT" --arg tools "$DRE_SOURCE_COMMIT" \
  '{order:"treatment, then control",arm_seconds:$share,documents:$count,registered:$ARGS.positional,
    pinned:$ARGS.positional[:$count],expected_start_seconds:$start,wall_limit_seconds:$limit,scoring_reserve_seconds:$scoring,
    binaries:{control:$control,treatment:$treatment},commits:{control:$control_commit,treatment:$treatment_commit},tools:$tools}' \
  --args "${ORDER[@]}" > "$OUT/manifest.json"
if [ "$COUNT" = 0 ]; then status "no document fits one arm's $SHARE s; nothing started (incomplete)"; exit 6; fi
status "roster pinned: $COUNT documents, $SHARE s per arm"
jq -s '.[0] + {records: [.[].records[]]}' "${SHARD_FILES[@]:0:$COUNT}" > "$OUT/cohort.json"
process() { # ARM
  local arm=$1 D=$OUT/$1 wall=$SHARE
  local args=(--bundle "$BUNDLE" --output "$D/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents "$COUNT"
    --cohort "$OUT/cohort.json" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" --deadlines "$DEADLINES"
    --gold-likelihood off --modes proposed --threads 1)
  local environment=(CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1)
  jq -n --arg binary_sha256 "$(sha "$OUT/bin/eval_modes-$arm")" --arg cohort_sha256 "$(sha "$OUT/cohort.json")" --arg args "${args[*]}" \
    --arg environment "${environment[*]}" --arg working_directory "$D/kernel-environment" --argjson wall "$wall" --arg tools_commit "$DRE_SOURCE_COMMIT" \
    '{binary_sha256:$binary_sha256,cohort_sha256:$cohort_sha256,args:$args,environment:$environment,working_directory:$working_directory,
      wall_seconds:$wall,tools_commit:$tools_commit}' > "$D/provenance.json"
  status "$arm start, $wall s wall, $(left) s left"
  local began from rc seconds
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  (cd "$D/kernel-environment" && env "${environment[@]}" timeout -s TERM -k 30 "$wall" "$OUT/bin/eval_modes-$arm" "${args[@]}") > "$D/eval.out" 2> "$D/eval.err"
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" '{exit:$exit,seconds:$seconds,gpu_minutes:($seconds/60),timed_out:($exit==124 or $exit==137)}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:"H110-re-mask-only-for-committing-challengers",test:1}],note:"H110 tests[1] look, both locks held by look.sh"}' >> "$BUDGET"
  status "$1 ended: $(jq -c . "$D/run.json")"
}
for arm in treatment control; do
  mkdir -p "$OUT/$arm"
  cp -a "$KERNEL_BASE" "$OUT/$arm/kernel-environment" && chmod -R u+w "$OUT/$arm/kernel-environment"
  jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$OUT/$arm/kernel-environment" && sha256sum -c --quiet - > /dev/null 2>&1) \
    || { status "kernel environment copy for $arm differs from its pin; stopped"; exit 3; }
  # CubeCL's cache root is the outermost directory holding a Cargo.toml above the working directory (H107 run fault).
  : > "$OUT/$arm/kernel-environment/Cargo.toml"
  listing "$OUT/$arm/kernel-environment" > "$OUT/$arm/kernel-environment-before.txt"
done
mkdir -p "$OUT/audit-base"
cp -a "$KERNEL_BASE" "$OUT/audit-base/kernel-environment" && chmod -R u+w "$OUT/audit-base/kernel-environment"
USER_CUBECL=${XDG_CACHE_HOME:-$HOME/.cache}/cubecl
user_cache() { [ -d "$USER_CUBECL" ] && find "$USER_CUBECL" -type f | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done; true; }
held() { while :; do for p in $(pgrep -f -- "--output $OUT/treatment/report.json" || true); do for f in /proc/$p/fd/*; do readlink "$f" || true; done 2>/dev/null; done | { grep -F '.db' || true; } >> "$OUT/treatment/open-databases.raw"; sleep 0.2; done; }
user_cache > "$OUT/user-cache-before.txt"
: > "$OUT/treatment/open-databases.raw"; held & SAMPLER=$!
process treatment
kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
sort -u "$OUT/treatment/open-databases.raw" > "$OUT/treatment/open-databases.txt"
user_cache > "$OUT/user-cache-after-treatment.txt"
COPY_DB=$OUT/treatment/kernel-environment/target/environment/
if ! grep -qF "$COPY_DB" "$OUT/treatment/open-databases.txt" || grep -vqF "$COPY_DB" "$OUT/treatment/open-databases.txt"; then
  status "check failed: the treatment process did not hold only databases in $COPY_DB; stopped"; exit 4
fi
cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after-treatment.txt" || { status "check failed: $USER_CUBECL changed; stopped"; exit 4; }
status "check passed: the treatment process held $(paste -sd' ' "$OUT/treatment/open-databases.txt"); $USER_CUBECL unchanged"
process control
user_cache > "$OUT/user-cache-after.txt"
cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after.txt" || status "warning: $USER_CUBECL changed during the control process"
for arm in treatment control; do listing "$OUT/$arm/kernel-environment" > "$OUT/$arm/kernel-environment-after.txt"; done
"$BUN" "$TOOLS/experiments/tools/h107/autotune-audit.mjs" --master "$KERNEL_BASE" --base "$OUT/audit-base/kernel-environment/target/environment" \
  --arm "control=$OUT/control/kernel-environment/target/environment" --arm "treatment=$OUT/treatment/kernel-environment/target/environment" \
  --compare control,treatment > "$OUT/autotune-audit.json" || status "autotune audit exit $?"
"$BUN" "$TOOLS/experiments/tools/h110/report.mjs" "$TOOLS/experiments/ledger/H110-re-mask-only-for-committing-challengers.json" "$OUT" --tier 2 \
  --result "$OUT/result.json" > "$OUT/result.txt" 2>&1 || status "report exit $?"
status "scored; $(left) s of $LIMIT left"
