#!/bin/bash
# H112 tests[1] on dgx-christos: one look, H110 plus the level-conditioned baseline on the reset bundle (treatment)
# against H110 alone on final-A as trained (control: the H110 look's treatment binary, unchanged). Seed 20261015, gold
# likelihood off, the H110 look's flags and DRE_COMPONENT_PROFILE=1. One wall limit of LIMIT seconds from the moment
# both locks are held covers the treatment build, setup, both arms and scoring; publication follows at once and is
# charged to the same 20 minutes in the entry's record.
#   1. Pins: final-A (the control's bundle) equals the H110 look's final-A pin; the reset bundle (tests[0]'s, read from
#      its summary.json) is the treatment's only bundle and differs from final-A; the control binary's sha256 is the
#      H110 look's treatment binary.
#   2. Build eval_modes at TREATMENT in SRC (cuda, release, -j 6, incremental on tests[0]'s build).
#   3. Treatment first: Tartu, Glandularia, Ocean Waves (film), Carey Business School, Siberia Governorate; per-document
#      --deadlines from the arm's budget in proportion to the parent's seconds. Budget = (time left - SCORING - 2
#      process starts)/2; the process limit adds one process start for itself and the other as the margin a document
#      may run past its deadline (the deadline is read between calls). Then the control over the four short documents
#      with budget = time left - SCORING - one process start. Tartu's control is the saved H110 look treatment log
#      (same binary; table only). Each arm from its own fresh private copy of the pinned kernel environment with the
#      empty Cargo.toml marker; the treatment process is also the check that the copy's database is the one held open
#      (/proc/PID/fd) and that the user cache is unchanged; a failed check stops before the control.
#   4. Autotune audit; report.mjs into OUT/result.json.
# usage: DRE_SOURCE_COMMIT=TOOLS bash look.sh PINS SRC TREATMENT TIER1 OUT   (PINS: experiments/tools/h107/pins.json;
#   SRC: a clean git checkout holding TREATMENT, not the one this script runs from; TIER1: tests[0]'s OUT; OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") SRC=$(realpath "$2") TREATMENT=$3 TIER1=$(realpath "$4") OUT=$(realpath -m "$5")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
ENTRY=$TOOLS/experiments/ledger/H112-level-conditioned-count-baseline-on-the-repaired-reveal-order.json
# 1200 s: the owner's rule that an experiment is readable within 20 minutes.
LIMIT=1200
# 41 s: the registered scoring reserve (report.mjs reads two reports and three logs; the audit; writing the result).
SCORING=41
# 16.5 s: one process start, the H107 look's chunk-1 400.15 s minus its five documents' 383.62 s.
START=16.5
# The control binary: the H110 look's treatment binary (experiments/results/H110/look/sha256.txt).
CONTROL_BINARY=/home/christos/dre-scratch/experiments/slot-born-opbench/h110/look/bin/eval_modes-treatment
CONTROL_SHA256=4f15d502eef195f8dd20bcad5ce6bcd6adb10ac63390d6ab05424c79901fe0d6
CONTROL_TARTU_LOG=$TOOLS/experiments/results/H110/look/treatment/eval.err
CONTROL_TARTU_SHA256=ce06d2fbecf40eb9f9185c9650ec2dfa3cdb272ef194bb3315a45dad0b98552a
# The parent's (H110 control's) seconds per document, the proportions of the per-document deadlines.
TREATMENT_ORDER=("Tartu" "Glandularia" "Ocean Waves (film)" "Carey Business School" "Siberia Governorate")
CONTROL_ORDER=("Glandularia" "Ocean Waves (film)" "Carey Business School" "Siberia Governorate")
declare -A PARENT=(["Tartu"]=98.0 ["Glandularia"]=19.1 ["Ocean Waves (film)"]=22.1 ["Carey Business School"]=29.3 ["Siberia Governorate"]=27.0)
pin() { jq -er "$1" "$PINS"; }
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT/bin"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
SHARDS_DIR=$(pin .shards.dir) BUNDLE=$(pin .bundles.final_a.dir) KERNEL_BASE=$(pin .kernel_environment.base) SEED=$(pin .bundles.final_a.sampling_seed)
INVENTORY=$(pin .trusted_inventory.path) INVENTORY_SHA256=$(pin .trusted_inventory.sha256)
BUDGET=$(pin .budget.file) ENV_FILE=$(pin .environment_file.path) BUN=$(pin .bun)
check() { [ "$(sha "$1")" = "$2" ] || { status "$1 differs from its pin; not run"; exit 3; }; }
check "$BUNDLE/model.bpk" "$(pin .bundles.final_a.model_sha256)"
check "$BUNDLE/config.json" "$(pin .bundles.final_a.config_sha256)"
check "$SHARDS_DIR/shards.json" "$(pin .shards.sha256)"
check "$INVENTORY" "$INVENTORY_SHA256"
check "$ENV_FILE" "$(pin .environment_file.sha256)"
check "$CONTROL_BINARY" "$CONTROL_SHA256"
check "$CONTROL_TARTU_LOG" "$CONTROL_TARTU_SHA256"
jq -e .pass "$TIER1/summary.json" > /dev/null || { status "tests[0] did not pass; not run"; exit 3; }
RESET=$TIER1/reset-bundle
check "$RESET/model.bpk" "$(jq -er .reset.model_sha256 "$TIER1/summary.json")"
check "$RESET/config.json" "$(jq -er .reset.config_sha256 "$TIER1/summary.json")"
[ "$(sha "$RESET/model.bpk")" != "$(pin .bundles.final_a.model_sha256)" ] || { status "the reset bundle is final-A; not run"; exit 3; }
(cd "$KERNEL_BASE" && find . -type f | sed 's#^\./##' | sort) | cmp -s - <(jq -r '.kernel_environment.files | keys[]' "$PINS" | sort) \
  && jq -r '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' "$PINS" | (cd "$KERNEL_BASE" && sha256sum -c --quiet - > /dev/null 2>&1) \
  || { status "kernel environment base differs from its pin; not run"; exit 3; }
cd "$SRC/rust"
[ -z "$(git status --porcelain)" ] || { status "$SRC is not clean; not run"; exit 3; }
[ "$(git rev-parse "$TREATMENT")" = "$(jq -er .commit "$TIER1/summary.json")" ] || { status "$TREATMENT is not tests[0]'s commit; not run"; exit 3; }
shard() { # ID -> "FILE SHA256 RECORD_SHA256" of its singleton cohort shard
  jq -er --arg id "$1" '.shards[] | select(.set == "cohort" and .id == $id) | "\(.file) \(.sha256) \(.record_sha256)"' "$SHARDS_DIR/shards.json"
}
for id in "${TREATMENT_ORDER[@]}"; do read -r file shard_sha256 _ <<< "$(shard "$id")"; check "$SHARDS_DIR/$file" "$shard_sha256"; done
listing() { (cd "$1" && find . -type f | sed 's#^\./##' | sort | while read -r f; do echo "$(sha "$f") $(stat -c '%s %y' "$f") $f"; done); }
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname); tools $DRE_SOURCE_COMMIT; treatment $TREATMENT"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
T0=$(date +%s.%N)
status "both locks held; wall limit $LIMIT s from now"
left() { echo "$LIMIT - ($(date +%s.%N) - $T0)" | bc; }
git checkout -q --detach "$TREATMENT"
rc=0; CARGO_INCREMENTAL=1 timeout -s TERM -k 30 "$(left | cut -d. -f1)" cargo build -j 6 --release --offline --features cuda --bin eval_modes > "$OUT/build-treatment.log" 2>&1 || rc=$?
status "treatment build at $TREATMENT exit $rc; $(left) s left"
[ "$rc" = 0 ] || { status "build failed; stopped (incomplete)"; exit 5; }
cp "$CARGO_TARGET_DIR/release/eval_modes" "$OUT/bin/eval_modes-treatment"
echo "$(sha "$OUT/bin/eval_modes-treatment") $TREATMENT" > "$OUT/bin/eval_modes-treatment.sha256"
cp "$CONTROL_BINARY" "$OUT/bin/eval_modes-control"
echo "$CONTROL_SHA256 3fcfe019356aa2913a89d5461f4b87ea864091f4" > "$OUT/bin/eval_modes-control.sha256"
check "$OUT/bin/eval_modes-control" "$CONTROL_SHA256"
# bc's result as a JSON number (bc writes .5 for 0.5).
calc() { printf '%.3f' "$(echo "$1" | bc -l)"; }
# One arm's cohort and deadlines: DIR BUDGET IDS...; deadline of a document = BUDGET x its parent seconds / the arm's sum.
arm_inputs() {
  local dir=$1 budget=$2; shift 2
  local files=() total=0 id file shard_sha256 record
  for id in "$@"; do total=$(echo "$total + ${PARENT[$id]}" | bc -l); done
  echo '{}' > "$dir/deadlines.json"
  for id in "$@"; do
    read -r file shard_sha256 record <<< "$(shard "$id")"; files+=("$SHARDS_DIR/$file")
    jq --arg r "$record" --argjson ms "$(calc "$budget * ${PARENT[$id]} / $total * 1000")" '.[$r] = $ms' "$dir/deadlines.json" > "$dir/deadlines.next"
    mv "$dir/deadlines.next" "$dir/deadlines.json"
  done
  jq -s '.[0] + {records: [.[].records[]]}' "${files[@]}" > "$dir/cohort.json"
}
process() { # ARM BUNDLE WALL DOCUMENTS
  local arm=$1 bundle=$2 wall=$3 count=$4 D=$OUT/$1
  local args=(--bundle "$bundle" --output "$D/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents "$count"
    --cohort "$D/cohort.json" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" --deadlines "$D/deadlines.json"
    --gold-likelihood off --modes proposed --threads 1)
  local environment=(CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1)
  jq -n --arg binary_sha256 "$(sha "$OUT/bin/eval_modes-$arm")" --arg cohort_sha256 "$(sha "$D/cohort.json")" --arg args "${args[*]}" \
    --arg deadlines_sha256 "$(sha "$D/deadlines.json")" --arg model_sha256 "$(sha "$bundle/model.bpk")" --arg config_sha256 "$(sha "$bundle/config.json")" \
    --arg environment "${environment[*]}" --arg working_directory "$D/kernel-environment" --argjson wall "$wall" --arg tools_commit "$DRE_SOURCE_COMMIT" \
    '{binary_sha256:$binary_sha256,cohort_sha256:$cohort_sha256,deadlines_sha256:$deadlines_sha256,model_sha256:$model_sha256,config_sha256:$config_sha256,
      args:$args,environment:$environment,working_directory:$working_directory,wall_seconds:$wall,tools_commit:$tools_commit}' > "$D/provenance.json"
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
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:"H112-level-conditioned-count-baseline-on-the-repaired-reveal-order",test:1}],note:"H112 tests[1] look, both locks held by look.sh"}' >> "$BUDGET"
  status "$arm ended: $(jq -c . "$D/run.json")"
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
TBUDGET=$(calc "($(left) - $SCORING - 2 * $START) / 2")
arm_inputs "$OUT/treatment" "$TBUDGET" "${TREATMENT_ORDER[@]}"
TWALL=$(calc "$TBUDGET + 2 * $START" | cut -d. -f1)
: > "$OUT/treatment/open-databases.raw"; held & SAMPLER=$!
process treatment "$RESET" "$TWALL" "${#TREATMENT_ORDER[@]}"
kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
sort -u "$OUT/treatment/open-databases.raw" > "$OUT/treatment/open-databases.txt"
user_cache > "$OUT/user-cache-after-treatment.txt"
COPY_DB=$OUT/treatment/kernel-environment/target/environment/
if ! grep -qF "$COPY_DB" "$OUT/treatment/open-databases.txt" || grep -vqF "$COPY_DB" "$OUT/treatment/open-databases.txt"; then
  status "check failed: the treatment process did not hold only databases in $COPY_DB; stopped"; exit 4
fi
cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after-treatment.txt" || { status "check failed: $USER_CUBECL changed; stopped"; exit 4; }
status "check passed: the treatment process held $(paste -sd' ' "$OUT/treatment/open-databases.txt"); $USER_CUBECL unchanged"
CBUDGET=$(calc "$(left) - $SCORING - $START")
CWALL=$(calc "$CBUDGET + $START" | cut -d. -f1)
if [ "$(echo "$CBUDGET > 0" | bc)" = 1 ]; then
  arm_inputs "$OUT/control" "$CBUDGET" "${CONTROL_ORDER[@]}"
  process control "$BUNDLE" "$CWALL" "${#CONTROL_ORDER[@]}"
else status "no time left for the control; not started"; fi
user_cache > "$OUT/user-cache-after.txt"
cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after.txt" || status "warning: $USER_CUBECL changed during the control process"
for arm in treatment control; do listing "$OUT/$arm/kernel-environment" > "$OUT/$arm/kernel-environment-after.txt"; done
jq -n --arg tools "$DRE_SOURCE_COMMIT" --arg treatment "$(cat "$OUT/bin/eval_modes-treatment.sha256")" --arg control "$(cat "$OUT/bin/eval_modes-control.sha256")" \
  --arg reset_model "$(sha "$RESET/model.bpk")" --arg final_a "$(pin .bundles.final_a.model_sha256)" --arg tartu_log "$CONTROL_TARTU_LOG" \
  --argjson treatment_budget "$TBUDGET" --argjson treatment_wall "$TWALL" --argjson control_budget "$CBUDGET" --argjson control_wall "$CWALL" \
  --argjson limit "$LIMIT" --argjson scoring "$SCORING" --argjson start "$START" --argjson seed "$SEED" \
  --argjson treatment_order "$(printf '%s\n' "${TREATMENT_ORDER[@]}" | jq -R . | jq -s .)" --argjson control_order "$(printf '%s\n' "${CONTROL_ORDER[@]}" | jq -R . | jq -s .)" \
  '{order:"treatment, then control",treatment_documents:$treatment_order,control_documents:$control_order,control_saved:{"Tartu":$tartu_log},
    binaries:{treatment:$treatment,control:$control},bundles:{treatment_model_sha256:$reset_model,control_model_sha256:$final_a},sampling_seed:$seed,
    treatment_budget_seconds:$treatment_budget,treatment_wall_seconds:$treatment_wall,control_budget_seconds:$control_budget,control_wall_seconds:$control_wall,
    wall_limit_seconds:$limit,scoring_reserve_seconds:$scoring,process_start_seconds:$start,tools:$tools}' > "$OUT/manifest.json"
"$BUN" "$TOOLS/experiments/tools/h107/autotune-audit.mjs" --master "$KERNEL_BASE" --base "$OUT/audit-base/kernel-environment/target/environment" \
  --arm "control=$OUT/control/kernel-environment/target/environment" --arm "treatment=$OUT/treatment/kernel-environment/target/environment" \
  --compare control,treatment > "$OUT/autotune-audit.json" || status "autotune audit exit $?"
"$BUN" "$TOOLS/experiments/tools/h112/report.mjs" "$ENTRY" "$OUT" --tier 2 --result "$OUT/result.json" > "$OUT/result.txt" 2>&1 || status "report exit $?"
status "scored; $(left) s of $LIMIT left"
