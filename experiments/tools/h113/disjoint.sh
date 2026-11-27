#!/bin/bash
# H113 tests[2] (tier 3) on dgx-christos: the disjoint paired look merge_rule rests on. The package (tests[1]'s binary)
# on H112's reset bundle against the parent decoder (H110 look control binary 2cd4a288...) on final-A as trained, both
# run here, gold likelihood on, seed 20261015, the tier-2 flags and DRE_COMPONENT_PROFILE=1, over the H107 decision set
# in rank order: ranks 0-3 (the entry's tests[2].roster; never substituted). No build. One wall limit of LIMIT seconds
# from the moment both locks are held covers setup, both arms and scoring. Package first: budget = (time left - SCORING
# - 2 STARTs) / 2; then the parent: budget = time left - SCORING - one START. Per-document --deadlines in proportion to
# H107 run2 control-decision seconds within each arm's budget; process limit = budget + one START.
# Runs only if tests[1]'s result.json reads SIGNATURE_SHOWN.
# usage: DRE_SOURCE_COMMIT=TOOLS bash disjoint.sh PINS TIER1 TIER2 OUT   (PINS: experiments/tools/h107/pins.json;
#   TIER1, TIER2: tests[0]'s and tests[1]'s OUT; OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") TIER1=$(realpath "$2") TIER2=$(realpath "$3") OUT=$(realpath -m "$4")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
ENTRY_ID=H113-forward-schedule-stop-with-stored-reveal-levels
ENTRY=$TOOLS/experiments/ledger/$ENTRY_ID.json
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT/bin"
source "$TOOLS/experiments/tools/h113/common.sh"
# Ranks 0-3 of experiments/results/H107-decision-set/roster.json with their H107 run2 control-decision seconds.
ORDER=("Çağlar Söyüncü" "Robert K. Huntington" "Ali Akbar Moradi" "Jonathan Joss")
declare -A RUN2_SECONDS=(["Çağlar Söyüncü"]=37.97 ["Robert K. Huntington"]=35.59 ["Ali Akbar Moradi"]=36.22 ["Jonathan Joss"]=34.18)
pinned_inputs
jq -e .pass "$TIER1/summary.json" > /dev/null || { status "tests[0] did not pass; not run"; exit 3; }
[ "$(jq -er .verdict "$TIER2/result.json")" = SIGNATURE_SHOWN ] || { status "tests[1] is not SIGNATURE_SHOWN; not run"; exit 3; }
PACKAGE_SHA256=$(cut -d' ' -f1 "$TIER2/bin/eval_modes-package.sha256")
check "$TIER2/bin/eval_modes-package" "$PACKAGE_SHA256"
check "$PARENT_BINARY" "$PARENT_SHA256"
cp "$TIER2/bin/eval_modes-package" "$OUT/bin/eval_modes-package"; check "$OUT/bin/eval_modes-package" "$PACKAGE_SHA256"
cp "$PARENT_BINARY" "$OUT/bin/eval_modes-parent"; check "$OUT/bin/eval_modes-parent" "$PARENT_SHA256"
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname); tools $DRE_SOURCE_COMMIT; package $PACKAGE_SHA256"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
T0=$(date +%s.%N)
status "both locks held; wall limit $LIMIT s from now"
left() { echo "$LIMIT - ($(date +%s.%N) - $T0)" | bc; }
for arm in package parent; do kernel_copy "$arm"; done
mkdir -p "$OUT/audit-base"
cp -a "$KERNEL_BASE" "$OUT/audit-base/kernel-environment" && chmod -R u+w "$OUT/audit-base/kernel-environment"
user_cache > "$OUT/user-cache-before.txt"
args=(); for id in "${ORDER[@]}"; do args+=("$id=${RUN2_SECONDS[$id]}"); done
PBUDGET=$(calc "($(left) - $SCORING - 2 * $START) / 2")
arm_inputs package decision "$PBUDGET" "${args[@]}"
PWALL=$(calc "$PBUDGET + $START" | cut -d. -f1)
: > "$OUT/package/open-databases.raw"; held package & SAMPLER=$!
process package "$RESET" "$PWALL" "${#ORDER[@]}" on 2
kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
copy_check package
CBUDGET=$(calc "$(left) - $SCORING - $START")
CWALL=$(calc "$CBUDGET + $START" | cut -d. -f1)
if [ "$(echo "$CBUDGET > 0" | bc)" = 1 ]; then
  arm_inputs parent decision "$CBUDGET" "${args[@]}"
  process parent "$FINAL_A" "$CWALL" "${#ORDER[@]}" on 2
else status "no time left for the parent; not started"; fi
user_cache > "$OUT/user-cache-after.txt"
cmp -s "$OUT/user-cache-before.txt" "$OUT/user-cache-after.txt" || status "warning: $USER_CUBECL changed during the parent process"
for arm in package parent; do listing "$OUT/$arm/kernel-environment" > "$OUT/$arm/kernel-environment-after.txt"; done
jq -n --arg tools "$DRE_SOURCE_COMMIT" --arg package "$PACKAGE_SHA256" --arg parent "$PARENT_SHA256" \
  --arg reset_model "$RESET_MODEL_SHA256" --arg final_a "$(pin .bundles.final_a.model_sha256)" --argjson seed "$SEED" \
  --argjson pbudget "$PBUDGET" --argjson pwall "$PWALL" --argjson cbudget "$CBUDGET" --argjson cwall "$CWALL" \
  --argjson limit "$LIMIT" --argjson scoring "$SCORING" --argjson start "$START" \
  --argjson documents "$(printf '%s\n' "${ORDER[@]}" | jq -R . | jq -s .)" \
  '{order:"package, then parent",documents:$documents,
    package:{binary_sha256:$package,model_sha256:$reset_model,budget_seconds:$pbudget,wall_seconds:$pwall},
    parent:{binary_sha256:$parent,model_sha256:$final_a,budget_seconds:$cbudget,wall_seconds:$cwall},
    sampling_seed:$seed,gold_likelihood:"on",wall_limit_seconds:$limit,scoring_reserve_seconds:$scoring,process_start_seconds:$start,tools:$tools}' > "$OUT/manifest.json"
"$BUN" "$TOOLS/experiments/tools/h107/autotune-audit.mjs" --master "$KERNEL_BASE" --base "$OUT/audit-base/kernel-environment/target/environment" \
  --arm "parent=$OUT/parent/kernel-environment/target/environment" --arm "package=$OUT/package/kernel-environment/target/environment" \
  --compare parent,package > "$OUT/autotune-audit.json" || status "autotune audit exit $?"
"$BUN" "$TOOLS/experiments/tools/h113/report.mjs" "$ENTRY" "$OUT" --tier 3 --result "$OUT/result.json" > "$OUT/result.txt" 2>&1 || status "report exit $?"
status "scored; $(left) s of $LIMIT left"
