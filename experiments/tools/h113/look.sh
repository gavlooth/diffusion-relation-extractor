#!/bin/bash
# H113 tests[1] (tier 2) on dgx-christos: the package (this entry's commit, H110 + H112 + H113) on H112's reset bundle
# over the five seen report-cohort documents, seed 20261015, gold likelihood off, the H110/H112 look flags and
# DRE_COMPONENT_PROFILE=1. The parent (H110 look control arm, binary 2cd4a288..., final-A as trained) and H112 alone
# (H112 look treatment arm, same reset bundle) are the archived looks, read in place and pinned by sha256 (cross-run).
# One wall limit of LIMIT seconds from the moment both locks are held covers the package build, setup, the package
# arm and scoring. Package budget = time left after build and setup - SCORING - one START; per-document --deadlines in
# proportion to the parent's H110 seconds; process limit = budget + one START.
# usage: DRE_SOURCE_COMMIT=TOOLS bash look.sh PINS SRC PACKAGE TIER1 OUT   (PINS: experiments/tools/h107/pins.json;
#   SRC: a clean git checkout holding PACKAGE, not the one this script runs from; TIER1: tests[0]'s OUT; OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") SRC=$(realpath "$2") PACKAGE=$3 TIER1=$(realpath "$4") OUT=$(realpath -m "$5")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
ENTRY_ID=H113-forward-schedule-stop-with-stored-reveal-levels
ENTRY=$TOOLS/experiments/ledger/$ENTRY_ID.json
[ -n "${DRE_SOURCE_COMMIT:-}" ] || { echo "DRE_SOURCE_COMMIT names the tools commit" >&2; exit 2; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT/bin"
source "$TOOLS/experiments/tools/h113/common.sh"
ARCHIVE=/home/christos/dre-scratch/experiments/slot-born-opbench
# The archived arms (experiments/results/H110/look/sha256.txt, experiments/results/H112/look/sha256.txt).
PARENT_REPORT=$ARCHIVE/h110/look/control/report.json PARENT_REPORT_SHA256=c8760cb8f8ee14970c7cd57ffe77f69a759d6a43c3bf628d9eebb2d8d13b5013
PARENT_LOG=$ARCHIVE/h110/look/control/eval.err PARENT_LOG_SHA256=98a402737c16e0dc8591486dcabe654257d9e81c12142e42edce9885de4f8660
H112_REPORT=$ARCHIVE/h112/look/treatment/report.json H112_REPORT_SHA256=0ff5fe663e7f5cca0579778a6a66272ad56d02ea5d226d4b62892c4ddbabe185
H112_LOG=$ARCHIVE/h112/look/treatment/eval.err H112_LOG_SHA256=1b1b5fc5045dc0c79daf58325591ead51fa4cb49323415aa450410ad153e5c4b
ORDER=("Tartu" "Glandularia" "Ocean Waves (film)" "Carey Business School" "Siberia Governorate")
# The parent's H110 look seconds per document: the proportions of the per-document deadlines.
declare -A PARENT_SECONDS=(["Tartu"]=98.0 ["Glandularia"]=19.1 ["Ocean Waves (film)"]=22.1 ["Carey Business School"]=29.3 ["Siberia Governorate"]=27.0)
pinned_inputs
for f in PARENT_REPORT PARENT_LOG H112_REPORT H112_LOG; do sum=${f}_SHA256; check "${!f}" "${!sum}"; done
jq -e .pass "$TIER1/summary.json" > /dev/null || { status "tests[0] did not pass; not run"; exit 3; }
cd "$SRC/rust"
[ -z "$(git status --porcelain)" ] || { status "$SRC is not clean; not run"; exit 3; }
[ "$(git rev-parse "$PACKAGE")" = "$(jq -er .commit "$TIER1/summary.json")" ] || { status "$PACKAGE is not tests[0]'s commit; not run"; exit 3; }
source "$ENV_FILE"
status "waiting for both locks as pid $$ $(whoami)@$(hostname); tools $DRE_SOURCE_COMMIT; package $PACKAGE"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
T0=$(date +%s.%N)
status "both locks held; wall limit $LIMIT s from now"
left() { echo "$LIMIT - ($(date +%s.%N) - $T0)" | bc; }
git checkout -q --detach "$PACKAGE"
rc=0; CARGO_INCREMENTAL=1 timeout -s TERM -k 30 "$(left | cut -d. -f1)" cargo build -j 6 --release --offline --features cuda --bin eval_modes > "$OUT/build-package.log" 2>&1 || rc=$?
status "package build at $PACKAGE exit $rc; $(left) s left"
[ "$rc" = 0 ] || { status "build failed; stopped (incomplete)"; exit 5; }
cp "$CARGO_TARGET_DIR/release/eval_modes" "$OUT/bin/eval_modes-package"
echo "$(sha "$OUT/bin/eval_modes-package") $PACKAGE" > "$OUT/bin/eval_modes-package.sha256"
kernel_copy package
mkdir -p "$OUT/audit-base"
cp -a "$KERNEL_BASE" "$OUT/audit-base/kernel-environment" && chmod -R u+w "$OUT/audit-base/kernel-environment"
user_cache > "$OUT/user-cache-before.txt"
PBUDGET=$(calc "$(left) - $SCORING - $START")
args=(); for id in "${ORDER[@]}"; do args+=("$id=${PARENT_SECONDS[$id]}"); done
arm_inputs package cohort "$PBUDGET" "${args[@]}"
PWALL=$(calc "$PBUDGET + $START" | cut -d. -f1)
: > "$OUT/package/open-databases.raw"; held package & SAMPLER=$!
process package "$RESET" "$PWALL" "${#ORDER[@]}" off 1
kill "$SAMPLER"; wait "$SAMPLER" 2>/dev/null || true
copy_check package
listing "$OUT/package/kernel-environment" > "$OUT/package/kernel-environment-after.txt"
jq -n --arg tools "$DRE_SOURCE_COMMIT" --arg package "$(cat "$OUT/bin/eval_modes-package.sha256")" --arg parent_binary "$PARENT_SHA256" \
  --arg reset_model "$RESET_MODEL_SHA256" --arg final_a "$(pin .bundles.final_a.model_sha256)" --argjson seed "$SEED" \
  --argjson budget "$PBUDGET" --argjson wall "$PWALL" --argjson limit "$LIMIT" --argjson scoring "$SCORING" --argjson start "$START" \
  --arg pr "$PARENT_REPORT" --arg prs "$PARENT_REPORT_SHA256" --arg pl "$PARENT_LOG" --arg pls "$PARENT_LOG_SHA256" \
  --arg hr "$H112_REPORT" --arg hrs "$H112_REPORT_SHA256" --arg hl "$H112_LOG" --arg hls "$H112_LOG_SHA256" \
  --argjson documents "$(printf '%s\n' "${ORDER[@]}" | jq -R . | jq -s .)" \
  '{documents:$documents,package:{binary:$package,model_sha256:$reset_model,budget_seconds:$budget,wall_seconds:$wall},
    parent:{report:$pr,report_sha256:$prs,log:$pl,log_sha256:$pls,binary_sha256:$parent_binary,model_sha256:$final_a,note:"H110 look control arm, cross-run"},
    h112:{report:$hr,report_sha256:$hrs,log:$hl,log_sha256:$hls,binary_sha256:"f02c561b82e048de1c81603d60894895a61bddbc448bf1d06c4d7e44a4e8c82c",model_sha256:$reset_model,note:"H112 look treatment arm, cross-run"},
    sampling_seed:$seed,wall_limit_seconds:$limit,scoring_reserve_seconds:$scoring,process_start_seconds:$start,tools:$tools}' > "$OUT/manifest.json"
"$BUN" "$TOOLS/experiments/tools/h107/autotune-audit.mjs" --master "$KERNEL_BASE" --base "$OUT/audit-base/kernel-environment/target/environment" \
  --arm "package=$OUT/package/kernel-environment/target/environment" > "$OUT/autotune-audit.json" || status "autotune audit exit $?"
"$BUN" "$TOOLS/experiments/tools/h113/report.mjs" "$ENTRY" "$OUT" --tier 2 --result "$OUT/result.json" > "$OUT/result.txt" 2>&1 || status "report exit $?"
status "scored; $(left) s of $LIMIT left"
