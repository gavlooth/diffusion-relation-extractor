#!/bin/bash
# H113 tests[0] on dgx-christos, CPU only, under runner.lock at -j 6; one wall limit from the moment the lock is held,
# build included. On COMMIT in SRC (release test builds with the cuda feature, so the dependencies are the ones the
# tests[1] eval_modes build reuses), the registered checks and the applicable existing tests:
#   dre-relations: slot_born::tests (the schedule stop's boundaries, H112's clock and baseline checks),
#     count_features::tests, triplet_head::tests (the count law);
#   root: reverse:: (stored levels' forward law, deferral and eviction keeping fields due, EMPTY closure and reopening,
#     H110's order fixtures), extract::live_tests (exit labels, decision agreement on identical clocks, live extraction),
#     extract::tests::extraction_count_context (the count context extraction carries),
#     train::production_loop::source_training::triplet::tests::{forward_rows, count_reader, opening_trace, slot_born_trusted,
#     objective_runs} (rust/src/train/production_triplet.rs is module `triplet` of `source_training` in production_loop.rs)
#     (forward-row reconstruction, exposure and the attached decision on mixed own/forward rows), train::count_fit::tests.
# (The first run of 40af0e82 filtered on train::production_triplet::, a path that does not exist: those tests did not run.)
# OUT/summary.json by summary.mjs: every outcome; pass = all ran and passed and every required test is among them.
# usage: bash checks.sh ENV SRC COMMIT OUT   (ENV: PATH and CARGO_TARGET_DIR; SRC: a clean git checkout holding
#   COMMIT, not the checkout this script runs from; OUT fresh)
set -euo pipefail
ENV_FILE=$(realpath "$1") SRC=$(realpath "$2") COMMIT=$3 OUT=$(realpath -m "$4")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
PINS=$TOOLS/experiments/tools/h107/pins.json
# 1200 s: the owner's rule that a test is readable within 20 minutes, build included.
LIMIT=1200
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
pin() { jq -er "$1" "$PINS"; }
source "$ENV_FILE"
cd "$SRC/rust"
[ -z "$(git status --porcelain)" ] || { status "$SRC is not clean; not run"; exit 3; }
git rev-parse --verify -q "$COMMIT^{commit}" > /dev/null || { status "$SRC lacks $COMMIT; not run"; exit 3; }
status "waiting for $(pin .locks.runner) as pid $$; commit $COMMIT"
exec 9<>"$(pin .locks.runner)"; flock -x 9
T0=$(date +%s)
status "runner.lock held; wall limit $LIMIT s from now"
left() { echo $((LIMIT - ($(date +%s) - T0))); }
git checkout -q --detach "$COMMIT"
rc=0
P=train::production_loop::source_training::triplet::tests
[ "$(left)" -gt 0 ] && timeout -s TERM -k 30 "$(left)" cargo test -j 6 --release --offline --features cuda -p dre-relations -p diffusion-relation-extractor --lib \
  -- slot_born::tests count_features::tests triplet_head::tests reverse:: extract::live_tests extract::tests::extraction_count_context \
  $P::forward_rows $P::count_reader $P::opening_trace $P::slot_born_trusted $P::objective_runs train::count_fit::tests \
  --nocapture --test-threads 1 > "$OUT/tests.log" 2>&1 || rc=$?
status "tests exit $rc; $(left) s left"
"$(pin .bun)" "$TOOLS/experiments/tools/h113/summary.mjs" "$OUT" "$COMMIT" "$rc" "$(( $(date +%s) - T0 ))" > "$OUT/summary.json"
status "summary written: pass $(jq .pass "$OUT/summary.json"); $(left) s left of $LIMIT"
jq -e .pass "$OUT/summary.json" > /dev/null
