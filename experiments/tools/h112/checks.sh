#!/bin/bash
# H112 tests[0] on dgx-christos, CPU only, under runner.lock at -j 6; one wall limit from the moment the lock is held,
# build included. On COMMIT in SRC (release test builds with the cuda feature, so the dependencies are the ones the
# tests[1] eval_modes build reuses):
#   1. dre-relations: slot_born::tests (H108 (a2) check 1 against the committed reference fixture, H112_BASELINE; the
#      clock check, H112_CLOCK) and triplet_head::tests (H108 (a2) check 2, the batched f32 law, H112_TENSOR; the
#      existing count-law tests).
#   2. The root crate: reverse:: (H110's reverse-order fixtures and the existing reverse tests), extract::live_tests
#      (live CPU extraction) and train::count_fit::tests (the existing count-fit tests).
#   3. The reset bundle: count_fit reset on final-A (pinned in experiments/tools/h107/pins.json, its sha256 checked
#      first) into OUT/reset-bundle with the look's sampling seed; count_fit checks every tensor outside the count
#      network byte-identical and the residual exactly zero on a batch of inputs, and prints the copy's sha256.
#   4. OUT/summary.json by summary.mjs: every test outcome, the three H112_* lines, the reset report; pass = all of them.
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
sha() { sha256sum "$1" | cut -d' ' -f1; }
pin() { jq -er "$1" "$PINS"; }
source "$ENV_FILE"
BUNDLE=$(pin .bundles.final_a.dir) SEED=$(pin .bundles.final_a.sampling_seed)
[ "$(sha "$BUNDLE/model.bpk")" = "$(pin .bundles.final_a.model_sha256)" ] && [ "$(sha "$BUNDLE/config.json")" = "$(pin .bundles.final_a.config_sha256)" ] \
  || { status "final-A differs from its pin; not run"; exit 3; }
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
[ "$(left)" -gt 0 ] && timeout -s TERM -k 30 "$(left)" cargo test -j 6 --release --offline --features cuda -p dre-relations -p diffusion-relation-extractor --lib \
  -- slot_born::tests triplet_head::tests reverse:: extract::live_tests train::count_fit::tests --nocapture --test-threads 1 > "$OUT/tests.log" 2>&1 || rc=$?
status "tests exit $rc; $(left) s left"
brc=0
[ "$(left)" -gt 0 ] && timeout -s TERM -k 30 "$(left)" cargo build -j 6 --release --offline --features cuda --bin count_fit > "$OUT/build-count-fit.log" 2>&1 || brc=$?
status "count_fit build exit $brc; $(left) s left"
xrc=1
if [ "$brc" = 0 ] && [ "$(left)" -gt 0 ]; then
  xrc=0; timeout -s TERM -k 30 "$(left)" "$CARGO_TARGET_DIR/release/count_fit" reset --bundle "$BUNDLE" --out "$OUT/reset-bundle" --seed "$SEED" \
    > "$OUT/reset.json" 2> "$OUT/reset.err" || xrc=$?
fi
status "reset exit $xrc; $(left) s left"
"$(pin .bun)" "$TOOLS/experiments/tools/h112/summary.mjs" "$OUT" "$COMMIT" "$(pin .bundles.final_a.model_sha256)" "$rc" "$brc" "$xrc" \
  "$(( $(date +%s) - T0 ))" > "$OUT/summary.json"
status "summary written: pass $(jq .pass "$OUT/summary.json"); $(left) s left of $LIMIT"
jq -e .pass "$OUT/summary.json" > /dev/null
