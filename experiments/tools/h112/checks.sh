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
#   4. OUT/summary.json: every test outcome, the three H112_* lines, the reset report; pass = all of them.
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
cd "$SRC"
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
# Outcomes from libtest's "test NAME ... ok|FAILED|ignored" lines; the printed H112_* lines as JSON.
grep -aoE '^test [^ ]+ \.\.\. (ok|FAILED|ignored)' "$OUT/tests.log" | awk '{print $2" "$4}' \
  | jq -R -s 'split("\n") | map(select(length > 0) | split(" ") | {name: .[0], outcome: .[1]})' > "$OUT/outcomes.json"
line() { grep -aoE "^$1 .*" "$OUT/tests.log" | head -1 | cut -d' ' -f2- | jq -c . 2>/dev/null || echo null; }
reset=$(jq -c . "$OUT/reset.json" 2>/dev/null || echo null)
jq -n --arg commit "$COMMIT" --argjson tests_exit "$rc" --argjson build_exit "$brc" --argjson reset_exit "$xrc" \
  --slurpfile outcomes "$OUT/outcomes.json" --argjson baseline "$(line H112_BASELINE)" --argjson clock "$(line H112_CLOCK)" \
  --argjson tensor "$(line H112_TENSOR)" --argjson reset "$reset" --arg final_a "$(pin .bundles.final_a.model_sha256)" \
  --argjson seconds "$(( $(date +%s) - T0 ))" '
  ($outcomes[0]) as $o |
  {commit: $commit, seconds: $seconds, tests_exit: $tests_exit, count_fit_build_exit: $build_exit, reset_exit: $reset_exit,
   tests: ($o | length), failed: [$o[] | select(.outcome != "ok") | .name],
   required: (["slot_born::tests::level_conditioned_baseline_equals_the_reference",
     "slot_born::tests::clock_consistency_under_the_level_conditioned_baseline",
     "triplet_head::tests::level_conditioned_count_law_batched_f32_equals_f64_reference_cpu"]
     | map({name: ., ran: (. as $n | any($o[]; .name == $n and .outcome == "ok"))})),
   reverse_order_fixtures: [$o[] | select(.name | startswith("reverse::order_tests"))] | length,
   baseline: $baseline, clock: $clock, tensor: $tensor, reset: $reset,
   reset_is_not_final_a: ($reset != null and $reset.model_sha256 != $final_a), final_a_model_sha256: $final_a}
  | .pass = (.tests_exit == 0 and .reset_exit == 0 and .tests > 0 and (.failed | length) == 0 and all(.required[]; .ran)
      and .reverse_order_fixtures > 0 and .baseline != null and .clock != null and .tensor != null
      and .reset.kind == "reset_complete" and .reset_is_not_final_a)' > "$OUT/summary.json"
status "summary written: pass $(jq .pass "$OUT/summary.json"); $(left) s left of $LIMIT"
jq -e .pass "$OUT/summary.json" > /dev/null
