#!/bin/bash
# H110 tests[0] on dgx-christos: the reverse-order fixtures (rust/src/reverse_order_tests.rs) on the change commit and,
# copied onto the implementation parent with DRE_REVERSE_ARM=parent, on the parent; then compare-fixtures.mjs over
# both arms' fixture lines. CPU only, under runner.lock at -j 6; release test builds with the cuda feature so the
# dependencies are the ones tests[1]'s eval_modes builds reuse. One wall limit from the moment the lock is held.
# The treatment run also runs the existing reverse tests and the live CPU extraction tests (the registered check
# that existing tests pass unchanged).
# usage: bash fixtures.sh ENV SRC TREATMENT PARENT OUT   (ENV: PATH and CARGO_TARGET_DIR; SRC: a clean git checkout
#   holding both commits, not the checkout this script runs from, since SRC changes commits; OUT fresh)
set -euo pipefail
ENV_FILE=$(realpath "$1") SRC=$(realpath "$2") T=$3 P=$4 OUT=$(realpath -m "$5")
# 1200 s: the owner's rule that a test is readable within 20 minutes, build included.
LIMIT=1200
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
source "$ENV_FILE"
cd "$SRC/rust"
[ -z "$(git status --porcelain)" ] || { status "$SRC is not clean; not run"; exit 3; }
git rev-parse --verify -q "$T^{commit}" > /dev/null && git rev-parse --verify -q "$P^{commit}" > /dev/null
[ "$(git rev-parse "$T^")" = "$(git rev-parse "$P")" ] || { status "$P is not the parent of $T; not run"; exit 3; }
status "waiting for runner.lock as pid $$; treatment $T parent $P"
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
T0=$(date +%s)
status "runner.lock held; wall limit $LIMIT s from now"
left() { echo $((LIMIT - ($(date +%s) - T0))); }
run() { # NAME FILTERS...
  local name=$1; shift
  local rc=0
  [ "$(left)" -gt 0 ] || { status "$name not started: no time left"; return 1; }
  timeout -s TERM -k 30 "$(left)" cargo test -j 6 --release --offline --features cuda --lib -- "$@" --nocapture --test-threads 1 \
    > "$OUT/$name.log" 2>&1 || rc=$?
  status "$name exit $rc"
  return $rc
}
git checkout -q --detach "$T"
trc=0; run treatment reverse:: extract::live_tests::live_extraction || trc=$?
git checkout -q --detach "$P"
git show "$T:rust/src/reverse_order_tests.rs" > src/reverse_order_tests.rs
printf '\n#[cfg(test)]\n#[path="reverse_order_tests.rs"]\nmod order_tests;\n' >> src/reverse.rs
export DRE_REVERSE_ARM=parent
prc=0; run parent reverse::order_tests || prc=$?
unset DRE_REVERSE_ARM
git checkout -q -- src/reverse.rs && rm src/reverse_order_tests.rs
git checkout -q --detach "$T"
status "build and runs done; $(left) s left"
crc=0; /home/christos/.bun/bin/bun "$(dirname "$(realpath "$0")")/compare-fixtures.mjs" "$OUT/treatment.log" "$OUT/parent.log" > "$OUT/compare.json" || crc=$?
status "compare exit $crc; $(left) s left of $LIMIT"
[ "$trc" = 0 ] && [ "$prc" = 0 ] && [ "$crc" = 0 ]
