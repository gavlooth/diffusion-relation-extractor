#!/bin/bash
# H089 tier 1 (dedicated offline test, CPU only): copy the committed tracked files to
# dgx-christos:slot-born-opbench/h089/build/src, build and run the trainer's CPU tests there
# (cargo test --release --offline --features cuda --lib source_training::triplet::tests::, timeout 2,400 s;
# production_triplet_tests.rs is compiled as train::production_loop::source_training::triplet::tests, so its file name
# matches no test), and print the decision JSON on stdout. SURVIVES only when own_state_coverage_matches_forward_branch_cpu
# ran and passed and no test of the module failed.
# usage: bash experiments/tools/h089/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/h089/build
HOST=dgx-christos
COMMIT=$(git -C "$REPO" rev-parse HEAD)
[ -z "$(git -C "$REPO" status --porcelain -- src crates Cargo.toml Cargo.lock)" ] || { echo "uncommitted source changes" >&2; exit 2; }
TRACKED=$(mktemp)
git -C "$REPO" ls-files > "$TRACKED"
timeout 120 ssh -o ConnectTimeout=30 "$HOST" "mkdir -p $B/src"
timeout 600 rsync -a -e 'ssh -o ConnectTimeout=30' --files-from="$TRACKED" "$REPO/" "$HOST:$B/src/" >&2
rm -f "$TRACKED"
LOG=$(mktemp)
timeout 2500 ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 "$HOST" "export PATH=/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:\$PATH \
  LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-} CARGO_TARGET_DIR=$B/target; \
  cd $B/src && timeout 2400 cargo test --release --offline --features cuda --lib source_training::triplet::tests:: 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$B/tier1-tests.log" >&2 || true
bun -e '
const [entry, commit, path] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)$/gm)].map(m => ({ name: m[1], result: m[2] }));
const exit = Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1);
const coverage = tests.find(t => t.name.endsWith("own_state_coverage_matches_forward_branch_cpu"));
const failed = tests.filter(t => t.result === "FAILED").map(t => t.name);
const passed = exit === 0 && coverage?.result === "ok" && failed.length === 0;
console.log(JSON.stringify({ entry, test_index: 0, tier: 1, verdict: passed ? "SURVIVES" : "KILLED", source_commit: commit, cargo_exit: exit,
  passed: tests.filter(t => t.result === "ok").length, failed, ignored: tests.filter(t => t.result === "ignored").length, tests,
  log_tail: text.split("\n").slice(-25).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG"
rm -f "$LOG"
