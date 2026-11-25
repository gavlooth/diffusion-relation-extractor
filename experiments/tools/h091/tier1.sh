#!/bin/bash
# H091 tier 1 (dedicated offline test, CPU only): copy the committed tracked files to
# dgx-christos:slot-born-opbench/h091/build/src, build and run there the trainer's CPU tests and the
# count fit's (cargo test --release --offline --features cuda --lib -- source_training::triplet::tests::
# count_fit::tests::, timeout 2,400 s), and print the decision JSON on stdout. SURVIVES only when the
# four H091 tests ran and passed and no other test of those modules failed:
#   (a) count_reader_reproduces_the_trainer_law_and_target_cpu
#   (b) count_fit_recovers_a_planted_count_law_cpu
#   (c) count_fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu
#   (d) count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu
# usage: bash experiments/tools/h091/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/h091/build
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
  cd $B/src && timeout 2400 cargo test --release --offline --features cuda --lib -- source_training::triplet::tests:: count_fit::tests:: 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$B/tier1-tests.log" >&2 || true
bun -e '
const [entry, commit, path] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)/gm)].map(m => ({ name: m[1], result: m[2] }));
const exit = Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1);
const required = ["count_reader_reproduces_the_trainer_law_and_target_cpu", "count_fit_recovers_a_planted_count_law_cpu",
  "count_fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu", "count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu"];
const missing = required.filter(name => !tests.some(t => t.name.endsWith("::" + name) && t.result === "ok"));
const failed = tests.filter(t => t.result === "FAILED").map(t => t.name);
const passed = exit === 0 && missing.length === 0 && failed.length === 0;
const planted = /\{"fitted_nll":[^\n]*\}|\{[^\n]*"kind":"planted_law"[^\n]*\}/.exec(text)?.[0] ?? null;
console.log(JSON.stringify({ entry, test_index: 0, tier: 1, verdict: passed ? "SURVIVES" : "KILLED", source_commit: commit, cargo_exit: exit,
  passed: tests.filter(t => t.result === "ok").length, failed, missing_required: missing, ignored: tests.filter(t => t.result === "ignored").length,
  tests, planted_law: planted ? JSON.parse(planted) : null, log_tail: text.split("\n").slice(-25).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG"
rm -f "$LOG"
