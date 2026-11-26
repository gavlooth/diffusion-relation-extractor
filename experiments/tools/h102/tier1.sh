#!/bin/bash
# H102 tier 1 (dedicated offline test, CPU only): copy the committed tracked files to
# dgx-christos:slot-born-opbench/h102/build/src, build and run there the per-slot exclusion tests
# (dre-relations: per_slot_exclusion_holds_at_its_slot_only_and_matches_enumeration, the cost line
# per_slot_exclusion_cost_on_a_toy_chain_cpu, and every chain_partial / chain_queries /
# chain_likelihood / chain_oracle test), the trainer's content-target test
# (repeat_of_a_placed_fact_is_excluded_on_partial_records_only_cpu) with the trainer's CPU tests,
# and batched extraction equality (timeout 2,400 s); print the decision JSON on stdout. SURVIVES
# only when every required test ran and passed and no other selected test failed.
# usage: bash experiments/tools/h102/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/h102/build
HOST=dgx-christos
COMMIT=$(git -C "$REPO" rev-parse HEAD)
[ -z "$(git -C "$REPO" status --porcelain -- src crates Cargo.toml Cargo.lock)" ] || { echo "uncommitted source changes" >&2; exit 2; }
TRACKED=$(mktemp)
git -C "$REPO" ls-files > "$TRACKED"
timeout 120 ssh -o ConnectTimeout=30 "$HOST" "mkdir -p $B/src"
# Content-checked copy without source times: a changed file gets the copy time, so cargo rebuilds it
# even when its commit time is older than the last build in $B/target.
timeout 600 rsync -rlp --checksum -e 'ssh -o ConnectTimeout=30' --files-from="$TRACKED" "$REPO/" "$HOST:$B/src/" >&2
rm -f "$TRACKED"
LOG=$(mktemp)
timeout 2500 ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 "$HOST" "export PATH=/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:\$PATH \
  LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-} CARGO_TARGET_DIR=$B/target; \
  cd $B/src && timeout 900 cargo test --release --offline -p dre-relations --lib -- chain_partial chain_queries chain_likelihood chain_oracle \
    --show-output 2>&1; echo \"relations exit \$?\"; \
  timeout 2400 cargo test --release --offline --features cuda --lib -- source_training::triplet::tests:: batched_documents_equal_each_document_alone_cpu \
    --show-output 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$B/tier1-tests.log" >&2 || true
bun -e '
const [entry, commit, path] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)/gm)].map(m => ({ name: m[1], result: m[2] }));
const exit = Math.max(Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1), Number(/relations exit (\d+)/.exec(text)?.[1] ?? -1));
const required = ["per_slot_exclusion_holds_at_its_slot_only_and_matches_enumeration", "per_slot_exclusion_cost_on_a_toy_chain_cpu",
  "checked_negative_unions_and_fixed_slots_match_enumeration", "generic_checked_negative_marginals_and_samples_match_enumeration",
  "negative_mass_near_one_keeps_nonnegative_finite_flows", "repeat_of_a_placed_fact_is_excluded_on_partial_records_only_cpu",
  "batched_objective_equals_each_document_alone_cpu", "batched_documents_equal_each_document_alone_cpu"];
const missing = required.filter(name => !tests.some(t => t.name.endsWith("::" + name) && t.result === "ok"));
const failed = tests.filter(t => t.result === "FAILED").map(t => t.name);
const passed = exit === 0 && missing.length === 0 && failed.length === 0;
const cost = /\{[^\n]*"kind":"repeat_exclusion_cost"[^\n]*\}/.exec(text)?.[0] ?? null;
console.log(JSON.stringify({ entry, test_index: 0, tier: 1, verdict: passed ? "SURVIVES" : "KILLED", source_commit: commit, cargo_exit: exit,
  passed: tests.filter(t => t.result === "ok").length, failed, missing_required: missing, ignored: tests.filter(t => t.result === "ignored").length,
  tests, repeat_exclusion_cost: cost ? JSON.parse(cost) : null, log_tail: text.split("\n").slice(-25).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG"
rm -f "$LOG"
