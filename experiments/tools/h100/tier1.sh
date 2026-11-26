#!/bin/bash
# H100 tier 1 (dedicated offline test, CPU only): copy the committed tracked files to
# dgx-christos:slot-born-opbench/h100/build/src, build and run there the gold-likelihood switch test
# (gold_likelihood_off_changes_only_the_gold_block_cpu), H098's extraction tests
# (batched_documents_equal_each_document_alone_cpu, futility_stop_is_reported_apart_from_the_count_law_stop_cpu,
# extraction_count_context_follows_the_trainer_rule_cpu) and the evaluation report tests
# (eval::diffusion, eval::loss_stages, eval::modes; timeout 2,400 s), and print the decision JSON on stdout.
# SURVIVES only when every required test ran and passed and no other selected test failed.
# usage: bash experiments/tools/h100/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/h100/build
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
  cd $B/src && timeout 2400 cargo test --release --offline --features cuda --lib -- gold_likelihood_off_changes_only_the_gold_block_cpu \
    batched_documents_equal_each_document_alone_cpu futility_stop_is_reported_apart_from_the_count_law_stop_cpu \
    extraction_count_context_follows_the_trainer_rule_cpu eval::diffusion::tests:: eval::loss_stages::tests:: eval::modes::tests:: \
    --show-output 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$B/tier1-tests.log" >&2 || true
bun -e '
const [entry, commit, path] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)/gm)].map(m => ({ name: m[1], result: m[2] }));
const exit = Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1);
const required = ["gold_likelihood_off_changes_only_the_gold_block_cpu", "batched_documents_equal_each_document_alone_cpu",
  "futility_stop_is_reported_apart_from_the_count_law_stop_cpu", "extraction_count_context_follows_the_trainer_rule_cpu"];
const missing = required.filter(name => !tests.some(t => t.name.endsWith("::" + name) && t.result === "ok"));
const failed = tests.filter(t => t.result === "FAILED").map(t => t.name);
const passed = exit === 0 && missing.length === 0 && failed.length === 0;
console.log(JSON.stringify({ entry, test_index: 0, tier: 1, verdict: passed ? "SURVIVES" : "KILLED", source_commit: commit, cargo_exit: exit,
  passed: tests.filter(t => t.result === "ok").length, failed, missing_required: missing, ignored: tests.filter(t => t.result === "ignored").length,
  tests, log_tail: text.split("\n").slice(-25).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG"
rm -f "$LOG"
