#!/bin/bash
# H095 tier 1 (dedicated offline test, CPU only): copy the committed tracked files to
# dgx-christos:slot-born-opbench/h095/build/src, build and run there the trainer's CPU tests, the
# count fit's, and the H095 extraction, feature-cost and conversion tests (cargo test --release --offline
# --features cuda --lib, timeout 2,400 s), and print the decision JSON on stdout. SURVIVES only when every
# required test ran and passed and no other selected test failed:
#   (a) count_reader_reproduces_the_trainer_law_and_target_cpu (the trainer's states carry the shared
#       function's scalars, change from the previous state, the law recomputed from written inputs is the
#       trainer's count NLL with a nonzero output layer; a capped rollout stops at its cap)
#       extraction_count_context_follows_the_trainer_rule_cpu (extraction's call, level and previous)
#       count_fit_state_measures_round_trip_in_state_lines_cpu, count_fit_law_from_written_inputs_equals_the_read_law_cpu
#   (b) count_network_at_zero_output_is_the_prior_cpu
#   (c) count_fit_recovers_a_planted_law_of_a_state_scalar_and_ignores_a_noise_scalar_cpu
#   (d) count_fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu
#   (e) count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu
#   (f) v15_bundle_converts_to_the_count_inputs_form_and_resumes
#   (g) count_fit_reads_microbatch_by_microbatch_within_call_caps_cpu, count_fit_part_prefixes_and_rollout_calls_cpu
#   (h) count_state_features_cost_at_256_slots_cpu (prints the feature cost per state)
# usage: bash experiments/tools/h095/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/h095/build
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
  cd $B/src && timeout 2400 cargo test --release --offline --features cuda --lib -- source_training::triplet::tests:: count_fit::tests:: \
    extraction_count_context_follows_the_trainer_rule_cpu count_state_features_cost_at_256_slots_cpu v15_bundle_converts_to_the_count_inputs_form_and_resumes \
    --show-output 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$B/tier1-tests.log" >&2 || true
bun -e '
const [entry, commit, path] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (ok|FAILED|ignored)/gm)].map(m => ({ name: m[1], result: m[2] }));
const exit = Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1);
const required = ["count_reader_reproduces_the_trainer_law_and_target_cpu", "extraction_count_context_follows_the_trainer_rule_cpu",
  "count_fit_state_measures_round_trip_in_state_lines_cpu", "count_fit_law_from_written_inputs_equals_the_read_law_cpu",
  "count_network_at_zero_output_is_the_prior_cpu", "count_fit_recovers_a_planted_law_of_a_state_scalar_and_ignores_a_noise_scalar_cpu",
  "count_fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu", "count_fit_layers_round_trip_into_a_bundle_copy_that_resumes_cpu",
  "v15_bundle_converts_to_the_count_inputs_form_and_resumes", "count_fit_reads_microbatch_by_microbatch_within_call_caps_cpu",
  "count_fit_part_prefixes_and_rollout_calls_cpu", "count_state_features_cost_at_256_slots_cpu"];
const missing = required.filter(name => !tests.some(t => t.name.endsWith("::" + name) && t.result === "ok"));
const failed = tests.filter(t => t.result === "FAILED").map(t => t.name);
const passed = exit === 0 && missing.length === 0 && failed.length === 0;
const planted = /\{[^\n]*"kind":"planted_law"[^\n]*\}/.exec(text)?.[0] ?? null;
const cost = /\{[^\n]*"kind":"count_feature_cost"[^\n]*\}/.exec(text)?.[0] ?? null;
console.log(JSON.stringify({ entry, test_index: 0, tier: 1, verdict: passed ? "SURVIVES" : "KILLED", source_commit: commit, cargo_exit: exit,
  passed: tests.filter(t => t.result === "ok").length, failed, missing_required: missing, ignored: tests.filter(t => t.result === "ignored").length,
  tests, planted_law: planted ? JSON.parse(planted) : null, feature_cost: cost ? JSON.parse(cost) : null, log_tail: text.split("\n").slice(-25).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG"
rm -f "$LOG"
