#!/bin/bash
# H105 tier 1 (dedicated offline test, CPU only): the batched gold step of 188d53a4 against the one query
# at a time reference. Copy the committed tracked files to dgx-christos:slot-born-opbench/gold/build/src,
# run gold_measurement_equals_one_query_at_a_time_cpu there holding runner.lock (machine-sharing rule: a
# multi-core CPU test holds runner.lock; builds use -j 6; timeout 2,400 s), and compare the recorded
# GPU runs of the first three cohort documents (H100 tier 2, h100/first3, eval_modes c5d9c141; and
# gold/first3c, eval_modes 58d27842 built at 188d53a4) on their first-call gold numbers (per document the
# fixed-target and re-matched log-probability sums; pooled first-call fixed-target and re-matched gold
# log-probability). Print the decision JSON on stdout: SURVIVES when the test passed with its largest gap
# at most 1e-5 and every first-call GPU number agrees within 1e-5 relative (above one).
# usage: bash experiments/tools/h105/tier1.sh ENTRY
set -euo pipefail
ENTRY=$1
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
B=$R5/gold/build
HOST=dgx-christos
COMMIT=$(git -C "$REPO" rev-parse HEAD)
[ -z "$(git -C "$REPO" status --porcelain -- src crates Cargo.toml Cargo.lock)" ] || { echo "uncommitted source changes" >&2; exit 2; }
TRACKED=$(mktemp)
git -C "$REPO" ls-files > "$TRACKED"
timeout 600 rsync -rlp --checksum -e 'ssh -o ConnectTimeout=30' --files-from="$TRACKED" "$REPO/" "$HOST:$B/src/" >&2
rm -f "$TRACKED"
LOG=$(mktemp) WORK=$(mktemp -d)
timeout 2500 ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 "$HOST" "export PATH=/home/christos/.cargo/bin:/usr/local/cuda-13.0/bin:\$PATH \
  LD_LIBRARY_PATH=/usr/local/lib:/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-} CARGO_TARGET_DIR=$B/target; \
  exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9; echo \"runner.lock held from \$(date -Is)\"; \
  cd $B/src && timeout 2400 cargo test -j 6 --release --offline --features cuda --lib -- gold_measurement_equals_one_query_at_a_time_cpu \
    --nocapture 2>&1; echo \"cargo exit \$?\"" > "$LOG" || true
timeout 120 rsync -a -e 'ssh -o ConnectTimeout=30' "$LOG" "$HOST:$R5/gold/h105-tier1-tests.log" >&2 || true
timeout 300 scp -q "$HOST:$R5/h100/first3/report.json" "$WORK/h100.json"
timeout 300 scp -q "$HOST:$R5/gold/first3c/report.json" "$WORK/gold.json"
bun -e '
const [entry, commit, path, h100Path, goldPath] = process.argv.slice(1);
const text = await Bun.file(path).text();
const tests = [...text.matchAll(/^test (\S+) \.\.\. (?:\{[^\n]*\} *)?(ok|FAILED|ignored)?/gm)].map(m => ({ name: m[1], result: m[2] ?? null }));
const exit = Number(/cargo exit (\d+)/.exec(text)?.[1] ?? -1);
const line = /\{[^\n]*"kind":"gold_equality"[^\n]*\}/.exec(text)?.[0];
const equality = line ? JSON.parse(line) : null;
const passed = exit === 0 && /test result: ok\. 1 passed/.test(text);
const sha = async p => new Bun.CryptoHasher("sha256").update(await Bun.file(p).arrayBuffer()).digest("hex");
const [h100, gold] = [await Bun.file(h100Path).json(), await Bun.file(goldPath).json()];
const gap = (x, y) => Math.abs(x - y) / Math.max(Math.abs(x), Math.abs(y), 1);
const rows = [];
for (const [a, b] of h100.modes.proposed_entities.documents.map((d, i) => [d, gold.modes.proposed_entities.documents[i]])) {
  for (const key of ["labelled_log_p_sum", "rematched_log_p_sum"]) {
    const [x, y] = [a.diffusion.steps[0][key], b.diffusion.steps[0][key]];
    rows.push({ document: a.id, same_document: a.id === b.id, number: `first call ${key}`, h100: x, batched: y, relative_gap: gap(x, y) });
  }
}
for (const key of ["fixed_target_gold_log_p", "rematched_gold_log_p"]) {
  const [x, y] = [h100.modes.proposed_entities.overall.diffusion.paired_first_last.first[key], gold.modes.proposed_entities.overall.diffusion.paired_first_last.first[key]];
  rows.push({ document: "pooled", same_document: true, number: `first call ${key}`, h100: x, batched: y, relative_gap: gap(x, y) });
}
const gpuGap = Math.max(...rows.map(r => r.relative_gap));
const gpuOk = rows.length === 8 && rows.every(r => r.same_document) && gpuGap <= 1e-5;
const cpuOk = passed && equality != null && equality.largest_gap <= 1e-5;
console.log(JSON.stringify({ id: JSON.parse(await Bun.file(entry).text()).id, entry, test_index: 0, tier: 1, verdict: cpuOk && gpuOk ? "SURVIVES" : "KILLED",
  source_commit: commit, cpu_test: { name: "gold_measurement_equals_one_query_at_a_time_cpu", passed, cargo_exit: exit, equality, tests },
  gpu_first_call_agreement: { h100_report: { path: "dgx-christos:slot-born-opbench/h100/first3/report.json", sha256: await sha(h100Path), evaluator_sha256: h100.evaluator_sha256 },
    batched_report: { path: "dgx-christos:slot-born-opbench/gold/first3c/report.json", sha256: await sha(goldPath), evaluator_sha256: gold.evaluator_sha256 },
    largest_relative_gap: gpuGap, rows },
  log_tail: text.split("\n").slice(-12).join("\n") }));
' "$ENTRY" "$COMMIT" "$LOG" "$WORK/h100.json" "$WORK/gold.json"
rm -rf "$LOG" "$WORK"
