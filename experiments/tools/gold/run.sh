#!/bin/bash
# The gold step after its batched slot queries (dgx-christos): H100's tier 2 (experiments/tools/h100/run.sh
# first3) with another eval_modes. H096 final-A, the first three records of the 20-document report cohort,
# one document per batch (--max-padded-tokens 1), 600 s per document through --deadlines, gold likelihood on,
# component profile on, one wrapper limit of 2,700 s; the same arguments, bundle, cohort and inventory checks.
# usage: bash experiments/tools/gold/run.sh OUT_DIR BIN BIN_SHA256   (run from the source directory)
# Status lines go to OUT/status.txt: one per finished document (progress line) and each gold_measurement line.
set -euo pipefail
OUT=$1 BIN=$2 BIN_SHA256=$3
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
source "$SRC/experiments/tools/h100/rule.sh"
BUNDLE=$R5/h096/run/final-A
MODEL_SHA256=ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
COHORT_SHA256=018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
case "$OUT" in "$R5"/gold/*) ;; *) echo "OUT must be under $R5/gold" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$BUNDLE/model.bpk" | cut -d' ' -f1)" = "$MODEL_SHA256" ] || { status "final-A differs; not run"; exit 3; }
[ "$(sha256sum "$COHORT" | cut -d' ' -f1)" = "$COHORT_SHA256" ] || { status "cohort differs; not run"; exit 3; }
jq --argjson ms $((H100_DOCUMENT_DEADLINE * 1000)) '[.records[]|{key:.line_sha256,value:$ms}]|from_entries' "$COHORT" > "$OUT/deadlines.json"
MANIFEST=$OUT/cohort-first3.json
jq '.records[0:3] as $r | .records=$r' "$COHORT" > "$MANIFEST"
[ "$(jq '.records|length' "$MANIFEST")" = 3 ] || { status "manifest has the wrong record count; not run"; exit 3; }
status "gold first3 start: bin $BIN $BIN_SHA256; bundle $BUNDLE model.bpk $MODEL_SHA256; manifest $(sha256sum "$MANIFEST" | cut -c1-16)"
ARGS=(--bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1
  --documents 3 --cohort "$MANIFEST" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256"
  --deadlines "$OUT/deadlines.json" --gold-likelihood on --modes proposed --threads 1)
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
cd "$SRC/rust"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
began=$(date +%s.%N)
set +e
timeout -s TERM -k 60 2700 "$BIN" "${ARGS[@]}" > "$OUT/eval.out" 2> "$OUT/eval.err" &
PID=$!
seen=0 gold_seen=0
while kill -0 "$PID" 2>/dev/null; do
  total=$(grep -cE '^ProposedEntities [0-9]+/[0-9]+ documents' "$OUT/eval.err" 2>/dev/null)
  while [ "$seen" -lt "$total" ]; do seen=$((seen + 1)); status "progress $(grep -E '^ProposedEntities [0-9]+/[0-9]+ documents' "$OUT/eval.err" | sed -n "${seen}p")"; done
  # serde_json sorts keys, so "kind" is not the first key of a gold_measurement line.
  gold_total=$(grep -c '"kind":"gold_measurement"' "$OUT/eval.err" 2>/dev/null)
  while [ "$gold_seen" -lt "$gold_total" ]; do gold_seen=$((gold_seen + 1)); status "gold $(grep '"kind":"gold_measurement"' "$OUT/eval.err" | sed -n "${gold_seen}p")"; done
  sleep 5
done
wait "$PID"; rc=$?
set -e
jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N) - $began" | bc)" '{part:"first3",exit:$exit,seconds:$seconds}' > "$OUT/run.json"
status "eval ended: $(jq -c . "$OUT/run.json")"
