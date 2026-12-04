#!/usr/bin/env bash
# Replay of the hardest training batches (scan_hardest.sh's OUT/batch-*.json): per batch, one
# worst_updates.sh launch (at most 20 minutes) trains one update from SOURCE under this package's
# prod_train and RUN_DIR's options, with DRE_REPLAY_BATCH set to the batch file, so the update trains
# on exactly those documents. Per batch: documents, seconds, loss, peak committed memory, split or
# not, documents dropped by memory recovery, exit; written to OUT/summary.jsonl. A split, a dropped
# document or a missing update is a failed batch. Run it once with this package (H130) and once with
# the current build's package and RUN_DIR, on the same SCAN.
# LABEL names the build and change measured. Never touches a run directory.
set -uo pipefail
X=/home/christos/dre-scratch/experiments
HERE=$(cd "$(dirname "$0")" && pwd)
LABEL=${LABEL:?the build and change measured}
SCAN=${SCAN:-$X/work/h130-hardest}
SOURCE=${SOURCE:-$X/slot-born-run-3/start-10458}
RUN_DIR=${RUN_DIR:-$X/slot-born-run-3}
OUT=${OUT:-$X/work/h130-hardest-$(date -u +%Y%m%dT%H%M%SZ)-$LABEL}
mkdir -p "$OUT"
for file in "$SCAN"/batch-*.json; do
  batch=$(basename "$file" .json); batch=${batch#batch-}
  dir=$OUT/$batch
  DRE_REPLAY_BATCH=$file OUT=$dir RUN_DIR=$RUN_DIR SOURCE=$SOURCE UPDATES=1 bash "$HERE/worst_updates.sh" > "$OUT/$batch.log" 2>&1
  rc=$?
  mine=$(jq -c 'select(.loss != null)' "$dir/train/metrics.jsonl" 2>/dev/null | tail -1)
  replayed=$(jq -r 'select(.kind == "start") | .replay_batch // empty' "$dir/train/metrics.jsonl" 2>/dev/null | tail -1)
  dropped=$(grep -c '"kind":"oom_document_skip"' "$dir/train.log" 2>/dev/null); dropped=${dropped:-0}
  jq -cn --arg label "$LABEL" --arg batch "$batch" --argjson exit "$rc" --argjson mine "${mine:-null}" --arg replayed "$replayed" \
    --argjson planned "$(jq '.documents | length' "$file")" --argjson split "$(jq .split "$dir/result.json" 2>/dev/null || echo null)" \
    --argjson dropped "$dropped" \
    '{label: $label, batch: $batch, exit: $exit, replayed: ($replayed != ""), planned_documents: $planned, documents: $mine.logical_documents,
      seconds: $mine.seconds, loss: $mine.loss, peak_committed_gb: (($mine.cuda_memory.peak_committed_bytes // 0) / 1e9), split: $split,
      dropped_documents: $dropped, completed: ($mine != null and $split == false and $dropped == 0 and $replayed != "")}' | tee -a "$OUT/summary.jsonl"
done
jq -s '{label: .[0].label, batches: length, completed: (map(select(.completed)) | length), seconds_mean: (map(.seconds // empty) | if length > 0 then add / length else null end),
  worst_peak_committed_gb: (map(.peak_committed_gb) | max)}' "$OUT/summary.jsonl" | tee "$OUT/mean.json"
