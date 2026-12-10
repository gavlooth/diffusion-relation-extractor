#!/bin/bash
# H100 (dgx-christos): the validation of H096 final-A (step 8094, fitted v17 count network, H098's futility
# stop) on the 20-document report cohort, at one document per batch (--max-padded-tokens 1, as in the
# H098 diagnostics), 600 s per document through --deadlines (extraction), component profile on.
#   first3: the cohort's first three records (derived manifest, same source bytes and line hashes),
#           gold likelihood on; one wrapper limit of 2,700 s; a D9-complete report on those documents and
#           the gold step's cost (gold_measurement lines).
#   rest LIMIT HANG: records 4-20 (17 documents), gold likelihood on; rule.sh with LIMIT and HANG from
#           project.mjs over first3 (run only when the 20-document projection is at most 9,000 s).
#   count:  all 20 records, gold likelihood off (--gold-likelihood off): the stop and count measurement,
#           run only when the projection exceeds 9,000 s; rule.sh with the count settings.
# eval_modes --modes proposed, max slots 256, max calls 320, threads 1; the bundle is only read.
# Status lines go to OUT/status.txt: one per finished document (progress line), each gold_measurement
# line, and every 60 s the latest readout (document, call, answer facts).
# usage: bash experiments/tools/h100/run.sh first3|count OUT_DIR
#        bash experiments/tools/h100/run.sh rest OUT_DIR LIMIT_SECONDS HANG_SECONDS
set -euo pipefail
PART=$1 OUT=$2 LIMIT=${3:-} HANG=${4:-}
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
source "$(dirname "$0")/rule.sh"
BIN=$R5/h100/build/bin/eval_modes
BIN_SHA256=c5d9c1414cdca061d7b2dff9eeb92039bf5627e06726b1b05a987a6cf9d0db91
BUNDLE=$R5/h096/run/final-A
MODEL_SHA256=ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
COHORT_SHA256=018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
case "$PART" in first3|count) ;; rest) [ -n "$LIMIT" ] && [ -n "$HANG" ] || { echo "rest needs LIMIT and HANG" >&2; exit 2; };; *) echo "part must be first3, rest or count" >&2; exit 2;; esac
case "$OUT" in "$R5"/h100/*) ;; *) echo "OUT must be under $R5/h100" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$BUNDLE/model.bpk" | cut -d' ' -f1)" = "$MODEL_SHA256" ] || { status "final-A differs; not run"; exit 3; }
[ "$(sha256sum "$COHORT" | cut -d' ' -f1)" = "$COHORT_SHA256" ] || { status "cohort differs; not run"; exit 3; }
# Per-document deadline: the cohort's line hashes are the records' canonical hashes (checked against
# an earlier eval_modes run of the same cohort at registration); eval_modes refuses a missing one.
jq --argjson ms $((H100_DOCUMENT_DEADLINE * 1000)) '[.records[]|{key:.line_sha256,value:$ms}]|from_entries' "$COHORT" > "$OUT/deadlines.json"
case "$PART" in
  first3) DOCUMENTS=3 GOLD=on OUTER=2700 RECORDS='.records[0:3]';;
  rest) DOCUMENTS=17 GOLD=on OUTER=$(awk -v l="$LIMIT" 'BEGIN{printf "%d", l + 300}') RECORDS='.records[3:20]';;
  count) DOCUMENTS=20 GOLD=off LIMIT=$H100_COUNT_LIMIT HANG=$H100_COUNT_HANG OUTER=$((H100_COUNT_LIMIT + 300)) RECORDS='.records';;
esac
MANIFEST=$OUT/cohort-$PART.json
jq "$RECORDS as \$r | .records=\$r" "$COHORT" > "$MANIFEST"
[ "$(jq '.records|length' "$MANIFEST")" = "$DOCUMENTS" ] || { status "manifest has the wrong record count; not run"; exit 3; }
status "h100 part $PART start: bundle $BUNDLE optimizer_steps $(jq .optimizer_steps "$BUNDLE/manifest.json") model.bpk $MODEL_SHA256; documents $DOCUMENTS; gold likelihood $GOLD; manifest $(sha256sum "$MANIFEST" | cut -c1-16); limit ${LIMIT:-none} s; hang ${HANG:-none} s; wrapper $OUTER s"
ARGS=(--bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1
  --documents "$DOCUMENTS" --cohort "$MANIFEST" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256"
  --deadlines "$OUT/deadlines.json" --gold-likelihood "$GOLD" --modes proposed --threads 1)
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
cd "$SRC/rust"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
began=$(date +%s.%N)
set +e
timeout -s TERM -k 60 "$OUTER" "$BIN" "${ARGS[@]}" > "$OUT/eval.out" 2> "$OUT/eval.err" &
PID=$!
seen=0 gold_seen=0 first="" stopped="" last_document=0 tick=0 projected=""
since() { echo "$(date +%s.%N) - $began" | bc; }
while kill -0 "$PID" 2>/dev/null; do
  grep -E '^ProposedEntities [0-9]+/[0-9]+ documents' "$OUT/eval.err" > "$OUT/progress.tmp" 2>/dev/null
  total=$(wc -l < "$OUT/progress.tmp")
  while [ "$seen" -lt "$total" ]; do
    seen=$((seen + 1)); last_document=$(since)
    line=$(sed -n "${seen}p" "$OUT/progress.tmp")
    status "progress $line"
    [ "$seen" -eq 3 ] && third=$line third_at=$last_document
  done
  grep -E '^\{"kind":"gold_measurement"' "$OUT/eval.err" > "$OUT/gold.tmp" 2>/dev/null
  gold_total=$(wc -l < "$OUT/gold.tmp")
  while [ "$gold_seen" -lt "$gold_total" ]; do gold_seen=$((gold_seen + 1)); status "gold $(sed -n "${gold_seen}p" "$OUT/gold.tmp")"; done
  tick=$((tick + 1))
  if [ $((tick % 12)) -eq 0 ]; then
    status "readout $(grep -E '"kind":"extract_readout"' "$OUT/eval.err" | tail -1 | jq -c '{document,call,answer_facts}' 2>/dev/null)"
  fi
  if [ "$PART" != first3 ]; then
    quiet=$(echo "$(since) - $last_document" | bc)
    read -r action a b <<< "$(h100_rule "$(since)" "$quiet" "$LIMIT" "$HANG" "${third:-}" "${third_at:-}")"
    if [ "$action" = stop ]; then
      stopped=$a
      [ -n "$b" ] && jq -n --arg line "$third" --argjson at "$third_at" --argjson projection "$b" \
        '{third_progress_line:$line,seconds_since_start:$at,projected_seconds:$projection}' > "$OUT/projection.json"
      status "STOP ($a${b:+, projection ${b}s}): COST_TOO_HIGH"; kill -TERM "$PID"; break
    fi
    if [ "$action" = continue ] && [ -z "$projected" ]; then
      projected=$a
      jq -n --arg line "$third" --argjson at "$third_at" --argjson projection "$a" --argjson limit "$LIMIT" \
        '{third_progress_line:$line,seconds_since_start:$at,projected_seconds:$projection,limit_seconds:$limit}' > "$OUT/projection.json"
      status "projection ${a}s for this part after three documents; limit ${LIMIT}s"
    fi
  fi
  sleep 5
done
wait "$PID"; rc=$?
set -e
rm -f "$OUT/progress.tmp" "$OUT/gold.tmp"
[ "$PART" = first3 ] && [ "$rc" -eq 124 ] && stopped=wrapper_2700_s
jq -n --argjson exit "$rc" --argjson seconds "$(since)" --arg stopped "$stopped" --arg part "$PART" \
  '{part:$part,exit:$exit,seconds:$seconds,stopped:(if $stopped=="" then null else $stopped end)}' > "$OUT/run.json"
status "eval ended: $(jq -c . "$OUT/run.json")"
