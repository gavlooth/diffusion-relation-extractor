#!/bin/bash
# H105 tier 2 (dgx-christos): all 20 documents of the report cohort with the gold likelihood on, H100's checkpoint
# and settings (H096 final-A, --max-padded-tokens 1, 600 s extraction deadline per document, component
# profile on, max slots 256, max calls 320, proposed mode, threads 1), with eval_modes 58d27842 built at
# 188d53a4 (the batched gold step), in chunks of five documents, one eval_modes process per chunk, so each
# chunk writes its own report and a stop loses at most one chunk.
# Chunks: records 1-5, 6-10, 11-15, 16-20.
# Cost: projection 818 s (entry H105 tier 2, cost_basis); limit 1.5 x = 1,227 s over all chunks (a chunk is stopped
# when the run passes it, and no chunk starts past it); after the first chunk (five documents) the run stops
# when 4 x its seconds exceeds the limit; per-document hang 600 s (a chunk is stopped when none of its
# documents finishes for 600 s). A failed chunk (stopped, killed, or exit not 0) is recorded and the next
# chunk runs; two failed chunks in a row end the run. Both locks are held for the whole run.
# Status lines go to OUT/status.txt: chunk start and end, one per finished document, each gold_measurement.
# Records: OUT/provenance.json (command, eval_modes, model.bpk, cohort and inventory sha256, source commit from
# DRE_SOURCE_COMMIT, the commit whose tracked files were copied here), OUT/locks.json (lock holder and time) and
# OUT/budget-line.json (the run's GPU minutes, from holding both locks to the end; report.mjs appends it to budget.jsonl).
# usage: DRE_SOURCE_COMMIT=SHA bash experiments/tools/h105/chunks.sh OUT_DIR   (fresh, under slot-born-opbench/gold)
set -euo pipefail
OUT=$1
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
BIN=$R5/gold/build/bin/eval_modes
BIN_SHA256=58d27842b2cf7af189839ca589adfb54489d8db2cbb690b445fad40955590a90
BUNDLE=$R5/h096/run/final-A
MODEL_SHA256=ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
COHORT_SHA256=018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
PROJECTION=818 LIMIT=1227 HANG=600 DEADLINE=600
CHUNKS=("0 5" "5 10" "10 15" "15 20")
case "$OUT" in "$R5"/gold/*) ;; *) echo "OUT must be under $R5/gold" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$BUNDLE/model.bpk" | cut -d' ' -f1)" = "$MODEL_SHA256" ] || { status "final-A differs; not run"; exit 3; }
[ "$(sha256sum "$COHORT" | cut -d' ' -f1)" = "$COHORT_SHA256" ] || { status "cohort differs; not run"; exit 3; }
jq --argjson ms $((DEADLINE * 1000)) '[.records[]|{key:.line_sha256,value:$ms}]|from_entries' "$COHORT" > "$OUT/deadlines.json"
jq -n --arg command "bash experiments/tools/h105/chunks.sh $*" --arg cwd "$SRC/rust" --arg eval_modes "$BIN" --arg eval_modes_sha256 "$(sha256sum "$BIN" | cut -d' ' -f1)" \
  --arg bundle "$BUNDLE" --arg model_sha256 "$(sha256sum "$BUNDLE/model.bpk" | cut -d' ' -f1)" --arg cohort "$COHORT" --arg cohort_sha256 "$(sha256sum "$COHORT" | cut -d' ' -f1)" \
  --arg inventory "$INVENTORY" --arg inventory_sha256 "$(sha256sum "$INVENTORY" | cut -d' ' -f1)" --arg source_commit "${DRE_SOURCE_COMMIT:-unknown}" \
  --arg flags "--max-slots 256 --max-calls 320 --max-padded-tokens 1 --gold-likelihood on --modes proposed --threads 1 --deadlines (600 s each)" \
  '{command:$command,cwd:$cwd,eval_modes:$eval_modes,eval_modes_sha256:$eval_modes_sha256,bundle:$bundle,model_sha256:$model_sha256,cohort:$cohort,cohort_sha256:$cohort_sha256,inventory:$inventory,inventory_sha256:$inventory_sha256,source_commit:$source_commit,flags:$flags}' > "$OUT/provenance.json"
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
status "waiting for both locks (runner.lock, /tmp/dre-gpu.lock) as pid $$ $(whoami)@$(hostname)"
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
status "both locks held by pid $$ $(whoami)@$(hostname) until this run ends"
jq -n --arg at "$(date -Is)" --argjson pid $$ --arg holder "$(whoami)@$(hostname)" \
  '{locks:["/home/christos/dre-scratch/experiments/runner.lock","/tmp/dre-gpu.lock"],acquired_at:$at,pid:$pid,holder:$holder}' > "$OUT/locks.json"
cd "$SRC/rust"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
began=$(date +%s.%N)
since() { echo "$(date +%s.%N) - $began" | bc; }
over() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a > b)}'; }
status "h105 start: command $0 $*; eval_modes $BIN_SHA256; bundle $BUNDLE optimizer_steps $(jq .optimizer_steps "$BUNDLE/manifest.json") model.bpk $MODEL_SHA256; 20 documents in ${#CHUNKS[@]} chunks; projection ${PROJECTION}s; limit ${LIMIT}s; hang ${HANG}s"
failed_in_row=0 index=0
for chunk in "${CHUNKS[@]}"; do
  index=$((index + 1)); read -r from to <<< "$chunk"; dir=$OUT/chunk-$index; mkdir -p "$dir"
  if over "$(since)" "$LIMIT"; then status "chunk $index not started: run past ${LIMIT}s"; echo '{"stopped":"limit_before_start"}' > "$dir/run.json"; break; fi
  jq --argjson from "$from" --argjson to "$to" '.records=.records[$from:$to]' "$COHORT" > "$dir/cohort.json"
  documents=$((to - from))
  outer=$(awk -v l="$LIMIT" -v n="$(since)" -v d="$documents" -v h="$HANG" 'BEGIN{r=l-n; c=d*h+300; printf "%d", (r < c ? r : c) + 60}')
  status "chunk $index start: records $((from + 1))-$to ($documents documents: $(jq -c '[.records[].id]' "$dir/cohort.json")); wrapper ${outer}s"
  chunk_began=$(date +%s.%N); last=$chunk_began
  set +e
  timeout -s TERM -k 60 "$outer" "$BIN" --bundle "$BUNDLE" --output "$dir/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 \
    --documents "$documents" --cohort "$dir/cohort.json" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256" \
    --deadlines "$OUT/deadlines.json" --gold-likelihood on --modes proposed --threads 1 > "$dir/eval.out" 2> "$dir/eval.err" &
  PID=$! seen=0 gold_seen=0 stopped=""
  while kill -0 "$PID" 2>/dev/null; do
    total=$(grep -cE '^ProposedEntities [0-9]+/[0-9]+ documents' "$dir/eval.err" 2>/dev/null || true)
    while [ "$seen" -lt "${total:-0}" ]; do
      seen=$((seen + 1)); last=$(date +%s.%N)
      status "chunk $index progress $(grep -E '^ProposedEntities [0-9]+/[0-9]+ documents' "$dir/eval.err" | sed -n "${seen}p")"
    done
    gold_total=$(grep -c '"kind":"gold_measurement"' "$dir/eval.err" 2>/dev/null || true)
    while [ "$gold_seen" -lt "${gold_total:-0}" ]; do
      gold_seen=$((gold_seen + 1))
      status "chunk $index gold $(grep '"kind":"gold_measurement"' "$dir/eval.err" | sed -n "${gold_seen}p" | jq -c '{document,labelled_facts,seconds}')"
    done
    if over "$(echo "$(date +%s.%N) - $last" | bc)" "$HANG"; then stopped=document_hang; status "chunk $index STOP: no document finished for ${HANG}s"; kill -TERM "$PID"; break; fi
    if over "$(since)" "$LIMIT"; then stopped=projection_over_limit; status "chunk $index STOP: run past ${LIMIT}s"; kill -TERM "$PID"; break; fi
    sleep 5
  done
  wait "$PID"; rc=$?
  set -e
  [ -z "$stopped" ] && [ "$rc" -eq 124 ] && stopped=wrapper
  jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N) - $chunk_began" | bc)" --arg stopped "$stopped" --argjson from "$from" --argjson to "$to" \
    '{records:[($from + 1), $to],exit:$exit,seconds:$seconds,stopped:(if $stopped=="" then null else $stopped end)}' > "$dir/run.json"
  status "chunk $index ended: $(jq -c . "$dir/run.json")"
  if [ "$index" -eq 1 ] && over "$(echo "4 * $(since)" | bc)" "$LIMIT"; then
    status "STOP after the first five documents: projection $(echo "4 * $(since)" | bc)s over ${LIMIT}s"; echo '{"stopped":"projection_over_limit_after_five"}' > "$OUT/stop.json"; break
  fi
  if [ "$rc" -eq 0 ] && [ -z "$stopped" ] && [ -s "$dir/report.json" ]; then failed_in_row=0; else
    failed_in_row=$((failed_in_row + 1))
    [ "$failed_in_row" -ge 2 ] && { status "two chunks in a row failed; run ended"; break; }
  fi
done
locked_from=$(date -d "@${began%.*}" -Is) locked_to=$(date -Is)
jq -n --argjson seconds "$(since)" '{seconds:$seconds,gpu_minutes:($seconds/60)}' > "$OUT/run.json"
jq -n --arg start "$locked_from" --arg end "$locked_to" --argjson seconds "$(since)" \
  '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:"H105-validation-twenty-documents-gold-on-reviewed",test:1}],note:"H105 tier 2, both locks held by chunks.sh"}' > "$OUT/budget-line.json"
status "h105 ended: $(jq -c . "$OUT/run.json")"
