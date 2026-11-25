#!/bin/bash
# H083 (dgx-christos): one validation of H080's warmed checkpoint (step 8088) with the slot-born decoder,
# eval_modes --modes proposed on the frozen 20-document report cohort with the trusted inventory.
# The bundle is only read (eval_modes writes nothing beside it), so it is used in place.
# Tier 1: the first batch only, with a frozen 900 s budget per document (--deadlines) and a 1,200 s wrapper;
#         the evaluation is stopped after its first progress line.
# Tier 2: the cohort, wrapper timeout HANG_SECONDS (twice tier 1's projection).
# One status line per progress line goes to OUT/status.txt.
# usage: bash experiments/tools/h083/run.sh 1 OUT_DIR | bash experiments/tools/h083/run.sh 2 OUT_DIR HANG_SECONDS
set -euo pipefail
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
BIN=$R5/bin-h083-fea0208/eval_modes
BIN_SHA256=05f8df367eaac8a4020b1e8eb7107bf727396ebc05a3e30274c0a56f831fb1e4
BUNDLE=$R5/h080/warm/latest
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
TIER=$1 OUT=$2
case "$TIER" in
  1) LIMIT=1200 ;;
  2) LIMIT=${3:?tier 2 needs HANG_SECONDS} ;;
  *) echo "tier must be 1 or 2" >&2; exit 2 ;;
esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
mkdir -p "$OUT"
status() { echo "$(date +%H:%M:%S) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes sha256 differs; not run"; exit 3; }
status "h083 tier $TIER start: bundle $BUNDLE optimizer_steps $(jq .optimizer_steps "$BUNDLE/manifest.json") model.bpk $(jq -r '.files[]|select(.file=="model.bpk")|.sha256' "$BUNDLE/manifest.json") limit ${LIMIT}s"
ARGS=(--bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 32768
  --documents 20 --cohort "$COHORT" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256"
  --modes proposed --threads 1)
if [ "$TIER" = 1 ]; then
  # Frozen per-document budget, keyed by the inventory's canonical record hash of each cohort document.
  jq -n --slurpfile c "$COHORT" --slurpfile i "$INVENTORY" '($c[0].records|map(.id)) as $ids
    | [$i[0].records[]|select(.source=="redocred" and .language=="en" and (.id as $id|$ids|index($id)))|{(.record_sha256):900000}]|add' \
    > "$OUT/deadlines.json"
  [ "$(jq length "$OUT/deadlines.json")" = 20 ] || { status "deadline file lacks a cohort document; not run"; exit 3; }
  ARGS+=(--deadlines "$OUT/deadlines.json")
fi
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
cd "$SRC"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1
began=$(date +%s.%N)
echo "$began" > "$OUT/started.txt"
set +e
timeout -s TERM -k 60 "$LIMIT" "$BIN" "${ARGS[@]}" > "$OUT/eval.out" 2> "$OUT/eval.err" &
PID=$!
seen=0
while kill -0 "$PID" 2>/dev/null; do
  grep -E '^ProposedEntities [0-9]+/[0-9]+ documents' "$OUT/eval.err" > "$OUT/progress.tmp" 2>/dev/null
  total=$(wc -l < "$OUT/progress.tmp")
  while [ "$seen" -lt "$total" ]; do
    seen=$((seen + 1))
    line=$(sed -n "${seen}p" "$OUT/progress.tmp")
    status "progress $line"
    if [ "$TIER" = 1 ] && [ "$seen" = 1 ]; then
      jq -n --arg line "$line" --argjson unix "$(date +%s.%N)" '{line:$line,unix:$unix}' > "$OUT/first-batch.json"
      kill -TERM "$PID"
    fi
  done
  sleep 5
done
wait "$PID"; rc=$?
set -e
rm -f "$OUT/progress.tmp"
jq -n --argjson exit "$rc" --argjson started "$began" --argjson seconds "$(echo "$(date +%s.%N)-$began" | bc)" --argjson limit "$LIMIT" \
  '{exit:$exit,started_unix:$started,seconds:$seconds,timeout_seconds:$limit}' > "$OUT/run.json"
status "eval ended: $(tr -d '\n' < "$OUT/run.json")"
