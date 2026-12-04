#!/usr/bin/env bash
# The hardest training batches, by a scan of all training data (AGENTS.md, "Cost before build"):
# `prod_train --scan-hardest` reads every training shard through the loader's own pool and filters
# and writes OUT/hardest.json and one OUT/batch-QUANTITY.json per distinct batch (tokens, labelled
# facts, candidate entity pairs; the span batch is the token batch). CPU only, no locks. One launch
# is at most 20 minutes; the scan keeps each finished shard in OUT/shards, so a launch the limit ends
# is resumed by running this again with the same OUT. Budget recorded.
set -uo pipefail
X=/home/christos/dre-scratch/experiments
HERE=$(cd "$(dirname "$0")" && pwd)
PACKAGE=$(cd "$HERE/../../.." && pwd)
RUN_DIR=${RUN_DIR:-$X/slot-born-run-3}
OUT=${OUT:-$X/work/h130-hardest}
LIMIT_SECONDS=${LIMIT_SECONDS:-1140}
mkdir -p "$OUT"
(cd "$PACKAGE/bin" && sha256sum --check --quiet binaries.sha256) || exit 2
STARTED=$(date +%s); rc=0
timeout --signal=TERM -k 30 "$LIMIT_SECONDS" taskset -c 0-4,10-14 "$PACKAGE/bin/prod_train" \
  --scan-hardest "$OUT" --config "$RUN_DIR/options.json" > "$OUT/scan.out" 2>> "$OUT/scan.log" || rc=$?
ended=$(date +%s)
jq -cn --arg start "$(date -u -d "@$STARTED" +%Y-%m-%dT%H:%M:%SZ)" --arg end "$(date -u -d "@$ended" +%Y-%m-%dT%H:%M:%SZ)" \
  --argjson seconds "$(( ended - STARTED ))" \
  '{start: $start, end: $end, minutes: ($seconds / 60), entries: [{entry: "H130-pair-potential-built-first-speed-after", test: 2, operation: "hardest-batch scan"}], note: "CPU scan of all training shards"}' \
  >> "$X/budget.jsonl"
echo "scan exit $rc after $(( ended - STARTED )) s; shards done $(ls "$OUT/shards" | grep -c '\.json$')"
[ "$rc" = 0 ] && jq -c '{documents, skipped, maxima, batches: [.batches[] | {quantities, documents, tokens, facts, candidate_pairs, candidate_spans}]}' "$OUT/hardest.json"
exit "$rc"
