#!/bin/bash
# Extraction speed on the update-speed line: the H113 look's five seen report-cohort documents (Tartu, Glandularia, Ocean
# Waves (film), Carey Business School, Siberia Governorate) through EVAL_MODES on BUNDLE, as the H113 package arm ran them
# (--max-slots 256 --max-calls 320, gold likelihood off, one thread, DRE_COMPONENT_PROFILE=1), from a private copy of the
# pinned kernel environment, both locks held. A timing look, not a decision: per-document deadlines of 100 s and the
# whole process cut at 540 s, so a training run sharing runner.lock waits under 10 minutes; a document that reaches
# its deadline is the finding.
# usage: look.sh EVAL_MODES BUNDLE OUT   (OUT fresh; OUT/status.txt, OUT/report.json, OUT/eval.err, OUT/run.json)
set -euo pipefail
EVAL_MODES=$(realpath "$1") BUNDLE=$(realpath "$2") OUT=$(realpath -m "$3")
TOOLS=$(cd "$(dirname "$(realpath "$0")")/../../.." && pwd)
PINS=$TOOLS/experiments/tools/h107/pins.json
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
mkdir -p "$OUT/bin"
pin() { jq -er "$1" "$PINS"; }
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
cp "$EVAL_MODES" "$OUT/bin/eval_modes"; sha256sum "$OUT/bin/eval_modes" > "$OUT/bin/eval_modes.sha256"
SHARDS=$(pin .shards.dir) BASE=$(pin .kernel_environment.base)
pin '.kernel_environment.files | to_entries[] | "\(.value)  \(.key)"' | (cd "$BASE" && sha256sum -c --quiet -)
cp -a "$BASE" "$OUT/kernel-environment" && chmod -R u+w "$OUT/kernel-environment"; : > "$OUT/kernel-environment/Cargo.toml"
files=(); echo '{}' > "$OUT/deadlines.json"
for id in "Tartu" "Glandularia" "Ocean Waves (film)" "Carey Business School" "Siberia Governorate"; do
  read -r file sha record <<< "$(jq -er --arg id "$id" '.shards[] | select(.set == "cohort" and .id == $id) | "\(.file) \(.sha256) \(.record_sha256)"' "$SHARDS/shards.json")"
  echo "$sha  $SHARDS/$file" | sha256sum -c --quiet -
  files+=("$SHARDS/$file")
  jq --arg r "$record" '.[$r] = 100000' "$OUT/deadlines.json" > "$OUT/deadlines.next" && mv "$OUT/deadlines.next" "$OUT/deadlines.json"
done
jq -s '.[0] + {records: [.[].records[]]}' "${files[@]}" > "$OUT/cohort.json"
source "$(pin .environment_file.path)"
status "waiting for both locks"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
status "both locks held"
began=$(date +%s.%N) rc=0
(cd "$OUT/kernel-environment" && env CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1 timeout -s TERM -k 30 540 \
  "$OUT/bin/eval_modes" --bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 5 \
  --cohort "$OUT/cohort.json" --trusted-inventory "$(pin .trusted_inventory.path)" --trusted-inventory-sha256 "$(pin .trusted_inventory.sha256)" \
  --deadlines "$OUT/deadlines.json" --gold-likelihood off --modes proposed --threads 1) > "$OUT/eval.out" 2> "$OUT/eval.err" || rc=$?
jq -n --argjson exit "$rc" --argjson seconds "$(echo "$(date +%s.%N) - $began" | bc)" '{exit:$exit,seconds:$seconds}' > "$OUT/run.json"
status "ended: $(jq -c . "$OUT/run.json")"
