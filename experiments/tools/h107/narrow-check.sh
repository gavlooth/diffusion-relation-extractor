#!/bin/bash
# H107 narrowing check after fault-check.sh (dgx-christos), both locks, charged to tests[2]'s 160 minutes. The pinned
# eval_modes-control in the corrected configuration (working directory and burn.toml/cubecl.toml from
# pins.fusion_config) on report-cohort document Tartu (cohort-01), one document per process, twice:
#   repeat    gold likelihood on, exactly fault-check.sh's control settings (run-to-run determinism)
#   gold_off  gold likelihood off (whether gold-on moves the decoding numbers)
# Each writes OUT/NAME/{eval.out,eval.err,report.json,run.json}; a budget line per process.
# Ran once, at e9f8f10c with that commit's pins.json; pins.fusion_config has since been replaced by
# pins.kernel_environment, so this script is kept as the record of that check and does not run on the current pins.
# usage: bash experiments/tools/h107/narrow-check.sh PINS OUT   (OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") OUT=$(realpath -m "$2")
pin() { jq -er "$1" "$PINS"; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
SHARD=$(pin .shards.dir)/shards/cohort-01.json BIN=$(pin .binaries.control.path) CWD=$(pin .fusion_config.dir)
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$(pin .binaries.control.sha256)" ] || { echo "control binary differs" >&2; exit 3; }
[ "$(sha256sum "$CWD/burn.toml" | cut -d' ' -f1)" = "$(pin .fusion_config.burn_toml_sha256)" ] || { echo "burn.toml differs" >&2; exit 3; }
[ "$(sha256sum "$CWD/cubecl.toml" | cut -d' ' -f1)" = "$(pin .fusion_config.cubecl_toml_sha256)" ] || { echo "cubecl.toml differs" >&2; exit 3; }
[ "$(sha256sum "$SHARD" | cut -d' ' -f1)" = "$(jq -r '.shards[]|select(.set=="cohort" and .index==1)|.sha256' "$(pin .shards.dir)/shards.json")" ] || { echo "shard differs" >&2; exit 3; }
mkdir -p "$OUT"
source "$(pin .environment_file.path)"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
echo "$(date -Is) both locks held" >> "$OUT/status.txt"
COMMON=(--bundle "$(pin .bundles.final_a.dir)" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1 --cohort "$SHARD"
  --trusted-inventory "$(pin .trusted_inventory.path)" --trusted-inventory-sha256 "$(pin .trusted_inventory.sha256)" --deadlines "$(pin .deadlines.path)"
  --modes proposed --threads 1)
for case in "repeat on" "gold_off off"; do
  read -r name gold <<< "$case"
  D=$OUT/$name; mkdir -p "$D"
  echo "$(date -Is) $name start: gold $gold" >> "$OUT/status.txt"
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  (cd "$CWD" && env CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1 timeout -s TERM -k 30 1800 \
    "$BIN" "${COMMON[@]}" --output "$D/report.json" --gold-likelihood "$gold") > "$D/eval.out" 2> "$D/eval.err"
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" --argjson panics "$(grep -c 'fuser.rs:123' "$D/eval.err" || true)" \
    '{exit:$exit,seconds:$seconds,fuser_panics:$panics}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$(pin .entry)" --arg note "H107 tests[2] narrowing check, $name, both locks" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:2}],note:$note}' >> "$(pin .budget.file)"
  echo "$(date -Is) $name ended: $(jq -c . "$D/run.json")" >> "$OUT/status.txt"
done
