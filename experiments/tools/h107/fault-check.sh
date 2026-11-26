#!/bin/bash
# H107 run-fault check (dgx-christos), both locks, charged to tests[2]'s 160 minutes. One report-cohort document
# (shard cohort-01, a document H105 and H106 already ran), two processes in turn:
#   h106     H106's eval_modes-diag (99f09c73, built at 2d0f2c66) with H106's settings: working directory
#            gold/build/src (its burn.toml and cubecl.toml), gold likelihood off, component profile on
#   control  the pinned eval_modes-control (87707d51) with the corrected run configuration: working directory and
#            burn.toml/cubecl.toml from pins.fusion_config, gold likelihood on, the registered flags
# Each writes OUT/NAME/{eval.out,eval.err,report.json,run.json}; a budget line per process. Reads PINS for paths.
# Ran once, at 00b68f81 with that commit's pins.json; pins.fusion_config has since been replaced by
# pins.kernel_environment, so this script is kept as the record of that check and does not run on the current pins.
# usage: bash experiments/tools/h107/fault-check.sh PINS OUT   (OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") OUT=$(realpath -m "$2")
pin() { jq -er "$1" "$PINS"; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
H106_BIN=$R5/gold/build/bin/eval_modes-diag H106_SHA256=99f09c73f1a55efc81b914a45de673057f5434c47d279584622257704ec8cd79
SHARD=$(pin .shards.dir)/shards/cohort-01.json
[ "$(sha256sum "$H106_BIN" | cut -d' ' -f1)" = "$H106_SHA256" ] || { echo "H106 binary differs" >&2; exit 3; }
[ "$(sha256sum "$(pin .binaries.control.path)" | cut -d' ' -f1)" = "$(pin .binaries.control.sha256)" ] || { echo "control binary differs" >&2; exit 3; }
[ "$(sha256sum "$SHARD" | cut -d' ' -f1)" = "$(jq -r '.shards[]|select(.set=="cohort" and .index==1)|.sha256' "$(pin .shards.dir)/shards.json")" ] || { echo "shard differs" >&2; exit 3; }
mkdir -p "$OUT"
source "$(pin .environment_file.path)"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
echo "$(date -Is) both locks held" >> "$OUT/status.txt"
COMMON=(--bundle "$(pin .bundles.final_a.dir)" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1 --cohort "$SHARD"
  --trusted-inventory "$(pin .trusted_inventory.path)" --trusted-inventory-sha256 "$(pin .trusted_inventory.sha256)" --deadlines "$(pin .deadlines.path)"
  --modes proposed --threads 1)
for case in "h106 $H106_BIN $R5/gold/build/src off" "control $(pin .binaries.control.path) $(pin .fusion_config.dir) on"; do
  read -r name bin cwd gold <<< "$case"
  D=$OUT/$name; mkdir -p "$D"
  echo "$(date -Is) $name start: $bin in $cwd, gold $gold, burn.toml $(sha256sum "$cwd/burn.toml" | cut -d' ' -f1)" >> "$OUT/status.txt"
  began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  set +e
  (cd "$cwd" && env CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1 timeout -s TERM -k 30 1800 \
    "$bin" "${COMMON[@]}" --output "$D/report.json" --gold-likelihood "$gold") > "$D/eval.out" 2> "$D/eval.err"
  rc=$?
  set -e
  seconds=$(echo "$(date +%s.%N) - $began" | bc)
  jq -n --argjson exit "$rc" --argjson seconds "$seconds" --argjson panics "$(grep -c 'fuser.rs:123' "$D/eval.err" || true)" \
    '{exit:$exit,seconds:$seconds,fuser_panics:$panics}' > "$D/run.json"
  jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$(pin .entry)" --arg note "H107 tests[2] run-fault check, $name, both locks" \
    '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:2}],note:$note}' >> "$(pin .budget.file)"
  echo "$(date -Is) $name ended: $(jq -c . "$D/run.json")" >> "$OUT/status.txt"
done
