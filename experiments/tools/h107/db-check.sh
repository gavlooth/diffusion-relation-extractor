#!/bin/bash
# H107 kernel-database check (dgx-christos), both locks, charged to tests[2]'s 160 minutes: the pinned
# eval_modes-control on report-cohort document Tartu (cohort-01), gold on, one document per process, started from
# gold/build/src, whose burn.toml and cubecl.toml equal the pinned ones and whose target/environment holds the CubeCL
# compilation and autotune database H105 and H106 ran with. Every file in that target/environment is listed with
# sha256, size and mtime before and after the run (OUT/environment-before.txt, OUT/environment-after.txt).
# Ran once, at 0809e3e7 with that commit's pins.json. It wrote to gold/build/src's database, which is no longer opened
# by any H107 tool (runs use copies of pins.kernel_environment); kept as the record of that check, not to be run again.
# usage: bash experiments/tools/h107/db-check.sh PINS OUT   (OUT fresh)
set -euo pipefail
PINS=$(realpath "$1") OUT=$(realpath -m "$2")
pin() { jq -er "$1" "$PINS"; }
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
CWD=/home/christos/dre-scratch/experiments/slot-born-opbench/gold/build/src
SHARD=$(pin .shards.dir)/shards/cohort-01.json BIN=$(pin .binaries.control.path)
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$(pin .binaries.control.sha256)" ] || { echo "control binary differs" >&2; exit 3; }
[ "$(sha256sum "$CWD/burn.toml" | cut -d' ' -f1)" = "$(pin .fusion_config.burn_toml_sha256)" ] || { echo "burn.toml differs" >&2; exit 3; }
[ "$(sha256sum "$CWD/cubecl.toml" | cut -d' ' -f1)" = "$(pin .fusion_config.cubecl_toml_sha256)" ] || { echo "cubecl.toml differs" >&2; exit 3; }
[ "$(sha256sum "$SHARD" | cut -d' ' -f1)" = "$(jq -r '.shards[]|select(.set=="cohort" and .index==1)|.sha256' "$(pin .shards.dir)/shards.json")" ] || { echo "shard differs" >&2; exit 3; }
listing() { (cd "$CWD/target/environment" && for f in *; do echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c '%s %y' "$f") $f"; done); }
mkdir -p "$OUT"
source "$(pin .environment_file.path)"
exec 9<>"$(pin .locks.runner)"; flock -x 9
exec 8<>"$(pin .locks.gpu)"; flock -x 8
listing > "$OUT/environment-before.txt"
began=$(date +%s.%N) from=$(date -u +%Y-%m-%dT%H:%M:%SZ)
set +e
(cd "$CWD" && env CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1 timeout -s TERM -k 30 1800 "$BIN" \
  --bundle "$(pin .bundles.final_a.dir)" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1 --documents 1 --cohort "$SHARD" \
  --trusted-inventory "$(pin .trusted_inventory.path)" --trusted-inventory-sha256 "$(pin .trusted_inventory.sha256)" --deadlines "$(pin .deadlines.path)" \
  --gold-likelihood on --modes proposed --threads 1) > "$OUT/eval.out" 2> "$OUT/eval.err"
rc=$?
set -e
seconds=$(echo "$(date +%s.%N) - $began" | bc)
listing > "$OUT/environment-after.txt"
jq -n --argjson exit "$rc" --argjson seconds "$seconds" --argjson panics "$(grep -c 'fuser.rs:123' "$OUT/eval.err" || true)" \
  '{exit:$exit,seconds:$seconds,fuser_panics:$panics}' > "$OUT/run.json"
jq -c -n --arg start "$from" --arg end "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson seconds "$seconds" --arg entry "$(pin .entry)" --arg note "H107 tests[2] kernel-database check, control from gold/build/src, both locks" \
  '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:$entry,test:2}],note:$note}' >> "$(pin .budget.file)"
