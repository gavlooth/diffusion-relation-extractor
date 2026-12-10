#!/bin/bash
# H106 tier 2 (dgx-christos): one setting of the terminal EMPTY-collapse check. All 20 records of the report
# cohort, checkpoint H096 final-A, H105's flags with the gold likelihood off, component profile on, eval_modes
# built from branch gold-step-diag-temperature (DIAGNOSTIC ONLY, NOT FOR MERGE) at 2d0f2c66, both locks held.
#   control      gamma 0.1 at every content call (the bundle's decoding temperature)
#   terminal_t1  DRE_DIAG_TERMINAL_TEMPERATURE=1: temperature 1 at a content call where every advancing row stops
#   all_t1       DRE_DIAG_DECODING_TEMPERATURE=1: temperature 1 at every content call
# Records in OUT_DIR: provenance.json (setting, environment, command, every pinned hash, flags, source commit),
# locks.json, status.txt, eval.out, eval.err, report.json, run.json, budget-line.json (GPU minutes while both locks
# are held; report.mjs appends it once to budget.jsonl).
# usage: DRE_SOURCE_COMMIT=2d0f2c661e341abee3022a6c5226e3b0360bb83e bash experiments/tools/h106/run.sh SETTING OUT_DIR
#        (from the source directory; OUT_DIR fresh, under slot-born-opbench/gold/h106/)
set -euo pipefail
SETTING=$1 OUT=$2
R5=/home/christos/dre-scratch/experiments/slot-born-opbench
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
BIN=$R5/gold/build/bin/eval_modes-diag
BIN_SHA256=99f09c73f1a55efc81b914a45de673057f5434c47d279584622257704ec8cd79
SOURCE_COMMIT=2d0f2c661e341abee3022a6c5226e3b0360bb83e
BUNDLE=$R5/h096/run/final-A
MODEL_SHA256=ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381
COHORT=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
COHORT_SHA256=018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c
INVENTORY=$SRC/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
WRAPPER=700
case "$SETTING" in
  control) ENVIRONMENT=();;
  terminal_t1) ENVIRONMENT=(DRE_DIAG_TERMINAL_TEMPERATURE=1);;
  all_t1) ENVIRONMENT=(DRE_DIAG_DECODING_TEMPERATURE=1);;
  *) echo "SETTING must be control, terminal_t1 or all_t1" >&2; exit 2;;
esac
case "$OUT" in "$R5"/gold/h106/*) ;; *) echo "OUT must be under $R5/gold/h106" >&2; exit 2;; esac
if [ -e "$OUT" ]; then echo "$OUT exists; use a fresh OUT" >&2; exit 2; fi
[ "${DRE_SOURCE_COMMIT:-}" = "$SOURCE_COMMIT" ] || { echo "DRE_SOURCE_COMMIT must be $SOURCE_COMMIT (the source the binary was built from)" >&2; exit 2; }
mkdir -p "$OUT"
status() { echo "$(date -Is) $*" >> "$OUT/status.txt"; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$BIN_SHA256" ] || { status "eval_modes-diag sha256 differs; not run"; exit 3; }
[ "$(sha256sum "$BUNDLE/model.bpk" | cut -d' ' -f1)" = "$MODEL_SHA256" ] || { status "final-A differs; not run"; exit 3; }
[ "$(sha256sum "$COHORT" | cut -d' ' -f1)" = "$COHORT_SHA256" ] || { status "cohort differs; not run"; exit 3; }
[ "$(sha256sum "$INVENTORY" | cut -d' ' -f1)" = "$INVENTORY_SHA256" ] || { status "trusted inventory differs; not run"; exit 3; }
jq '[.records[]|{key:.line_sha256,value:600000}]|from_entries' "$COHORT" > "$OUT/deadlines.json"
cp "$COHORT" "$OUT/cohort.json"
ARGS=(--bundle "$BUNDLE" --output "$OUT/report.json" --max-slots 256 --max-calls 320 --max-padded-tokens 1
  --documents 20 --cohort "$OUT/cohort.json" --trusted-inventory "$INVENTORY" --trusted-inventory-sha256 "$INVENTORY_SHA256"
  --deadlines "$OUT/deadlines.json" --gold-likelihood off --modes proposed --threads 1)
jq -n --arg setting "$SETTING" --arg environment "${ENVIRONMENT[*]:-}" --arg command "bash experiments/tools/h106/run.sh $*" \
  --arg eval_modes "$BIN" --arg eval_modes_sha256 "$BIN_SHA256" --arg source_commit "$SOURCE_COMMIT" \
  --arg bundle "$BUNDLE" --arg model_sha256 "$MODEL_SHA256" --arg cohort_sha256 "$COHORT_SHA256" --arg inventory_sha256 "$INVENTORY_SHA256" \
  --arg args "${ARGS[*]}" --argjson wrapper "$WRAPPER" \
  '{setting:$setting,environment:$environment,profile:"DRE_COMPONENT_PROFILE=1",command:$command,eval_modes:$eval_modes,eval_modes_sha256:$eval_modes_sha256,
    source_commit:$source_commit,bundle:$bundle,model_sha256:$model_sha256,cohort_sha256:$cohort_sha256,inventory_sha256:$inventory_sha256,
    args:$args,wrapper_seconds:$wrapper}' > "$OUT/provenance.json"
source /home/christos/dre-scratch/experiments/slot-born-batched-1750e32b36/env.sh
status "waiting for both locks as pid $$ $(whoami)@$(hostname)"
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
exec 8<>/tmp/dre-gpu.lock; flock -x 8
jq -n --arg at "$(date -Is)" --argjson pid $$ --arg holder "$(whoami)@$(hostname)" \
  '{locks:["/home/christos/dre-scratch/experiments/runner.lock","/tmp/dre-gpu.lock"],acquired_at:$at,pid:$pid,holder:$holder}' > "$OUT/locks.json"
status "both locks held; setting $SETTING; environment ${ENVIRONMENT[*]:-none}"
cd "$SRC/rust"
export CUDA_VISIBLE_DEVICES=0 BURN_DEVICE=cuda RUST_BACKTRACE=1 DRE_COMPONENT_PROFILE=1
began=$(date +%s.%N) from=$(date -Is)
set +e
env "${ENVIRONMENT[@]}" timeout -s TERM -k 30 "$WRAPPER" "$BIN" "${ARGS[@]}" > "$OUT/eval.out" 2> "$OUT/eval.err"
rc=$?
set -e
seconds=$(echo "$(date +%s.%N) - $began" | bc)
jq -n --argjson exit "$rc" --argjson seconds "$seconds" '{exit:$exit,seconds:$seconds,gpu_minutes:($seconds/60),timed_out:($exit==124)}' > "$OUT/run.json"
jq -n --arg start "$from" --arg end "$(date -Is)" --argjson seconds "$seconds" --arg setting "$SETTING" \
  '{start:$start,end:$end,minutes:($seconds/60),entries:[{entry:"H106-terminal-empty-collapse-decoding-temperature-check",test:0}],note:("H106 tier 2, setting "+$setting+", both locks held by run.sh")}' > "$OUT/budget-line.json"
status "ended: $(jq -c . "$OUT/run.json")"
