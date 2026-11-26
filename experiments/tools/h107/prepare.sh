#!/bin/bash
# H107 tests[2] preparation on dgx-christos, before any model run, under runner.lock (CPU only, no GPU, no weights
# loaded): every input of the decision-set runs, from committed tools in this checkout.
#   1. eval_modes --record-inventory over the pinned validation file with final-A's tokenizer and the trusted
#      inventory, by both binaries; the two outputs must be byte-identical (Rust record hashes, token counts).
#   2. select.mjs: the 47, their coverage, the final-A audit under both named roots, singleton shards, shards.json and
#      the deadline map, into H/decision-set (fresh).
#   3. derive-bundle.sh: the seed-4 sensitivity copy of final-A at H/bundles/final-A-seed4, then the copy's member
#      checksums, config and tokenizer checked by eval_modes --record-inventory on the validation file's first line.
# usage: bash experiments/tools/h107/prepare.sh H   (H = slot-born-opbench/h107; binaries in H/bin)
set -euo pipefail
H=$1
TOOLS=$(cd "$(dirname "$0")/../../.." && pwd)
BUN=/home/christos/.bun/bin/bun
VALIDATION=/home/christos/data/dre/relations/prepared/redocred/en/validation.jsonl
VALIDATION_SHA256=226982f6ee908615c67703727d391fec55248f8093ca87808f1cc97e1980412d
FINAL_A=/home/christos/dre-scratch/experiments/slot-born-opbench/h096/run/final-A
MODEL_SHA256=ee6a740cbee293407e190af06008bd0c10d110d7fd3d5f8c7ab343a09e1d7381
INVENTORY=$TOOLS/data/h070-trusted-facts.json
INVENTORY_SHA256=bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1
NATIVE=/home/christos/dre-scratch/experiments/evidence/component-attribution/body-probe/native216-redocred-ids.json
STEP0=/home/christos/dre-scratch/improvement-eval-20261112/cohort.json
COHORT20=/home/christos/dre-scratch/improvement-eval-20261112/report-cohort.json
COHORT20_SHA256=018364de827b5406b626bfbb8c526dd71822ae3a93b2bd86bf3f63258c46797c
for dir in "$H/inventory" "$H/decision-set" "$H/bundles/final-A-seed4"; do [ -e "$dir" ] && { echo "$dir exists" >&2; exit 2; }; done
[ "$(sha256sum "$VALIDATION" | cut -d' ' -f1)" = "$VALIDATION_SHA256" ] || { echo "validation file differs" >&2; exit 3; }
[ "$(sha256sum "$FINAL_A/model.bpk" | cut -d' ' -f1)" = "$MODEL_SHA256" ] || { echo "final-A differs" >&2; exit 3; }
[ "$(sha256sum "$COHORT20" | cut -d' ' -f1)" = "$COHORT20_SHA256" ] || { echo "report cohort differs" >&2; exit 3; }
source "$H/env.sh"
exec 9<>/home/christos/dre-scratch/experiments/runner.lock; flock -x 9
echo "runner.lock held $(date -Is); tools $(git -C "$TOOLS" rev-parse HEAD)"
mkdir -p "$H/inventory"
for binary in control candidate; do
  "$H/bin/eval_modes-$binary" --record-inventory "$VALIDATION" --bundle "$FINAL_A" --trusted-inventory "$INVENTORY" \
    --trusted-inventory-sha256 "$INVENTORY_SHA256" > "$H/inventory/validation-inventory.$binary.jsonl"
done
cmp "$H/inventory/validation-inventory.control.jsonl" "$H/inventory/validation-inventory.candidate.jsonl"
mv "$H/inventory/validation-inventory.control.jsonl" "$H/inventory/validation-inventory.jsonl"
rm "$H/inventory/validation-inventory.candidate.jsonl"
echo "inventory: $(wc -l < "$H/inventory/validation-inventory.jsonl") rows, both binaries identical $(date -Is)"
"$BUN" "$TOOLS/experiments/tools/h107/select.mjs" --input "$VALIDATION" --input-sha256 "$VALIDATION_SHA256" --native-ids "$NATIVE" \
  --step0 "$STEP0" --cohort20 "$COHORT20" --inventory "$H/inventory/validation-inventory.jsonl" --digest "$MODEL_SHA256" \
  --audit-root /home/christos/dre-scratch/experiments --audit-root /home/christos/dre-scratch/experiments/slot-born-opbench --out "$H/decision-set"
echo "selection written $(date -Is)"
mkdir -p "$H/bundles"
bash "$TOOLS/experiments/tools/h107/derive-bundle.sh" "$FINAL_A" "$H/bundles/final-A-seed4" 4
head -n 1 "$VALIDATION" > "$H/bundles/first-line.jsonl"
"$H/bin/eval_modes-control" --record-inventory "$H/bundles/first-line.jsonl" --bundle "$H/bundles/final-A-seed4" > "$H/bundles/final-A-seed4.load-check.jsonl"
rm "$H/bundles/first-line.jsonl"
echo "seed-4 bundle loads (members, config, tokenizer) $(date -Is)"
