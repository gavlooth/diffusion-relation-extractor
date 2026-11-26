#!/bin/bash
# H107 tests[2] driver (dgx-christos), the order fixed in decision.tests_2_candidate_1_comparison_admission.disclosures:
#   gate: every pinned file's sha256 (both binaries, environment file, both bundles' model and config, the seed-4
#         manifest, shards.json, roster.json, deadlines.json, the trusted inventory, the validation records, H105's four
#         reports) and every shard manifest against shards.json; any difference: nothing starts (gate.txt, exit 3);
#   then, of the fixed order (control decision, control cohort, replay_control, replay_candidate, candidate decision,
#   control_seed4 decision, candidate cohort), the first COUNT arms through run.sh PINS ARM SET OUT, each stopped by
#   the test ceiling in run.sh; a later invocation with a larger COUNT reruns the gate and skips done shards.
# usage: DRE_SOURCE_COMMIT=SHA bash experiments/tools/h107/run-all.sh PINS OUT_ROOT COUNT
set -euo pipefail
PINS=$1 ROOT=$2 COUNT=$3
ORDER=("control decision" "control cohort" "replay_control decision" "replay_candidate decision" "candidate decision" "control_seed4 decision" "candidate cohort")
[[ "$COUNT" =~ ^[1-7]$ ]] || { echo "COUNT must be 1 to 7" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT"
{
  jq -r '[.environment_file, .binaries.control, .binaries.candidate,
    {path:(.fusion_config.dir+"/burn.toml"),sha256:.fusion_config.burn_toml_sha256}, {path:(.fusion_config.dir+"/cubecl.toml"),sha256:.fusion_config.cubecl_toml_sha256},
    {path:(.bundles.final_a.dir+"/model.bpk"),sha256:.bundles.final_a.model_sha256}, {path:(.bundles.final_a.dir+"/config.json"),sha256:.bundles.final_a.config_sha256},
    {path:(.bundles.seed4.dir+"/model.bpk"),sha256:.bundles.seed4.model_sha256}, {path:(.bundles.seed4.dir+"/config.json"),sha256:.bundles.seed4.config_sha256},
    {path:(.bundles.seed4.dir+"/manifest.json"),sha256:.bundles.seed4.manifest_sha256},
    {path:(.shards.dir+"/shards.json"),sha256:.shards.sha256}, {path:(.shards.dir+"/roster.json"),sha256:.shards.roster_sha256},
    .deadlines, .trusted_inventory, .records] + .h105.reports | .[] | "\(.sha256)  \(.path)"' "$PINS"
  SHARDS_DIR=$(jq -r .shards.dir "$PINS")
  jq -r --arg dir "$SHARDS_DIR" '.shards[] | "\(.sha256)  \($dir)/\(.file)"' "$SHARDS_DIR/shards.json"
} > "$ROOT/gate.sha256"
echo "$(date -Is) gate: pins $(sha256sum "$PINS" | cut -d' ' -f1), tools $DRE_SOURCE_COMMIT, first $COUNT arms" >> "$ROOT/gate.txt"
if ! sha256sum -c "$ROOT/gate.sha256" >> "$ROOT/gate.txt" 2>&1; then echo "GATE FAILED: nothing started" >> "$ROOT/gate.txt"; exit 3; fi
echo "GATE PASSED: $(wc -l < "$ROOT/gate.sha256") files" >> "$ROOT/gate.txt"
for arm in "${ORDER[@]:0:$COUNT}"; do
  set -- $arm
  echo "$(date -Is) $1 $2 start" >> "$ROOT/driver.txt"
  bash "$HERE/run.sh" "$PINS" "$1" "$2" "$ROOT"
  echo "$(date -Is) $1 $2 end" >> "$ROOT/driver.txt"
done
