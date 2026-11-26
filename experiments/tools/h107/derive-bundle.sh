#!/bin/bash
# H107 seed-4 sensitivity bundle: a copy of SOURCE at TARGET (fresh) whose only change is the
# sampling seed. config.json changes in its one "sampling_seed" value; manifest.json changes in
# config.json's checksum and ablation_switches.sampling_seed; every other member is copied byte
# for byte. Checks, each failing closed (TARGET is removed):
#   - SOURCE's members match SOURCE's manifest;
#   - the parsed configs are equal once train.sampling_seed is deleted, and TARGET's is SEED;
#   - the parsed manifests are equal once config.json's checksum and ablation_switches.sampling_seed
#     are deleted; TARGET's checksum is TARGET's config.json and its switch is SEED as text;
#   - every member of TARGET matches TARGET's manifest, and every member but the two equals SOURCE's.
# Writes TARGET/../$(basename TARGET).derivation.json with every hash.
# usage: bash derive-bundle.sh SOURCE TARGET SEED
set -euo pipefail
SOURCE=$1 TARGET=$2 SEED=$3
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "SEED must be a non-negative integer" >&2; exit 2; }
[ -e "$TARGET" ] && { echo "$TARGET exists; use a fresh TARGET" >&2; exit 2; }
RECORD="$(dirname "$TARGET")/$(basename "$TARGET").derivation.json"
[ -e "$RECORD" ] && { echo "$RECORD exists" >&2; exit 2; }
fail() { echo "derive-bundle: $*" >&2; rm -rf "$TARGET"; exit 3; }
members() { jq -r '.files[] | "\(.sha256)  \(.file)"' "$1/manifest.json"; }
(cd "$SOURCE" && members . | sha256sum -c --quiet -) || fail "SOURCE members differ from its manifest"
count=$(grep -c '"sampling_seed": ' "$SOURCE/config.json" || true)
[ "$count" = 1 ] || fail "config.json holds $count sampling_seed values, not one"
old_config=$(sha256sum "$SOURCE/config.json" | cut -d' ' -f1)
old_seed=$(jq -r '.train.sampling_seed' "$SOURCE/config.json")
mkdir -p "$TARGET"
for file in $(jq -r '.files[].file' "$SOURCE/manifest.json"); do
  [ "$file" = config.json ] || cp --reflink=auto "$SOURCE/$file" "$TARGET/$file"
done
for file in $(cd "$SOURCE" && ls); do [ -e "$TARGET/$file" ] || [ "$file" = config.json ] || [ "$file" = manifest.json ] || cp --reflink=auto "$SOURCE/$file" "$TARGET/$file"; done
sed -E "s/\"sampling_seed\": [0-9]+/\"sampling_seed\": $SEED/" "$SOURCE/config.json" > "$TARGET/config.json"
new_config=$(sha256sum "$TARGET/config.json" | cut -d' ' -f1)
jq -e -n --slurpfile a "$SOURCE/config.json" --slurpfile b "$TARGET/config.json" --argjson seed "$SEED" \
  '($a[0]|del(.train.sampling_seed)) == ($b[0]|del(.train.sampling_seed)) and $b[0].train.sampling_seed == $seed' > /dev/null \
  || fail "config.json differs beyond train.sampling_seed"
switch_count=$(grep -c "\"sampling_seed\": \"$old_seed\"" "$SOURCE/manifest.json" || true)
[ "$switch_count" = 1 ] || fail "manifest.json holds $switch_count sampling_seed switches equal to $old_seed, not one"
[ "$(grep -c "$old_config" "$SOURCE/manifest.json")" = 1 ] || fail "manifest.json names config.json's checksum other than once"
sed -e "s/$old_config/$new_config/" -e "s/\"sampling_seed\": \"$old_seed\"/\"sampling_seed\": \"$SEED\"/" "$SOURCE/manifest.json" > "$TARGET/manifest.json"
jq -e -n --slurpfile a "$SOURCE/manifest.json" --slurpfile b "$TARGET/manifest.json" --arg seed "$SEED" --arg config "$new_config" '
  def bare: del(.ablation_switches.sampling_seed) | .files |= map(select(.file != "config.json"));
  ($a[0]|bare) == ($b[0]|bare) and $b[0].ablation_switches.sampling_seed == $seed
  and ([$b[0].files[]|select(.file == "config.json")|.sha256] == [$config])' > /dev/null \
  || fail "manifest.json differs beyond config.json's checksum and the sampling_seed switch"
(cd "$TARGET" && members . | sha256sum -c --quiet -) || fail "TARGET members differ from its manifest"
for file in $(cd "$SOURCE" && ls); do
  case "$file" in config.json|manifest.json) continue;; esac
  cmp -s "$SOURCE/$file" "$TARGET/$file" || fail "$file differs from SOURCE"
done
hashes() { (cd "$1" && sha256sum $(ls)) | jq -R -s 'split("\n") | map(select(length > 0) | split("  ") | {(.[1]): .[0]}) | add'; }
jq -n --arg source "$SOURCE" --arg target "$TARGET" --argjson seed "$SEED" --argjson old_seed "$old_seed" \
  --argjson source_files "$(hashes "$SOURCE")" --argjson target_files "$(hashes "$TARGET")" \
  '{source:$source,target:$target,sampling_seed:{source:$old_seed,target:$seed},
    changed:["config.json (train.sampling_seed)","manifest.json (config.json sha256, ablation_switches.sampling_seed)"],
    source_files:$source_files,target_files:$target_files}' > "$RECORD"
echo "derived $TARGET (seed $old_seed -> $SEED); record $RECORD"
