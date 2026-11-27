#!/bin/bash
# One version of the update-speed line on dgx-christos: sync the staged source into ms/build/src, build prod_train and
# eval_modes, run the line's suites, then one warm-up and one measured profiled update on the 8095 state.
# usage: nohup bash STAGE/experiments/tools/update-speed/lever.sh TAG STAGE [MARKER] > ms/TAG.out 2>&1 &
#   MARKER: wait until ms/status.txt holds this text (the previous job's last line) before starting.
#   SUITES in the environment: none (measure only), a space-separated list of suite names (line.sh), all by default.
set -u
source "$(dirname "$0")/line.sh"
TAG=$1 STAGE=$2 MARKER=${3:-}
[ -n "$MARKER" ] && until grep -qF -- "$MARKER" "$M/status.txt"; do sleep 30; done
( exec 9<>"$RUNNER_LOCK"; flock -x 9; sync_source "$STAGE" ) && st "$TAG source synced from $STAGE ($(cat "$STAGE/SOURCE_COMMIT" 2>/dev/null))"
build "$TAG" prod_train eval_modes || { st "$TAG stopped: build failed"; exit 1; }
case ${SUITES:-all} in none) ;; all) suites "$TAG" ;; *) read -ra names <<< "$SUITES"; suites "$TAG" "${names[@]}" ;; esac
update "$M/$TAG-warm" "$M/bin-$TAG"
update "$M/$TAG" "$M/bin-$TAG"
st "$TAG done"
