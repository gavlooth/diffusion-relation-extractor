#!/bin/bash
# H077 tier 2 (dgx-christos): one forward-branch-only update on real 8064 (warm-up of one update from
# step 8064, so no own-trajectory document), hang timeout 900 s, component profile on.
# usage: bash experiments/tools/h077/forward-update.sh OUT_DIR
source "$(dirname "$0")/common.sh"
h077_run "$1" 900 8064 1
