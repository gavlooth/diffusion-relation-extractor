#!/bin/bash
# H077 tier 1 (dgx-christos): opening traces of the first exposure calls of one real 8064 training
# microbatch under timeout 300 s, registered mix (no warm-up), key set A (rng_seed 20261015).
# usage: bash experiments/tools/h077/opening-trace.sh OUT_DIR
source "$(dirname "$0")/common.sh"
h077_run "$1" 300 0 0
