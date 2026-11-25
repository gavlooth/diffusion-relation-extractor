#!/bin/bash
# H084 kill rule, fixed at registration (sourced by run.sh; testable alone).
# h084_rule SECONDS_SINCE_START [FIRST_PROGRESS_LINE SECONDS_SINCE_START_AT_THAT_LINE]
# prints one of:
#   wait                                  no batch finished yet, at most 1,500 s from the start
#   stop first_batch_over_1500_s          no batch finished within 1,500 s
#   stop projection_over_120_min PROJ     the whole-cohort projection exceeds 7,200 s
#   continue PROJ HANG                    run to the end; hang timeout HANG = 2 x PROJ seconds from the start
# The projection is setup (process start to the start of the proposed mode) plus the first batch's
# seconds x documents / first-batch documents; eval_modes prints elapsed from the mode's start.
H084_FIRST_BATCH_LIMIT=1500
H084_PROJECTION_LIMIT=7200
h084_rule() {
  local now=$1 line=${2:-} at=${3:-}
  if [ -z "$line" ]; then
    if awk -v n="$now" -v l="$H084_FIRST_BATCH_LIMIT" 'BEGIN{exit !(n > l)}'; then echo "stop first_batch_over_1500_s"; else echo wait; fi
    return
  fi
  echo "$line" | awk -v at="$at" -v limit="$H084_PROJECTION_LIMIT" -v first="$H084_FIRST_BATCH_LIMIT" '
    at > first { print "stop first_batch_over_1500_s"; next }
    /^ProposedEntities [0-9]+\/[0-9]+ documents, [0-9]+ s elapsed/ {
      split($2, f, "/"); done = f[1]; total = f[2]; elapsed = $4
      projection = (at - elapsed) + elapsed * total / done
      if (projection > limit) printf "stop projection_over_120_min %.0f\n", projection
      else printf "continue %.0f %.0f\n", projection, 2 * projection
      next
    }
    { print "stop unreadable_progress_line" }'
}
