#!/bin/bash
# H100 run-level cost rule, fixed at registration (sourced by run.sh; testable alone).
# h100_rule NOW QUIET LIMIT HANG [THIRD_PROGRESS_LINE SECONDS_AT_THAT_LINE]
#   NOW     seconds since the run started
#   QUIET   seconds since the last finished document (or the start)
#   LIMIT   cost limit of the run in seconds (1.5 x its projection)
#   HANG    per-document hang limit in seconds
# prints one of:
#   wait                                  fewer than three documents finished, within the limits
#   stop document_hang                    no document finished for HANG seconds
#   stop projection_over_limit [PROJ]     the projection after three documents, or the run, exceeds LIMIT
#   continue PROJ                         run to the end under the same limits
# Settings per part (run.sh): first3 has no rule (one wrapper of 2,700 s); rest takes LIMIT = 1.5 x the
# projection of its 17 documents and HANG = 2 x the longest first-three document, both from project.mjs;
# count takes the projection 2,400 s (20 x 120 s, H098's measured extraction of 85-124 s per document
# without the gold step), LIMIT 3,600 s and HANG 720 s (600 s deadline plus 120 s).
H100_COUNT_PROJECTION=2400
H100_COUNT_LIMIT=3600
H100_COUNT_HANG=720
H100_DOCUMENT_DEADLINE=600
h100_rule() {
  local now=$1 quiet=$2 limit=$3 hang=$4 line=${5:-} at=${6:-}
  if awk -v q="$quiet" -v h="$hang" 'BEGIN{exit !(q > h)}'; then echo "stop document_hang"; return; fi
  if awk -v n="$now" -v l="$limit" 'BEGIN{exit !(n > l)}'; then echo "stop projection_over_limit"; return; fi
  if [ -z "$line" ]; then echo wait; return; fi
  echo "$line" | awk -v at="$at" -v limit="$limit" '
    /^ProposedEntities [0-9]+\/[0-9]+ documents, [0-9]+ s elapsed/ {
      split($2, f, "/"); done = f[1]; total = f[2]; elapsed = $4
      projection = (at - elapsed) + elapsed * total / done
      if (projection > limit) printf "stop projection_over_limit %.0f\n", projection
      else printf "continue %.0f\n", projection
      next
    }
    { print "stop unreadable_progress_line" }'
}
