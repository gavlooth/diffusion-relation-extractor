# Separate counting and stopping at checkpoint 13175

[Registration](../ledger/H191-separate-count-and-stop.json) · [Paired result](H191-separate-count-and-stop.json) · [Training timings and earlier Python checkpoints](H190-continuation-on-shared-states.md)

The [registered test](../ledger/H191-separate-count-and-stop.json) for
higher recall from restoring the earlier equations was [killed](H191-separate-count-and-stop.json).
With the current shared weights the separate rule used fewer calls, but it
recovered three fewer correct facts. The paired 95% interval was −15 to
+7. There is no evidence here of a reliable quality difference.

| Decision | First / last F1 % | After last opening % | First right / wrong / missed | Last right / wrong / missed | Calls | Seconds | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current joint rule | 14.63 / 22.93 | 21.31 | 39 / 41 / 414 | 65 / 49 / 388 | 2,843 | 362.11 | 11.42 |
| Separate count and stop | 14.63 / 21.79 | 19.58 | 39 / 41 / 414 | 62 / 54 / 391 | 2,365 | 330.96 | 13.03 |

The separate rule used 478 fewer calls [331, 601] and 31 fewer seconds
in one run per arm, including diagnostic work. Its final F1 difference
was −1.14 points [−4.74, 1.87]. The time difference has no repeat estimate.
Both started with the same 1,836 slots and all trajectories finished
naturally. Initial level differences averaged 0.00193 in absolute value.
The separate rule added 449 more slots across its trajectories, versus
208 for the joint rule. The extra slots did not restore recall here.

| Decision | Paired targets | Fixed log P first / last | Rematched log P first / last | Moved | F1 change after growth, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Current joint rule | 399 | −6.99 / −8.21 | −6.99 / −7.25 | 364 | +1.61 [−3.13, 6.94] |
| Separate count and stop | 399 | −6.99 / −8.19 | −6.99 / −7.34 | 361 | +2.21 [−2.30, 7.41] |

Fixed log P fell by 1.21 [0.92, 1.51] and 1.20 [0.89, 1.48] respectively.
Rematched log P changed by −0.26 [−0.56, 0.003] and −0.34 [−0.66, −0.05].
The benefit after growth remains uncertain for both rules.

## What was held constant

The safety monitor stopped the training service after update 13174. Both
frozen runs used the saved checkpoint, 15 trusted Re-DocRED documents,
four standard trajectories per document, the same packing and decoding
limits and the same pooled readout. The clock, count and action networks
still read the same document memory. The circuit still produced the facts.

The second run used the earlier Python checkpoint layout. The transfer
loader preserved all shared 13175 weights, including the stop readout,
and initialized the ten extra action tensors and two clock input tensors
as at [H186 transfer](H186-joint-action-transfer.md). The layers consuming
the count basis, the posterior input and the clock's opening input were
verified zero. Each populated decision was checked against the mode and
the separate stop score. The initial H188 rule was retained on both sides.
This tests what the earlier equations can do with the current weights.
The weights have changed since that earlier architecture was trained.

## Why the current model keeps going

On the 13175 arm, all 60 trajectories finished naturally. Across 2,843
calls, 60 made the initial decision, 60 finished, 23 opened more slots
and **2,700 refined without opening any**. The median trajectory length
was 56 calls and the longest was 67.

For each of the 2,783 decisions after the initial call, both sets of
action weights received the exact same 13175 inputs. No shadow decision
affected the next call. The action score for each count consists of a
shared value plus a count-specific term. The best legal score must be
positive to continue. Crossing the two terms isolates their direct effects
on that decision. Both depend on a common hidden representation.

| Shared score | Count terms | Continue decisions | Continue share [95% interval] |
|---|---|---:|---:|
| 13087 | 13087 | 356 | 12.79% [10.33, 15.78] |
| 13175 | 13087 | 2,455 | 88.21% [87.43, 88.94] |
| 13087 | 13175 | 386 | 13.87% [11.57, 16.78] |
| 13175 | 13175 | 2,723 | 97.84% [97.25, 98.17] |

Both chose finish 57 times and both chose continue 353 times. The newer
weights continued where the earlier ones would stop 2,370 times. The
reverse happened three times. For 2,368 of those 2,370 extra continuations,
the most likely missing count was zero. In 53 of the 60 trajectories the
earlier weights would have chosen to finish at least once before the
actual end.

The difference in continuation share was +85.05 points [81.70, 87.62].
Averaging both substitution orders assigns 79.70 points [76.61, 82.08]
to the shared value and 5.35 [4.96, 5.73] to the count terms. This shares
the 8.55-point interaction equally. All intervals here resample the 15
documents in pairs 2,000 times. Long trajectories supply more decisions.
These estimates apply to visited states, so they cannot predict runtime
under the earlier weights or isolate a particular training update.

## What counts as progress

Earlier work already addressed repeated calls. The H167 rule considered
whether the previous call opened slots, committed fields or accepted a
revision. The learned stop readout then tried to predict whether continuing
would improve the final answer. Counting only openings misses two ways to
make progress.

| Measure over 60 trajectories | Joint | Separate |
|---|---:|---:|
| Median calls | 56 | 47 |
| Ordinary calls without new slots | 2,700 | 2,214 |
| Ordinary calls with no opening, commitment or accepted revision | 1,953 | 1,489 |
| Trajectories with such a call | 51 | 52 |
| Of those, trajectories with later observable progress before finishing | 50 | 51 |
| Ordinary calls after the final observable change | 793 | 606 |

In the first trajectory for Robert K. Huntington, call four changed none
of those three things. Ten later calls committed fields in the current
run. In a trajectory for Ali Akbar Moradi, the last such change was on
call eight and 52 more ordinary calls followed without one. A quiet call
alone is a poor reason to finish. These traces cannot show whether a
commitment was correct, whether the soft probabilities improved or what
a fresh terminal draw would have returned earlier.

A more expressive separate stop decision could read the history of these
changes and how the remaining uncertain fields evolve. The current model
already has document memory and the previous call's activity. The missing
evidence is which ongoing revisions improve the eventual answer. The
[training logs](H190-continuation-on-shared-states.md) show few comparisons
at calls where it chose to keep going. A wider network trained on the same
examples would still face that gap. No new stopping mechanism was tested.
