# Why the training updates grew longer

The [registered comparison](../ledger/H190-continuation-on-shared-states.json)
is **incomplete**. The production timings below are independent of that
comparison. No model weights, training schedule or service settings changed
for this investigation.

## What took the time

Each update includes documents whose partially filled slots come from
running the current model. A batch advances those documents together.
When most finish early the remaining ones still need separate calls.
The number of rounds is the sum of the largest recorded rollout length
in each microbatch. Durations exclude validation and checkpoint writes.

| Updates | Updates counted | Documents on model trajectories | Calls per such document | Median calls | Rounds per update | Seconds in trajectories | Other seconds | Total seconds per update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13087–13163 | 77 | 2,606 | 9.16 | 7 | 71.69 | 51.17 | 51.62 | 102.79 |
| 13164–13166 | 3 | 75 | 30.15 | 35 | 165.33 | 113.87 | 50.74 | 164.61 |
| 13167–13170 | 4 | 210 | 34.42 | 38 | 276.75 | 190.18 | 63.56 | 253.74 |

Trajectories accounted for 139 of the extra 151 seconds per update.
Mean seconds per round were 0.714 and 0.687 in the first and last windows.
The last four updates had no eligible action comparisons. Of 210 documents
on model trajectories, 174 had earlier matches on token count, labelled
fact count and full versus partial labels. Giving each later document its
earlier matches' mean gives 9.07 calls versus 35.20 observed. The difference
is 26.13 calls [22.22, 32.44], using the 2.5th and 97.5th percentiles over
all 256 ordered resamples of the four late updates with replacement. This
holds the earlier matches fixed. The four updates were selected because
they were slow, so these numbers describe that episode.

Only the selected training state records the number of openings. Of
populated states strictly before the last executed refinement
(`0 < exposure_calls < rollout_calls`), 1,156/1,396 earlier and 142/159
later opened no slots. Median existing slots were 19 in both groups.
These observations cannot identify every action in the discarded suffix.

## What the stopping network saw

The [training sampler](../../dre/train/objective.py#L427) chooses a call
before the trajectory runs. If the model finishes earlier, the [comparison
uses that finish](../../dre/train/labels_clock.py#L196). There were 236
eligible documents in the first window. Of 16 comparisons, 14 used an
earlier finish and only two tested a chosen continuation. A costly sequence
of decisions to continue can therefore generate little direct feedback on
those decisions.

At update 13163 the request for call 10 moved to call 2. Finishing scored
three correct and six wrong. Continuing with no new slots took 27 calls
including the alternative call and scored three correct and nine wrong.
The [loss](../../dre/train/labels_clock.py#L255) fits the difference in
terminal document F1, here −0.02571. It never sees the extra seconds.
The logged squared error times 28 documents is 0.02074. If the replay
preserved the chosen finish's ordering, the predicted advantage was
approximately −0.170. Moving toward the measured target would **raise**
the continuation score even though continuing made the answer worse.
This identifies a possible source of drift. There is no snapshot pair
bracketing this update to isolate its effect.

## Partial comparison of the action scores

The CPU replay used the 13170 model and the same populated states for
both sets of action weights. It reached call 26 of the first batch of
five documents. All 20 trajectories started, six ended and 14 were
unfinished. Only 356 decisions after the initial calls were observed.
Neither machine limit was reached. Recorded choices matched the running
13170 model on every observed state.

| Choice at 13087 on the later state | 13170 finishes | 13170 continues |
|---|---:|---:|
| Finish | 0 | 266 |
| Continue | 6 | 84 |

The [action score](../../dre/head/actions.py#L29) adds one value shared by
every possible count to a separate term for each count. A positive best
score continues. Substituting just the later shared value in the earlier
scores produced 349 continuations, close to the later model's 350.
Substituting only the later count terms gave 99, versus 90 with both
earlier terms. The interaction on this scale is −8 decisions. Both terms
use a common hidden representation, so this split identifies the changing
score component without isolating individual weights. At 13170, 349 of
350 continuations refined existing slots. Only one opened additional slots.

These are repeated observations from the first five documents, weighted
toward long trajectories. They cannot establish a full-cohort estimate or
the number of calls a different policy would actually execute. The CPU
replay ran at roughly ten seconds per round and was stopped to avoid
interfering with a slow training update. The registered comparison requires
all 60 trajectories. No complete pair of reports went to the decision
tool and there is no formal verdict.

## What stopped training

The production monitor requested a stop after update 13174. All 192
documents completed once, with zero memory retries. Of these, 101 ran
their own trajectories, totalling 4,546 calls over 517 rounds. The
longest row ran 87 calls. There was no action comparison. Trajectories
took 528.77 of 632.51 seconds, exceeding the launch limit of 470.36
seconds on their own. A CPU replay on other cores overlapped part of
this update and may have affected wall time through shared resources.
The preceding four slow updates predate the CPU replay. Checkpoint
13175 saved successfully and the service exited.

## What the earlier Python head did better

The earlier Python count network chose how many slots to open. The stop
network could end the trajectory or accept that count. The redesign lets
one scorer rank finishing, refining and every legal count. [H188](H188-initial-slot-count.md)
restored the earlier count choice on empty rows only. A populated row
can now keep refining when the count network favors opening nothing.
Both designs can revise fields and both can stop. The distinction is who
chooses the number of additions when continuing.

| Saved comparison on 15 documents | First / last F1 % | Last right / wrong | Fixed log P first / last | Rematched log P first / last | Seconds |
|---|---:|---:|---:|---:|---:|
| Separate count and stop, 12997 | 10.76 / 26.05 | 87 / 128 | −7.32 / −9.17 | −7.32 / −7.60 | 115 |
| Separate and joint at transfer, 13007 | 10.14 / 19.41 | 56 / 68 | −7.62 / −8.59 | −7.62 / −7.84 | 67 / 64 |
| 13076 with the new action projections reset | 11.55 / 30.61 | 144 / 344 | −6.57 / −7.93 | −6.57 / −6.83 | 160 |
| 13076 with the H188 empty-row decision | 11.55 / 22.69 | 70 / 94 | −6.57 / −8.12 | −6.57 / −7.18 | 54 |
| H188 after training, 13168 | 13.87 / 20.83 | 58 / 46 | −6.87 / −8.09 | −6.87 / −7.61 | 217 |

[H186](H186-joint-action-transfer.md) matched every draw in all 147 calls
at transfer. The difference emerged during training. At 13076, [resetting
the new count-dependent action projections](H187-action-attribution.md)
restored the count mode on later continuing calls too. That replay and
H188 both began with 792 openings, then added 9,077 versus 86 slots.
The reset gained 74 correct facts and 250 errors. Recall rose by 16.34
points and precision fell by 13.17. The final F1 difference was +7.92
points [1.56, 15.16] in a descriptive paired resampling of the 15 saved
document results (2,000 draws). The reset hit capacity 11 times and
used approximately three times the extraction time. This comparison
includes the effect on stopping of removing the count posterior input.
It does not reproduce the original trained checkpoint.

The six full validations at 12966–12997 averaged 9.38/17.93% first/last
F1. The ten at 13088–13168 averaged 11.78/21.16%. These are different
training windows. The earlier head's best rows show the value of recall,
but comparing peaks does not establish a sustained advantage.
