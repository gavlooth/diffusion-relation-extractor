# H185 — Does the opening count change terminal F1?

The [registered comparison](../ledger/H185-joint-opening-actions.json)
[survived](H185-joint-opening-actions.json). At checkpoint 12965, a positive
opening at the inventory mode beat one opening by **11.68 percentage points**
on average across paired document scores. Opening counts can provide a
training signal. This test used the old model throughout. It gives no
estimate of improvement from training the new action scores.

## What changed in each pair

On each of the 15 H184 full documents we ran four independent replications
of the same contrast. The first trajectory started with the same draw stream
in both arms. One arm opened the most probable count (12–35 slots, probability
0.0532–0.1254). The other opened the smallest different supported positive
count (one slot, probability 1.06 × 10⁻¹¹ to 2.73 × 10⁻⁵). They followed
the same policy thereafter. The projected answers shared one independently
completed sibling per pair. Production uses four trajectories. Changing the
opening count can change draw consumption after the fork.

All 60 pairs completed. All 120 changed trajectories finished naturally.
Identical-action replay agreed. For each document, the statistic averaged
the six products of its signed F1 differences on distinct replications.
The mean was **0.01834 F1²** with 95% interval **[0.00882, 0.02868]**
from 2,000 document resamples. Zero would mean no reproducible separation
in expectation. The extreme contrast leaves neighboring counts untested.

## Refinement

Scores below sum right, wrong and missed facts across all four replications
before computing F1. Intervals resample whole documents. The paired mean
above weights each document equally.

| First opening | First F1 | Last F1 | Change in points [95% interval] | First right/wrong/missed | Last right/wrong/missed |
|---|---:|---:|---:|---:|---:|
| Inventory mode | 11.58% | 19.26% | +7.67 [3.75, 11.51] | 121/156/1691 | 225/300/1587 |
| One | 6.70% | 7.84% | +1.14 [−0.19, 2.62] | 65/62/1747 | 78/99/1734 |

| First opening | First fixed log P | Last fixed log P | Change [95% interval] | First rematched log P | Last rematched log P | Change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Inventory mode | −7.273 | −8.675 | −1.403 [−1.610, −1.226] | −7.273 | −7.755 | −0.482 [−0.734, −0.206] |
| One | −2.367 | −2.581 | −0.214 [−0.613, 0.097] | −2.367 | −2.506 | −0.138 [−0.405, 0.097] |

The mode lost gold likelihood on both assignments. The two arms have
1,608 and 60 paired fixed targets respectively out of 1,812 reference
instances, so their absolute log probabilities cover different facts.
From the first call without further growth to the last, neither F1 change
was distinguishable from noise. The mode gained 0.47 points [−0.33, 1.30]
and one opening lost 0.03 points [−0.82, 0.72].

## Cost and decision

The frozen run took 166.75 s. Mean rollout time was 0.379 s for the mode
(2.63 calls) and 0.186 s for one opening (2.08 calls). Peak allocated CUDA
memory was 1.574 and 1.444 GB respectively, including resident model and
encoded inputs. These times exclude shared sibling work and projection.

Before implementation we timed both readouts on DGX with 512 channels, all
257 counts and 1, 2, 4, 7, 8, 16, 21 and 32 document rows from the H184
workload. At 32 rows, median forward with gradient over 21 samples rose
from 3.408 ms (p10–p90 3.390–3.434) to 4.956 ms (4.883–5.034).
Forward alone rose from 1.588 to 2.371 ms. Peak allocation rose from 76.85
to 84.36 MB. Four-row extraction rose from 1.069 to 1.564 ms. The design
adds 792,067 parameters. For scale, the previous hardest full update took
271.49 s and full extraction took 75.42 s.

The old binary readout cannot compare two openings. Adding a separate
gate above it would still train on a single continuing count. The
[joint action score](../../docs/references/level_clock_and_stop.md) can
compare any two legal actions for the cost of one additional branch.
Two long continuations could dominate the extra cost. Measure complete
updates on the hardest batches and run a separately registered adaptation
comparison before production deployment.
