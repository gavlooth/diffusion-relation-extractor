# Giving the circuit enough slots on its first call

[H188 survived](H188-initial-slot-count.json) at checkpoint 13076. The
[initial count rule](../../docs/initial_slot_count.md) recovered 44 correct
facts [19, 74] and added 76 wrong ones. Final F1 gained 12.23 percentage
points [4.89, 20.75]. The extra extraction time was 11.49 seconds for 15
documents. Keep this rule for the recall gain. Its main costs are lower
precision and more work per document.

## What changed

The [registered test](../ledger/H188-initial-slot-count.json) reused the
[H187](H187-action-attribution.md) weights, 15 Re-DocRED documents and
four trajectory keys per document. Each score pools the four trajectories.
Only the opening decision on a physically empty row changed. The first
count modes matched across all 60 pairs. Previously, 44 were overridden,
including 32 choices of one when the mode exceeded one. All 60 modes were
executed under H188. All trajectories in both arms finished naturally.
None of these documents tested a zero mode.

| Rule | First F1 % | After last opening % | Last F1 % | First right / wrong / missed | Last right / wrong / missed | Last precision / recall % |
|---|---:|---:|---:|---:|---:|---:|
| Joint ranking from the start | 6.64 | 10.46 | 10.46 | 16 / 13 / 437 | 26 / 18 / 427 | 59.09 / 5.74 |
| Count mode while empty | 11.55 | 22.40 | 22.69 | 29 / 20 / 424 | 70 / 94 / 383 | 42.68 / 15.45 |

Final positive slots increased from 44 to 166 (0.097 to 0.366 per gold
fact). The counts above use scored facts. Both arms had zero unjudged
outputs. Intervals use 2,000 paired document resamples. They cover
document variation on a previously inspected cohort at a single checkpoint.

## Later calls

| Rule | Paired targets | Fixed log P first / last | Rematched log P first / last | First to last F1 change, points [95% interval] | After last opening to last, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Joint ranking from the start | 57 | −4.921 / −6.621 | −4.921 / −6.070 | +3.82 [1.04, 6.93] | 0.00 [0.00, 0.00] |
| Count mode while empty | 198 | −6.566 / −8.121 | −6.566 / −7.177 | +11.14 [6.66, 15.67] | +0.29 [−0.62, 1.35] |

The gain after growth ends remains uncertain. Under H188, fixed gold log
probability fell by 1.555 [0.971, 2.089] and rematched log probability fell
by 0.611 [0.161, 1.098]. Compare likelihoods within each row because the
paired targets differ. Neither the F1 gain during growth nor the higher
target coverage resolves the deterioration in likelihood.

## Cost on the DGX

| Rule | Initial / later slots opened | Calls | Wall seconds | Peak allocated / reserved GB |
|---|---:|---:|---:|---:|
| Joint ranking from the start | 228 / 1 | 126 | 42.22 | 3.32 / 5.84 |
| Count mode while empty | 792 / 86 | 167 | 53.71 | 4.94 / 6.02 |

Before full extraction, the scorer, selection and clock ran on random
width-512 states with 257 legal-axis entries including zero. The timing
covered empty, mixed and populated batches up to 32 rows, with six warmups
and 21 timed passes per case. On four mixed rows, median forward time
changed from 1.525 to 1.563 ms and forward with backward from 3.893 to
3.846 ms. On 32 mixed rows the corresponding times were 2.565 to 2.520 ms
and 5.025 [4.902, 5.055] to 4.996 [4.977, 5.007] ms (10th to 90th
percentiles). Peak allocated memory with gradient was 84.448 to 84.459 MB.
There are no new parameters. The extraction timings include all calls.

## Training evidence

The [H189 offline filter](H189-populated-action-probes.json) was **killed**.
Of 19 historical comparisons in 80 updates, two involved empty initial
states, ten later ones had confirmed slots, and seven later states had
unknown occupancy. The first-call share among classified examples fell
from 16.67% to zero, with a paired change of −16.67 points [−41.67, 0].
The two excluded examples used 11.68 seconds in total for sibling calls
and scoring. The old logs cannot tell which new requests would run, what
they cost or whether they improve training. Discard the historical filter
as evidence for reallocating the training budget.

In H188 an empty row has only one legal decision. The direct count
likelihood still trains that decision. The action loss requires a legal
alternative and can compare choices only on populated rows. The document
lottery and denoiser exposure are unchanged. No sampling rate adjustment
or historical-label filter is used. A training quality comparison needs a
separately registered, matched adaptation window.

### Full update replays

These are one measurement per case, including model and optimizer work
and excluding process startup. The inputs match the [H186
replays](H186-joint-action-transfer.md), including document order and
checkpoint 12823 (12820 for the paired comparison). Both runs begin with
the action projections at transfer, so the costs do not predict how often
a later trained policy will grow. All 224 document occurrences completed
in their original order with zero allocation retries.

| Batch | Documents | H186 seconds | H188 seconds | H186 / H188 peak allocated GB |
|---|---:|---:|---:|---:|
| Most tokens | 2 | 80.64 | 87.58 | 53.00 / 53.00 |
| Most spans | 3 | 84.46 | 92.43 | 53.00 / 53.00 |
| Most labelled facts | 11 | 117.89 | 130.96 | 54.95 / 54.95 |
| Paired comparison | 23 | 197.31 | 199.75 | 45.87 / 45.87 |
| Longest archived update | 185 | 254.67 | 278.97 | 41.47 / 41.47 |

The paired comparison requested call 73 and reached the earlier stop at
call 23 with 256 slots. Finishing and refining both produced 35 right,
11 wrong and 23 missed. The branches cost 3.01 seconds with a further
54.87 seconds for shared trajectories and scoring. Total measured
comparison work, including loss evaluation, was 57.99 seconds versus
68.20 previously. This one example required an earlier substitution and
gave equal rewards. It cannot establish the usual training cost or yield.

Total update time increased from 734.98 to 789.68 seconds (+7.4%).
On the slowest batch, 15.75 of the 24.30 extra seconds went into the
ordinary trajectory with the same 717 row calls and 7,074 slots.
Circuit likelihood added 2.05 seconds and the encoder added 1.68 seconds.
The updated run shared the machine with CPU tests on separate cores.
These timings do not isolate the effect of the selector on throughput.
