# A second training example after an early stop

[Registration](../ledger/H192-next-stop-label.json) · [Paired result](H192-next-stop-label.json)

All 15 documents reached a natural stop at the first populated decision.
After continuing at the legal count mode, all 15 reached another natural
stop. Continuing again changed pooled F1 in **10 of 15** cases (paired
95% document bootstrap interval 6–13). Five improved, five got worse and
five tied. The original comparison yielded five improvements, four declines
and six ties. Keep ties in the loss. The synthetic `tp` field in the
decision counts additional nonzero labels. The model identifiers distinguish
the observation rules applied to the same migrated checkpoint 13175.

For each document, the first draw followed a different path only after the
decision being studied. The other draws were identical in every answer.
Each comparison used the same projected terminal answer as the previous
comparison's continuation. F1 ratios used integer counts and scored a
correct empty answer as one.

| Pooled answer | First call | Natural terminal | Continue once | Continue again |
|---|---:|---:|---:|---:|
| Right / wrong / missed | 40 / 48 / 413 | 42 / 46 / 411 | 46 / 46 / 407 | 53 / 54 / 400 |
| F1 | 14.79% | 15.53% | 16.88% | 18.93% |
| Change from preceding answer, points (95% interval) | — | +0.74 [−0.93, 2.37] | +1.35 [−0.51, 3.63] | +2.05 [−0.24, 4.42] |

None of these descriptive changes excludes zero across 2,000 paired
document resamples. Gold likelihood was unavailable in this label probe.
No trained quality benefit or preferred inference length follows.

The extra suffix averaged 0.302 s on the DGX beside 0.424 s for the
original finish and continuation paths, excluding shared siblings, encoding
and projection. Peak allocated memory reached 1.71 GB during the extra
suffix versus 1.63 GB in the original paths. Private GRU replay with
backward averaged 4.95 ms for the longer history versus 4.06 ms.
These are isolated branch costs. Full training includes additional work.

Train on both labels when eligible, averaging the squared errors to
preserve the sampled document's weight. This targets missing feedback at
the very next decision. Decisions to continue still use the original
sampling scheme. No inference penalty or mandatory minimum length is added.
