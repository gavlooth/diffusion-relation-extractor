# H187 — Why the degraded checkpoint emitted so few facts

[Registered comparison](../ledger/H187-action-attribution.json) · [Paired decision](H187-action-attribution.json)

At step 13076 the action network repeatedly chose a single slot even
when the count distribution favored many. The same network also decided
when to finish. Of 60 trajectories, 57 ended on their second call.
There were only 229 openings in total, 228 of them on the first call.

Restoring the action weights alone raised terminal F1 by 20.69 percentage
points (paired 95% interval +13.20 to +28.77). First-call F1 gained 4.91
points (descriptive interval +1.12 to +10.75). True positives rose from
26 to 145, with a paired difference of 119 [80, 162]. The registered
verdict was **SURVIVES**. On the eight documents where all four draws
opened just one slot, the model returned 90 correct facts compared with
seven before the swap. These eight documents were selected after inspection.

The reset overproduced. It emitted 333 incorrect facts versus 18 and
reached slot capacity on 10 trajectories. Extraction took 157.95 versus
42.22 seconds and peak allocated GPU memory rose from 3.32 to 28.27 GB.
The cost and false positives make this reset unsuitable for deployment.

## Frozen comparisons

All swaps start from 13076. Each uses weights from 13007 after the same
migration as H186, on the same 15 Re-DocRED validation documents and four
seeded trajectories each. The 13007 row reuses the H186 report verified
by SHA-256. Count includes the shared document memory. The circuit row
isolates chain_circuit. Remaining weights include the encoder, denoiser,
pointers, revision and relation scoring. The actions row has the registered
paired interval. All other differences use 2,000 paired document resamples
and describe this checkpoint only. Times include model loading. First
openings sum all 60 draws. Capacity counts are per trajectory. The combined action and count reset and the reset with only the new projections also hit capacity. All other trajectories finished naturally.

| Restored | First F1 % | Settled % | Last F1 % | Change versus 13076 in points [95% interval] | Right / wrong | First openings | All openings | Capacity | Seconds | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13076 | 6.64 | 10.46 | 10.46 | — | 26 / 18 | 228 | 229 | 0 | 42.22 | 3.32 |
| Actions | 11.55 | 30.07 | 31.15 | 20.69 [13.20, 28.77] | 145 / 333 | 792 | 9524 | 10 | 157.95 | 28.27 |
| Count | 4.19 | 4.57 | 4.57 | -5.89 [-10.78, -1.88] | 11 / 17 | 176 | 176 | 0 | 23.80 | 3.18 |
| Actions and count | 15.47 | 30.36 | 31.82 | 21.36 [15.16, 28.20] | 147 / 324 | 2084 | 9269 | 2 | 138.76 | 26.21 |
| New action projections | 11.55 | 30.53 | 30.61 | 20.14 [12.62, 27.98] | 144 / 344 | 792 | 9869 | 11 | 159.79 | 27.55 |
| Inherited action readout | 6.64 | 10.84 | 10.84 | 0.38 [0.00, 1.19] | 27 / 18 | 228 | 240 | 0 | 27.90 | 3.39 |
| Clock | 6.64 | 12.18 | 12.11 | 1.65 [-2.28, 6.94] | 31 / 28 | 228 | 339 | 0 | 32.60 | 4.99 |
| Keep | 6.64 | 7.45 | 7.00 | -3.47 [-7.06, -0.38] | 17 / 16 | 228 | 289 | 0 | 27.78 | 3.80 |
| Circuit | 7.47 | 9.96 | 9.92 | -0.54 [-3.11, 1.89] | 25 / 26 | 228 | 229 | 0 | 27.47 | 3.54 |
| Remaining weights | 5.44 | 10.44 | 10.44 | -0.02 [-3.47, 3.51] | 26 / 19 | 224 | 229 | 0 | 26.42 | 3.43 |
| 13007 | 10.14 | 19.61 | 19.41 | 8.95 [4.21, 14.90] | 56 / 68 | 2080 | 2090 | 0 | 63.90 | 6.65 |

The new action projections include the count basis, global and local count
coefficients and the count posterior input. Restoring those ten tensors
gave 30.61% final F1 and eliminated all 32 one-slot first choices. Restoring
only the inherited readout gave 10.84% and all 32 choices persisted.
A shared scalar shifts the choice to finish versus continue, while the
count-dependent terms can change the ranking among positive counts.
The projections also affect later calls. These swaps do not isolate
the first call from later decisions.

The combined action and count reset gained 21.36 points, 6.56 points
more than the sum of the two individual changes (descriptive 95% interval
+0.95 to +12.44). These are interacting decisions. On the eight documents
where every trajectory in the action reset finished naturally, final F1
rose from 9.30% to 27.75%. This subset was selected after seeing the exits.

## What the training logs can establish

The validation scores fell between 13043 and 13050. Only the live snapshot
and the earlier transfer snapshot were available for the swaps. The first
call has a separate decision for each trajectory, yet all four choices
agreed on all 15 documents. At 13076 the first-call modes summed to 792.
The selector chose one on 32 calls with modes between 9 and 22. Restoring
the count network alone moved the modes up to 2,084 in total and the
selector then chose one on 56 calls. Those 56 modes were 31 to 49.

Of 17 paired action labels in updates 13007–13075, only two were on
the first call. One favored 19 over 17. The other tied one and seven.
At 13046, opening one on call five beat finishing by 0.0282 document F1.
The shared scoring network sees labels across calls. A plausible explanation
is that a preference for a small late addition generalized to the initial
opening. The available snapshots cannot isolate the effect of this update
or date the first change in the scoring weights.

## Gold likelihood and late refinement

The paired target sets differ across swaps. Compare first to last within a row. The last column reports the change from settled to last F1, after growth ended, in percentage points.

| Restored | First / last F1 % | Paired targets | Fixed log P first / last | Rematched log P first / last | Late change [95% interval] |
|---|---:|---:|---:|---:|---:|
| 13076 | 6.64 / 10.46 | 57 | -4.92 / -6.62 | -4.92 / -6.07 | 0.00 [0.00, 0.00] |
| Actions | 11.55 / 31.15 | 198 | -6.57 / -7.95 | -6.57 / -6.84 | 1.08 [-1.60, 3.77] |
| Count | 4.19 / 4.57 | 26 | -4.83 / -6.06 | -4.83 / -5.36 | 0.00 [0.00, 0.00] |
| Actions and count | 15.47 / 31.82 | 439 | -7.34 / -9.19 | -7.34 / -6.97 | 1.46 [0.34, 2.58] |
| New action projections | 11.55 / 30.61 | 198 | -6.57 / -7.93 | -6.57 / -6.83 | 0.07 [-2.74, 2.40] |
| Inherited action readout | 6.64 / 10.84 | 57 | -4.92 / -6.62 | -4.92 / -6.07 | 0.00 [0.00, 0.00] |
| Clock | 6.64 / 12.11 | 57 | -4.92 / -6.55 | -4.92 / -5.48 | -0.07 [-0.24, 0.00] |
| Keep | 6.64 / 7.00 | 57 | -4.92 / -5.63 | -4.92 / -5.26 | -0.46 [-1.33, 0.00] |
| Circuit | 7.47 / 9.92 | 57 | -4.93 / -6.64 | -4.93 / -5.87 | -0.04 [-0.14, 0.00] |
| Remaining weights | 5.44 / 10.44 | 56 | -4.95 / -7.81 | -4.95 / -6.49 | 0.00 [0.00, 0.00] |
| 13007 | 10.14 / 19.41 | 436 | -7.62 / -8.59 | -7.62 / -7.84 | -0.20 [-2.05, 1.49] |
