# Stop supervision from GPU-host timings

H182 test 0 **SURVIVES** its offline comparison. The replacement rate is
`6.37 / ((101/37) * 14.678727341990452) = 0.1589759317730613`, up from
`0.007721399306649858`. Over the 37 calibration updates, expected attempts
rise from 0.78 to 8.58. The paired change in attempt probability is +21.09
percentage points, with a 95% interval of +13.55 to +28.47 points. The old rate
completed two actual probes. The confidence interval resamples the calibration
updates, holding the sampled GPU timing fixed. [Runner decision](H182-stop-probe-gpu-budget.json).

| Calibration probe | Finish F1 | Continue terminal F1 | Signed target | Focused seconds | Whole own phase + readout seconds | Full update seconds | Full update allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12753 | 0.42857 | 0.46154 | +0.03297 | 3.768 | 104.634 | 165.549 | 63.07 / 63.37 |
| 12756 | 0.26087 | 0.22222 | −0.03865 | 14.679 | 75.662 | 124.348 | 53.03 / 53.39 |

The focused sum is the host timer for finish and suffix plus the synchronized
sibling and pooled answer readout. The finish timer can include reused own work
and concurrent document work. Its device work is asynchronous. Separate replay
and backward costs are unavailable. The shared whole-own-phase charge includes
other trajectories, and the full-update charge includes encoder, backward and
all other work. Each cost projection uses the larger of the two measured
charges of the corresponding scope. Calibration updates spanned 70.35–430.81 s,
43.92–64.99 GiB allocated and 44.85–65.33 GiB reserved. Those are update-level
measurements. The post-12781 cohorts supplied no new probe timings.

| Logical updates | Mean complete own rows/update | Observed labels | Projected attempts, old / new | Focused s/update, old / new | Whole own + readout s/update, old / new | Full update s/update, old / new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12745–12781 | 2.73 | 2 | 0.780 / 8.585 | 0.309 / 3.406 | 2.205 / 24.277 | 3.489 / 38.410 |
| 12782–12785 (frozen descriptive window) | 7.50 | 0 | 0.232 / 1.915 | 0.850 / 7.027 | 6.059 / 50.089 | 9.587 / 79.249 |
| 12782–12788 (all available at follow-up) | 4.71 | 0 | 0.255 / 2.392 | 0.534 / 5.015 | 3.809 / 35.751 | 6.026 / 56.565 |

The projected candidate average is 3.406 s/update on the calibration window,
with a composition-only 95% interval of 2.179–4.637 s/update, against the 6.37 s
allowance. The complete occurrence lottery saturates on nine calibration
updates. The descriptive window shows that the same rate can exceed the
allowance when complete own rows are more frequent. The focused result leaves
GPU timing tails, probe memory and current-build charge unresolved. Production
training admission needs its own measured workload evidence.

For context, the last full validation in each frozen source window showed
better terminal extraction and lower fixed-target likelihood. Growth-free F1
changes were close to zero at both snapshots. The elapsed time includes the
whole validation suite and supplies no paired stop-policy cost.

| Full validation | First / last F1 | F1 delta [95% interval] | Fixed-target first / last log probability | Fixed-target delta [95% interval] | Rematched first / last log probability | Growth-free / terminal F1 | Growth-free delta [95% interval] | Seconds / peak allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12778 | .08577 / .17193 | +.08616 [.03758, .14435] | −8.131 / −9.516 | −1.386 [−1.771, −1.044] | −8.131 / −8.364 | .16906 / .17193 | +.00287 [−.02135, .02821] | 97.75 / 13.36 |
| 12783 | .07087 / .21207 | +.14121 [.08343, .20702] | −7.510 / −8.980 | −1.470 [−1.912, −1.042] | −7.510 / −7.570 | .21000 / .21207 | +.00207 [−.02105, .02713] | 108.03 / 8.88 |

The two signed targets came from `(TP, FP, FN)` pairs `(3,5,3)` to `(3,4,3)`
and `(6,2,32)` to `(5,2,33)`. Both continuations ended naturally. One reused
an ordinary call. The archived results establish the two signs only.

DGX CPU verification passed 55 tests covering the measured selector rate,
logical occurrence identity under physical splits, allocation retry, signed
stop labels, and ordinary trajectory and global random streams under probing.

Reproduce the audited report on DGX with `bun experiments/tools/h182-stop-probe-cost.mjs
ENTRY METRICS VALIDATION OUTPUT`, followed by `bun experiments/tools/runner.mjs
--batch BATCH.json --dry-run` and its report-only run, which invokes
`decide.mjs`. The approved [registration](../ledger/H182-stop-probe-gpu-budget.json)
is `9a02f44e0c16fcd2e566bb84b051924e8ccbd58a`.
The frozen raw metrics, validation, per-update computations and runner files
are in `~/dre-scratch/experiments/H182-stop-probe-gpu-budget` on DGX.
The frozen metric SHA256 is
`d0b188f87eb6d23bafbaacd59485d5e2415947ce9bc5f8a1f4f4dad27666021e`.
The validation SHA256 is
`327f308934b099a6a5c94320e8ceb11e68b01187c9d0c70fb78f72e3532b705b`.
