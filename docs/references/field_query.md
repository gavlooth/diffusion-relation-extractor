# Field-query network (H174)

The five current field mixtures still follow D3 of [soft diffusion](soft_diffusion.md).
H174 changes how the denoiser reads those mixtures, not the mixtures, evidence,
corruption, reverse updates or normalized circuit. No D1–D10 property changes.
This input network is an **extra adaptation** of S1, not a formula from S1 or S2.
The design is Rust branch `field-query`, commits `ca86d8dd` and `8e6af9db`.

## Each field and each kind has its own read

For field vector `v`, its RMS size is `r = sqrt(mean(v²) + epsilon)`.
The read is `v * exp(-beta * log(r))`, with one learned `beta` per field and
`epsilon` equal to the existing query RMSNorm epsilon. A fresh model starts at
`beta = 1`; zero vectors remain finite.

The plain-number kinds are revealed, input strength, supplied, marginal entropy
in nats, and log RMS size. Each kind has five numbers. They enter unchanged and
also pass through their own two GELU layers, each 256 units wide, using the keep
network's kind width. No plain number shares a normalizer with a field vector.

The actual concatenation determines both hidden widths:
`5 * H + 5 * 5 + 5 * 256`, or 3,865 at `H = 512`. Two full-width GELU layers
precede the `H`-wide output. `FieldQuery.features`, `read_features`, and
`read_fields` expose those operations; the existing `forward` still builds D3
mixtures, inter-slot contrast and the normalized query.

## Snapshot 12400 is contained exactly

The three retired `field_query_in/mid/out` tensors are transposed from Burn and
embedded in `first/second/output`. The earlier units occupy the first `2 * H`
channels. New log-size inputs into those units, new channels into the second
layer's earlier units, and new channels into the output start at zero. Each
kind's second widening layer and all five normalization degrees start at zero.
Other added weights keep their random initialization, so the zero paths can learn.

Dense products are evaluated in fixed blocks, including after training. The
old-size product retains its reduction order, with the added product summed
separately. This is the same full dense map, not a second model or a load-time
mode. The warm start therefore preserves the small float64 denoiser call exactly.
The new tensor names do not reshape any retained parameter outside this network.
Python checkpoints written before this replacement need a fresh Rust-weight warm
start; this change does not migrate Python optimizer moments.

## Fixed-state measurement

`python -m dre.testing.field_query_report --rows 8` runs on CPU. It compares the
loaded network and denoiser outputs to the earlier three-layer read, and reports
differences from the three Rust call recordings (0, 12 and 25).

On evenly spaced recorded slots, each scalar kind is shuffled across slots while
the field-vector reads stay fixed. The report gives query displacement, the
derivative of half the query's squared norm, and exact shared credit over all
32 subsets of the five kinds. Shared credit is for mean squared query displacement,
not extraction quality. A constant kind has no shuffle variation; its zero effect
is not evidence that the network can never use it. Log size is newly silent at
load, and supplied flags need supplied-field training examples to learn.

This is an attribution of a fixed trained network, not an extraction comparison,
a refinement-quality result or evidence of useful adaptation training.

### Snapshot 12400, DGX CPU result

With two CPU threads, all five normalization degrees loaded as zero. Across the
full recorded calls, the largest difference from the earlier Python read was
`1.78e-15` at the field query and `5.33e-15` at head norm. The small float64
conversion cases were exact. Rust field-query differences were `1.23e-8`,
`9.66e-6`, and `1.86e-6` at calls 0, 12, and 25, within the head tests' float32
comparison tolerances. The second text read's retired summary tokens are excluded
from the direct Rust comparison; both Python reads use today's source-only bank.

On eight fixed slots per call, the independent shuffle's query RMS displacement was:

| call | revealed | input strength | entropy | all kinds together |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 12 | 0.00459 | 5.91e-11 | 0.00415 | 0.00615 |
| 25 | 0.00663 | 0.000387 | 0.0151 | 0.0166 |

Supplied flags were constant zero and their trained input weights were zero.
Log size had substantial variation but no effect, as required at load. At call
25, shared squared-displacement credit was `4.48e-5` for revealed, `5.04e-7`
for strength, and `2.30e-4` for entropy. The three reports took 1.20, 2.43 and
1.38 seconds after model loading. These small CPU timings are not hardest-batch
training-cost admission or an extraction-quality measurement.
