# Document memory and missing-fact openings

Extra adaptations to [S1](https://arxiv.org/html/2510.17206v2) and
[S2](https://arxiv.org/html/2610.25723v1): a relation extractor must decide the
size of an unknown fact set. A document-level GRU reads the current state to
predict missing facts. The [opening decision](level_clock_and_stop.md) reads
the full distribution to choose how many slots to open or whether to finish.
The recurrence is outside the denoiser and circuit (D3). Fields, EMPTY and
scores still come from the circuit; source text, soft evidence, corruption,
slot interaction and forced final completion are unchanged (D1–D8).

## Replacement and interface

This replaces the count MLP's previous-call measures, eight signed differences,
all their gates, rounded occupancy input, expected-F1 birth tail and plus-one
birth cap. The two collision summaries remain: the short fit does not establish
that pooled vectors replace them. The ceiling's **full tail cut is removed**;
a ceiling call uses the legal count mode and then
completes every slot. A natural final call still opens nothing. The ceiling
and its reported exit remain machine limits. The clock reads document memory,
current inputs and the legal missing-count distribution.

`DocumentMemory.initial(documents, device)` returns `[D,512]`.
`advance(state, pooled_document, pooled_slots, scalars)` returns `[D,512]`.
The two projected attention pools are each `[D,256]`, separately RMS-normalised.
The 18 scalar inputs, in order, are:

1. occupied precision, log occupancy variance, occupied share;
2. log newborn slots, log newborn occupied mass, newborn occupied share;
3. log resolved occupied mass, log resolved slots, log unresolved slots,
   log slots, log EMPTY mass;
4. level; log call; log occupied mass;
5. log tokens, legal relation share; relation and partial collision shares.

Occupancy `(0,1,2,13)`, newborn `(3,4,5)`, resolution `(6..10)`, level `(11)`,
call `(12)`, document `(14,15)` and collision `(16,17)` each have a separate
GELU projection. Compound observations use 128 channels and simpler groups
use 64 to keep the recurrent input affordable. Concatenating the pools, all
18 original values and the projections gives 1,234 channels. The 512-channel
state and current inputs feed the count readout together through two layers
of width 1,746 and a 64-channel output.
The retained Fourier value basis and forward-thinning negative-binomial
posterior give one exactly normalised law over `0..remaining room`. The level
metadata uses FP64 so a positive learned level cannot silently become zero.

`model.document_memory` refers to `model.count.document_memory`.
`ReverseProcess.document_memory` stores incoming state by trajectory;
`PreparedCall.document_memory` is the current pre-opening read. Only an executed
ordinary call writes back detached state. Parked, finished and terminal reads
do not write it. Newborn membership is the actual last executed birth interval,
including empty intervals, not a difference of carried canvas sizes.

## Label and gradient

The label is the exact inventory minus maximum one-to-one compatible coverage
at the frozen pre-opening state; fully hidden non-EMPTY slots may cover facts.
Forward rows subtract their sampled survivors instead. Partial inventories and
targets outside legal count support give no count label, without clipping.
The label is independent of the count law and the ensuing opening action.

Every executed ordinary own-state call records a detached `CountRecord`, even
with no slots or births. `CountNetwork.replay` reconstructs each occurrence
from the learned initial state with gradient. The attached prepass continues
that graph using its attached pools. Supported historical and attached NLLs
are averaged within each document before the document mean. Extraction and
training use the same `CountNetwork.read` transition and reverse loop (D6).

## Measurements, 2026-12-10

DGX CPU, two threads, at most three documents; no live GPU training was touched.
Before construction, a 638-input/512-state prototype took 0.0062 s forward and
0.0411 s with gradient for three rows; twelve calls took 0.0540/0.1513 s.
With cached pools, the complete old/new count paths at 11 rows × 43 calls took
0.117/0.307 s forward and 0.243/0.755 s with gradient. At 188 rows, one forward
call took 0.0153/0.0331 s. The combined timing process reached 672 MiB RSS;
this is a cumulative high-water reading, not isolated variant peaks. These
single-pass shared-host timings do not replace hardest-batch GPU timing.

The recorded Rust cohort has 481 newborn slots in twelve trajectories.
203 end on a labelled fact (42.20%); crediting each fact once gives 91 slots
(18.92%). Identities use document plus trajectory, not compacted row numbers.
This observation does not identify a causal benefit from opening surplus slots;
no more expensive fork-per-count target or second opening network was added.

On 56 frozen calls (17/23/16 per document), deleting only the old change inputs
moves later-call laws by mean KL 0.10066/0.04032/0.04549, with maximum
0.95980/0.60869/0.46450. Exact-label NLL changes are
+0.16345/+0.02638/+0.34824; call-zero KL is zero for this isolated deletion.
The full new readout also changes call zero: its load-time mean KL against the
old law is 0.13135/0.03043/0.06800 because it initially reads the posterior alone.

Fits use the first two documents and hold out the third, replaying identical
frozen states. A 32-epoch teacher-law fit (18.1 s) reduces KL to
0.01468/0.00593/0.02240. A separate 64-epoch old-opening fit (30.9 s) agrees on
38/40 training decisions and 8/16 held-out decisions. Matching that different
action does not preserve the old count probabilities. The subsequent exact-label
fit (32 epochs, 19.8 s) reduces mean count NLL from 45.44/55.10/28.42 to
17.41/13.34/23.79, but gets only 2/56 exact counts right: calibration remains poor.
Frozen-call first/last NLLs are reported together, not as extraction quality:

| Document | Load first / last | Fitted first / last |
|---|---:|---:|
| fit 0 | 4.063 / 150.574 | 1.775 / 49.235 |
| fit 1 | 3.692 / 167.720 | 1.746 / 30.744 |
| held out 2 | 3.534 / 98.518 | 6.305 / 13.197 |

Held-out first-call NLL gets worse. No post-change first/last fact F1 or circuit
gold likelihood, uncertainty interval, growth-free comparison, or full GPU
update/extraction timing was measured here; these fits are not deployment evidence.
The focused CPU checks passed: 40 tests before the FP64 correction, then six
count tests including the positive-level regression. They cover numerical
gradients, exact labels, empty birth intervals and document separation. The
full Rust loader reports 25 initialized count tensors and seven retired tensors.

## Covered-state calibration repair

The original 56 startup examples had **no zero-count labels**; their smallest
missing counts were 7/7/3. The label and legal MAP read were correct, but the
readout had not learned the covered case. Occupancy also counts repeated slots:
one covered 147-slot state had occupied mass 57.53 for 34 labelled facts. Its
retained forward posterior had mode 67 and P(0) = 8.29e-21; the poorly fitted
residual reduced P(0) further to 5.25e-52. This is a bad learned law, not a reason
to add an opening cap or change the fixed missing-fact label.

The repaired corpus includes the original 56 reads plus all 64 calls of three
new whole trajectories (17/22/25 calls). Forty-four labels exceed their remaining
room and stay unknown; two further known-zero reads have a degenerate count law. The other
74 examples include 13 covered states with room left. All three documents are
used for calibration here, not as held-out validation.

Fitting only the six count-readout tensors for 599 Adam updates took 23.3 CPU
seconds. Exact-count agreement changed from 2/74 to 73/74 and mean NLL from
36.16078 to 0.05647. All 13 covered reads now choose zero:

| Document | Covered canvases | Modes before | Modes after |
|---|---|---|---|
| 0 | 147, 217, 255 | 70, 38, 1 | 0, 0, 0 |
| 1 | 144, 182, 212, 233, 253 | 38, 30, 21, 20, 3 | all 0 |
| 2 | 33, 147, 185, 215, 236 | 114, 38, 30, 21, 20 | all 0 |

P(0) on these frozen covered reads is at least 0.998451 after fitting.
Document-memory, pooling, prior and value-basis tensors remain unchanged;
the clock and stop heads need no memory refit. No post-refit rollout or
extraction-quality measurement was made.

`python -m dre.testing.count_fit` keeps this procedure reproducible. It rejects
corpora without a supported zero-count label **with room left**, fits the
readout alone, reports the before/after covered laws, and exports no overlay
if a covered training state still chooses births. This is an initialization
check, not a decoder rule or evidence of generalisation. Eight focused count
tests pass, including the missing-covered-label and unchanged-memory regressions.

## Checkpoint names

Retained pool, prior and value-basis names and shapes do not change. Removed
Python parameters are `count.count_gates` and
`count.count_{first,second,output}.{weight,bias}`; their Rust names have the
`denoiser.` prefix and are explicitly retired by the loader. New parameters are
`count.document_memory.initial_state`,
`count.document_memory.scalar_lifts.{0..6}.{weight,bias}`,
`count.document_memory.recurrent.{weight_ih,weight_hh,bias_ih,bias_hh}` and
`count.count_readout_{first,second,output}.{weight,bias}`. All belong to
`parameter_kinds`'s `auxiliary` group. New optimizer entries start fresh; retained
entries keep their moments in the combined checkpoint migration.
