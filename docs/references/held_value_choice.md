# Held-value choice

One learned decision per document and call can retry held values before the content draw. Across slots, the policy picks the legal scope with the largest positive logit difference from leaving its slot alone. The scopes are a slot's held subject pair, object pair or whole fact; duplicate scopes enter once, and supplied values never move. Leaving the document alone wins if no scope has a positive difference. The last call still offers held unsupplied values to revision and completes hidden fields.

## Inputs and size

The policy reads explicit held relation text, subject/object span means, four boundary-token vectors (including lone endpoints), the slot vector, the previous returned relation and spans, the slot keep memory, and `PreparedCall.document_memory`. Missing values have zero vectors and presence flags, never invented sampled content. Previous attempted fields, acceptance, keep decisions, noise level and log call enter separately widened scalar kinds. Inputs are detached, as for keep; the document memory never enters the denoiser or circuit (D3).

At head/slot/document widths 512:

| Part | Shape | Parameters |
|---|---|---:|
| Role-specific content transforms | eleven independent 512 → 512, then sum | 2,889,216 |
| Vector normalisations | thirteen independent width-512 blocks | 6,656 |
| Scalar lifts | kinds 15, 12, 1, 1 → 15 → 15 | 1,455 |
| Shared first and second layers | 1596 → 1596, twice | 5,097,624 |
| Choices | 1596 → 4 | 6,388 |
| Total | raw input 6685; shared fusion 512 + 512 + 512 + 60 | 8,001,339 |

Every hidden transform is at least as wide as what it reads. Role-specific transforms and explicit held/supplied flags distinguish subject/object groups; one trunk scores all groups.

## Label and transition

For revision, freeze the document's held values, including supplied fields. Match slots one to one with distinct labelled facts whose relation and paired aliases agree. An EMPTY slot covers no fact; a hidden slot can cover any fact that fits its shown values.

Compare every legal release with leaving the document alone. Releasing one slot can add at most one fact to the maximum coverage; all scopes that add one get credit, and no scope that ties leave does. For example, releasing either of two complete copies may make room for an uncovered fact. The loss is still the negative log total probability of the correct choices under one distribution per document-call, including one leave action. The objective uses pre-draw records from own rollouts and forward-corrupted states. Partial inventories give no label (D4, D6).

Only the selected scope is released before sampling. The circuit supplies both probabilities under that same condition (D8). A different finite replacement is kept only if the selected scope's joint event improves above the FP32 partition resolution. Other slots and supplied fields stay held. An EMPTY replacement does not hold endpoints, and a replacement for a previously closed EMPTY does not add endpoint commitments.

**Extra adaptations to S1/S2.** The policy MLP, slot/document memories and legal fact-field groups are task additions, not paper mechanisms. The one-scope limit and acceptance follow the final Rust extractor (`4706ac68^:rust/src/extract/coupled.rs`); a learned score replaces its fixed per-field surprise ranking. The pre-draw choice replaces H172's separate late reopening output, labels and write. Source pointers, soft masking, corrupted-state likelihood, cross-slot reads and terminal circuit readout are unchanged (D1–D11; [contract](soft_diffusion.md), S1 arXiv:2510.17206 and S2 arXiv:2610.25723).

## Joint keep labels

For keep, freeze the draw as well as the held values. Assign at most one distinct fact to each open slot. Among assignments with maximum coverage, first preserve as many already complete gold matches as possible, then keep as many offered units as possible. An offered role gets credit only through the same mention alias as any held side. An offered EMPTY can close a slot only if all facts still fit; such closures are accepted together on slots not needed by the assignment.

Interchangeable assignments are not permanently labelled differently. Among structurally tied choices, use the whole commit vector with the lowest current unit and ranked-prefix set loss. This is an extra adaptation to S2 Algorithm 3: summing probability over all distinct acceptable commit vectors would require tracking an exponentially large set, whereas the lowest-loss vector can be found with one weighted assignment. The label uses the detached scores on the frozen call, not the keep decision that happened to be taken. The unit and set heads train on the selected mask and its subsets respectively. Any subset of the chosen commits still admits the same assignment.

This is structural supervision, not a finished-answer value estimate. It does not award retries or repeated commits for their own sake, and a release that improves feasible coverage need not produce a successful redraw.

## Saved-call label and cost comparison

The three `baseline-full-{0,1,2}.pt` files in `~/dre-scratch/clock-and-stop/` held 56 pre-call states. The accepted revision scopes changed on 46 states, and leave changed on two. Of 4,040 legal scope labels, 1,376 changed (1,143 newly positive; 233 no longer positive). The original audit tally reproduced: 425 complete slots matched exactly one gold identity, 211 were copies beyond the first, and whole release increased coverage in 355 of the 425.

The snapshots did not include keep proposals. The historical CPU replay used their recorded openings, hold states, RNGs and the step-12400 reference weights; all 53 ordinary calls reproduced their recorded commit counts. For this comparison the historical five-field offers, log masses and logits were projected to relation and whole-role units, and only recorded prefixes that were already unions of whole offered units were compared. On those proposals, 234/1,812 keep unit labels changed (213 lost; 21 gained), on 201/965 offered slots across 43/53 calls. The set comparison changed 171/1,467 prefixes. The sole previous positive EMPTY among 29 offers stayed positive; the simultaneous-closure conflict is exercised by a regression test. The projection is not a replay of the current pair-confidence head or a measurement of output quality.

DGX Spark, one CPU thread: host compatibility and matching only, excluding denoiser and device transfer. These are document-calls at each trajectory's largest saved shape.

| Slots × facts | Revision median / p95 | Keep median / p95 |
|---|---:|---:|
| 49 × 34 | 1.31 / 1.65 ms | 1.75 / 2.57 ms |
| 46 × 29 | 1.29 / 1.46 ms | 1.52 / 1.78 ms |
| 50 × 23 | 1.03 / 1.15 ms | 0.88 / 1.39 ms |

Revision uses one maximum match and alternating reachability, not a new match per scope. Keep uses one weighted assignment over the compatible slot-by-fact matrix, plus a cardinality check when an EMPTY closure could be feasible. The pre-build dense random 256 × 256 assignment probe alone took 69.6 ms median and about 0.56 MB temporary allocation; it is not a training-step measurement. No model calls are added to either training path.

## Measured start-up fit and cost

DGX CPU, two threads, 20 GB process memory limit: final network at 16 slots took 0.0132 s forward and 0.0827 s backward; at 256 slots, 0.0987 s and 0.2514 s. Peak process RSS was 0.652 GB. These component measurements overlapped a short CPU fit.

A 120.3 s fit on the three recorded reference documents at calls 12 and 25 gave 448/510 → 509/510 matching choices, including 1/13 → 13/13 of H163's selected groups. It made one extra proposal on those records.

The historical H172 trace contained five late reopening decisions affecting six fields; a before-draw action cannot reproduce their timing. Historical slot-GRU/document-state snapshots were unavailable: this fit used their initial vectors and the saved content-pass slot vectors beside the exact logged pre-revision held values. It measures warm-start decision agreement, not current-checkpoint parity or held-out quality.

The fitted overlay is `~/dre-scratch/held-value-choice/revision-overlay.pt`. `dre.extract.run --overlay FILE [FILE ...]` accepts flat full-model parameter names or `{'state': ...}`, only for parameters reported initialized by the frozen Rust load, with exact shapes. Reports and tuple manifests include overlay file SHA256s.

The current-window GPU component check passed at these shapes (seconds, decimal MB):

| Slots | Forward | Backward | Peak allocated | Peak reserved |
|---:|---:|---:|---:|---:|
| 16 | 0.00204 | 0.04931 | 133.68 | 134.22 |
| 256 | 0.00503 | 0.00860 | 154.41 | 169.87 |
| 2816 (11 × 256) | 0.03128 | 0.03421 | 519.69 | 627.05 |

This measures the selector, not a whole hardest-batch training update.

## Earlier offered role pairs (H183)

A frozen step-12745 CPU probe captured one trajectory through the first six calls or earlier natural completion on each of four short trusted validation documents. A role pair had history when both endpoints had been offered together before the current pair became held. Gold labels used the existing document-wide coverage target. History was available in 64 of 274 legal slot-role-call events, with seven agreements and 57 disagreements. Forced draws of held pairs were excluded.

In leave-one-document-out scoring of legal revision choices, signed history raised mean choice NLL by 0.00892 nats, paired 95% interval [0.00177, 0.01329], against the calibrated selector margins. Against a calibration with history presence only, it raised NLL by 0.00406 [0.00113, 0.00577]. Wrong choices rose by 8.33 points [0, 25] against either comparison. DGX captured all four prefixes in 38.07 s and 3037 MiB peak process RSS with a bank encoded from the exact checkpoint. Both registered comparisons were killed, and the selector inputs stayed as documented above. The intervals cover these documents. [H183 result](../../experiments/results/H183-older-role-proposal-evidence.json)

## Historical extraction with multiple retries per call

Before limiting revision to one scope per document-call, one extraction used the frozen 30-block model, weights 12400, the fitted revision overlay, three reference documents and four trajectories per document. No old/new comparison was run.

| Readout | Right / wrong / missed | F1 | Fixed-target gold log P |
|---|---:|---:|---:|
| First call | 1 / 1 / 85 | 0.022727 | −0.717861 |
| Last call | 20 / 52 / 66 | 0.253165 | −4.595952 |
| Growth-free earlier call | 19 / 54 / 67 | 0.238994 | not retained |

First-to-last F1 gain was 0.230437, with document-bootstrap 95% interval [0.048718, 0.326531]. The growth-free F1 gain was 0.014171 [−0.006803, 0.024880], not separated from zero on these three documents. **The fixed-target likelihood decline is a refinement defect**, despite the higher final F1.

The report's re-matched means were −0.717861 over three first-call facts and −11.737873 over 86 last-call facts; moved-target counts were 0 and 85. These are different target sets, not the same-target re-matching required by D9. The saved report does not retain the fact-level scores needed to repair that signature without new model calls.

Calls per document were 18, 18 and 19; all stopped naturally. Total evaluator wall time, including gold and interaction diagnostics, was 142.10 s; peak GPU allocation/reservation was 1.107/6.189 GB.

There were 23 proposed groups and 13 acceptances. One document-call accepted multiple groups: its union log-probability gain was 5.868927, below the sum of individual gains 5.985901 but still positive. Its new union probability was not below the product of its marginal event probabilities.

Source: `~/dre-scratch/held-value-choice/held-value-choice-30.json`; overlay SHA256 `26aa54c638adfa28dbcc17a36e9b279598ffa37ad8d85f7fd2d7c5d484671552`. No further comparison, real-label adaptation fit, or whole hardest-batch training replay was run.


## Checkpoints and checks

Retired Python parameters: `keep.reopen_output.weight`, `keep.reopen_output.bias`; their Rust names have prefix `denoiser.keep_network.`. Added parameters have prefix `revision.`; every retained parameter keeps its name and shape. A restart needs the fitted revision overlay and parameter-name optimizer migration, not positional optimizer loading.

DGX checks passed: 18 focused label/keep checks; 10 final revision/union-oracle checks; three overlay/report/circuit checks; caller document-isolation checks; the short recorded fit; and the GPU component check. They cover tied labels, supplied values, EMPTY coverage, paired aliases, partial inventories, lone-endpoint/returned inputs, small-case parameter gradients, document isolation, exact circuit events, and initialized-only overlay loading.

## Historical slot-local targets

The previous revision target:

> On a fully labelled document, test each legal removal against complete paired endpoint aliases of each labelled fact. The smallest repairs to each repairable slot are alternative correct choices for the document's single retry. If every known slot can be left alone, leaving the document alone is correct. A held EMPTY can be left alone if the frozen document can already cover the labelled facts; otherwise its whole-fact group is a repair. Impossible repairs and partial inventories provide no label. The loss is negative log total probability of the correct choices under one distribution per document-call, including one leave-alone action. The objective uses pre-draw records from own rollouts and forward-corrupted states; there is no gold-dependent extraction path (D4, D6).

The previous keep target, from [H169](../../experiments/ledger/H169-keep-labels-that-do-not-depend-on-the-keep-decision.json) (2026-12-09; H165 and H168 precede it in the [diffusion history](soft_diffusion.md#history--keep-labels-graded-by-the-calls-decisions)):

> A non-EMPTY proposal set is right together when its drawn values and the held values agree with one labelled fact, using the same mention alias for both endpoints of a role. Take the right-together set with the most proposals, then the greater sum of their individual log probabilities (floored in `f32`), then the smaller mask. A proposal is labelled right if it is in that set, regardless of what the network keeps on the call. Held values that agree with no labelled fact make every offered proposal wrong.
>
> An offered EMPTY relation is right when every distinct labelled fact still fits one to one on the document's other open slots under their held values. Duplicated slots do not cover a fact twice; closed slots cover none. The label is independent of the keep decision.
>
> A partly labelled document gives no example. Its right draws could be labelled and its wrong ones could not, and only judgements where both labels are possible keep a positive logit meaning more likely right than wrong.

Those labels were checked separately for each slot, so multiple copies could all be positive and multiple individually valid EMPTY closures could be jointly invalid.
