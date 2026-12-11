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

On a fully labelled document, test each legal removal against complete paired endpoint aliases of each labelled fact. The smallest repairs to each repairable slot are alternative correct choices for the document's single retry. If every known slot can be left alone, leaving the document alone is correct. A held EMPTY can be left alone if the frozen document can already cover the labelled facts; otherwise its whole-fact group is a repair. Impossible repairs and partial inventories provide no label. The loss is negative log total probability of the correct choices under one distribution per document-call, including one leave-alone action. The objective uses pre-draw records from own rollouts and forward-corrupted states; there is no gold-dependent extraction path (D4, D6).

Only the selected scope is released before sampling. The circuit supplies both probabilities under that same condition (D8). A different finite replacement is kept only if the selected scope's joint event improves above the FP32 partition resolution. Other slots and supplied fields stay held. An EMPTY replacement does not hold endpoints, and a replacement for a previously closed EMPTY does not add endpoint commitments.

**Extra adaptations to S1/S2.** The policy MLP, slot/document memories and legal fact-field groups are task additions, not paper mechanisms. The one-scope limit and acceptance follow the final Rust extractor (`4706ac68^:rust/src/extract/coupled.rs`); a learned score replaces its fixed per-field surprise ranking. The pre-draw choice replaces H172's separate late reopening output, labels and write. Source pointers, soft masking, corrupted-state likelihood, cross-slot reads and terminal circuit readout are unchanged (D1–D11; [contract](soft_diffusion.md), S1 arXiv:2510.17206 and S2 arXiv:2610.25723).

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
