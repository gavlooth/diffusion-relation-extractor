# Held-value choice

One learned decision before the content draw replaces H163's fixed surprise ranking and H172's separate late reopening output, labels and write. The legal choices per slot are leave alone, its held subject fields, its held object fields and its held whole fact. Supplied fields never move. Duplicate groups enter once. The last call still completes hidden fields, and still offers held unsupplied values to revision.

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

On a fully labelled document, test each legal removal against complete paired endpoint aliases of each labelled fact. All tied smallest repairs are right. Already compatible held values label leave alone. A held EMPTY labels leave alone if the frozen document can already cover the labelled facts, otherwise its whole-fact group. Impossible repairs and partial inventories provide no label. The loss is negative log total probability of the right choices. The training objective uses pre-draw records from own rollouts and forward-corrupted states; there is no gold-dependent extraction path (D4, D6).

The circuit draws replacements and supplies every probability (D8). `accepts_retry` remains the next hand-made rule: a different finite replacement must have higher probability than the old event, beyond its unchanged FP32-derived resolution.

**Extra adaptations to S1/S2.** The policy MLP, slot/document memories and legal fact-field groups are task additions, not paper mechanisms. Multiple slots can now choose a group on one call. All selected groups are released together for one exact joint draw; each accepted group's old/new event is compared under that same released condition and normalizer. This is not a guarantee that the accepted union improves its joint probability under a shared latent. The evaluator measures its exact union interaction separately, without changing any decision. Source pointers, soft masking, corrupted-state likelihood, cross-slot reads and terminal circuit readout are unchanged (D1–D10; [contract](soft_diffusion.md), S1 arXiv:2510.17206 and S2 arXiv:2610.25723).

## Measured start-up fit and cost

DGX CPU, two threads, 20 GB process memory limit: final network at 16 slots took 0.0132 s forward and 0.0827 s backward; at 256 slots, 0.0987 s and 0.2514 s. Peak process RSS was 0.652 GB. These component measurements overlapped a short CPU fit; they are not whole-update or hardest-batch GPU timings.

A 120.3 s fit on the three recorded reference documents at calls 12 and 25 gave 448/510 → 509/510 matching choices, including 1/13 → 13/13 of H163's selected groups. It made one extra proposal on those records. The historical H172 trace contained five late reopening decisions affecting six fields; a before-draw action cannot reproduce their timing. Historical slot-GRU/document-state snapshots were unavailable: this fit used their initial vectors and the saved content-pass slot vectors beside the exact logged pre-revision held values. It measures warm-start decision agreement, not current-checkpoint parity or held-out quality.

The fitted overlay is `~/dre-scratch/held-value-choice/revision-overlay.pt`. `dre.extract.run --overlay FILE [FILE ...]` accepts flat full-model parameter names or `{'state': ...}`, only for parameters reported initialized by the frozen Rust load, with exact shapes. Reports and tuple manifests include overlay file SHA256s.

## Checkpoints and checks

Retired Python parameters: `keep.reopen_output.weight`, `keep.reopen_output.bias`; their Rust names have prefix `denoiser.keep_network.`. Added parameters have prefix `revision.`; every retained parameter keeps its name and shape. A restart needs the fitted revision overlay and parameter-name optimizer migration, not positional optimizer loading.

Focused DGX checks cover tied labels, supplied values, EMPTY coverage, paired aliases, partial inventories, lone-endpoint/returned inputs, small-case parameter gradients, document isolation, and exact simultaneous circuit-event probabilities. The cost command for the pause window is:

```sh
cd ~/dre-scratch/held-value-choice/src
OMP_NUM_THREADS=2 DRE_REVISION_GPU=1 ~/dre-scratch/dre-venv/bin/python -m pytest -q -s tests/dre/head/test_revision_timing.py
```
