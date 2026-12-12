# Plan: the model moves to Python with PyTorch

Owner, 2026-12-10: "we cannot avoid python ... i think we switch to pytorch to help ourselves"; "you can use the current repo but you have to move rust on the side"; "write the plan, but fold the changes, like the newest things we wanted to the encoder then we can speak about the grassman and the sparse layers"; "i meant about the networks too thta are going to replace parts of the head".

The Python model, extraction and training update are implemented, including the relay-free 30-block encoder, GHC, H174/H176, learned parts 1–5 and recovery from failed allocations. Rust-only sources, build/deployment tools and their documents are removed; the documents are preserved in [mechanism history](references/soft_diffusion.md#history-rust-build-retirement). End-to-end speed work remains open. Component checks and startup fits do not establish healthy refinement.

## Why the move

- The gradient fault of the Rust build is in the GPU library: a merged kernel writes its output over an input that is still needed. With that in-place writing off, 0 of 160 recomputed gradients were wrong; with it on, 139 of 150 (branch `fault-hunt`, `380022b`). Even the gradients that looked right differed by 0.2 to 0.4%. Training up to update 12436 very likely used slightly wrong gradients throughout.
- The Rust build has 81 hand-written GPU kernels and 17 files with hand-written backward passes. Most exist for speed and memory. In PyTorch they start as ordinary operations with automatic gradients, each checked by PyTorch's gradient checker.
- The architecture is still changing. A change that takes a 1 to 15 minute build in Rust runs at once in Python.

## Starting facts

| fact | value | source |
|---|---|---|
| last trained state | `slot-born-v28-h172`, snapshot 12400, resume state 12436 | kept on dgx |
| quality of 12400, three documents | 26 right, 40 wrong; F1 6.7% first call, 34.2% last call; 418 s | run's own row, repeated on 2026-12-10 |
| PyTorch on dgx | 2.14.1 with CUDA 13.0 on the GB10 | Python tensor, extraction and update checks completed |
| training data | 126 JSONL files, 33 GB, `~/data/dre/relations/prepared` | unchanged |
| tokenizer | SentencePiece model file beside the snapshot | unchanged |
| hardest batches | definitions kept in `slot-born-v28-h172/hardest-batches` | weights deleted, lists kept |
| Rust reference | archived source at the pinned commit; recorded outputs and snapshots stay | `ec0c8248`; final pre-deletion tree `78e1624` |

## Three kinds of part

Every part of the model falls into one kind. The kind decides how it is checked and whether its trained weights come along.

| kind | what it is | how it is checked | trained weights |
|---|---|---|---|
| A | same mathematics as the Rust part | its source's mathematics, a gradient check on small shapes, its own tests; recorded Rust outputs as one sanity check | carried over as a warm start |
| B | new form that contains the old one at load | as A, plus its own tests | carried over, new paths start at zero |
| C | new part with no old counterpart | its own tests; where it replaces a hand-made rule, a first fit to that rule's decisions | none |

Owner, 2026-12-10: "dont over work yourself with exactness on the rust code, it doesnt make sense since the model had pathological issues"; "the weight port is roughly fine as a warm start". So a part is correct when it implements the mathematics of its source paper and reference note, not when it reproduces the Rust numbers. Where the Rust code departs from the paper without a stated reason, the paper is followed and the departure is listed. Recorded Rust outputs are used once per part to catch a plainly wrong formula or a transposed weight; small differences are reported and not chased. The whole model is checked by its result on the three documents lying in the region of the Rust result (26 right, 40 wrong, F1 34% at the last call), not by equal facts.

## Current Python model

### Encoder

| part | kind | note |
|---|---|---|
| embedding, four streams, oHC rotation | A | [oHC](references/ohc.md); retained weights loaded |
| grouped reads and writes (GHC) | B | merged; [group derivation, exact warm start and costs](references/ghc.md) |
| wavelet blocks (5) | A plus inserted blocks | [wavelet](references/wavelet.md); includes two new identity-start blocks |
| n-gram memory blocks (3) | A | reads the gram centred on each token. The paper (arXiv:2605.24869v1 §2.3) reads the gram ending at each token because its model is causal; this encoder reads both directions, so the centred gram is a necessary adaptation; [source note](references/lngram.md) |
| KronLSTM with HOLA blocks (7) | A plus inserted blocks | [KronLSTM/HOLA](references/kron_hola.md); includes two new identity-start blocks |
| MLP blocks (8) | A plus inserted blocks | seven ordinary SwiGlu blocks and the retained double-width final block |
| Grassmann blocks (7) | C | Zhang, arXiv:2512.19428v1, bidirectional and document-local. PyTorch compiles the pair mean; see [Grassmann operator](references/grassmann.md) for the comparison with the fetched kernels (`github.com/Infatoshi/grassmann-flows` at `67efbc1`, MIT). |

The [30-block map](references/encoder_depth.md) keeps the early bank after block 5 and reads the final bank after block 30. Ten inserted blocks start at exactly identity; retained stream mixers keep their trained rotation. Both banks contain source tokens only.

### Relation head

| part | kind | note |
|---|---|---|
| slot state and field embeddings | A | |
| field query | B | merged H174: each field vector is read at its own scale, scalar kinds widened separately; [field-query note](references/field_query.md) |
| two text-reading layers | A | document-masked source-token cross-attention; [call interface](references/head_core_in_python.md) |
| two graph mixers among slots | A | document-local slot attention and feedforward; retained, open point 2 settled |
| Grassmann layer among slots | not ported | owner, 2026-12-10: "grassman on the head is not mandatory, but if you think it is high ROI we can keep it". Measured on the three documents with its output weights set to zero: per trajectory, last call, F1 0.265 to 0.335 (mean 0.304) against 0.301 to 0.313 (mean 0.306) unchanged; chosen output 23 right and 35 wrong against 26 and 40 (F1 0.319 against 0.342). No difference per trajectory; three right facts fewer in the chosen output, on three documents, in a model trained with the layer. Against that: about 800 lines with matrix solves to port and check, 6.5 s per update when it was added, one non-finite update traced to it. The zeroed copy of 12400 is the reference for the head |
| pointer head, span prior, span band | A | |
| circuit: the exact normalised joint over the five fields | A | implemented; [circuit in Python](references/circuit_in_python.md) |
| soft-mask strength, circuit gates, forward exposure weight, feedback from earlier calls | A | protected by the source papers and D3, D4 |
| keep network | A | built in H165 to H173 |
| count and document memory | C | The [document GRU](references/document_memory.md) predicts the missing-count distribution. Its mode sets the initial number of slots. |
| opening actions and level clock | C | The [joint decision](references/level_clock_and_stop.md) applies once a row has slots. The [H182 sampling rate](../experiments/results/H182-stop-probe-gpu-budget.md) still needs a cost estimate across realized comparisons. |
| choice of a held value to try again | C | part 5 merged; [held-value choice](references/held_value_choice.md); circuit comparison still decides whether a replacement is accepted |
| same-entity linker | B | merged H176; [linker inputs](references/linker_inputs.md) |

### Training and extraction

| part | kind | note |
|---|---|---|
| forward corruption, likelihood objective, own-trajectory rollouts, keep fit | A | |
| optimiser groups, the circuit's separate momentum, learning-rate schedule | A | |
| reverse process, coupled trajectories, final selection of facts | A | its own random draws; Rust extraction is itself not repeatable from run to run |
| data reading, tokenising, batch building | A | tokens compared with the Rust tokenizer on a sample of every dataset |
| microbatch splitting and memory recovery after a failed allocation | implemented | a failed pre-optimizer attempt is discarded and retried with smaller physical microbatches and restored random state; a refusal in a single-document microbatch, or a shared refusal with no smaller plan, stops the run without saving past the refused batch. Nonfinite values and partially applied optimizer steps are not retried; [implementation](../dre/train/update.py) |
| scoring and experiment tools | stay in Bun | the Python extraction writes the same trace files, so the tools keep working |

## Circuit

- Implemented with ordinary log-space operations and automatic gradients, with recorded-output, small-case exact-enumeration and gradient checks; see [the circuit reference](references/circuit_in_python.md).
- Likelihood emissions and range updates use checkpointed tiles to limit retained intermediates. Whole-update memory recovery is also implemented; neither changes the normalized joint.
- End-to-end speed and largest-batch memory remain work on the combined build. A custom kernel is written only for an operation that timing shows does not fit. Each kernel keeps its ordinary-operation version as its test.

## Step status

| Step | Status | What is done; what remains |
|---|---|---|
| 0. Reference material | Done | Snapshot 12400 weights, encoder inputs/outputs, denoiser calls 0/12/25 and extraction decisions are recorded. The zeroed head-Grassmann copy is the head warm-start reference. |
| 1. Skeleton | Done | Python package, `uv` environment, recorded-part comparisons and gradient-check helpers are in use. Real dgx tensor work has completed. |
| 2. Data | Done | Reader, tokenizer and batch replay: equal token IDs on 1,960 documents from all 49 training files; equal document rows on the first 20 batches after 12400, 316 logged updates and the hardest-batch lists. |
| 3. Encoder | Done | Relay-free Grassmann cutover, 30-block growth and grouped mixer are merged. The encoder has 99,528,022 parameters; [depth map](references/encoder_depth.md), [GHC checks](references/ghc.md). `python -m dre.testing.encoder_report` builds the grown config and maps retained operators to their original recorded inputs; its two bank rows report intentional drift, not whole-model parity. |
| 4. Circuit | Done; speed open | Exact normalized circuit, automatic gradients, small-case oracles and recorded comparisons are implemented; [reference](references/circuit_in_python.md). Combined-build cost still needs work. |
| 5. Head | Done | Two source reads, two slot mixers, pointers, evidence and circuit inputs are implemented. H174/H176 and learned parts 1–5 are merged; [current call interface](references/head_core_in_python.md). |
| 6. Extraction | Done; refinement defect remains | The shared reverse loop runs the learned opening, clock, stopping and revision paths. The recorded 30-block held-value extraction had first/last F1 0.022727/0.253165 but fixed-target gold log P −0.717861/−4.595952; [evidence and limits](references/held_value_choice.md). This is not a healthy-refinement result or a result for every later combined build. |
| 7. Training update | Done; memory recovery done | Likelihood, own-state training, auxiliary labels, optimizer migration and allocation retries are implemented. Pre-optimizer OOM retries discard the full attempt and split physical microbatches; [update](../dre/train/update.py), [recovery checks](../tests/dre/train/test_oom_recovery.py). Largest-batch timing of earlier builds is not timing of all merged changes. |
| 8. Architecture changes | Done | Detailed status below. Grouped-interface and full-update speed work remains open. |
| 9. Training | Resumed | A Python run is live on dgx. Its measured validation, refinement and cost determine health; startup fits alone do not. |
| 10. Rust deletion | Done | The Rust build and its exclusive tools/documents are removed. Python-needed tokenizer fixtures live in `tests/dre/data/fixtures/`; the Rust-format weight loader, recorded outputs and snapshots stay. Superseded documents, sources and requirements are preserved in [soft-diffusion history](references/soft_diffusion.md#history-rust-build-retirement). Bun protocol and trace-scoring tools remain. |

SentencePiece must be 0.2.1, the release the Rust build uses (0.2.3 splits one tie differently).

### Step 8: individual changes

1. **Grassmann encoder — done.** Attention and summary positions are removed; the [operator](references/grassmann.md) and [grown schedule](references/encoder_depth.md) are implemented.
2. **N-gram memory — settled: centred gram kept.** Owner, 2026-12-11: "what about the n-gram ?" (asked after width was dropped); decision recorded by Main: the paper's gram ends at each token because the paper's model is causal; an encoder sees both directions, so the centred gram stays as a necessary adaptation. The paper-form change was built and tested in `1d635a94` and reverted by `5985ed43`: with weights 12400 it moved the final encoder output by up to 47% of its largest value, and it would have discarded the trained tables' alignment. The remaining difference (the paper's positions without a complete gram still read the projection biases; ours read nothing) is small, affects only document edges and is left as documented in [paper and differences](references/lngram.md). Placement against the paper (layers 2 and 12 of 24, orders 2 and 3, 4-bit routes): ours sit at blocks 3, 15 and 22 of 30, orders 2 and 3, 4-bit routes.
3. **Field query H174 — done.** [Per-field scales and widened scalar reads](references/field_query.md), with the trained read embedded at load.
4. **Linker inputs H176 — done.** [Per-block scales and widened lexical reads](references/linker_inputs.md), preserving loaded probabilities and groups.
5. **Part 1, document/trajectory memory — done.** [GRU count memory](references/document_memory.md) replaces carried previous-call measures and eight signed differences.
6. **Part 2, openings — done.** The [missing-count law](references/document_memory.md) supplies the distribution used in part 4. Its mode sets the initial count and the ordinary count at the machine limit.
7. **Part 3, next level — done.** The [learned clock](references/level_clock_and_stop.md) replaces fixed halving and keeps FP64 levels positive and strictly decreasing.
8. **Part 4, last-call choice — done.** On populated rows [H185](references/level_clock_and_stop.md) scores finishing, refining and opening jointly. The clock reads the selected number of openings. Forced circuit completion and the separate machine ceiling remain.
9. **Part 5, held-value choice — done.** [One learned legal group choice](references/held_value_choice.md) replaces fixed surprise ranking and the separate late reopening output. The circuit still draws and scores replacements.
10. **GHC — done; speed work open.** [Grouped reads/writes](references/ghc.md) retain oHC and tied-load exactness. CPU component costs are recorded; they are not full GPU training timings.
11. **30-block depth — done.** [Ten inserted identity blocks](references/encoder_depth.md); current operator counts are in the encoder table.
12. **Width 768 — open.** Encoder/head widths remain 640/512; see open point 4.

### Offline decisions and deployment requirements

- **H185 and H186 survived their frozen comparisons.** [Opening counts gave different terminal rewards](../experiments/results/H185-joint-opening-actions.md). [At transfer](../experiments/results/H186-joint-action-transfer.md), the original and joint selectors gave identical draws on 60 trajectories. The five hardest update replays completed. A quality comparison after adaptation remains open.
- **H187 located a failure in the learned opening scores.** At checkpoint 13076 the selector opened one slot on 32 of 60 first calls. [Restoring the action weights](../experiments/results/H187-action-attribution.md) raised first/last F1 from 6.64/10.46% to 11.55/31.15%, with 333 false positives and 10 capacity exits. The count-dependent projections account for most of the recovery. The cause of their drift during training remains open.
- **H188 survived the frozen comparison.** [Use the learned count while there are no slots](initial_slot_count.md), then give the joint action network the populated state. At 13076, [first/last F1](../experiments/results/H188-initial-slot-count.md) rose from 6.64/10.46% to 11.55/22.69%. The final gain was 12.23 points [4.89, 20.75] at 11.49 extra seconds per 15 documents. Wrong predictions rose from 18 to 94. Refinement after growth added only 0.29 points [−0.62, 1.35].
- **H189 was killed.** [Filtering historical comparison labels](../experiments/results/H189-populated-action-probes.json) gave a first-call share change of −16.67 points [−41.67, 0]. Only two known labels came from empty rows. No evidence supports a change to the comparison rate. The training benefit of routing and the cost per realized comparison remain unknown.
- **H190 was incomplete.** [The timing breakdown](../experiments/results/H190-continuation-on-shared-states.md) explains 139 of 151 extra seconds per update through longer model trajectories. In the first five documents, the term shared across opening counts explained most extra decisions to continue. Only six of 60 planned trajectories finished in the CPU check. The monitor stopped training after 13174 took 632.51 seconds.
- **H191 did not recover recall.** [The earlier separate rule with 13175 weights](../experiments/results/H191-separate-count-and-stop.md) took 478 fewer calls but recovered three fewer facts [−15, +7]. First/last F1 was 14.63/21.79% versus 14.63/22.93% for joint decisions. Most trajectories resumed activity after an inactive call. Restoring the earlier equations alone leaves the long trajectories unresolved.
- **H192 supplied additional stop labels.** [The second comparison](../experiments/results/H192-next-stop-label.md) changed F1 on 10 of 15 documents [6, 13] for 0.302 s per eligible extra suffix. Train both decisions with equal shares of the original weight. Quality after adaptation remains unknown.
- **H181 survived.** The scoring-slot floor projects recovery of 530 complete-inventory facts within capacity. The current build still needs GPU measurements of the added keyed circuit work, update time and peak memory. [H181 decision](../experiments/ledger/H181-complete-inventory-scoring-slots.json)
- **H182 survived.** The calibration projects 3.41 seconds per update for stop probes against the 6.37-second allowance. The four frozen newer updates average a projected 7.03 seconds per update. Measure probe cost on the current build, including replay and backward, and confirm the average on a comparable update mix. [H182 decision](../experiments/ledger/H182-stop-probe-gpu-budget.json)
- **H183 was killed.** Older role proposals increased held-out revision-choice loss against both controls. [H183 decision](../experiments/ledger/H183-older-role-proposal-evidence.json)

Before a training launch with H181 and H182, replay the corpus-scanned hardest batches without dropping documents, compare update time and peak GPU memory with the previous build on those batches, and record the launch note. It identifies the first comparable validation row and time to reach it. Report first- and last-call quality, fixed and rematched gold likelihood, and the growth-free pair together.

## What stays as it is

- Properties D1 to D10 of `docs/references/soft_diffusion.md`. Each is checked separately in the Python build: training on corrupted states, soft inputs that can be revised, communication between slots, output only through the circuit.
- The rules of `.agents/learned-parts/PLAN.md` for parts 1 to 5: a part deletes the rule it replaces in the same change; labels are fixed functions of the state and the labelled facts; no hidden layer is narrower than what it reads.
- The parts that plan keeps: the last call's forced completion, facts and scores from the circuit, hard ontology rules, slot count 256 and span width 28.

## The encoder as the owner reads it

Owner, 2026-12-10: "the encoder, the way i read it needs the kronlstm+hola + grassman (complementary) and maybe some suitable sparse attention + the wavelet, ohc (hyperconections) and we are going to add ghc from the paper Grouped Hyper-Connections".

| part | today | in the owner's reading |
|---|---|---|
| KronLSTM with HOLA | 7 blocks | yes |
| Grassmann | 7 blocks | yes, complementary to KronLSTM |
| wavelet | 5 blocks | yes |
| attention | removed from the encoder | "maybe some suitable sparse attention"; Grassmann replacement decided below |
| stream mixer (oHC) | around every block | yes |
| grouped read and write (GHC) | merged for independently grouped operators | [reference and measured cost](references/ghc.md) |
| n-gram memory | 3 blocks | yes (owner, 2026-12-10: "the lngram is in my list") |
| MLP | 8 blocks | "for sure the feedforward was nessesary i think, but you have to evaluate that"; retained |

GHC: Li et al., *GHC: Expanding Residual Interfaces in Hyper-Connections*, arXiv:2611.31350v1 (23 Nov 2026), §4.1 Eq. (5) to (8), §4.4 Eq. (9) and (11).

The merged [GHC implementation](references/ghc.md) gives wavelet 10 groups, bidirectional KronLSTM/HOLA 8, ordinary SwiGlu 12 and terminal SwiGlu 24 at width 640. Grassmann and n-gram memory stay at one group because their nonlinear operations couple the proposed partitions.

The trained oHC rotation, sigmoid gates and trainable first read remain. The paper's signed gates are not substituted; its Eq. (11) calibration applies only to added predictor directions. Tied group predictors preserve the loaded function exactly. This is the documented oHC/GHC combination, not the paper's tested identity-stream form. It adds 3,976,224 parameters; its projection overhead is part of the open speed work.

## Open points for the owner

1. **Grassmann. Decided.** Owner, 2026-12-10: "i think if the contribution of longofrmer is not very big we should just replace it". Measured with the Python model on the three documents, weights of 12400, each kind of encoder block switched off in turn (right / wrong / F1 at the last call; baseline 26 / 39 / 0.344): local attention (1 block) 26 / 33 / 0.359; attention with summary positions (4 blocks) 19 / 39 / 0.264; n-gram memory (3) 24 / 44 / 0.312; feedforward (4) 2 / 10 / 0.041.
   - The five replacement Grassmann operators start at zero output and reuse the trained source stream mixers. Together with two inserted Grassmann blocks, the grown model has seven. The former one local and four local-with-summary encoder attention blocks are retired.
   - The 16 summary positions are removed from the encoder, second text read and count pool. The initial integrated cutover had F1 0.023 first call and 0.276 last (20 right, 39 wrong, 66 missed), but fixed-target gold log probability fell from −0.718 to −1.756. Later held-value measurements are in [their own note](references/held_value_choice.md); neither establishes recovered refinement.
   - In the head: not ported (see the head table).
   - Owner, 2026-12-10: "remove the attention in favor of the grassman also the summary positions keep of course kronlstm+hola". All five trained KronLSTM/HOLA blocks remain, with two more inserted by growth. At snapshot 12400, switching the original five off lowered final-call F1 from 0.344 to 0.067 on the same three documents.
2. **The head's text-reading layers and mixers — settled, implemented.** The head keeps two decoder blocks: source-token cross-attention, attention among a document's slots, then feedforward. The graph mixers contain the head's feedforward layers and the direct reads of specific other slots; [call interface](references/head_core_in_python.md).
3. **Starting weights — settled, implemented.** Snapshot 12400 supplies the retained weights. New paths initialize separately, with fitted learned-part parameters loaded where available; optimizer migration is by parameter name. The alternative of a pretrained encoder with a fresh head is not the selected build and was not measured.
4. **Width — closed, unchanged.** Owner, 2026-12-11: "no need to increase width for now"; "ok leave it like that, it should be fine". The encoder stays 640 and the head 512; a single-width alignment at 640 was considered and not done (the trained 512-wide head weights would no longer load exactly, and the fitted learned parts and the linker would grow).
5. **Depth — settled, implemented.** Owner, 2026-12-10: "add 1 more wavelet at least"; "do the warm start it is fine". The 30-block schedule is `GWNKFKFGWFKFGWNKFKGGWNKFKGFGWF`, at the retained widths. The early bank stays after block 5, the final double-width feedforward stays last, and the final bank is after block 30. The [block map](references/encoder_depth.md) identifies all ten inserted identity blocks.

## Where things live

| what | where |
|---|---|
| Python model | `dre/` (`encoder/`, `head/`, `circuit/`, `data/`, `train/`, `extract/`) |
| batch layout shared by every block | `dre/layout.py` |
| comparison with recorded Rust outputs, gradient checks | `dre/testing/` |
| Python tests of the model | `tests/dre/` |
| recorded Rust outputs, on dgx | `~/dre-scratch/reference/12400/` (`weights.safetensors`, `cases/<part>/<case>.safetensors` and `.json`) |
| Python environment, on dgx | `~/dre-scratch/dre-venv` |
| Historical Rust source | Git commits `ec0c8248` (reference) and `78e1624` (last tree before deletion); Rust paths in provenance comments refer to those trees, not a runtime dependency |

## Remaining work

Combined-build speed and largest-batch memory work remain open. Training quality still needs measured first/last and growth-free refinement evidence under D9; an implemented reverse process or a successful component fit is not that evidence.
