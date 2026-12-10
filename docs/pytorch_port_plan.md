# Plan: the model moves to Python with PyTorch

Owner, 2026-12-10: "we cannot avoid python ... i think we switch to pytorch to help ourselves"; "you can use the current repo but you have to move rust on the side"; "write the plan, but fold the changes, like the newest things we wanted to the encoder then we can speak about the grassman and the sparse layers"; "i meant about the networks too thta are going to replace parts of the head".

The baseline Python model, extraction, one training update, and the relay-free Grassmann encoder cutover are implemented. Sizes and times marked "guess" are not measured.

## Why the move

- The gradient fault of the Rust build is in the GPU library: a merged kernel writes its output over an input that is still needed. With that in-place writing off, 0 of 160 recomputed gradients were wrong; with it on, 139 of 150 (branch `fault-hunt`, `380022b`). Even the gradients that looked right differed by 0.2 to 0.4%. Training up to update 12436 very likely used slightly wrong gradients throughout.
- The Rust build has 81 hand-written GPU kernels and 17 files with hand-written backward passes. Most exist for speed and memory. In PyTorch they start as ordinary operations with automatic gradients, each checked by PyTorch's gradient checker.
- The architecture is still changing. A change that takes a 1 to 15 minute build in Rust runs at once in Python.

## Starting facts

| fact | value | source |
|---|---|---|
| last trained state | `slot-born-v28-h172`, snapshot 12400, resume state 12436 | kept on dgx |
| quality of 12400, three documents | 26 right, 40 wrong; F1 6.7% first call, 34.2% last call; 418 s | run's own row, repeated on 2026-12-10 |
| PyTorch on dgx | 2.14.1 with CUDA 13.0 imports and sees the GB10 | scratch install, no tensor work run yet |
| training data | 126 JSONL files, 33 GB, `~/data/dre/relations/prepared` | unchanged |
| tokenizer | SentencePiece model file beside the snapshot | unchanged |
| hardest batches | definitions kept in `slot-born-v28-h172/hardest-batches` | weights deleted, lists kept |
| Rust reference | builds from `rust/`; forward pass identical on every run | `ec0c8248` |

## Three kinds of part

Every part of the model falls into one kind. The kind decides how it is checked and whether its trained weights come along.

| kind | what it is | how it is checked | trained weights |
|---|---|---|---|
| A | same mathematics as the Rust part | its source's mathematics, a gradient check on small shapes, its own tests; recorded Rust outputs as one sanity check | carried over as a warm start |
| B | new form that contains the old one at load | as A, plus its own tests | carried over, new paths start at zero |
| C | new part with no old counterpart | its own tests; where it replaces a hand-made rule, a first fit to that rule's decisions | none |

Owner, 2026-12-10: "dont over work yourself with exactness on the rust code, it doesnt make sense since the model had pathological issues"; "the weight port is roughly fine as a warm start". So a part is correct when it implements the mathematics of its source paper and reference note, not when it reproduces the Rust numbers. Where the Rust code departs from the paper without a stated reason, the paper is followed and the departure is listed. Recorded Rust outputs are used once per part to catch a plainly wrong formula or a transposed weight; small differences are reported and not chased. The whole model is checked by its result on the three documents lying in the region of the Rust result (26 right, 40 wrong, F1 34% at the last call), not by equal facts.

## The model that gets written

### Encoder

| part | kind | note |
|---|---|---|
| embedding, four streams, stream mixer | A | |
| wavelet blocks (3) | A | |
| n-gram memory blocks (3) | A | reads the gram centred on each token, as the trained model does. The paper (arXiv:2605.24869v1 §2.3) reads the gram ending at each token; that form is change 8.2 |
| KronLSTM with HOLA blocks (5) | A | |
| MLP blocks (4) | A | |
| Grassmann blocks (5) | C | Zhang, arXiv:2512.19428v1, bidirectional and document-local. PyTorch compiles the pair mean; see [Grassmann operator](references/grassmann.md) for the comparison with the fetched kernels (`github.com/Infatoshi/grassmann-flows` at `67efbc1`, MIT). |

### Relation head

| part | kind | note |
|---|---|---|
| slot state and field embeddings | A | |
| field query | A, then B | design H174 (branch `field-query`): each field vector read at its own scale, plain numbers widened by kind; old layers embedded exactly |
| two text-reading layers | A | plain cross-attention; the names "sparse" and "Longformer" are dropped. Open point 2 |
| two graph mixers among slots | A | open point 2 |
| Grassmann layer among slots | not ported | owner, 2026-12-10: "grassman on the head is not mandatory, but if you think it is high ROI we can keep it". Measured on the three documents with its output weights set to zero: per trajectory, last call, F1 0.265 to 0.335 (mean 0.304) against 0.301 to 0.313 (mean 0.306) unchanged; chosen output 23 right and 35 wrong against 26 and 40 (F1 0.319 against 0.342). No difference per trajectory; three right facts fewer in the chosen output, on three documents, in a model trained with the layer. Against that: about 800 lines with matrix solves to port and check, 6.5 s per update when it was added, one non-finite update traced to it. The zeroed copy of 12400 is the reference for the head |
| pointer head, span prior, span band | A | |
| circuit: the exact normalised joint over the five fields | A | the largest risk; see "Circuit" |
| soft-mask strength, circuit gates, forward exposure weight, feedback from earlier calls | A | protected by the source papers and D3, D4 |
| keep network | A | built in H165 to H173 |
| count network | A, then C | part 1 below |
| opening rule, level clock, stop rule, retry of a held value | A, then C | parts 2 to 5 below; each hand-made rule is ported once as a plain function so that the whole extraction can be compared with Rust, then replaced |
| same-entity linker | A, then B | design H176 (branch `linker-inputs`) |

### Training and extraction

| part | kind | note |
|---|---|---|
| forward corruption, likelihood objective, own-trajectory rollouts, keep fit | A | |
| optimiser groups, the circuit's separate momentum, learning-rate schedule | A | |
| reverse process, coupled trajectories, final selection of facts | A | its own random draws; Rust extraction is itself not repeatable from run to run |
| data reading, tokenising, batch building | A | tokens compared with the Rust tokenizer on a sample of every dataset |
| microbatch splitting, memory recovery after a failed allocation | not ported | they exist because of the Rust library's allocator. Rewritten only if the timing on the hardest batches shows the need |
| scoring and experiment tools | stay in Bun | the Python extraction writes the same trace files, so the tools keep working |

## Circuit

- It is written first with ordinary log-space operations and automatic gradients, and checked three ways: against the Rust output, against exact enumeration on small cases, and with the gradient checker.
- Its cost is timed on the hardest batches before anything is built on it, forward and with gradient, seconds and peak memory beside the Rust build's.
- A custom kernel is written only for an operation that the timing shows does not fit. Each kernel keeps its ordinary-operation version as its test.

## Order

Each step ends with a check that is written down before the step starts.

0. **Reference material from Rust.** The last Rust work, kept small:
   - the weights of 12400 written out by name (needed by every part);
   - done: one extraction of the three documents from a copy of 12400 whose slot Grassmann output weights are zero (result in the head table);
   - where it comes cheaply: inputs and outputs of the encoder blocks and of one denoiser call on the three documents, in 32-bit, for the sanity checks; the hand-made rules' decisions per call, as labels for the first fits of parts 1 to 5.
1. **Skeleton.** Package layout, environment (`uv`), the harness that compares a part with its reference, the gradient-check harness. A first real tensor job on the dgx GPU.
2. **Data.** Reader, tokenizer, batches. Check: equal tokens and equal batches on the hardest-batch lists. Done 2026-12-10: token ids equal on 1,960 documents of all 49 training files; the first 20 batches after 12400, 316 logged updates of the run and the hardest batches hold the same documents in the same rows. SentencePiece must be 0.2.1, the release the Rust build uses (0.2.3 splits one tie differently).
3. **Encoder, kind A.** One part at a time. Check at the end: with the weights of 12400 loaded, the three encoder outputs the head reads are close to Rust's on the three documents; the difference is reported. Done 2026-12-10: every block and the three outputs agree with the Rust recording to about one part in a million (32-bit rounding), on three documents one per row and on two documents packed in one row (`python -m dre.testing.encoder_report`). Whole encoder on the GPU, 84,665,520 parameters, forward and backward: 2.7 s at 16 rows of 512 tokens and 4.6 s at 2 rows of 4,096, peak 13.4 GiB.
4. **Circuit.** In parallel with step 3. Cost timing comes first.
5. **Head, kind A.** Check: its own tests; one denoiser call on a recorded state is close to Rust's.
6. **Extraction.** Done: on the same three documents with snapshot 12400, Python F1 was 0.045 first call and 0.344 last, versus 0.067 and 0.342 in Rust. Python fixed-target gold log probability rose from −0.666 to −0.346. The switch-off runs below use the same cohort with gold likelihood disabled.
7. **Training update.** Small-case objective gradient checks pass. The 17-document replay at step 12436 took 168.6 s, peaked at 35.4 GB allocated, and returned a finite loss and gradient norm. The first, matched 16-document microbatch had target NLL 1599.99 in Python and 1593.28 in Rust; the Rust update never completed. The three hardest pinned token, span and fact batches completed with no documents dropped. Python took 43.4, 44.5 and 96.0 s, versus 53.4, 37.0 and 107.9 s in the earlier Rust replays of the same documents at a different checkpoint and slot count. Python peak allocation was 26.8, 26.8 and 30.5 GB; the facts batch reserved 46.2 GB. Its 11 documents contained 15,922 labelled facts, of which 2,816 were placed and 13,106 exceeded the existing 256 slots per document. No training launch.
8. **The changes, one at a time.** Each is its own ledger entry with one critic pass and its cost timed first:
   1. Grassmann in the encoder (after open point 1 is settled).
   2. N-gram memory in the paper's form: the gram ending at each token, and a position without a complete gram still reads the biases. Built and tested (commit `1d635a94`, reverted by `5985ed43` to keep the warm start); with the weights of 12400 it moves the encoder's final output by up to 47% of its largest value, so it is a change to measure, not a detail of the port.
   3. Field query (H174).
   4. Linker inputs (H176).
   5. Part 1: a memory per document and trajectory that the count is read from (draft H177). Deletes the carried measures of the previous call and the eight change inputs.
   6. Part 2: how many slots to open, as an output of that memory. Deletes the cut at half the best expected F1 and the plus-one cap.
   7. Part 3: the next noise level, as an output of that memory. Deletes the fixed halving.
   8. Part 4: when the last call comes. Deletes the rule "a call that added nothing is followed by the last call".
   9. Part 5: one learned choice of which held value to try again. Deletes the fixed ranking and the reopen output of 2026-12-09.
9. **Training resumes**, from the weights of 12400, after a launch note.
10. **Deletion.** `rust/`, the scripts and tools that serve only the Rust build, and the documents that describe it. Superseded text moves to the history section of `docs/references/soft_diffusion.md`. The kept snapshots stay.

Steps 2, 3 and 4 do not depend on each other and are given to separate workers. Step 0 comes before all of them.

## What stays as it is

- Properties D1 to D10 of `docs/references/soft_diffusion.md`. Each is checked separately in the Python build: training on corrupted states, soft inputs that can be revised, communication between slots, output only through the circuit.
- The rules of `.agents/learned-parts/PLAN.md` for parts 1 to 5: a part deletes the rule it replaces in the same change; labels are fixed functions of the state and the labelled facts; no hidden layer is narrower than what it reads.
- The parts that plan keeps: the last call's forced completion, facts and scores from the circuit, hard ontology rules, slot count 256 and span width 28.

## The encoder as the owner reads it

Owner, 2026-12-10: "the encoder, the way i read it needs the kronlstm+hola + grassman (complementary) and maybe some suitable sparse attention + the wavelet, ohc (hyperconections) and we are going to add ghc from the paper Grouped Hyper-Connections".

| part | today | in the owner's reading |
|---|---|---|
| KronLSTM with HOLA | 5 blocks | yes |
| Grassmann | none | yes, complementary to KronLSTM |
| wavelet | 3 blocks | yes |
| attention | 1 local and 4 local with summary positions | "maybe some suitable sparse attention" |
| stream mixer (oHC) | around every block | yes |
| grouped read and write (GHC) | none | to be added |
| n-gram memory | 3 blocks | yes (owner, 2026-12-10: "the lngram is in my list") |
| MLP | 4 blocks | "for sure the feedforward was nessesary i think, but you have to evaluate that"; kept, measured at step 6 |

GHC: Li et al., *GHC: Expanding Residual Interfaces in Hyper-Connections*, arXiv:2611.31350v1 (23 Nov 2026), §4.1 Eq. (5) to (8), §4.4 Eq. (9) and (11).
- Today every block reads one mixture of the four streams and writes one output, scaled per stream. With GHC a block is split into `r` groups along its heads or channels; each group reads its own mixture of the streams, and each stream combines the group outputs with its own weights. The block's inner width and its work stay the same.
- The paper's form keeps the streams unmixed between blocks. Ours mixes them by a rotation (oHC). The paper's Eq. (8) allows any such mixing, but it tested only the unmixed form; rotation with grouped reads and writes is our combination, not a tested one.
- The paper's gates are signed (Eq. 9) and the first block's read is fixed. Ours are sigmoid gates. With our gates kept and every group's weights tied, GHC equals today's mixer exactly, so trained weights load unchanged (kind B). With the paper's signed gates it does not, and that part starts new (kind C). Not decided.
- Groups already present in our blocks: attention heads (10), KronLSTM with HOLA heads per direction, wavelet groups (10), MLP channels. Whether the n-gram memory and the Grassmann layer split cleanly into groups is not confirmed from the code.

## Open points for the owner

1. **Grassmann. Decided.** Owner, 2026-12-10: "i think if the contribution of longofrmer is not very big we should just replace it". Measured with the Python model on the three documents, weights of 12400, each kind of encoder block switched off in turn (right / wrong / F1 at the last call; baseline 26 / 39 / 0.344): local attention (1 block) 26 / 33 / 0.359; attention with summary positions (4 blocks) 19 / 39 / 0.264; n-gram memory (3) 24 / 44 / 0.312; feedforward (4) 2 / 10 / 0.041.
   - The five Grassmann operators start at zero output and reuse the trained source stream mixers. The former one local and four local-with-summary encoder attention blocks are retired. Snapshot 12400 loads the retained weights; only the new operator parameters initialize afresh.
   - The 16 summary positions are removed from both the encoder and the two head consumers: the second text read and the count pool. With both attention outputs zeroed, F1 was 0.023 first call and 0.264 last with the summary positions retained, and 0.023 and 0.276 without them. The integrated cutover matches the latter row: 20 right, 39 wrong, 66 missed; fixed-target gold log probability falls from −0.718 to −1.756 despite rising F1. No adaptation training or recovery result yet.
   - In the head: not ported (see the head table).
   - Owner, 2026-12-10: "remove the attention in favor of the grassman also the summary positions keep of course kronlstm+hola". Keep all five KronLSTM+HOLA blocks unchanged. At snapshot 12400, switching those blocks off lowered final-call F1 from 0.344 to 0.067 on the same three documents.
2. **The head's text-reading layers and mixers.** The head is two decoder blocks: read the text by cross-attention, attention among the slots of the document, feedforward. They stay. An earlier proposal here to delete the two graph mixers is withdrawn: they hold the head's only feedforward layers and the only way one slot reads one specific other slot.
3. **Starting weights.** This plan starts training from 12400. The alternative is the pretrained encoder with a new head; it gives up what the head learned and removes any effect of the wrong gradients. Not measured.
4. **Widths.** Owner, 2026-12-10: "we might opt for widening / aligning the dimentions between the layers"; "how about something modest like 768"; on whether the head goes to 768 too: "i am not sure". The width is one setting of the encoder and one of the head. After the port equals Rust at 640 and 512, snapshot 12400 is loaded into each of three settings and each is timed on the hardest batches, seconds per update and peak memory: 640 and 512 (today), 768 and 640, 768 and 768. The owner chooses with those numbers.
5. **Depth.** Owner, 2026-12-10: "since we are on O(T) wouldn't be sensible increase layer count ?". The encoder's cost grows in step with its number of blocks: measured 2.7 s forward and backward and 13.4 GiB for 20 blocks at 8,192 tokens, so about 0.14 s and 0.7 GiB per added block on average (KronLSTM blocks cost more, wavelet and attention blocks less). New blocks start with zero output, so the trained weights still load, as when the encoder grew from 15 to 20 blocks. Timed beside the three width settings; the Grassmann blocks can be added as new blocks rather than in place of the attention blocks.

## Where things live

| what | where |
|---|---|
| Python model | `dre/` (`encoder/`, `head/`, `circuit/`, `data/`, `train/`, `extract/`) |
| batch layout shared by every block | `dre/layout.py` |
| comparison with recorded Rust outputs, gradient checks | `dre/testing/` |
| Python tests of the model | `tests/dre/` |
| recorded Rust outputs, on dgx | `~/dre-scratch/reference/12400/` (`weights.safetensors`, `cases/<part>/<case>.safetensors` and `.json`) |
| Python environment, on dgx | `~/dre-scratch/dre-venv` |
| Rust reference build | `rust/` |

## Size

Guess: the Rust model is about 50,000 lines without tests. The Python model should be a third of that or less, because most kernels and all hand-written backward passes go. Steps 0 to 7 are the long part; the time is set by the checks, not by the writing.
