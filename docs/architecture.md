# Architecture of the diffusion relation extractor

One-file map of the current Python/PyTorch model in `dre/`, from source text to emitted facts. The binding contract (sources S0–S2, properties D1–D11, owner decisions, approved deviations, history) is [`references/soft_diffusion.md`](references/soft_diffusion.md); component detail is in the notes linked from [`README.md`](README.md). Where this file and the code disagree, the code is right and this file is stale.

## 1. Task and shape of the solution

Input: a document (immutable source bytes), its dataset schema of allowed relations, optionally supplied entities or fields. Output: a set of facts `(relation, subject span, object span)`, every span a byte span of the source, each with a circuit probability.

The model is **soft-masked diffusion (S1, Hersche et al. arXiv:2510.17206) over annotation fields, with an exact Codpula circuit (S2, Shao et al. arXiv:2610.25723) as the denoiser's output**. Diffusion acts on *slots*, not on text tokens. A slot has five fields:

| field | values |
|---|---|
| 0 relation | one of `R` relation labels (638, EMPTY = `no_relation` included) |
| 1, 2 subject start, end | canonical source boundaries of the document, then NONE, then inactive |
| 3, 4 object start, end | same |

The number of facts is unknown, so the count law opens slots during decoding. Fields are revealed and revised during the shared nine-call schedule (H194). The terminal call's circuit draws feed readout.

```mermaid
flowchart LR
  T[raw text] --> N[NFC + SentencePiece] --> P[packed rows BatchLayout]
  P --> E[30-block encoder, 4 streams]
  E -->|h_early, h_final| S[EncodedSource: banks, source values, span prior, boundary aliases]
  D[relation definitions] -->|same encoder + pool| S
  S --> R[reverse process: calls 1..K]
  R -->|FieldState + SoftMask| DN[denoiser]
  DN --> H[pointer / relation / gate heads]
  H --> C[exact chain circuit]
  C -->|draws, laws| R
  R --> O[readout: expected-F1 set, ontology rules]
```

Package layout:

| path | role |
|---|---|
| `dre/data/` | NFC, tokenizer, record validation, document preparation, loader, packing, hardest-batch scan |
| `dre/layout.py` | `BatchLayout`: where each document lies in a packed `[B,T]` batch; read by every block |
| `dre/encoder/` | source encoder (embedding, streams, operators, schedule) |
| `dre/head/` | slot state, denoiser, pointer/relation/span heads, learned decision networks |
| `dre/circuit/` | exact normalised joint, queries, draws, Eq. (9) flows |
| `dre/model.py` | `RelationExtractor`: wires encoder, head and circuit; weight loading |
| `dre/train/` | corruption, objective, losses, optimisers, update, validation, training driver |
| `dre/extract/` | shared reverse process, extraction engine, readout, ontology, CLI |
| `experiments/` | Bun ledger, runner, decision and scoring tools ([protocol](../experiments/README.md)) |

## 2. Data

- **Datasets.** Prepared JSONL shards (REDFM, SREDFM, Re-DocRED, KLUE, WebRED and others; [data sources](data_sources.md), [relations data](relations_data.md)). Relation identities are mapped to one canonical inventory, `data/ontology_constraints/canonical_relations.json`, with per-dataset schemas and hard rules (`<dataset>.json`, Wikidata property files).
- **Text to tokens.** `nfc.normalize` keeps a raw↔NFC byte map. `Tokenizer.encode` (SentencePiece 0.2.1 exactly; 0.2.3 splits one tie differently) returns ids plus raw byte spans; the model and vocab hashes are checked. Annotation byte spans map to tokens through the same map, widened outward inside changed NFC segments.
- **Documents.** `DocumentPreparer.prepare` validates the record and builds entities, gold relations and candidate pairs. A document longer than `max_tokens` is dropped by preparation and flagged, never split. `fully_labelled` distinguishes complete inventories from partly labelled ones. Partial labels never imply EMPTY. Checked negatives for REDFM/SREDFM are read from a hash-pinned file (`train/negatives.py`).
- **Batches.** `Loader` draws shards by source token share and language weight (SplitMix64 keys, resumable byte cursors). `plan_training_batch` groups documents by power-of-two padded length and packs several per row without splitting any of them. Each document reserves `max_slots` (256) slots. Rows go into power-of-two microbatches under padded-token and padded-slot limits. `BatchLayout` records per-position document start/end/position/id and per-document row and span.
- **Hardest batches.** `data/hardest.py` replays the documents largest in tokens, facts and candidate spans, found by a corpus scan. The "cost before build" rules in `AGENTS.md` require timings on these batches before any training run.

## 3. Encoder (`dre/encoder/`)

Width 640, four residual streams per token, 99.5 M parameters. Warm-started from Rust snapshot 12400 through `load_rust` / `grown_config`.

**Per block** (`backbone.BackboneBlock`): a GHC grouped read from the four streams, one operator, then a GHC grouped write with an oHC rotation in SO(4) built from quaternions. Padding is zeroed after each step. [oHC](references/ohc.md), [GHC](references/ghc.md).

**Schedule** (`schedule.py`, [depth map](references/encoder_depth.md)): 30 blocks `GWNKFKFGWFKFGWNKFKGGWNKFKGFGWF`. The early bank is read after block 5 and the final bank after block 30, both through `StreamReadout` to `[B,T,640]` and zero at padding. Ten blocks were inserted as exact identities (native 6–12, 27–29); retained blocks keep their trained mixers.

| letter | operator | count | source | notes |
|---|---|---|---|---|
| G | Grassmann (Plücker mixing) | 7 | Zhang arXiv:2512.19428 | rank 32, offsets (1,2,4,8,12,16), bidirectional, document-local; replaces all retired encoder attention ([note](references/grassmann.md)) |
| W | undecimated wavelet mixer | 5 | WNet | fixed db10 filter, symmetric extension per document ([note](references/wavelet.md)) |
| N | n-gram memory (Lngram) | 3 | arXiv:2605.24869 | orders {2,3}; centred gram as a necessary adaptation for a bidirectional encoder ([note](references/lngram.md)) |
| K | KronLSTM + HOLA | 7 | — | forward and reverse directions, shared output projection ([note](references/kron_hola.md)) |
| F | SwiGLU feed-forward | 8 | — | the last one is double-width |

There is no position table and no attention in the encoder. `EncoderBankProjection` (bias-free) projects both banks to the head width of 512. Relation definitions (`name\ndescription`) go through the **same encoder** and are pooled by four learned heads (`RelationDefinitionPool`) into `relations [R,512]`. They are encoded once per update.

## 4. Source preparation (`RelationExtractor.prepare_encoded`)

Built once per document and independent of slot births, so extraction caches it across calls:

- `banks`: projected keys/values of both banks for the head's text reads;
- `source_values [B,T+1,H]`: pointer values, with NONE at position `T`;
- `span_prior` (`head/span.py`, `SpanPrior`): an interval scorer over `h_final`, giving a band `[B,T,W]` (W = 28) of inclusive-interval logits and start/end token priors;
- `SourceSupport`: canonical endpoints. These are the document's sorted unique raw UTF-8 boundaries, then NONE at `boundary_counts[d]`, then inactive at `+1`. Also `boundary_alias [D,width,C]`, which maps (token, byte offset) to a canonical boundary, and byte legality masks;
- `count_pool`: an attention pool of the document for the count network;
- `RevealedEndpointCache`: exact inputs for endpoints already revealed.

## 5. Slot state (`head/state.py`)

- `FieldState.values [B,Q,5]`: canonical ids, `-1` = hidden. `supplied [B,Q,5]`: user constraints that never change (D2).
- `FieldState.soft: SoftMask`: per field, the previous call's circuit law (relation `[B,Q,R]`, endpoint alias laws, canonical laws), detached. It also carries entropy, token/byte moments, the end's **start key**, and whether the end was estimated at a sampled start (H135).
- `SlotLayout`: physical slots → (row-local document, logical slot id), with `slot_valid` for padding. Physical placement does not change the slot's position embedding.

D3 input for field `f`: `(1−ρ_f)·E_MASK,f + ρ_f·Σ_v Z_f(v)·E_f(v)`. S1 Eq. (3) gives the strength `ρ` from entropy, and a learned scale multiplies it.

## 6. Denoiser call (`head/denoiser.py`, `RelationExtractor.denoise`)

```mermaid
flowchart TB
  FS[FieldState + SoftMask] --> FQ[FieldQuery H174: per-field scales, widened scalars]
  FQ --> TR1[text read 1: slots → early bank]
  TR1 --> SM1[slot mixer 1: document-local slot attention + gated FF]
  SM1 --> TR2[text read 2: slots → final bank]
  TR2 --> SM2[slot mixer 2]
  SM2 --> HN[RMSNorm → slot_vectors B,Q,512]
  HN --> PH[PointerHead: 4 pointers, token + byte]
  HN --> RS[RelationScores vs definitions, schema mask]
  HN --> GS[GateScores: circuit transition/initial gates]
  FS --> EF[evidence_factors: soft evidence κλ log m]
  PH & RS & GS & EF --> CC[ChainCircuit.call → ChainCall]
```

- **Field query** ([note](references/field_query.md)): it reads each field's mixture at its own learned scale, and each scalar kind (revealed, strength, supplied, entropy, log size) is widened separately.
- **Text reads**: document-masked cross-attention from slots to the source tokens only.
- **Slot mixers (D7)**: attention among the slots of one document and a gated feed-forward. This is how slots see each other's current fields, so they can avoid duplicates and agree on entities. The Rust head's Grassmann slot layer is deliberately absent; it made no measured difference.
- **Pointers (D11)** (`head/pointer.py`): token logits are scaled dot products between a slot query and `source_values`, restricted to the slot's document plus NONE. The **end query is conditioned on the revealed or expected start embedding**. Byte queries feed the circuit's per-token byte law. Span-prior token priors enter with learned positive multipliers.
- **Relation scores**: a projection of the slot vector against the definition vectors. Relations outside the dataset schema get `-inf`.
- **Soft evidence into the circuit (D3)**: with `α = λ·κ` and `κ = softplus(raw)` (starting at 1, no cap), positive relation identities get `α·log m_r − c`, where `c` is the change in log partition. EMPTY gets `α·log m_∅`. Endpoints use the same partition correction on canonical laws. Legal exact zeros get a finite floor so they stay revisable. Revealed fields and illegal values get zero factors.

## 7. The circuit (`dre/circuit/`, [full formulas](references/circuit_in_python.md))

An exact, normalised joint over all five fields of every slot of a document, with local EMPTY. It is the **only** source of facts and scores (D8). Sizes: `D ≤ 128` documents per call, `Q ≤ 256`, `V ≤ 4097` endpoint values, `R = 638`, `S = 1024` latent states, `G = 32` gate groups of `b = 32`, `C ≤ 32` byte offsets.

- **Structure.** A chain over slots with latent state `z_q`. Joint: `Z = Σ ρ'(z_0) Π_q K_0(z_{q−1},z_q) · (P_q(z_q) + E_q(z_q))`, where `P_q` is the positive branch (relation × subject pair × object pair) and `E_q` is EMPTY. The five edge kernels follow Eq. (11), `K_e(z,z') = W_e·exp(g_e[a(z),h(z')]) / n_e(z)`. They are evaluated as grouped log products and never materialised as `[S,S]`. Gates come per slot from `GateScores` (`transfer.py`).
- **Leaves.** Eq. (10): `L_f(q,z) = lse_{v∈event}(log ψ_f(q,v) + soft_f(q,v) + log π_f(v,z)) − log n_f(q,z)`. Tables `π_R = relations·W_R` and `π_f(t)` come from source values plus position. Byte laws are `log_softmax(query + source)` over legal offsets.
- **Keyed ends (H135, `keyed_end.py`).** The end leaf is directed: a canonical start key `i` selects its own normalised end law. Inside the band, the interval score at `(i, end)` is used; beyond it, a learned tail offset per role. Soft evidence tilts only the numerator, never `N_i`. Rows are computed on demand with suffix sums rather than as a dense `[Q,V,V]` table (16 GiB per role).
- **Programs (`programs.py`).** Events that a plain leaf product cannot express (alias unions, exclusions, points, key-dependent ends) compile to disjoint rows per slot.
- **Queries (`queries.py`).** `condition_pass` runs a forward/backward sweep under evidence. From it: relation posteriors, canonical endpoint marginals, keyed conditional end laws, per-slot conditional event probabilities (`slot_queries`) and joint "together" probabilities.
- **Draws (`draws.py`).** Exact forward-filtering backward-sampling with a fixed uniform-stream layout per document (part of the contract). FP64 inverse CDF. CUDA kernels serve the no-grad path; the CPU path is the reference.
- **Numerics (`log_space.py`).** Everything is a log mass, and `−∞` is an exact zero. Underflowed products are recomputed by exact log-sums, and adjoints are protected. Likelihood emissions use checkpointed tiles.
- **Learning.** Neural inputs (`ψ`, gates, byte queries, tables) get gradients through autograd. The circuit's intrinsic parameters (`W_e`, `ρ`) take only **Codpula Eq. (9) flow steps** with momentum (S2 F.2 Eq. (27)), never a gradient step or a clip (`train/optimizer.CircuitOptimizer`).
- **Oracle.** `oracle.py` enumerates small documents exactly in 64-bit arithmetic and shares no code with `call.py`.

## 8. Learned decision networks (outside denoiser and circuit)

None of these feeds the denoiser's field query or the circuit's factors (D3, D8). All read detached inputs. All are **extra adaptations** to S1/S2, marked in code.

| network | file | reads | decides | replaces |
|---|---|---|---|---|
| `CountNetwork` + `DocumentMemory` (GRU 512 per document×trajectory) | `head/count.py`, `head/memory.py` | document and slot pools (2×256), 18 state scalars | law over the number of missing facts: NegBin forward-thinning prior × learned residual. Its legal integer mode = slots to open | expected-F1 tail cut, +1 cap ([note](references/document_memory.md)) |
| `LevelClock` | `head/clock.py` | detached count memory, current count read, progress and count law | next noise level `t' = t·σ(−r)`, FP64, strictly decreasing, with room kept for every remaining call | fixed halving ([note](references/level_clock_and_stop.md)) |
| `KeepNetwork` (GRU 512 per slot) | `head/keep.py` | slot vector, drawn relation vector, drawn span means, 57 scalars (flags, drawn log-probs, marginal summaries, lengths/level, joint evidence) | for each offered unit (relation, subject pair, object pair): keep or defer. A set check on ranked prefixes keeps the longest positive prefix | S2 Alg. 3 fixed dependence threshold 0.05 (H165, H168, H170, H171) |
| `RevisionNetwork` | `head/revision.py` | held relation/span text, boundary tokens, slot vector, keep memory, document memory, scalars | one scope per document and call to retry: leave, subject pair, object pair or whole fact | fixed surprisal ranking (H163) and H172 reopen output ([note](references/held_value_choice.md)) |
| `SameEntityLinker` | `head/linker.py` | mention blocks and lexical features | mention groups after the circuit; never facts or scores | ([note](references/linker_inputs.md)) |

## 9. The reverse process (`extract/reverse.py`, shared by extraction and training, D6)

A `ReverseProcess` holds one document×trajectory per row, each with its own generator, level `t` (starting at 1), call counter, slot count (starting at 0), keep memory and document memory. `step()` = `prepare_call` → `apply_openings` → `refine(content_frame)`.

```mermaid
sequenceDiagram
  participant P as prepare_call
  participant A as apply_openings
  participant F as refine
  P->>P: denoise(state) → prepass condition_pass
  P->>P: count law, clock, call limit
  P->>A: births, next level, last?
  A->>A: RevisionNetwork picks a scope → circuit redraws it, accepted only if the joint improves
  A->>A: soft feedback = circuit laws at keyed starts (SoftMask)
  A->>A: append newborn hidden slots
  A->>F: content frame = denoise(new state)
  F->>F: condition_pass → exact joint draw of all slots
  F->>F: offer eligible hidden fields (pairs together, D11)
  F->>F: KeepNetwork keeps a prefix; last call keeps all
  F->>F: commit kept values, new SoftMask from laws
```

Rules that hold on every call:

- **Offered fields.** Unsupplied, hidden, not endpoints of an EMPTY slot. An end is offered only if its start is held or offered. After an accepted revision changes a start, the hidden end waits one ordinary call. Nothing waits for a stored reveal level (H167).
- **Revision (D2, D5).** Held predictions remain revisable. The selected scope is released under a temporary condition. The circuit draws a replacement by FFBS. The replacement is kept only if its joint event beats the old one by more than the FP32 partition resolution (`rules.accepts_retry`). Supplied values never move.
- **Soft feedback (D3, H135).** The end's previous guess carries the start key at which it was formed. The circuit uses it only while the same start is conditioned. The network always sees it.
- **Last call.** The count mode may open slots on the terminal call, and a fresh joint draw completes every eligible field. `scheduled` means the trajectory reached its ninth call with slots, `call_cap` marks a lower operational limit, and `natural_stop` occurs when the canvas remains empty. Slot capacity is reported separately.

## 10. Readout (`extract/engine.py`, `extract/readout.py`, `extract/ontology.py`)

- `Extractor` runs `guidance.readout_trajectories` independently seeded trajectories per document and keeps first, settled and last frames.
- A fact is a slot's drawn values at the last call. Its score is the exact circuit probability of that slot's drawn tuple (D8).
- `pool_trajectories` merges facts across trajectories. `SizeJoint` treats the trajectories as samples of `Y`, weighted by circuit probability. `decide` picks the output that maximises **expected F1** (Dembczyński et al., NeurIPS 2011, Alg. 1), capped at the largest sampled size. No inclusion threshold exists.
- `select` enforces the hard ontology rules. If the best set breaks a rule, the best feasible set is searched per component of facts sharing keys, falling back to greedy prefixes beyond the solver limits (`fallback_size_limit`).
- `extract/run.py` writes the evaluator's report and proposed-tuple sidecar, read by the Bun tools. Every table pairs first and last call (`paired_first_last`) with the growth-free pair (`paired_settled_terminal`) beside it (D9).

## 11. Training (`dre/train/`)

**One microbatch** (`objective.batch_objective`):

1. **Encode** the documents (attached graph) and build gold facts (`targets.gold_facts`: canonical alias sets per role) and absent sets (complete-inventory exclusions, checked negatives).
2. **Corruption draw** per document occurrence (`corruption.draw_corruption`, H125). With probability `exposure_own_probability` the row is an **own-trajectory row**; otherwise a **forward row** at level `t ~ U(0,1)`. Facts get sorted lifetimes; facts with lifetime `< t` are deleted (source-prefix forward process). A surviving fact picks one alias, and each field is revealed if its uniform is ≥ `t/lifetime`. **D11:** each role's larger level goes to its start, so an end is never shown under a hidden start. Soft masking is switched on per row with `soft_mask_probability` (S1).
3. **Own rollout** (`own_rollout`, no grad): the same `ReverseProcess` runs from all-hidden to a uniformly sampled call (D4, D6). It records keep trajectories, revision records, and optionally a stop probe that finishes both branches to label the stop head.
4. **Shared state.** Forward rows install their survivors' revealed clean values; own rows keep their generated state. Both go through the **attached** `prepare_call` (count law, clock). Then `apply_openings` runs with soft feedback, which is S1's detached first pass.
5. **Scoring frame (H173, H181).** The frame is widened to `max(opened slots, labelled facts)` within `max_slots`; added slots start hidden.
6. **Placement** (`placed_facts`, H120/H125). A slot whose shown values agree with a fact keeps it; the remaining facts go to the remaining slots in source order. The likelihood depends on this placement and is not a sum over permutations.
7. **Content target** (`content_target`). Placed facts' alias unions per slot. On complete inventories, EMPTY for slots without a fact. On partial inventories, unknown (marginalised). Absent sets are exclusions. Own rows condition on **supplied values only**; generated values stay in the neural state.

**Loss** (per document, averaged over the logical batch):

| term | definition |
|---|---|
| `content` | `−log P(T | C)` under the exact circuit (S2 Eq. (7)) |
| `forward_extra` | `(w(t) − 1)·(−log P(B | C))` over hidden survivor fields, with `w(t)` the inverse-mask floor of S2 Table 5 |
| `count` | NLL of the missing-fact count (complete inventories only) |
| `role_argument` | direct role-pointer supervision on gold mention pairs (H152, extra) |
| `linker` | same-entity linker loss |
| keep / revision / clock / stop | auxiliary policy losses from detached inputs; each document's label mean weighs as much as its denoising terms |

**Update** (`train/update.py`). Relation definitions are encoded once and back-propagated once on the summed leaf gradient. Microbatches accumulate gradients. AdamW with groups (`optimizer.py`): network rate with warm-up then cosine; constant rates for soft-mask scalars, gates (10⁻³, S2 Table 5) and the keep network, which sits outside the global clip; scaled rate for Lngram tables. The global clip is 108.22, the median measured pre-clip norm. Circuit Eq. (9) flows accumulate to a target-variable threshold before each momentum step. An allocation failure before either optimiser steps discards the attempt and retries with smaller microbatches and restored random state. Non-finite losses abort.

**Driver** (`train/run.py`). Resume from `latest.pt` (optimisers, generators, loader). `--migrate-from` handles architecture changes by parameter name. `STOP`/SIGTERM checkpoints after the current update. Validation (`validation.py`) runs on two frozen cohorts from the H107 decision set (`quick` 3 documents, `full` 15) and waits 10× its own last duration between runs. Rows are comparable only with the same `cohort_sha256`.

## 12. Properties and where they live

| property | mechanism |
|---|---|
| D1 immutable source | fields are pointers into canonical boundaries; source banks never change |
| D2 soft state, revisable | `FieldState` + `SoftMask`; `RevisionNetwork` + circuit acceptance; supplied fields fixed |
| D3 state is the input | `FieldQuery` mixture; `evidence_factors` into the current call's circuit |
| D4 corrupted-state training | `draw_corruption`, own rollouts, detached first pass, clean-event NLL |
| D5 reverse process | `ReverseProcess`, learned clock and the shared nine-call schedule |
| D6 same interface | one `ReverseProcess` for extraction, rollouts and the attached pass |
| D7 slots see each other | two document-local slot mixers |
| D8 circuit decides output | last-call draws, circuit probabilities, expected-F1 readout |
| D9 signature checks | `paired_first_last`, `paired_settled_terminal`, fixed and rematched gold log P (`train/diagnostics.py`) |
| D10 cost | timings per step budget; launch notes |
| D11 pointer coupling | forward corruption, end conditioned on start in pointer and circuit (keyed ends), paired keep units and revision scopes |

## 13. Status and known defects

- Training of the Python build has resumed on the DGX host. Health is judged by validation, not by component checks.
- **Refinement defect:** the recorded held-value extraction had first/last F1 0.023/0.253, but fixed-target gold log P fell from −0.72 to −4.60 ([evidence](references/held_value_choice.md)). Refinement is not established as healthy.
- End-to-end speed and largest-batch memory of the combined build remain open ([port plan](pytorch_port_plan.md)).
- Placeholders still to be set from a trained checkpoint by their stated rule (from `AGENTS.md`): calls per block (8), trajectories per document (4). Slot count 256 and span width 28 are measured and left to the owner.
