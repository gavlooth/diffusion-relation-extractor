# The circuit in Python

`dre/circuit/` holds the circuit: the exact normalised joint over the five fields of every slot of a document (relation, subject start, subject end, object start, object end) with local EMPTY. It is the only source of the model's output (D8 of `soft_diffusion.md`). The mathematics is Codpula (S2: Eq. (7), (9), (10), (11), App. E) with the task adaptations listed in `soft_diffusion.md`. The Rust build (`rust/crates/dre-relations/src/chain_*.rs`) is the reference for what is computed. Its custom kernels and rounding are not ported; likelihood program emissions use ordinary PyTorch operations with budget-derived checkpoint tiles.

This note gives each formula in the order it is computed, with the Rust file and line it comes from. Lines refer to commit `6615a5eb`.

## Sizes

| symbol | meaning | today |
|---|---|---|
| `D` | chain documents in a call | up to 128 per training batch |
| `Q` | slots of the widest document of the call | at most 256 per document |
| `V` | values of an endpoint: the document's tokens, then positive NONE; inactive is `V` | longest document + 1, at most 4097 |
| `R` | relations, EMPTY's `no_relation` included | 638 |
| `S` | circuit states | 1024 |
| `G`, `b` | gate groups, states per group `S / G` | 32, 32 |
| `C` | byte offsets inside a token | at most 32 (bucket) |
| `M` | canonical boundaries of a document (raw byte boundaries, then NONE) | about `V` to `2V` |
| `H` | hidden width of the head | 512 |

All sizes are constructor arguments or come from the data; none is a constant of the code.

## What is computed, in order

Notation: a log mass of −∞ is an exact zero. `lse` is log-sum-exp. "Slot q of document d" is written `q`.

### 1. Gathering the call (`circuit.py`; `chain_circuit.rs:1031-1191`, `chain_endpoints.rs`)

Every head tensor `[B, Q, ·]` is gathered to the chain documents `[D, Q, ·]`; past a document's count its last slot is repeated and never reached. The endpoint axis is the document's own: token `k` is physical token `first + k`; `V − 1` is NONE; positions past the document's length are padding (−∞ potential, no legal byte).

- Tables (`project_tables`, `chain_circuit.rs:1007-1035`):
  `log π_R = relations · W_R` `[1, R, S]`;
  `log π_f(t) = values(t) · W_f + W'_f · gelu(W_p · [values(t); pos(t)] + b_p)` for endpoint `f`, `[D, V, S]`, −∞ at padding. `pos(t)` is the sinusoidal feature of the local position (`pointer.rs:67`), zero at NONE and padding.
- Gates (`edge_log_gates`, `chain_circuit.rs:978`): `g[q, 0] = shared(q)`, `g[q, e] = shared(q) + Δ_e(hidden(q))` for `e = 1..4`, `[D, Q, 5, G, G]`.
- Initial gates: the document's first slot's `[G]` gates, repeated over each group's `b` states (`by_state`, `chain_circuit.rs:944`).
- Soft evidence (H146): the relation factor `κλ log m` `[D, Q, R]` (EMPTY's single factor is its `no_relation` entry); endpoints carry canonical factors `u[q, m]` per boundary `m` `[4, D, Q, M]`, with the boundary of every (token, byte) `[D, V, C]`.

### 2. Byte laws (`call.py: ByteLaw`; `chain_circuit.rs:826-836`)

`log p_f(c | q, t) = log_softmax_c (query_f[q, c] + source[t, c])` over the legal offsets of `t`; a token without a legal offset has none.

### 3. Conditioning (`call.py: ChainCall.conditioned`; `chain_circuit.rs:1295-1338`, `1484-1495`)

For the conditioning evidence, `fixed_f[q]` is true where field `f` of slot `q` is revealed (`field_masks`, `chain_circuit.rs:1454`).

- Soft evidence applies only at hidden fields: `soft_f = κλ log m_f` with zero at fixed fields.
- Byte tilt at hidden endpoints (`conditioned_bytes`; `factored_partition`, `chain_circuit.rs:629-821`):
  `log T_f(q, t) = lse_c (log p_f(c | q, t) + u_f[q, m(t, c)])` (zero at fixed fields), `soft_f(q, t) += log T_f(q, t)`, and the byte law becomes `p_f(c | q, t) e^{u_f[q, m(t, c)]} / T_f(q, t)`. The product of the two is the original joint times `e^{u}`.
- Normaliser of Eq. (10) (`ChainCall::bank`, `chain_circuit.rs:1496`): `log n_f(q, z) = lse_v (log ψ_f(q, v) + log π_f(v, z))` `[D, Q, S]`.

### 4. Leaves (`call.py: ChainCall.inputs`; `chain_circuit.rs:1508-1605`, `1792-1808`)

Eq. (10) with the event's values: `L_f(q, z) = lse_{v ∈ event} (log ψ_f(q, v) + soft_f(q, v) + log π_f(v, z)) − log n_f(q, z)`.

- The event of a revealed field is its value set; the relation event never contains `no_relation` (EMPTY is the other branch). A hidden endpoint without soft evidence has `L = 0`; a padded slot has `L = 0`.
- Exact points (`Points`, raw (token, byte) aliases of a canonical boundary): `L_f(q, z) = lse_{(t, c)} (log ψ_f(q, t) + soft_f(q, t) + log p_f(c | q, t) + log π_f(t, z)) − log n_f(q, z)` (`sparse_endpoint_leaves`, `chain_partial.rs:60`; `endpoint_value_rows`, `chain_kernels.rs:581`).
- EMPTY (`empty_leaves`, `chain_circuit.rs:1524`): `E(q, z) = log ψ_R(q, ∅) + soft_R(q, ∅) + log π_R(∅, z) − log n_R(q, z)`; −∞ when the slot is padded, has per-slot pair lists, or any evidence excludes EMPTY.

The current Python end leaf uses the canonical start boundary as a key for its conditional end law. It scores intervals inside the span band and uses a learned tail offset beyond it. Each key has its own normalizer, with soft evidence entering the numerator. The circuit requests only the end rows it needs and uses suffix sums for the tail. See the [H135 keyed-end law](soft_diffusion.md#h135--the-end-law-given-the-start).

### 5. Transitions (`transfer.py`; `chain_kernels.rs:91-180`, `chain_gated.rs:58-130`)

Eq. (11): `K_e(q; z, z') = W_e(z, z') e^{g[q, e, a(z), h(z')]} / n_e(q, z)`, `n_e(q, z) = Σ_{z'} W_e(z, z') e^{g[q, e, a(z), h(z')]} = Σ_h e^{g[q, e, a(z), h]} Σ_{z' ∈ h} W_e(z, z')`.
`K` is never formed. A message moves through it in two steps: a log product per source group `[G, N, S]` and a sum over the group with its gate.
- backward `B_e(y)(z) = log Σ_{z'} K_e(z, z') e^{y(z')}`;
- forward `F_e(x)(z') = log Σ_z e^{x(z)} K_e(z, z')`.
A state with `n = 0` has no mass. Edge 0 links consecutive fact roots, edges 1, 2 the subject arm, 3, 4 the object arm; each edge has its own stored `W_e` (`role_log_transitions`).

### 6. Emissions at a fact root (`call.py: positive_emissions`; `chain_kernels.rs:946-973`)

`P(q, z) = L_R(q, z) + B_1(L_s0 + B_2(L_s1))(z) + B_3(L_o0 + B_4(L_o1))(z)`; the root's emission is `lse(P, E)`.

Slot programs (`programs.py`; `chain_partial.rs:412-712`, `chain_kernels.rs:801-833`) replace `P` where the plain product cannot hold the event:
- known-false tuple sets (training's checked negatives): the allowed positive facts are partitioned into disjoint rows (relations outside every set; per group of relations with equal exclusions, subject pairs outside; per group of subject pairs with equal excluded object pairs, the object pairs outside). No mass is a difference;
- supplied mentions and per-slot pair lists: one entry per allowed (start, end) pair with exact point leaves.
A row is `(lse relation entries) + (lse subject entries) + (lse object entries)`, an entry of a role is `B_e1(L_start + B_e2(L_end))`, and `P` of the document is the `lse` of its rows.

### 7. The chain (`call.py: ChainCall.forward`; `chain_kernels.rs:1032-1095`)

`x_0 = log softmax(log ρ + initial gates)` (`Intrinsic::initial`, `chain_kernels.rs:330`); for `q > 0`: `x_q ← F_0^{(q)}(x_{q−1})`; then `x_q ← x_q + lse(P, E)(q)`. A padded slot is an identity. `log Z = lse_z x_{Q−1}(z)`.

### 8. Likelihood terms (`call.py`; `chain_likelihood.rs:863-985`)

- `ℓ(e) = log Z(e | e)`: the event `e` with the soft evidence of `e` itself.
- `event_nll(target, condition) = log Z(condition | condition) − log Z(target ∧ condition | condition)`; partial labels are fields left hidden in the target and are summed over.
- `training_event_nll` adds the forward-hidden joint for the listed documents.
- Eq. (9) flows: `∂ (Σ_d w_d log Z_d) / ∂ δ` for zero perturbations `δ_ρ` added to `log ρ'` and `δ_W` added to `log W` inside `K` with every `n_e` held (`weighted_flows`, `chain_likelihood.rs:951`; the dense oracle of `chain_kernels.rs:2200-2230`). `log ρ` and `log W` are detached in the call; they change only through the flows.

### 9. Posterior laws (`queries.py`; `chain_likelihood.rs:595-728`, `chain_kernels.rs:1880-2037`)

A backward sweep `β_{Q−1} = 0`, `β_{q−1} = B_0^{(q)}(lse(P, E)(q) + β_q)` gives the root weight `w(q, z) = α_q(z) + β_q(z) − log Z`. Each leaf's outside message:
- relation: `w + B_1(...) + B_3(...)`;
- subject start: `F_1(w + L_R + B_3(...)) + B_2(L_s1)`; subject end: `F_2(F_1(w + L_R + B_3(...)) + L_s0)` (object alike);
and a value's log mass is `event(v) + lse_z (outside(z) + log π(v, z) − log n(z))`. An endpoint token's mass spreads over its bytes by the (tilted) byte law; exact points get their own mass. EMPTY's mass `lse_z (w + E)` is the relation law at `no_relation`. Every sum is in log space: a legal value keeps its log mass however far below the floating range.

Canonical laws sum each boundary's aliases; inactive is EMPTY's mass (`FieldReference::canonical_log_mass`, `field_state.rs:247`).

### 10. Slot queries and draws

- Slot queries (`slot_queries_on_pass`, `chain_queries.rs:516`): with one slot's evidence and condition replaced, `log Z = lse_z (α_q + emission'_q + β_q)`; a law query is the slot's relation law between those messages.
- Draws (`ChainCall::sample`, `chain_queries.rs:1166`): backward sampling of the roots from `x_q`, per positive slot the program row, per role (object first) the entry, the start state from `F`-row × tail, the two values' uniforms, the end state, then the relation; uniforms are consumed in the Rust order (`1 + 24 · slots` per document).

## Cost

### Tensors the circuit builds (per call)

| tensor | shape | elements at the largest one-document call (`D=1, Q=256, V=4097`) |
|---|---|---|
| endpoint tables `log π_f` | 4 × `[D, V, S]` | 4 × 4.2 M |
| normalisers, event totals, leaves | 5 × 3 × `[D, Q, S]` | 15 × 0.26 M |
| byte law, tilt (dense) | 4 × `[D, Q, V, C]` | 4 × 33.6 M |
| gate normalisers | `[D, Q, 5, S]` | 1.3 M |
| grouped partial products | `[G, rows, S]` per message move, `rows = D·Q` for the arms, `D` per chain step | 8.4 M per arm move (chunked at 67 M) |
| chain messages α, β | `[D, Q, S]` | 0.26 M |
| posterior alias laws | 4 × `[D, Q, V, C]` | 4 × 33.6 M |

There is no tensor with a span-width axis in the circuit: positive spans are not restricted to ordered endpoints in production (`ordered_endpoints` is set only by tests). Span width 28 enters through the head's end potential (`span_band.rs`, `triplet_head.rs:1120-1142`), `[B, Q, T, 28]`, outside this part.

### Hardest shapes

From `~/dre-scratch/experiments/slot-born-v28-h172/options.json` and the snapshot config: at most 4096 tokens and 256 slots per document, 8192 tokens and 8192 padded slots per batch, 638 relations, 1024 states, 32 gate groups. Two shapes are the extremes of the two quantities that drive cost: the token-bound call (one or two documents of 4096 tokens with 256 slots each: the tables, byte laws and value products are largest) and the slot-bound call (32 documents of 256 tokens with 256 slots each: 8192 rows of the grouped products and the longest per-row work). Byte classes 32 (`source_byte_bucket`).

### Planned contraction, before writing (GB10, FP32, one log Z forward and backward)

| shape | forward | backward | peak |
|---|---|---|---|
| one document of 4096 tokens | 0.16 s | 0.27 s | 1.8 GiB |
| two documents of 4096 tokens | 0.22 s | 0.39 s | 3.6 GiB |
| 32 documents of 256 tokens | 0.34 s | 1.29 s | 9.9 GiB |

The first version took 3.4 s backward on the slot-bound shape: indexing each slot out of `[D, Q, ...]` in the chain loop makes the backward write a full-size zero tensor per slot. Taking the slots apart once (`unbind`) removed it. A gate normaliser formed as `[D, Q, 5, S, G]` took 5.4 GB; a log product per group removed it.

### Historical synthetic stress input (GB10, FP32)

The original harness used two log normalisers, 64 gold facts with a third of their fields revealed, and 32 random mutually distinct known-false sets per document. It incorrectly put those sets on the condition as well as the clean target, forcing exclusion programs into **both** partitions. This is not how the trainer builds its likelihood. The posterior and draw columns used conditions without those exclusions.

Measured 2026-12-10, with `MemoryMax=60G`, `MemorySwapMax=0` and `set_per_process_memory_fraction(0.45)`. Memory in this historical table is the increment above each operation's starting allocation, not the total peak reported below.

| shape | likelihood forward | likelihood backward | posterior laws | one draw |
|---|---|---|---|---|
| quarter size (1 document, 64 slots, 1024 tokens) | 0.49 s, 1.7 GiB | 0.53 s, 1.2 GiB | 0.29 s | 0.45 s |
| one document of 4096 tokens | 4.72 s, 7.6 GiB | 5.47 s, 1.7 GiB | 0.96 s, 2.2 GiB | 2.87 s |
| two documents of 4096 tokens | 8.82 s, 14.0 GiB | 10.45 s, 1.7 GiB | 1.74 s, 4.4 GiB | 5.38 s |
| 32 documents of 256 tokens (8192 slots) | does not fit: out of memory at the 54.8 GiB ceiling, in a grouped product of the likelihood | | | |

The plain chain costs what the planned contraction measured; the synthetic exclusion programs caused the additional cost. Rust streams the program rows in tiles with a hand-written backward (`chain_gated.rs:20`, `chain_likelihood.rs:148`). The Python likelihood now checkpoints the **whole program emission**, including entry leaves, tails, gate gathers and the sum of disjoint rows. Each tile returns only the positive mass of its document-slots. Identical leaf specifications and role-entry pairs at a document-slot share their contraction. A normalized byte law contributes exactly one at a supported token, so exclusions recompute only the tokens containing excluded bytes rather than constructing a dense byte law.

`ChainCall.program_workspace_bytes` gives the tile's temporary workspace budget. Without it, the call uses half the device's configured memory limit, including PyTorch's per-process fraction on CUDA. Free memory does not change tile boundaries or the order of floating-point contractions. The entry/state/group/value sizes determine the number of complete document-slot programs in a tile; one document-slot is the smallest tile. The estimate is conservative, not a hard allocator limit. Posterior queries and draws still retain the parts they actually need.

### What the trainer actually requests

The inventory reader is `python -m dre.circuit.timing --hardest ~/dre-scratch/experiments/slot-born-v28-h172 --inventory-only`. It uses `dre.data.hardest` for the facts/tokens/spans replay files and restores the recorded loader state for `d32-exclusions`, exactly as `tests/dre/data/test_data_rust_records.py` does. These definitions are read-only.

Code facts, from `rust/src/train/production_triplet.rs`:

- `absent_sets` and `disjoint_absence` (223–267, 202–219): KLUE judges other predicates on its annotated pair; WebRED contributes only explicitly rejected candidate predicates. Only unambiguous entity mentions enter the negatives. Exact raw span aliases are unioned, labelled positive products removed, and each remaining `(relation, subject alias)` gets its object-alias set. Checked REDFM/SREDFM assertions would join here (`checked_training_negatives.rs:78–169`), but this run's options load no checked-negative file.
- `content_target` (1374–1415, called at 2097): negatives are attached to the **clean target only**, never its condition. Unknown unmatched slots remain marginalized on partial records.
- `cartesian_endpoints` (1359–1363) and `content_target` (1391–1408): Cartesian role aliases use separate endpoint field sets; only a non-Cartesian alias inventory creates a per-slot role-pair list. The auxiliary targets in `production_head_targets.rs` do not supply extra circuit exclusion sets.
- Training supplies no entity inventory or fixed user fields (`production_triplet.rs:1689–1715`, `supplied_condition`); supplied-mention counts are therefore zero.

The tables count the largest legal clean target at **256 slots per document**, with every conditioning field hidden. Revealing fields can only prune these programs. They are real source inventories and exact compiled counts, not a reconstruction of unrecorded neural trajectory placements. Facts beyond the slot capacity are treated as the Rust target treats them; all labelled products, including those beyond capacity, are removed from negative sets.

“Exclusion patterns” groups relations with the same subject→object exclusion map (`exclusion_groups`). “Distinct role patterns” counts unique non-Cartesian pair lists within each document. “Program slots” below counts **document-slot cells**, summed over the call, not the widest slot axis.

| hardest definition | documents / tokens | negative sets per document, total | exclusion patterns per document, total | role lists / pair entries, total | distinct role patterns per document, total | program cells / rows | relation / subject / object entries |
|---|---|---|---|---|---|---|---|
| d32-exclusions | 36 / 7,987 | 0–112, **392** | 0–1, **5** | 68 / 472 | 0–4, **18** | 1,334 / 3,884 | 72,734 / 8,234 / 6,823 |
| facts | 11 / 8,157 | 0, 0 | 0, 0 | 0 / 0 | 0, 0 | 0 / 0 | 0 / 0 / 0 |
| tokens | 2 / 8,143 | 0, 0 | 0, 0 | 0 / 0 | 0, 0 | 0 / 0 | 0 / 0 / 0 |
| spans | 3 / 8,192 | 0, 0 | 0, 0 | 0 / 0 | 0, 0 | 0 / 0 | 0 / 0 / 0 |

Nonzero documents of `d32-exclusions` (all other documents have zero entries and zero program cells; supplied mentions are zero in every row):

| document | negative sets / patterns | role lists / pairs / distinct patterns | program cells | relation / subject / object entries |
|---|---|---|---|---|
| Florentine military reforms | 0 / 0 | 5 / 36 / 2 | 3 | 3 / 13 / 24 |
| train:64179 | 0 / 0 | 1 / 16 / 1 | 1 | 1 / 16 / 1 |
| Elena Carter Richardson | 0 / 0 | 7 / 70 / 1 | 7 | 7 / 70 / 7 |
| klue-re-v1_train_28442 | 56 / 1 | 0 / 0 / 0 | 256 | 14,536 / 1,276 / 1,276 |
| Morris Sadek | 0 / 0 | 3 / 18 / 2 | 3 | 3 / 3 / 18 |
| klue-re-v1_train_28469 | 112 / 1 | 0 / 0 / 0 | 256 | 14,536 / 2,041 / 1,021 |
| Richard Collins (actor) | 0 / 0 | 20 / 108 / 4 | 15 | 15 / 69 / 49 |
| klue-re-v1_train_28490 | 56 / 1 | 0 / 0 / 0 | 256 | 14,536 / 1,276 / 1,276 |
| Stephen Boreham | 0 / 0 | 4 / 16 / 2 | 4 | 4 / 7 / 13 |
| klue-re-v1_train_28499 | 112 / 1 | 0 / 0 / 0 | 256 | 14,536 / 2,041 / 1,276 |
| klue-re-v1_train_28508 | 56 / 1 | 0 / 0 / 0 | 256 | 14,536 / 1,276 / 1,786 |
| Dormont, Pennsylvania | 0 / 0 | 13 / 100 / 2 | 12 | 12 / 81 / 30 |
| Frederik Van Lierde | 0 / 0 | 15 / 108 / 4 | 9 | 9 / 65 / 46 |

The 32×256-slot timing takes the first 32 documents of that definition: 392 negative sets, five exclusion patterns, 53 role lists with 364 pair entries, 1,325 program cells and 72,725 / 8,169 / 6,777 segment entries. This is not 8,192 independently different exclusion programs.

### Real-count likelihood before and after (GB10, FP32)

`python -m dre.circuit.timing --hardest ~/dre-scratch/experiments/slot-born-v28-h172 --shapes "small check" "one document of 4096 tokens" "two documents of 4096 tokens" "32 documents of 256 tokens" hardest --repeats 2`

Before is commit `786c40a5`, using the same real-inventory timing harness as after. Every shape completes, including every microbatch in every hardest definition; no document is dropped. All rows reserve 256 slots per document except the 64-slot small check. Token padding and legal UTF-8 endpoint bytes are those of the source records. Potentials, tables, gates and canonical factors are random tensors at the trained dimensions, not model outputs.

Each cell is **seconds / total allocated peak GiB**, not additional workspace. These are the second of two repeats, synchronized around forward and backward separately, including host evidence/program construction. Jobs hold `/tmp/dre-gpu.lock`, use `MemoryMax=40G`, `MemorySwapMax=0`, `OMP_NUM_THREADS=2`, and a PyTorch per-process fraction of **0.3**. The first, small shape runs before larger ones. The full final sweep's 24 forward/backward pairs took **83.76 synchronized operation seconds**, including host work; this is not a hardware GPU-utilization counter.

| shape (`documents × endpoint values`, excluding NONE in the name) | before forward | before backward | after forward | after backward |
|---|---|---|---|---|
| small check: 1 × 1,024 tokens, 64 slots | 0.18 / 0.68 | 0.22 / 0.56 | 0.24 / 0.68 | 0.18 / 0.56 |
| 1 × 4,096 tokens | 0.63 / 1.90 | 1.01 / 1.87 | 0.63 / 1.90 | 0.98 / 1.87 |
| 2 × 4,096 tokens | 0.82 / 3.71 | 1.36 / 3.63 | 0.80 / 3.71 | 1.34 / 3.63 |
| 32 × 256 tokens | 4.82 / 17.61 | 4.93 / 14.74 | 4.69 / 17.61 | 6.32 / 13.79 |
| d32-exclusions microbatch 0: 32 × 251 tokens | 4.42 / 15.78 | 4.72 / 13.85 | 4.31 / 15.78 | 5.66 / 12.54 |
| d32-exclusions microbatch 1: 4 × 196 tokens | 1.22 / 4.23 | 1.29 / 3.33 | 1.10 / 4.23 | 1.59 / 3.08 |
| facts microbatch 0: 8 × 892 tokens | 1.32 / 4.84 | 1.55 / 5.12 | 1.42 / 4.84 | 1.58 / 5.11 |
| facts microbatch 1: 2 × 667 tokens | 0.69 / 1.12 | 0.88 / 1.20 | 0.78 / 1.12 | 0.91 / 1.20 |
| facts microbatch 2: 1 × 472 tokens | 0.67 / 0.53 | 0.76 / 0.58 | 0.56 / 0.54 | 0.79 / 0.58 |
| tokens microbatch 0: 2 × 4,072 tokens | 0.92 / 3.69 | 1.35 / 3.61 | 0.81 / 3.69 | 1.37 / 3.61 |
| spans microbatch 0: 2 × 4,072 tokens | 0.81 / 3.69 | 1.35 / 3.61 | 0.81 / 3.69 | 1.38 / 3.61 |
| spans microbatch 1: 1 × 49 tokens | 0.51 / 0.36 | 0.75 / 0.41 | 0.61 / 0.36 | 0.78 / 0.41 |

The important correction is the workload: the real-count original already fits, unlike the historical random-set stress input. Checkpointing reduces the 32×256 backward peak by **0.95 GiB**, at **28% more backward time**; the forward peak and full-call peak stay unchanged. These measurements do not establish a forward speed gain. This is a memory-for-recomputation trade, not a faster trainer. They measure the two-partition event likelihood, not an entire training update, its optional forward-hidden extra objective, posterior query or draw.

The unchanged enumeration and gradient checks, plus six retained-parts versus recomputed-parts comparisons, finish with `62 passed in 36.33s` on dgx. No new mathematical or paper deviation is introduced by this rearrangement.

## Where the port interprets or departs

- **Surrogate gradient, kept.** `event_nll` passes no gradient into the potentials and byte laws of fields revealed in the condition (`chain_likelihood.rs:69`, "Revealed fields carry no potential gradient (S2 A.1)"; `swept_derivatives`). The value is unchanged; the gradient there is not the derivative. Implemented by detaching those entries; tested against that definition.
- **Range repair, kept as mathematics.** A log product recomputes as an exact log-sum-exp every output whose shifted mass is at or below `V · tiny / eps` (`chain_log_product.rs:1-24`), so posteriors keep log masses far below the floating range. The Rust shift by the gate's row maximum is not reproduced (it cancels exactly).
- **Not ported:** `ordered_endpoints` (no production caller); the power-of-two batching of slot queries and Rust's fixed kernel tiles; `span_band.rs`, `span_prior.rs`, `document_product.rs` (head parts that produce the endpoint potentials), `relation_domains.rs` (the head's masking of the relation potential), `factor_constraints.rs` (extraction's ontology rules). They produce or check the circuit's inputs; their port belongs to the head and extraction.
- **Coordinates.** The call works in each document's compact axis; `circuit.compact_evidence`, `to_rows` and `endpoints_to_rows` translate. Canonical laws and proposal events use the boundary map `[D, V, C]` instead of the Rust `FieldReference` and token byte offsets; the grouping is the same.
- **Draws.** The values are read in the call's precision (Rust reads 32-bit values into 64-bit host numbers), so a uniform within rounding of a class boundary may pick the neighbour.
- **Rust kernels against the plain formula** (from reading the code; the recorded calls are a sanity check only, see the report): every kernel computes its stated formula. The departures are numerical (range repair, gate row shift, tiling), except the surrogate gradient above, which is kept on purpose.

## Tests (`tests/dre/circuit/`)

- Exact enumeration in 64-bit (`dre/circuit/oracle.py`, port of `chain_oracle.rs` `Toy`/`RawToy` with every evidence kind): log evidence, event likelihood with partial labels, probabilities summing to one over the legal facts, posterior relation and alias laws, slot and role queries, draw frequencies, Eq. (9) flows.
- `assert_gradients` on every input of the call and of the module (head outputs, encoder values, slot features), with two documents in one row and padding.
- Recomputed likelihoods and gradients equal retained program parts in 64-bit, both with one-document-slot tiles and with a shared tile, including repeated aliases, pair lists, impossible arms and partly revealed endpoint sets.
- Packing: documents in one row equal the same documents in separate rows; values at padding change nothing.
- Snapshot 12400 loads by name with every shape checked (`@pytest.mark.reference`).
