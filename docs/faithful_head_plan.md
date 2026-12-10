# A paper-faithful relation head: target, work packages, owner decisions

This source-based design and its slot/span measurements remain as requirements and provenance for the Python port. Rust file names and implementation-status statements below are historical at their recorded commits (or `78e1624` when unpinned), not another supported build. See the [current Python plan](pytorch_port_plan.md) and [implementation notes](README.md) for what runs now. Superseded companion documents are preserved in [soft-diffusion history](references/soft_diffusion.md#history-rust-build-retirement).

Written 2026-11-20 on branch `faithful-head-plan` from `codpula-audit` at `3918fb5`; the audit it builds on is `docs/codpula_paper_audit.md` in this tree. Documents only: no code was changed, nothing was built or run.

**The rule.** Faithful to S1 and S2 first. A departure is allowed only as a **NECESSARY ADAPTATION** (fields per fact instead of tokens, pointers into the source text, a set of facts, EMPTY, partial labels, supplied entities or ontology at run time) or as an **OWNER REQUIREMENT** (quoted), each named with its reason. Cost is not a reason to stay unfaithful (owner, 2026-11-20: "I am not interested in cheap, i am interested to stabilize the architecture. The rule is that it should be first faithfull and then we should make nessesary adaptations").

**Owner addition, 2026-11-20 (exact words, relayed by Main):** "If you want you can use extra mlps for learned parameters or per slot desicions etc etc, as long as this is still a true diffusion. This should allow you to be more flexible, than just use the circuit". "True diffusion" is read here as three things that every learned addition must leave intact: (1) the forward masking process; (2) a denoiser that is a normalised distribution over the hidden fields given the revealed ones, with exact normalisation and exact conditional queries; (3) a training objective derived from that process. §A6 checks every learned addition against these three.

**Labels.** Every statement carries one: **READ** names the place (paper section/equation, or `file:line` in `soft-mask-b` at `144edd0`, the code the audit read); **PROVEN** follows from a short argument given on the spot; **GUESS** is an expectation only a measurement can settle. Every element of the target carries one tag: **FAITHFUL** (paper place), **NECESSARY ADAPTATION** (reason) or **OWNER REQUIREMENT** (quote).

**Sources read for this plan (2026-11-20).**
- S2: Shao et al., *Learning to Couple* (Codpula), [arXiv:2610.25723v1](https://arxiv.org/abs/2610.25723): §2–§5 Eq.(1)–(12); App. A.1 (PC configurations, Table 5, "Shared training settings"), A.3.1, A.3.4, B.2, B.3, B.4, B.5 with Table 17; D.1 Eq.(14)–(16); Algorithms 1–3; E Eq.(17)–(21); F.1 Eq.(22); F.2 Eq.(23)–(27).
- S1: Hersche et al., *Soft-Masked Diffusion Language Models*, [arXiv:2510.17206v2](https://arxiv.org/abs/2510.17206): §3.1 Eq.(3), §3.2 Algorithm 1, §3.3, App. A Algorithm 2, App. B.1.
- Anemone, the EM variant S2 A.1 names: Liu, Shao, Van den Broeck, *Rethinking Probabilistic Circuit Parameter Learning*, [arXiv:2505.19982v2](https://arxiv.org/abs/2505.19982), §5.1 (momentum on flows).
- S0: bootstrap `docs/SPEC.md` at `0e493054`: §0.1, §0.2, §6.1, §8.1, §9.
- Project: `docs/codpula_paper_audit.md`, `docs/soft_masked_diffusion_design.md`, `docs/references/soft_diffusion.md`, `docs/true_soft_diffusion_design.md` §24.1 (gold fact order); the measurements of peer SoftMaskRestart in `dre-soft-mask-b/.agents/SoftMaskRestart-state.md` (READ as that file; this plan did not re-measure).

## Summary

- **Circuit.** One hidden Markov chain per document over all 5Q fields: slot 0's five fields, then slot 1's, … in gold source order. One transition matrix W shared by every edge (S2: "Transition parameters are shared across positions"). An absorbing END state entered only at slot boundaries replaces EMPTY handling, the 16 document roots, the count node and the count network; the number of facts is where the chain stops. Per-slot gates (Eq.(11)) on W and on the stop node; the stop gate is the per-slot existence signal the owner's 2026-11-20 note allows.
- **Partial labels** (~92% of documents) get an exact likelihood: the labelled facts are an ordered subsequence of the fact sequence with unknown gaps; P(labelled facts) is one forward recursion with a match counter (§A1.7). Training draws the gaps from their exact posterior; at the all-hidden state the expected gradient is the exact gradient of log P(labelled facts) (PROVEN, Fisher identity). Checked negatives fold into the same event as absence constraints instead of auxiliary losses.
- **Training** is S2 Eq.(7): the joint of all hidden target fields, w(t) = 1/t, continuous t, inside S1's two-pass soft mask; revealed potentials gradient-masked; Eq.(9) with Anemone momentum and the paper's step schedule; the gate head in its own group at 1e-3; no auxiliary losses; a circuit-first phase before joint training because the circuit is rebuilt.
- **Decoding** is S2 Algorithm 3 with K = 12: one network pass, a joint draw at temperature γ on ψ only, confidence selection, δ deferral; plus the owner's learned re-masking, scored on the same circuit with each revealed field's potential row held from when it was hidden. The output is the final document; fact probabilities are trajectory frequencies; the owner's expected-F1 rule sits on top.
- **Soft evidence** (owner 2026-11-02) has two placements; only the one after Eq.(10)'s normalisation "conditions the circuit" as the owner's words say. It is recommended, for the owner to confirm (C3).
- **Open owner decisions** (Part C): 1,024 states (faithful) versus 64; Eq.(7) versus the step event; soft-evidence placement; chain stop versus a count network; and the learned additions the 2026-11-20 note opens.

## Part A. Target architecture

### A0. Notation

- A document has N source tokens (N ≤ 512, READ `config.rs` `max_document_tokens` default 512) and Q slots, Q = `query_count(N)` = max(256, ⌈N/2⌉) rounded up to a power of two, so Q = 256 for every training document (READ `triplet_head.rs:67`; the gold capacity check is `production_triplet.rs:197-200`).
- Slot i has five fields f ∈ {R, s₀, s₁, o₀, o₁}: relation, subject start/end, object start/end. A positive tuple x ∈ F has a positive relation and four endpoints in "source token or NONE"; the EMPTY slot is ∅ = (EMPTY, ⊥, ⊥, ⊥, ⊥).
- S is the number of latent states (S2: 1,024; today 64). G = 32 gate groups per axis (S2 Table 5), group width b = S/G.
- K = 12 is the number of decoding calls (OWNER REQUIREMENT, 2026-11-16: "no need further test, 12 is enought", READ `references/soft_diffusion.md:60`).
- ψ_{i,f} is the network's potential vector for field f of slot i at the current call; π^f_z the base distribution of state z for field kind f; g^f_{z,i} the modulated input distribution (Eq.(10)).

### A1. Circuit

#### A1.1 What S2 builds

- READ (S2 A.1 "PC configurations"): "homogeneous hidden Markov models with 1,024 latent states per position, compiled into probabilistic circuits"; sequence length 32 (16 for SDAR); "Transition parameters are shared across positions"; categorical leaves over the full vocabulary.
- READ (S2 Eq.(10), §4.1): all input nodes over position i share one ψ_{t,i}; each input node n has its own π_n, part of ω; the local normaliser is kept in likelihood and differentiation.
- READ (S2 §4.2 Eq.(11), Table 5): one gate grid per circuit call, 32×32 at 1,024 states, so b = 32; zero log-gates give W.
- READ (S2 F.1 Def. F.1–F.2, Eq.(22)): smooth and decomposable; visible tokens are indicator evidence, masked inputs sum to one.
- READ (S2 A.3.2): sequence length is handled by EOS: "EOS-based early stopping". GUESS: inside a 32-token block the PC treats EOS as an ordinary vocabulary value; S2 says nothing more.
- GUESS: S2 does not say whether π_n is shared across positions; "homogeneous" in HMM usage shares both transition and emission. Here emissions must differ by field kind anyway (NECESSARY ADAPTATION: each field kind has its own support).

#### A1.2 The chain for this task

**Positions.** 5Q positions in the order R₀, s₀₀, s₁₀, o₀₀, o₁₀, R₁, … (slot by slot, slots in gold source order). FAITHFUL (S2 A.1: one HMM, positions in sequence) with a NECESSARY ADAPTATION: positions are fields of facts, with heterogeneous supports.

**States.** S positive states plus one END state.
- S = 1,024: FAITHFUL (S2 A.1). S = 64 is an owner decision recorded 2026-10-24 (READ `.agents/SESSION_REPORT.md:522` in the main checkout: "User decisions: … 64 states; no EM optimizer"; the "no EM optimizer" half was later replaced by the 2026-11-16 approval of Eq.(9), READ `references/soft_diffusion.md:58`). Open: C1.
- With S = 1,024 and the 32×32 grid, b = 32, exactly S2's Table 5 setting (PROVEN: 1,024 / 32).

**Transition.** One row-normalised W ∈ ℝ^{S×S} for every edge between positive states: the four edges inside a slot and the edge from o₁ of slot i−1 to R of slot i. FAITHFUL (S2 A.1). Today the four within-slot edges already share one W (READ `joint_circuit.rs:59-99`, audit §1); the slot-to-slot edge joins the same tie. The alternative, a second matrix for the slot edge, is C5.

**Stop node (the count).** At the boundary before slot i (1 ≤ i < Q), every positive state z at o₁ of slot i−1 is a sum node with two children: stop, weight s(z), which enters END; continue, weight 1 − s(z), which enters R of slot i through W. Before slot 0: a scalar stop weight s₀ and the initial law ρ over S states for R₀. At boundary Q stop is forced (capacity).
- NECESSARY ADAPTATION (S0 §0.1 EMPTY_SLOT; S0 §9 a set of facts of unknown size). It is the HMM form of S2's EOS: an end value after which every position is the end value. Equivalent PROVEN form: an HMM over S + 1 states whose slot edge is [(1 − s(z)) W(z,·), s(z)] and whose within-slot edges never enter END.
- END is absorbing: W(END, END) = 1; its relation leaf is δ_EMPTY, its endpoint leaves δ_⊥. Positive states never emit EMPTY or ⊥.
- PROVEN, why END is entered only at boundaries: entering inside a slot would emit a positive relation with ⊥ endpoints, an illegal tuple; with stop only at boundaries every path emits only legal slots and the circuit has no mass on illegal tuples.
- PROVEN: C = min{i : slot i is EMPTY} is the chain's stopping time; slots ≥ C are ∅ with probability one.

**Leaves (Eq.(10)).** For a positive state z, slot i and field f:
g^f_{z,i}(v) = π^f_z(v) ψ_{i,f}(v)^{1/γ} / Σ_{v′} π^f_z(v′) ψ_{i,f}(v′)^{1/γ}, over the slot's legal positive support (relation domain without EMPTY; source tokens plus NONE for endpoints); γ = 1 in training.
- One ψ per (slot, field), shared by all S states: FAITHFUL (Eq.(10)).
- Endpoint bytes: the leaf of an endpoint token is ψ(t)·P(b|t) summed over the byte b inside it, and γ tempers that whole potential (S2 §5): at γ ≠ 1 the token's potential is ψ(t)^{1/γ}·Σ_b P(b|t)^{1/γ} (`ChainCall::byte_sums`), and the byte inside a drawn token is drawn from P(b|t)^{1/γ} normalised, so the drawn (token, byte) follows the tempered joint. Held rows score r_f with the byte sums of the call they were held at; the temperature-1 leave-one-out and marginals use plain ψ (Σ_b P(b|t) = 1).
- π^R_z(r) ∝ exp(w^R_z · e_r), e_r the encoded relation definition: NECESSARY ADAPTATION (ontology supplied at run time) and owner decision (relations defined by supplied definitions, audit §2 citing git `8354cc3`).
- π^f_z(t) ∝ exp(w^f_z · h_t), h_t the encoder output at token t: NECESSARY ADAPTATION (pointers into the source; there is no fixed vocabulary to hold a table).
- PROVEN: END's leaves are deterministic, so Eq.(10) gives g = δ whatever ψ is (the normaliser cancels ψ(EMPTY), ψ(⊥)). The network's EMPTY logit and ⊥ potentials therefore have no effect and are removed. A slot's existence enters only through the stop node and its gate.
- Conditional bytes inside a token, alias sums of canonical boundaries, positive NONE: unchanged, NECESSARY ADAPTATION (raw byte offsets, S0 §0.1, §9; audit §1 verdict).

**Gates (Eq.(11)).** Per slot i the network outputs:
- a 32×32 log-gate grid G_i, applied to W on the five edges into and inside slot i: W_i = RowNorm(W ⊙ (exp G_i ⊗ 1_{b×b}));
- a 32-vector of stop log-gates, one per row group of states, on the stop node at boundary i;
- for slot 0 only: a 32-vector of gates on ρ and one gate on s₀.
- Form: FAITHFUL (Eq.(11)). One grid per slot instead of one per circuit: S2's circuit is a 32-position block; ours is a 5Q = 1,280-position document, and the slot is the unit a fact occupies. Tagged NECESSARY ADAPTATION; per-document is C6.
- PROVEN: on a two-child stop node, RowNorm with gate G on the stop child gives logit P′(stop | z) = logit s(z) + log G. A gate on the stop node is therefore exactly an Eq.(10) potential on a binary "slot i holds a fact" variable (binary leaf: logit shifts by log ψ(1) − log ψ(0)). The two framings of a per-slot existence signal coincide.
- W_i is never materialised: W_i v = D⁻¹ Σ_c exp G_i[g(z), c] (W_{·,c} v_c) with the row sums precomputed per group block (PROVEN: Eq.(11) gates are constant on b×b blocks). Cost per edge S² + S·G.

**Structure check.** Each slot is a product of its five fields' leaves along the chain; both children of a stop node cover all remaining fields (END's child is the product of the indicator leaves of every remaining slot). PROVEN: smooth and decomposable (S2 F.1 Def. F.1, F.2), so Z and every conditional are exact in one pass.

#### A1.3 What replaces the 16-root mixture, the count node and the count network

- **16 roots** (READ `triplet_head.rs:40,430-442,469`): removed. Between-fact dependence runs through the chain state. PROVEN: with zero gates the slot edge is W itself, an Eq.(9)-trained coupling shared by every document, where today zero root deltas give no coupling at all (READ audit §1, `joint_circuit.rs:1556-1558`). The root δ/π networks were the "naive parameterization" S2 §4 avoids.
- **Count node and negative-binomial count network** (READ `count_node.rs:4-12`, `count_network.rs:1-16`): removed. The count is the stopping time; its law comes from s(z) (intrinsic, Eq.(9)) and the per-slot stop gates (network).
- PROVEN, flexibility: any law of C given x_t can be written with hazards h_i = P(C = i | C ≥ i); when s(z) is constant inside a gate group the stop gate sets each hazard freely; otherwise the hazard also depends on the state that ended the previous fact.

**Comparison asked by the owner's 2026-11-20 note: pure chain with END versus a learned count/existence network feeding the circuit.**

| | A. Chain stop node + per-slot stop gate (recommended) | B. Count network as a root sum node |
|---|---|---|
| Form | Stop node per boundary; weights s(z) (Eq.(9)) gated per slot by the network (Eq.(11)) | Root sum node over c = 0..Q with weights κ(c ∣ x_t) from a network (e.g. a (Q+1)-way softmax of the document hidden); child c = chain of exactly c positive slots then END |
| True diffusion | PROVEN: RowNorm keeps every row normalised; Eq.(7) unchanged | PROVEN: a sum node over normalised children is normalised; P(x, C = c) = κ(c) · (aₓ forward mass after c slots), one forward pass; Eq.(7) unchanged |
| Count depends on facts | Yes: hazard depends on the state at the end of the previous fact and on per-slot context | Only through x_t; given x_t the count is independent of what the chain emits |
| Paper basis | S2's EOS handling in HMM form | Not in S2; a document-level node S2 does not have |
| New parameters | S + 1 stop weights, a 32-wide output on the existing gate head | One more network, plus a choice of law family or a (Q+1)-way softmax |
| Partial documents | Only "the chain does not stop before the last labelled fact" (PROVEN §A1.7) | The same information |
| Cost | Q·S per pass | Q per pass plus the network |

Recommendation: A (C4). B's only advantage is a direct document-level count signal; A's per-slot gates read the same document context through the network.

#### A1.4 No duplicate fact, shared entities

- READ (`true_soft_diffusion_design.md` §24.1): gold facts are sorted by the subject entity's first mention (byte start, end), then the object entity's first mention, then the predicate ID, then the full sorted mention lists.
- PROVEN from that key: (a) two copies of one entity fact have equal keys, so a duplicate sits next to its original; (b) all facts with one subject entity are contiguous, and within them all facts of one (subject, object) pair are contiguous.
- So "no duplicate" and "shares the subject of the previous fact" are relations between **adjacent** slots, which is what a chain couples. Today they couple only through 16 roots (PROVEN in audit §1: mutual information of any two slots ≤ ln 16 + ln(Q+1)).
- PROVEN, capacity: everything slot i+1 learns from slot i's hidden values passes through one S-valued state, so their mutual information is at most ln S nats: 4.2 at S = 64, 6.9 at S = 1,024.
- Exact exclusion of every duplicate (zero mass on x_{i+1} = x_i for every tuple) would need the state to name the tuple; the chain expresses it approximately, as S2's HMM expresses token agreement. GUESS: enough in practice, because ψ already concentrates each field on a few candidates and the state only chooses among those.
- Non-adjacent facts (one object entity under different subjects) couple only through the network's graph mixer and through the chain step by step (PROVEN: chain conditional independence given the state between them).
- Output: a final sample is a sequence; reading it as a set merges exact duplicates (PROVEN: set semantics of S0 §9). The learned duplicate detector goes (§A5).

#### A1.5 Exact inference and its cost

Per circuit pass and document, with N tokens, Q slots, S states, G = 32:

| Term | Cost | Note |
|---|---|---|
| Base leaf tables π^f_z(t), π^R_z(r) | 4·S·N·H + S·\|R\|·H | Once per document: h is fixed (encoder runs once, S0 §9) and w changes only at updates |
| Normalisers Σ_v π ψ per (slot, field, state) | 4·Q·S·N + Q·S·\|R\| | Needed for revealed fields, marginals and draws |
| Transitions, forward and backward | 2·(5Q − 1)·(S² + S·G) | Gated W never materialised |
| Stop nodes | Q·S | |
| Byte conditionals | 4·Q·N·B̄ | Independent of S; folded into ψ as today |
| Alias sets (several canonical boundaries of one raw span) | Σ\|set\|·S per evidence field | One summed evidence value per field |
| Mention alternatives of one fact | (\|subject mentions\| + \|object mentions\|)·S² per slot | Factorises at the s₁→o₀ edge (PROVEN) |
| Supplied mentions (S0 mode 1) | (\|M_s\| + \|M_o\|)·S² per slot | Same factorisation |
| Partial labels, all-hidden pass (§A1.7) | × (L + 1) on the transition term, inside a band | Only in the alignment pass |
| Absence constraints | n_absent · 5·S² per slot | §A1.7 |
| δ and leave-one-out at decoding | two forward–backward passes | PROVEN below |

- PROVEN, δ on a chain: with forward messages α and backward messages β computed under evidence e_C (all candidates fixed), ℓ(C∖{i}) = Σ_z α_i(z) β_i(z) with field i's leaf replaced by 1, for every i at once; ℓ({i}) comes the same way from the pass under e_∅. So the 2m + 1 queries of S2 D.1 cost two forward–backward passes here, not 2m + 2 circuit evaluations.
- Arithmetic at Q = 256, N = 512, H = 512: transitions 2·1,279·S² ≈ 10.5M multiply-adds at S = 64 and 2.7G at S = 1,024; normalisers 4·Q·S·N = 33.6M and 537M; base tables 4·S·N·H = 67M and 1.07G. GUESS: at S = 1,024 a training document costs about 10 GFLOP over its 2.8 passes, well under a second per update on the GB10.
- Numerics: 1,280 positions in f32 with a per-position scaled forward (normalise each message, keep its log scale). GUESS: f32 suffices; the compensated two-FP32 log kernels (`circuit_log.rs`, `circuit_message.rs`) were written for five-position chains. MEASURED (2026-11-27, snapshot 8166, document 16): linear scaled f32 rows did not suffice at decoding temperature 0.1; a revealed leaf about 87 nats from the states the right message carried flushed the backward messages to zero. Messages are now log masses per state with a log scale, and the transfer's product shifts each state group to its own largest entry (`chain_kernels.rs`).
- Leaf normalisers (`log_product`, log Σ_v e^{a + b} of a tempered potential a and a table b): one row and one column shift for the whole product lost terms below f32's range, so N(z) came out clamped (−87.3) or −∞ with nothing raised (the regression at 95 and 200 nats). MEASURED (2026-11-27, snapshot 8166, extraction and gold measurement of documents 16, 4 and 17, about 6,600 products): table column contrasts at most 35.3 nats (endpoints; relations 0.3), tempered potential contrasts up to 473.6; in 57 products checked against f64 no state was lost and abs(log-value error)/max(abs(exact log N), 1) was at most 5.9e-7. These documents were about 52 nats from the limit, but the learned linear projections have no range restriction. A trial with 62 ln 2 levels and a host read per product passed the regression but slowed one extraction comparison from 80.12 to 119.07 s (+48.6%) and was not merged. The replacement (`chain_log_product.rs`) retains the shifted GEMM and checks each output on device: at most V·MIN_POSITIVE shifted mass can flush, so above V·MIN_POSITIVE/EPSILON its relative range error is below machine epsilon. Only outputs failing that test take a streaming joint log-sum-exp and matching exact adjoint correction, in the kernels that also write the ordinary value and the adjoint products. No mass is clamped or given an epsilon, no large joint tensor is formed, and the ordinary path has no host read. Its own tests count repaired outputs and compare values and both adjoints with f64 and the earlier finite, correct path. MEASURED cost (one pair each, no repeat): the same extraction comparison on the CPU backend 80.12 → 82.04 s (+2.4%); a cold profiled update on the GPU, microbatches 187.77 → 189.75 s (+1.05%, before the kernels were merged into one pass each and with the new kernels' compilation inside it), while the relation encoder, which has no log product, moved +3.1 s in the same pair.
- Memory: forward messages 5Q·S·4 bytes = 5.2 MB per document at S = 1,024.

#### A1.6 Supplied spans, ontology and facts in one chain

- Supplied entity mentions (S0 §0.1 mode 1): a slot's (s₀, s₁) must be one supplied mention. Adjacent-position pair constraint; exact as the transfer Σ_{m ∈ M} D_{s₀}(m.start) W_i D_{s₁}(m.end) (D = diagonal of the leaf values), the same for (o₀, o₁). NECESSARY ADAPTATION (supplied entities). Replaces today's positive-branch span blocks (READ `joint_circuit.rs:1531-1554`).
  Queries under supplied mentions (marginals, the joint draw, c_i, held-row r_f, δ, revealed ∅) treat each pair as one position: α at the pair's entry and β after it are the program's segment boundaries, a mention's mass is Σ_{z,z′} α(z) g_z(m.start) W_i(z,z′) g_{z′}(m.end) β(z′), an endpoint's marginal sums the mentions with its value, and the draw takes (mention, state before the pair) jointly given the state after it. A held ψ row of one endpoint reweighs its pair's mentions, so a revealed ∅ of an endpoint is scored with its held row too. Tests: supplied-mention T2, T4, T6 against enumeration.
- Ontology at run time: the relation leaf normalises over the document's supplied domain; e_r is encoded from the supplied definition, so new labels need no new parameters. NECESSARY ADAPTATION plus owner decision (definitions).
- Supplied fields are revealed and never re-masked (Eq.(22) indicators). OWNER REQUIREMENT (D2 edit rationale: "Keep user-supplied constraints fixed").

#### A1.7 Partial labels in one chain: derivation

**The question.** With one chain over slots in source order, a partly labelled document gives L labelled facts A₁ < … < A_L (sorted by the §24.1 key; each A_k is the set of its mention-level alternatives) and possibly checked negatives (a set 𝒩 of tuples known false). The complete sorted fact list has C ≥ L facts; the labelled ones sit at unknown positions p₁ < … < p_L with unlabelled facts in the gaps: before p₁, between p_k and p_{k+1}, after p_L. Where are the gaps, and what is the exact probability of what was observed?

**The observed event.** E = {sequences that contain A₁, …, A_L as an ordered subsequence, contain no tuple of 𝒩, and stop}. The gap contents and C are summed.

**Disjoint decomposition (leftmost matching).** Read the slots left to right with a counter k (labelled facts matched so far). At a slot holding x: if x ∈ A_{k+1}, advance k; else stay. PROVEN (standard subsequence argument): a sequence contains A₁…A_L as an ordered subsequence iff this greedy reading ends with k = L; the greedy reading gives each such sequence one alignment p(x), so E is the disjoint union over alignments a of E_a = {slots p_k hold A_k; every gap slot before p_{k+1} avoids A_{k+1}; every slot avoids 𝒩}.

**Recursion.** For slot i ≥ 1 and a set T of tuples let M_i(T) be the S×S transfer from the state z at o₁_{i−1} (after the continue choice) through W_i into R_i, emitting a tuple of T across the slot's five fields, to the state z′ at o₁_i. M_i(F) has all fields hidden (every leaf sums to one). Let a_i[k] ∈ ℝ^S be the mass of "slots < i read, counter k, chain still running, state z at o₁_{i−1}"; s_i(z) is the gated stop weight at boundary i. Slot 0 starts from the initial law instead: a_1[k] collects (1 − s₀) ρ M_0(·), with M_0 entering R₀ from ρ rather than through W.
- match: a_{i+1}[k+1] += (a_i[k] ∘ (1 − s_i)) M_i(A_{k+1});
- gap: a_{i+1}[k] += (a_i[k] ∘ (1 − s_i)) [M_i(F) − M_i(A_{k+1}) − M_i(𝒩)] for k < L, and [M_i(F) − M_i(𝒩)] for k = L;
- end: P(E) = Σ_{i=L}^{Q} a_i[L] · s_i, with s_Q ≡ 1 (capacity), s_i the gated stop weights.

PROVEN: A_{k+1} and 𝒩 are disjoint subsets of F (a labelled fact is not a checked negative), so the bracket is a transfer over a set of tuples and is entrywise nonnegative; every term is a sum over disjoint sets of complete sequences, so P(E) is exact. This is the **exact marginal likelihood of the labelled facts** under the circuit of the current state. At the all-hidden state it is the model's probability of the observation.
- Evaluation of the bracket (2026-11-20, after run r19 stopped at step 7994 on negative flows): a slot program evaluates it as transfers over a partition of the allowed tuples — relations in no excluded set; for each relation of a set, subject pairs in no set with that relation; for each (relation, subject pair) of a set, object pairs in no set with both — never as M(F) − M(A) − M(𝒩). Every row then has nonnegative mass, so messages, adjoints and flows are sums of nonnegative terms, and the exclusion is of the union of the sets, so a set listed twice or two overlapping sets are excluded once. The difference needed disjoint sets, which the event's own evidence does not keep: with c revealed, the condition and the target both carry 𝒩, so their conjunction lists every absent set twice, and the joint subtracted the absent mass twice (r19 step 7994, document klue-re-v1_train_00017: 56 sets listed twice, slot-0 continue flow −5.32 in f32 and −5.32 in f64; the condition's flows were nonnegative). Formed as a difference in f32, the bracket also loses its relative precision wherever the excluded tuples carry nearly all of a state's mass. The alignment pass's counter recursion still forms the difference from its own disjoint lists (forward only, clamped at zero).
- Grouping (2026-11-20, cost of r19's joint updates): relations whose excluded (subject pair → object pairs) maps are equal share their rows, their values summed in the relation segment, and so do the subject pairs of such a group that exclude the same object pairs. The rows remain the same partition of the same tuples, so the value and flows are unchanged; their number follows the distinct exclusion patterns, not the sets. One annotated pair whose other labels are judged false gives one group however many labels it has, and with c revealed on a gap slot the labelled fact A_k joins that group when it shares the pair.

**Cost.** Each slot advances L + 1 counters, but only inside the band k ≤ i, L − k ≤ Q − i; M_i(F) acts on all counters as one S×S by S×(L+1) product; each M_i(A_{k+1}) is one alternative-factorised transfer. The negative transfers M_i(𝒩) cost |𝒩| · 5·S² per slot. PROVEN.

**Alignment posterior.** Forward filtering, backward sampling over (counter, state) draws an alignment a (and an alternative for each labelled fact) exactly from P(a ∣ E). PROVEN (standard for chains).

**Training state on a partial document.** Draw (a, alternatives) from the all-hidden circuit's posterior (the existing detached all-hidden pass). Place A_k's chosen alternative on slot p_k. These are the target fields O (5L fields). The gap slots and the tail are never revealed and never scored as values. Add one binary target variable c = 1["every gap slot before p_{k+1} avoids A_{k+1}, and every slot avoids 𝒩"]. Mask each of the 5L + 1 variables with probability t (forward process, S2 A.1). The circuit evaluates c exactly with the bracket transfers above: as a condition when c is revealed, as part of the target when it is hidden. The network is not shown c; it is never shown it at extraction either.
- PROVEN: x₀ = (labelled fields at a, c) is a fixed-length vector and the denoiser is exact, so S2 App. E applies unchanged: n_d·Eq.(7) ≤ ELBO(x₀), App. E's length being this document's n_d = 5L + 1. The loss weight is Eq.(7)'s w(t) alone; the length belongs to the bound (§A3.1).
- PROVEN, exactness at the all-hidden state: with a ~ P(a ∣ E) under the all-hidden circuit, E_a[∇ log P(E_a)] = ∇ log P(E) (Fisher identity: P(E) = Σ_a P(E_a), ∇P(E) = Σ_a P(E_a)∇log P(E_a)). The expected gradient of the t = 1 term is the exact gradient of the marginal likelihood of the labelled facts. Full objective: −log p(E) ≤ E_{a∼q}[n_d E_t w(t)(−log p(x₀^{M_t} ∣ x_t))] + E_q[log q(a)] for any q; here q is the all-hidden posterior, drawn detached. Its value is reported, it carries no gradient.
- This replaces the prefix placement (labelled facts on slots 0..L−1, READ design §B5), which in a chain would teach false adjacencies: it says the first L facts of the document are the labelled ones.

**Exhaustive documents** (~8%): C = L is observed, slots 0..L−1 hold the gold facts, END at L. The only latent part is the alternative of each fact, drawn the same way. Checked source-false negatives are implied by the event (PROVEN: the event fixes the whole set) and are not scored again.

**What partial documents teach about the count.** PROVEN: E is closed upward in the stop index (a sequence of E that stops at c, continued by any facts that avoid 𝒩, is still in E). A partial document therefore never penalises a later stop; it only penalises stopping before the last labelled fact, which is true of the complete document too. The stop law beyond that is learned from exhaustive documents. GUESS: the remaining risk is that which facts got labelled is not random (missingness depends on the facts), not a bias of this likelihood. A second risk, not read here but reported by peer LiteratureScan (`docs/literature_scan_20261120.md`, branch `literature-scan`): Re²-DocRED (EACL 2026) finds Re-DocRED missing about 27% of facts, so even "exhaustive" counts would be lower limits and the stop law would be learned too early. That is C18.

### A2. Inputs

1. **Eq.(10) potentials and local normalisation.** As §A1.2. Training at evidence temperature 1 (READ S2 A.1). S2 keeps the top-1,024 candidates in training and the full vocabulary at decoding (READ §4.1, B.2). PROVEN: every support here is at most 1,024 values (relations ≈ 100, endpoints ≤ N + 1 = 513), so the top-1,024 is the full support. FAITHFUL; the contract's "full legal support" (READ `references/soft_diffusion.md:41`) asks the same.
2. **Eq.(11) gates.** As §A1.2. Input: each slot's final hidden state, which reads the soft-masked query (READ `triplet_head.rs:504-551`). FAITHFUL form, per slot (§A1.2).
3. **Hard evidence.** Revealed and supplied fields enter as Eq.(22) indicators: g^f_{z,i}(v) evaluated at the value, using this call's ψ_{i,f}, with the gradient on that ψ masked (S2 A.1 "gradients on observed evidence are masked"; D.1 "an observed variable contributes its probability under the modulated input distribution"). FAITHFUL.
   - Existence: a revealed EMPTY at slot e is the indicator "stopped at or before boundary e"; a revealed positive field at slot i is the indicator "continued through boundary i". Both are univariate evidence on the binary stop choices (PROVEN), as today's count limits (READ `count_node.rs:17-22`) were.
   - GUESS: the network's ψ at a revealed field is never trained (its gradient is masked) and may sit close to a point mass on the shown value, so that g^f_z(v) ≈ 1 and the revealed value informs the states mainly through the network. Measured by the mean entropy of ψ at revealed fields; the alternative (ψ ≡ 1 there, g = π) is C16.
4. **S1 soft mask at the network input.** A hidden field's input is (1 − λ_f) E_MASK,f + λ_f Σ_v μ_f(v) E_f(v), λ_f = ω_s σ(ω_a(−H(m_f) − ω_b)). FAITHFUL (S1 §3.1, Eq.(3)).
   - S1's mixture is over the top-k of m_f, renormalised. READ (S1 §4, App. C.3): k = 3 is the chosen setting; the full-vocabulary variant (softmax with a learned temperature) "did not show a conclusive benefit". READ (S1 App. C.8): on code "k = 1, 3 and 5 perform best, with degrading performance at higher k values".
   - Full support is an OWNER REQUIREMENT of the contract (`references/soft_diffusion.md:41`: "`Z` uses the full legal support (S0 §6.3) where S1 uses renormalized top-k"), not a task necessity. Faithful is k = 3. Open: C17.
   - m_f is the circuit's marginal (training: detached first pass at the same state; extraction: previous call), including EMPTY and ⊥ mass; μ_f is m_f restricted to its top k and renormalised (μ_f = m_f under the contract's full support).
   - The six scalars keep today's start values from the measured entropies (READ `triplet_head.rs:57-65`: relation LB −3.3, endpoint LB −1.8). λ uses the entropy of the full m_f as in S1 Eq.(3).
5. **Soft evidence for hidden fields (owner 2026-11-02 "evidence soft masking is essential"; kept 2026-11-20, READ `references/soft_diffusion.md:67`).** Not in S1 or S2; OWNER REQUIREMENT in either placement.
   - **(i) Inside the potential (S2's "evidence" place):** ψ′_{i,f}(v) = ψ_{i,f}(v) · m_{i,f}(v)^{κλ_f}, then Eq.(10).
     - Can: reshape that field's own conditional when it is drawn, scored or used as a target.
     - Cannot: change any other field, any other slot, the stop law or Z. PROVEN: a hidden input sums to one (F.1), whatever its potential. Cannot act on EMPTY, ⊥ or existence at all (deterministic END leaves cancel ψ, §A1.2).
     - Adds no information: the network reads m through the soft mask and could add κλ log m to its own logit (PROVEN).
   - **(ii) After normalisation, as a likelihood factor (virtual evidence):** p(x ∣ x̃_t) ∝ p̃(x; θ_t, ω) · Π_{hidden f} m_f(x_f)^{κλ_f}; Z by the same single pass (univariate evidence functions, the tractability S2 F.1 cites).
     - Can: move every other field, slot and the stop law through the states, i.e. it conditions the circuit. It acts on existence: the stopped branch at boundary c carries the product of the EMPTY/⊥ factors of slots ≥ c (suffix products, PROVEN exact).
     - Cannot: guarantee a gain. The population optimum is κ = 0 (READ design §A5 ii), because m is a function of the state the network already sees. The measured pathology belongs to this placement: κ drifted to −0.066 / −0.028 within 48 updates and call-1 F1 fell 0.281 → 0.205 (READ SoftMaskRestart-state, run-1 8016→8040).
     - True diffusion: p(x₀ ∣ x̃_t) stays a normalised conditional given the soft-masked state (S1 §3.2's proxy state x̃_t = sm(x_t, p̃)). PROVEN.
   - **Which meets the owner's words.** The contract's D3 text: "The same state conditions the circuit as soft evidence whose strength is zero at ρ=0 and grows with ρ" (READ `references/soft_diffusion.md:25`). Only (ii) conditions the circuit; (i) touches only the field's own value. **Recommended: (ii), tied to λ_f, κ per family, starting at 0, in the soft-mask scalar group. For the owner's confirmation (C3).** The pathology is diagnosed, not removed (owner 2026-11-20): §B5 lists the measurement (gold log P with and without the factor on the same frame, which SoftMaskRestart notes does not exist yet).

### A3. Training

**1. Objective: S2 Eq.(7) is the faithful one.**
- READ (S2 Eq.(7), App. E Eq.(17)–(21)): L(ω, φ) = E_{t,x₀,x_t}[w(t) log p(x₀ ∣ x_t)], the joint of all masked positions; t ∼ U[0,1), each response token masked independently with probability t (A.1); w(t) = α̇_t/(α_t ρ(t)) = 1/t for linear masking and uniform t; L·Eq.(7) ≤ ELBO.
- Our per-step revealed-fields event (K · −log P(x₀,R_j ∣ x_j), READ design §B3) is in neither paper. It is a tighter bound (READ design §A2), an improvement, not a NECESSARY ADAPTATION; under the rule it goes now (C2). The audit listed the full joint as optional; under the rule it is required.
- **Derivation for this task.** Per document, x₀ is the vector of n_d target variables: every field of every gold slot plus END for exhaustive documents; the 5L labelled fields plus c for partial documents (§A1.7). S2 Eq.(7) as written: L(ω, φ) = E_{t,x₀,x_t}[w(t) log p(x₀ ∣ x_t)], the joint of the masked variables, with no length factor (S1 Eq.(2) likewise: (1/t) Σ over masked positions, no 1/L). Per document loss:
  ℓ_d = w(t) · (−log p(x₀^{M_t} ∣ x_t)), w(t) = 1/max(t, 10⁻²), computed as ℓ(revealed) − ℓ(revealed ∧ targets), one event query.
  - FAITHFUL. App. E's L (Eq.(19)–(20): Σ_{i∈M_t} log p(x₀^i ∣ x_t) ≥ |M_t| log p ≥ L log p, so L·Eq.(7) ≤ ELBO) belongs to the bound, and S2 drops it ("Because L is fixed and positive, maximizing this lower bound is equivalent to maximizing Eq.(7)"). −log p(x₀^{M_t} ∣ x_t) already sums over the ≈ t·n_d hidden variables, so it grows with the document by itself. The batch sum is divided by Σ_d n_d over the update: a per-target mean, which sets the scale only.
  - The Eq.(9) flows are the gradient of this loss in the zero log-ω perturbations, so they carry the same w(t)/Σ n_d per document; the byte factors ψ(t, b) = ψ(t)·P(b ∣ t) are part of the same document NLL and take the same weight.
  - t continuous in [0, 1) as S2 A.1 (FAITHFUL). Decoding with K = 12 calls is independent of training's t (S2 decodes at many budgets with one trained model, Table 17).
  - READ (S2 Table 5): "Inv.-mask weighting 10⁻²" in five of six runs, undefined in the text. GUESS reading: w(t) = 1/max(t, 10⁻²). Adopted as the paper's setting.
  - On exhaustive documents the slots ≥ L are EMPTY. Only the stop at L is a variable: END at slot L implies the rest, PROVEN by absorption.
  - **Empty tail (owner, 2026-11-20: "go with your recomendations").** Training keeps Codpula's form, padding unsupervised: x₀ is the document's real fields plus the stop, and the fields after the stop are neither corrupted nor scored one by one. S1 App. B.2 instead masks and scores padding. Codpula's form is kept because decoding is Codpula's block form (§A4) and never treats tail fields as candidates: a revealed ∅ implies every later field, and those fields are never ranked, re-masked or committed one by one; so training and decoding treat the tail the same way. No code change.
- **S1 two passes.** With probability p_sm = 0.8 a detached first pass at the same x_t gives m; the attached second pass reads the soft mask; Eq.(7) is evaluated on the second pass. FAITHFUL (S1 Algorithm 1 with S2's joint loss in place of S1's factorised one; S1 App. C.3 for 0.8).
- **Passes per document:** detached all-hidden (alignment and alternatives, §A1.7) + 0.8 detached first pass + 1 attached = 2.8, as today (READ design §C).

**2. Gradient mask.** ψ of revealed and supplied fields detached in the attached pass. FAITHFUL (S2 A.1). Closes audit item 5 (READ `triplet_head.rs:464-466`: today revealed ψ get gradient through their per-state normalisers, PROVEN in audit §2).

**Gradient of the event query.** The event NLL is differentiated in closed form, not by recording the recursion: one forward and one backward pass on the plain device give, per document, the posterior quantities that are the derivatives of log Z — each leaf's α ∘ e^leaf ∘ β / Z (so ψ's gradient is each value's posterior mass minus its share of the Eq.(10) normaliser), the expected count of each gated transition minus its share of the row normaliser n_i (gate grid), the stop, continue and start posteriors (stop and slot-0 gates), P(count = c) (END factors), and with the normalisers held the Eq.(9) flows. Slot programs (§A1.6–A1.7) run their transpose with the signs carried, each slot recomputed from its stored input. One custom operation (`chain_likelihood.rs`) takes the head outputs, keeps these derivatives and returns them times the incoming weight; the flows arrive as the gradient of a zero perturbation of log ω. PROVEN equal to differentiating the recursion (log Z is multilinear in the leaves, transitions and gates; checked against central differences in every input).

**3. Parameter groups.**

| Group | Update | Source |
|---|---|---|
| Intrinsic ω: ρ, W, s(z), s₀ | Eq.(9) dual flow in F.2 Eq.(27)'s form: ω′(n,c) ∝ ω(n,c)(ω(n,c)ρ_n + αF⁺)/(ω(n,c)ρ_n + αF⁻), T = 1/ρ_n with ρ_n the model's own reach, "the probability that a generative traversal of the current circuit reaches node n" (one unconditioned sweep of the detached all-hidden call, `ChainCall::reach`; the tied W counts the expected transitions out of a state); flows F⁺ from targets ∧ revealed, F⁻ from revealed (Algorithm 2) | FAITHFUL |
| Momentum on flows | F_m ← 0.9 F_m + 0.1 F, used as F_m/(1 − 0.9^{T+1}) | READ Anemone §5.1; S2 A.1 "Anemone EM with momentum 0.9". GUESS: applied to F⁺ and F⁻ separately (S2 does not say) |
| EM step α | 0.2 → 0.1: flat for the first 10% of updates, then cosine to the last | READ Table 5, Dream (joint runs: 1,000–10,000 of 10,847; 105–1,050 of 1,050). NECESSARY ADAPTATION: the update counts scale to our run length |
| Leaf projections w^R, w^f | AdamW in the network group | NECESSARY ADAPTATION: content projections, not tables (S2 would put π_n in Eq.(9), §4.1) |
| Gate head (transition grid, stop gates, slot-0 gates) | Own group, lr 1e-3, outside the global clip | READ Table 5 "Router LR (Both) 10⁻³"; A.1 clipping only for LLaDA2.0. GUESS: AdamW, constant rate, weight decay 0 (not stated) |
| Network (query, attention, graph mixer, heads) | AdamW 2e-4, warmup, cosine, weight decay 0.05, clip 1.0 | Today (READ `config.rs:76-88`). S2's adapters are LoRA on a pretrained dLLM at 1e-6–2e-4; ours is a head network trained from scratch. GUESS: keep |
| Soft-mask scalars (6) and κ (2) | AdamW 1e-2, warmup then constant, outside the clip, no weight decay | READ S1 App. B.1 ("then keeping it constant"); today they follow the cosine (READ `config.rs` comment on `soft_mask_learning_rate`), which changes |
| Same-entity linker | Own parameters on the frozen encoder's h_final, no gradient into the head | READ `production_triplet.rs:1374`, `config.rs:119` (`freeze_encoder` true) |

- READ, accumulation (Table 5 "Block accum. threshold", blocks of 32 positions): updates add Σ_d w(t_d)F_d, Σ_d ρ_d, documents and target variables to pending sums kept in `circuit_momentum.bpk`; once the pending target variables reach 64 × 32 = 2,048 (circuit-first, LLaDA-1.0-8B two-stage columns) or 400 × 32 = 12,800 (joint, Dream-v0-7B columns), one Eq.(27) step uses the per-sequence averages F_B = ΣF/D and ρ̄ = Σρ/D (F.2: the batch average, weights w(t) included), momentum folds F_B once per step and T counts steps; α is the schedule's value at the update that takes the step. NECESSARY ADAPTATION: a position is a target variable (5L + 1 per document).
- Eq.(27) at ρ_n = 0 and at a small ρ_n (2026-11-21, revised again). The reach sweep exponentiates log W in f32, so once every way into a state is below about e^-103 its ρ_n is exactly 0 while its flows can be positive. S2 F.2 says what to do there: "Rows with zero batch flow are left unchanged; unreachable nodes are also left unchanged." So a row with ρ_n = 0 in f32 keeps its weights bit for bit (this replaces the earlier floor of ρ_n at 2⁻¹⁴⁹). At a small positive ρ_n a child with F⁺ = 0 < F⁻ moves as ω′ ≈ ω²ρ/(αF⁻): its log weight about doubles each step and in f32 reaches −∞ (an exact zero, a silently deleted edge, or an infinite stop logit) after about 122 such steps in a row. S2 has no floor or pseudo-count; its Prop. 3.1 (i) keeps ω′ > 0 for every finite step. So an updated child keeps a log weight of at least ln 2⁻¹⁴⁹ ≈ −103.28, the log of the smallest positive f32 (below it the weight is 0 wherever it is exponentiated); a child already below that keeps its own weight, and a child at −∞ (structurally absent) stays absent (tests: 200 steps for a transition row and a stop row). A step refused anyway leaves the momentum, T and the pending sums as before the update. NECESSARY ADAPTATION of the arithmetic only: f32 weights and reach.

**Training-side numbers: where they come from (review item 16, 2026-11-21).** MEASURED by `.agents/tf-data-stats.ts` (Bun, Spark CPU) over all 26 prepared `train.jsonl` files. Tokens come from the training tokenizer's own SentencePiece build (`spm_encode`, vendored 0.2.1) on the NFC text, line by line. This is exact because the model has identity normalization and no dummy prefix, and none of its 131,072 pieces contains "\n", so "\n" is always its own byte-fallback token and segmentation never crosses it. Every document's token bytes were checked against its text bytes. 11,915,691 documents: 11,501,786 kept, 413,905 skipped as longer than 512 tokens (as the loader does); 68 were not NFC.
- Slot count Q = max(256, ⌈N/2⌉) rounded up to a power of two. It was introduced with the triplet head (`670652b`, 2026-10-29) and no derivation is recorded. For N ≤ 512 it is 256 for every training document. Distinct facts (subject, object, label) per kept document: mean 4.0, median 3, 99% 16, 99.9% 34, 99.99% 74, maximum 905. Exhaustive (Re-DocRED) documents, 2,896: mean 27.8, 99% 76, maximum 142. Maximum facts per document by token-length bin (64-token bins up to 512): 36, 191, 142, 337, 342, 292, 586, 905. Facts per token: 99.9% 0.35, maximum 2.08. The rule "the smallest power of two that holds every training document" gives Q = 1,024, i.e. 5Q = 5,120 chain positions. The rule's ⌈N/2⌉ term (one fact per two tokens) holds for 99.9% of documents but not for all. Q is unchanged: 1,024 would quadruple the chain length and change the decoding width. This is a decision for the owner, with the numbers above. A 99.99% rule would give 128 (74 facts).
- Span prior width 28: introduced in `b6d489b` (2026-10-29) with no derivation; the width embedding's shape depends on it, so changing it changes the bundle. Gold mention lengths in tokens over the kept documents (119,348,104 mentions): 99% 13, 99.9% 22, 99.99% 46, maximum 418; 47,353 mentions (0.040%) are longer than 28 and get no span prior. Rules: "every gold mention" gives 418; "99.99% of mentions" gives 46; 28 covers 99.96%. Width is unchanged pending the owner's choice of rule.
- Network AdamW (lr 2e-4, warm-up 100 in `OptimizerConfig`'s own default, but a fresh production run writes `ProductionOptions.warmup_steps` into its config instead: 500 unless the options file sets it, so the 100 applies only to configurations built outside `production_train`; final fraction 0.1, weight decay 0.05, β 0.9/0.999, ε 1e-8, clip 1.0): introduced in `670652b` (2026-10-29) with no recorded source. Paper values: the lr matches S2 Table 5's adapter rate for LLaDA-1.0 Math (2×10⁻⁴); S2's weight decay is 0.1 (LLaDA rows) or 0.01 (Dream), so 0.05 matches neither; S2 clips only LLaDA2.0, at 1.0, and S1's language-model script clips at 1.0 (S1 finetuning uses 7.0); S1 B.1 warms up for 2,500 steps and then holds the rate constant, and S1's finetuning uses cosine with a 0.03 warm-up ratio; β and ε are Adam's defaults, stated by neither paper. No rule on the data decides these numbers. They stay as they are, recorded as inherited, except the lr, which has S2's value.

**4. Circuit-first phase.**
- READ (Table 5 caption; A.1 "SFT on LLaDA"): two-step runs "first train the PC with the backbone frozen and then train the adapter with the PC fixed", used for the LLaDA family; Dream and SDAR train jointly.
- Applies here: yes, because the circuit is rebuilt (slot edge, stop node, END, possibly 1,024 states) under a trained network.
  - Phase 1: network and gate head frozen, gates at zero (READ Table 5: S2's two-stage LLaDA rows have a dash in both router rows, so neither stage trains a router and their circuit runs with W itself); train ω by Eq.(9) at LLaDA's step 0.3 → 0.03 (Table 5) and the leaf projections by AdamW, on Eq.(7), until the validation Eq.(7) loss stops falling. The zero gates are what this phase saves (`phase_gates`, `production_loop.rs`), so a converted grid does not survive it.
  - Phase 2: joint, as S2's Dream and SDAR runs (our network has always been trained jointly with its circuit), the gate head trained at its own rate 10⁻³ (Table 5 "Router LR (Both)"). After phase 1 it starts at zero gates, which is S2's joint runs' start ("its uniform initialization", A.1). A run that starts in the joint phase directly from a converted bundle keeps the converted 32×32 grid (§B4) and trains it at the same rate (review item 13, 2026-11-21).

**5. Auxiliary losses.** READ: S2 A.1 "without … an auxiliary cross-entropy loss"; S2 B.4: the backbone outputs "are not optimized as standalone denoising probabilities"; S1 Algorithm 1 has one loss.

| Today (READ `production_triplet.rs:1081-1105`, `config.rs:115-118`) | Target |
|---|---|
| Coverage cross-entropy on pre-circuit pointer logits (0.1) | Removed (S2 B.4) |
| Duplicate loss (0.1) | Removed; adjacency coupling in the chain (§A1.4) |
| Source-false −log(1 − P(tuple at slot)) on exhaustive documents | Removed: implied by the exhaustive event (PROVEN, §A1.7) |
| Partial-negative and boundary-error negatives | Folded into the observed event as absence (§A1.7, variable c). NECESSARY ADAPTATION (partial labels with known false facts; S0 §8.1 keeps hard negatives) |
| Alias log r with gradient | Replaced by the exact posterior draw of alternatives and alignment (Fisher identity, §A1.7); value reported only |
| Evidence-span head (0.1) | Open: C11 |
| Span prior's own Bernoulli mention likelihood L_span (weight 1, divided by the scored intervals) | Removed (review item 11, 2026-11-21): S2 A.1, B.4. The span prior's interval scores are token priors inside the endpoint ψ, so it trains through Eq.(7) only |
| Same-entity links (0.1) | Kept outside the head: own parameters, frozen encoder input. NECESSARY ADAPTATION (S0 §9 entity IDs) |

### A4. Decoding

**S2's algorithm, as written.** READ (§5; Algorithm 3; D.1; A.3.1; B.3):
1. One backbone pass per step; temperature γ on the potentials only: g^{(γ)} ∝ π ψ^{1/γ}.
2. Condition on the visible tokens; draw all masked positions under consideration jointly.
3. Select candidates 𝒞 by a token-wise rule (low confidence, margin or entropy; Codpula's own refined distribution ranks better than the backbone's at moderate budgets, B.3).
4. If |𝒞| = 1 commit it; else δ_i = |ℓ(𝒞) − ℓ(𝒞∖{i}) − ℓ({i}) + ℓ(∅)| (Eq.(12), (16)); commit {δ_i < τ}; if empty, commit argmin δ.
5. Deferred candidates are reconsidered next step; at the step cap every remaining position is committed.
6. Commits are absorbing; no extra backbone pass; the output is the final sequence.

**Blocks (S2, READ 2026-11-20).** Quoted:
- Algorithm 3, "Dependence-adaptive decoding of one block": "1: Current sequence x; active block ℐ; candidate width w; threshold τ > 0; step cap M. 2: for k = 1, …, M do 3: 𝒰 ← {i ∈ ℐ : x^i = [MASK]} 4: if 𝒰 = ∅ then 5: break … 8: if k = M then 9: 𝒮 ← 𝒰 ▷ complete the block 10: else 11: Select a set of candidates 𝒞 …".
- §5: "We first form proposals for all masked tokens under consideration (e.g., those in the current block for block diffusion)."
- Table 4 (A.1): block length 32 for LLaDA-1.0, LLaDA-2.0 and Dream, 16 for SDAR-b16. A.1, training: the response predictions "are then divided into 32-token blocks for circuit training".
- A.3.2, Table 11: "maximum generation length 10,240, block length 32, response-anchored block grids, and EOS-based early stopping". "Consequently, fixing the number of tokens decoded per step does not fix the total number of generated tokens or denoising steps: these also depend on when each generation terminates." "More aggressive parallel decoding can delay EOS prediction, increasing the number of generated blocks."
- A.3.4, Table 12: "generation length 512, block length 32"; the uniform decoder's overhead is stated for "Any step budget".
- Budgets are stated as tokens per step: 2, 4, 8, 16 (Tables 1–3, 9, 10, 13), 1–32 for SDAR-b32 (Table 14); with a 32-token block that is 16, 8, 4, 2 steps per block.
- Earlier blocks are visible context: Algorithm 3 takes the "current sequence x" and decodes only ℐ; A.3.3 (Tolerator baseline): "LLaDA2.0's block causal attention is trained with completed preceding blocks; refining each block before proceeding preserves this structure".
- Positions after EOS: S2 states only that generation stops (no further blocks); it says nothing about positions of the EOS block after the EOS.

This task, block form (built 2026-11-20, `reverse.rs`):
- A block is 32 chain positions; position = slot · 5 + field, cut from position 0. 32 is not a multiple of 5, so a block is 6.4 slots and block edges fall inside slots (block 0 = slots 0–5 and fields R, s₀ of slot 6). Literal choice: S2's blocks are fixed position counts on a grid anchored at the response start, whatever the tokens mean (a word can straddle two blocks); whole-slot blocks of 30 or 35 positions would be a number of ours. A 256-slot document is 40 blocks.
- Active block = the block of the first hidden field in chain order. Candidates and the width come only from its hidden fields; later blocks stay hidden and are marginalised by the joint draw (which runs over the whole chain); earlier blocks are revealed context.
- End: a revealed ∅ implies every later field (step 8), so once the active block has no hidden field the next block opens only if no revealed ∅ has ended the list; the fields after the end are never candidates. A ∅ re-masked inside the active block reopens the fields it implied (test `completed_blocks_are_fixed_and_a_remasked_end_reopens_the_active_block`). NECESSARY ADAPTATION (a set of facts of unknown size): the EOS is the stop of the chain, its block's remaining positions are implied ∅.
- Completed blocks are fixed (owner, 2026-11-20: "go with your recomendations"; S2 Algorithm 3 decodes one block given the sequence before it). Re-masking competes only among the revealed predicted fields of the active block; fields of completed blocks are never re-masked and a completed block never reopens. Every block has at most M calls, so a document has at most M calls per block opened. This weakens D2 (approved deviation of 2026-11-20 in `references/soft_diffusion.md`). Until 2026-11-20 re-masking ran over every revealed predicted field of every block and a re-masked field of an earlier block reopened that block; on converted-7992, document 16, the M = 8 extraction did not finish in 2,531 calls (BlockDecoding r3).
- Calls: `guidance.block_steps` = Algorithm 3's step cap M, one setting. S2's budgets give M = 32 / (tokens per step). Default M = 8 (4 tokens per step, the intermediate budget at which B.5 prefers γ = 0.1). The number of calls per document is not fixed: it is M per block opened, as under S2's EOS stopping (A.3.2).
- Cost for a 46-fact document (230 positive positions, end at position 230, in block 7, so 8 blocks), at about 15 s per call (Main's figure; the measured one-document seconds are in the BlockDecoding report):

  | reading | calls per block | calls | seconds |
  |---|---|---|---|
  | S2, 2 tokens per step | 16 | 128 | 1,920 |
  | S2, 4 tokens per step (default) | 8 | 64 | 960 |
  | S2, 8 tokens per step | 4 | 32 | 480 |
  | S2, 16 tokens per step | 2 | 16 | 240 |
  | owner's K = 12 applied per block (not an S2 budget; 32/12 ≈ 2.7 tokens per step) | 12 | 96 | 1,440 |
  | owner's K = 12 per document (the form before blocks) | 1.5 on average | 12 | 180 |

  The end's block may finish before M calls when its ∅ is committed early; a list that never ends opens all 40 blocks (320 calls at M = 8).
- Noise levels: training corrupts a fraction t ∼ U[0, 1) of the real fields plus the stop. Inside a block the uniform width w_k = ⌈|𝒰| / (M − k + 1)⌉ hides 1, (M − 1)/M, …, 1/M of the block, levels training covers; with K = 12 per document a block got 1–2 calls and r19's call 1 took the whole first draw and its stop (105 fields). Across blocks the state is not one training level: earlier blocks are fully revealed and later ones fully hidden (D6: measure this mismatch, not assumed away).
- Alternatives kept here, not built: (a) K = 12 calls per document spread over blocks — the block count is unknown before the end is drawn, so no fixed per-block share exists, and at 8 blocks a block gets 1–2 calls; (b) K = 12 per block — our K on another unit, not an S2 budget. The owner chooses M from the one-document numbers (BlockDecoding report, 2026-11-20).

**Current slots-born revision.** H139 supersedes the block and place rules for remasking below. A learned per-field logit selects revisions on nonterminal calls. The stored ψ row contributes an exact temperature-one leave-one-out probability and the next soft state for the re-masked field. Codpula proposal dependence still reads the draw's original condition. See [the H139 adaptation](references/soft_diffusion.md#extra-adaptation--learned-field-revision-h139).

**Historical block design.** Per trajectory, per call k = 1..M of the active block (M = `block_steps`), state = revealed fields (supplied and predicted), hidden fields with soft masks m, and for every revealed predicted field the ψ row held from the last call at which it was hidden.
1. **Pass.** One network pass on the soft-masked state (S1 Algorithm 2; none at k = 1). Circuit C_k at temperature γ; revealed fields as indicators with this call's ψ (as in training).
2. **Joint draw.** x̂ ∼ C_k(hidden ∣ revealed), exact forward-filter backward-sample over the whole chain, stop included. FAITHFUL. Its forward pass under the revealed fields is the pass the confidence (step 4) and δ (step 7) read: one pass per call serves the three (`ChainCall::condition_pass`); its backward sweep runs only when a score needs it. Since 2026-11-26 (H110) δ is decided before any re-mask, so it always reads this pass; until then a re-mask before step 7 changed δ's condition and took a new pass. On document 16 (block_steps 8, R = 1, burn.toml applied) this took the call from 9.97 s to 7.30 s with identical decisions.
3. **Last call of a block (k = M).** Commit every hidden field of the block from x̂ (Algorithm 3 lines 8–9, "complete the block"); the document stops when no field is hidden. FAITHFUL.
4. **Confidence.** Every hidden field i is scored at its drawn value x̂_i by the log-probability of the event its commit asserts, given the revealed fields and, for a ∅ only, that the list reached its slot (low-confidence rule, Codpula confidence, B.3; GUESS: S2's "confidence" is the probability of the proposed value; at the same γ, D.1: probabilities at the circuit's evidence temperature). ĉ is the drawn count.
   - Positive field at slot j < ĉ: c_i = log C_k(x̂_i ∣ revealed), its exact marginal at the drawn value. It contains log C_k(count > j ∣ revealed): the commit asserts the slot exists and pays for it, free only where a revealed field already makes it certain. Tried and replaced: c_i − log C_k(count > j ∣ revealed) (existence not paid). On r17 (converted-7992, document 16) it took every place for positive fields and committed no ∅, and the drawn count rose call by call 23, 84, 91, 104, 96, 130, 159, 182, 189, 243, 256, 256 (the capacity; gold 46): each commit asserted existence for free and each new draw, conditioned on it, ran on past it.
   - ∅ field at slot j ≥ ĉ: the stop hazard c_i = log C_k(count = ĉ ∣ count ≥ ĉ, revealed). At j = ĉ it is the field's own decision. At j > ĉ the ∅ follows from the stop at ĉ with certainty, so its probability along the chain is hazard(ĉ) · 1: it takes the score of the decision it follows from, ties with the ∅ at ĉ (field order puts ĉ first) and never outranks a positive field the hazard does not outrank.
   - All from the call's one forward–backward pass (count law and field marginals). Checked against enumeration in T6.
   - NECESSARY ADAPTATION (a set of facts of unknown size). S2 ranks tokens inside its active block, stops generating once a block ends in an end marker, and leaves padding unsupervised (A.1, Algorithm 3), so its confidences never compare a real token with padding. Here every field below the stop bound is a candidate. Its plain marginal at a ∅ in slot j is P(count ≤ j ∣ revealed), near 1 in the far tail, and those fields took the places. Measured with the plain marginal (r15, document 16, the 11 non-final calls):

     | call | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
     |---|---|---|---|---|---|---|---|---|---|---|---|
     | ∅ places | 107 | 107 | 106 | 106 | 105 | 105 | 105 | 105 | 100 | 105 | 81 |
     | positive places | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 24 |

     so real content was committed almost only at the last call. The hazard form keeps the candidate set (every non-implied hidden field, independent of the drawn values), so the reverse process under random selection still outputs the circuit's joint (T15). Making the stop one candidate was tried and reverted: the candidate set then depended on the drawn count and T15 random-selection total variation rose from 0.0050 to 0.0925.
5. **Learned re-masking (OWNER REQUIREMENT, 2026-10-19: "Remasking (revision) is learned, not a fixed rule", READ `references/soft_diffusion.md:48`).** For every revealed predicted field f of the active block (completed blocks are fixed, owner 2026-11-20): r_f = log C_k^{(f)}(v_f ∣ revealed ∖ {f}), where C_k^{(f)} is this call's circuit with field f's ψ replaced by its held row. Same quantity and same form as c_i (the probability of a field's value given all other revealed fields, on this call's circuit), so one ranking compares both kinds, and the network never scores a value it was shown. This is the audit's re-adaptation 1. It answers the measured self-confirmation: leave-one-out scores of shown values rose by ≈ 1.5 nats after reveal (READ SoftMaskRestart-state: kept −1.65 → −0.15, re-masked −2.78 → −1.10). A revealed ∅ at slot e (the only revealed ∅ that competes, the lowest): r_f = log C_k(count = e ∣ count ≥ e, revealed ∖ {f}), the stop hazard of step 4, its own stop bound removed and the next-lowest revealed ∅ still bounding. PROVEN: f carries no soft evidence (it is revealed), so hidden in the event its leaf sums to one in every state and the held row and this call's row give the same value.
6. **Width and places.** w_k = ⌈|𝒰| / (M − k + 1)⌉ over the active block's hidden fields 𝒰, the uniform width that completes the block at its M-th call (32 / M tokens per step, S2's budget unit); it is Algorithm 3's candidate width w. Before blocks (to 2026-11-20) it was ⌈|hidden| / (K − k + 1)⌉ over all 1,280 fields, about 107 per call; r19 call 1 committed the whole first draw. Places P_k = |revealed predicted in the active block| + w_k. Rank the active block's revealed predicted fields and its hidden fields together by score (r_f, c_i) and take the top P_k:
   - revealed predicted outside the top: re-masked (they become hidden; their soft-mask row is set at step 9);
   - hidden inside the top: candidates 𝒞.
   - One ranking across field kinds with different support sizes: NECESSARY ADAPTATION (heterogeneous fields). GUESS: it favours relations over endpoints early; logged per kind.
   - Slots-born decoding since 2026-11-26 (H110, `src/reverse.rs`): every reveal mark is a candidate, δ (step 7) is decided first, and the held predictions H then compete only with the selected candidates S (fallback included) for their |H| places: rank H ∪ S by descending score, held first on ties, then field order; re-mask exactly H ∖ Top_|H|(H ∪ S); commit all of S, even below the cutoff. A held field is re-masked only for a candidate that commits. Until then a held field could lose its place to a mark that step 7 then deferred.
7. **Dependence deferral.** δ_i on C_k conditioned on the revealed set the draw used (since 2026-11-26, H110; before, on the kept revealed set after step 6's re-masks), from two forward–backward passes (§A1.5); a single candidate commits; otherwise commit {δ_i < τ_δ}, else argmin δ; deferred candidates stay hidden. FAITHFUL (Eq.(12), Algorithm 3 lines 7 and 12–19). This replaces the Bernoulli(1/j) reveal marks, which forced call-1 reveals at random (READ SoftMaskRestart-state: mean p ≈ 0.09 at call 1, and call 2 re-masked 65% of them). Until the owner's 2026-11-20 "go with your recomendations" the code committed the w_k candidates of lowest δ instead.
   - δ uses the plain joint (Eq. (12)), not the conditional scores of step 4. A ∅ candidate at slot e only bounds the stop: its leave-one-out ℓ(𝒞 ∖ {i}) sums the joint pass's stop terms over the boundaries the other candidates allow, so no extra pass. When another ∅ candidate stays at a slot ≤ e the bound does not move, ℓ(𝒞 ∖ {i}) = ℓ(𝒞), and δ_i = −log C_k(count ≤ e ∣ condition) (T6 case with two ∅ candidates in one slot).
   - Slots-born decoding since 2026-12-08 (H165, `src/reverse.rs`): δ and τ_δ no longer decide. A learned keep network decides which of the offered fields an ordinary call keeps, an architectural deviation from Algorithm 3 marked as an extra adaptation (owner 2026-12-08; [`references/soft_diffusion.md`](references/soft_diffusion.md#extra-adaptation--learned-keep-network-h165-owner-2026-12-08)). Since H167 (2026-12-09) every eligible hidden field is offered on every ordinary call, so a deferred field stays hidden and is offered again; a call that opens no slot, keeps no field and accepts no revision is followed by the last call, which keeps every remaining eligible field ([`references/soft_diffusion.md`](references/soft_diffusion.md)).
8. **Implied fields.** Ending the list is one variable, the relation EMPTY, as training reveals END (the relation EMPTY at slot L, never a ⊥ endpoint). A slot's ⊥ endpoints follow from its relation: an endpoint stays a candidate for its positive value, and when the draw puts its slot past the stop, its commit is the relation EMPTY at that slot (the same event, count ≤ slot, so the condition and the reverse law do not change and the candidate set still depends only on the revealed state; T15 under random selection, 200,000 runs: total variation 0.0046). Committing EMPTY at slot e reveals slot e as ∅ and every later slot as ∅ (PROVEN: absorption). Re-masking it (inside the active block) reopens them. Until 2026-11-21 each ⊥ endpoint was its own ∅ commit and set the stop bound alone, a state training never shows (architecture review item 5).
9. **Next soft masks.** m = this call's circuit marginals of hidden fields at temperature 1. A field this call re-masks gets this call's leave-one-out law of it: P(x_f = v ∣ every other revealed field) on its held ψ row, at temperature 1, the law r_f scores (S1 Algorithm 2 line 6: sm reads the current p; `ChainCall::left_out_marginals`). Until 2026-11-21 it kept the stale soft-mask row of the call at which it was last hidden (architecture review item 9). Every hidden field's ψ row is stored as its held row.

**Temperature γ.**
- READ (S2 B.5, Table 17): the best value depends on the budget and is chosen per budget on validation over {0.05, 0.1, 0.3, 0.5}: 0.05 at 2 tokens per step (1/16 of a 32-token block per step), 0.1 at 4 and 8 (1/8, 1/4), 0.5 at 16 (1/2; finer sweep 0.5 / 0.6 / 0.7 gives 11.2 / 11.6 / 11.2%). "τ = 0.1 preferred at the intermediate budgets."
- Here M = 8 calls per 32-position block is S2's 4 tokens per step (1/8 of the block per call), the budget of the γ = 0.1 row.
- Value: the paper's procedure, a validation sweep over {0.05, 0.1, 0.3, 0.5} at the chosen M, scored by validation F1. Until swept: γ = 0.1, the paper's value for intermediate budgets (B.5). No other value is introduced. The learned alternative is C7.
- γ applies to ψ only, never to π, W or the gates (S2 §5), and only in decoding; training is at 1.
- Extra adaptation (H107 candidate 1, adopted on `slots-born` 2026-11-26 by the owner's decision): γ sharpens only which relation given a fact; EMPTY against a fact is decided at temperature 1 per chain state (`../references/soft_diffusion.md`, "Extra adaptation — presence at temperature 1"). Until 2026-11-26 γ also tempered the EMPTY column against each relation value.

**δ threshold τ_δ.** Retired on 2026-12-08 (H165): `guidance.dependence_threshold` and its 0.05 placeholder are gone, and the learned keep network decides which offered fields a call keeps. The paragraph that stood here, with S2's A.3.4 Table 12 and App. C references, is kept in [`references/soft_diffusion.md`](references/soft_diffusion.md#history--s2-dependence-threshold-on-reveal-proposals-superseded-by-the-keep-network-h165-2026-12-08).

**Output.**
- Per trajectory, the final committed document (S2: "the output is the final sequence"). FAITHFUL.
- Its positive slots map to canonical facts: provided entities exactly; predicted spans through the linker's entity IDs (S0 §9). Exact duplicates merge (set). The linker's links are decided per document by the exact expected-F1 rule on its pair probabilities (the owner's 2026-11-19 rule, applied to links): the k most probable pairs, k maximising E[F1] of the links under independent pairs; this replaced the 0.5 threshold on 2026-11-21.
- Fact probability: p(g) = (1/R) Σ_r 1[g ∈ X_r] over R trajectories, the Monte Carlo law of the K-step sampler's output, consistent with what is output.
- Expected-F1 decision (OWNER REQUIREMENT, 2026-11-19, READ `references/soft_diffusion.md:66`): among the top-k by p(g), choose k maximising (1/R) Σ_r F1(S_k, X_r). PROVEN: for a fixed S, the average is an unbiased estimate of E[F1(S, X)] under the sampler's output law. It replaces the per-call inclusion readout and its count law (audit re-adaptation 2).
- The top-k-by-p(g) family is the exact maximiser of expected F1 only when facts are independent. Peer LiteratureScan reports (not read here) that Dembczyński et al. (NeurIPS 2011) give the exact maximiser for any joint law from the quantities P(fact g in the set, set size = s), which the R samples count directly. Same owner rule, exact form: C10.
- R from measured decision stability (C10): `experiments/tools/trajectory-stability.mjs` runs the one-document extraction at each listed R under several sampling seeds and takes the smallest R whose mean agreement F1 between independent trajectory sets is within one standard error of the largest listed R's. Measured 2026-12-09 on the H165 fitted keep-network bundle (model step 12080), the first 10 native-54 validation documents (880 tokens, 16 gold facts), seeds 3, 5 and 7: mean agreement F1 0.270 (R = 1), 0.423 (2), 0.487 (4), 0.642 (8), standard errors 0.073, 0.052, 0.051, 0.031. R = 4 is about five standard errors below R = 8, so the rule selects R = 8 and `readout_trajectories` defaults to 8. Agreement was still rising at 8, so 8 is the largest R measured, not a plateau; the ten documents are short (about 1.6 facts each), so the sample is small. Seconds per document including the gold-likelihood diagnostics: 4.8 (R = 1), 3.5 (2), 4.5 (4), 5.5 (8), 7.9 (16, one seed only). Run files: `experiments/H165-learned-keep-network/readout-trajectories/` on Spark.

### A5. What is removed from the current code, file by file

Paths in `soft-mask-b` at `144edd0`. "Replaced" means the file's job moves into a named new file of Part B; "rewritten" means it stays with a new body.

**`crates/dre-relations/src`**
- `joint_circuit.rs` (5,551 lines): replaced by `chain_circuit.rs`, `chain_queries.rs`, `chain_partial.rs`. Goes: `SharedRootCircuit`, `PreparedSharedRoot`, `CountBranch`, `with_document_root`, `zero_coupling`, `count_slot_masses`, `with_count`, `count_event_factors`, `event_root_log_ratios`, `root_log_posterior`, the per-slot initial law at every slot, the EMPTY/positive branch split, `Leaf::weigh`'s relative-normaliser path. Moves: leaf-domain masking, `RelationDomains`, supplied spans, byte evidence hookup, `JointGoldEvents` (as the target type).
- `joint_circuit_shared_root_tests.rs`: deleted. `joint_circuit_numerics_tests.rs`, `joint_circuit_positive_evidence_tests.rs`, `joint_circuit_relation_domain_tests.rs`, `joint_circuit_supplied_span_tests.rs`: rewritten against the chain.
- `count_node.rs`, `count_node_tests.rs`, `count_field.rs`, `triplet_count.rs`: deleted (stop node).
- `fact_inclusion.rs` and tests: deleted (output from final samples).
- `leave_one_out.rs`: replaced by `chain_queries.rs` (held-row leave-one-out, δ).
- `triplet_completion.rs`: replaced by `chain_partial.rs` (alignment and alternative posterior draws).
- `triplet_influence.rs`: deleted (an intervention gate for the shared-root circuit). GUESS: no other user; the worker checks.
- `duplicate_fact.rs`: deleted.
- `masked_bound_tests.rs`: rewritten for Eq.(7) (T5 below).
- `circuit_message.rs`, `circuit_indexed_message.rs`, `circuit_log.rs`, `circuit_log_fused.rs`, `circuit_document_sum.rs`, `circuit_logflow_trace.rs`, `circuit_logflow.rs`, `circuit_logflow_api.rs`, `triplet_logflow.rs`: written for the five-position chain and the shared root; replaced by `chain_kernels.rs` and `chain_flows.rs`. GUESS: `circuit_leaf_domain.rs`, `circuit_domain.rs`, `circuit_event_leaf.rs`, `circuit_event_reduce.rs`, `circuit_byte_condition.rs`, `circuit_byte_aliases.rs`, `gpu_byte_evidence.rs`, `byte_contraction.rs` are leaf-level and stay; WP1 confirms each.
- `circuit_sample.rs`, `gpu_sampling.rs`: the joint draw becomes the chain's backward sampling; raw-interval completion of a drawn tuple (bytes) stays.
- `gpu_pool.rs`: the 40-draw proposal pool for source-false and partial-negative auxiliaries goes. Absence events come from the checked table and boundary errors directly. GUESS: final tuple scoring moves to `extract`.
- `triplet_head.rs`:
  - goes: `root_input`, `root_output`, `root_prior`, `DOCUMENT_STATES`, `TRIPLET_DRAWS`/`OUTPUT_DRAWS`; the constant evidence-mask query term (`:544-545`, no input, audit §8); the relation EMPTY logit and the ⊥ potentials (no effect, §A1.2);
  - added: stop-gate output; ψ rows for all Q slots every call.
- `graph_attention.rs`: the "H049 phase-2 rows" path goes (no phase two).
- `field_state.rs`: rewritten: the count limits become existence evidence; held ψ rows; implied ∅ tail.

**`src`**
- `counted.rs`: rewritten as the reverse step of §A4. Goes: phase-two slots, `count_summary`, `DocumentCount`, Bernoulli marks, `select_places`' count-limit logic, κλ log m after Eq.(10) (moves to the chain's virtual-evidence input if C3 is confirmed).
- `extract.rs`: the per-call inclusion readout and four-trajectory averaging go; R trajectories run to the end; the duplicate detector call (`:565`) goes; the linker stays.
- `extract/inclusion.rs`: deleted. `extract/count_score.rs`: rewritten as the chain's exact stop law. `extract/decision.rs`: rewritten for sample-based expected F1. `extract/selection.rs`, `extract/steps.rs`, `extract/terminal.rs`: adjusted to final samples and the new per-call statistics (γ, places, re-masked, δ, deferred).
- `eval/count_score.rs`, `eval/modes.rs`, `eval/loss_stages.rs`, `eval/slot_diagnostics.rs`, `eval/diffusion.rs`: count score from the stop law; D9 first/last call reports keep their form; exact −log P(labelled facts) at call 1 added.
- `train/count_network.rs`, `train/production_count.rs`, `train/production_count_tuples.rs`: deleted.
- `train/production_triplet.rs`: rewritten objective (Eq.(7), continuous t, alignment draw, variable c, two passes). Goes: `coverage_loss` (`:388`), `source_false_masks` and loss (`:671`, `:1086`), `partial_negative_events` and tuple loss (`:1482-1549`), `evidence_loss` (C11), duplicate loss (`:1363-1389`), `complete_counted` alias completion, the K-weighted step event.
- `train/production_circuit_optimizer.rs`: adds momentum, the α schedule, ρ, s(z), s₀; drops the no-momentum constant α.
- `train/production_loop.rs`: gate group; soft-mask group constant after warmup; circuit-first phase switch (one config field naming the phase, not a mechanism switch).
- `config.rs`: goes: `span_coverage_loss_weight`, `duplicate_loss_weight`, `alias_loss_weight`, `evidence_loss_weight` (C11), `CIRCUIT_DUAL_FLOW_ALPHA`; policies renamed. Added: γ, τ_δ, R, gate learning rate, EM schedule. (τ_δ was retired on 2026-12-08, H165.)
- `train/checkpoint_conversion.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`, `bin/convert_bundle.rs`: the new converter (§B4).

### A6. Learned additions under the owner's 2026-11-20 note

The note allows small networks where they replace a hand-set number or a rigid structure, as long as the three "true diffusion" properties hold. None is added where the circuit's own exact quantity already answers the question.

| Addition | What the paper does | Why here | True diffusion | Cost | Recommendation |
|---|---|---|---|---|---|
| Per-slot stop gate (existence) from the slot hidden state | No count; EOS tokens (A.3.2) | NECESSARY: unknown number of facts; makes the stop hazard context-dependent per slot | Eq.(11) gate, rows stay normalised (PROVEN §A1.2); objective unchanged | A 32-wide output on the gate head | Yes (part of A1) |
| Document count network as a root sum node | None | Alternative to the stop gate | Normalised mixture (PROVEN §A1.3) | One network | No (C4) |
| Learned decoding temperature, per call | Swept per budget on validation (B.5) | Replaces a value chosen from a grid by a fitted one | A sampler parameter only: training and p(x₀ ∣ x_t) are at γ = 1. PROVEN: a γ trained by the likelihood is redundant, because ψ^{1/γ} = exp(logit/γ) and the network's last layer absorbs any constant 1/γ; so γ must be fitted on decision quality (validation F1), never on the training likelihood | 12 scalars fitted on validation | Later (C7): the paper's sweep first |
| Learned re-masking scorer (MLP) | None (S2 commits) | Owner requires learned re-masking | Steers the sampler only; the denoiser is untouched. It would need training targets 1[v_f ≠ gold] from own-trajectory states on training documents, i.e. extra rollouts, and has no target on unlabelled slots | Rollouts during training | No: the circuit's held-row leave-one-out already answers "how plausible is this value given the rest" (C9) |
| Calibration of fact probabilities for the expected-F1 decision | None | Owner's expected-F1 rule needs calibrated p(g) | Decision layer only, after sampling; fitted on validation (isotonic or a two-input logistic on p(g) and k) | Small | Only if the reliability curve of p(g) on validation is off (C10) |
| Per-call gate for the soft-evidence strength | None | Would replace one κ per family | A factor after normalisation stays normalised by Z (PROVEN §A2.5) | Small | No: κλ_f is already per field through λ_f (S1 Eq.(3)) |

### A7. Grassmann revision plan (2026-12-06)

This plan applies to the present `TripletDenoiser` on `main` at `8521ba64`. Zhang's §3.2 defines the published layer. §6.4 and §8 discuss global invariants and higher-rank planes as future work. The current head uses a bidirectional per-document mixer with learned subspaces, principal-angle routing, an independent Cayley update per subspace and ridge value binding. That mechanism is an **extra adaptation**. [Zhang, arXiv:2512.19428v1](https://arxiv.org/html/2512.19428v1) · [Current call](../crates/dre-relations/src/triplet_head.rs#L575) · [Current mixer](../crates/dre-grassmann-flow/src/lib.rs#L408)

#### What to preserve and what the paper leaves open

| Element | Verdict for the revision | Source |
|---|---|---|
| Map each hidden state into a common lower-dimensional space | **FAITHFUL.** Keep the learned linear reduction. Use ambient width `r = 32` from the paper's language-model setting for the first comparison. This is a cited starting setting. | §3.2 step 1, §4.1 |
| Pair states and compute the full signed wedge | **FAITHFUL.** Keep the rank-two plane. For a receiving slot `i` and partner `j`, use `p[a,b] = z[i,a] z[j,b] − z[i,b] z[j,a]` for every `a < b`. Anchor orientation at the receiving slot. | §3.2 steps 2–3 |
| Neighbor selection | **NECESSARY ADAPTATION.** Sequence offsets and the causal direction depend on sequence order. Pair active slots within the same document using current denoising inputs. The paper permits a set of offsets within a layer or a schedule across layers. Both choices assume sequence order. Here each direction has its own receiving slot, and only the current document state supplies partners. | §3.2 step 2, diffusion D3, D6–D7 |
| Normalize each wedge and aggregate neighbors | **PAPER OPTIONS.** The paper makes per-pair norm division optional and gives summation or averaging as examples. Start with the unnormalized wedge and the mean of valid partners. Make the partner count come from the current document mask. | §3.2 steps 3–4 |
| Project, fuse and finish the block | **FAITHFUL.** Use the learned linear Plücker projection and a per-channel sigmoid gate computed from the concatenated slot and geometric features. Keep the two-input interpolation, LayerNorm and dropout, then the residual feed-forward block with GELU, width `4d` and LayerNorm. Use dropout 0.1 as the paper's reported SNLI setting. Any replacement or omission here is an **extra adaptation** and needs its own stated reason. | §3.2 steps 4–6, §4.2 |
| Inactive and singleton documents | **NECESSARY ADAPTATION.** Exclude padding and inactive slots from pairs and pooling. When a slot has zero partners, pass its hidden state through the fusion input, then apply the block's normalization and feed-forward operations. An active slot with all fields hidden remains eligible. | Diffusion D2–D3, D6–D7 |
| Global frames and value memory | **EXTRA ADAPTATION.** Record the learned initial frame bank, principal-angle soft routing, independently learned Cayley steps, and the Gram-system value fit with its fixed-frame leave-one-out readout as departures. The reference candidate replaces them with pairwise wedges and gated fusion. | §3.2, §6.4, §8 |

The Grassmann module supplies hidden features to the existing circuit. Keep the current soft-state inputs, document isolation, shared document latent and exact joint decoding under [D1–D10](references/soft_diffusion.md#contract). Compare one block at the current call site after `graph_final` to isolate the replacement. If it replaces the bidirectional mixer, remove that mixer's unused parameters, diagnostics, migration entries and callers. The separate causal path had no caller and was removed on 2026-12-09; the bidirectional mixer is the only path in the crate. At migration, copy unchanged tensors and record dropped mixer state and fresh parameters. The old global mixer and the new pairwise maps have different parameter meanings.

#### Candidate designs and order of work

| Candidate | Expected gain and limit | Cost and effort |
|---|---|---|
| **First candidate.** Mean over all other active slots in the same document, using the paper's unnormalized wedges. | Every slot can receive information on the all-hidden call and after intermediate revisions. Uses a shared first moment within each document, so partner effects can cancel. | One masked sum per document plus one wedge per slot. By bilinearity, `mean_j(z_i ∧ z_j) = z_i ∧ mean_j(z_j)`. The same learned affine projection commutes with the mean. Compute the mean with the receiving slot excluded. Low pairing effort. The paper's feed-forward block still adds dense compute. |
| **Source-aware pairs.** Weight partner means by overlap of the visibility-weighted endpoint distributions supplied as input to the current call. Use document-local source positions and exclude NONE. Use the document mean when the overlap sum is zero. | Could keep same-entity messages from being averaged with unrelated slots once endpoint evidence becomes informative. Adds a task-specific weighting rule and can propagate an uncertain endpoint association. | Exact normalized weighted means also move inside the wedge. The source contractions and their gradients still cost memory and time. Medium effort. Consider only if the first candidate shows cancellation or insufficient selectivity. |
| **Per-pair normalization.** Use the paper's optional norm division before projecting and averaging the same document pairs. | Retains pair directions when a few large wedges dominate. Amplifies small wedges and cannot use the mean-input identity. | Requires evaluating pairs, with chunked evaluation if needed. At 256 active slots and `r = 32`, the full ordered wedge tensor has `256 × 255 × 496` elements, about 124 MiB in FP32 before gradients. This is a static estimate of the wedge tensor alone. Higher effort. Use small documents for the first comparison of this option. |

Start with the unnormalized mean because it exercises the published operator, covers all current slots, and permits an exact factorization. The first experiment test in the ledger is the required random-tensor forward and backward timing at the largest supported shapes and on the hardest batches found by scanning the training corpus. Record peak memory and time against the current mixer's training update and extraction. Compare at the same document shapes, dtype and call count. Treat all cost estimates above as static until this replay runs.

Before building the full replacement, follow [the experiment protocol](../experiments/README.md) with a committed entry, independent falsification review, the cheapest surviving tier in `runner.mjs`, and the verdict in `decide.mjs`. The cheap mechanism check uses a direct small pair calculation as an oracle for the factored forward and gradients. Check slot permutation equivariance, packed isolation, singleton and dirty padding, and whether a cross-slot perturbation reaches a fixed receiving slot in the all-hidden and partly revealed states. For a quality comparison, report first- and last-call gold log-probability and F1 side by side, with the growth-free pair, within-trajectory duplicate rate, and the effect of revealing a companion slot on the same hidden target. Expect a measurable companion effect and fewer duplicate predictions at a comparable fact count. A change indistinguishable from paired noise provides no evidence of a benefit. Judge any real effect against measured time, memory, and implementation cost. This plan has no new timing or quality measurements.

## Part B. Work packages

Three workers, disjoint files, fixed interfaces. WP1 lands the interface file (compiling signatures, no bodies beyond `unimplemented` stubs that no test calls) on day 0; the others code against it.

### B1. Interfaces fixed up front

In `crates/dre-relations/src/chain_circuit.rs` (owned by WP1):

```rust
pub struct ChainCircuitConfig { pub hidden: usize, pub states: usize, pub gate_groups: usize } // gate_groups = 32
pub struct ChainCircuit {                       // intrinsic ω and leaf projections
    pub initial: Param<Tensor<1>>,              // log ρ [S]
    pub transition: Param<Tensor<2>>,           // log W [S,S], every positive-state edge
    pub stop: Param<Tensor<1>>,                 // logit s(z) [S]
    pub stop_initial: Param<Tensor<1>>,         // logit s₀ [1]
    pub relation_projection: Linear,            // w^R: H → S
    pub endpoint_projection: [Linear; 4],       // w^f: H → S
}
pub struct HeadOutputs {                        // produced by WP2's head each call
    pub relation_log_potential: Tensor<3>,      // [D,Q,|R|] log ψ; −∞ outside the domain; no EMPTY column
    pub endpoint_log_potential: [Tensor<3>; 4], // [D,Q,N+1] log ψ incl. NONE; −∞ on padding; no ⊥
    pub byte_conditionals: ByteConditionals,    // unchanged type
    pub transition_log_gates: Tensor<4>,        // [D,Q,G,G]
    pub stop_log_gates: Tensor<3>,              // [D,Q,G]  boundary i before slot i (i ≥ 1)
    pub initial_log_gates: Tensor<2>,           // [D,G+1]  ρ groups and s₀
    pub virtual_evidence: Option<FieldLogFactors>, // κλ log m per hidden field (C3 (ii)); None at call 1
}
pub enum FieldEvidence { Hidden, Values(Vec<usize>) } // canonical value set (aliases summed once)
pub struct ChainEvidence {                      // one document
    pub fields: Vec<[FieldEvidence; 5]>,        // per slot
    pub stopped_by: Option<usize>,              // revealed EMPTY at e ⇒ stop at boundary ≤ e
    pub continues_through: Option<usize>,       // revealed positive at i ⇒ continue through boundary i
    pub absent: Vec<TupleSet>,                  // 𝒩 (alternatives included)
    pub gap_constraint: Option<GapConstraint>,  // variable c of §A1.7, with its revealed/target role
}
impl ChainCircuit {
    pub fn call(&self, encoder: &SourcePointerContext, heads: &HeadOutputs, temperature: f32) -> ChainCall;
}
impl ChainCall {
    pub fn log_evidence(&self, evidence: &[ChainEvidence]) -> Tensor<1>;                       // ℓ(e)
    pub fn event_nll(&self, target: &[ChainEvidence], condition: &[ChainEvidence]) -> Tensor<1>;
    pub fn flows(&self, target: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> ChainFlows; // F⁺, F⁻
    pub fn marginals(&self, condition: &[ChainEvidence]) -> FieldMarginals;                     // incl. stop law
    pub fn sample(&self, condition: &[ChainEvidence], uniforms: &ChainUniforms) -> ChainSample;
    pub fn scores(&self, condition: &[ChainEvidence], proposal: &ChainSample, held: &HeldRows) -> CallScores; // c_i, r_f, δ
    pub fn labelled_subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], uniforms: &ChainUniforms)
        -> SubsequenceDraw;                                                                     // log P(E), alignment, alternatives
}
```

- `field_state::MaskedState` (WP2) gains `held_rows() -> &HeldRows`, `implied_empty_from(slot)`, `to_chain_evidence(&self) -> Vec<ChainEvidence>`; WP3 reads these, does not write the file.
- `config.rs` belongs to WP2; WP1 and WP3 ask WP2 for fields.

### B2. Packages

**WP1 — the chain circuit** (worker 1). New: `chain_circuit.rs`, `chain_queries.rs` (event NLL, marginals, draw, c_i, held-row r_f, δ by two forward–backward passes), `chain_partial.rs` (counter recursion, absence transfers, posterior draw of alignment and alternatives), `chain_flows.rs` (Eq.(9) flows for ρ, W, s, s₀), `chain_kernels.rs` (device forward/backward with per-position scaling, block-gated W), `chain_oracle.rs` (host f64 enumeration for tests), `chain_circuit_tests.rs`, `chain_partial_tests.rs`. Deletes and rewrites every `crates/dre-relations` file of §A5 except `triplet_head.rs`, `graph_attention.rs`, `field_state.rs`, `triplet_head_tests.rs`; updates `lib.rs`.

**WP2 — head and training** (worker 2). `triplet_head.rs`, `triplet_head_tests.rs`, `graph_attention.rs`, `field_state.rs`, `src/train/production_triplet.rs`, `production_triplet_tests.rs`, `production_circuit_optimizer.rs`, `production_loop.rs`, `production_query.rs`, `production_gold_likelihood.rs`, deletes `count_network.rs`, `production_count.rs`, `production_count_tuples.rs`; `src/config.rs`.

**WP3 — extraction, evaluation, conversion** (worker 3). `src/counted.rs`, `counted_tests.rs`, `src/extract.rs`, `src/extract/*`, `src/eval/*` (files of §A5), `src/train/checkpoint_conversion.rs`, `checkpoint_conversion_tests.rs`, `checkpoint_bundle.rs`, `production_checkpoint.rs`, `src/bin/convert_bundle.rs`.

### B3. Tests per package

**WP1** (CPU, f64 oracle by enumeration; toy: Q = 3 slots, S = 3 states, |R| = 3 incl. EMPTY, N = 3 tokens, gates random):
- T1 normalisation: Σ over all sequences (with END) = 1; legal tuples only.
- T2 events: event NLL, marginals, stop law against enumeration; supplied-mention pair transfers; alias value sets; alternative factorisation.
- T3 partial labels: for L ∈ {1, 2}, |𝒩| ∈ {0, 1}, P(E) by the counter recursion equals the enumerated mass of all sequences that contain the labelled facts as an ordered subsequence and avoid 𝒩; the posterior over alignments equals enumeration; a test with a gap slot equal to the next labelled fact, where leftmost matching counts it once.
- T4 draws: χ² of 10⁵ joint draws against enumeration, at γ = 1 and γ = 0.3 (γ only on ψ).
- T5 Fisher identity: E_{a∼P(a∣E)}[∇ log P(E_a)] = ∇ log P(E) by enumeration and autodiff.
- T6 queries: c_i, held-row r_f, and δ from two forward–backward passes against Eq.(16) by enumeration.
- T7 flows: F⁺ − F⁻ equals ∂ log p/∂ log ω by finite differences; Eq.(9) step keeps rows normalised (Prop. 3.1 (i)).
- T8 gates: zero gates give W; stop-gate logit shift (§A1.2); block-gated product against the materialised W_i.
- T9 state split: the 64-state law equals the split 1,024-state law on the toy (S = 2 → 4 copies) and the gate grid keeps its meaning (§B4).
- Device: the same toys on CUDA against the oracle (f32 tolerance from the f64 result).

**WP2**:
- T10 bound on the toy: n_d·E_t[w(t)(−log p(x₀^{M_t} ∣ x_t))] by quadrature over t and enumeration over masks is ≥ −log p(x₀) of the generated law (App. E with L = n_d), for an exhaustive and a partial document (with c). The training loss weighs by w(t) alone.
- T11 gradient mask: revealed and supplied ψ get exactly zero gradient; hidden ψ do not.
- T12 parameter groups: every parameter in exactly one group; gate group outside the clip; soft-mask group constant after warmup; Eq.(9) momentum bias correction at T = 0.
- T13 two-pass: with p_sm = 0 the attached pass reads pure E_MASK; with 1 it reads the first pass's marginals at the same state.
- T14 head shapes: HeadOutputs for all Q slots; no EMPTY column; ⊥ absent.

**WP3**:
- T15 reversal (the reverse process against the model): on the WP1 toy with a fixed (state-independent) circuit, γ = 1, random selection and no re-masking, the enumerated output law of the K-step reverse equals the circuit's joint at the all-hidden state. With δ deferral and the confidence rule it differs (expected; S2 §5), and the test records by how much. A second toy whose potentials depend on the revealed set checks that the reverse law equals the product of the per-call joint conditionals along the reveal order.
- T16 one call of §A4 on the toy: places, re-masking with held rows, implied ∅ tail, last call commits everything, deferred fields stay hidden.
- T17 decision: the sample-based expected F1 equals exact enumeration of E[F1] for a toy output law as R grows.
- T18 conversion: retained tensors byte-identical; removed and initialised lists in the manifest; the converted model's within-slot law at zero gates equals the old one's at zero root deltas on a fixed toy slot (S = 64, no split), and after the split the law is unchanged (T9); the source bundle is unchanged (hash).

### B4. Checkpoint plan

- **Source bundle.** GUESS: the converted start-7992, the last bundle before run-1, whose weights drifted while compensating κ (READ SoftMaskRestart-state item 6, marked [INFERENCE] there; call-1 F1 0.281 at 8016 → 0.205 at 8040). The converter takes any soft-mask-b bundle; Main chooses.
- **Reused:**
  - the encoder (frozen, `freeze_encoder` true);
  - the whole denoiser network: query embeddings, both sparse global attentions, graph mixer, relation head, pointer head, span prior, tuple and pair MLPs;
  - the soft-mask steepness ω_a and centre ω_b of both families; the linker;
  - the gate head's 32×32 grid output (`gates.1`, moved with its ID and Adam state), kept when the run starts in the joint phase and set to zero by the circuit-first phase (§A3.4); the stored per-state initial gate (`gates.0`) has no exact map onto group gates and is dropped, so the ρ and s₀ gates start at zero;
  - the leaf projections w^R, w^f;
  - W (`transition_log_weights`), ρ from `initial_log_weights`.
- **State split (if C1 picks 1,024).**
  - Each old state z becomes 16 copies (16z, …, 16z+15).
  - ρ′ = ρ/16 per copy; W′[(z,a),(z′,b)] = W[z,z′]/16; s′ = s; each copy's leaf projection row = the old row.
  - PROVEN: the split chain has exactly the old law (copies are exchangeable and their mass sums back).
  - PROVEN: with this ordering a 32-state gate group covers the 16 copies of old states 2g and 2g+1, i.e. old group g at b = 2, so the trained grid keeps its meaning.
  - Copies receive identical flows and gradients forever unless perturbed (PROVEN: identical posteriors), so with near-equal columns the circuit works as about 64 states. Each copy's projection column therefore gets its own Normal(0, σ) draw at conversion, σ = 0.02 (`COPY_NOISE_STD`). Rule (review item 8, 2026-11-21): the largest measured σ whose change of the converted law stays inside the measurement's own noise, i.e. the mean change of −log P(gold) per fact (KL(stored ‖ copy) of one slot) below the spread of −log P(gold) per fact across documents. MEASURED (`copy_noise_moves_the_stored_slot_law` on start-7992's stored chain: one slot, two values per field, value embeddings at unit RMS per element as stand-in documents, 8 documents, 3 noise draws; stored columns' RMS 0.0517; mean −log P(gold) 3.17 nats per fact, spread across documents 0.205 nats):

    | σ | σ / column RMS | mean KL per fact (nats) | largest KL | spread over noise draws | copies' relative rms |
    |---|---|---|---|---|---|
    | 2e-4 | 0.004 | 2.4e-8 | 5.9e-8 | 1.1e-8 | 0.022 |
    | 2e-3 | 0.039 | 2.2e-6 | 4.0e-6 | 1.0e-6 | 0.21 |
    | 5e-3 | 0.097 | 1.4e-5 | 2.7e-5 | 5.8e-6 | 0.47 |
    | 0.01 | 0.19 | 1.0e-4 | 2.9e-4 | 4.5e-5 | 0.73 |
    | 0.02 | 0.39 | 9.5e-4 | 2.2e-3 | 2.6e-4 | 0.97 |

    Every σ stays far inside the 0.205-nat document spread, so the rule picks the largest measured, the plan's 0.02: the copies of a state then differ by 0.97 of a column's own rms (symmetry broken), at a law change of 9.5e-4 nats per fact. The former initialiser draw 0.01/√H = 4.4e-4 gave copies about 0.05 apart. The stand-in embeddings are not the encoder's values; the measurement on real documents is −log P(gold) of the converted bundle against the stored one.
- **Fresh:**
  - s(z) and s₀ from the exhaustive training documents: s = 1/(1 + mean C), the maximum-likelihood constant hazard of a geometric law (PROVEN), so no hand-set number;
  - the stop-gate output weights at zero (gates = 1);
  - κ = 0;
  - the soft-mask amplitude ω_s of both families at 10⁻⁶: READ S1 App. B.2 "the scale value, s, is initialized close to 0 at the start (slightly larger due to the sigmoid reparameterization)", so that "the model only adds SM-feedback if it learns that this is optimal"; the number is S1's code (`transparency_head.py:23–33`, init_scale 0 through the logit with eps 10⁻⁶). FAITHFUL (review item 12, 2026-11-21: the earlier 0.5 had only a run-length reason);
  - optimiser moments for new parameters and for the gate group; Eq.(9) momentum buffers at zero.
- **Dropped:** `root_input`, `root_output`, `root_prior`, the count network, the evidence-mask constants, the coverage and duplicate parts, the evidence head (if C11 drops it), the relation EMPTY row of the head's output.
- **Warming the new circuit:** the circuit-first phase (§A3.4), network and gates frozen, until validation Eq.(7) stops falling; then joint.

### B5. First milestone: one training update and one extraction on the GPU

Order:
1. Day 0: WP1 interface file and `chain_oracle.rs`; WP2 the `HeadOutputs` producer signature; WP3 the converter manifest format.
2. WP1 T1–T9 on CPU; WP2 T10–T14 on CPU against the oracle; WP3 T15–T18 on CPU against the oracle.
3. WP1 device kernels with the device halves of T1–T8.
4. WP3 converts the chosen bundle (T18 on the real bundle: hashes, manifest).
5. GPU, one update in the circuit-first phase: finite Eq.(7) loss, finite F⁺/F⁻, one Eq.(9) step, rows normalised, network unchanged byte for byte. Report: exact −log P(labelled facts) per partial document, n_d, t, passes, time, memory.
6. GPU, one extraction of one validation document at K = 12, γ = 0.1, R = 1: per-call places, re-masked count, δ, deferred count, final document; output JSON with `source_text_unchanged` verified (S0 §9).
7. Then the measurements the pathologies need, on the same frames: the soft-evidence share of gold log P with and without the factor (the metric SoftMaskRestart says is missing), ψ entropy at revealed fields (C16), first/last-call gold log P and F1 (D9). For soft evidence also the sign test: READ (SoftMaskRestart, 2026-11-20) κ goes negative from the first updates in both runs (run-2: −0.0195 relation, −0.0183 endpoint after 3 updates, κ tied to λ). GUESS (theirs and mine): the guess m enters twice, as soft input and as circuit evidence, and κ < 0 cancels the double count. Test: the same frames with the soft input's mixture replaced by E_MASK (λ kept only as the evidence strength); if κ then turns positive, the double count is the cause, and C3 must choose one path for the guess.

## Part C. Open decisions for the owner

Each: the faithful option, the alternative, the recommendation.

1. **States.** Faithful: 1,024 (S2 A.1; b = 32 as Table 5). Alternative: 64 (owner 2026-10-24, recorded second-hand). Recommend 1,024 with the exact state-split warm start; the chain now carries between-fact information too, and the cost is about 2.7 GFLOP per transition pass (§A1.5).
2. **Objective.** Faithful: Eq.(7), the joint of all hidden target fields, w = 1/t, continuous t. Alternative: today's per-step revealed event (tighter, design §A2). Recommend Eq.(7) now; the step event is an improvement to test after the architecture is stable.
3. **Soft evidence placement.** Faithful to the owner's words: (ii) after normalisation, which conditions the circuit. Alternative: (i) inside ψ, S2's evidence place, inert for every other field and for existence. Recommend (ii), tied to λ, κ from 0, diagnosed by the soft-evidence share metric and the κ sign test of §B5 step 7. If that test shows the double count (κ < 0 only while m also enters the input), the owner chooses one path for the guess: the S1 input (faithful to S1) or the circuit evidence (the owner's 2026-11-02 words). **Needs the owner's confirmation.**
4. **Count.** Faithful-structured: chain stop node with per-slot stop gates (S2's EOS in HMM form). Alternative: a document count network as a root sum node (owner's 2026-11-20 allowance). Recommend the chain stop; it couples the count to content and adds no law family.
5. **Slot-to-slot edge.** Faithful: the same W on every edge. Alternative: a second matrix B for the slot edge. Recommend one W; per-slot gates already modulate that edge.
6. **Gate granularity.** Faithful literal: one grid per circuit (per document here). Alternative: one grid per slot (owner's "per slot decisions"). Recommend per slot: a 1,280-position document is 40 S2 blocks long, and per-slot gates are what is trained today.
7. **Decoding temperature.** Faithful: the B.5 sweep over {0.05, 0.1, 0.3, 0.5} at K = 12, 0.1 until swept. Alternative: 12 per-call values fitted on validation F1 (a sampler parameter, outside the training likelihood). Recommend the sweep first; per-call fitting only if the sweep's best value differs strongly between early and late calls.
8. **Dependence deferral.** Faithful: Algorithm 3 with τ_δ swept. Alternative: uniform commits without δ (S2's fixed-budget tables). Recommend Algorithm 3 with τ_δ swept together with γ. Decided otherwise on 2026-12-08 (H165): a learned keep network replaces τ_δ, an extra adaptation marked as an architectural deviation.
9. **Re-masking scorer.** Owner requirement in its circuit form: held-row leave-one-out on this call's circuit. Alternative: a learned MLP scorer trained on own-trajectory wrong values. Recommend the circuit form (no extra training signal, no rollouts; the exact quantity exists).
10. **Fact probabilities, set choice and R.** Faithful output: the final sample. The owner's expected-F1 rule sits on top, fed by trajectory frequencies, with R set from measured decision stability. Choices: (a) top-k by p(g) with the sample-averaged F1 (§A4); (b) the exact expected-F1 maximiser for a joint law (Dembczyński et al. 2011, via LiteratureScan, not read here) from sample counts of P(g in set, size = s); (c) a calibration model on validation on top of p(g). Recommend (b), since it is the same rule computed exactly from the same samples; add (c) only if the reliability curve is off.
11. **Evidence span.** Faithful to S0: evidence as two more circuit fields per slot (S0 §6.1, optional). Alternative: drop the evidence head and its auxiliary until the base works (S0 §8.1: optional terms "after the base model works"). Recommend dropping it now; the output then carries no evidence offsets until it returns as circuit fields.
12. **Circuit-first phase.** Faithful: S2's LLaDA two-step schedule, used because the circuit is rebuilt. Alternative: joint from the start (S2's Dream schedule). Recommend circuit-first, then joint.
13. **Partial labels.** Faithful to the data: labelled facts as an ordered subsequence with latent gaps (§A1.7). Alternative: today's prefix placement. Recommend the subsequence; the prefix teaches the chain false adjacencies.
14. **Checked negatives.** Exact absence events inside the observed event. Alternative: today's auxiliary −log(1 − P). Recommend absence events; source-false on exhaustive documents goes as implied.
15. **Source checkpoint.** Converted start-7992 or the run-1/run-2 bundles. Recommend start-7992 (GUESS: before the κ-compensation drift); Main may measure both in the circuit-first phase.
16. **ψ at revealed fields.** Faithful: this call's ψ with gradient masked (S2 A.1, D.1). Alternative: no potential at revealed fields (g = π), which removes the untrained regime entirely. Recommend the faithful form, and the alternative if the measured ψ entropy at revealed fields is near zero (§A2.3).
17. **Soft-mask support.** Faithful: S1's top-k = 3 (S1 §4, App. C.3; App. C.8: k = 1, 3, 5 best on code, worse at larger k). Alternative: the contract's full legal support (owner, 2026-11-11 contract line 41). Recommend k = 3 under the faithful-first rule, unless the owner keeps the contract line; λ still reads the entropy of the full marginal.
18. **Which documents count as exhaustive.** Faithful to the data as labelled: the ~8% flagged exhaustive fix the stop law. Alternative: treat every document as partial (subsequence likelihood only), which leaves the stop law to the per-slot context and s(z) with no document ever penalising a late stop. Peer LiteratureScan reports Re²-DocRED finding about 27% of Re-DocRED facts missing (not read here). Recommend keeping the flag and measuring, on the exhaustive validation documents, how far the learned stop law falls below the labelled count before deciding.
19. **Training on the model's own draws.** Not in S1 or S2 (both train on corrupted gold only; our D4/D6 deviation of 2026-11-19 stands). Peer LiteratureScan reports work (SCOPE and others, not read here) where training on the model's own committed draws reduces "preservation bias", the model keeping its own wrong value. **Decided 2026-11-20 (owner: "go with your recomendations"): off for the faithful baseline; the first extra to test after training.** A form had been built without approval (the attached pass's query showed each hidden target field's first-pass draw with probability 1 − t, with the counters `own_draw_fields` and `own_draw_wrong`); it was removed from `production_triplet.rs` and is restored from git history when tested. The measured self-confirmation (+1.5 nats after reveal) is the same kind of fault.

## History

- **Weight n_d·w(t) (until 2026-11-20).** §A3.1 read: "App. E Eq.(17)–(19) … Σ_{i∈M_t} log p(x₀^i ∣ x_t) ≥ |M_t| log p(x₀^{M_t} ∣ x_t) ≥ n_d log p(x₀^{M_t} ∣ x_t), so ELBO ≥ n_d · E_t[w(t) log p(x₀^{M_t} ∣ x_t)]. Per document loss: ℓ_d = n_d · w(t) · (−log p(x₀^{M_t} ∣ x_t)) … FAITHFUL with one NECESSARY ADAPTATION: S2's L is the fixed block length (32) and drops out; documents differ in size, so L becomes n_d per document." Replaced because n_d came from the loose second inequality of Eq.(19), which S2 uses only for the bound and drops from Eq.(7); since −log p(x₀^{M_t} ∣ x_t) already grows with n_d, a document counted ∝ n_d². Measured on r19's checkpoint (updates 7994–7996): 106 weighted nats per labelled fact on partial-only batches against ≈ 3,900 per fact on the batch with 17 exhaustive documents, and losses 19.8, 23.5 and 762.9.
