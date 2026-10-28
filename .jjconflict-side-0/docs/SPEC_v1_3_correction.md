# Correction v1.3 — Sparse Global Connections in Existing Sliding-Window Encoder Layers

**Applies to:** `multilingual_diffusion_relation_extractor_spec.md` (v1.2, 14 October 2026)  
**Component:** small, non-generative, multilingual, source-anchored diffusion relation extractor  
**Status:** normative architecture amendment for implementation agents  
**Change:** make encoder stages **6 and 11** hybrid **local-window + global-relay sparse attention**. Do **not** add a 16th stage.  
**Reference foundations:** Longformer [22], ETC [23], Longformer implementation [24], BigBird [25].  
**Design provenance:** the particular learned-relay, two-stage, oHC-wrapped arrangement below is **our proposed adaptation**, not a faithful reproduction of any single cited architecture.

> ## Mandatory precedence rule
> This correction **supersedes conflicting text, diagrams, CI assertions, and YAML** in v1.2, especially any claim that *all* three encoder attention stages are local-only or that *no encoder global attention* exists. All other v1.2 requirements remain binding. Agents MUST update the complete specification and tests, not implement an undocumented variant. If an operation cannot be implemented as described, report the obstruction rather than substituting a different sparse-attention algorithm.

---

## 1. Frozen architecture after correction

**Exactly 15 computational encoder stages: 12 sequence/memory stages + 3 standalone SwiGLU stages.** The attention stages are **1, 6 and 11**, of which **6 and 11** are hybrid sparse-global. Exactly **3 Lngrams**, **3 dynamic-wavelet layers**, **3 bidirectional channel-wise GDN-2 layers**, and **3 SwiGLUs**. Maintain **four-stream oHC** as the default; eight-stream xHC with four active writes remains an optional, separately tested experiment.

| Encoder stage | Required operator | Global-relay interaction? |
|---:|---|---|
| 1 | Bidirectional **local window** attention | No |
| 2 | Dynamic undecimated wavelet mixer | No |
| 3 | Lngram #1 | No |
| 4 | Bidirectional channel-wise Gated DeltaNet-2 | No |
| 5 | SwiGLU #1; save `H_early` | No |
| **6** | **Hybrid local + global-relay sparse attention #1** | **Yes, two-way** |
| 7 | Dynamic undecimated wavelet mixer | No |
| 8 | Lngram #2 | No |
| 9 | Bidirectional channel-wise Gated DeltaNet-2 | No |
| 10 | SwiGLU #2 | No |
| **11** | **Hybrid local + global-relay sparse attention #2** | **Yes, two-way** |
| 12 | Dynamic undecimated wavelet mixer | No |
| 13 | Lngram #3 | No |
| 14 | Bidirectional channel-wise Gated DeltaNet-2 | No |
| 15 | SwiGLU #3; save `H_final` | No |

The two **additional, separate** relation-conditioned sparse cross-attention modules remain in the **diffusion denoiser**, execute at **every** refinement iteration, and read **all original source-token positions**, not the relay bank:

1. `SparseGlobalAttention1`: relation queries → all `H_early` source tokens from **stage 5**.
2. `SparseGlobalAttention2`: updated relation queries → all `H_final` source tokens from **stage 15**.

These **are not** encoder stages 6 and 11 and **must not** be deleted as “redundant.” Encoder relays are compact document-wide communication; denoiser cross-attention is **exact per-source-position evidence retrieval**.

### Corrected complete pipeline

```text
EXISTING, IMMUTABLE UTF-8 TEXT
    |
SentencePiece Unigram + byte fallback; keep raw-byte offset map
    |
Factorized embedding: [B,T] -> [B,T,256] -> [B,T,512]
    |
Four oHC document streams: H ∈ [B,T,4,512]
Four oHC GLOBAL RELAY streams: G ∈ [B,16,4,512]
    |
  (1) local window
  (2) dynamic wavelet
  (3) Lngram #1
  (4) bidirectional channel-wise GDN-2
  (5) SwiGLU #1 ------------------------> H_early [B,T,512]
  (6) LOCAL + GLOBAL RELAY attention <-- H and G update here
  (7) dynamic wavelet
  (8) Lngram #2
  (9) bidirectional channel-wise GDN-2
 (10) SwiGLU #2
 (11) LOCAL + GLOBAL RELAY attention <-- H and G update here
 (12) dynamic wavelet
 (13) Lngram #3
 (14) bidirectional channel-wise GDN-2
 (15) SwiGLU #3 ------------------------> H_final [B,T,512]
    |
Source-span/entity bank + candidate relation annotation slots
    |
MASK only annotation fields on EXISTING source
    |
Repeat soft relation diffusion (initially 4; test 6 and 8):
    (A) SparseGlobalAttention1: relation queries -> ALL H_early source positions
    (B) graph / relation interaction; nonlinear relation update
    (C) SparseGlobalAttention2: relation queries -> ALL H_final source positions
    (D) relation/pointer/evidence logits -> soft refinement -> optional graph guidance
    |
Source-anchored entity pointers, ontology labels, evidence offsets
NO generated text, NO modification to source bytes or token IDs
```

---

## 2. Required attention pattern (stages 6 and 11)

Use the **ETC / Longformer global-local principle** [22–24], with **16 added learned relay tokens**, rather than designating 16 source tokens as global. Their purpose is to exchange document-wide context. Added relays have **no source offsets** and can **never** be selected as entity spans, evidence, or relation-output pointers.

For a source position `i`, let its local support be

\[
\mathcal W(i)=\{j: \max(0,i-128)\le j\le \min(T-1,i+128)\}.
\]

There are **16** learned global relay positions `\mathcal G={g_1,…,g_16}`. The attention supports are:

\[
\operatorname{AllowedKeys}(\text{source}_i)=\mathcal W(i)\cup\mathcal G,
\]

\[
\operatorname{AllowedKeys}(\text{relay}_a)=\{\text{all valid source positions}\}\cup\mathcal G.
\]

**Interpretation:** every ordinary source token sees its ordinary sliding window **and** all 16 relays; every relay sees all valid source tokens and the other relays. The non-local source-to-source edges are **not** created directly. Source positions communicate indirectly through the relay bank across stages.

### 2.1 Exact forward calculation

Let `U_H ∈ R[B,T,512]` and `U_G ∈ R[B,16,512]` be oHC readouts from the source and relay stream banks. At each hybrid stage, use **independent learned projections for source and relay tokens** (similar to the separation of local/global projections in [24]):

\[
(Q_H,K_H,V_H)=\operatorname{Project}_H(U_H),
\qquad
(Q_G,K_G,V_G)=\operatorname{Project}_G(U_G).
\]

With eight heads of width 64, all `Q_H,K_H,V_H` have shape `[B,8,T,64]`, and all relay tensors have shape `[B,8,16,64]`.

For source query `i`, form **one softmax over both its local source keys and global relay keys**:

\[
Y_{H,i}=W_O^H\left(
  \operatorname{softmax}_{j\in\mathcal W(i)\cup\mathcal G}
  \left(\frac{q_{H,i}^\top k_j}{\sqrt{64}}+b_{ij}\right)
  \cdot v_j
\right).
\]

For relay query `a`, form **one softmax over the full source + relay bank**:

\[
Y_{G,a}=W_O^G\left(
  \operatorname{softmax}_{j\in\mathcal D\cup\mathcal G}
  \left(\frac{q_{G,a}^\top k_j}{\sqrt{64}}+b_{aj}\right)
  \cdot v_j
\right),
\quad \mathcal D=\{1,\dots,T\}.
\]

Use each computed `Y` as the output of **one sequence-mixer operation** in the existing oHC read/write wrapper (v1.2 §2.1). The source and relay outputs must both be written through their appropriate residual-stream update. **Do not add an FFN to stages 6 or 11.** Global relay residual streams are retained from stage 6 to stage 11.

**Important synchronous semantics:** both source and relay outputs at a given stage are computed from the **same pre-stage** source and relay values; do **not** first update relays and then let source tokens attend to the freshly updated relays within that same stage. That would silently introduce an additional attention pass. A distant token may enter a relay at stage 6 and influence another source position at stage 11, creating an explicit two-hop route.

### 2.2 Relay state handling with oHC

- `H ∈ R[B,T,4,512]` is the normal document residual-stream bank.
- `G ∈ R[B,16,4,512]` is the persistent sidecar relay residual-stream bank. Initialize from **16 learned relay vectors** with trainable stream initialization; broadcast to each document in the minibatch. It is **not** a tokenizer entry, source text, or a hidden appended character.
- At stages **6 and 11**, oHC reads and writes both `H` and `G`, preserving the selected four-stream `SO(4)` mixing contract.
- At every other stage, pass `G` through **unchanged**. In particular, do **not** run wavelet filters, Lngram lookups, source position encodings, or GDN-2 recurrent scans over the global relays. They are not members of the one-dimensional source sequence.
- Stage 1 remains **pure local attention**; global relays are not used or updated there.
- Relay positions may have learned type embeddings or biases distinct from source positions. They do not receive source text offset IDs.
- For the xHC research branch only, relay state must use the same documented stream-count/write-selection contract as source state; do not silently revert relays to single-stream residuals.

### 2.3 Padding and numerical requirements

- Source padding masks must be applied to all source-key portions of both attention patterns. Relay slots are always valid.
- There must be **no cross-document attention** when batching examples.
- The local-source and global-relay logits must share one normalization per query. Independent softmaxes followed by addition change the mechanism and are **not** the baseline.
- Preserve `radius_each_side=128` from v1.2 (**up to 257 local source positions**), not “window width 128” or radius 64; the latter would be a separate experiment.
- Include self/source positions and relay–relay positions as specified; document any relative-position-bias convention separately.
- Build block-sparse/windowed score tensors; **never allocate** `[B,heads,T,T]` for the encoder in production. A dense masked reference is acceptable only for short correctness tests.

---

## 3. Dimensions and complexity

| Quantity | Required value |
|---|---:|
| Source hidden width | `d=512` |
| oHC residual streams | `S=4` |
| Encoder stages | `15` exactly |
| Local attention stages | `3` exactly (1, 6, 11) |
| Hybrid local/global stages | `2` exactly (6, 11) |
| Global relay slots | `G=16`, persistent from start to end |
| Global-relay stream tensor | `[B,16,4,512]` |
| Attention heads | `8` |
| Head width | `64` |
| Local radius | `128` each side |
| SwiGLU count | `3` (stages 5, 10, 15) |
| Lngram count | `3` (stages 3, 8, 13) |
| Denoiser exact source-retrieval modules | `2` (per diffusion iteration) |

For document length `T`, local radius `r=128`, and relay count `G=16`, the **upper bound** on attention-score entries **per head** for one hybrid stage is

\[
T(2r+1+G)+G(T+G)
= T(2r+1)+2TG+G^2.
\]

At `T=2048`, this is `592,128` logical comparisons per head, ignoring the slightly smaller local neighborhoods at sequence ends. The comparable pure-window upper bound is `526,336` per head. The additional **65,792** per head is about **12.5% more than the local score-count bound**, **not a latency claim**. Across stages 6 and 11, the additional score-count upper bound is twice that figure. Projection matrices, kernel efficiency, recurrent state, and memory traffic must be measured separately.

With fixed `r` and `G`, encoder attention remains `O(T(r+G)+G²)` per hybrid stage, linear in source length `T`. Global-relay paths are compressed communication pathways, **not exact arbitrary distant source-to-source retrieval**.

---

## 4. What must remain unchanged in the relation diffusion denoiser

**No changes** to the source-anchored diffusion task definition in v1.2. It masks and revises **annotation fields on text that already exists**, not text tokens. Source bytes, tokenizer IDs, and text offsets stay immutable.

The two dedicated `SparseGlobalAttention1/2` modules still run **during every diffusion step**. Both are **query-side sparse** (`M` relation queries against all `T` source keys). They are not replaced by the 16 encoder relay tokens.

- `SparseGlobalAttention1`: relation queries `[B,M,512]` attend to **all** valid positions in `H_early: [B,T,512]` (stage 5).
- Graph/relation interaction updates the query states.
- `SparseGlobalAttention2`: updated relation queries attend to **all** valid positions in `H_final: [B,T,512]` (stage 15).
- Denoiser logits predict ontology labels and optional pointers/evidence anchored to original source positions. Soft refinement and graph energy / exact constraints remain per v1.2.
- `H_early` and `H_final` K/V banks are projected/cached **once per source document**; do not recompute the encoder for every diffusion iteration.
- Do not feed encoder relay slots into the denoiser’s source pointer bank. Their vectors may influence `H_final` through source contextualization, but they are **never retrievable as token positions or output spans**.

**Functional separation:** encoder relay attention improves long-range **document representation exchange**; denoiser global cross-attention performs **exact source-position lookup conditioned on the evolving relation hypothesis**. They are complementary and must be tested independently.

---

## 5. Required edits to the parent specification (v1.2)

Agents MUST apply **all** of the following edits before implementation:

1. **Title / status:** update `v1.2` to `v1.3`, and state that this correction is normative.
2. **§0 initial architecture diagram:** change encoder stages 6 and 11 from `local window attention` to `local + 16 global relay attention`. Draw the persistent relay sidecar and both diffusion sparse reads. Keep stage 1 local-only.
3. **§0 summary:** replace “three local-only attention stages / no global in backbone” with “one local-only + two local/global hybrid stages”; keep **two mandatory denoiser sparse retrieval layers**.
4. **§0 baseline dimensions:** add `G_relay=16`, `[B,16,4,512]`, `global_relay_heads=8`, `global_relay_head_dim=64`.
5. **§0.2 authority matrix:** replace the local-attention row with two rows: stage-1 local-only [22]; stages 6/11 hybrid local/global [22–24]. Explicitly forbid random-key or top-k substitution, and clarify no exact source lookup is delegated to relay tokens.
6. **§2 schedule:** change only stages 6 and 11 to `local_global_relay_sparse`; total stays **15**, with the unchanged three SwiGLUs.
7. **§2.1 oHC:** add the persistent relay-sidecar stream bank and read/write vs pass-through rules from §2.2 of **this amendment**.
8. **§3.1 attention:** split into stage-1 pure sliding-window calculation and stages-6/11 hybrid calculation. Include exact masks and two-way relay support from §2.1 above; remove obsolete statements that encoder contains no global attention.
9. **§4 early/final banks:** retain source-only stage-5 and stage-15 banks. Explicitly exclude relay vectors from all pointer/evidence candidates.
10. **§4.1 and §6.4:** leave `SparseGlobalAttention1/2` mandatory and invoked in each diffusion iteration. Add one sentence distinguishing the encoder relay bank from source-position retrieval.
11. **§8 / §10 evaluations:** add the ablations and distant two-hop correctness tests listed below.
12. **§11 and §15 CI:** enforce exact hybrid placement, relay dimensions, source-mask behavior, and relay-gradient propagation; remove any old `no_global_in_encoder` assertion.
13. **§12 runtime/parameter accounting:** include the two encoder relay stages and their learned relay embeddings and extra attention projections. Recompute parameter totals from code; **do not claim** the old 60–75M estimate is unchanged without recounting.
14. **§13 configuration snapshot:** replace the encoder schedule/YAML with the snapshot below; keep denoiser YAML unchanged.
15. **§14 bibliography:** retain existing [22–24] Longformer/ETC references and add [25] BigBird as contextual comparison. Label our learned-relay, oHC-integrated arrangement as a **proposed variant**.

### Replacement YAML fragment

```yaml
backbone:
  computational_stages: 15
  schedule:
    - local
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
    - local_global_relay_sparse  # stage 6
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
    - local_global_relay_sparse  # stage 11
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
  hyperconnections: oHC_SO4
  residual_streams: 4
  local_attention:
    heads: 8
    head_dim: 64
    radius_each_side: 128
    pure_local_stages: [1]
    hybrid_local_global_stages: [6, 11]
  global_relay_attention:
    enabled: true
    learned_relay_slots: 16
    state_shape: [B, 16, 4, 512]
    initialization: learned_per_slot_four_stream
    persist_relay_state_between_hybrid_stages: true
    relay_update_stages: [6, 11]
    relay_other_stages: identity_passthrough
    bidirectional_source_relay_edges: true
    source_to_source_outside_window: false
    global_reads_all_valid_source_tokens: true
    source_queries_read_all_relays: true
    include_relay_to_relay_attention: true
    combined_local_global_softmax: true
    separate_source_and_relay_qkvo_projections: true
    noncausal: true
    permit_global_relays_as_source_pointers: false
    permit_full_TxT_attention_matrix: false
  lngram:
    modules: 3
  swiglu:
    count: 3

denoiser:
  # KEEP THE OTHER v1.2 ANNOTATION-DIFFUSION SETTINGS UNCHANGED
  sparse_global_attention:
    mandatory: true
    layers: 2
    placement: relation_denoiser_every_diffusion_iteration
    architecture: exact_relation_query_to_all_source_cross_attention
    layer_1: {name: SparseGlobalAttention1, source_bank: stage_5_early}
    layer_2: {name: SparseGlobalAttention2, source_bank: stage_15_final}
    source_key_top_k: null
    update_document_tokens: false
```

The YAML above is **a fragment to merge**, not a complete standalone replacement for §13. In particular, do **not** remove the existing tokenizer, wavelet, Lngram, GDN-2, training, energy/constraint, or source-offset configuration.

---

## 6. Mandatory numerical and functional tests

**Build a simple dense *masked-reference implementation for short sequences* and compare a production sparse implementation against it** (forward and backward, with padding) before performance optimization.

1. **Stage count:** exactly 15 backbone operations, stage IDs and kinds match the table; three Lngrams and three SwiGLUs.
2. **Mask geometry:** at stages 6 and 11, `source_i` sees exactly its ±128 source window and all 16 relays; `relay_a` sees all nonpadding source positions and all relays. Stage 1 sees no relays.
3. **Single-softmax equivalence:** source attention with local + relay logits must match the dense masked reference with a **single** softmax per query. No independent averaging of two branches.
4. **Projection contract:** source Q/K/V/O and relay Q/K/V/O are separately learned within each hybrid stage. Stages 6 and 11 are independently parameterized.
5. **Two-hop communication:** with intermediate non-attention stages set to identity, a source change at `j` far outside `i`'s window at stage 6 must affect relay state after stage 6 and become able to affect `i` at stage 11. Verify no unjustified same-stage long-distance source-to-source path.
6. **Relay persistence:** gradients from stage 11 to stage 6 relay state and relay learned initialization are nonzero on a constructed task. Stages 7–10 pass the relay bank through unchanged.
7. **oHC:** both source and relay stream write-backs use the required oHC contract. Verify `SO(4)` mixing orthogonality (for the mixing term only) and finite gradients.
8. **No dense allocation:** profile production attention; no `[B,8,T,T]` tensor and no per-query full-document `TopK(T)` scan in the encoder.
9. **Source validity:** padding cannot influence outputs; tokens from another document cannot influence the source or relay states of this document. Relays have no source offset or candidate span identifier.
10. **Denoiser preservation:** both `SparseGlobalAttention1/2` run every diffusion step, have independent parameters, use the original source banks (stage 5 and stage 15), and remain source-position exact. Never substitute the 16 relays as their keys.
11. **Non-generative invariant:** original UTF-8 bytes and tokenizer input IDs remain bitwise unchanged through diffusion; outputs are ontology labels plus pointers/evidence offsets into that original text.
12. **Budget and ablation:** track wall-clock, parameter count, memory, multilingual F1, distant-evidence recall, and calibration. Compare `[local,local,local]` against `[local,hybrid,hybrid]` at equal train tokens, seeds, and controlled compute.

**Additional required ablations:** 8 vs 16 relay slots; one hybrid encoder stage versus two; source-only local attention versus relay hybrid; two denoiser retrieval layers versus one; standard four-stream oHC versus optional eight-stream xHC. These are **experiments**, not permission for agents to alter the fixed default silently.

### Agent acceptance assertions (illustrative)

```python
assert backbone.stage_count == 15
assert backbone.stage_names[0] == 'local'
assert backbone.stage_names[5] == 'local_global_relay_sparse'
assert backbone.stage_names[10] == 'local_global_relay_sparse'
assert count_modules('Lngram') == 3
assert count_modules('SwiGLU') == 3
assert backbone.ohc_stream_count == 4
assert encoder.global_relay_count == 16
assert encoder.relay_stream_shape[-3:] == (16, 4, 512)
assert all_global_source_masks_are_valid()
assert source_local_radius == 128
assert encoder_production_does_not_materialize_T_by_T()
assert denoiser.has('SparseGlobalAttention1')
assert denoiser.has('SparseGlobalAttention2')
assert denoiser.global_reads_per_refinement_step == 2
assert denoiser.global_keys_are_original_source_positions()
assert relay_slots_are_not_entity_or_evidence_candidates()
assert source_utf8_bytes_after == source_utf8_bytes_before
assert source_token_ids_after == source_token_ids_before
assert not model.has_text_generation_head
```

---

## 7. Authoritative references / exact implementation scope

**[22]** Iz Beltagy, Matthew E. Peters and Arman Cohan, *Longformer: The Long-Document Transformer* (2020). https://arxiv.org/abs/2004.05150  
**Follow:** local window attention plus selected global connectivity; fixed-size global set produces linear-in-length sparse score work.  
**Do not infer:** that the present system exactly reproduces Longformer, or that global communication guarantees exact token retrieval.

**[23]** Joshua Ainslie et al., *ETC: Encoding Long and Structured Inputs in Transformers*, EMNLP 2020. https://aclanthology.org/2020.emnlp-main.19/  
**Follow:** an added global-token bank with global-local attention; distinguish global-token roles from source tokens.  
**Our adaptation:** learned 16-relay sidecar participating only at encoder stages 6 and 11, with four-stream oHC storage.

**[24]** Hugging Face Transformers, Longformer attention implementation. https://github.com/huggingface/transformers/blob/main/src/transformers/models/longformer/modeling_longformer.py  
**Follow:** masked local/global attention semantics and separate projections as a **reference**; benchmark correctness against dense masked SDPA before replacing kernels.  
**Do not blindly copy:** Longformer's source-token global-mask API; our global tokens are **added relays**, not source-index-designated globals.

**[25]** Manzil Zaheer et al., *Big Bird: Transformers for Longer Sequences* (2020). https://arxiv.org/abs/2007.14062  
**For comparison only:** random + local + global sparsity and the distinction between added globals and designated source globals.  
**Do not implement:** random attention blocks, learned token Top-K, k-means retrieval, hash routing, or a new block-sparse pattern unless separately authorized.

**No source claims that the entire integrated RE architecture is a validated published model.** The paper references establish the building blocks. Our layer allocation, two-hop relays, mixed oHC/attention wiring, and source-anchored relation diffusion remain architectural hypotheses to verify through controlled experiments.

---

## 8. Final non-deviation checklist

- [ ] Exactly **15** encoder stages, no hidden additional FFNs.
- [ ] Stage **1** local-only; stages **6 and 11** local + two-way global relay sparse attention.
- [ ] Exactly **16 persistent, learned global relays**, separate from original UTF-8 text.
- [ ] Local radius **128 each side**, not total window 128.
- [ ] Relays use oHC residual streams and are untouched by wavelets, Lngram, and GDN-2.
- [ ] Exactly **3 Lngrams** and **3 SwiGLUs**.
- [ ] **Two dedicated relation-to-all-source sparse reads** remain inside every diffusion iteration.
- [ ] No T×T encoder self-attention, approximate nearest-neighbor index, or substituted sparse algorithm.
- [ ] All predicted relation labels, entities and evidence refer to the **unchanged existing source text**.
- [ ] Do not change tokenizer, diffusion schedule, energy guidance, or separate source-bank semantics.
- [ ] Report outcomes as experimental until trained and ablated.
