# Correction v1.3 — Sparse Global Connections in Existing Sliding-Window Encoder Layers

**Applies to:** `multilingual_diffusion_relation_extractor_spec.md` (v1.2, 14 October 2026)  
**Component:** small, non-generative, multilingual, source-anchored diffusion relation extractor  
**Status:** historical relay-attention amendment; single-softmax/separate-projection semantics remain applicable, but its radius128 settings and dated stage examples are historical, not an alternative native runtime architecture.
**Native precedence:** [SPEC.md](SPEC.md) and [the whole-triplet design](triplet_diffusion_design.md) define the current production model; [Kron/HOLA](references/kron_hola.md) defines retained source-mixer mathematics and historical donor provenance. This relay amendment is not an active inventory/commit/pair-phase plan.
**Reference foundations:** Longformer [22], ETC [23], Longformer implementation [24], BigBird [25].  
**Design provenance:** the particular learned-relay, two-stage, oHC-wrapped arrangement below is **our proposed adaptation**, not a faithful reproduction of any single cited architecture.

> ## Precedence
> The original correction introduced global relay attention without adding encoder stages. Its dated stage6→11 examples, radius128 equations and complexity figures below retain historical provenance only. Native A5 uses the approved twenty-stage schedule and terminal source-only relay consumer. Current local attention is fixed at `dre_attention::LOCAL_ATTENTION_RADIUS=24` (at most49 same-document source keys plus16 own-document relays for hybrid queries), including the span prior, with no runtime radius128 branch. Changing support changes pretrained outputs despite unchanged projection tensors/IDs, heads and rotary4096; old checkpoint execution requires explicit native metadata conversion into a preserved copy. Do not reconstruct a historical source mixer, schedule or configuration from this note.

---

## 1. Retained relay-attention contract

The original correction established sixteen persistent learned relays, four oHC
streams, radius128 local attention and a single source softmax over the local
window plus all document relays. Nonterminal H updates source and relay
synchronously; source-bank pointers never address relays. The denoiser's two
independent exact all-source reads remain separate, not redundant with relays.

The obsolete mixer-specific schedule and complete pipeline are removed rather
than relabeled as new evidence. The active native A5 sequence is
`LWNKFHWNKFKHHWNKFKHF`, with source banks after5/20 and H at6,12,13,19.
Terminal H reads relay K/V for source output, without unused relay Q/O/update.
All five K stages implement ordinary independent directional Kron/HOLA over clean
source documents. See [the active specification](SPEC.md#2-backbone-tensor-contract-and-layer-accounting)
for shapes and [the mixer reference](references/kron_hola.md) for paper/adaptation
boundaries and reported16+1 CPU mechanism evidence. These are not CUDA/F1 results.


---

## 2. Historical attention pattern (stages 6 and 11, radius128)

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
- Non-H stages pass relays through unchanged; wavelet, Lngram, source positions and source recurrence/cache never treat them as source tokens.
- Stage 1 remains **pure local attention**; global relays are not used or updated there.
- Relay positions may have learned type embeddings or biases distinct from source positions. They do not receive source text offset IDs.
- For the xHC research branch only, relay state must use the same documented stream-count/write-selection contract as source state; do not silently revert relays to single-stream residuals.

### 2.3 Padding and numerical requirements

- Source padding masks must be applied to all source-key portions of both attention patterns. Relay slots are always valid.
- There must be **no cross-document attention** when batching examples.
- The local-source and global-relay logits must share one normalization per query. Independent softmaxes followed by addition change the mechanism and are **not** the baseline.
- The original v1.3 amendment used `radius_each_side=128` (**up to257 local source positions**). That setting is historical. Current native code requires fixed radius24 (**up to49 local source positions**) everywhere, without a compatibility mode.
- Include self/source positions and relay–relay positions as specified; document any relative-position-bias convention separately.
- Build block-sparse/windowed score tensors; **never allocate** `[B,heads,T,T]` for the encoder in production. A dense masked reference is acceptable only for short correctness tests.

---

## 3. Historical dimensions and complexity (radius128, not current admission)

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

### Native configuration reference

Use [SPEC.md §13](SPEC.md#13-configuration-snapshot) and saved native per-block
descriptors. The obsolete duplicate mixer/schedule YAML fragment is removed.
Preserve unchanged tokenizer, WNet J4, compact Lngram, oHC, K64/AdamW/no EM,
source offsets and hard constraints; this historical correction introduces no
extra runtime compatibility branch.


---

## 6. Historical numerical and functional test plan

The dated stage/radius assertions below describe the original amendment, not the current native schedule or executable defaults. Current local and relay-local acceptance uses fixed24, exact per-query Q/K/V masks and the fixed-radius CPU/CUDA admission suite documented in [local_attention.md](references/local_attention.md); historical radius128 results must not be reported as its acceptance.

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

- [ ] Native A5 has exactly20 stages, no hidden extra FFNs; use the active A5 schedule.
- [ ] First L is local-only; nonterminal H updates source/relays synchronously, terminal H is source-only with relay K/V.
- [ ] Exactly **16 persistent, learned global relays**, separate from original UTF-8 text.
- [ ] Native local radius is fixed **24 each side**, at most49 same-document source keys, shared by local, hybrid source and span-prior paths; no radius128 runtime alternative.
- [ ] Relays use oHC streams and pass unchanged through wavelet, Lngram and Kron/HOLA source stages.
- [ ] Exactly3 Lngrams and4 SwiGLUs (original three1024, final2048).
- [ ] **Two dedicated relation-to-all-source sparse reads** remain inside every diffusion iteration.
- [ ] No T×T encoder self-attention, approximate nearest-neighbor index, or substituted sparse algorithm.
- [ ] All predicted relation labels, entities and evidence refer to the **unchanged existing source text**.
- [ ] Do not change tokenizer, diffusion schedule, energy guidance, or separate source-bank semantics.
- [ ] Report outcomes as experimental until trained and ablated.
