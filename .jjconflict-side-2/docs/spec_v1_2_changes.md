# Spec v1.1 → v1.2 changes and their implementation status

Compared: `docs/SPEC.md` as it was at v1.1 (13 Oct 2026, sha256 `5c4699b1…eb349e88`) against
`docs/SPEC_v1_2.md` (14 Oct 2026, sha256 `a8d44633322dff6347102dd025698b7214d9e8cecba1cc9a023fd8ac2417b857`;
the file was removed after its content was merged into `docs/SPEC.md` v1.3 and is kept in version control history).
Code state: the working copy of 14 Oct 2026 (crates `dre-relations`, `dre-encoder`, root package).

v1.2 changes only the relation denoiser's two global reads. It turns them from "two cross-attention reads"
into two **named, mandatory** layers `SparseGlobalAttention1` (`S1`, stage-5 bank) and
`SparseGlobalAttention2` (`S2`, stage-15 bank) with a full contract (new §4.1) and acceptance tests (§4.1.3).
The encoder, tokenizer, diffusion state, training and output contract are unchanged.

The computation itself already matches v1.2: `AnnotationDenoiser::step` (`crates/dre-relations/src/denoiser.rs`)
runs `read_early` → `graph` → `read_final` → heads at every refinement step; each read is
`x + W_O · softmax(Q Kᵀ/√64 + mask) V` with `Q = W_Q · RMSNorm(x)` (`read.rs`), over every valid position of the
slot's own document, with separate parameters per read, banks projected once per batch by `prepare`, and
Burn `attention` over `[B,8,C,T]` (never `[T,T]`). What v1.2 adds that the code lacks is mostly naming/structure
and tests.

Classes: **implemented** (code already does it), **code** (needs a code or test change; crate and what),
**docs** (wording only).

| # | v1.2 change (section) | Class | Crate / what |
|---|---|---|---|
| 1 | Title v1.2, date 14 Oct (header) | docs | — |
| 2 | §0 diagram: steps (A)/(C) renamed "SPARSE GLOBAL ATTENTION #1/#2" | docs | order A→B→C→D already in `AnnotationDenoiser::step` |
| 3 | §0 summary + new "Mandatory sparse retrieval layers — at a glance": two named layers, `M×T`, every iteration, outside the 15 stages | implemented (behavior); code (names) | see #6 |
| 4 | §0.2 source-precedence row: S1/S2 [22,23,24], must not be replaced by symmetric Longformer, top-k, pooling, one combined read | implemented | evidence "dense cross-attention reference" is test #11 |
| 5 | §2 depth sentence: S1/S2 counted outside the 15 stages | docs | — |
| 6 | §4.1 normative modules + agent stop rule: two **standalone modules named `SparseGlobalAttention1/2`**, each with its own `W_Q,W_K,W_V,W_O` | code | `dre-relations`: replace `GlobalRead` fields `read_early`/`read_final` and the bank projections in `SourceBanks` (`early_key/value`, `final_key/value`) by two modules `SparseGlobalAttention1`, `SparseGlobalAttention2`, each owning its Q/K/V/O and a `project_bank(H_c)` used once per batch by `prepare`, plus a `source_bank_stage()` (5 / 15). Math and parameter count unchanged. Callers: `denoiser.rs`, `baseline.rs` (uses `GlobalRead`), `lib.rs` exports, `tests/relations.rs`; root `src/bin/param_count.rs` row labels. Record paths change, so phase-2 bundles saved before the rename no longer load. |
| 7 | §4.1.1 tensor contract: `Q = split8(RMSNorm(R) W_Q)`, `K,V = split8(H_c W)`, `R' = R + read`, order S1 → graph → S2 → heads, no SwiGLU after S1/S2 | implemented | `read.rs`, `denoiser.rs`; Burn `Linear` carries biases (spec counts ignore biases) |
| 8 | §4.1.2 noncausal, padding and other-document keys masked, no key-side pruning, standard fused cross-attention, `[B,8,M,T]` only | implemented | `plan::document_key_mask`, `read::exact_read` (Burn `attention`) |
| 9 | §4.1.2 banks prepared once per encoder run and kept on autograd in training | implemented | `prepare` once per batch; `training_loss` runs the trained step on the attached cache; `without_autodiff` only in the self-conditioning first pass (spec §8.1). (State of 14 Oct 2026; EXP-004 later removed `training_loss` and self-conditioning, and the joint phase-2 chain trains on the attached cache.) |
| 10 | §4.1.2 empty/entirely padded source → explicit invalid-input result; `M=0` → skip both layers, zero annotations | code (small) | Root `src/extract.rs`: return an explicit error variant for a source with zero tokens (today: no entities → empty output; any entity → "span covers no token"; `dre-core` `DocumentLayout::packed` panics on an empty document). `dre-relations`: `AnnotationDenoiser::run`/`step` return empty `[B,0,·]` outputs for `M=0` instead of `Tensor::cat` on an empty list (callers `extract.rs` and `train/training_loop.rs` skip `M=0` today; padded slots of a row already give exactly zero outputs). |
| 11 | §4.1.3 test 1: shape `[B,8,M,T]` logits, output `[B,M,512]`, no document-to-document allocation | code (test) | `dre-relations/tests/relations.rs`: `denoiser_contract` checks Q, banks and outputs; add the `[B,8,M,T]` weight shape per layer and a fusion-observer check (PLAN §8.2) that no tensor in a denoiser step has two `T`-sized axes |
| 12 | §4.1.3 test 2: exact reference incl. padding, FP32 (BF16 later) tolerance, gradients to the query projection and both banks | code (test) | `dre-relations`: new `f64` reference of S1/S2 (with projections) vs GPU forward; gradients w.r.t. `W_Q`, `H_early`, `H_final` vs the `f64` gradients (PLAN §8.1) |
| 13 | §4.1.3 test 3: remote needle at early / middle / end of a 2048-token source | code (test) | `dre-relations`: `distant_needle` is listed in PLAN M9 but not in the code; `global_read_addressability` covers addressability of the raw read at `T=777` only |
| 14 | §4.1.3 test 4: perturb `H_early` / `H_final` separately, only the matching read changes; disabling either changes the outcome | code (test, partial) | `denoiser_contract` zeroes each `W_O` (disabling part); add the perturbation part |
| 15 | §4.1.3 test 5: chunked = unchunked, variable `M`, zero-candidate samples, padding, byte-fallback offsets | code (test, partial) | `large_m` covers chunk sizes and variable `M`; add a zero-candidate row and a byte-fallback-offset case through the read path |
| 16 | §4.1.3 test 6: score work `2·K_diff·H·M·T`, no `[T,T]` | code (test) | `dre-relations`: count attention calls and their score shapes over an episode (fusion observer) |
| 17 | §4.1.2 cost example | docs | — |
| 18 | §6.4 heading/text: S1/S2, independent Q/K/V/O | implemented | names per #6 |
| 19 | §11 item 8: run every §4.1.3 test | code (test) | = #11–#16 |
| 20 | §11 module list `relations/sparse_global_attention_1`, `_2` | code | part of #6 (one module file, two named types or instances) |
| 21 | §12.1 / §12.2 wording for S1/S2 | docs | count unchanged (`2·4·512²`) |
| 22 | §13 YAML `denoiser.sparse_global_attention` block | implemented | `AnnotationDenoiserConfig` supplies `heads` and `head_dim`; actual bank and output dimensions are exercised by `denoiser_contract`. Fixed flags (`mandatory`, `noncausal`, `source_key_top_k: null`, `allow_TxT_attention_matrix: false`) are code properties checked by #11 and #16, not config switches. Default/name-only assertions were removed. |
| 23 | §14 references [23] ETC, [24] HF Longformer | docs | optional reference note `docs/references/sparse_global_attention.md` with [22–24] |
| 24 | "Final interpretation" wording | docs | — |
| 25 | §15.1 item 8: implement `SparseGlobalAttention1/2` | code | = #6 |
| 26 | §15.2 CI: `sparse_global_attention_layers == [...]`, `S1/S2.source_bank_stage`, `query_len == M`, `kv_len == T`, 8×64, no key sampling, no `T×T` | code (test) | `dre-relations` tests after #6 (names and bank stages), #11 and #16 |
| 27 | §15.3 deviation list wording | docs | — |

## Summary

- 27 changes: 8 docs only, 6 already implemented (#3 and #18 also need the rename), 13 need code or tests
  (#19, #20, #25 and #26 repeat the work of #6 and #11–#16, so the distinct work is the three items below).
- Code changes besides the v1.3 relay attention, all in `dre-relations` unless stated:
  1. Two standalone modules `SparseGlobalAttention1/2` owning their Q/K/V/O (move the bank projections out of
     `SourceBanks`), `source_bank_stage` 5 / 15; update `baseline.rs`, exports, tests and root `param_count` labels.
  2. Explicit invalid-input error for an empty source (root `src/extract.rs`; `dre-core` layout panics today) and
     `M=0` handling inside `AnnotationDenoiser::run`/`step`.
  3. Tests: `f64` reference with gradients to `W_Q` and both banks; `distant_needle` at early/middle/end of
     `T=2048`; bank-perturbation isolation; `[B,8,M,T]` shape + no two-`T`-axis tensor (fusion observer); score-work
     count `2·K_diff·H·M·T`; zero-candidate rows in the chunking test and byte-fallback offsets in
     `byte_fallback_offsets`. Tests of config defaults and layer-name strings were removed.
- v1.2 still locks BF16 training (§0, §8.3, §13); the user's decision D1 keeps FP32 for now (PLAN §3, EXP-001).

## Status after the v1.2 code change (14 Oct 2026)

The three code items are done; the table above still describes the code as it was before them.

1. **Modules (#3, #6, #18, #20, #25).** `crates/dre-relations/src/sparse_global_attention.rs` defines
   `SparseGlobalAttention1` (`SOURCE_BANK_STAGE = 5`) and `SparseGlobalAttention2` (`SOURCE_BANK_STAGE = 15`), each
   with its own `norm`, `query`, `key`, `value`, `output` (`W_Q,W_K,W_V,W_O`), `project_bank` (called once per batch
   by `AnnotationDenoiser::prepare`), `forward`, and `weights` (`[B,heads,C,T]`, validation only). The denoiser
   fields are `sparse_global_attention_1` / `_2`; `DocumentCache` holds `early_bank` / `final_bank`;
   `AnnotationDenoiser::sparse_global_attention_layers()` reports name, bank stage, heads and head width.
   `GlobalRead`, `SourceBanks` and `ProjectedBanks` are gone; `read.rs` keeps the head split/merge and the masked
   attention. The phase-1 baseline head reads through its own `SparseGlobalAttention2` instance. Root
   `src/model.rs` asserts at compile time that the two bank stages equal the encoder's `EARLY_BANK_STAGE` and
   `FINAL_BANK_STAGE`; `src/bin/param_count.rs` rows are renamed. Parameter counts are unchanged; record paths
   changed, so bundles saved before (e.g. `runs/packed-p1`, `runs/packed-p2*`) no longer load.
2. **Empty inputs (#10).** Root `src/extract.rs` returns `ExtractError::EmptySource` (re-exported from the crate
   root) when the source has no token, before entities are mapped. `SlotPlan::tensors` accepts `M = 0`;
   `AnnotationDenoiser::step` then returns `[B,0,R]` / `[B,0,T]` logits without running either layer, and `run`
   returns the empty initial state with `steps = 0`.
3. **Tests (#11–#16, #19, #22, #26)** in `crates/dre-relations/tests/`: `denoiser_contract` (per-layer `Q`,
   banks, weights `[B,heads,M,T]`, output `[B,M,h]` at small and spec sizes; separate `W_Q,W_K,W_V,W_O`; `W_O`
   ablation per layer; `M = 0`), `sparse_global_reference` (each layer vs an `f64` reference with packed documents
   and padding; gradients to `W_Q` and to `H_early` / `H_final` vs `f64` central differences),
   `distant_needle` (`T = 2048`, triggers early / middle / end, padding decoys), `sparse_global_isolation`,
   `large_m` (all ordered pairs for 9 and 15 entities, chunk sizes 1/7/64, and a zero-candidate row with
   exactly zero logits), and `byte_fallback_offsets` (packed byte-piece mention positions, chunked =
   unchunked predictions, and exhaustive token-span character-boundary checks), plus the separate binary
   `sparse_global_budget.rs` (fusion observer, `T = 777`: `2·K_diff` calls per chunk with keys over all `T`,
   score work `2·K_diff·B·heads·M·T`, no call for `M = 0`, no tensor with two `T` axes in inference or a
   self-conditioned training step with backward). The empty-source error is tested by
   `empty_source_is_invalid_input` in root `tests/source_immutability.rs`.

Not covered here: `sparse_global_source_only` (v1.3, relays), `large_m` with 33 entities or supplied
candidate lists of 65/200/1000 entries, BF16 tolerances (M15, decision D1), and the optional reference note #23.
The former denoiser `config_contract` default/name checks were removed; tensor behavior is tested by
`denoiser_contract` instead.
