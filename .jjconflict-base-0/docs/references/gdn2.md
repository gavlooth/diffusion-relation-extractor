# Source mixer replacement: prepared v10 bidirectional KronLSTM + HOLA

**PREPARED, not launched.** Native v10 schedules use `K`
(`OperatorKind::KronHola`, `StageOperator::KronHolaBidir`), not `D`; there is no
native GDN runtime alias. The old `dre-gdn2` sources are not the active mixer.
Current native-v9 training at `ba30ca3e337f28f8a5f2ad5eefebafffa434d240` remains
untouched: no restart, live binary swap or checkpoint mutation is authorized.
This existing reference URL retains the replacement contract and the frozen old
GDN-2 note below, not two interchangeable runtime architectures.

## Sources and verification status

- KronLSTM: <https://arxiv.org/abs/2610.26834>, especially Eq. (10).
- HOLA: <https://arxiv.org/abs/2607.02303>.
- Reusable Burn/CubeCL code: exact `delta-block-lm` commit
  `6231ba0ae9be3320fbe84b7888eed3b6fed6bc44`, including learned affine gate
  offsets from ancestor `880d61832bebeee502dc4b67cbce6d91942122ba`.
  Relevant source is `crates/mixers/src/{lib,normalization,reference,hola,cache_reference}.rs`
  plus the pinned kernels, not the mutable default workspace or LM composition.

The preferred source received static review, **not completed numerical
certification**. Earlier gate-bias checks predate its normalization/readout/init
corrections and cannot certify this revision. The focused gates below remain
parent-owned integration work; no new numerical, F1 or deployment result is
claimed. Delta is a code source, not a learned-tensor donor.

## Native shape and exact layer ordering

Native width is 512, with **four heads in each direction**, key width 32,
value width 64 and convolution width four. Forward and reverse own independent
projections, convolution taps, recurrent states, cache norms, sinks and blends.
For a directional document, `raw_q/raw_k/raw_v` are projected, causally
convolved and SiLU-activated features. Recurrent inputs and update are:

```text
q = raw_q / max(||raw_q||₂, 1e-12)
k = raw_k / max(||raw_k||₂, 1e-12)
v = raw_v / max(||raw_v||₂, 1e-12)
alpha = exp(-exp(decay_scale) * softplus(W_decay x + decay_bias))
beta = sigmoid(W_erase x + b_erase)        # scalar per head
c = sigmoid(W_write x + b_write)           # scalar per head
S_bar = diag(alpha) S_prev
z = c - beta * kᵀ S_bar v
S = S_bar + z k vᵀ
hidden = Sᵀ q / sqrt(32)
surprise = ||z k vᵀ||_F
```

The scan owns the recurrent query scale **exactly once**. Squared L2 norm is
floored at `1e-24` before sqrt, not offset by additive epsilon; this avoids a
zero-vector sqrt adjoint singularity. State is zero at each document start.
Padding emits zero and never advances state.

HOLA uses **separate learned RMSNorms of pre-floor `raw_q/raw_k`** and stores
**original pre-floor `raw_v`**, not recurrent-normalized values. Its exact read
is softmax over eligible `q_cache·k_cache/sqrt(32)` logits and one learned
per-head sink logit with exactly zero value. The active Kron update Frobenius
surprise selects top-capacity memory; ties choose earlier directional source
positions. Selection is discrete; selected original K/V, read norms, sink and
blend retain their appropriate gradients.

```text
mixed = hidden + sigmoid(cache.gate) * exact_read
finished = RMSNorm_64(mixed * sigmoid(W_output_gate x + b_output_gate))
output = [finished_forward ; realign(finished_reverse)] W_output
```

The sigmoid affine output gate precedes value-head RMSNorm. Concatenating
256+256 then applying one 512→512 projection equals summing two directional
projections, without two redundant width-512 intermediate outputs. Invalid
positions are selected to zero before projections/convolutions and after output;
arithmetic `NaN * 0` is not a masking contract. Recurrent/cache arithmetic stays FP32.

## Ordinary bidirectional document visibility

Reverse **each packed document independently before convolution, scan and
HOLA**, then realign its finished features. Reversing an entire packed row would
change membership and is not implemented. Both directions reset within the same
document ranges; neither reads another document or padding.

| Setting | Native default | Meaning |
| --- | ---: | --- |
| `numerical_tile` | 16 | Kernel/replay execution tile only |
| `cache_capacity` | 64 | Retained original source KV positions per head/direction |
| `local_span` | 256 | Logical HOLA chunk length |

These settings are independent. Logical chunks begin at document-relative
directional position zero, not a packed-row offset. A query sees top-surprise
memory from earlier completed logical chunks plus causal positions (including
itself) in the current logical chunk. A numerical tile boundary cannot truncate
that prefix to 16. The immutable plan contains document/chunk topology only;
directions select independently from their own surprise and source features.

This is ordinary whole-known-source encoding, **not** the donor LM separate
SBD noisy-token/frozen-prefix recurrence. No annotation, predicted label or
refinement guess enters HOLA. Earlier bidirectional source layers can already
incorporate the whole document: the network as a whole is not causal.

## Initialization, names and explicit import

Input projection weights and convolution taps use `Normal(0,.02)`. Learned
erase/write biases start at zero. Output-gate weights start at zero and learned
biases at 3. HOLA RMS gains start at one, blend logits at -4 and sinks at zero.
`decay_scale=log(U(0,16))`; dt is log-uniform on [.001,.1] and mapped through
inverse softplus into `decay_bias`. Shared residual output initialization is
`Normal(0,.02/sqrt(2*encoder_depth))`. The encoder passes its **actual schedule
length**, including 15 for A4 and 20 for grown A5, not a fixed donor LM depth.

Native schedules are `LWNKFHWNKFHWNKF` and `LWNKFHWNKFKHHWNKFKHF`. Native names
are `OperatorKind::KronHola`, block descriptor `KronHolaBidir` and shared config
`kron_hola`. Old `Gdn2`, `gdn2`, `scan` and `checkpoint_interval` are not runtime
compatibility switches. Non-mixer names and initialization order remain stable.
The terminal hybrid stage retains source projections/relay K/V, while its unused
relay Q/O parameters stay removed.

V10 model identity is
`multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10`, output
`learned_output_heads_v10`, mixer `kron_hola_bidirectional_clean_source_v1`.
The live full-policy-sum commitment identity remains
`learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3`.
No measured-common-time/H*993 objective is introduced. WNet J4, compact Lngram,
the extraction-specific oHC wrapper and user-overridden K64/AdamW/no EM remain.

A5 old prefixes are `encoder.backbone.stages.{i}.operator.Gdn2.` and new prefixes
`encoder.backbone.stages.{i}.operator.KronHolaBidir.` at indices `[3,8,10,15,17]`.
**Every mixer leaf and optimizer state is fresh; transfer is NONE.**
Shape-compatible old projections alone do not justify transfer. Directional leaves:

| Relative parameter, under each of `forward` and `reverse` | Native shape |
| --- | --- |
| `q.weight`, `k.weight`, `decay.weight` | [512,128] each |
| `v.weight`, `output_gate.weight` | [512,256] each |
| `erase.weight`, `write.weight` | [512,4] each |
| `erase.bias`, `write.bias` | [4] each |
| `output_gate.bias` | [256] |
| `q_conv`, `k_conv` | [4,128] each |
| `v_conv` | [4,256] |
| `decay_scale` | [4] |
| `decay_bias` | [128] |
| `norm.gamma` | [64] |
| `cache.q_norm.gamma`, `cache.k_norm.gamma` | [32] each |
| `cache.gate`, `cache.sink` | [4] each |

One shared `output.weight:[512,512]` has no bias. No old low-rank decay/output
hidden projection or GDN-specific per-key/per-value erase/write gate remains.

One extended explicit immutable live-ba30 **v9→v10** import classifies exact
copy, drop, row subset and fresh state. It retains every otherwise unchanged
non-mixer tensor/ID/moment/clock exactly, except the declared circuit/terminal
drops, Fact/energy row subsets and fresh shared-circuit transition/group gate.
The v9 donor already has selected-label inputs; append no rows. New IDs are
disjoint from every source ID and Adam starts lazy zero/time0. Preserve loader,
data/RNG/history, step/token clocks, effective retained LR and saved Lngram
optimizer profile; clear invalid calibration/selection/quality state. See the
[complete circuit/import contract](joint_circuit.md#extended-explicit-v9-to-v10-import-contract).
There is no intermediate v6 import, shape-based GDN conversion, function-
preservation promise or equivalent-F1 claim. Ordinary v9 native resume is rejected.

## Focused parent acceptance gates — pending, not results

`dre-kron-hola/src/layer_reference.rs` contains independent plain-f64 projection,
convolution, floor normalization, scalar Kron recurrence, document-relative
surprise selection, exact attention, affine gates, RMS and bidirectional
realignment. It does not call production scan/cache helpers. Whole-layer gates
compare outputs and directional input/parameter finite differences, including
both directions cache norms, blend/sink, affine biases, convolution and output.
Additional cases cover tiny/zero floor VJPs, dirty padding, packed/separate
caches and logical256 visibility across numerical16 boundaries.

Focused filters for the parent after the single integrated build:

```text
cargo test -p dre-kron-hola --features cpu-oracle kron_hola_
cargo test -p dre-kron-hola --features cpu-oracle kron_floor_
cargo test -p dre-encoder kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_cpu
DRE_TEST_GPU=1 cargo test -p dre-kron-hola kron_hola_whole_layer_f64_forward_and_gradients_gpu -- --ignored
DRE_TEST_GPU=1 cargo test -p dre-encoder kron_hola_a5_real_encoder_packed_forward_reverse_and_cache_gradients_gpu -- --ignored
```

The actual A5 gate retains oHC/wavelet/Lngram/banks/relay paths, compares packed
and separate banks, checks neighboring-document isolation/source-ID immutability
and live forward/reverse cache gradients. Formula-based parameter inventories
retain terminal source-only and trainability boundaries, without incidental
hardcoded total-count pins. Independent references/gate source are not evidence
of execution; numerical, real update/import and regression acceptance belong to
parent integration, and trained quality/resource admission remain separate.

## Frozen historical GDN-2 note

The following note is preserved verbatim from the pre-replacement repair snapshot.
All “current”, “native”, v9 cutover, defaults, gates and measurements inside it
refer only to that historical GDN-2 source. They are **not** v10 runtime policy,
a certification of Kron/HOLA or a statement about the live ba30 trainer.

<details>
<summary>Historical GDN-2 equations, repairs and recorded backend results</summary>

# Gated DeltaNet-2 reference

## Sources

- Paper: Hatamizadeh, Choi & Kautz, *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*, arXiv:2605.22791v1 (21 May 2026), §3.1 Eqs. (8)–(12), §3.3 Eqs. (18)–(25), §3.4 Eqs. (26)–(28), and Appendix B: <https://arxiv.org/html/2605.22791v1>.
- Official implementation: <https://github.com/NVlabs/GatedDeltaNet-2>, commit `de8476de0fecae08fc16f0bf3154900244c61c73` (HEAD read 2026-10-13). Relevant files: `lit_gpt/gdn2.py`, `lit_gpt/gdn2_ops/fused_recurrent_gdn2.py`, and `lit_gpt/gdn2_ops/chunk_gdn2.py`.

## Equations implemented

For one head, with key width `d_k=32` and value width `d_v=64`, scan inputs are prepared `q,k,g,b ∈ R^d_k` and `v,w ∈ R^d_v`; state `S ∈ R^(d_k×d_v)`. `g` is FP32 log-decay, not a pre-exponentiated alpha tensor. Eqs. (8)–(10) define

```text
e = b ⊙ k                         [d_k]
z = w ⊙ v                         [d_v]
S_bar = Diag(alpha) S_prev        [d_k, d_v]
r = S_bar^T e                     [d_v]
S = S_bar + k (z-r)^T             [d_k, d_v]
o = S^T q                         [d_v]
```

Eq. (11) parameterizes erase and write independently:

```text
b = sigmoid(W_b x)                [d_k]
w = sigmoid(W_w x)                [d_v]
```

Eq. (12) parameterizes channel decay in FP32:

```text
g = -exp(a) ⊙ softplus(W_f x + delta)
alpha = exp(g)
```

The official mixer additionally projects q/k/v, applies short causal depthwise convolutions and SiLU, L2-normalizes q and k, scales normalized q by `1/sqrt(d_k)` exactly once, and finishes with value-head RMSNorm **before** multiplication by the separate SiLU output gate, then output projection. The gate code uses per-key-channel `dt_bias`, per-head `A_log` repeated over 32 key channels, sigmoid erase/write projections, and `f_proj` through an intermediate value-head width. The q/k normalization uses `sqrt(sum(x²) + 1e-6)`; output RMSNorm retains `eps=1e-5`, so the query scale is not generally canceled by that norm.

## Spec adaptations and implementation decisions

- The normative spec fixes four heads per direction, `d_k=32`, `d_v=64`, and two directions. Each direction is a separate scan; the reverse direction reverses each document independently, applies its per-token output normalization and gate in reversed order, then realigns the finished outputs. Bidirectionality is this project's RE adaptation, not an experiment in the causal paper.
- The compact specification recurrence is exactly the tokenwise recurrence above. State resets at each document start; padding neither changes state nor emits nonzero output.
- The official code's training algorithm is a chunkwise WY/Triton schedule; value columns evolve independently. `backbone.gdn2.scan` selects `serial` (the independently checkpointed scalar implementation) or `chunked` (the CubeCL chunkwise WY implementation). The default is `chunked`. Both now consume log-decay and reconstruct local transfers before exponentiating; the historical backend gates below predate this numerical cutover. No learned parameter names or shapes change.
- The official implementation contains an optional beta-contrast guard which modifies `b`. Eqs. (8)–(12) and the locked spec do not include this behavior, so the baseline does not apply it.
- Paper discussion allows negative-eigenvalue erase gates up to `[0,2]`; the spec requires `[0,1]`, so the optional scaling is disabled.
- The paper's short convolutions are causal. To retain those exact inputs per direction, the bidirectional adaptation reverses each document before using the same causal convolution in the reverse direction.
- The causal depthwise convolution masks lag `l` at position `t` only when `t - doc_start[t] >= l` and `t` is valid. The position check is explicit: comparing a document-start marker against a zero-padded shifted marker incorrectly marks lagged values active at `t=0` when the true document start is also zero.
- The paper's output normalization and gating are applied per value head; the output projection returns the concatenated bidirectional width to 512.
- D1 specifies FP32 for this machine; all recurrence inputs/state and decay are FP32.
- All linear weights use the official Xavier-uniform gain `2^-2.5`; the existing output-gate bias is initialized to zero **only on fresh construction**. The official layer configures short convolutions with kernel width 4, no bias, and SiLU; this module initializes their taps with `U[-0.05,0.05]` rather than relying on the external `ShortConvolution` initializer. Independent seeded device-RNG draws initialize `A_log=log(U[1,16])` per head and `dt=exp(U[log(.001),log(.1)])` per key channel, with `dt_bias=inverse_softplus(dt)`. Directions draw independently; rates and step sizes are neither sorted nor tied to head order.

## Checkpointed backward

The serial scan saves the state at each 32-token segment start and reconstructs at most 32 tokens per backward dispatch. Both forward state and reverse adjoint reconstruction use exponentials of **local interval log sums**, plus additive innovations/sources; they never multiply prematurely rounded per-token alpha values. Forward innovations share segment-local storage with the reverse sources after replay, and replay scratch stores the decayed state `Sbar` needed by `dg`. Interval 32 reduces checkpoint storage by 32× versus retaining every token state: for one direction at `B=1,T=2048`, checkpoints occupy about 2 MiB (four heads, FP32), and both directions use about 4 MiB. One work item processes each value column; backward writes per-column partials for q, k, g, and erase, followed by a reduction across columns. These temporary partials occupy about 4 MiB at `B=1` for one segment, and replay scratch occupies about 1 MiB. The final dispatch may contain fewer tokens than the configured interval, so gradient reduction decodes rows with the active chunk length and guards global token positions.

## Chunkwise WY forward and backward

`crates/dre-gdn2/src/chunked.rs` is an original implementation of the paper equations, not a copy of the proprietary official Triton source. The official pinned source was read for its score construction, triangular solve and gate-aware backward; its optional beta guard remains disabled here, as in the serial oracle.

For a chunk of `C=16` tokens (the official Triton implementation uses 64), the paper's Eqs. (18)–(22) give:

```text
gamma_r = exp(sum_{l=1..r} g_l)
Ebar_r = gamma_r * (b_r * k_r)
Kbar_r = k_r / gamma_r
Z_r = w_r * v_r
T = tril(Ebar Kbar^T, -1)
A = (I + T)^-1
Y = A Ebar; U = A Z
R = U - Y S0 = A (Z - Ebar S0)
```

Equations (23)–(25) give the boundary recurrence and parallel outputs:

```text
Ktail_r = (gamma_C / gamma_r) * k_r
Qgamma_r = gamma_r * q_r
M_rs = 1[r >= s] dot(q_r, (gamma_r/gamma_s) * k_s)
S1 = Diag(gamma_C) S0 + Ktail^T R
O = Qgamma S0 + M R
```

Every causal transfer is computed as `exp(sum_{l=s+1..r} g_l)` over its local interval, not by dividing cumulative products or exponentiating a positive inverse. A valid document start inside that interval forces exact zero transfer separately from the log sum; invalid/padded tokens contribute log(1)=0 and have zero query/key/write contribution and zero gradients. Thus padding carries state and adjoints unchanged, including a gap inside one document. This handles documents crossing chunk boundaries, multiple documents in a chunk and partial final chunks without inverse overflow or full-length token-pair buffers. `Sbar` is reconstructed from these same interval transfers in backward, rather than multiplying `Sprev` by a rounded `exp(g_r)`.

For local sums with `abs(sum_g)<1e-5`, both GPU paths use `1+expm1(sum_g)` via CubeCL's existing stable near-zero primitive; outside that primitive's range they use native `exp(sum_g)`. This prevents native exponential ULP error near one from overwhelming tiny cumulative forgetting across chunk boundaries, without the cancellation that unconditional `1+expm1` would introduce for strongly negative sums. This is numerical evaluation of the same exponential, not a changed decay schedule or model threshold.

The backward uses the implicit transposed solve equivalent to the inverse VJP in Eq. (28), keeping the two independent gates inside their respective products:

```text
dR = M^T dO + Ktail dS1
dZ = A^T dR
dS0 = Diag(gamma_C) dS1 + Qgamma^T dO - Ebar^T dZ
```

Within every chunk, token states and adjoints are reconstructed independently by local log-decay transfers and saved `R`, not by serial token replay. For token `r`, let `G_r` be the adjoint of its updated state and `Sbar_r` its reset-aware decayed state. The gate-aware VJP is:

```text
G_r = Diag(gamma_C/gamma_r) dS1 + q_r dO_r^T
      + sum_{s>r} Diag(gamma_s/gamma_r) (q_s dO_s^T - e_s dZ_s^T)
dq_r = S_r dO_r
dk_r = G_r R_r - b_r * (Sbar_r dZ_r)
db_r = -k_r * (Sbar_r dZ_r)
dg_r = rowsum((G_r - e_r dZ_r^T) * Sbar_r)
dv_r = w_r * dZ_r; dw_r = v_r * dZ_r
```

These expressions include the write and erase contributions to `dA` from Eqs. (26)–(27); no scalar-beta post-scaling is used. Value-column reductions are done by token/key-channel owners, avoiding full-sequence per-value partial-gradient buffers. Only the boundary states/adjoints recur across chunks; score, inverse, output and input-gradient work is parallel across chunks or tokens. Saved forward data is one FP32 boundary state plus `R` per chunk. Decay tables have two **fixed chunk-size** token axes, never two full-sequence axes; all allocations use the backend allocator.

### Regression contract and historical rollout

`gdn2_chunked_packed_both_directions_f64_gate` compares forward and all six input gradients to the unquantized serial f64 reference under PLAN §8.1 at `T={5,33,64,257,2048}`. It reverses each document independently for the reverse traversal and includes packed documents, internal and trailing padding, nonuniform upstream gradients and resets inside/across chunks. Padded outputs and all padded gradients must be exactly zero. `gdn2_chunked_vs_serial_m0b_timing` measures one direction at B=4,T=2048 with nonzero deterministic inputs, three warm-ups and five synchronized forward-plus-backward runs.

Current regressions additionally cover `g=-1e-8` (where FP32 `exp(g)` is exactly one) over 1,025 CPU / 2,049 GPU tokens, closed-form output and `dg`, strongly forgetting `g=-1000` without inverse overflow, padding inside a single document, the near-zero-output RMS-epsilon query-scale witness, seeded independent initialization, fresh-only zero bias and learned-record preservation. `gdn2_bidirectional_full_layer_matches_f64_cpu` exercises the complete layer and directional/parameter gradients on CPU; the serial and chunked GPU full-layer gates remain available. These repaired paths have not been re-run by this implementation slice; integrated verification is separate.

The public f64 `Gdn2Token` / `reference::Token` fourth field and constructor argument are now `log_decay`, and the fourth backward field is `dL/dg`. All six autodiff input joins remain independent. Low-level scans accept already prepared q, so query scaling is solely the full layer's responsibility.

This is a semantic v9 cutover despite unchanged learned tensor names/shapes. Native loading must not silently resume pre-v9 math. Explicit historical import preserves learned output-gate biases, `A_log`, and `dt_bias`; no runtime legacy-math mode or fresh reinitialization is used to disguise an import.

The measurements below are **historical pre-v9 alpha-path/query-scale results**, not verification of the repaired log-decay implementation.


Local Intel Arc Vulkan FP32 result (15 Oct 2026): **PASS**, all 70 forward/gradient comparisons over the five lengths and two traversals; masked outputs and gradients exactly zero. The largest absolute errors across those cases were:

| Quantity | Maximum absolute error |
| --- | ---: |
| output | 6.982e-7 |
| dq | 2.442e-6 |
| dk | 3.294e-6 |
| dv | 6.573e-7 |
| dalpha | 1.324e-6 |
| db | 7.313e-7 |
| dw | 6.752e-7 |

The largest reported p99 error/tolerance ratio was 0.02505. No FP32 tolerance was widened. The dispatch uses an explicit 64-unit workgroup, rather than assuming `CubeDim::new(client, 64)` actually returns 64 units: the local Vulkan subgroup workaround can report plane width 1, under which that heuristic returned only 8 units.

`gdn2_chunked_layer_matches_f64` also passed locally at T=5 and 33, covering the complete bidirectional layer, document reversal/realignment, input directional derivatives and selected parameter gradients. Maximum full-layer output errors were 2.920e-11 and 1.305e-10 respectively. The f64 oracle's own eight-direction check for each of the six recurrence input groups and the retained serial GPU forward/all-six-gradient regression both passed.

The orchestrator reported the same raw FP32 gate **PASS on Spark CUDA**, 1 test in 2.62 s, largest reported p99 error/tolerance ratio approximately 0.025, NVIDIA Xid count unchanged at 21→21. With both backend gates and the local complete-layer gate passing, `chunked` is now the default. CUDA timing remains orchestrator-owned and is not inferred from Vulkan timings.

Checkpoint configuration compatibility is tested: Burn's `Config` derive supplies constructor defaults but does not default newly added serde fields. The scan field therefore has optional storage; omission in an older checkpoint selects the current gated default, while newly saved configs write `"scan": "chunked"` or `"scan": "serial"`. Parameter records are unchanged. Rust callers can select the oracle with `Gdn2BidirectionalConfig::new().with_scan(Some("serial".to_string()))`.


## DGX Spark Xid 109

The GB10 Vulkan device intermittently hangs in SwiGLU after a completed GDN-2 forward/backward. The process then times out while resolving the SwiGLU result; the kernel driver reports Xid 109 (`CTX SWITCH TIMEOUT`). The repeated failure depends on workload order and was not reproduced on the Intel Arc GPU with checked indexing.

Observed Spark Xid counts and outcomes:

- The first checked-indexing stages 4–5 probe increased the count 6→7. Setting `CUBECL_AUTOTUNE_LEVEL=minimal` still failed (7→8); `CUBECL_DEBUG_LOG` captured the failing autotune path and the count increased 8→9. A separate `BURN_FUSION_LOG=full` stages 4–5 probe passed once without a new Xid (10→10), but logging changes scheduling.
- GDN-2 alone at B=4,T=64 passed without a new Xid (9→9). Its measured scan dispatches took 2.6–24.6 ms, backward dispatches 8.9–70.8 ms, and reductions 1.7–10.1 ms. A SwiGLU-only prewarm passed (9→9), but the subsequent stages 4–5 probe failed (9→10).
- A sync only after the gate projection did not prevent the hang (10→11). Skipping the product sync in the hand-written SwiGLU probe also failed (11→12). Limiting Fusion `max_graph_size` to 8 did not help (12→13).
- The Burn-only regression workload (20 512×512 matmuls followed by B=4,T=64 SwiGLU forward/backward) passed in 28.4 s. Its immediate pre-run Spark Xid count was not captured; the post-run count was 13.
- The production `SwiGluStage` experiment with `Device::flush()` timed out after stage 4 and was followed by count 14. Replacing it with `Device::sync()` also timed out; the subsequent count was 15. A later all-sync manual variant timed out after stage 4, with count 15→16. The earlier all-sync probe had passed once, so that outcome was not repeatable. The monotone sync-removal search was stopped because even the all-sync manual variant no longer reproduced a pass.

These observations do not isolate a faulty GDN-2 write or a single slow GDN-2 dispatch. The no-GDN-2 control passes, full Fusion logging changes the result, and repeated all-sync behavior is inconsistent. Together with Xid 109 and concurrent llama services on the Spark, the current diagnosis is a GB10 Vulkan driver/firmware scheduling issue, not a demonstrated GDN-2 correctness defect. No synchronization workaround is retained in the encoder.

</details>
