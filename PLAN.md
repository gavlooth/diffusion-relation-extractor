# Implementation plan — Multilingual Diffusion Relation Extractor in Burn on the local Intel Arc GPU

Source of truth: [`docs/SPEC.md`](docs/SPEC.md) **v1.3** (agent-locked, 14 Oct 2026): spec v1.2 with the normative
correction [`docs/SPEC_v1_3_correction.md`](docs/SPEC_v1_3_correction.md) applied (encoder stages 6 and 11 become
hybrid local + 16 global relay sparse attention). The code was first built against v1.1 (13 Oct 2026, sha256
`5c4699b1…eb349e88`); the v1.1 → v1.2 changes and their implementation status are in
[`docs/spec_v1_2_changes.md`](docs/spec_v1_2_changes.md), and the work they need is listed in §6 (M9, M12).
Section numbers below refer to v1.3; v1.2 added §4.1 (`SparseGlobalAttention1/2`) and v1.3 split §3.1 into
§3.1.1 (stage 1), §3.1.2 (stages 6 and 11) and §3.1.3 (tests).
This plan says **how** to build that spec in Burn 0.22 on this machine. It does not change the architecture;
anything that would is listed in §3 as a decision or a proposed deviation (spec §15.3 format). Algorithm
internals of oHC, wavelet, Lngram and GDN-2 come from the reference gates in §4, not from this plan.

Burn source references below are relative to `~/.cargo/registry/src/index.crates.io-*/`.

## 1. Target platform (measured on this machine, 2026-10-13)

| Item | Value | Source |
|---|---|---|
| GPU | Intel Arc Graphics (Meteor Lake, Xe-LPG), integrated; kernel driver i915 | `vulkaninfo`, `/proc/self/fdinfo` |
| Driver / API | Mesa 26.2.4 ANV, Vulkan 1.4.354 | `vulkaninfo` |
| Memory | shared system RAM: 78 GiB total, ~26 GiB available when measured; max single allocation 0xEA2F4E400 B (≈58.5 GiB) | `free -g`, `vulkaninfo` |
| Compute limits | subgroup 8–32 (size control on), 48 KiB shared memory per workgroup, 1024 invocations per workgroup | `vulkaninfo` |
| Float types in Burn | `f32` yes, `f16` yes, **`bf16` no** (`Device::supports_dtype`) | `cargo run --release --bin gpu_probe` |
| Cooperative-matrix / BF16 shader extensions | not exposed (`VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16` absent) | `vulkaninfo` |
| NVIDIA / CUDA | none (`nvidia-smi` fails, no NVIDIA PCI device) | `lspci` |
| Toolchain | rustc 1.99.0, cargo 1.99.0; Burn 0.22.0, CubeCL 0.11.0, wgpu 30.0.1 | `cargo` |

Probe results (`src/bin/gpu_probe.rs`, release build, `Device::vulkan(DeviceKind::IntegratedGpu(0)).autodiff()`):

| Timed workload (per pass) | First pass (shader compile + autotune) | Steady state |
|---|---:|---:|
| Burn `attention` with a dense `[T,T]` radius-128 bool mask, 8×64 heads, T=1024, forward + backward, **plus** the mean-square loss, the query-gradient norm and two host scalar reads | 26.4 s cold cache, 1.3–1.4 s warm cache | 83–102 ms |
| `[4096×512]·[512×1024]` f32 matmul incl. a sum + host readback per run | — | 20–25 ms (172–211 GFLOP/s) |

These numbers show only that Burn selects the Arc GPU through Vulkan and that the backward pass yields a finite,
nonzero **query** gradient there (key and value gradients were not inspected). They are not targets and say
nothing about the model's speed: the probe uses a dense `[T,T]` mask (quadratic in `T`), not the spec's
radius-128 operator, and no model component exists yet.

**Backend and features.** `burn = { version = "0.22", features = ["vulkan", "fusion", "autotune", "extension",
"cubecl", "store"] }` (`cargo check --release` resolves). `Device::vulkan(DeviceKind::IntegratedGpu(0))` pins the
wgpu backend to Vulkan/SPIR-V; `.autodiff()` on the device enables gradients. `extension` exposes `burn::backend`
(`burn-core-0.22.0/src/lib.rs:56–58`), `cubecl` exposes `burn::cubecl` (`burn-0.22.0/src/lib.rs:300–304`),
`store` exposes `burn::store::BurnpackStore` (`burn-0.22.0/src/lib.rs:230–234`, `burn-store-0.22.0/src/lib.rs:128–129`).

**Custom GPU operation pattern** (installed sources; template: `burn-signal-0.22.0`):
- One extension trait per operation, `#[backend_extension(Cube, Autodiff, Fusion)] pub trait XOps: Backend`.
  `Cube` is the execution selector for every CubeCL runtime; `Wgpu` and `Cuda` are not selectors
  (`burn-backend-extension-0.22.0/src/lib.rs:76–82`; validation in `src/extension.rs:66–96`).
- The trait has a forward method and a separate backward method, both taking/returning backend tensors
  (`FloatTensor<Self>`, `IntTensor<Self>`), synchronous and non-generic.
- `impl XOps for CubeBackend` launches the CubeCL kernels (`burn::backend::wgpu::CubeBackend`,
  `burn-core-0.22.0/src/backend.rs:28`, `burn-wgpu-0.22.0/src/lib.rs:37`; pattern `burn-signal-0.22.0/src/backends/cubecl.rs:5`).
- With the `fusion` feature the `Cube` dispatch backend is `Fusion<CubeBackend>`
  (`burn-cubecl-0.22.0/src/lib.rs:82–83`), so a `Fusion<B>` implementation is required. The `Fusion` selector
  generates it when every method carries `#[fusion(meta = …)]` (or `dtype`/`shape` expressions) describing the
  outputs as `burn::backend::fusion::custom::TensorSpec` values; tuple outputs are allowed
  (`burn-backend-extension-0.22.0/src/lib.rs:91–129`, `burn-fusion-0.22.0/src/custom.rs:22–32`). Fallback if a
  signature does not fit: handwritten `impl XOps for Fusion<B>` as in `burn-signal-0.22.0/src/backends/fusion.rs:25`.
- Autodiff is handwritten: `impl<B: Backend + XOps, C: CheckpointStrategy> XOps for Autodiff<B, C>`; the forward
  calls `B::forward`, registers a `Backward<B, N>` struct through `prepare::<C>(…).compute_bound().stateful()`, and
  its `backward` calls `B::backward_method` and registers each input gradient
  (`burn-signal-0.22.0/src/backends/autodiff.rs:12–80`; three-parent example `burn-autodiff-0.22.0/src/ops/module.rs:28–62`).
  Types come from `burn::backend::Autodiff` and `burn::backend::autodiff::{ops, checkpoint, grads}`
  (`burn-dispatch-0.22.0/src/lib.rs:91–94`). The macro generates no backward pass (`burn-backend-extension-0.22.0/src/lib.rs:71–73`).
- Model code calls the op through a `Tensor<D>` wrapper using `Tensor::into_dispatch` / `Tensor::from_dispatch`
  (`burn-tensor-0.22.0/src/tensor/api/extension.rs:54,67`).

No installed test runs a CubeCL custom backward under fusion (`burn-0.22.0/tests/backend_extension_runtime.rs`
uses CPU backends), so M0 must demonstrate it on this device before any model kernel is written.

CPU reference oracles for tests are plain Rust `f64` code, so GPU kernels are compared against something that is
not themselves.

## 2. What maps onto existing Burn pieces and what needs custom kernels

| Spec component (§) | Burn 0.22 building blocks | Custom CubeCL kernel? | Gate before coding |
|---|---|---|---|
| NFC + raw-byte offset map (§1.1) | none (pure Rust, `unicode-normalization`) | no | — |
| SentencePiece Unigram + byte fallback (§1.1) | none; tokenizer runs on CPU outside Burn | no | G2 |
| Factorized embedding 131072→256→512, 4-stream init (§1.2) | `nn::Embedding` + `nn::Linear`; per-stream trainable scale/offset `Param`s | no | G3 (init) |
| oHC 4-stream SO(4) wrapper (§2.1) | `nn::RmsNorm`, `nn::Linear`, tensor `matmul`/`stack` on `[B,T,4,4]×[B,T,4,512]` | no | G3 |
| Relay sidecar `G` (§2.1.1): 16 learned relays × 4 streams per document, oHC read/write at stages 6 and 11, pass-through elsewhere | `Param` `[16,4,512]` broadcast per document; the same oHC read/write ops on `[N_doc,16,4,512]` | no | G3 note: whether relay positions share the stage's oHC controller parameters (record the choice) |
| Local attention stage 1, radius 128 (§3.1.1) | `nn::RotaryEncoding` and Q/K/V/O projections via `nn::Linear`; the windowed attention itself | **yes**: windowed attention forward + backward (design below) | — |
| Hybrid local + 16-relay attention, stages 6 and 11 (§3.1.2) | source and relay Q/K/V/O via separate `nn::Linear`s; relay queries via Burn `attention` (§2.3) | **yes**: the §2.2 kernel extended with the 16 relay keys of the query's document in the same softmax (§2.3) | G7 |
| Dynamic undecimated wavelet (§3.2) | `burn::tensor::module::conv1d` with depthwise filters and dilation (filters fixed or trainable: G4 finding), `Tensor::pad(PadMode::Reflect)`, `sigmoid` gates | no | G4 |
| Lngram, 3 modules (§3.3) | `nn::Linear` discretizer, integer address arithmetic on `Int` tensors, `nn::Embedding` tables `[16384,8]` and `[262144,8]` | no for lookup; surrogate gradient decided by G5 | G5 |
| Bidirectional GDN-2 (§3.4) | projections via `nn::Linear`; the recurrence itself | **yes**: forward scan + backward scan | G6 |
| SwiGLU ×3 (§3.5) | `nn::SwiGlu` (512→1024, holds both gate and value projections, `burn-nn-0.22.0/src/activation/swiglu.rs:39–45,65–93`) + `nn::Linear` (1024→512) | no | — |
| Early/final banks (§4) | 4× `nn::Linear` 512→512, computed once per document | no | — |
| Span proposer, mention / entity pooling, pair features (§1.3, §5) | `nn::Linear` start/end/type heads, `select`/`gather`, masked softmax over padded span and mention axes | no | — |
| Soft annotation diffusion (§6) | `nn::Embedding` for label/mask/step embeddings, `attention` for the two cross-reads (`Q_len=M`, `KV_len=T`), gather-based graph-neighbor attention over an explicit neighbor list, `softmax`, `clamp` | no | — |
| Energy / exact constraints (§7) | tensor ops (energy); CPU solver for small factor components | no | after M9 |
| Training (§8) | `optim::AdamWConfig`, `lr_scheduler` (linear warmup + cosine, sequential composition), `grad_clipping` (norm 1.0), `nn::loss::CrossEntropyLoss`; own training loop (self-conditioning needs two passes per step) | no | — |
| Checkpoints (§8.3) | `burn::store::{BurnpackStore, ModuleSnapshot}` (`save_into`/`load_from`, `burn-store-0.22.0/src/traits.rs:51,166,181`) + bundle directory (M5) | no | — |
| Long documents (§13 `max_tokens: 4096`, `document_chunking`) | pure Rust window planner + tensor `slice`/`cat` | no | D5 |

### 2.1 Why local attention needs its own kernel
In Burn 0.22 the window can only be expressed as a mask applied after the scores are computed:
- With autodiff on (training), `attention` lowers to `attention_fallback`
  (`burn-autodiff-0.22.0/src/ops/module.rs:2023–2031`), which forms the full `[B,H,T,T]` score matrix, masks it,
  takes the softmax and keeps it for the backward pass (`burn-backend-0.22.0/src/backend/ops/modules/attention.rs:26–49`).
  At T=2048 with radius 128, a query sees at most 257 keys; counting document edges there are 509,824 valid
  pairs per head (248.94 keys per query on average), so 87.8% of the dense score pairs are computed and stored
  only to be masked away. Projections and other operators are not part of this percentage.
- Without autodiff (inference), the CubeCL flash kernels (`burn-cubecl-0.22.0/src/kernel/attention/base.rs:127–140`)
  avoid storing the full matrix but still visit every key tile; their only structural option is `is_causal`.
- A blocked tensor-op version (128-query blocks against 384-key slices) cuts the waste to about 1.5× but still
  stores the block score tensors and masks their edges after computing them.

### 2.2 Windowed attention kernel design (implemented in M4, measured in M0b)
- **Exact window per query row.** Inputs: `Q,K,V: [B,8,T,64]` (RoPE already applied), and per-position document
  limits `doc_lo, doc_hi: Int [B,T]` (first and last valid position of the token's document; packed rows hold
  several documents, padding has `doc_hi < doc_lo`). The keys of query `q` are exactly
  `lo(q) = max(q−128, doc_lo[q])` through `hi(q) = min(q+128, doc_hi[q])`. Inside a visited key tile every pair
  is tested with `lo(q) ≤ k ≤ hi(q)`; out-of-window and other-document pairs never enter the softmax.
- **Padded and empty rows.** A padded query (`doc_hi[q] < doc_lo[q]`) writes output 0, LSE 0 and zero gradients.
  A valid query always contains `k = q`, so no valid row is fully masked; tests still cover a one-token document.
- **Forward.** A workgroup owns `Bq` query rows and visits key tiles of `Bk` rows covering
  `[q0−128, q0+Bq−1+128]` (at `Bq=Bk=32`: 288 keys, 9 tiles). Online softmax in FP32. No score tensor.
- **Kept for backward.** Retained inputs: `Q`, `K`, `V` and `doc_lo/doc_hi` (references to the existing tensors,
  not copies; their lifetime extends to the backward pass). Additional saved outputs: `O [B,8,T,64]` and
  `LSE [B,8,T]` (f32). At `B=4, T=4096` (FP32): retained `Q,K,V` 96 MiB, `O` + `LSE` 32.5 MiB, limits 128 KiB;
  backward adds `D` (512 KiB) and the gradients. All of these count in the required bytes (§8.2).
- **Backward without atomics.** Pre-pass `Dᵢ = Σ_c dOᵢc·Oᵢc` `[B,8,T]`. Then two kernels, each output element
  written by exactly one workgroup: (1) query-owned pass computes `dQ` by visiting the key tiles of its window;
  (2) key-owned pass computes `dK`, `dV` by visiting the query tiles whose windows reach its keys (the same
  predicate seen from the key side). Scores are recomputed from the retained `Q`, `K` and the limits, and
  probabilities from `LSE`, in both passes. Floating-point atomics are not used, because their availability on
  this device is unmeasured.
- **Shared-memory budget (FP32, head dim 64, one row = 256 B, limit 48 KiB).** Forward and backward tile sizes
  are chosen separately.

  | `(Bq,Bk)` | Forward `256·(Bq + 2·Bk) + 4·Bq·Bk` | Each backward pass `256·(2·Bq + 2·Bk) + 8·Bq + 4·Bq·Bk` |
  |---|---:|---:|
  | `(32,32)` | 28 KiB | 36.25 KiB |
  | `(64,32)` | 40 KiB | 56.5 KiB (does not fit) |
  | `(64,64)` | 64 KiB (does not fit) | 80.5 KiB (does not fit) |

  Accumulators (`O`, `dQ`, `dK`, `dV`) live in registers; register pressure and occupancy are measured in M0b,
  not assumed. Tile sizes are chosen from the M0b numbers within this budget.
- The dense masked version and the blocked tensor-op version stay as test oracles.

`SparseGlobalAttention1/2` in the denoiser (spec §4.1, §6.4) are different: their query length is the number of
candidate slots in one slot chunk, so Burn's `attention` with a padding/document mask is used there; large `M` is
handled by slot chunking (M9).

### 2.3 Hybrid relay attention (stages 6 and 11; spec §2.1.1, §3.1.2)
- **Relays per document.** Packed rows hold several documents, and spec §3.1.2 forbids cross-document attention,
  so every document has its own 16 relays: `G: [N_doc,16,4,512]`, initialized from the learned `[16,4,512]`
  parameter, with a position → document index `doc_index: Int [B,T]` (from `BatchLayout`). Relay projections
  give `Q_G,K_G,V_G: [N_doc,8,16,64]`; source projections give `Q_H,K_H,V_H: [B,8,T,64]` (RoPE on source
  positions only; relays get no rotary phase, convention recorded in the attention reference note).
- **Source queries: kernel extension.** The §2.2 kernel takes `K_G, V_G` and `doc_index` as extra inputs. After
  its window tiles, each query row visits the 16 relay keys of its own document as one more key tile, inside the
  same online softmax (one max, one sum, one `LSE` per query). The relay tile reuses the key/value tile buffers
  (16 ≤ `Bk` rows), so the §2.2 shared-memory budget is unchanged. Padded queries still write 0. Stage 1 calls the
  kernel without relays (unchanged path).
- **Backward.** The query-owned pass adds the relay tile to `dQ` (scores recomputed from `Q`, `K_G`, `LSE`); the
  key-owned pass for source keys is unchanged. For the relays the pass also writes the per-query relay
  probabilities `P_G` and score gradients `dS_G`, `[B,8,T,16]` each (8 MiB each at `B=4, T=4096`). `dK_G` and
  `dV_G` are then sums over the source queries of each document, done with Burn matmuls against a per-row
  document one-hot `[B,D_row,T]` (`D_row` = most documents in a row): no atomics, linear in `T`. Gradients that
  the relay queries send to `K_H, V_H` come from Burn autodiff of the relay-query attention below and are added
  by autodiff.
- **Relay queries: Burn attention.** Relay query `a` of document `d` attends to every valid source position of
  `d` and to the 16 relays of `d`: `attention(Q_G, cat(K_H rows, K_G), cat(V_H rows, V_G), mask)` with a document
  mask that opens exactly `d`'s valid positions in its row plus `d`'s relays. Under autodiff this stores
  `[·,8,16,T+16]` scores per document, linear in `T`; no `[T,T]` tensor exists.
- **Synchronous update.** `Y_H` (kernel) and `Y_G` (Burn attention) are both computed from the same pre-stage
  projections, then written through oHC; neither sees the other's output in the same stage.
- **Oracle.** A dense masked `f64` reference over the `T+16` positions per document (one softmax per query) for
  short sequences, forward and backward with padding and packed rows; the production path is compared against it
  before any tuning (spec §3.1.3).
- **Gate G7** (reference note `docs/references/relay_attention.md`): masked local/global semantics and separate
  projections from [22–24], the relay position-encoding convention, and the oHC controller choice for relays.

## 3. Decisions the user must make and proposed deviations

| ID | Topic | Why it is open | Default until answered |
|---|---|---|---|
| D1 / EXP-001 | **Training precision.** Spec §0, §8.3 and §13 require BF16 activations with FP32 sensitive ops; the local Intel Arc cannot execute BF16 in Burn. | **Decided (user, 15 Oct 2026): CUDA on the DGX Spark GB10, BF16 mixed precision for components passing the independent f64 gates, FP32 for any failing component.** Vulkan remains the default local backend, with FP32 available everywhere. | `train.precision = bf16_mixed | fp32`; explicit casts, FP32 norms/softmax/LSE/GDN-2 state/decay/losses/master weights. Kernel, component, Xid and timing evidence is recorded in [`docs/references/precision.md`](docs/references/precision.md). |
| D2 | Training / evaluation data | MultiTACRED (spec ref [13]) is LDC licensed; no dataset is in this repo. | Synthetic tasks (M5, M14) until data is provided. |
| D3 | Tokenizer training corpus | Spec §1.1 requires script-stratified multilingual text. | Tokenizer code + tests land with a small fixture model; the 131072-piece production model waits for the corpus. |
| D4 | Pretrained multilingual teacher (§8.2) | Optional distillation source; choice and licence are the user's. | Train from scratch. |
| D5 | Documents longer than `max_tokens: 4096` (§13 `document_chunking: overlap_with_span_reconciliation`, `sparse_global_attention.keys: all_valid_source_tokens_T`) | The spec names the policy but not window overlap, window boundary behavior, or how global reads see a chunked document. Merging two masked-pointer slots that resolve to the same relation is also unspecified. | Overlapping encoder windows of ≤4096 tokens, overlap 512 tokens. **Window boundaries:** each window is encoded as its own document — attention limits `doc_lo/doc_hi` stop at the window edges, each window has its own 16 relays initialized from the learned relay parameter (no relay state crosses a window edge), GDN-2 state resets at the window edges (forward scan at the start, reverse scan at the end), wavelet edges use the G4 boundary rule, Lngram prefix positions follow G5. **Ownership:** a token position is owned by the window in which its distance to the nearest *artificial* window edge (original document edges do not count) is largest; ties go to the earlier window. An owned position near a seam therefore has ≥256 tokens of window context on the seam side, more than the 128-token attention radius; this does not make the chunked encoder equal to an unchunked one (wavelet support reaches ~286 positions, GDN-2 state and the relays span the whole window). Document-level `H_early`/`H_final` are assembled from owners. Span proposal, entities, candidates, both global reads and diffusion run once on the assembled document, so global reads cover every valid position of the complete document and window overlap cannot duplicate a span or relation. Pointer slots resolving to the same relation are kept as separate output entries with their slot ids until the user decides on merging. |
| D6 | Success gates (§10 "to define before experiments") | Absolute F1 gain, confidence-interval method, cost ceiling, tail-language and contradiction thresholds are the user's choice. | No quality/cost comparison experiment (M14 ablations, A0–A18) starts until D6 is recorded in `docs/eval/gates.md`. Before that only correctness tests and runs labeled exploratory (M0b, M8 cost, synthetic sanity training) are allowed; exploratory runs are never reused as ablation results. |

```yaml
deviation_id: EXP-001
baseline_component: training precision (spec §0 dtype, §8.3, §13 train.precision)
original_reference: bf16_plus_fp32_sensitive_ops
exact_proposed_change: per-component BF16 mixed precision on Spark CUDA; FP32 for failed BF16 gates and for sensitive operations; default Vulkan remains available without CUDA
reason_published_algorithm_cannot_be_used: local Intel Arc lacks BF16; Spark Vulkan training previously produced NVIDIA Xid 109, so production Spark execution uses CUDA
shape_and_parameter_delta: none
correctness_tests: independent original f64 references; FP32 rule in section 8.1, BF16 rule and error statistics in docs/references/precision.md
controlled_quality_and_cost_ablation: same-device FP32 and BF16 mixed encoder forward/backward timing at B=4 T=2048, with compilation/autotuning separated from warm time
decision: user, 15 Oct 2026 — BF16 components only when their f64 gate passes; otherwise FP32 for those components
status: USER_SELECTED_COMPONENT_GATED_PRECISION
bf16_gate: rtol=1e-2; atol=1e-2*max(reference_RMS,declared_scale); original unquantized f64 oracle
spark_capabilities: BF16 supported; warp=32; shared_memory_per_block=101376 bytes; SMs=48
fp32_component_fallbacks: oHC controller/readout/writes; wavelet; GDN-2; sparse-global reads; pure-local attention kernel storage only (dense projections remain mixed)
passing_bf16_components: embedding; SwiGLU; Lngram (both surrogate gradients); source-relay kernels; relation dense projections and mention pooling; denoiser forward
observed_xid_counts: every executed gate 21 -> 21 (zero new Xids)
encoder_step_b4_t2048_fp32_seconds: 13.029763
encoder_step_b4_t2048_validated_bf16_mixed_seconds: 23.706729
encoder_timing_result: validated mixed policy is 1.82x slower in one synchronized warm forward+backward comparison; no optimizer/data loading
cuda_acceptance: matmul/reduce/attention/relay/split/GDN/encoder-gradients/packing/root-smoke PASS; root smoke baseline loss 1.6808->0.9110 and denoiser 8.6369->4.6743; all Xid 21->21
```

## 4. Reference gates (spec §0.2 and §15.1: read the source before coding the component)

Each gate produces a short note in `docs/references/<component>.md` with arXiv version, repository URL and
**commit SHA**, the exact equations used, and any discrepancy found, and adds its entry to the implementation
manifest (M5). If the reference is unavailable or contradicts the spec, that component stops and the
discrepancy is reported (spec §0.2); no substitute is invented.

| Gate | Read | Must decide from the source, not from this plan |
|---|---|---|
| G1 | Burn 0.22 sources | Custom-op pattern of §1 executed end to end on Vulkan with `fusion` on (M0); `unfold`/blocked-gather availability for the blocked attention oracle. |
| G2 | SentencePiece docs + Rust binding [1,2,15,16] | Which Rust binding exposes offsets and byte-fallback pieces; whether `spm_train` with the §1.1 flags is available locally; the zero-width intermediate-byte-piece offset convention. |
| G3 | oHC §3.6, §5, quaternion appendix [3,20] | Quaternion-pair parameterization of `Q`, how gates produce the quaternions, initialization of `Q≈I`, `γ_l` and the four-stream offsets/scales. |
| G4 | WNet §4.1–4.2, Eqs. (6–7) [5,17] | Exact undecimated decomposition (which filters per level, dilation schedule, how the 5 bands are formed), therefore what "reconstruction" the §11.6 test checks; **whether the wavelet filters are fixed constants or trainable parameters** (if the reference does not settle it, record the discrepancy and ask the user); gate initialization; boundary handling when a level's filter support exceeds the document length (`PadMode::Reflect` panics if padding ≥ length). |
| G5 | Lngram §2.2–2.5, App. A, official repo [6,7,18] | Counterfactual surrogate gradient definition; context-aware readout; how positions before the first full n-gram and across document boundaries are handled (prefix padding). |
| G6 | GDN-2 §3.1 Eqs. (8–12), official repo [8,19] | Exact gate parameterizations (decay, erase, write), q/k normalization and short convolutions, and the official chunked algorithm; whether value columns of the state evolve independently (as the §3.4 compact form suggests), which decides if the scan may split the value axis across workgroups. |
| G7 | Longformer [22], ETC [23], HF Longformer attention [24]; BigBird [25] for comparison only | Masked local/global attention semantics and separate local/global projections as the reference for spec §3.1.2; how [24] handles positions for global tokens, to fix our relay convention (no rotary phase on relays unless the reference says otherwise); whether relay positions use the stage's oHC controller parameters (spec §2.1.1 asks to record it). |

## 5. Repository layout (spec §11 module boundaries)

Single crate, `src/` module tree mirrors spec §11 so reviews can match code to spec sections:

```text
src/text/{normalization_offsets, tokenizer_sentencepiece, multilingual_embedding, document_windows}.rs
src/encoder/{ohc_streams, local_attention, wavelet_dyn, lngram_single_table, gdn2_bidirectional, swiglu, backbone_15}.rs
src/kernels/{windowed_attention, gdn2_scan}/{ops, cube, autodiff, reference_f64}.rs   # §1 pattern + CPU oracle
src/entities/{span_proposer, mention_pool}.rs
src/relations/{candidate_pairs, source_annotation_mask_overlay, source_span_pointer_heads, soft_state,
               global_cross_attention, graph_mixer, diffusion_scheduler, energy_guidance,
               factor_constraints, evidence_head}.rs
src/train/{losses, multilingual_sampling, loop, checkpoint_bundle}.rs
src/eval/metrics_language_slices.rs
src/bin/{gpu_probe, extract, train, param_count, bench}.rs
tests/   # §7 acceptance tests
references/manifest.json   # per-component reference versions and oracle hashes (M5)
vendor/cubecl-wgpu/        # cubecl-wgpu 0.11.0 + storage buffer-byte counter (§8.2), via [patch.crates-io]
```

Configuration: one `#[derive(Config)]` tree mirroring spec §13 YAML; checkpoint contents are defined in M5.

## 6. Milestones

Order follows spec §11 and §15.1. Each milestone ends with all its listed tests running and passing on the Vulkan
device; an ignored or skipped required test counts as not passed. Test names refer to §7; comparison and
measurement rules are §8.1–8.2.

### M0 — Platform and custom-op spike (gate G1)
- Done: `gpu_probe` runs forward + backward on the Arc GPU; dtype support recorded.
- Toy CubeCL op with the attention signature shape (two float inputs, one `Int` input, tuple output; e.g. a
  per-row scaled add plus a per-row reduction) built with the full §1 pattern: `#[backend_extension(Cube,
  Autodiff, Fusion)]`, `#[fusion(meta = …)]` per method, `impl … for CubeBackend`, handwritten `Autodiff<B, C>`
  with a backward method, `Tensor` wrapper. Run it between ordinary tensor ops so fusion is active.
- Accept: `custom_op_spike` — forward and gradients match the `f64` oracle under §8.1; the oracle's own
  gradients pass the finite-difference check; the shader/autotune cache is reused between runs; the allocation
  log records the op's buffers. Memory instruments (§8.2): the storage counter rises by exactly `buffer.size()`
  for a known allocation and returns to its baseline after dealloc; allocate → drop a nonempty storage →
  recreate a storage leaves no stale bytes; `reset_peak()` works; the counter's and the fdinfo sampler's deltas
  for a large known allocation are reconciled, with the difference explained by Vulkan size rounding and the
  documented exclusions (equality is not expected).

### M0b — Kernel feasibility gate (before M3)
Measures the two custom kernels at the spec's training shape. It does **not** measure the 15-stage model; the
model-cost gate is M8.
- Windowed local-attention kernel spike (§2.2, forward + backward) at `B∈{1,4}`, `T∈{512,1024,2048,4096}`, tile
  sizes within the §2.2 budget, compared with the blocked tensor-op version and the dense masked oracle at
  `T=1024`.
- GDN-2 scan kernel (forward + backward, Eqs. (8–12) as confirmed by G6, which completes before this item),
  checked against a CPU `f64` reference. Measured variants, all at `T=2048`, `B∈{1,4}`:
  - geometry: one workgroup per (batch, head, direction) — 4 workgroups per direction at `B=1`, 16 at `B=4`;
    both directions in one launch vs two launches; if G6 confirms independent value columns, value-axis splits
    into 2, 4, 8 workgroups per head;
  - checkpoint interval `C∈{16,32,64}`: checkpoints cost `(T/C + 1)·8 heads·8 KiB` per document per stage
    (`C=32`: 4.06 MiB), against 128 MiB per document per stage (512 MiB at `B=4`) for saving every state;
  - replay: each `C`-step segment is recomputed from its checkpoint into global scratch (`C·8 KiB` per workgroup,
    256 KiB at `C=32`, which cannot sit in the 48 KiB shared memory); the reverse sweep keeps the state and its
    adjoint (8 KiB each) in shared memory.
- Record per variant: forward and backward time, required bytes (retained inputs, saved outputs, checkpoints,
  scratch), logical live-bytes peak, driver-resident sampled peak and storage buffer-byte peak, all per §8.2.
- Accept: `docs/benchmarks/m0b.md` holds only measured numbers (no whole-model extrapolation), including the
  saving of the windowed kernel over the blocked tensor-op version; `attention_kernel` and `gdn2` (the spike's
  subset: one direction, forward and backward vs the `f64` reference, reset and padding) pass at the spike's
  shapes. The user decides whether the kernels are fast enough to proceed. A slow serial GDN-2 scan is
  evidence about that implementation only, not about GDN-2 or the locked shape; the chunked parallel form
  (after G6) is the next option before any deviation is proposed. No expansion past M2 until the decision is
  recorded.

### M1 — Source and annotation semantics (spec §0.1, §6.1, §9; tests §11.1)
- Immutable source snapshot type (owned bytes + sha256), half-open byte spans, annotation overlay with
  observed/masked fields, output JSON (§9) built only from byte offsets.
- NFC with an alignment map that is a monotone list of segment pairs (raw byte range ↔ normalized byte range).
  Segments split before each character with canonical combining class 0 and `NFC_Quick_Check=Yes`; each segment
  is normalized on its own. Segment boundaries are the positions that exist in both coordinate systems:
  normalized→raw is exact there; a raw offset inside a segment maps outward (span start to segment start, span
  end to segment end) and the span is flagged as widened. Supplied entity spans keep their raw endpoints verbatim;
  outputs slice those raw endpoints. Logical-order offsets for RTL text.
- Accept: `source_overlay` (the `Alice founded Acme.` example with masked subject, predicate, object and evidence
  and exact substring reconstruction; and the provided-entity variant whose observed subject/object pointers are
  bitwise unchanged), `nfc_alignment` (piecewise normalization equals whole-text NFC on random valid UTF-8 incl.
  combining marks, ZWJ, emoji, Hangul jamo, Arabic/Hebrew; raw→normalized→raw is the identity at segment
  boundaries; composed/decomposed fixtures such as `e\u{301}`/`é` map to the same normalized segment; every
  output span slices the original bytes from its retained raw endpoints).

### M2 — Tokenizer (spec §1; gate G2; tests §11.2)
- Load SentencePiece `.model`, assert unigram + byte fallback + identity normalization + no whitespace collapse
  + no dummy prefix from the model proto; encode with token→raw-byte offsets through the M1 map.
- Training script with the exact §1.1 `spm_train` flags; vocab checksum stored in the config.
- Accept: `tokenizer_contract` — `decode(encode(NFC(text))) == NFC(text)` on the regression-language list of
  §1.1; zero unintended `<unk>`; per-script bytes/token and byte-fallback share reported.

### M3 — Embedding, oHC wrapper, SwiGLU and the schedule builder (spec §1.2, §2, §2.1, §3.5; gate G3)
- Factorized embedding `[V,256]→[256,512]` and the four-stream initialization (projected features with trainable
  per-stream scale/offset, near-identical but perturbed, per G3).
- Quaternion-pair `SO(4)` construction and the oHC read/write wrapper (§2.1).
- SwiGLU stage: `nn::SwiGlu(512→1024)` + `nn::Linear(1024→512)`.
- `Backbone15` builder from the schedule `[L,W,N,D,F]×3`. It returns an error naming any operator kind that is
  not implemented yet; it never builds with placeholders. The full-backbone contract is tested in M8, not here.
- Accept: `ohc`, `embedding_contract`, `swiglu`, `schedule_builder` (error on missing operator kinds).

### M4 — Local attention and wavelet (spec §3.1, §3.2; gate G4; tests §11.6)
- Local attention: the §2.2 kernel through the §1 pattern, plus RoPE, `W_O` and the `doc_lo/doc_hi` limits.
- Wavelet: per G4, including filter trainability; sigmoid gates `[B,T,5,8]` broadcast over 64 channels; value
  branch and output projection per §3.2.
- Accept: `attention_kernel`, `wavelet`, `local_copy` (synthetic local-copy task learns on the GPU); kernel source
  review (§8.2): key loops limited to the window tiles, every buffer allocated through the allocation log.

### M4b — Hybrid local + global-relay attention, stages 6 and 11 (spec v1.3 §2.1.1, §3.1.2, §3.1.3; gate G7)
- `dre-attention`: dense masked `f64` reference over `T+16` positions per document; the §2.2 kernel extended with
  the 16 relay keys of the query's document in the same online softmax, forward and backward (§2.3); relay
  queries through Burn `attention` with a document mask over all valid source tokens of the document + its
  relays; separate source and relay Q/K/V/O; stage 1 keeps the relay-free path.
- `dre-ohc`: relay stream initialization `[16,4,512]` (`learned_per_slot_four_stream`) broadcast to `[N_doc,16,4,512]`;
  oHC read/write of the relay bank at stages 6 and 11 with the G7 controller choice.
- `dre-encoder`: schedule `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]` (operator kind `local_global_relay_sparse`), relay bank
  threaded through the backbone, passed through unchanged at every non-`H` stage, never read out into
  `H_early`/`H_final`; synchronous source/relay update per stage.
- Accept: `relay_attention_reference`, `relay_mask_geometry`, `relay_single_softmax`, `relay_projection_contract`,
  `relay_source_validity`, `relay_no_dense_allocation` (§7); kernel source review (§8.2) extended to the relay tile.

### M5 — One-stream baseline and training infrastructure (spec §11 step 3, §8.1, §8.3)
The spec's one-stream baseline: factorized embedding → one residual stream of local-attention and SwiGLU layers
(count is a config value; the budget-matched A0 variant is fixed after the M8 parameter count) → mention pooling
(§5) with gold entity spans → directed pair features → single-pass relation head.
- Training loop: AdamW (lr `2e-4`, weight decay `0.05`), linear warmup + cosine, clipping 1.0, dropout config,
  `NO_RELATION` weighting that keeps hard negatives; temperature-balanced language/script sampling; bucketing by
  token length and candidate count; packing only with `doc_lo/doc_hi` limits and recurrent-state resets.
- Checkpoint bundle (§8.3): Burnpack weights, config, the exact tokenizer `.model` file and its checksum,
  normalization/alignment code version, ontology file and version, label order, relation-slot corruption
  schedule, seeds, ablation switches. Implementation manifest `references/manifest.json`: per component, spec
  section, reference note, arXiv version, repository URL + commit SHA, oracle source path + sha256.
- Accept: `mention_pool`, `sampling_bucketing`, `packing_equivalence`, `optimizer_config`, `checkpoint_roundtrip`,
  `manifest_contract`; trained one-stream baseline reaches a recorded synthetic-task F1 (D2 data later).

### M6 — Lngram (spec §3.3; gate G5; tests §11.5)
- Bit extraction, 4-bit route symbols, exact addresses `g^{(n)}` for n∈{2,3} as `Int` tensors, lookups into
  `[64·16², 8]` and `[64·16³, 8]` tables, prefix handling per G5, context-aware readout, optional 3-tap
  bidirectional smoothing.
- Gradient path exactly as defined by G5; plain STE only as a labeled comparison.
- Accept: `lngram`.

### M7 — Bidirectional GDN-2 (spec §3.4; gate G6; tests §11.7)
1. CPU `f64` scalar reference of Eqs. (8–12) per token, per head.
2. Tensor-op reference in Burn (step loop) for short sequences — slow, used only as a test oracle.
3. CubeCL forward and backward scan through the §1 pattern, with the geometry and checkpoint interval chosen in
   M0b; FP32 state and decay accumulation; padded positions leave the state unchanged; state resets per document.
4. Reverse direction = same op on the reversed valid prefix, outputs realigned; concatenate to `[B,T,512]`.
5. A chunked parallel form only after G6 confirms the official chunked algorithm and it matches step 3 under §8.1.
- Accept: `gdn2`; kernel source review (§8.2): no buffer with two full-length token axes, every buffer allocated
  through the allocation log.

### M8 — Full encoder, phase-1 baseline, model-cost gate (spec §2, §8.2 phase 1; tests §11.3–4)
- `Backbone15` with all six operator kinds (v1.3 adds `local_global_relay_sparse` at stages 6 and 11) and the relay
  sidecar; early bank tap after stage 5, final after stage 15; the M5 head and training loop on top.
- Parameter-count binary replaces the §12.1 planning envelope with an actual count; v1.3: rerun it with the two
  relay stages (relay Q/K/V/O, relay initialization, any relay-side oHC parameters) and record the total in
  `docs/benchmarks/m8.md` with the code version; `backbone_contract`'s §12.1 subtotal becomes `55,275,520`.
- v1.3 cost: integrated forward + backward time and memory of the encoder with the relay stages vs the v1.1
  encoder at the same shapes (exploratory; A15 is the controlled comparison).
- Model-cost gate (exploratory under D6): integrated forward + backward time, logical live-bytes peak,
  driver-resident sampled peak and storage buffer-byte peak (§8.2) at `B∈{1,4}`, `T∈{512,1024,2048}`, with a
  per-stage breakdown and the GDN-2 checkpoint setting recorded, in `docs/benchmarks/m8.md`. The user decides
  whether the training shape is acceptable; a change is a spec deviation (EXP format).
- Accept: `backbone_contract` (v1.3 schedule and relay sidecar), `config_contract` (v1.3 `backbone.local_attention`
  and `backbone.global_relay_attention` keys), `module_shapes`, `stream_diversity`, `ohc_gradient_norms`,
  `relay_two_hop`, `relay_persistence`, `relay_ohc`, `no_text_head` (encoder part), loss decreases on synthetic data.

### M9 — Banks, `SparseGlobalAttention1/2`, soft annotation diffusion in provided-entity mode (spec §4, §4.1, §5, §6, §8.1)
- Early/final K/V banks projected once, by `SparseGlobalAttention1` (stage 5) and `SparseGlobalAttention2`
  (stage 15); two independent cross-attention reads over all valid positions; graph
  interaction among slots sharing an entity, as attention over an explicit neighbor list (dense masked version
  only as a small-`M` oracle); the configured neighbor cap (16) is enabled only after a coverage measurement
  shows how many entity-sharing edges it drops; max degree is logged.
- Candidates: all ordered pairs of distinct provided entities; candidate-pair recall reported. Slots are processed
  in chunks of a configured size: per step, `S1` for every chunk, then one graph update over all slots, then
  `S2` and the heads for every chunk.
- Soft field embeddings (§6.3), step embedding, update rule (§6.5) with `η=0.5`, `K_diff=4`, progressive
  visibility; relation head `[B,M,R]` and evidence heads `[B,M,T]×2` with their loss.
- Training corruption touches only annotation fields; self-conditioning (§8.1): first prediction without gradient,
  corrupted/softened, then a trained refinement step; the self-conditioned fraction stays 0 until a configured
  convergence criterion is met and then increases on a schedule.
- v1.2 work items (`docs/spec_v1_2_changes.md`), done 14 Oct 2026, all in `dre-relations` unless stated:
  1. `GlobalRead` (`read_early`/`read_final`) and the bank projections of `SourceBanks` are replaced by two
     standalone modules `SparseGlobalAttention1` (stage-5 bank) and `SparseGlobalAttention2` (stage-15 bank),
     each owning its `W_Q,W_K,W_V,W_O`, a once-per-batch `project_bank`, and `source_bank_stage()` 5 / 15
     (`src/sparse_global_attention.rs`); the phase-1 baseline head reads through its own `SparseGlobalAttention2`
     instance; root `src/model.rs` asserts at compile time that the bank stages equal the encoder's
     `EARLY_BANK_STAGE`/`FINAL_BANK_STAGE`; `src/bin/param_count.rs` rows renamed. Bundles saved before the change
     no longer load (new record paths of the denoiser and the baseline head).
  2. `AnnotationDenoiser::run`/`step` return empty `[B,0,·]` outputs for `M=0` without calling either layer
     (`run` reports 0 steps); `SlotPlan::tensors` accepts `M=0`.
  3. Tests: `sparse_global_reference`, `distant_needle`, `sparse_global_isolation`, `sparse_global_budget` (own
     test binary), the `[B,8,M,T]` shape, §15.2 names/bank-stage and `M=0` checks in `denoiser_contract`, a
     zero-candidate row and byte-fallback offsets in `large_m`, and a denoiser `config_contract`.
- v1.3: the relays never enter the banks, keys, pointer or evidence candidates (`sparse_global_source_only`).
- Accept: `denoiser_contract`, `global_read_addressability`, `sparse_global_reference`, `distant_needle`,
  `sparse_global_isolation`, `sparse_global_budget`, `sparse_global_source_only`, `diffusion_state`,
  `source_immutability`, `corruption`, `self_conditioning`, `large_m`, `no_text_head` (full model), denoiser cost
  with supplied candidate lists of `M∈{8,32,64,256}` added to `docs/benchmarks/m8.md`.

### M10 — Span proposer and masked-pointer mode (spec §0.1 mode 2, §1.3, §5, §6.2, §8.1)
- Span proposal head on `H_final` (start, end, optional type; max span length a config value) with mention
  confidence propagated into pair features `φ` and into relation calibration; high-recall span bank
  `S_span [B,E,2]` in raw byte offsets.
- Pointer fields `P_subject, P_object: [B,M,E+1]` (`+1` = `NONE`) scored against span representations; pointer and
  span losses over unobserved fields only (§8.1); observed pointers frozen (`η=δ=0`, `ρ=1`).
- Both modes from one entry point with an explicit mode flag; the pointer mode never reports itself as the
  provided-entity baseline.
- Accept: `span_proposer`, `pointer_mode`, `mode_separation`.

### M11 — Long documents (spec §13 `max_tokens`, `document_chunking`; decision D5)
- Window planner over token offsets, per-window encoding, owner assembly of `H_early`/`H_final`, document-level
  span proposal, entities and denoising as in D5.
- Accept: `long_documents`.

### M12 — Inference CLI and output contract (spec §9)
- `extract` binary: raw UTF-8 and optional entity mentions in, §9 JSON out; mode flag from M10; every span
  verified to slice the original bytes before output; loads a checkpoint bundle.
- v1.2 work item (spec §4.1.2), done 14 Oct 2026: a source without any token returns
  `ExtractError::EmptySource` from root `src/extract.rs` before tokens, entities or the `DocumentLayout::packed`
  panic in `dre-core` are reached (test `empty_source_is_invalid_input` in `tests/source_immutability.rs`).
- v1.2 work item: the config's precision label states the accepted working baseline
  (`fp32 (EXP-001, accepted working baseline)`, root `src/config.rs`).
- Accept: `output_grounding`, `cli_end_to_end` (mixed-script inputs incl. a >4096-token document, both modes, and
  the empty-source error); `source_text_unchanged` computed, not asserted; `manifest_contract` covers every
  implemented component.

### M13 — Energy guidance and exact constraints (spec §7, §8.1; tests §11.10)
- Level 1 type masks and local exclusions first, then learned energy trained with the ranking loss
  (`softplus(m + E(R_gold) − E(R_neg))` on corrupted plausible graphs; rerank variant before per-step gradients),
  then exact solving on small components with an explicit fallback status in the output.
- Accept: `energy_rank_loss`, `constraints`.

### M14 — Evaluation, calibration and ablations (spec §10)
- Metrics by language/script on the true class prior, calibration (ECE/Brier), candidate-pair recall, contradiction
  rate; gold-span and predicted-span results reported separately.
- Synthetic suites usable without D2 data: local copy, distant needle, multi-sentence evidence, code-switching.
- Ablation switches A0–A18 as config flags; each run records wall-clock, driver-resident sampled peak (reported as
  the spec's peak device memory) with the storage buffer-byte peak alongside (§8.2), parameters, tokens/s. A9
  runs after M13, A13 after M10, A0 uses the M5 baseline. v1.3 adds A15 (`[local,local,local]` vs
  `[local,hybrid,hybrid]` at equal train tokens, seeds and controlled compute), A16 (8 vs 16 relays), A17 (one vs
  two hybrid stages), A18 (four-stream oHC vs eight-stream xHC); these and A4 also record distant-evidence recall
  and calibration, and run only after `relay_two_hop` and `relay_persistence` pass (spec §10).
  Comparison runs start only after D6 (success gates and the calibrated-output criterion) is recorded.
- Accept: `relay_budget_ablation` (§7).

### M15 — BF16 conformance path on the DGX Spark GB10 (decision D1, EXP-001)
- CUDA is selected by `--features cuda`; Vulkan remains the default build. The Spark aarch64 target uses
  lld to resolve backward references in bundled LLVM static archives.
- `dre_core::Precision` and `EncoderConfig::with_precision` make casts explicit. BF16 storage/matmuls keep
  FP32 norm/softmax/LSE accumulation, GDN-2 gates/state/checkpoints/adjoints, losses and optimizer masters.
- The BF16 comparison is against the original unquantized f64 reference. The tolerance, component decisions,
  error statistics and B=4 T=2048 synchronized encoder forward/backward timings are in
  [`docs/references/precision.md`](docs/references/precision.md).
- `scripts/cuda_gates.sh` serializes Spark tests, checks Xid counts around every group and applies a 600-second
  deadline with SIGKILL escalation. Existing shared inference services are never stopped.
- Accept: `bf16_tolerance` (§7).

## 7. Acceptance tests

Every test uses at least one non-default size (e.g. `V=4099`, `T=777`, `R=17`, `M=5`, `E=11`) besides the spec
values, so shape contracts cannot pass by accident.

| Test | Checks (spec) | Milestone |
|---|---|---|
| `custom_op_spike` | §1 custom-op pattern on Vulkan with fusion and autodiff | M0 |
| `source_overlay` | four-field `Alice founded Acme.` masking; provided pointers unchanged (§0.1, §15.1.1) | M1 |
| `nfc_alignment` | segment-pair map, widening flag, raw-endpoint slicing (§1.1) | M1 |
| `tokenizer_contract` | unigram / byte fallback / identity / whitespace / dummy prefix; round trip; no `<unk>` (§1.1, §15.2) | M2 |
| `embedding_contract` | `[V,256]`, `256→512`; four streams pairwise different, differences below the init perturbation, offsets/scales receive gradients (§1.2) | M3 |
| `ohc` | `QᵀQ≈I`, `det Q≈1` at init and for random gates (§2.1, §15.2) | M3 |
| `swiglu` | `W_g,W_v: 512×1024`, `W_o: 1024×512`, 1,572,864 weights per stage (§3.5) | M3 |
| `schedule_builder` | refuses missing operator kinds | M3 |
| `attention_kernel` | forward and `dQ,dK,dV` vs `f64` oracle (§8.1) at `T∈{1, 100, 256, 257, 777, 2048, 4096, 4097}`; query/key tile edges, document edges in packed rows, padded rows (gradients exactly 0); allocation log: no buffer with two full-length token axes (`[Bq,Bk]` tiles allowed), every buffer grows at most 2× from `T=2048` to `T=4096`; fusion observer around the kernel call only, at `T=777, B=2` (no other axis of size 777): no tensor with two 777-sized axes (§8.2) | M0b, M4 |
| `wavelet` | five `[B,T,512]` bands; G4 reconstruction identity; boundaries incl. `T` < filter support; finite gradients vs `f64` oracle; sigmoid gate activation and G4 initialization; measured receptive field vs §3.2 estimate (§3.2, §11.6, §15.2) | M4 |
| `local_copy` | synthetic local copy learned (§0.2 table) | M4 |
| `relay_attention_reference` | stages 6/11 hybrid attention (kernel + relay-query attention) vs the dense masked `f64` reference over `T+16` positions per document, forward and gradients to `Q_H,K_H,V_H,Q_G,K_G,V_G` (§8.1), at `T∈{1, 100, 257, 777}` with padding and packed rows (correction §6 preamble; spec §3.1.3) | M4b |
| `relay_mask_geometry` | from the reference weights: `source_i` has nonzero weight only on its ±128 window and the 16 relays of its document; `relay_a` only on its document's nonpadding source positions and relays; stage 1 has no relay inputs (spec §3.1.3 test 2) | M4b |
| `relay_single_softmax` | per source query, window and relay weights sum to 1 together (one normalization); differs from the average of two separate softmaxes on a fixture where they disagree (§3.1.3 test 3) | M4b |
| `relay_projection_contract` | per hybrid stage, source and relay Q/K/V/O are distinct parameters; stage 6 and stage 11 share none (§3.1.3 test 4) | M4b, M8 |
| `relay_source_validity` | perturbing padding or another packed document changes neither this document's source outputs nor its relay states; relays carry no offset or span id (§3.1.3 test 9) | M4b |
| `relay_no_dense_allocation` | allocation log + fusion observer at `T=777`: no tensor with two 777-sized axes in the hybrid stage, no per-query `TopK(T)`; buffers grow at most 2× from `T=2048` to `T=4096` (§3.1.3 test 8, §8.2) | M4b |
| `mention_pool` | multi-mention attention pooling; directed pairs differ under swap (§1.3, §5) | M5 |
| `sampling_bucketing` | empirical language/script frequencies match the temperature target; buckets by length and candidate count (§8.3) | M5 |
| `packing_equivalence` | packed rows give the same outputs as separate documents (§8.3) | M5, M8 |
| `optimizer_config` | AdamW/warmup/cosine/clip/decay values from config (§8.3) | M5 |
| `checkpoint_roundtrip` | save bundle, load in a fresh process: identical tokenizer ids and parameters, outputs on fixtures match under §8.1 (autotune may pick other kernels across processes); every §8.3 artifact present and loadable | M5, M9 |
| `manifest_contract` | every implemented component has a manifest entry; recorded oracle hashes match the files (§15.3) | M5, M12 |
| `lngram` | address round trip, no aliasing in the declared space, prefix positions and document boundaries per G5; table gradient nonzero only on indexed rows and summed for repeated indices (vs `f64` oracle); with AdamW at weight decay 0 and fresh state only indexed rows change after one step (with the default decay and momentum, other rows legitimately change); discretizer gradient equal under §8.1 to an independent `f64` implementation of the G5 surrogate (no finite differences through the discrete addressing); finite-difference checks only for the table/readout/projection paths with addresses held fixed; nonzero discretizer gradients on the G5 toy task; route entropy / key utilization / code entropy per script emitted (§3.3, §11.5) | M6 |
| `gdn2` | kernel vs `f64` reference forward and backward (§8.1); gate shapes `α,b: [B,T,4,32]`, `w: [B,T,4,64]` per direction; channel decay and separate erase/write present (§15.2); reset and padding; forward/reverse alignment; `T` up to 4096; BF16 tolerance in M15 (D1) (§3.4, §11.7) | M0b, M7 |
| `backbone_contract` | 15 stages, schedule `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]` (stage names `local`, `local_global_relay_sparse` at indices 0, 5, 10), 3 Lngram, 3 SwiGLU, 4 streams, relay sidecar `[N_doc,16,4,512]`, `d=512`, banks at stages 5 and 15 with `T` source positions only (§2, §2.1.1, §3.1.3 test 1, §15.2) | M8 |
| `config_contract` | every §0 baseline dimension and §13 YAML value in the default config, including `backbone.local_attention` (`pure_local_stages [1]`, `hybrid_local_global_stages [6,11]`, radius 128) and `backbone.global_relay_attention` (16 slots, 8×64 heads, stages [6,11]) | M8 |
| `relay_two_hop` | intermediate non-attention stages set to identity: a source change at `j` outside `i`'s window changes the relay state after stage 6 and `i`'s output after stage 11, and does not change `i` after stage 6 (§3.1.3 test 5) | M8 |
| `relay_persistence` | on a constructed task, gradients from a stage-11 loss reach the stage-6 relay state and the relay initialization (nonzero, finite); relay bank bitwise unchanged across stages 7–10 (§3.1.3 test 6) | M8 |
| `relay_ohc` | source and relay write-backs at stages 6 and 11 use the oHC update; `QᵀQ≈I`, `det Q≈1` for the mixing term on relay positions; finite gradients (§3.1.3 test 7) | M8 |
| `module_shapes` | every parameter shape follows its formula under a non-default config | M8 |
| `stream_diversity`, `ohc_gradient_norms` | streams stay pairwise distinct after training steps (metric reported per stage); gradient norms 1-stream vs 4-stream reported (§0.2 table, §11.4) | M8 |
| `no_text_head` | `V=4099`, a size no other axis of the test config has. (1) typed model outputs are only relation `[B,M,R]`, pointer `[B,M,E+1]`, evidence `[B,M,T]` with distinct axis types; (2) a fusion observer (§8.2) around forward + backward of the model (oracles excluded) sees `V`-sized axes only on the `[V,256]` table, its gradient and optimizer tensors, and no matmul with any `V`-sized operand (catches a tied-embedding output); custom ops are opaque to the observer, so their allocation logs must contain no `V`-sized buffer and their source review no vocabulary input; (3) no module other than the token table has a `V`-sized parameter (§6.6, §15.2) | M8, M9 |
| `denoiser_contract` | two standalone modules `SparseGlobalAttention1/2` with independent parameters and bank stages 5 / 15, `Q [B,8,M,64]`, `K,V [B,8,T,64]`, weights `[B,8,M,T]`, output `[B,M,512]`; banks bitwise identical across steps; zeroing either layer's `W_O` changes the logits; `M=0` gives empty outputs without calling either layer (§4.1.3 tests 1 and 4, §6.4, §15.2) | M9 |
| `global_read_addressability` | for every valid position `t` of a `T=777` document, a query built to match key `t` puts its largest weight on `t`; padded positions get zero weight (§11.8) | M9 |
| `sparse_global_reference` | each layer vs an `f64` scaled-dot-product reference incl. padding and packed documents; gradients to `W_Q`, `H_early`, `H_final` under §8.1 (FP32; BF16 in M15) (§4.1.3 test 2) | M9 |
| `distant_needle` | trigger placed early, in the middle and at the end of a `T=2048` source (and of a 1900-token source whose padding holds stronger decoys), far outside radius 128; with designed `W_Q,W_K,W_V,W_O`, each layer's matching slot query puts >0.999 of every head's weight on the trigger, its argmax pointer is the trigger index, and a position-coding value channel read back returns that index (§4.1.3 test 3) | M9 |
| `sparse_global_isolation` | perturbing `H_early` only changes the S1 read and perturbing `H_final` only the S2 read before later computation (§4.1.3 test 4) | M9 |
| `sparse_global_budget` | own test binary: over one episode, exactly `2·K_diff` read calls per chunk with query `[B,heads,C,Dh]`, keys/values over all `T`, mask/scores `[B,heads,C,T]`, query lengths summing to `M` per layer and step, total score work `2·K_diff·B·heads·M·T`; `M=0` calls no read; no tensor with two `T`-sized axes in the inference episode or a self-conditioned training step's forward + backward (fusion observer, `T=777`) (§4.1.3 test 6) | M9 |
| `sparse_global_source_only` | bank key/value length equals the source token count; encoder relays appear in no bank, key, pointer or evidence candidate (§4.1.3 test 7, correction §6 test 10) | M9 |
| `diffusion_state` | `Z` nonnegative and normalized; observed fields bitwise frozen; `ρ` nondecreasing and reaching 1 per schedule; a masked field can change its top label after `ρ>0`; exactly `K_diff` steps, never more than `max_refinement_steps`; batch equivalence with variable `M`; no gold labels reachable at inference (§6.5, §11.9) | M9 |
| `source_immutability` | source sha256 and `input_ids` unchanged after every step (§6.6, §15.2) | M1, M9 |
| `corruption` | training noise changes only annotation fields (§15.2) | M9 |
| `self_conditioning` | first pass contributes no gradient; fraction 0 before the convergence criterion, then follows the schedule (§8.1) | M9 |
| `large_m` | all-pairs enumeration with `n∈{9,15,33}` provided entities (`M=n(n−1)∈{72,210,1056}`): every ordered pair present exactly once. Supplied candidate lists of `M∈{65,200,1000}` for the tensor path. Both with chunk sizes `{1,7,64}`: chunked = unchunked under §8.1, including slots whose graph neighbors lie in other chunks; a row with zero candidates next to a nonzero row gives exactly zero outputs for that row; slots over byte-fallback-heavy text keep their offsets (§0, §4.1.3 test 5, §5, §6.2) | M9 |
| `span_proposer` | span bank in raw byte offsets; recall reported; confidence reaches `φ` (§1.3) | M10 |
| `pointer_mode` | pointer logits `[B,M,E+1]` with `NONE`; pointer loss only on unobserved fields; observed pointers never change; recovered text only by slicing the source (§0.1, §6.2, §8.1) | M10 |
| `mode_separation` | provided-entity and pointer modes produce separately labeled results (§6.2) | M10 |
| `long_documents` | `T∈{4096, 4097, 10000}`: each position owned exactly once, ties to the earlier window; window boundary rules of D5 (attention limits, per-window relays, GDN-2 resets, wavelet/Lngram edges); entities and evidence crossing window overlaps map to original byte offsets; no span or relation duplicated by window overlap; global reads cover all positions (D5) | M11 |
| `output_grounding` | offsets refer to the original UTF-8 source; no generated surface strings (§9, §15.2) | M1, M12 |
| `cli_end_to_end` | raw bytes to §9 JSON in both modes, mixed scripts, long input; an empty source returns the invalid-input error (§4.1.2, §11.11) | M12 |
| `energy_rank_loss` | ranking loss values vs hand-computed cases (§8.1) | M13 |
| `constraints` | hard rules always hold on declared tractable components; declared exceptions and uncertain-type cases are not excluded; dense components report the fallback status (§7.2, §11.10) | M13 |
| `relay_budget_ablation` | A15–A18 runs record wall-clock, parameter count, peak memory (§8.2), multilingual F1, distant-evidence recall and calibration at equal train tokens and seeds (correction §6 test 12, spec §10) | M14 |
| `bf16_tolerance` | every module and both custom kernels in BF16 (FP32 sensitive ops) vs the FP32 path and the `f64` oracles under a recorded BF16 tolerance; overflow checks on GDN-2 state and attention logits (D1, EXP-001) | M15 |

## 8. GPU-specific engineering notes

### 8.1 Numerical comparison rules
- Elementwise pass condition `|x − ref| ≤ atol + rtol·|ref|`, with `ref` the CPU `f64` oracle. FP32 defaults:
  `rtol = 1e-4`, `atol = 1e-5·max(rms(ref), s₀)`, where `s₀ > 0` is the test's declared scale for that quantity
  (default: its rms on the test's non-degenerate fixture), so `atol > 0` even when `ref` is all zero. A test may
  change the defaults only with a recorded reason based on the error of a plain FP32 tensor-op version of the same
  computation against the same `f64` oracle. Elements the design defines as exactly zero (padded rows, gradients
  of masked positions) must be exactly 0.
- Every comparison reports max absolute error; max relative error over elements with `|ref| > atol`, or "none:
  all `|ref| ≤ atol`" when no element qualifies; and the p50/p99 of `|x − ref| / (atol + rtol·|ref|)` (denominator
  always positive).
- **Differentiable paths.** The `f64` oracle's analytic gradient is checked by central differences in `f64` along
  ≥8 random unit directions `v`: pass if `|⟨∇f, v⟩ − d| ≤ 1e-7·max(‖∇f‖₂, g₀) + 1e-6·|d|` with
  `d = (f(x+hv) − f(x−hv)) / 2h`, `h = 1e-6·max(rms(x), 1)`. `g₀ > 0` is the test's declared derivative scale
  (default: `‖∇f‖₂` at the test's non-degenerate fixture, the same fixture that sets `s₀`), so a correct gradient
  at a stationary point (e.g. `f = x² + x³` at `x = 0`: `d ≈ 1e-12`) passes, and a near-zero directional
  derivative cannot fail on relative error alone. Inputs are drawn away from points where the function is not
  differentiable (e.g. clamp edges). GPU gradients are then compared with the oracle gradients under the
  elementwise rule.
- **Discrete paths** (Lngram bits and addresses, any hard threshold). Finite differences are not used through
  them: the true derivative there is zero or undefined, while the G5 surrogate is intentionally nonzero. The GPU
  surrogate gradient is compared under the elementwise rule with an independent `f64` implementation of the
  surrogate written from the G5 reference note (and with the official implementation's output on a fixture if
  G5 finds a runnable release). The surrogate is never altered to pass a finite-difference check.

### 8.2 Measuring time and memory
- **Time:** wall clock between `device.sync()` calls (`burn-tensor-0.22.0/src/device.rs:619`); 3 discarded warm
  passes, then 20 timed; median and p10/p90 reported; first pass reported separately.
- **Required bytes:** computed from shapes for every retained input, saved output and scratch buffer of an op;
  this is the number the linear-in-`T` criteria use.
- **Allocation log (custom ops).** Each custom op's `CubeBackend` code creates every buffer through one helper of
  ours that, under a test feature, records op, buffer name, axis names, shape and bytes. It is the only view of a
  custom op's internals: fusion sees a custom op as one node with its declared inputs and outputs
  (`burn-ir-0.22.0/src/operation.rs:31–45`, `burn-fusion-0.22.0/src/custom.rs:1–7`). Kernel source review
  (M4, M4b, M7) confirms that every allocation goes through the helper, that no buffer has two full-length token
  axes, and that no loop traverses keys beyond the radius-limited window of its queries plus, at stages 6 and 11,
  the 16 relay keys of the query's document (for documents of ≤129 tokens that window is the whole document,
  which is correct). `[Bq,Bk]` tiles are allowed; attention work per head is about `T·(Bq + 256 + Bk)·64`
  multiply-adds (plus `T·16·64` for the relay tile) and storage is linear in `T`.
- **Observed shapes.** A `burn::backend::fusion::observer::FusionObserver` installed with `FusionObservation::new`
  sees every operation registered with fusion, forward and backward, with its input/output shapes
  (`burn-fusion-0.22.0/src/observer.rs:42–56,95`; `OperationIr::nodes`, `burn-ir-0.22.0/src/operation.rs:2209`).
  Procedure: `sync`, install, run only the implementation under test (oracles run outside this window), `sync`,
  drop (`observer.rs:69–73`). Checks identify an axis by a size no other axis of the test configuration has
  (`T=777`, `V=4099`), never by sizes that can coincide (e.g. `T=1`). The observer is process-wide, so these
  tests run in their own test binary or with `--test-threads=1`.
- **Logical live-bytes peak** (a model on the registration timeline, separate from the device numbers). Walking
  the observed operations in registration order, each tensor is counted once by tensor id: tensors that exist
  before the observation window (parameters, optimizer state, inputs) are a constant computed from their shapes;
  an operation adds its outputs' bytes when registered and removes an input at its last use (`OperationIr::Drop`,
  `burn-ir-0.22.0/src/operation.rs:137`, or a `ReadWrite` use, `burn-ir-0.22.0/src/tensor.rs:19–26`). Custom ops
  additionally add only the **scratch** part of their required-bytes breakdown while they run (retained inputs and
  saved outputs are already counted as tensors), validated against the allocation log. `ReadWrite` only marks the
  tensor as consumable; in-place reuse is not assumed. Execution order, allocator padding and fusion that never
  materializes intermediates are not modeled.
- **Driver-resident sampled peak** (reported as the spec §10 "peak device memory"). The GPU is bound to i915
  (`/sys/class/drm/card1/device/driver` → `i915`, though `xe` is also loaded). A background thread reads, every
  1 ms during the measured passes, `/proc/self/fdinfo/<fd>` for every fd of this process that points to
  `/dev/dri/*`, keeps one entry per `drm-client-id` (Mesa opens its own render-node fd), and sums each of
  `drm-resident-*` and `drm-total-*` over memory regions (`system0`, `stolen-local0` on this machine). The run's
  peak is the maximum resident sample (total reported alongside). It covers every buffer object the driver
  attributes to this process's DRM clients (tensor buffers, wgpu staging, shader, descriptor and command-buffer
  memory) but can miss a spike shorter than the sampling
  interval; the interval and sample count are reported with the number.
- **Storage buffer-byte peak** (CubeCL storage-owned buffer bytes; reported alongside). No high-water counter
  exists in the installed sources: CubeCL's storage keeps only a current byte count (`WgpuStorage.allocated`,
  `cubecl-wgpu-0.11.0/src/compute/storage.rs:157,167`; `ComputeStorage::bytes_allocated`,
  `cubecl-runtime-0.11.0/src/storage/base.rs:105`), and wgpu's `InternalCounters.hal.buffer_memory` is a current
  value (`wgpu-types-30.0.1/src/counters.rs:9–75,127`). Added in M0: a vendored copy of `cubecl-wgpu` 0.11.0
  under `vendor/cubecl-wgpu` with its normalized manifest and version kept, selected with
  `[patch.crates-io] cubecl-wgpu = { path = "vendor/cubecl-wgpu" }` and the `Cargo.lock` source updated. Its
  `WgpuStorage::alloc` / `dealloc` (`storage.rs:144–170`) update a process-wide atomic current-bytes counter
  (`buffer.size()` on both sides) and its high-water mark; a new `Drop for WgpuStorage` (the type has none,
  `storage.rs:14–22`) subtracts the buffers still in its map, so each buffer is subtracted exactly once.
  API: `device_memory() -> (current, peak)` and `reset_peak()` (peak := current). Covered: buffers of the main
  pools, the readback staging pool and the uniform pool (`cubecl-wgpu-0.11.0/src/compute/mem_manager.rs:31,76,92`),
  including page padding. Excluded: wgpu upload staging created by `Queue::write_buffer` for uniform writes
  (`compute/stream.rs:701–710,785–802`), Vulkan `requirements.size` rounding (`backend/vulkan.rs:233,270–280`),
  HAL destruction deferred until queued work finishes (the counter subtracts when CubeCL drops its entry),
  timestamp query buffers (`compute/timings.rs:230,239`) and non-buffer allocations. Exact for what it covers.
  Measurement: warm passes, `sync`, `reset_peak()` and start the sampler, measured passes, `sync`, read both peaks.
- **Per-pool report (supplementary).** `Client::memory_report(MemoryScope::Device)`
  (`cubecl-runtime-0.11.0/src/client.rs:1497`; types re-exported through `burn::cubecl`,
  `cubecl-core-0.11.0/src/lib.rs:50–53`) lists per pool its kind, usage and `pages_peak`
  (`cubecl-runtime-0.11.0/src/memory_management/base.rs:101–153`). Reported as per-pool evidence only; per-pool
  maxima are not summed into a device peak. The client comes from `Runtime::client`
  (`cubecl-runtime-0.11.0/src/runtime.rs:19`) or a `CubeTensor`'s `client` field
  (`burn-cubecl-0.22.0/src/tensor/base.rs:22`).
- **Post-step snapshots.** The same fdinfo keys read once after `sync`; labeled as snapshots. Weights and
  optimizer state are read once before the first step and reported separately.
- Benchmarks keep CubeCL's persistent autotune cache enabled (`cubecl-runtime-0.11.0/src/tune/tune_cache.rs:165–195`)
  and record whether it was loaded.

### 8.3 Other notes
- **Shared memory with the CPU.** The GPU allocates from system RAM (~26 GiB available per `free -g` when
  measured). Training logs the post-step snapshot, the driver-resident sampled peak and the storage buffer-byte
  peak per step (`reset_peak()` and sampler restart at each step start, §8.2) and picks `B×T` buckets from M8
  measurements, not estimates.
- **First-pass cost.** The first-ever pass took 26 s and later first passes ~1.4 s, which points to shader
  compilation/caching (not yet profiled). Benchmarks report the first pass separately from warm medians.
- **Kernel launch count.** Per-token loops in tensor ops (GDN-2 reference) are test oracles only; the training
  path uses the M7 kernel. Local attention uses the M4 kernel, and stages 6 and 11 its relay extension (M4b);
  other operators get kernels only if M8 profiling shows a need.
- **Fusion.** Keep `fusion` on; every custom op provides its `Fusion` implementation (§1).
- **Dtype.** D1 selects component-gated BF16 mixed precision on Spark CUDA, retaining FP32 for sensitive
  arithmetic and failed component gates. `fp32` remains available on both backends. Explicit module-boundary
  casts and independent f64 gate evidence are documented in `docs/references/precision.md`.

## 9. Commands

```sh
cargo run --release --bin gpu_probe      # device, dtype support, attention fwd+bwd smoke test, matmul throughput
cargo run --release --bin bench          # M0b / M8 measurements per §8.2
cargo test --release                      # unit + acceptance tests on the Vulkan device
```
