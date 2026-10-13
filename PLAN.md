# Implementation plan — Multilingual Diffusion Relation Extractor in Burn on the local Intel Arc GPU

Source of truth: [`docs/SPEC.md`](docs/SPEC.md) (v1.1, agent-locked, 13 Oct 2026; byte-identical copy of
`multilingual_diffusion_relation_extractor_spec (1).md`, sha256 `5c4699b1…eb349e88`).
This plan says **how** to build that spec in Burn 0.22 on this machine. It does not change the architecture;
anything that would is listed in §3 as a decision or a proposed deviation (spec §15.3 format).

## 1. Target platform (measured on this machine, 2026-10-13)

| Item | Value | Source |
|---|---|---|
| GPU | Intel Arc Graphics (Meteor Lake, Xe-LPG), integrated | `vulkaninfo` |
| Driver / API | Mesa 26.2.4 ANV, Vulkan 1.4.354 | `vulkaninfo` |
| Memory | shared system RAM: 78 GiB total, ~26 GiB available at probe time; max single allocation 0xEA2F4E400 B (≈58.5 GiB) | `free -g`, `vulkaninfo` |
| Compute limits | subgroup 8–32 (size control on), 48 KiB shared memory per workgroup, 1024 invocations per workgroup | `vulkaninfo` |
| Float types in Burn | `f32` yes, `f16` yes, **`bf16` no** (`Device::supports_dtype`) | `cargo run --release --bin gpu_probe` |
| Cooperative-matrix / BF16 shader extensions | not exposed (`VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16` absent) | `vulkaninfo` |
| NVIDIA / CUDA | none (`nvidia-smi` fails, no NVIDIA PCI device) | `lspci` |
| Toolchain | rustc 1.99.0, cargo 1.99.0; Burn 0.22.0, CubeCL 0.11.0, wgpu 30.0.1 | `cargo` |

Probe results (`src/bin/gpu_probe.rs`, release build, `Device::vulkan(DeviceKind::IntegratedGpu(0)).autodiff()`):

| Workload | First pass (shader compile + autotune) | Steady state |
|---|---:|---:|
| Dense masked attention, 8×64 heads, T=1024, radius-128 mask, forward + backward | 26.4 s cold cache, 1.3–1.4 s warm cache | 83–102 ms |
| `[4096×512]·[512×1024]` f32 matmul incl. a sum + host readback per run | — | 20–25 ms (172–211 GFLOP/s) |

These numbers prove only that Burn selects the Arc GPU through Vulkan and that forward + backward passes produce
finite gradients there. They are not targets and say nothing about the model's speed: the probe uses a dense
`[T,T]` mask (quadratic in `T`), not the spec's blocked radius-128 operator, and no model component exists yet.

**Backend choice.** `burn = { version = "0.22", features = ["vulkan", "fusion", "autotune"] }` with
`Device::vulkan(DeviceKind::IntegratedGpu(0))` pins the wgpu backend to Vulkan/SPIR-V; `.autodiff()` on the device
enables gradients. Custom GPU kernels are written in CubeCL (`burn::cubecl`) and exposed as Burn operations
through `#[backend_extension(Autodiff, Wgpu)]` traits (pattern in `burn-0.22.0/tests/backend_extension_runtime.rs`).
CPU reference oracles for tests use plain Rust `f64` code (and optionally the `flex` backend) so GPU kernels are
compared against something that is not themselves.

## 2. What maps onto existing Burn pieces and what needs custom kernels

| Spec component (§) | Burn 0.22 building blocks | Custom CubeCL kernel? | Gate before coding |
|---|---|---|---|
| NFC + raw-byte offset map (§1.1) | none (pure Rust, `unicode-normalization`) | no | — |
| SentencePiece Unigram + byte fallback (§1.1) | none; tokenizer runs on CPU outside Burn | no | G2 |
| Factorized embedding 131072→256→512 (§1.2) | `nn::Embedding` + `nn::Linear` | no | — |
| oHC 4-stream SO(4) wrapper (§2.1) | `nn::RmsNorm`, `nn::Linear`, tensor `matmul`/`stack` on `[B,T,4,4]×[B,T,4,512]` | no | G3 |
| Local attention, radius 128 (§3.1) | `nn::RotaryEncoding` and Q/K/V/O projections via `nn::Linear`; the windowed attention itself | **yes**: windowed attention kernel, forward + backward, as one `#[backend_extension]` op with autodiff (reason below the table) | — |
| Dynamic undecimated wavelet (§3.2) | `burn::tensor::module::conv1d` with fixed (non-`Param`) depthwise filters and dilation, `Tensor::pad(PadMode::Reflect)`, `sigmoid` gates | no | G4 |
| Lngram, 3 modules (§3.3) | `nn::Linear` discretizer, integer address arithmetic on `Int` tensors, `nn::Embedding` tables `[16384,8]` and `[262144,8]` | no for lookup; surrogate gradient decided by G5 | G5 |
| Bidirectional GDN-2 (§3.4) | projections via `nn::Linear`; the recurrence itself | **yes**: forward scan + backward scan as one `#[backend_extension]` op with autodiff | G6 |
| SwiGLU ×3 (§3.5) | `nn::SwiGlu` (512→1024) + `nn::Linear` (1024→512) — confirm `SwiGlu` contains both gate and value projections | no | — |
| Early/final banks (§4) | 4× `nn::Linear` 512→512, computed once per document | no | — |
| Mention / entity pooling, pair features (§5) | `select`/`gather`, masked softmax over padded span and mention axes | no | — |
| Soft annotation diffusion (§6) | `nn::Embedding` for label/mask/step embeddings, `attention` for the two cross-reads (`Q_len=M`, `KV_len=T`), masked slot-graph attention, `softmax`, `clamp` | no | — |
| Energy / exact constraints (§7) | tensor ops (energy); CPU solver for small factor components | no | after Phase 3 |
| Training (§8) | `optim::AdamWConfig`, `lr_scheduler` (warmup + cosine), `grad_clipping` (norm 1.0), `nn::loss::CrossEntropyLoss`; own training loop (self-conditioning needs two passes per step) | no | G1 |
| Checkpoints (§8.3) | `burn::store` (burnpack / safetensors) + JSON manifest | no | — |

**Why local attention needs its own kernel.** In Burn 0.22 the window can only be expressed as a mask applied
after the scores are computed:
- With autodiff on (training), `attention` lowers to `attention_fallback`
  (`burn-autodiff-0.22.0/src/ops/module.rs:2031`). It builds the full `[B,H,T,T]` score matrix, masks it, takes
  the softmax, and keeps it for the backward pass. At T=2048 only 257 of every 2048 scores per query are inside
  the window, so about 87% of the compute and memory is spent on scores that are then masked away.
- Without autodiff (inference), the CubeCL flash kernels (`burn-cubecl-0.22.0/src/kernel/attention/base.rs`)
  avoid storing the full matrix but still visit every key tile and only read the mask per tile. Their sole
  structural option is `is_causal`; there is no sliding window.
- A blocked tensor-op version (128-query blocks against 384-key slices) cuts the waste to about 1.5× but still
  stores the block score tensors and masks their edges after computing them.

The kernel computes only the in-window scores: each query tile loops over the key tiles that intersect
`[t-128, t+128]`, with the softmax computed incrementally in FP32 (no stored score matrix). Document and padding
limits are index bounds, not a mask tensor. The backward pass recomputes the scores per tile from the saved
per-query log-sum-exp. The dense masked version and the blocked tensor-op version stay as test oracles. The
denoiser's two cross-attention reads (§6.4) are different: their query length is `M` (8–64), so Burn's
`attention` with a padding mask is enough there.

## 3. Decisions the user must make and proposed deviations

| ID | Topic | Why it is open | Default until answered |
|---|---|---|---|
| D1 / EXP-001 | **Training precision.** Spec §0 and §13 lock BF16 activations with FP32 sensitive ops. This GPU cannot execute BF16 in Burn (`supports_dtype(BF16) == false`). | Running the locked precision needs different hardware. Options: (a) FP32 everywhere on this GPU; (b) FP16 storage/matmul with FP32 master weights and sensitive ops — Burn has no autocast, so every cast is explicit and FP16 range must be tested; (c) BF16 only on other hardware. | Implementation and all correctness tests are dtype-generic and run in FP32 now; no training run is labeled spec-conformant until D1 is answered. Deviation record below. |
| D2 | Training / evaluation data | MultiTACRED (spec ref [13]) is LDC licensed; no dataset is in this repo. | Synthetic tasks (§5, M10) until data is provided. |
| D3 | Tokenizer training corpus | Spec §1.1 requires script-stratified multilingual text. | Tokenizer code + tests land with a small fixture model; the 131072-piece production model waits for the corpus. |
| D4 | Pretrained multilingual teacher (§8.2) | Optional distillation source; choice and licence are the user's. | Train from scratch. |

```yaml
deviation_id: EXP-001
baseline_component: training precision (spec §0 dtype, §8.3, §13 train.precision)
original_reference: bf16_plus_fp32_sensitive_ops
exact_proposed_change: FP32 everywhere on Intel Arc (Meteor Lake) via Burn/Vulkan; alternatively explicit FP16 storage with FP32 master weights and FP32 norm/GDN-2/softmax accumulations
reason_published_algorithm_cannot_be_used: device reports supports_dtype(BF16) == false; VK_KHR_shader_bfloat16 not exposed by Mesa ANV on this GPU
shape_and_parameter_delta: none
correctness_tests: identical tests at FP32; for FP16 variant, tolerance tests vs FP32 for every module and overflow checks on GDN-2 state and attention logits
controlled_quality_and_cost_ablation: FP32 vs FP16 on the same seeds and data; BF16 reference run on BF16-capable hardware if available
status: PROPOSED_NOT_IMPLEMENTED
```

## 4. Reference gates (spec §0.2 and §15.1: read the source before coding the component)

Each gate produces a short note in `docs/references/<component>.md` with arXiv version, repository URL and
**commit SHA**, the exact equations used, and any discrepancy found. If the reference is unavailable or
contradicts the spec, that component stops and the discrepancy is reported (spec §0.2); no substitute is invented.

| Gate | Read | Must decide from the source, not from this plan |
|---|---|---|
| G1 | Burn 0.22 sources | Exact `#[backend_extension]` + `Backward` pattern for a CubeCL op on `Wgpu` under `fusion`; `unfold`/blocked-gather availability; `SwiGlu` internals; scheduler composition API. Proven by the M0 kernel spike, not by reading alone. |
| G2 | SentencePiece docs + Rust binding [1,2,15,16] | Which Rust binding exposes offsets and byte-fallback pieces; whether `spm_train` with the §1.1 flags is available locally; the zero-width intermediate-byte-piece offset convention. |
| G3 | oHC §3.6, §5, quaternion appendix [3,20] | Quaternion-pair parameterization of `Q`, how gates produce the quaternions, initialization of `Q≈I` and `γ_l`. |
| G4 | WNet §4.1–4.2, Eqs. (6–7) [5,17] | Exact undecimated decomposition (which filters per level, dilation schedule, how the 5 bands are formed), therefore what "reconstruction" the §11.6 test checks; boundary handling when a level's filter support exceeds the document length (`PadMode::Reflect` panics if padding ≥ length). |
| G5 | Lngram §2.2–2.5, App. A, official repo [6,7,18] | Counterfactual surrogate gradient definition; context-aware readout; how positions before the first full n-gram and across document boundaries are handled. |
| G6 | GDN-2 §3.1 Eqs. (8–12), official repo [8,19] | Exact gate parameterizations (decay, erase, write), q/k normalization and short convolutions, and the official chunked algorithm if a parallel form is used later. |

## 5. Repository layout (spec §11 module boundaries)

Single crate, `src/` module tree mirrors spec §11 so reviews can match code to spec sections:

```text
src/text/{normalization_offsets, tokenizer_sentencepiece, multilingual_embedding}.rs
src/encoder/{ohc_streams, local_attention, wavelet_dyn, lngram_single_table, gdn2_bidirectional, swiglu, backbone_15}.rs
src/kernels/gdn2_scan/{forward, backward, reference_f64}.rs     # CubeCL + CPU oracle
src/entities/{span_proposer, mention_pool}.rs
src/relations/{candidate_pairs, source_annotation_mask_overlay, source_span_pointer_heads, soft_state,
               global_cross_attention, graph_mixer, diffusion_scheduler, energy_guidance,
               factor_constraints, evidence_head}.rs
src/train/{losses, multilingual_sampling, loop}.rs
src/eval/metrics_language_slices.rs
src/bin/{gpu_probe, extract, train, param_count}.rs
tests/   # spec §15.2 assertions as integration tests
```

Configuration: one `#[derive(Config)]` tree mirroring spec §13 YAML, saved next to every checkpoint with tokenizer
checksum, ontology version, label order, seeds and ablation switches (spec §8.3).

## 6. Milestones

Order follows spec §11 and §15.1. Each milestone ends with its acceptance tests passing on the Vulkan device.

### M0 — Platform and custom-op spike (gate G1)
- Done: `gpu_probe` runs forward + backward on the Arc GPU; dtype support recorded.
- Build a toy CubeCL kernel (e.g. elementwise scaled add) exposed through `#[backend_extension(Autodiff, Wgpu)]`
  with a hand-written backward; check gradients against finite differences on the Vulkan device with `fusion` on.
- Accept: toy op gradients match within 1e-4 relative (f32); compile/autotune cache reused between runs.

### M0b — GPU feasibility go/no-go at T=2048 (before M3)
The dense probe does not show whether the two dominant sequence operators run acceptably on this GPU. Before the
backbone is built, measure them at the spec's training shape:
- Windowed local-attention kernel spike (forward + backward) at `B∈{1,4}`, `T∈{512,1024,2048}`, compared with
  the blocked tensor-op version and the dense masked oracle at `T=1024`.
- A GDN-2 scan kernel (forward + backward, one direction) implementing Eqs. (8–12) exactly as confirmed by gate G6,
  which is completed before this item, checked against a CPU `f64` reference of the same equations.
- Record warm median step time (first pass reported separately) and peak memory for each shape and variant.
- Accept: numbers recorded in `docs/benchmarks/m0b.md`, including how much the windowed kernel saves over the
  blocked tensor-op version; the user decides whether the measured cost per 15-stage forward/backward is
  acceptable or the training shape must change (a spec deviation, EXP format). No expansion past M2 until this
  decision is recorded.

### M1 — Source and annotation semantics (spec §0.1, §6.1, §9; tests §11.1)
- Immutable source snapshot type (owned bytes + sha256), half-open byte spans, annotation overlay structs with
  observed/masked fields, output JSON (§9) built only from byte offsets.
- NFC normalization with a raw↔normalized byte map; logical-order offsets for RTL text.
- Accept: `Alice founded Acme.` example from §15.1.1 with masked predicate/evidence and exact substring
  reconstruction; property tests over random valid UTF-8 (combining marks, ZWJ, emoji, Arabic/Hebrew) that every
  span maps back to the identical raw bytes.

### M2 — Tokenizer (spec §1; gate G2; tests §11.2)
- Load SentencePiece `.model`, assert unigram + byte fallback + identity normalization + no whitespace collapse
  + no dummy prefix from the model proto; encode with token→raw-byte offsets through the M1 map.
- Training script with the exact §1.1 `spm_train` flags; vocab checksum stored in the config.
- Accept: `decode(encode(NFC(text))) == NFC(text)` on the regression-language list of §1.1; zero unintended
  `<unk>`; per-script bytes/token and byte-fallback share reported.

### M3 — 15-stage backbone wiring with oHC (spec §2, §2.1; gate G3; tests §11.3–4)
- `Backbone15` built from a schedule `[L,W,N,D,F]×3`; each operator behind the same oHC read/write wrapper;
  early bank tapped after stage 5, final after stage 15. Operators other than L and F start as the components of
  M4–M6 as they land; until then the backbone test covers wiring with L and F only and the schedule assertion is
  skipped with a visible reason, never satisfied by placeholder modules.
- Quaternion-pair `SO(4)` construction per G3.
- Accept: `QᵀQ≈I` and `det Q≈1` at init and for random gate inputs; stage count 15, schedule exact, 3 Lngram,
  3 SwiGLU, 4 streams, `d=512`; finite gradients for every stream; gradient-norm comparison 1-stream vs 4-stream.

### M4 — Local attention and wavelet (spec §3.1, §3.2; gate G4; tests §11.6)
- Local attention: the windowed kernel described in §2 plus RoPE and padding bounds. Tile sizes are tuned on this
  GPU (48 KiB shared memory, subgroups of 8–32).
- Wavelet: per G4. Fixed filters are constants, not parameters; sigmoid gates `[B,T,5,8]` broadcast over 64
  channels; value branch and output projection per §3.2.
- Accept: kernel forward and gradients match the dense masked oracle within 1e-5 (f32) on random inputs incl.
  padding, short documents (`T` < 257) and document edges; peak memory grows linearly in `T` from 512 to 2048;
  synthetic local-copy test;
  wavelet band shapes `[B,T,512]` ×5, the reconstruction identity chosen in G4, boundary behavior, measured
  receptive-field support vs the §3.2 estimate.

### M5 — Lngram (spec §3.3; gate G5; tests §11.5)
- Bit extraction, 4-bit route symbols, exact addresses `g^{(n)}` for n∈{2,3} as `Int` tensors, lookups into
  `[64·16², 8]` and `[64·16³, 8]` tables, context-aware readout, optional 3-tap bidirectional smoothing.
- Gradient path exactly as defined by G5; plain STE only as a labeled comparison.
- Accept: address round-trip and no aliasing within the declared space, optimizer touches exactly the indexed
  rows, nonzero discretizer gradients on a toy task reproduced from the reference, route entropy / key
  utilization metrics emitted.

### M6 — Bidirectional GDN-2 (spec §3.4; gate G6; tests §11.7)
1. CPU `f64` scalar reference of Eqs. (8–12) per token, per head.
2. Tensor-op reference in Burn (step loop) for short sequences — slow, used only as a test oracle.
3. CubeCL forward scan and backward scan as one `#[backend_extension]` op with autodiff. Starting design to
   validate in M0/M6: one workgroup per (batch, head, direction) holding the `32×64` state (8 KiB f32, inside the
   48 KiB shared-memory limit), FP32 state and decay accumulation, state checkpoints every fixed number of steps
   so the backward pass recomputes inside each segment. Padded positions leave the state unchanged; state resets
   per document.
4. Reverse direction = same op on the reversed valid prefix, outputs realigned; concatenate to `[B,T,512]`.
5. A chunked parallel form is a later optimization and only after G6 confirms the official chunked algorithm and
   it matches step 3 within tolerance.
- Accept: kernel vs CPU reference within 1e-5 (f32) forward and backward on random gates; reset and padding tests;
  forward/reverse alignment test; profile per stage at T∈{512,1024,2048}.

### M7 — Encoder complete + non-diffusion baseline (spec §8.2 phase 1; tests §11.3–4)
- Full `[L,W,N,D,F]×3` encoder, entity mention pooling (§5), pair features with direction, a single-pass
  relation head; training loop with AdamW, warmup+cosine, clipping 1.0, `NO_RELATION` weighting.
- Parameter-count binary replaces the §12.1 planning envelope with an actual count.
- Accept: all §15.2 backbone assertions as tests; loss decreases on synthetic data; per-stage time and memory
  table at T=2048.

### M8 — Banks, global cross-attention, soft annotation diffusion (spec §4, §6; tests §11.8–9)
- Early/final K/V banks projected once; two independent cross-attention reads over all valid positions; slot
  graph interaction with entity-sharing mask; soft field embeddings (§6.3), step embedding, update rule (§6.5) with
  `η=0.5`, `K_diff=4`; relation, pointer `[B,M,E+1]` and evidence `[B,M,T]×2` heads.
- Training corruption touches only annotation fields; self-conditioning pass (§8.1) behind a schedule.
- Accept: banks identical across steps; distant-needle evidence test recovers positions beyond radius 128;
  `Z` stays on the simplex; no gold leakage at inference; batch-equivalence with variable `M`; §6.6 invariants
  (source sha256 and `input_ids` unchanged, no `[B,T,V]` tensor exists).

### M9 — Inference CLI and output contract (spec §9)
- `extract` binary: raw UTF-8 in, §9 JSON out; every span verified to slice the original bytes before output.
- Accept: end-to-end runs on mixed-script inputs; `source_text_unchanged` computed, not asserted.

### M10 — Evaluation and ablations (spec §10)
- Metrics by language/script, calibration (ECE/Brier), candidate-pair recall, contradiction rate.
- Synthetic suites usable without D2 data: local copy, distant needle, multi-sentence evidence, code-switching.
- Ablation switches A0–A14 as config flags; each run records wall-clock, peak memory, parameters, tokens/s.

### M11 — Energy guidance and exact constraints (spec §7; tests §11.10)
- Level 1 type masks and local exclusions first, then learned energy (rerank variant before per-step
  gradients), then exact solving on small components with an explicit fallback status.

## 7. Spec §15.2 assertions → tests

| Assertion | Test location | Milestone |
|---|---|---|
| tokenizer unigram / byte fallback / identity | `tests/tokenizer_contract.rs` | M2 |
| source bytes and token ids unchanged | `tests/source_immutability.rs` (every diffusion step) | M1, M8 |
| no vocabulary generation head, `vocab_logits` absent | `tests/no_text_head.rs` (walks module tree for any output dim 131072) | M7, M8 |
| 15 stages, schedule `[L,W,N,D,F]×3`, 3 Lngram, 3 SwiGLU, 4 streams | `tests/backbone_contract.rs` | M3, M7 |
| quaternion matrices orthogonal | `tests/ohc.rs` | M3 |
| GDN-2 channel decay + separate erase/write | `tests/gdn2.rs` | M6 |
| wavelet undecimated + sigmoid gates | `tests/wavelet.rs` | M4 |
| two global reads | `tests/denoiser_contract.rs` | M8 |
| offsets refer to original UTF-8 source; no generated surface strings | `tests/output_grounding.rs` | M1, M9 |
| training noise touches only annotation fields | `tests/corruption.rs` | M8 |

## 8. GPU-specific engineering notes

- **Shared memory with the CPU.** The GPU allocates from system RAM; the probe saw ~26 GiB free. Training must
  log peak device memory per step (spec §10) and pick `B×T` buckets from measurements, not estimates.
- **First-pass cost.** The first-ever pass took 26 s and later first passes ~1.4 s, which points to shader
  compilation/caching (not yet profiled). Benchmarks report the first pass separately from warm medians.
- **Kernel launch count.** Per-token loops in tensor ops (GDN-2 reference) are test oracles only; the training
  path uses the M6 kernel. Local attention uses the M4 windowed kernel; the other operators get kernels only if
  M0b or later profiling shows a need.
- **Fusion.** Keep `fusion` on; M0 checks that custom ops coexist with it.
- **Dtype.** All modules are generic over the float dtype chosen in config so D1 is a config change plus tests,
  not a rewrite.

## 9. Commands

```sh
cargo run --release --bin gpu_probe      # device, dtype support, attention fwd+bwd, matmul throughput
cargo test --release                      # unit + contract tests on the Vulkan device
```
