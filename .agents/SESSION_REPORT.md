# Session reports

## 2026-10-13 — Burn/Vulkan implementation plan and repository bootstrap

- **Objective:** turn the latest spec (`multilingual_diffusion_relation_extractor_spec (1).md`) into a Burn
  implementation plan targeting this machine's GPU; create a new repository.
- **Workspace:** `/home/heefoo/Documents/code/diffusion-relation-extractor` (new non-colocated jj repo; jj 0.46
  offers only the Git store backend, so "standalone" here means no `.git` in the working tree).
- **Changes:** `docs/SPEC.md` (byte-identical spec copy, sha256 `5c4699b1…eb349e88`), `PLAN.md`, `README.md`,
  `Cargo.toml` (burn 0.22 `vulkan`,`fusion`,`autotune`,`extension`,`cubecl`,`store`), `src/bin/gpu_probe.rs`,
  `.gitignore`.
- **Implementation coverage:** ~2% of the spec — platform probe only (M0 partially done); no model components.
- **Commands:** `vulkaninfo`, `nvidia-smi`, `lspci`, `free -g`, `cargo run --release --bin gpu_probe` (×3).
- **Key results:** GPU = Intel Arc Graphics (MTL), Mesa 26.2.4 ANV, Vulkan 1.4.354; no NVIDIA device.
  Burn `supports_dtype`: f32 yes, f16 yes, bf16 **no**. Masked attention 8×64 heads, T=1024, fwd+bwd: 26.4 s
  cold first run, ~1.4 s first pass with warm pipeline cache, 83–102 ms steady state. f32 matmul
  `[4096×512]·[512×1024]` incl. host readback: 20–25 ms (172–211 GFLOP/s).
- **Negative memory:** `AttentionModuleOptions` is at `burn::tensor::ops`, not `burn::tensor`. Burn 0.22 uses a
  dispatch API (`Tensor<D>` without backend param, `Device::vulkan(DeviceKind::…)`, `device.autodiff()`);
  pre-0.22 `Wgpu<f32,i32>`-style examples do not apply. The scout agent could not see the cargo registry
  (hidden path); read `~/.cargo/registry/src/index.crates.io-*/burn-*-0.22.0` directly.
- **Recommendation:** spec locks BF16 training; this GPU cannot run BF16 → deviation EXP-001 proposed
  (FP32 or explicit FP16 + FP32 master), awaiting user decision D1. Build everything dtype-generic in FP32.
- **Unresolved:** D1 precision, D2 dataset (MultiTACRED is LDC-licensed), D3 tokenizer corpus, D4 teacher model,
  D5 long-document window overlap/retrieval semantics, D6 success gates.
- **Next actions:** M0 custom CubeCL op + autodiff spike via `#[backend_extension(Cube, Autodiff, Fusion)]`
  (`impl … for CubeBackend`, handwritten `Autodiff<B, C>` backward; `Wgpu` is not a selector); M0b kernel
  feasibility gate (windowed attention + GDN-2 scan variants, fwd+bwd, measured per PLAN §8.2) —
  `gpu_probe` is a dense-mask smoke test only and says nothing about model speed; M1 source immutability /
  offset map; reference gates G2–G6 before each component.
- **Decision (user, same session):** local attention gets a custom windowed CubeCL kernel (forward + backward).
  Reason verified in sources: under autodiff Burn's `attention` is `attention_fallback`
  (`burn-autodiff-0.22.0/src/ops/module.rs:2031`), which builds and stores the full `[B,H,T,T]` scores and masks
  them afterwards; the inference flash kernels only support `is_causal`, no window. PLAN.md §2, M0b, M4 updated.
- **Plan revision (same session, after Astra review `PlanReview`, 17 findings):** corrected custom-op pattern and
  Burn features (`cargo check --release` passes); attention kernel window predicate, atomics-free backward and
  shared-memory budget; GDN-2 geometry/checkpoint/replay measurements in M0b (now a kernel feasibility gate; M8 is
  the model-cost gate); milestones re-ordered to M0–M14 (one-stream baseline M5, span proposer/pointer mode M10,
  long documents M11, constraints M13 before ablations M14); named acceptance tests per milestone (§7);
  atol+rtol comparison and time/memory measurement rules (§8.1–8.2); NFC segment semantics; probe wording fixed.
  Second review (`PlanReview2`, 5 major + 3 minor): f64 finite differences only on differentiable paths, Lngram
  surrogate checked against an independent f64 surrogate, zero-reference tolerance floor; fusion observer limited
  to fusion-visible ops, plus a custom-op allocation log and kernel source review; `large_m` uses `n(n−1)` counts;
  D6 gates required before comparison experiments; DRM fdinfo only as post-step snapshots; attention retains
  Q/K/V; separate forward/backward tile sizes ((64,32) backward = 56.5 KiB); D5 window boundaries and ownership
  tie-break; `gdn2` test name in M0b.
  Third review (`PlanReview3`, 1 major + 3 minor): no device-wide allocation high-water counter exists in
  cubecl 0.11 / wgpu 30 (only current byte counts), so the plan adds one in a vendored `cubecl-wgpu` 0.11.0
  (`WgpuStorage::alloc/dealloc`, `[patch.crates-io]`, built in M0); `Client::memory_report` is per-pool
  supplementary evidence only; directional gradient check gets a declared derivative-scale floor `g₀`; logical
  live-bytes metric defined on the registration timeline only; `[Bq,Bk]` tiles explicitly allowed.
  Fourth review (`PlanReview4`, 1 major + 2 minor): two named memory numbers — driver-resident sampled peak
  (1 ms sampler over this process's i915 DRM fdinfo, all DRM clients; reported as the spec's peak device memory;
  can miss sub-interval spikes) and storage buffer-byte peak (vendored `WgpuStorage` counter, exclusions stated:
  `Queue::write_buffer` upload staging, Vulkan size rounding, deferred HAL destruction, non-buffer memory) plus
  `Drop for WgpuStorage` accounting and an allocate→drop→recreate test; M0 reconciles counter vs DRM deltas
  instead of requiring equality; logical model adds only custom-op scratch, tensors counted once by id; kernel
  review forbids traversal beyond the radius-limited window (short documents are whole-window).
  Fifth review (`PlanReview5`): `VERDICT: CLEAN` — no blocker/major/minor left at plan level. The cycle-3 counter
  idea was superseded in cycle 4 (sampled driver peak = spec figure; storage counter supplementary). Plan is not
  implemented: only `gpu_probe` has run on the GPU (before the revisions); no model component, M0 kernel or
  vendored counter exists yet. Next: M0.
- **Dependencies/blockers:** none for M0–M1; tokenizer production model needs D3.

Signature: claude-opus-5-5 (omp)

## 2026-10-13/14 — Implementation: components, encoder, training and inference

- **Objective:** build all layers (oHC, windowed attention, wavelet, Lngram, GDN-2, SwiGLU), the 15-stage
  encoder, relation denoiser, training and inference, on Vulkan (local Intel Arc; DGX Spark GB10 via
  `scripts/remote.sh`).
- **Workspace:** crates `dre-core`, `dre-text`, `dre-ohc`, `dre-attention`, `dre-wavelet`, `dre-lngram`,
  `dre-gdn2`, `dre-relations`, `dre-encoder`, `dre-gpu-check`, root package (bins `train`, `extract`,
  `param_count`, `gpu_probe`); `vendor/cubecl-wgpu` (variable-subgroup plane-width fix, see `PATCHES.md`);
  reference notes in `docs/references/`; timings in `docs/benchmarks/m0b.md`, `train_smoke.md`.
- **Coverage:** ~65% of PLAN milestones: M0–M9 and M12 core done; M10 (span proposer/pointer mode), M11 (>4096
  tokens), M13 (energy/constraints), M14 (evaluation/ablations), production tokenizer (D3) not done.
- **Key results:** every component matches its f64 reference on GPU (forward and gradients); encoder
  packing equivalence passes on Intel and GB10; GB10 B=4,T=2048 fwd+bwd: attention 314 ms, GDN-2 one direction
  1.32 s; Intel: attention ~1.6 s, GDN-2 ~0.6 s. Phase-2 denoiser held-out F1 0.611 vs phase-1 head 0.824
  (short synthetic run, unexplained).
- **Bugs fixed:** CubeCL matmul on variable subgroup widths (vendored patch, ~17% slower matmul); attention
  kernel Int dtype for document limits and >65,535-workgroup launch; GDN-2 reverse output gate order; GDN-2
  causal-conv mask sentinel colliding with `doc_start=0` (packed rows); GDN-2 partial-chunk gradient reduction
  index (T % 32 != 0).
- **Negative memory:** the GDN-2 packed mismatch was our mask bug, not a backend bug (bisected via Flex CPU
  backend). On the Spark, training dies with NVIDIA `Xid 109 CTX SWITCH TIMEOUT` after GDN-2 backward → SwiGLU;
  not reproducible by graph structure (all-sync variant also hangs), checked indexing clean, dispatches
  <100 ms, persists on driver 580.178.04 — treated as an NVIDIA GB10 driver/firmware issue
  (`docs/references/gdn2.md`). Local Intel GPU use lags the user's desktop: only use it while the user is away.
- **Spark changes:** installed vulkan-tools; upgraded NVIDIA driver 580.173.02→580.178.04 and kernel
  6.17→7.0.0-1019 and rebooted (user approved); recreated the `--rm` containers `parallax-relay-itest-pg` and
  `parallax-relay-probe-qdrant` (data lost).
- **Final local reruns (Intel, packing on):** `train_smoke`, `checkpoint_round_trip`, `cli_end_to_end`,
  `source_immutability` pass; GDN-2 `gdn2_layer_*` pass on the Spark after cleanup. Phase-2 F1 gap was too few
  steps: 800 steps reach 0.807–0.830 vs phase-1 head 0.815. But more refinement steps hurt (K_diff 1: 0.830,
  4: 0.807, 8: 0.640): later steps add false positives — likely the training corruption leans toward gold so
  the denoiser trusts its own uncertain state [INFERENCE].
- **Next:** fix denoiser training (self-conditioned states from step 0, higher label-flip rate, more weight on
  the from-prior step) and compare K_diff; then M10, M11, M13, M14; decisions D1 (BF16; GB10 support
  unchecked), D2–D6 still open.

Signature: claude-opus-5-5 (omp)

## 2026-10-14 — Spec v1.2 + v1.3 merge, precision decision D1 (docs only)

- **Changes:** `docs/SPEC.md` is now v1.3 = v1.2 with all 15 edits of `docs/SPEC_v1_3_correction.md` §5 (stages 6
  and 11 hybrid local + 16 global relay attention; relay sidecar `[B,16,4,512]`; §3.1 split into 3.1.1–3.1.3;
  A15–A18; CI; §12 subtotal 55,275,520; §13 YAML merged; ref [25]); `docs/SPEC_v1_2.md` removed (sha256
  `a8d44633…b857`, in history); `docs/spec_v1_2_changes.md` (27 v1.2 changes: 8 docs, 6 implemented, 13 code/test);
  `PLAN.md` header v1.3, D1 decided (FP32 everywhere, EXP-001 `ACCEPTED_AS_WORKING_BASELINE`, BF16 later on GB10 as
  M15), §2.3 relay kernel design, gate G7, M4b, v1.2 work items in M9/M12, v1.3 tests in §7. No code or GPU runs.
- **Code needed besides the relay attention:** `dre-relations` standalone `SparseGlobalAttention1/2` modules
  owning Q/K/V/O (rename breaks old phase-2 bundles), `M=0` handling, and tests (f64 reference with gradients,
  `distant_needle` at `T=2048`, bank isolation, score budget/no two-`T`-axis tensor, zero-candidate row); root
  `src/extract.rs` explicit empty-source error.

Signature: claude-opus-5-5 (omp)

## 2026-10-14 — v1.3 relay attention implemented, Astra code review cycles, production data plan

- **Code:** stages 6/11 hybrid local + 16 per-document relays (CubeCL kernel; relay state `[docs,16,4,512]`
  passed through elsewhere); `SparseGlobalAttention1/2` named modules; encoder 59,370,551 parameters.
- **Astra code review:** cycle 1 NOT CLEAN (6: attention backward ignored gradient strides, relay grad
  layout, dispatch limits, clone-only relay test, self-conditioning gate, loose GDN tolerances) → cycle 2 NOT
  CLEAN (4: excess workgroups, duplicate GDN writes across plane units, attention dispatch overflow, empty
  baseline batch) → cycle 3 NOT CLEAN (forced-split test ordering) → cycle 4 **CLEAN**. Fix tests ran on the
  Spark, one process each; Xid count stable at 21.
- **Spark notes:** stale `encoder_gradients` processes from earlier sessions held a wedged context and
  blocked runs (killed). Unfiltered `attention_kernel` in one process still triggers Xid 109; per-size runs
  pass. Re-run unfiltered `attention_kernel` and `encoder_gradients_default_encoder` on the local Intel GPU
  when the user is away.
- **Data:** `docs/data_sources.md` — own 131,072 Unigram on FineWeb-2 + FineWeb + Wikipedia (no existing LLM
  tokenizer fits: Gemma is BPE, umT5 has 256k pieces + dummy prefix); XLM-R base teacher; SREDFM silver +
  REDFM, Re-DocRED, KLUE-RE, WebRED gold. Licence decisions pending (its §5.5).
- **Next:** user licence decisions; then tokenizer training, data pipeline, phase-0 pretraining.

Signature: claude-opus-5-5 (omp)

## 2026-10-14/15 — Production data, tokenizer, new features, CUDA, production training launched

- **Data:** 12.05M documents / 49.6M relations prepared on the Spark (`docs/relations_data.md`, manifests);
  LLM-checked (GPT-6 Luna agents) silver eval sets for 11 languages, 10,359 supported relations.
- **Tokenizer:** 131,072-piece Unigram in `models/tokenizer/`, all spec contract checks pass.
- **Features added before training (user requirement):** span proposer + masked-pointer mode (M10), energy
  guidance + Wikidata-mandatory exact constraints (M13), confidence-based refinement + adaptive stopping (A8,
  off by default until real-data evidence), calibration bound to weights and posterior policy.
- **Backend:** `cuda` feature for the Spark (Vulkan stays default); FP32 (BF16 failed gates and was slower);
  vendored fixes: cubecl-cuda allocator cap (70 GB / 30 GB reserve), cubek-matmul and burn-cubecl FP32
  precision, burn-cubecl-fusion fused-Select broadcast index bug (caused CUDA 700 / Xid 31 on real data).
- **Spark:** kernel rolled back 7.0.0-1019 → 6.17.0-1032 (known GB10 memory regression; CMA restored), 7.0
  meta-packages held; parallax-vision, parallax-whisper, classifier llama-server/shim and gliner disabled by
  user request. Earlier OOM reboot was caused by the dense graph step (fixed with CSR graph attention).
- **Astra review:** cycle 5 NOT CLEAN (validation ≠ extraction path, phase-1 best, pointer-loss
  normalization, calibration policy binding, evidence alternatives, self-conditioning schedule) → fixed →
  CLEAN at source level; all GPU regressions pass on the Spark.
- **Production run:** `dre-prod-training.service` started 2026-10-15 11:57 UTC; shape row 512, 128 docs,
  no accumulation; phase 1 42.76M tokens (5/6 SREDFM warm-start, 1/6 gold consolidation), phase 2 42.76M;
  estimated end 2026-10-17 11:56 UTC. First hour: loss 8.40 → 2.16, ~1,000 tokens/s, 0 restarts, CUDA pool
  peak 63.3 GB, min MemAvailable 56.7 GB. At step 250: loss 2.15, native-validation F1 0.10 (phase 1).
  Only `latest/` and `best/` kept; `best/` only from phase-2 extraction-path evaluation.
  Status: `ssh dgx-christos 'cd ~/code/diffusion-relation-extractor && python3 scripts/prod_service.py status'`;
  stop: `... prod_service.py stop`.
- **Risks:** CUDA pool peak (63.3 GB) is close to the 70 GB cap — an allocation refusal crashes the step and
  the service resumes from `latest/` (≤15 min lost). Adaptive refinement not yet validated on real data.
- **Not done:** long documents (M11), evaluation suite/ablations (M14), XLM-R phase-0 pretraining.

Signature: claude-opus-5-5 (omp)
