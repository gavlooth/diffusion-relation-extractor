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
