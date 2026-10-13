# Session reports

## 2026-10-13 — Burn/Vulkan implementation plan and repository bootstrap

- **Objective:** turn the latest spec (`multilingual_diffusion_relation_extractor_spec (1).md`) into a Burn
  implementation plan targeting this machine's GPU; create a new repository.
- **Workspace:** `/home/heefoo/Documents/code/diffusion-relation-extractor` (new non-colocated jj repo; jj 0.46
  offers only the Git store backend, so "standalone" here means no `.git` in the working tree).
- **Changes:** `docs/SPEC.md` (byte-identical spec copy, sha256 `5c4699b1…eb349e88`), `PLAN.md`, `README.md`,
  `Cargo.toml` (burn 0.22 `vulkan`,`fusion`,`autotune`), `src/bin/gpu_probe.rs`, `.gitignore`.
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
- **Unresolved:** D1 precision, D2 dataset (MultiTACRED is LDC-licensed), D3 tokenizer corpus, D4 teacher model.
- **Next actions:** M0 custom CubeCL op + autodiff spike via `#[backend_extension(Autodiff, Wgpu)]`; M0b
  go/no-go benchmark at T=2048 (blocked local attention + GDN-2 scan, fwd+bwd, warm median + peak memory) —
  `gpu_probe` is a dense-mask smoke test only and says nothing about model speed; M1 source immutability /
  offset map; reference gates G2–G6 before each component.
- **Decision (user, same session):** local attention gets a custom windowed CubeCL kernel (forward + backward).
  Reason verified in sources: under autodiff Burn's `attention` is `attention_fallback`
  (`burn-autodiff-0.22.0/src/ops/module.rs:2031`), which builds and stores the full `[B,H,T,T]` scores and masks
  them afterwards; the inference flash kernels only support `is_causal`, no window. PLAN.md §2, M0b, M4 updated.
- **Dependencies/blockers:** none for M0–M1; tokenizer production model needs D3.

Signature: claude-opus-5-5 (omp)
