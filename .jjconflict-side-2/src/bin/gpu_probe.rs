//! Checks that Burn runs forward and backward passes on this machine's Vulkan GPU and reports
//! which float types the device can use. Run with `cargo run --release --bin gpu_probe`.
//!
//! The workload mirrors the encoder's local attention shape from `docs/SPEC.md` §3.1
//! (8 heads × 64 dims, radius 128 each side) and one SwiGLU-sized matmul (§3.5).

use std::time::Instant;

use burn::backend::FloatDType;
use burn::prelude::*;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DeviceKind, Distribution, TensorData};

const HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const LOCAL_RADIUS: usize = 128;
const TOKENS: usize = 1024;
const MODEL_DIM: usize = 512;
const SWIGLU_DIM: usize = 1024;

fn main() {
    let device = Device::vulkan(DeviceKind::IntegratedGpu(0));

    for (name, dtype) in [
        ("f32", FloatDType::F32),
        ("f16", FloatDType::F16),
        ("bf16", FloatDType::BF16),
    ] {
        println!("dtype {name:>4} supported: {}", device.supports_dtype(dtype));
    }

    let device = device.autodiff();
    let random = |shape: [usize; 4]| {
        Tensor::<4>::random(shape, Distribution::Normal(0.0, 1.0), &device).require_grad()
    };
    let query = random([1, HEADS, TOKENS, HEAD_DIM]);
    let key = random([1, HEADS, TOKENS, HEAD_DIM]);
    let value = random([1, HEADS, TOKENS, HEAD_DIM]);

    // `true` hides a key: everything farther than LOCAL_RADIUS from the query position.
    let outside_window: Vec<bool> = (0..TOKENS * TOKENS)
        .map(|index| (index / TOKENS).abs_diff(index % TOKENS) > LOCAL_RADIUS)
        .collect();
    let mask = Tensor::<2, Bool>::from_data(TensorData::new(outside_window, [TOKENS, TOKENS]), &device)
        .reshape([1, 1, TOKENS, TOKENS])
        .expand([1, HEADS, TOKENS, TOKENS]);

    // The first pass includes SPIR-V compilation and autotuning; later passes show steady state.
    for pass in 1..=3 {
        let started = Instant::now();
        let output = attention(
            query.clone(),
            key.clone(),
            value.clone(),
            Some(mask.clone()),
            None,
            AttentionModuleOptions::default(),
        );
        let loss = output.powi_scalar(2).mean();
        let gradients = loss.backward();
        let query_gradient = query.grad(&gradients).expect("query gradient");
        let gradient_norm: f32 = query_gradient.powi_scalar(2).sum().sqrt().into_scalar();
        let loss_value: f32 = loss.into_scalar();
        println!(
            "local attention fwd+bwd T={TOKENS} pass {pass}: loss={loss_value:.5} |dL/dQ|={gradient_norm:.5} in {:?}",
            started.elapsed()
        );
        assert!(loss_value.is_finite() && gradient_norm.is_finite() && gradient_norm > 0.0);
    }

    let tokens = Tensor::<2>::random([4 * TOKENS, MODEL_DIM], Distribution::Normal(0.0, 1.0), &device);
    let weight = Tensor::<2>::random([MODEL_DIM, SWIGLU_DIM], Distribution::Normal(0.0, 0.02), &device);
    let _warmup: f32 = tokens.clone().matmul(weight.clone()).sum().into_scalar();
    let started = Instant::now();
    let runs = 20;
    for _ in 0..runs {
        let _: f32 = tokens.clone().matmul(weight.clone()).sum().into_scalar();
    }
    let seconds = started.elapsed().as_secs_f64() / runs as f64;
    let flops = 2.0 * (4 * TOKENS * MODEL_DIM * SWIGLU_DIM) as f64;
    println!(
        "matmul [{}x{MODEL_DIM}]x[{MODEL_DIM}x{SWIGLU_DIM}] f32: {:.2} ms, {:.1} GFLOP/s",
        4 * TOKENS,
        seconds * 1e3,
        flops / seconds / 1e9
    );
}
