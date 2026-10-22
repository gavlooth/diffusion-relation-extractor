//! `swiglu` (PLAN §7, spec §3.5): `W_g, W_v: 512×1024`, `W_o: 1024×512`, 1,572,864 weights per stage, no bias;
//! output and input gradient against an `f64` oracle at non-default sizes; padding exactly 0.

use burn::prelude::*;
use dre_core::gpu_device;

use super::{Rng, assert_close, host, layout, tensor};
use crate::SwiGluStageConfig;

#[test]
fn swiglu_spec_shapes_and_weight_count() {
    let device = Device::ndarray();
    let stage = SwiGluStageConfig::new().init(&device);
    assert_eq!(stage.gate_value.linear_inner.weight.val().dims(), [512, 1024], "W_g");
    assert_eq!(stage.gate_value.linear_outer.weight.val().dims(), [512, 1024], "W_v");
    assert_eq!(stage.output.weight.val().dims(), [1024, 512], "W_o");
    assert!(stage.gate_value.linear_inner.bias.is_none());
    assert!(stage.gate_value.linear_outer.bias.is_none());
    assert!(stage.output.bias.is_none());
    assert_eq!(stage.num_params(), 3 * 512 * 1024);
    assert_eq!(stage.num_params(), 1_572_864);
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `F(x) = W_o (SiLU(x W_g) ⊙ (x W_v))` for one position.
fn oracle(x: &[f64], wg: &[f64], wv: &[f64], wo: &[f64], d: usize, d_ff: usize) -> Vec<f64> {
    let hidden: Vec<f64> = (0..d_ff)
        .map(|h| {
            let g: f64 = (0..d).map(|i| x[i] * wg[i * d_ff + h]).sum();
            let v: f64 = (0..d).map(|i| x[i] * wv[i * d_ff + h]).sum();
            silu(g) * v
        })
        .collect();
    (0..d).map(|o| (0..d_ff).map(|h| hidden[h] * wo[h * d + o]).sum()).collect()
}

#[test]
fn swiglu_matches_f64_oracle() {
    swiglu_matches_f64_oracle_on(Device::ndarray().autodiff(), dre_core::Precision::Fp32);
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn swiglu_matches_f64_oracle_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let precision = if std::env::var_os("DRE_BF16_GATE").is_some() { dre_core::Precision::Bf16Mixed } else { dre_core::Precision::Fp32 };
    swiglu_matches_f64_oracle_on(gpu_device().autodiff(), precision);
}

fn swiglu_matches_f64_oracle_on(device: Device, precision: dre_core::Precision) {
    let (d, d_ff) = (24, 56);
    let stage = SwiGluStageConfig::new().with_precision(precision).with_d_model(d).with_d_ff(d_ff).init(&device);
    assert_eq!(stage.num_params(), 3 * d * d_ff);
    let (wg, wv, wo) = (
        host(stage.gate_value.linear_inner.weight.val()),
        host(stage.gate_value.linear_outer.weight.val()),
        host(stage.output.weight.val()),
    );

    let mut rng = Rng(11);
    let (batch, tokens) = (2, 4);
    let layout = layout(vec![vec![1, 2], vec![4]], tokens, &device);
    let valid = host(layout.valid.clone());
    let x_host = rng.normals(batch * tokens * d, 1.0);
    let loss_weights = rng.normals(batch * tokens * d, 1.0);
    let x = tensor(&x_host, [batch, tokens, d], &device).require_grad();
    let output = stage.forward(x.clone(), &layout);
    let loss = (output.clone() * tensor(&loss_weights, [batch, tokens, d], &device)).sum();
    let grads = loss.backward();

    let forward = |x: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for p in 0..batch * tokens {
            let position = oracle(&x[p * d..][..d], &wg, &wv, &wo, d, d_ff);
            out.extend(position.into_iter().map(|value| value * valid[p]));
        }
        out
    };
    let got = host(output);
    assert_close("SwiGLU output", &got, &forward(&x_host), 1.0);
    for p in (0..batch * tokens).filter(|&p| valid[p] == 0.0) {
        assert!(got[p * d..][..d].iter().all(|&v| v == 0.0), "padded output at {p} must be exactly 0");
    }

    // Input gradient: central differences of the f64 oracle (the oracle is smooth; PLAN §8.1 step h).
    let loss_of = |x: &[f64]| -> f64 { forward(x).iter().zip(&loss_weights).map(|(o, w)| o * w).sum() };
    let reference: Vec<f64> = (0..x_host.len())
        .map(|i| {
            let h = 1e-6 * x_host[i].abs().max(1.0);
            let (mut plus, mut minus) = (x_host.clone(), x_host.clone());
            plus[i] += h;
            minus[i] -= h;
            (loss_of(&plus) - loss_of(&minus)) / (2.0 * h)
        })
        .collect();
    let gradient = host(x.grad(&grads).expect("input gradient"));
    assert_close("∂L/∂x", &gradient, &reference, 1.0);
    for p in (0..batch * tokens).filter(|&p| valid[p] == 0.0) {
        assert!(gradient[p * d..][..d].iter().all(|&g| g == 0.0), "padded gradient at {p} must be exactly 0");
    }
}
