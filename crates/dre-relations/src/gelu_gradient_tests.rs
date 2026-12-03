//! The gradient of GELU against the exact derivative Φ(x) + x·φ(x) of the erf GELU, computed in f64.
use burn::prelude::*;
use burn::tensor::activation::gelu;
use std::f64::consts::{PI, SQRT_2};

/// The backward evaluates eleven rounded f32 operations on values of order one; one f32 unit each.
const TOLERANCE: f64 = 11.0 * f32::EPSILON as f64;

/// erf by its all-positive series erf x = 2/√π · e^{−x²} · Σ 2ⁿ x^{2n+1} / (1·3···(2n+1)),
/// summed until a term no longer changes the f64 sum; no cancellation for any x.
fn erf(x: f64) -> f64 {
    let (mut term, mut sum, mut n) = (x, x, 0.0);
    while term.abs() > f64::EPSILON * sum.abs() {
        n += 1.0;
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
    }
    2.0 / PI.sqrt() * (-x * x).exp() * sum
}

fn exact_slope(x: f64) -> f64 { 0.5 * (1.0 + erf(x / SQRT_2)) + x * (-0.5 * x * x).exp() / (2.0 * PI).sqrt() }

/// Largest absolute and relative error of d/dx sum(gelu(x)) over x = −6, −5.99, …, 6.
/// Relative error counts points whose slope is at least √ε of f32: below that, the f32
/// cancellation in 1 + erf(x/√2) shared with the forward dominates.
fn slope_errors(device: &Device) -> (f64, f64) {
    let points: Vec<f32> = (-600..=600).map(|step| step as f32 / 100.0).collect();
    let x = Tensor::<1>::from_data(TensorData::new(points.clone(), [points.len()]), device).require_grad();
    let gradients = gelu(x.clone()).sum().backward();
    let slopes = x.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    let floor = f64::from(f32::EPSILON).sqrt();
    points.iter().zip(&slopes).fold((0.0f64, 0.0f64), |(absolute, relative), (&x, &slope)| {
        let exact = exact_slope(f64::from(x));
        let error = (f64::from(slope) - exact).abs();
        assert!(slope.is_finite(), "slope at {x} is {slope}");
        (absolute.max(error), if exact.abs() >= floor { relative.max(error / exact.abs()) } else { relative })
    })
}

/// Measures every device first, so one failure still reports the others.
fn check(devices: &[(&str, Device)]) {
    let errors: Vec<f64> = devices.iter().map(|(name, device)| {
        let (absolute, relative) = slope_errors(device);
        println!("GELU slope on {name}: largest absolute error {absolute:.3e}, largest relative error {relative:.3e}");
        absolute
    }).collect();
    for ((name, _), absolute) in devices.iter().zip(errors) {
        assert!(absolute <= TOLERANCE, "{name}: GELU slope is off by {absolute:.3e} (tolerance {TOLERANCE:.3e})");
    }
}

#[test]
#[allow(deprecated)]
fn gelu_gradient_is_the_exact_derivative_cpu() {
    check(&[("ndarray", Device::ndarray().autodiff()), ("cube cpu", Device::cpu().autodiff())]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn gelu_gradient_is_the_exact_derivative_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    check(&[("cuda", dre_core::gpu_device().autodiff())]);
}
