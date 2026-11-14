use super::*;
use burn::prelude::Device;
use burn::tensor::TensorData;

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn close(actual: f64, expected: f64) {
    assert!(actual.is_finite() && (actual - expected).abs() < 2e-5 * (1.0 + expected.abs()),
        "{actual} != {expected}");
}

fn evidence_case(query_values: [f32; 2], source_values: [f32; 2], device: &Device) {
    let query = Tensor::from_data(TensorData::new(query_values.repeat(4), [4, 1, 2]), device).require_grad();
    let source = Tensor::from_data(TensorData::new(source_values.to_vec(), [1, 1, 2]), device).require_grad();
    let weights = Tensor::from_data(TensorData::new(vec![1.0f32, -1.0].repeat(4), [4, 1, 2]), device).require_grad();
    let upstream = [0.25f32, -0.5, 1.5, 2.0];
    let result = integrate(query.clone(), source.clone(), weights.clone(), Tensor::zeros([1, 1, 2], device),
        Tensor::zeros([1, 1], device));
    // Independent f64 enumeration of the actual representable base scores.
    let a = std::array::from_fn::<_, 2, _>(|i| f64::from(query_values[i] + source_values[i]));
    let maximum = a[0].max(a[1]);
    let base: [f64; 2] = a.map(|v| (v - maximum).exp());
    let weighted = [base[0] * 1.0f64.exp(), base[1] * (-1.0f64).exp()];
    let z = base.iter().sum::<f64>();
    let zw = weighted.iter().sum::<f64>();
    let expected = zw.ln() - z.ln();
    for value in values(result.clone()) { close(value, expected); }
    if query_values == [1.0e8; 2] { close(expected, 1.0f64.cosh().ln()); }
    let gradients = (result * Tensor::from_data(TensorData::new(upstream.to_vec(), [4, 1, 1]), device)).sum().backward();
    let q = values(query.grad(&gradients).unwrap());
    let s = values(source.grad(&gradients).unwrap());
    let w = values(weights.grad(&gradients).unwrap());
    for byte in 0..2 {
        let p = base[byte] / z;
        let r = weighted[byte] / zw;
        for field in 0..4 {
            close(q[field * 2 + byte], f64::from(upstream[field]) * (r - p));
            close(w[field * 2 + byte], f64::from(upstream[field]) * r);
        }
        close(s[byte], upstream.into_iter().map(f64::from).sum::<f64>() * (r - p));
    }
}

#[test]
#[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
fn byte_evidence_common_offset_and_vjp_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    evidence_case([1.0e8; 2], [0.0; 2], &device);
    evidence_case([0.2, -0.7], [0.3, 0.4], &device);
    // Hard exclusion is exact, including an entirely excluded weighted row.
    let query = Tensor::zeros([4, 1, 2], &device).require_grad();
    let source = Tensor::zeros([1, 1, 2], &device).require_grad();
    let weights = Tensor::from_data(TensorData::new(
        vec![0.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
            0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY], [4, 1, 2]), &device).require_grad();
    let result = integrate(query.clone(), source, weights.clone(), Tensor::zeros([1, 1, 2], &device),
        Tensor::zeros([1, 1], &device));
    let host = values(result.clone());
    close(host[0], -2.0f64.ln());
    close(host[2], -2.0f64.ln());
    assert_eq!(host[1], f64::NEG_INFINITY);
    assert_eq!(host[3], f64::NEG_INFINITY);
    let gradients = result.mask_fill(Tensor::from_data(TensorData::new(
        vec![false, true, false, true], [4, 1, 1]), &device), 0.0).sum().backward();
    let q = values(query.grad(&gradients).unwrap());
    let w = values(weights.grad(&gradients).unwrap());
    for row in [1, 3] { for byte in 0..2 {
        assert_eq!(q[row * 2 + byte], 0.0);
        assert_eq!(w[row * 2 + byte], 0.0);
    }}
}
