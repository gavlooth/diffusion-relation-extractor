use super::*;
use burn::backend::autodiff::profile::registration_counts;

fn values<const D: usize>(x: Tensor<D>) -> Vec<f32> { x.to_data().try_to_vec_as::<f32>().unwrap() }
fn compare(name: &str, actual: &[f32], expected: &[f32]) {
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= 1e-6 + 1e-4 * e.abs(), "{name}[{i}]: {a} != {e}");
    }
}
fn equivalence(device: Device) {
    for (tokens, kernel) in [(1, 4), (3, 5), (19, 4)] {
        let documents = if tokens == 19 { vec![vec![1, 2, 13], vec![7], vec![]] } else { vec![vec![1], vec![], vec![]] };
        let layout = BatchLayout::new(dre_core::DocumentLayout::packed(documents, tokens), &device);
        let (starts, ends) = layout.host.limits_host();
        let channels = 7;
        let data: Vec<f32> = (0..3 * tokens * channels).map(|i| {
            if ends[i / channels] < starts[i / channels] { f32::NAN } else { ((i * 17 + 3) as f32 * 0.07).sin() }
        }).collect();
        let w: Vec<f32> = (0..kernel * channels).map(|i| ((i * 7 + 1) as f32 * 0.13).cos() * 0.3).collect();
        let upstream: Vec<f32> = (0..data.len()).map(|i| ((i * 11 + 7) as f32 * 0.09).sin()).collect();
        let run = |custom: bool| {
            let x = Tensor::from_data(TensorData::new(data.clone(), [3, tokens, channels]), &device).require_grad();
            let weights = Tensor::from_data(TensorData::new(w.clone(), [kernel, channels]), &device).require_grad();
            let out = if custom { causal_depthwise(x.clone(), weights.clone(), &layout, kernel) } else { causal_depthwise_reference(x.clone(), weights.clone(), &layout, kernel) };
            let output = values(out.clone());
            let grads = (out * Tensor::from_data(TensorData::new(upstream.clone(), [3, tokens, channels]), &device)).sum().backward();
            (output, values(x.grad(&grads).unwrap()), values(weights.grad(&grads).unwrap()))
        };
        let actual = run(true); let expected = run(false);
        // The forward has exactly the same FP32 multiply and lag-ordered add sequence.
        assert_eq!(actual.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        compare("input gradient", &actual.1, &expected.1);
        compare("filter gradient", &actual.2, &expected.2);
        let mut reference = vec![0.0f64; data.len()];
        let mut dx = vec![0.0f64; data.len()]; let mut dw = vec![0.0f64; w.len()];
        for b in 0..3 { for t in 0..tokens { for c in 0..channels { for lag in 0..kernel {
            let row = b * tokens + t; let target = row * channels + c;
            if ends[row] >= starts[row] && t >= lag && t as i32 - starts[row] >= lag as i32 {
                let source = (b * tokens + t - lag) * channels + c;
                reference[target] += f64::from(data[source]) * f64::from(w[lag * channels + c]);
                dx[source] += f64::from(upstream[target]) * f64::from(w[lag * channels + c]);
                dw[lag * channels + c] += f64::from(upstream[target]) * f64::from(data[source]);
            }
        }}}}
        for (name, a, e) in [("forward", &actual.0, &reference), ("input gradient", &actual.1, &dx), ("filter gradient", &actual.2, &dw)] {
            for (i, (&a, &e)) in a.iter().zip(e).enumerate() { assert!((f64::from(a) - e).abs() <= 1e-6 + 1e-4 * e.abs(), "f64 {name}[{i}]"); }
        }
    }
}
#[test]
fn short_conv_values_and_gradients_cpu() { equivalence(Device::ndarray().autodiff()); }
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn short_conv_values_and_gradients_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    equivalence(dre_core::gpu_device().autodiff());
}
#[test]
fn short_conv_registration_counts_cpu() {
    if std::env::var("DRE_TIME_PHASES").as_deref() != Ok("1") { return; }
    let device = Device::ndarray().autodiff();
    let layout = BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![43, 37, 51, 29, 61, 35, 40, 34]], 330), &device);
    let mut before = (0, 0); let mut after = (0, 0);
    // Five bidirectional GDN blocks: q, k, v short convolutions in each direction.
    for _ in 0..10 { for channels in [128, 128, 256] {
        let x = Tensor::ones([1, 330, channels], &device).require_grad();
        let w = Tensor::ones([4, channels], &device).require_grad();
        let start = registration_counts();
        let old = causal_depthwise_reference(x.clone(), w.clone(), &layout, 4);
        let end = registration_counts(); before.0 += end.0 - start.0; before.1 += end.1 - start.1;
        let start = registration_counts();
        let new = causal_depthwise(x, w, &layout, 4);
        let end = registration_counts(); after.0 += end.0 - start.0; after.1 += end.1 - start.1;
        assert_eq!(values(new), values(old));
    }}
    println!("A5 short convolutions registrations/insertions before={before:?} after={after:?}");
    assert_eq!(after, (30, 30)); assert!(before.0 > after.0);
}
