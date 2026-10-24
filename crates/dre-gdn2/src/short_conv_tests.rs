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

fn short_conv_production_case(device: &Device, documents: Vec<Vec<usize>>, case: &str) {
    let (batch, tokens, kernel) = (2, 512, 4);
    let layout = BatchLayout::new(dre_core::DocumentLayout::packed(documents, tokens), device);
    let (starts, ends) = layout.host.limits_host();
    for (field, channels) in [("q", HEADS * KEY_DIM), ("k", HEADS * KEY_DIM), ("v", HEADS * VALUE_DIM)] {
        let shape = [batch, tokens, channels];
        let count = batch * tokens * channels;
        let data: Vec<f32> = (0..count).map(|i| {
            if ends[i / channels] < starts[i / channels] { f32::NAN }
            else { 0.0625 + ((i * 17 + 3) % 127) as f32 / 128.0 }
        }).collect();
        let weights: Vec<f32> = (0..kernel * channels)
            .map(|i| ((i * 7 + field.as_bytes()[0] as usize) as f32 * 0.13).cos() * 0.3).collect();
        let upstream: Vec<f32> = (0..count)
            .map(|i| 0.125 + ((i * 11 + 7) % 97) as f32 / 128.0).collect();
        let run = || {
            device.seed(8705);
            let x = Tensor::from_data(TensorData::new(data.clone(), shape), device).require_grad();
            let w = Tensor::from_data(TensorData::new(weights.clone(), [kernel, channels]), device).require_grad();
            // Keep the ordinary encoder dispatch/fusion/autodiff path deferred through backward.
            let out = causal_depthwise(x.clone(), w.clone(), &layout, kernel);
            let output = out.clone();
            let grads = (out * Tensor::from_data(TensorData::new(upstream.clone(), shape), device)).sum().backward();
            (values(output), values(x.grad(&grads).unwrap()), values(w.grad(&grads).unwrap()))
        };
        let first = run();
        let second = run();
        for (name, a, b) in [("forward", &first.0, &second.0),
            ("input gradient", &first.1, &second.1), ("filter gradient", &first.2, &second.2)] {
            assert_eq!(a.len(), b.len());
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{case} {field} {name}[{i}] is nondeterministic");
            }
        }

        let mut output = vec![0.0f64; count];
        let mut dx = vec![0.0f64; count];
        let mut dw = vec![0.0f64; weights.len()];
        for b in 0..batch { for t in 0..tokens { for c in 0..channels { for lag in 0..kernel {
            let row = b * tokens + t;
            if ends[row] >= starts[row] && t >= lag && t as i32 - starts[row] >= lag as i32 {
                let target = row * channels + c;
                let source = (b * tokens + t - lag) * channels + c;
                output[target] += f64::from(data[source]) * f64::from(weights[lag * channels + c]);
                dx[source] += f64::from(upstream[target]) * f64::from(weights[lag * channels + c]);
                dw[lag * channels + c] += f64::from(upstream[target]) * f64::from(data[source]);
            }
        }}}}
        for (name, actual, expected) in [("forward", &first.0, &output),
            ("input gradient", &first.1, &dx), ("filter gradient", &first.2, &dw)] {
            // Unchanged short-convolution f64 tolerance from equivalence().
            for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                assert!((f64::from(a) - e).abs() <= 1e-6 + 1e-4 * e.abs(),
                    "{case} {field} f64 {name}[{i}]: {a} != {e}");
            }
        }
        for (row, (&start, &end)) in starts.iter().zip(&ends).enumerate() {
            if end < start {
                assert!(first.0[row * channels..(row + 1) * channels].iter().all(|&v| v == 0.0));
                assert!(first.1[row * channels..(row + 1) * channels].iter().all(|&v| v == 0.0));
            }
        }
        println!("{case} {field}: shape={shape:?} kernel={kernel}, bitwise repeats and f64 gradients passed");
    }
}

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn encoder_custom_kernels_production_short_conv_deterministic_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    type EncoderBackend = burn::backend::autodiff::Autodiff<
        burn::backend::fusion::Fusion<burn::backend::wgpu::CubeBackend>>;
    let _ = Tensor::<1>::zeros([1], &device).try_into_primitive::<EncoderBackend>()
        .expect("the encoder test must use fusion wrapped in autodiff, not the raw Cube backend");
    // Same physical shape and 6/2-document packing as batch 8705 microbatch 0;
    // lengths are synthetic, not the placement's document identifiers.
    short_conv_production_case(&device, vec![vec![97, 83, 71, 67, 59, 43], vec![193, 257]], "six-two");
    // Starts at 31, 65, 127, 257, 259 cross warp/tile boundaries; row 1 has a one-token document.
    short_conv_production_case(&device, vec![vec![31, 34, 62, 130, 2, 129], vec![1, 510]], "tile-boundaries");
}
