use burn::prelude::{Device, Tensor};
use std::time::Instant;

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().to_vec::<f32>().unwrap()
}

/// Full-range slices have distinct fusion IDs but share the one backing GPU
/// allocation. Only the interleaved scalar probes launch arithmetic kernels.
#[test]
#[ignore = "tiny local Vulkan benchmark; requires DRE_TEST_GPU=1 and the GPU flock"]
fn fusion_tensor_drop_wait_benchmark_vulkan() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let legacy = std::env::var("DRE_FUSION_DROP_REFERENCE").as_deref() == Ok("1");
    let _reference = burn_fusion::inspect::legacy_drop_reference(legacy);
    let device = dre_core::gpu_device();
    let base = Tensor::<1>::from_floats([1.25], &device);
    let mut probe = Tensor::<1>::from_floats([2.5], &device);
    assert_eq!(values(base.clone().slice([0..1])), vec![1.25]);
    assert_eq!(values(probe.clone() + 0.0), vec![2.5]);
    const COUNT: usize = 400_000;
    let creation_start = Instant::now();
    let mut views = Vec::with_capacity(COUNT);
    for index in 0..COUNT {
        views.push(base.clone().slice([0..1]));
        if index % 4096 == 4095 { probe = probe + 0.0; }
    }
    // Readback drains the producing stream: all benchmark handles now exist.
    assert_eq!(values(probe.clone()), vec![2.5]);
    assert_eq!(values(views.last().unwrap().clone()), vec![1.25]);
    let creation_seconds = creation_start.elapsed().as_secs_f64();
    cubecl_common::device::reset_channel_stats();
    let drop_start = Instant::now();
    for (index, view) in views.into_iter().enumerate() {
        drop(view);
        if index % 4096 == 4095 {
            // Exercise the unchanged pending-op path as well as idle release.
            probe = probe + 0.0;
            drop(base.clone().slice([0..1]));
            assert_eq!(values(probe.clone()), vec![2.5]);
        }
    }
    assert_eq!(values(probe), vec![2.5]);
    assert_eq!(values(base), vec![1.25]);
    let drop_seconds = drop_start.elapsed().as_secs_f64();
    let stats = cubecl_common::device::channel_stats();
    assert!(stats.enqueues >= COUNT as u64, "each distinct last-use view must submit a drop");
    eprintln!("{}", serde_json::json!({
        "kind":"fusion_tensor_drop_benchmark", "legacy":legacy, "drops":COUNT,
        "device":format!("{device:?}"), "capacity":stats.capacity,
        "enqueues":stats.enqueues,
        "channel_buffer_bytes":stats.buffer_bytes,
        "creation_seconds":creation_seconds,"drop_seconds":drop_seconds,
        "nanoseconds_per_drop":drop_seconds * 1e9 / COUNT as f64,
        "full_enqueues":stats.full_enqueues,"full_retries":stats.full_retries,
        "client_yields":stats.client_yields,"client_sleeps":stats.client_sleeps
    }));
}

fn tiny_update_bits(legacy: bool, device: &Device) -> Vec<u32> {
    use burn::{module::Module, nn::LinearConfig, optim::{AdamWConfig, GradientsParams}};
    let _reference = burn_fusion::inspect::legacy_drop_reference(legacy);
    device.seed(55);
    let mut linear = LinearConfig::new(4, 3).init(device);
    let mut optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let mut bits = Vec::new();
    for _ in 0..3 {
        let input = Tensor::<2>::from_floats([[1.0, 2.0, 3.0, 4.0]], device).require_grad();
        let loss = linear.forward(input.clone()).powf_scalar(2.0).sum();
        bits.extend(values(loss.clone()).into_iter().map(f32::to_bits));
        let raw = loss.backward();
        bits.extend(values(input.grad(&raw).unwrap()).into_iter().map(f32::to_bits));
        let gradients = GradientsParams::from_grads(raw, &linear);
        bits.extend(values(gradients.get::<2>(linear.weight.id).unwrap()).into_iter().map(f32::to_bits));
        bits.extend(values(gradients.get::<1>(linear.bias.as_ref().unwrap().id).unwrap()).into_iter().map(f32::to_bits));
        linear = optimizer.step(1e-3, linear, gradients);
        bits.extend(values(linear.weight.val()).into_iter().map(f32::to_bits));
        bits.extend(values(linear.bias.as_ref().unwrap().val()).into_iter().map(f32::to_bits));
    }
    bits.extend(values(Tensor::<1>::random([16], burn::tensor::Distribution::Uniform(0.0, 1.0), device))
        .into_iter().map(f32::to_bits));
    // Materialize all updated parameters before the model and reference guard go away.
    let _ = linear.num_params();
    device.memory_cleanup();
    bits
}

#[test]
#[ignore = "tiny Vulkan gradient/AdamW/RNG proof; requires DRE_TEST_GPU=1 and GPU flock"]
fn fusion_tensor_drop_preserves_gpu_update_bits_vulkan() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let before = tiny_update_bits(true, &device);
    let after = tiny_update_bits(false, &device);
    assert_eq!(after, before, "all loss, input/parameter gradient, AdamW parameter and RNG bits");
    eprintln!("{{\"kind\":\"fusion_drop_gpu_update_equality\",\"u32_values\":{},\"equal\":true}}", before.len());
}
