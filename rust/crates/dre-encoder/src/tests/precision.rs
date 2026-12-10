//! Opt-in production-shape forward/backward timing; no optimizer step is included.
use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout, Precision, gpu_device};
use crate::EncoderConfig;

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn encoder_precision_step_time_b4_t2048() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let precision = if std::env::var_os("DRE_BF16_GATE").is_some() { Precision::Bf16Mixed } else { Precision::Fp32 };
    device.seed(7301);
    let encoder = EncoderConfig::new().with_precision(precision).init(&device).unwrap();
    let (batch, tokens) = (4, 2048);
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens; 4], tokens), &device);
    let ids = Tensor::<1, Int>::arange(0..(batch * tokens) as i64, &device).reshape([batch, tokens]);
    // First iteration includes kernel compilation/autotuning; the next is steady-state.
    for iteration in 0..2 {
        device.sync().unwrap();
        let start = std::time::Instant::now();
        let output = encoder.forward(&ids, &layout);
        let loss = output.h_final.square().mean() + output.h_early.square().mean()
            + output.relays_final.cast(burn::tensor::DType::F32).square().mean();
        let grads = loss.backward();
        device.sync().unwrap();
        println!("encoder_fwd_bwd precision={precision:?} B={batch} T={tokens} iteration={iteration} seconds={:.6}", start.elapsed().as_secs_f64());
        drop(grads);
    }
}
