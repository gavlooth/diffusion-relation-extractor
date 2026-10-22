//! `ohc_gradient_norms` (PLAN §7, spec §11.4 "compare gradient norms with and without oHC"): the same embedding
//! and the same 15 operators run once inside the 4-stream oHC backbone and once on a single pre-norm residual
//! stream `x ← x + F_l(RMSNorm_l(x))` with a final RMSNorm (the spec §10 A6 comparison). The per-stage operator
//! gradient norms of both are reported for the same loss; both must be finite and nonzero everywhere.

use burn::nn::{RmsNorm, RmsNormConfig};
use burn::prelude::*;
use dre_core::gpu_device;

use super::{Rng, layout, random_ids, tensor, total_gradient_norm};
use crate::{Encoder, EncoderConfig, FactorizedEmbeddingConfig};

fn single_stream(
    encoder: &Encoder,
    ids: &Tensor<2, Int>,
    layout: &dre_core::BatchLayout,
    norms: &[RmsNorm],
    final_norm: &RmsNorm,
) -> Tensor<3> {
    let mut x = encoder.embedding.forward(ids, layout);
    let documents = layout.host.documents_per_row().iter().map(Vec::len).sum();
    let relay_streams = encoder.backbone.relay_init.forward(documents);
    let mut relays = relay_streams.mean_dim(2).squeeze_dim::<3>(2);
    for (stage, norm) in encoder.backbone.stages.iter().zip(norms) {
        let work = norm.forward(x.clone());
        if let crate::StageOperator::LocalGlobalRelaySparse(operator) = &stage.operator {
            let (source_update, relay_update) = operator.forward(work, relays, layout);
            x = x + source_update;
            relays = relay_update;
        } else {
            x = x.clone() + stage.operator.forward(work, layout);
        }
    }
    x = x + relays.sum().reshape([1, 1, 1]);
    final_norm.forward(x)
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn ohc_gradient_norms_one_stream_vs_four_streams() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let config = EncoderConfig::new().with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(4099));
    let encoder = config.init(&device).expect("valid configuration");
    let d = config.backbone.d_model;
    let epsilon = config.backbone.ohc.norm_epsilon;
    let norms: Vec<RmsNorm> =
        (0..encoder.backbone.stages.len()).map(|_| RmsNormConfig::new(d).with_epsilon(epsilon).init(&device)).collect();
    let final_norm = RmsNormConfig::new(d).with_epsilon(config.backbone.readout.epsilon).init(&device);

    let mut rng = Rng(61);
    let (batch, tokens) = (2, 24);
    let layout = layout(vec![vec![11, 9], vec![18]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, 4099, &device);
    let weights = tensor(&rng.normals(batch * tokens * d, 1.0), [batch, tokens, d], &device);

    let four = (encoder.forward(&ids, &layout).h_final * weights.clone()).sum().backward();
    let one = (single_stream(&encoder, &ids, &layout, &norms, &final_norm) * weights).sum().backward();

    println!("stage kind   ‖∂L/∂θ‖ 4-stream oHC   ‖∂L/∂θ‖ 1-stream   ratio 4/1");
    for (index, stage) in encoder.backbone.stages.iter().enumerate() {
        let four_norm = total_gradient_norm(&stage.operator, &four);
        let one_norm = total_gradient_norm(&stage.operator, &one);
        println!(
            "{:>5} {}      {four_norm:>20.4e}   {one_norm:>16.4e}   {:>9.3}",
            index + 1,
            stage.operator.kind().letter(),
            four_norm / one_norm
        );
        for (name, norm) in [("4-stream", four_norm), ("1-stream", one_norm)] {
            assert!(norm.is_finite() && norm > 0.0, "stage {} {name}: gradient norm {norm}", index + 1);
        }
    }
    for (name, grads) in [("4-stream", &four), ("1-stream", &one)] {
        let projection = total_gradient_norm(&encoder.embedding, grads);
        println!("{name}: embedding ‖∂L/∂θ‖ = {projection:.4e}");
        assert!(projection.is_finite() && projection > 0.0);
    }
    let ohc = encoder.backbone.stages.iter().map(|stage| total_gradient_norm(&stage.ohc, &four).powi(2)).sum::<f64>();
    println!("4-stream: oHC stage wrappers ‖∂L/∂θ‖ = {:.4e}", ohc.sqrt());
}
