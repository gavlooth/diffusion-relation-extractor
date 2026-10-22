//! Forward and backward through the whole encoder on the GPU at small `T`: every parameter receives a finite
//! gradient, all-zero gradients occur only where the initialization makes them exact zeros, and the input ids
//! are unchanged.

use burn::nn::Initializer;
use dre_core::gpu_device;
use dre_lngram::LngramConfig;

use super::{Rng, host_ids, layout, parameter_gradients, random_ids, tensor};
use crate::{Backbone15Config, Encoder, EncoderConfig, FactorizedEmbeddingConfig, OperatorKind};

/// Runs forward and backward of the loss `Σ H_early ⊙ w₁ + Σ H_final ⊙ w₂`, checks that every parameter has a
/// finite gradient and returns the paths of the all-zero ones.
fn zero_gradient_paths(config: &EncoderConfig, seed: u64) -> (Encoder, Vec<String>) {
    let device = gpu_device().autodiff();
    let encoder = config.init(&device).expect("valid configuration");
    let mut rng = Rng(seed);
    let (batch, tokens, d) = (2, 20, config.backbone.d_model);
    let layout = layout(vec![vec![8, 7], vec![12]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, config.embedding.vocab_size, &device);
    let ids_before = host_ids(&ids);

    let output = encoder.forward(&ids, &layout);
    let loss = (output.h_early * tensor(&rng.normals(batch * tokens * d, 1.0), [batch, tokens, d], &device)).sum()
        + (output.h_final * tensor(&rng.normals(batch * tokens * d, 1.0), [batch, tokens, d], &device)).sum()
        + output.relays_final.cast(burn::tensor::DType::F32).sum();
    let grads = loss.backward();
    assert_eq!(host_ids(&ids), ids_before, "input ids must be unchanged");

    let gradients = parameter_gradients(&encoder, &grads);
    let mut zero = Vec::new();
    for gradient in &gradients {
        let (norm, all_zero) =
            gradient.norm.unwrap_or_else(|| panic!("{}: no gradient reached this parameter", gradient.path));
        assert!(norm.is_finite(), "{}: non-finite gradient", gradient.path);
        if all_zero {
            zero.push(gradient.path.clone());
        }
    }
    println!("{} parameter tensors, all with finite gradients", gradients.len());
    println!("{} tensors with an all-zero gradient:", zero.len());
    for path in &zero {
        println!("  {path}");
    }
    (encoder, zero)
}

/// `backbone.stages.{index}.` of every Lngram stage.
fn lngram_stage_prefixes(encoder: &Encoder) -> Vec<String> {
    encoder
        .backbone
        .schedule()
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == OperatorKind::Lngram)
        .map(|(index, _)| format!("backbone.stages.{index}."))
        .collect()
}

/// Default configuration (spec sizes, reference initialization).
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn encoder_gradients_default_encoder() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let precision = if std::env::var_os("DRE_BF16_GATE").is_some() { dre_core::Precision::Bf16Mixed } else { dre_core::Precision::Fp32 };
    let (encoder, zero) = zero_gradient_paths(&EncoderConfig::new().with_precision(precision), 51);
    // The reference initialization makes every Lngram table zero, so every Lngram output `f` is exactly 0 for
    // any input. Then at step 0 no gradient reaches what only shapes a Lngram stage's input (read bias, read
    // scale and stream RMSNorm gain of its oHC wrapper), what only scales its output (`b` gate bias and scale,
    // `γ`; the write `γ b fᵀ` is 0), and the Lngram parameters on paths that pass through the zero rows.
    let wrapper = [
        "ohc.read_bias",
        "ohc.read_scale",
        "ohc.stream_norm.gamma",
        "ohc.write_bias",
        "ohc.write_gate_scale",
        "ohc.write_scale",
    ];
    let stages = lngram_stage_prefixes(&encoder);
    for path in &zero {
        let expected = stages.iter().any(|stage| {
            path.strip_prefix(stage.as_str())
                .is_some_and(|rest| rest.starts_with("operator.Lngram.") || wrapper.contains(&rest))
        });
        assert!(expected, "{path}: unexpected all-zero gradient");
    }
}

/// Lngram tables drawn from `N(0, 1)`: every parameter except the smoothing RMSNorm gain gets a nonzero gradient
/// (the smoothing taps start at zero, so the gain they multiply has no effect at step 0).
#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn encoder_gradients_nonzero_with_filled_lngram_tables() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let config = EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(4099))
        .with_backbone(Backbone15Config::new().with_lngram(
            LngramConfig::new().with_table_initializer(Initializer::Normal { mean: 0.0, std: 1.0 }),
        ));
    let (encoder, zero) = zero_gradient_paths(&config, 52);
    let stages = lngram_stage_prefixes(&encoder);
    for path in &zero {
        let expected = stages.iter().any(|stage| *path == format!("{stage}operator.Lngram.smoothing.norm.gamma"));
        assert!(expected, "{path}: unexpected all-zero gradient");
    }
}
