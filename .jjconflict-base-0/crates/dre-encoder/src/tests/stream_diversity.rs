//! `stream_diversity` (PLAN §7, spec §0.2 oHC row): after AdamW steps on a synthetic regression of both banks, the
//! four streams stay pairwise distinct after the stream initialization and after every stage. The metric per
//! stage is the smallest pairwise relative difference `‖X_i − X_j‖_F / √(‖X_i‖_F ‖X_j‖_F)` over valid positions,
//! reported before and after training.

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use dre_core::{BatchLayout, gpu_device};
use dre_ohc::STREAMS;

use super::{Rng, host, layout, random_ids, tensor};
use crate::{Encoder, EncoderConfig, FactorizedEmbeddingConfig};

/// `(smallest relative difference, largest cosine)` over stream pairs, per observation `0..=20`.
fn stream_metrics(encoder: &Encoder, ids: &Tensor<2, Int>, layout: &BatchLayout, d: usize) -> Vec<(f64, f64)> {
    let valid = host(layout.valid.clone());
    let mut metrics = Vec::new();
    encoder.forward_observed(ids, layout, |_, streams| {
        let x = host(streams.clone().detach());
        let mut dot = [[0.0f64; STREAMS]; STREAMS];
        for (position, &v) in valid.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let rows = &x[position * STREAMS * d..][..STREAMS * d];
            for i in 0..STREAMS {
                for j in i..STREAMS {
                    dot[i][j] += (0..d).map(|c| rows[i * d + c] * rows[j * d + c]).sum::<f64>();
                }
            }
        }
        let (mut smallest, mut largest_cosine) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..STREAMS {
            for j in i + 1..STREAMS {
                let squared_difference = (dot[i][i] + dot[j][j] - 2.0 * dot[i][j]).max(0.0);
                let scale = (dot[i][i] * dot[j][j]).sqrt();
                smallest = smallest.min(squared_difference.sqrt() / scale.sqrt());
                largest_cosine = largest_cosine.max(dot[i][j] / scale);
            }
        }
        metrics.push((smallest, largest_cosine));
    });
    metrics
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn stream_diversity_after_training_steps() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let vocab = 4099;
    let config = EncoderConfig::new().with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(vocab));
    let mut encoder = config.init(&device).expect("valid configuration");
    let d = config.backbone.d_model;

    let mut rng = Rng(71);
    let (batch, tokens) = (2, 24);
    let layout = layout(vec![vec![10, 8], vec![20]], tokens, &device);
    let ids = random_ids(&mut rng, batch, tokens, vocab, &device);
    let valid_count = host(layout.valid.clone()).iter().sum::<f64>() * d as f64;
    let target_early = tensor(&rng.normals(batch * tokens * d, 1.0), [batch, tokens, d], &device) * layout.valid.clone();
    let target_final = tensor(&rng.normals(batch * tokens * d, 1.0), [batch, tokens, d], &device) * layout.valid.clone();

    let before = stream_metrics(&encoder, &ids, &layout, d);
    let mut optimizer = AdamWConfig::new().init();
    let mut losses = Vec::new();
    for _ in 0..4 {
        let output = encoder.forward(&ids, &layout);
        let loss = ((output.h_early - target_early.clone()).square().sum()
            + (output.h_final - target_final.clone()).square().sum())
            / valid_count;
        losses.push(host(loss.clone())[0]);
        let grads = GradientsParams::from_grads(loss.backward(), &encoder);
        encoder = optimizer.step(1e-3, encoder, grads);
    }
    println!("synthetic loss per step: {losses:?}");
    assert!(losses.iter().all(|l| l.is_finite()));
    let after = stream_metrics(&encoder, &ids, &layout, d);

    println!("observation   min rel. difference (init → trained)   max cosine (init → trained)");
    for (index, ((before_difference, before_cosine), (after_difference, after_cosine))) in
        before.iter().zip(&after).enumerate()
    {
        let name = if index == 0 { "stream init".to_string() } else { format!("stage {index:>2}") };
        println!(
            "{name:<12}  {before_difference:.4e} → {after_difference:.4e}             {before_cosine:.6} → {after_cosine:.6}"
        );
        assert!(after_difference.is_finite() && *after_difference > 1e-3, "{name}: streams nearly collapsed");
        assert!(*after_cosine < 1.0 - 1e-6, "{name}: two streams are parallel");
    }
    assert_eq!(after.len(), 21);
}
