//! `optimizer_config` (PLAN §7, spec §8.3): the default optimizer settings are the spec values (AdamW in one
//! parameter group, peak learning rate 2e-4, decay 0.05, clipping 1.0, the Lngram reference rule off), and the
//! learning-rate schedule is a linear warmup followed by a cosine to the configured floor. CPU only.

use diffusion_relation_extractor::config::{OptimizerConfig, RelationExtractorConfig};
use diffusion_relation_extractor::{OntologyConfig, TextConfig};

#[test]
fn optimizer_config() {
    let config = OptimizerConfig::new();
    assert_eq!(config.learning_rate, 2e-4);
    assert_eq!(config.weight_decay, 0.05);
    assert_eq!(config.gradient_clip_norm, 1.0);
    assert!(!config.lngram_tables_reference_rule, "spec §8.3 single group by default");

    let config = config.with_warmup_steps(10).with_final_learning_rate_fraction(0.1);
    let total = 110;
    let rates: Vec<f64> = (0..total).map(|step| config.learning_rate_at(step, total)).collect();
    for (step, rate) in rates.iter().take(10).enumerate() {
        assert!((rate - 2e-4 * (step + 1) as f64 / 10.0).abs() < 1e-15, "warmup step {step}: {rate}");
    }
    assert!((rates[10] - 2e-4).abs() < 1e-15, "cosine starts at the peak");
    assert!(rates[10..].windows(2).all(|pair| pair[1] <= pair[0]), "cosine never increases");
    let halfway = config.learning_rate_at(60, total);
    assert!((halfway - 2e-4 * (0.1 + 0.9 * 0.5)).abs() < 1e-12, "half-way point of the cosine: {halfway}");
    assert!((config.learning_rate_at(total, total) - 2e-5).abs() < 1e-15, "ends at the floor");

    // The model configuration carries these values and the run settings (spec §8.3 "save … seeds").
    let text = TextConfig::new("m.model".into(), "00".into(), 4099);
    let model = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
    model.validate().expect("consistent configuration");
    assert_eq!(model.train.optimizer.learning_rate, 2e-4);
    assert_eq!(model.encoder.embedding.vocab_size, 4099, "vocabulary from the tokenizer");
    assert_eq!(model.denoiser.labels, 5);
    assert_eq!(model.denoiser.refinement_steps, 8, "K_diff: eight refinement rounds by default");
    assert_eq!(model.no_relation_label(), 0);
}
