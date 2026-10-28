//! CPU-only learning-rate schedule: linear warmup followed by cosine decay to the configured floor.

use diffusion_relation_extractor::config::OptimizerConfig;

#[test]
fn optimizer_warmup_and_cosine_decay() {
    let config = OptimizerConfig::new()
        .with_learning_rate(2e-4)
        .with_warmup_steps(10)
        .with_final_learning_rate_fraction(0.1);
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

}
