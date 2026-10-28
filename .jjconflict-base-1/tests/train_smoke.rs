//! `train_smoke`: a few dozen optimizer steps of phase 1 (encoder + baseline head) and then phase 2 (denoiser and
//! boundary pointer heads on the shared production objective: provided-entity and full-source-query documents) on
//! the synthetic multilingual task at small `T`, on the GPU, with documents packed into rows of at most 128 tokens
//! (packing is on by default). Every loss and global gradient norm is finite, packing put several documents into a
//! row, every phase-2 step supervised annotation slots, and the training loss decreases in both phases.

use super::common;
use std::path::PathBuf;

use diffusion_relation_extractor::{Phase, TrainOptions, TrainReport, fixture_tokenizer_config, train};

fn options(phase: Phase, steps: usize, output: PathBuf, init: Option<PathBuf>) -> TrainOptions {
    TrainOptions {
        phase,
        steps,
        batch: 4,
        max_tokens: 64,
        pack_documents: None,
        packed_row_tokens: Some(128),
        output,
        init,
        tokenizer: fixture_tokenizer_config(),
        warmup_steps: 3,
        eval_interval: 0,
        train_documents: Some(400),
        heldout_documents: Some(16),
        learning_rate: None,
        lngram_tables_reference_rule: false,
        verbose: true,
        export_heldout: 0,
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    values.iter().sum::<f64>() / values.len() as f64
}

fn check(name: &str, report: &TrainReport, window: usize) {
    for step in &report.steps {
        assert!(step.loss.is_finite() && step.gradient_norm.is_finite(), "{name} step {}: {step:?}", step.step);
        assert!(step.gradient_norm > 0.0, "{name} step {}: no gradient reached the trained modules", step.step);
    }
    let first = mean(report.steps.iter().take(window).map(|s| s.loss));
    let last = mean(report.steps.iter().rev().take(window).map(|s| s.loss));
    println!("{name}: mean loss of the first {window} steps {first:.4}, of the last {window} steps {last:.4}");
    assert!(last < first, "{name}: loss did not decrease ({first:.4} → {last:.4})");
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn train_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let root = common::TempRoot::new("dre-train-smoke");
    let phase_1 = root.join("phase1");
    let baseline = train(&options(Phase::Baseline, 40, phase_1.clone(), None)).expect("phase 1 trains");
    check("phase 1", &baseline, 8);
    assert_eq!(baseline.manifest.phase, 1);
    assert!(baseline.config.train.pack_documents);
    let packed = baseline.steps.iter().filter(|s| s.batch_rows < 4).count();
    println!("phase 1: {packed} of {} batches packed 4 documents into fewer than 4 rows", baseline.steps.len());
    assert!(packed > 0, "packing never put two documents into one row");

    let denoiser = train(&options(Phase::Denoiser, 30, root.join("phase2"), Some(phase_1))).expect("phase 2 trains");
    check("phase 2", &denoiser, 8);
    assert!(denoiser.steps.iter().all(|s| s.evidence_loss.is_some_and(f64::is_finite)));
    assert!(denoiser.steps.iter().all(|s| s.slots > 0), "every phase-2 step has provided pairs or source queries");
    assert_eq!(denoiser.manifest.phase, 2);
}
