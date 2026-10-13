//! Temporary diagnostic: held-out F1 of a phase-2 bundle under different inference settings.
//! `denoise_probe <bundle>`.
use std::path::Path;

use burn::prelude::*;
use diffusion_relation_extractor::eval::metrics_language_slices::RelationMetrics;
use diffusion_relation_extractor::load_bundle;
use diffusion_relation_extractor::train::batch::{Batch, BatchSettings};
use diffusion_relation_extractor::train::synthetic::{Example, generate_corpus};
use dre_core::gpu_device;
use dre_relations::{DenoiseSchedule, SoftState, decode};

fn argmax(values: &[f32]) -> usize {
    values.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

fn main() {
    let dir = std::env::args().nth(1).expect("bundle");
    let device = gpu_device();
    let bundle = load_bundle(Path::new(&dir), &device).expect("bundle");
    let config = &bundle.config;
    let model = bundle.model.valid();
    let heldout = generate_corpus(
        "heldout",
        config.train.heldout_seed,
        config.train.heldout_documents,
        config.train.max_document_tokens,
        &bundle.tokenizer,
        &config.ontology,
    )
    .expect("heldout");
    let settings = BatchSettings {
        length_bucket: config.train.sampling.length_bucket,
        row_tokens: config.row_tokens(),
        labels: config.ontology.labels.len(),
        no_relation_label: config.no_relation_label(),
        no_relation_weight: config.train.denoiser.no_relation_weight,
        pad_id: bundle.tokenizer.special_id("<pad>").unwrap_or(0),
        pack_documents: config.train.pack_documents,
    };
    let labels = settings.labels;
    let no_relation = settings.no_relation_label;
    let base = config.schedule();
    // (name, steps, eta, decode from: true = final Z, false = last-step logits)
    let variants: Vec<(String, usize, f64, bool)> = vec![
        ("K=4 eta=0.5 final Z (training-loop evaluation)".into(), 4, 0.5, true),
        ("K=4 eta=0.5 last-step logits".into(), 4, 0.5, false),
        ("K=1 (prior state only) logits".into(), 1, 0.5, false),
        ("K=2 eta=0.5 final Z".into(), 2, 0.5, true),
        ("K=8 eta=0.5 final Z".into(), 8, 0.5, true),
        ("K=4 eta=1.0 final Z".into(), 4, 1.0, true),
    ];
    let mut baseline = RelationMetrics::default();
    let mut results: Vec<RelationMetrics> = vec![RelationMetrics::default(); variants.len()];
    let refs: Vec<&Example> = heldout.iter().collect();
    for chunk in refs.chunks(4) {
        let batch = Batch::new(chunk, &settings, &device).expect("batch");
        let inputs = &batch.inputs;
        let m = inputs.plan.slots_per_row();
        if m == 0 {
            continue;
        }
        let encoded = model.encode(&inputs.input_ids, &inputs.layout);
        let logits = model.baseline_logits(&encoded, &inputs.layout, &inputs.slots, config.train.slot_chunk);
        let logits: Vec<f32> = logits.into_data().try_to_vec_as::<f32>().unwrap();
        let pairs = model.pair_features(&encoded, &inputs.slots);
        let cache = model.denoiser.prepare(encoded.h_early.clone(), encoded.h_final.clone(), &inputs.layout);
        let language = |row: usize, document: usize| batch.example(chunk, row, document).language().code();
        for (row, slots) in inputs.plan.rows().iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                let flat = row * m + k;
                let predicted = argmax(&logits[flat * labels..(flat + 1) * labels]);
                baseline.add(language(row, slot.document), predicted, batch.targets.label(flat), no_relation);
            }
        }
        for (variant, metrics) in variants.iter().zip(results.iter_mut()) {
            let schedule = DenoiseSchedule { steps: variant.1, eta: variant.2, ..base };
            let mut state = SoftState::initial(&inputs.plan, &inputs.slots, labels, None, &device);
            let mut last = None;
            for _ in 0..schedule.steps {
                let output = model.denoiser.step(&pairs, &cache, &inputs.slots, &state, schedule.slot_chunk);
                state = state.update(&output, &schedule);
                last = Some(output);
            }
            let predictions = decode(&inputs.plan, &state, no_relation, 1.0);
            let last: Vec<f32> = last.unwrap().relation.into_data().try_to_vec_as::<f32>().unwrap();
            let mut next = vec![0usize; inputs.plan.batch()];
            for prediction in predictions {
                let flat = prediction.row * m + next[prediction.row];
                next[prediction.row] += 1;
                let label =
                    if variant.3 { prediction.label } else { argmax(&last[flat * labels..(flat + 1) * labels]) };
                metrics.add(language(prediction.row, prediction.document), label, batch.targets.label(flat), no_relation);
            }
        }
    }
    println!("baseline head (same bundle): {}", baseline.summary());
    for (variant, metrics) in variants.iter().zip(&results) {
        println!("{}: {}", variant.0, metrics.summary());
    }
}
