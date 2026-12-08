//! H165: the keep network (`TripletDenoiser::keep_network`) fitted alone on the model's own
//! trajectories of trusted training documents, into a bundle copy whose other weights are the
//! source's.
//!
//! A pass redraws every fit document's own trajectory under the network's current weights (the
//! trainer's objective for `ObjectivePart::KeepExamples`: own branch, each trajectory to its last
//! ordinary call), so the network is fitted on the states its own keep rule makes; the build has
//! no other keep rule. Each microbatch gives one AdamW step on the mean binary cross-entropy of
//! its labelled fields, at the keep group's rate without weight decay. After each pass the
//! stopping documents' trajectories are redrawn under their fixed keys and their mean loss
//! decides: `count_fit`'s patience stop and rate reductions, keeping the best pass. The documents
//! come from a `count_fit select` split, which refuses the validation cohort.
use std::time::Instant;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use serde_json::{Value, json};
use dre_relations::triplet_head::KeepNetwork;
use crate::RelationExtractor;
use super::count_fit::{KEY_SET_STRIDE, MAX_PASSES, PATIENCE, RATE_FACTOR, RATE_REDUCTIONS, append, load_examples, part_hashes, training_rows};
use super::production_data::ProductionExample;
use super::production_loop::{KeepCounts, KeepExamples, ObjectivePart, triplet_objective};
use super::production_packing::PlannedMicrobatch;

/// How the fit draws trajectories: the trainer's seed and limits, and the step its keys start from.
#[derive(Debug, Clone, Copy)]
pub struct KeepDraw { pub step: usize, pub rng_seed: u64, pub max_slots: usize, pub max_calls: usize }

/// One microbatch's keep examples under `model` (off the graph): one document per row, every
/// trajectory an own trajectory.
#[allow(clippy::too_many_arguments)]
fn microbatch_examples(model: &RelationExtractor, config: &crate::RelationExtractorConfig, examples: &[ProductionExample], pad: u32,
    relations: &Tensor<2>, device: &Device, draw: KeepDraw, documents: &[usize], step: usize) -> Result<KeepExamples, String> {
    let physical = PlannedMicrobatch { placement: documents.iter().map(|&index| vec![index]).collect(),
        tokens: documents.iter().map(|&index| examples[index].tokenized.len()).max().unwrap_or(0),
        slots_per_row: draw.max_slots, oversized_document: false };
    Ok(triplet_objective(model, config, examples, &physical, draw.max_slots, draw.max_calls, 1.0, step, draw.rng_seed, 0, pad,
        relations, device, ObjectivePart::KeepExamples)?.keep_examples)
}

/// Sums over a part's microbatches: the loss over labelled fields, their number, and the field counts.
#[derive(Default)]
struct PartSums { loss: f64, labelled: usize, counts: KeepCounts }

impl PartSums {
    fn add(&mut self, loss: f64, examples: &KeepExamples) {
        self.loss += loss;
        self.labelled += examples.labelled();
        self.counts.marked += examples.counts.marked;
        self.counts.kept += examples.counts.kept;
        self.counts.kept_labelled += examples.counts.kept_labelled;
        self.counts.kept_right += examples.counts.kept_right;
    }

    fn mean_loss(&self) -> f64 { self.loss / self.labelled as f64 }

    fn report(&self) -> Value {
        let share = |part: usize, whole: usize| (whole > 0).then(|| part as f64 / whole as f64);
        json!({"loss": self.mean_loss(), "labelled_fields": self.labelled, "marked_fields": self.counts.marked,
            "kept_fields": self.counts.kept, "kept_share": share(self.counts.kept, self.counts.marked),
            "kept_right_share": share(self.counts.kept_right, self.counts.kept_labelled)})
    }
}

fn scalar(loss: Tensor<1>) -> f64 {
    f64::from(loss.into_data().try_to_vec_as::<f32>().expect("keep loss readback")[0])
}

/// The stopping part under `model`'s current network, off the graph.
fn stopping_sums(model: &RelationExtractor, stopping: &[Vec<usize>], step: usize,
    examples: &mut impl FnMut(&RelationExtractor, &[usize], usize) -> Result<KeepExamples, String>) -> Result<PartSums, String> {
    let plain = model.valid();
    let mut sums = PartSums::default();
    for documents in stopping {
        let read = examples(&plain, documents, step)?;
        let loss = read.loss(&plain.denoiser).map_or(0.0, scalar);
        sums.add(loss, &read);
    }
    if sums.labelled == 0 { return Err("the stopping documents gave no labelled keep field".into()); }
    Ok(sums)
}

/// Fits `model`'s keep network. `examples(model, documents, step)` gives one microbatch's examples
/// under the plain `model` with the keys of `step`; fit pass `p` draws at `step + KEY_SET_STRIDE p`
/// and the stopping part always at `step`. Returns the best pass's network and one line per pass.
pub(crate) fn fit(mut model: RelationExtractor, fit: &[Vec<usize>], stopping: &[Vec<usize>], step: usize,
    mut examples: impl FnMut(&RelationExtractor, &[usize], usize) -> Result<KeepExamples, String>,
    mut report: impl FnMut(Value) -> Result<(), String>) -> Result<(KeepNetwork, Vec<Value>), String> {
    if fit.is_empty() || stopping.is_empty() { return Err("the keep fit needs fit and stopping documents".into()); }
    let mut optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let started = Instant::now();
    let start = stopping_sums(&model, stopping, step, &mut examples)?;
    let mut best = (start.mean_loss(), 0usize, model.denoiser.keep_network.clone());
    let mut passes = vec![json!({"kind": "fit_pass", "pass": 0, "steps": 0, "stopping": start.report(), "best": true,
        "seconds": started.elapsed().as_secs_f64()})];
    report(passes[0].clone())?;
    let (mut steps, mut since, mut rate, mut reductions) = (0usize, 0usize, crate::config::GATE_LEARNING_RATE, 0usize);
    while passes.len() <= MAX_PASSES {
        if since >= PATIENCE {
            if reductions == RATE_REDUCTIONS { break; }
            // Plateau: continue from the best pass at a lower rate.
            model.denoiser.keep_network = best.2.clone();
            rate *= RATE_FACTOR; reductions += 1; since = 0;
            report(json!({"kind": "fit_rate", "pass": passes.len() - 1, "from_pass": best.1, "learning_rate": rate}))?;
        }
        let pass = passes.len();
        let mut fitted = PartSums::default();
        for documents in fit {
            let read = examples(&model.valid(), documents, step + KEY_SET_STRIDE * pass)?;
            let Some(loss) = read.loss(&model.denoiser) else { fitted.add(0.0, &read); continue; };
            fitted.add(scalar(loss.clone()), &read);
            let gradients = GradientsParams::from_grads((loss / read.labelled() as f64).backward(), &model);
            model = optimizer.step(rate, model, gradients);
            steps += 1;
        }
        let stop = stopping_sums(&model, stopping, step, &mut examples)?;
        if !stop.mean_loss().is_finite() { return Err(format!("non-finite keep fit loss after pass {pass}")); }
        let improved = stop.mean_loss() < best.0;
        if improved { best = (stop.mean_loss(), pass, model.denoiser.keep_network.clone()); since = 0; } else { since += 1; }
        let line = json!({"kind": "fit_pass", "pass": pass, "steps": steps, "learning_rate": rate, "fit": fitted.report(),
            "stopping": stop.report(), "best": improved, "seconds": started.elapsed().as_secs_f64()});
        report(line.clone())?;
        passes.push(line);
    }
    let (loss, chosen, network) = best;
    report(json!({"kind": "fit_chosen", "pass": chosen, "passes": passes.len() - 1, "stopping_loss": loss}))?;
    Ok((network, passes))
}

fn flag<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    args.iter().position(|arg| arg == name).and_then(|index| args.get(index + 1)).map(String::as_str)
        .ok_or_else(|| format!("missing {name}"))
}

/// The `keep_fit` binary:
/// `fit --bundle DIR --inventory P --prepared ROOT --split SPLIT [--first fit=N,stopping=M] --batch N --out COPY --log LOG`
/// fits the keep network on the split's `fit` part, stopped on its `stopping` part, and writes it
/// into the bundle copy `COPY`. `SPLIT` is a `count_fit select` output.
pub fn command(args: &[String]) -> Result<Value, String> {
    if args.first().map(String::as_str) != Some("fit") { return Err("usage: keep_fit fit ...".into()); }
    let path = |name: &str| flag(args, name).map(std::path::PathBuf::from);
    let device = dre_core::gpu_device().autodiff();
    let plain_device = dre_core::gpu_device();
    let source = path("--bundle")?;
    let bundle = super::checkpoint_bundle::load_bundle(&source, &device).map_err(|e| e.to_string())?;
    let resume = bundle.validated_resume.as_ref().ok_or("the bundle has no training state")?;
    let limit = |key: &str| resume.recorded_options[key].as_u64().map(|v| v as usize).ok_or_else(|| format!("the bundle records no {key}"));
    let draw = KeepDraw { step: resume.next_step, rng_seed: resume.rng_seed, max_slots: limit("max_slots")?, max_calls: limit("max_calls")? };
    let batch = flag(args, "--batch")?.parse::<usize>().map_err(|e| format!("--batch: {e}"))?.max(1);
    let split: Value = serde_json::from_slice(&std::fs::read(path("--split")?).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let inventory_path = path("--inventory")?;
    let inventory: Value = serde_json::from_slice(&std::fs::read(&inventory_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let rows = training_rows(&inventory)?;
    let first = args.iter().position(|arg| arg == "--first").map(|_| flag(args, "--first")).transpose()?;
    let parts = part_hashes(&split, "fit,stopping", first)?;
    let hashes = parts.iter().map(|(_, hash)| hash.clone()).collect::<Vec<_>>();
    let (examples, over_length) = load_examples(&inventory_path, &rows, &hashes, &path("--prepared")?, &bundle.tokenizer, &bundle.config)?;
    // Documents over the encoder's limit are left out; the parts keep the split's order.
    let part_of = |part: &str| examples.iter().enumerate().filter(|(_, example)| {
        let hash = example.record.sha256();
        parts.iter().any(|(name, listed)| name == part && *listed == hash)
    }).map(|(index, _)| index).collect::<Vec<_>>();
    let (fit_documents, stopping_documents) = (part_of("fit"), part_of("stopping"));
    let batches = |documents: &[usize]| documents.chunks(batch).map(<[usize]>::to_vec).collect::<Vec<_>>();
    let pad = bundle.tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
    // The definitions do not change during the fit: encoded once, off the graph.
    let plain = bundle.model.valid();
    let relations = plain.encode_prepared_relations(
        &plain.prepare_relation_inventory(&bundle.tokenizer, &bundle.config.ontology.relations, &plain_device)?);
    drop(plain);
    let mut log = std::fs::OpenOptions::new().create_new(true).append(true).open(path("--log")?)
        .map_err(|e| format!("{e} (the log must be fresh)"))?;
    append(&mut log, &json!({"kind": "fit_start", "bundle": source, "step": draw.step, "rng_seed": draw.rng_seed,
        "fit_documents": fit_documents.len(), "stopping_documents": stopping_documents.len(), "over_length": over_length,
        "documents_per_step": batch, "max_slots": draw.max_slots, "max_calls": draw.max_calls,
        "learning_rate": crate::config::GATE_LEARNING_RATE, "rate_factor": RATE_FACTOR, "rate_reductions": RATE_REDUCTIONS,
        "weight_decay": 0.0, "patience": PATIENCE,
        "states": "own trajectories redrawn each pass under the network's current weights"}))?;
    let (network, passes) = fit(bundle.model.clone(), &batches(&fit_documents), &batches(&stopping_documents), draw.step,
        |model, documents, step| microbatch_examples(model, &bundle.config, &examples, pad, &relations, &plain_device, draw, documents, step),
        |line| { eprintln!("{line}"); append(&mut log, &line) })?;
    // Every other weight is the loaded one.
    let mut model = bundle.model;
    model.denoiser.keep_network = network;
    let target = path("--out")?;
    super::checkpoint_bundle::write_weights_copy(&source, &target, &model).map_err(|e| e.to_string())?;
    let model_sha256 = super::checkpoint_bundle::checksum(&target.join(super::checkpoint_bundle::WEIGHTS_FILE)).map_err(|e| e.to_string())?;
    let done = json!({"kind": "fit_complete", "copy": target, "model_sha256": model_sha256, "passes": passes.len() - 1});
    append(&mut log, &done)?;
    Ok(done)
}

#[cfg(test)]
#[path = "keep_fit_tests.rs"]
mod tests;
