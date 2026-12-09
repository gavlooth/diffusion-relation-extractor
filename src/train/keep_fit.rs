//! H165: the keep network (`TripletDenoiser::keep_network`) fitted alone on the model's own
//! trajectories of trusted training documents, into a bundle copy whose other weights are the
//! source's.
//!
//! A pass draws every fit document's own trajectory under the network's current weights (the
//! trainer's objective for `ObjectivePart::KeepExamples`: own branch, each trajectory to its last
//! ordinary call) and keeps each trajectory's calls with their keep inputs and labels, so the
//! network is fitted on the states its own keep rule makes; the build has no other keep rule. On
//! the trajectories kept so far it takes AdamW steps on the mean binary cross-entropy of shuffled
//! groups of whole trajectories, each replayed from the network's learned initial state with
//! gradient through the states, at the keep group's rate without weight decay, epoch after epoch
//! until the loss on the stopping documents' kept trajectories stops improving (the patience and
//! rate reductions below, best epoch kept). Then the stopping documents' trajectories are redrawn
//! under the fitted network with their fixed keys. The starting network sets the first redrawn
//! stopping loss. Each new minimum writes a copy. The fit runs until the wall limit or until
//! `PATIENCE` passes in a row have failed to improve that loss.
//!
//! The states of every pass stay in the fit: a network fitted only on the states of the network
//! before it meets, under its own rule, states it never saw. The documents come from a
//! `keep_fit select` split, which refuses the validation cohort.
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use dre_relations::triplet_head::{KEEP_SCALARS, KEEP_VECTORS, KeepNetwork, keep_input_groups};
use crate::RelationExtractor;
use super::fit_documents::{append, fresh, load_examples, part_hashes, read_json, select, training_rows};
use super::production_data::ProductionExample;
use super::production_loop::{KeepExamples, ObjectivePart, triplet_objective};
use super::production_packing::PlannedMicrobatch;

/// Epochs or passes without a new minimum of the stopping loss before a fit stops (H065: Prechelt 1998, s = 3).
const PATIENCE: usize = 3;
/// Reduce on plateau (H096, review F4): the rate falls ×0.1 at most twice before the fit stops.
const RATE_FACTOR: f64 = 0.1;
const RATE_REDUCTIONS: usize = 2;
/// Fit pass `p` draws at the trainer's step `step + KEY_SET_STRIDE p`; the stride keeps the passes' keys apart.
const KEY_SET_STRIDE: usize = 1_000_000;

/// How the fit draws trajectories: the trainer's seed and limits, and the step its keys start from.
#[derive(Debug, Clone, Copy)]
pub struct KeepDraw { pub step: usize, pub rng_seed: u64, pub max_slots: usize, pub max_calls: usize }

/// One microbatch's keep examples under `model` (off the graph): one document per row, every
/// trajectory an own trajectory.
#[allow(clippy::too_many_arguments)]
pub(super) fn microbatch_examples(model: &RelationExtractor, config: &crate::RelationExtractorConfig, examples: &[ProductionExample], pad: u32,
    relations: &Tensor<2>, device: &Device, draw: KeepDraw, documents: &[usize], step: usize) -> Result<KeepExamples, String> {
    let physical = PlannedMicrobatch { placement: documents.iter().map(|&index| vec![index]).collect(),
        tokens: documents.iter().map(|&index| examples[index].tokenized.len()).max().unwrap_or(0),
        slots_per_row: draw.max_slots, oversized_document: false };
    let mut read = triplet_objective(model, config, examples, &physical, draw.max_slots, draw.max_calls, 1.0, step, draw.rng_seed, 0, pad,
        relations, device, ObjectivePart::KeepExamples)?.keep_examples;
    // One document per row: a trajectory's exposure row names its document.
    read.name_origins(|row| documents[row]);
    Ok(read)
}

pub(super) fn scalar(loss: Tensor<1>) -> f64 {
    f64::from(loss.into_data().try_to_vec_as::<f32>().expect("keep loss readback")[0])
}

/// The trajectories `model`'s network makes on a part's microbatches with the keys of `step`, off
/// the graph, each its own. A part without a labelled field is an error.
pub(super) fn drawn(model: &RelationExtractor, part: &[Vec<usize>], step: usize,
    examples: &mut impl FnMut(&RelationExtractor, &[usize], usize) -> Result<KeepExamples, String>) -> Result<KeepExamples, String> {
    let plain = model.valid();
    let mut states = KeepExamples::default();
    for documents in part { states.extend(examples(&plain, documents, step)?); }
    if states.labelled() == 0 { return Err("the documents gave no labelled keep field".into()); }
    Ok(states)
}

/// The combined loss of `model`'s network per labelled field, off the graph.
fn mean_loss(model: &RelationExtractor, states: &KeepExamples) -> f64 {
    states.loss(&model.denoiser.keep_network.valid()).map_or(f64::NAN, |loss| scalar(loss) / states.labelled() as f64)
}

/// Field, subset and reopen loss sums from one replay.
fn loss_parts(model: &RelationExtractor, states: &KeepExamples) -> [f64; 3] {
    let which = (0..states.trajectories()).collect::<Vec<_>>();
    let (loss, _) = states.loss_of(&model.denoiser.keep_network.valid(), &which).expect("labelled stopping calls");
    let parts = Tensor::cat(vec![loss.fields, loss.sets, loss.reopen], 0);
    let parts = parts.into_data().try_to_vec_as::<f32>().expect("keep loss readback");
    [f64::from(parts[0]), f64::from(parts[1]), f64::from(parts[2])]
}

/// Per document of the first `count` trajectories of `states` (their origins, `microbatch_examples`):
/// the combined loss sum of `model`'s network and the number of labelled fields, off the graph.
fn by_document(model: &RelationExtractor, states: &KeepExamples, count: usize) -> Value {
    let network = model.denoiser.keep_network.valid();
    let mut documents = BTreeMap::<usize, Vec<usize>>::new();
    for trajectory in 0..count { documents.entry(states.origin(trajectory)).or_default().push(trajectory); }
    json!(documents.into_iter().map(|(document, which)| {
        let (loss, labelled) = states.loss_of(&network, &which).map_or((0.0, 0), |(loss, labelled)| (scalar(loss.total()), labelled));
        json!({"document": document, "loss_sum": loss, "labelled_fields": labelled})
    }).collect::<Vec<_>>())
}

/// One part's states: the loss, the counts of `KeepCounts`, the base rates of the labels (per field
/// the share of labels that say right, the entropy of the pooled labels and the mean of the per-field
/// entropies weighted by each field's labelled count, in nats: a loss below it is below what the
/// labels' base rates alone give), subset and ranked-prefix results, and noise input deciles.
fn part_report(loss: Option<[f64; 3]>, states: &KeepExamples) -> Value {
    let share = |part: usize, whole: usize| (whole > 0).then(|| part as f64 / whole as f64);
    let binary_entropy = |p: f64| -[p, 1.0 - p].iter().filter(|&&q| q > 0.0).map(|q| q * q.ln()).sum::<f64>();
    let entropy = |right: usize, whole: usize| share(right, whole).map(binary_entropy);
    let counts = states.counts;
    let (labelled, right) = (counts.labelled.iter().sum::<usize>(), counts.right.iter().sum::<usize>());
    let by_field = (labelled > 0).then(|| (0..counts.labelled.len())
        .map(|field| counts.labelled[field] as f64 / labelled as f64 * entropy(counts.right[field], counts.labelled[field]).unwrap_or(0.0)).sum::<f64>());
    let levels = (states.trajectories() > 0).then(|| {
        let width = states.calls(0)[0].inputs.dims()[1];
        let level = keep_input_groups((width - KEEP_SCALARS) / KEEP_VECTORS.len()).into_iter()
            .find(|(name, _)| *name == "lengths_counts_level").expect("the counts group").1.start;
        let mut levels = states.column(level);
        levels.sort_by(f32::total_cmp);
        (0..=10).map(|decile| levels[(decile * (levels.len() - 1)) / 10]).collect::<Vec<_>>()
    });
    let sets = &states.sets;
    let combined = loss.map(|parts| parts.iter().sum::<f64>() / states.labelled() as f64);
    let set_right = (sets.slots > 0).then(|| sets.right_share_sum / sets.slots as f64);
    json!({"loss": combined, "slots": states.rows(), "trajectories": states.trajectories(), "labelled_fields": states.labelled(),
        "marked_fields": counts.marked, "kept_fields": counts.kept, "kept_share": share(counts.kept, counts.marked),
        "kept_right_share": share(counts.kept_right, counts.kept_labelled),
        "labelled_by_field": counts.labelled, "right_by_field": counts.right,
        "right_share_by_field": (0..counts.labelled.len()).map(|field| share(counts.right[field], counts.labelled[field])).collect::<Vec<_>>(),
        "label_entropy_pooled": entropy(right, labelled), "label_entropy_by_field": by_field,
        "target_slots": counts.target_slots, "tied_slots": counts.tied_slots, "tied_share": share(counts.tied_slots, counts.target_slots),
        "field_loss": loss.map(|[fields, _, _]| fields / labelled as f64),
        "set_loss": loss.filter(|_| sets.offered > 0).map(|[_, subsets, _]| subsets / sets.offered as f64),
        "reopen_loss": loss.filter(|_| counts.reopen_labelled > 0).map(|[_, _, reopen]| reopen / counts.reopen_labelled as f64),
        "reopen_label_entropy": entropy(counts.reopen_right, counts.reopen_labelled),
        "reopenable_fields": counts.reopenable, "reopened_fields": counts.reopened,
        "reopen_labelled": counts.reopen_labelled, "labelled_reopen": counts.reopen_right, "reopened_labelled_reopen": counts.reopened_right,
        "labelled_sets": sets.subsets, "set_label_entropy": set_right.map(binary_entropy),
        "ranked_prefixes": sets.prefixes, "ranked_prefix_label_entropy": entropy(sets.right_prefixes, sets.prefixes),
        "ranked_prefix_loss": (sets.prefixes > 0).then(|| sets.prefix_loss_sum / sets.prefixes as f64),
        "kept_sets_by_size": sets.kept_by_size, "right_kept_sets_by_size": sets.right_kept_by_size,
        "noise_input_deciles": levels})
}

/// The listed trajectories of `examples` in groups: a group takes trajectories until its slot
/// reads reach `slots`, and never splits one (a trajectory's states run through its calls).
fn groups(order: &[usize], examples: &KeepExamples, slots: usize) -> Vec<Vec<usize>> {
    let mut groups = Vec::<Vec<usize>>::new();
    let mut size = 0;
    for &trajectory in order {
        let rows = examples.trajectory_rows(trajectory);
        if groups.is_empty() || size + rows > slots { groups.push(Vec::new()); size = 0; }
        groups.last_mut().expect("a group was just opened").push(trajectory);
        size += rows;
    }
    groups
}

/// Fits `model`'s network on kept states: steps on shuffled groups of whole trajectories holding
/// about `slots_per_step` slot reads of `fit`, epoch after epoch, until the loss on `stopping` stops
/// improving. Returns the model with the best epoch's network and what the epochs did.
fn fit_kept(mut model: RelationExtractor, fit: &KeepExamples, stopping: &KeepExamples, slots_per_step: usize,
    rng: &mut StdRng) -> Result<(RelationExtractor, Value), String> {
    let optimizer_config = AdamWConfig::new().with_weight_decay(0.0);
    let mut optimizer = optimizer_config.init();
    let start = mean_loss(&model, stopping);
    let mut best = (start, 0usize, model.denoiser.keep_network.clone());
    let (mut epochs, mut steps, mut since, mut rate, mut reductions) = (0usize, 0usize, 0usize, crate::config::GATE_LEARNING_RATE, 0usize);
    let mut order = (0..fit.trajectories()).collect::<Vec<_>>();
    loop {
        if since >= PATIENCE {
            if reductions == RATE_REDUCTIONS { break; }
            // Restart AdamW so the restored weights never use moments from later epochs.
            model.denoiser.keep_network = best.2.clone();
            optimizer = optimizer_config.init();
            rate *= RATE_FACTOR; reductions += 1; since = 0;
        }
        epochs += 1;
        order.shuffle(rng);
        for group in groups(&order, fit, slots_per_step) {
            let Some((loss, labelled)) = fit.loss_of(&model.denoiser.keep_network, &group) else { continue; };
            let gradients = GradientsParams::from_grads((loss.total() / labelled as f64).backward(), &model);
            model = optimizer.step(rate, model, gradients);
            steps += 1;
        }
        let loss = mean_loss(&model, stopping);
        if !loss.is_finite() { return Err(format!("non-finite keep fit loss at epoch {epochs}")); }
        if loss < best.0 { best = (loss, epochs, model.denoiser.keep_network.clone()); since = 0; } else { since += 1; }
    }
    let (loss, epoch, network) = best;
    model.denoiser.keep_network = network;
    Ok((model, json!({"slots": fit.rows(), "trajectories": fit.trajectories(), "stopping_slots": stopping.rows(),
        "stopping_trajectories": stopping.trajectories(), "epochs": epochs, "steps": steps, "best_epoch": epoch,
        "start_loss": start, "loss": loss, "learning_rate": rate})))
}

struct BestStoppingPass {
    loss: f64,
    pass: usize,
}

impl BestStoppingPass {
    fn record(&mut self, pass: usize, loss: f64) -> bool {
        if loss >= self.loss { return false; }
        *self = Self { loss, pass };
        true
    }

    fn has_patience_left(&self, completed_passes: usize) -> bool {
        completed_passes - self.pass < PATIENCE
    }
}

/// Fits `model`'s keep network. `examples(model, documents, step)` gives one microbatch's examples
/// under the plain `model` with the keys of `step`; fit pass `p` draws at `step + KEY_SET_STRIDE p`
/// and the stopping part always at `step`. `save` receives the network of every pass that improves
/// the redrawn stopping loss and returns what it wrote. The report includes one line per pass,
/// including pass 0, the starting network.
#[allow(clippy::too_many_arguments)]
fn fit(mut model: RelationExtractor, fit: &[Vec<usize>], stopping: &[Vec<usize>], step: usize, slots_per_step: usize, seed: u64,
    mut examples: impl FnMut(&RelationExtractor, &[usize], usize) -> Result<KeepExamples, String>,
    mut save: impl FnMut(&KeepNetwork) -> Result<Value, String>,
    mut report: impl FnMut(Value) -> Result<(), String>) -> Result<Vec<Value>, String> {
    if fit.is_empty() || stopping.is_empty() || slots_per_step == 0 {
        return Err("the keep fit needs fit and stopping documents and slots in a step".into());
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let started = Instant::now();
    // The states kept so far: the stopping part's under every network up to now, and the fit part's.
    let mut held = drawn(&model, stopping, step, &mut examples)?;
    // The stopping part's trajectories recorded under the starting network: the same calls for every
    // build with the same shared weights and keys, read again after each pass's fit.
    let recorded = held.trajectories();
    let start_parts = loss_parts(&model, &held);
    let start_loss = start_parts.into_iter().sum::<f64>() / held.labelled() as f64;
    if !start_loss.is_finite() { return Err("non-finite keep fit loss at pass 0".into()); }
    let mut fitted_on = KeepExamples::default();
    let mut passes = vec![json!({"kind": "fit_pass", "pass": 0, "stopping": part_report(Some(start_parts), &held),
        "stopping_hash": held.hash(), "recorded_by_document": by_document(&model, &held, recorded),
        "best": true, "seconds": started.elapsed().as_secs_f64()})];
    report(passes[0].clone())?;
    let mut best = BestStoppingPass { loss: start_loss, pass: 0 };
    while best.has_patience_left(passes.len() - 1) {
        let pass = passes.len();
        let states = drawn(&model, fit, step + KEY_SET_STRIDE * pass, &mut examples)?;
        let (fit_report, fit_hash) = (part_report(None, &states), states.hash());
        fitted_on.extend(states);
        let (fitted, kept) = fit_kept(model, &fitted_on, &held, slots_per_step, &mut rng)?;
        model = fitted;
        let recorded_by_document = by_document(&model, &held, recorded);
        let redrawn = drawn(&model, stopping, step, &mut examples)?;
        let parts = loss_parts(&model, &redrawn);
        let loss = parts.into_iter().sum::<f64>() / redrawn.labelled() as f64;
        if !loss.is_finite() { return Err(format!("non-finite keep fit loss after pass {pass}")); }
        let improved = best.record(pass, loss);
        let mut line = json!({"kind": "fit_pass", "pass": pass, "fit": fit_report, "fit_hash": fit_hash, "kept_states": kept,
            "recorded_by_document": recorded_by_document, "stopping": part_report(Some(parts), &redrawn),
            "stopping_hash": redrawn.hash(), "best": improved});
        if improved {
            line["saved"] = save(&model.denoiser.keep_network)?;
        }
        line["seconds"] = json!(started.elapsed().as_secs_f64());
        report(line.clone())?;
        passes.push(line);
        held.extend(redrawn);
    }
    report(json!({"kind": "fit_chosen", "pass": best.pass, "passes": passes.len() - 1, "stopping_loss": best.loss}))?;
    Ok(passes)
}

pub(super) fn flag<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    args.iter().position(|arg| arg == name).and_then(|index| args.get(index + 1)).map(String::as_str)
        .ok_or_else(|| format!("missing {name}"))
}

/// The `keep_fit` binary:
/// - `select --inventory P --seed S --sizes F,S,R --refuse COHORT --out SPLIT`: the pinned split of the
///   inventory's trusted training documents into fit, stopping and reporting parts, refusing the
///   validation cohort `COHORT`.
/// - `fit --bundle DIR --inventory P --prepared ROOT --split SPLIT [--first fit=N,stopping=M] --batch N --slots N --out COPY --log LOG`
///   fits the keep network on the split's `fit` part, stopped on its `stopping` part, and writes it
///   into `COPY` after each pass that sets a new minimum, including against the starting network.
///   `--batch` is the documents drawn together, `--slots` the slot reads of the whole trajectories in one step.
///   `SPLIT` is a `select` output.
pub fn command(args: &[String]) -> Result<Value, String> {
    match args.first().map(String::as_str) {
        Some("select") => select_split(args),
        Some("fit") => fit_command(args),
        Some("attribute") => super::keep_attribution::command(args),
        _ => Err("usage: keep_fit select|fit|attribute ...".into()),
    }
}

fn select_split(args: &[String]) -> Result<Value, String> {
    let path = |name: &str| flag(args, name).map(std::path::PathBuf::from);
    let rows = training_rows(&read_json(&path("--inventory")?)?)?;
    let sizes = flag(args, "--sizes")?.split(',').map(|size| size.parse::<usize>().map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
    let sizes: [usize; 3] = sizes.try_into().map_err(|_| "--sizes needs three parts")?;
    let cohort = read_json(&path("--refuse")?)?;
    let refused = cohort["records"].as_array().ok_or("cohort lacks records")?.iter()
        .filter_map(|record| record["line_sha256"].as_str().map(str::to_string)).collect::<BTreeSet<_>>();
    let selection = select(&rows, flag(args, "--seed")?, sizes, &refused)?;
    let by_hash = rows.iter().map(|row| (row.hash.as_str(), row)).collect::<BTreeMap<_, _>>();
    let part = |hashes: &[String]| hashes.iter().map(|hash| { let row = by_hash[hash.as_str()];
        json!({"hash": hash, "source": row.source, "language": row.language, "id": row.id}) }).collect::<Vec<_>>();
    let value = json!({"seed": flag(args, "--seed")?, "refused": refused.len(), "training_documents": rows.len(),
        "fit": part(&selection.fit), "stopping": part(&selection.stopping), "reporting": part(&selection.reporting)});
    append(&mut fresh(&path("--out")?)?, &value)?;
    Ok(json!({"kind": "selected", "fit": selection.fit.len(), "stopping": selection.stopping.len(), "reporting": selection.reporting.len()}))
}

/// What a keep command reads: the bundle, the pinned draw, the split's documents, the encoded
/// relation definitions (off the graph) and the devices.
pub(super) struct Inputs {
    pub source: std::path::PathBuf,
    pub bundle: super::checkpoint_bundle::Bundle,
    pub draw: KeepDraw,
    pub examples: Vec<ProductionExample>,
    /// Positions in `examples` of the split's `fit` and `stopping` parts (empty where not asked for).
    pub fit_documents: Vec<usize>,
    pub stopping_documents: Vec<usize>,
    pub over_length: Value,
    pub pad: u32,
    pub relations: Tensor<2>,
    pub plain_device: Device,
    pub batch: usize,
}

/// The inputs named by `--bundle`, `--inventory`, `--prepared`, `--split`, `--first` and `--batch` for the
/// listed split `parts` (`fit,stopping` or `stopping`), on the GPU device.
pub(super) fn inputs(args: &[String], parts: &str) -> Result<Inputs, String> {
    let path = |name: &str| flag(args, name).map(std::path::PathBuf::from);
    let count = |name: &str| flag(args, name)?.parse::<usize>().map_err(|e| format!("{name}: {e}"));
    let device = dre_core::gpu_device().autodiff();
    let plain_device = dre_core::gpu_device();
    let source = path("--bundle")?;
    let bundle = super::checkpoint_bundle::load_bundle(&source, &device).map_err(|e| e.to_string())?;
    let resume = bundle.validated_resume.as_ref().ok_or("the bundle has no training state")?;
    let limit = |key: &str| resume.recorded_options[key].as_u64().map(|v| v as usize).ok_or_else(|| format!("the bundle records no {key}"));
    let draw = KeepDraw { step: resume.next_step, rng_seed: resume.rng_seed, max_slots: limit("max_slots")?, max_calls: limit("max_calls")? };
    let batch = count("--batch")?.max(1);
    let split: Value = serde_json::from_slice(&std::fs::read(path("--split")?).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let inventory_path = path("--inventory")?;
    let inventory: Value = serde_json::from_slice(&std::fs::read(&inventory_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let rows = training_rows(&inventory)?;
    let first = args.iter().position(|arg| arg == "--first").map(|_| flag(args, "--first")).transpose()?;
    let parts = part_hashes(&split, parts, first)?;
    let hashes = parts.iter().map(|(_, hash)| hash.clone()).collect::<Vec<_>>();
    let (examples, over_length) = load_examples(&inventory_path, &rows, &hashes, &path("--prepared")?, &bundle.tokenizer, &bundle.config)?;
    // Documents over the encoder's limit are left out; the parts keep the split's order.
    let part_of = |part: &str| examples.iter().enumerate().filter(|(_, example)| {
        let hash = example.record.sha256();
        parts.iter().any(|(name, listed)| name == part && *listed == hash)
    }).map(|(index, _)| index).collect::<Vec<_>>();
    let (fit_documents, stopping_documents) = (part_of("fit"), part_of("stopping"));
    let pad = bundle.tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
    // The definitions do not change during the fit: encoded once, off the graph.
    let plain = bundle.model.valid();
    let relations = plain.encode_prepared_relations(
        &plain.prepare_relation_inventory(&bundle.tokenizer, &bundle.config.ontology.relations, &plain_device)?);
    drop(plain);
    Ok(Inputs { source, bundle, draw, examples, fit_documents, stopping_documents, over_length: json!(over_length), pad, relations, plain_device, batch })
}

fn fit_command(args: &[String]) -> Result<Value, String> {
    let path = |name: &str| flag(args, name).map(std::path::PathBuf::from);
    let count = |name: &str| flag(args, name)?.parse::<usize>().map_err(|e| format!("{name}: {e}"));
    let target = path("--out")?;
    if target.exists() { return Err(format!("{} exists; the copy needs a fresh directory", target.display())); }
    let slots_per_step = count("--slots")?;
    let Inputs { source, bundle, draw, examples, fit_documents, stopping_documents, over_length, pad, relations, plain_device, batch } =
        inputs(args, "fit,stopping")?;
    let batches = |documents: &[usize]| documents.chunks(batch).map(<[usize]>::to_vec).collect::<Vec<_>>();
    let mut log = std::fs::OpenOptions::new().create_new(true).append(true).open(path("--log")?)
        .map_err(|e| format!("{e} (the log must be fresh)"))?;
    append(&mut log, &json!({"kind": "fit_start", "bundle": source, "step": draw.step, "rng_seed": draw.rng_seed,
        "fit_documents": fit_documents.len(), "stopping_documents": stopping_documents.len(), "over_length": over_length,
        "documents_per_draw": batch, "slots_per_step": slots_per_step, "max_slots": draw.max_slots, "max_calls": draw.max_calls,
        "learning_rate": crate::config::GATE_LEARNING_RATE, "rate_factor": RATE_FACTOR, "rate_reductions": RATE_REDUCTIONS,
        "weight_decay": 0.0, "patience": PATIENCE,
        // The documents named by `recorded_by_document` in the pass lines.
        "stopping_document_identities": stopping_documents.iter().map(|&index| { let record = &examples[index].record;
            json!({"document": index, "source": record.source, "language": record.language, "id": record.id, "record_sha256": record.sha256()}) })
            .collect::<Vec<_>>(),
        "states": "own trajectories redrawn each pass under the network's current weights, each kept whole and replayed from the initial state; every pass's trajectories stay in the fit"}))?;
    let next = std::path::PathBuf::from(format!("{}.next", target.display()));
    let io = |error: std::io::Error| error.to_string();
    let save = |network: &KeepNetwork| -> Result<Value, String> {
        // Every other weight is the loaded one.
        let mut copy = bundle.model.clone();
        copy.denoiser.keep_network = network.clone();
        if next.exists() { std::fs::remove_dir_all(&next).map_err(io)?; }
        super::checkpoint_bundle::write_weights_copy(&source, &next, &copy).map_err(|e| e.to_string())?;
        if target.exists() { std::fs::remove_dir_all(&target).map_err(io)?; }
        std::fs::rename(&next, &target).map_err(io)?;
        let model_sha256 = super::checkpoint_bundle::checksum(&target.join(super::checkpoint_bundle::WEIGHTS_FILE)).map_err(|e| e.to_string())?;
        Ok(json!({"copy": target, "model_sha256": model_sha256}))
    };
    let passes = fit(bundle.model.clone(), &batches(&fit_documents), &batches(&stopping_documents), draw.step, slots_per_step, draw.rng_seed,
        |model, documents, step| microbatch_examples(model, &bundle.config, &examples, pad, &relations, &plain_device, draw, documents, step),
        save, |line| { eprintln!("{line}"); append(&mut log, &line) })?;
    let saved = passes.iter().rev().find_map(|pass| pass.get("saved"));
    let mut done = json!({"kind": "fit_complete", "saved": saved, "passes": passes.len() - 1});
    if saved.is_none() {
        done["message"] = json!("No fitted pass beat the starting network. No copy was written.");
    }
    append(&mut log, &done)?;
    Ok(done)
}

#[cfg(test)]
#[path = "keep_fit_tests.rs"]
mod tests;
