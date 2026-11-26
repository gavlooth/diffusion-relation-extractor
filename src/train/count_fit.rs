//! H096: the count network (pooled projections `count_document`, `count_slot`; `count_first`,
//! `count_second`, `count_output` giving one state vector scored against a fixed basis of m; the group
//! gates `count_gates`) fitted alone on states read from the trainer's own rollouts of trusted training documents.
//!
//! Reading runs the trainer's objective with `read_counts` (its own state construction, keys and
//! levels; forward branch at own probability 0, own branch at 1) and keeps every pre-opening state
//! the law decides at: the law's inputs (pooled states, the state scalars of `count_features`), n̂,
//! the prior slice and the trainer's count target under its coverage (`consistent_slots`). Given
//! those inputs the law depends only on the count network, so the fit takes many optimizer steps
//! over the kept states without another rollout. Each step drops pooled-projection units at
//! `POOLED_DROPOUT`; AdamW decays the weights. When the stopping part's mean NLL has not reached a new
//! minimum for `PATIENCE` passes, the fit restores the best pass and continues at a rate ×`RATE_FACTOR`,
//! at most `RATE_REDUCTIONS` times, then stops; it keeps the best pass and writes the fitted network
//! into a copy of the bundle (`checkpoint_bundle::write_weights_copy`), from which training resumes
//! as from the source. From branch count-node (a0743e25, `count_fit.rs`): the pass loop, seeded
//! order, patience stop and progress lines; its reading of the old count network is not used.
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use dre_relations::count_features::{COUNT_GROUPS, COUNT_SCALARS, COUNT_SCALAR_GROUPS, StateMeasures};
use dre_relations::triplet_head::{COUNT_POOLED_WIDTH, CountLawInput};
use dre_text::source::{sha256, sha256_hex};
use crate::RelationExtractor;
use crate::data::Record;
use super::production_data::{ProductionExample, TrustedFactInventory, TrustedFactSplit, prepare_example};
use super::production_loop::{CountState, triplet_objective};
use super::production_packing::PlannedMicrobatch;

/// Passes without a new minimum of the stopping part's mean NLL before the fit stops (count_fit, H065: Prechelt 1998, s = 3).
pub const PATIENCE: usize = 3;
/// States per optimizer step.
pub const BATCH: usize = 64;
/// The fit's own AdamW: starting rate, weight decay (the network group's), and a pass cap that only guards a non-stopping fit.
pub const LEARNING_RATE: f64 = 1e-3;
pub const WEIGHT_DECAY: f32 = 0.05;
pub const MAX_PASSES: usize = 200;
/// Reduce on plateau (H096, review F4): the rate falls ×0.1 at most twice before the fit stops.
pub const RATE_FACTOR: f64 = 0.1;
pub const RATE_REDUCTIONS: usize = 2;
/// The share of pooled-projection units zeroed (and the rest scaled by 1/(1 − p)) at each fit step
/// (judgement, H095: with about 1,000 fit states the pooled encodings otherwise let the network
/// memorise documents). The scalar inputs have no dropout (H096, review F3).
pub const POOLED_DROPOUT: f64 = 0.5;

/// The trusted training documents of the fit, split by document in a pinned order.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection { pub fit: Vec<String>, pub stopping: Vec<String>, pub reporting: Vec<String> }

/// One inventory row of the training split: canonical record hash (the hash the trainer matches), identity, and the raw record when the inventory carries it.
#[derive(Debug, Clone)]
pub struct TrustedRow { pub hash: String, pub listed_hash: String, pub source: String, pub language: String, pub id: String, pub record_json: Option<String> }

/// The inventory's training rows. Scoring rows are never returned.
pub fn training_rows(inventory: &Value) -> Result<Vec<TrustedRow>, String> {
    let rows = inventory["records"].as_array().ok_or("trusted inventory lacks records")?;
    let mut out = Vec::new();
    for row in rows {
        let text = |key: &str| row[key].as_str().map(str::to_string).ok_or_else(|| format!("trusted inventory row lacks {key}"));
        match row["split"].as_str() {
            Some("training") => {}
            Some("scoring") => continue,
            other => return Err(format!("trusted inventory row has split {other:?}")),
        }
        let listed_hash = text("record_sha256")?;
        let record_json = row["record_json"].as_str().map(str::to_string);
        let hash = match &record_json {
            Some(raw) => serde_json::from_str::<Record>(raw).map_err(|e| format!("trusted original record: {e}"))?.sha256(),
            None => listed_hash.clone(),
        };
        out.push(TrustedRow { hash, listed_hash, source: text("source")?, language: text("language")?, id: text("id")?, record_json });
    }
    Ok(out)
}

/// The pinned order (sha256 of `seed:hash`), split into parts of `sizes` = [fit, stopping, reporting].
/// Refuses any document whose listed or canonical hash is in `refused` (the validation cohort).
pub fn select(rows: &[TrustedRow], seed: &str, sizes: [usize; 3], refused: &BTreeSet<String>) -> Result<Selection, String> {
    if let Some(row) = rows.iter().find(|row| refused.contains(&row.hash) || refused.contains(&row.listed_hash)) {
        return Err(format!("{} ({}) is a refused document in the training split", row.id, row.hash));
    }
    let mut ordered = rows.iter().map(|row| (sha256_hex(&sha256(format!("{seed}:{}", row.hash).as_bytes())), row.hash.clone())).collect::<Vec<_>>();
    ordered.sort();
    ordered.dedup_by(|a, b| a.1 == b.1);
    let total = sizes.iter().sum::<usize>();
    if ordered.len() < total { return Err(format!("{} training documents, {total} asked", ordered.len())); }
    let mut hashes = ordered.into_iter().map(|(_, hash)| hash);
    let mut take = |count: usize| hashes.by_ref().take(count).collect::<Vec<_>>();
    Ok(Selection { fit: take(sizes[0]), stopping: take(sizes[1]), reporting: take(sizes[2]) })
}

/// The selected documents as the trainer's examples (prepared as the loader prepares them, trusted
/// facts attached from the inventory), in the order of `hashes`; documents over the encoder's
/// token limit are returned by hash beside them.
pub fn load_examples(inventory_path: &Path, rows: &[TrustedRow], hashes: &[String], prepared_root: &Path,
    tokenizer: &dre_text::SentencePieceTokenizer, config: &crate::RelationExtractorConfig) -> Result<(Vec<ProductionExample>, Vec<String>), String> {
    let inventory = TrustedFactInventory::load(inventory_path, &config.ontology)?;
    let labels = crate::schema_domain::native_label_indices(&config.ontology)?;
    let by_hash = rows.iter().map(|row| (row.hash.as_str(), row)).collect::<BTreeMap<_, _>>();
    let mut records = BTreeMap::<String, Record>::new();
    let mut wanted = BTreeMap::<(String, String), BTreeSet<String>>::new();
    for hash in hashes {
        let row = by_hash.get(hash.as_str()).ok_or_else(|| format!("{hash} is not a trusted training document"))?;
        match &row.record_json {
            Some(raw) => { records.insert(hash.clone(), serde_json::from_str(raw).map_err(|e| format!("{}: {e}", row.id))?); }
            None => { wanted.entry((row.source.clone(), row.language.clone())).or_default().insert(hash.clone()); }
        }
    }
    for ((source, language), needed) in &wanted {
        let path = prepared_root.join(source).join(language).join("train.jsonl");
        let file = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        for line in std::io::BufReader::new(file).lines() {
            let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
            let record: Record = serde_json::from_str(&line).map_err(|e| format!("{}: {e}", path.display()))?;
            let hash = record.sha256();
            if needed.contains(&hash) { records.insert(hash, record); }
        }
    }
    let mut examples = Vec::with_capacity(hashes.len());
    let mut over_length = Vec::new();
    for hash in hashes {
        let record = records.remove(hash).ok_or_else(|| format!("trusted training document {hash} is in no prepared shard"))?;
        match prepare_example(record, tokenizer, &labels, config.train.max_document_tokens)? {
            Some(mut example) => {
                inventory.apply(&mut example, TrustedFactSplit::Training)?;
                if example.trusted_facts.is_none() { return Err(format!("{hash}: no trusted facts attached")); }
                examples.push(example);
            }
            None => over_length.push(hash.clone()),
        }
    }
    Ok((examples, over_length))
}

/// How one read draws its states: the trainer's key (`step`, `rng_seed`), the branch, and the limits.
#[derive(Debug, Clone, Copy)]
pub struct ReadDraw { pub step: usize, pub rng_seed: u64, pub own: bool, pub max_slots: usize, pub max_calls: usize, pub documents_per_batch: usize }

/// The read's microbatches: documents in order, grouped by their call cap (`caps[i]` exposure calls
/// at most, so `max_calls = cap + 1`; `None` keeps the draw's `max_calls`), at most
/// `documents_per_batch` per microbatch. Returns `(documents, max_calls)` per microbatch.
pub(crate) fn read_plan(caps: &[Option<usize>], draw: ReadDraw) -> Vec<(Vec<usize>, usize)> {
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for (index, cap) in caps.iter().enumerate() {
        groups.entry(cap.map_or(draw.max_calls, |cap| (cap + 1).min(draw.max_calls))).or_default().push(index);
    }
    groups.into_iter().rev().flat_map(|(max_calls, documents)| documents.chunks(draw.documents_per_batch.max(1))
        .map(|chunk| (chunk.to_vec(), max_calls)).collect::<Vec<_>>()).collect()
}

/// Every pre-opening state of `examples` under `draw`, microbatch by microbatch (`read_plan`):
/// `objective` reads one microbatch (documents, max_calls), and `sink` gets its states and one
/// progress line before the next microbatch starts, so a stopped read keeps what it read.
pub(crate) fn read_states(examples: usize, caps: &[Option<usize>], draw: ReadDraw,
    mut objective: impl FnMut(&[usize], usize) -> Result<Vec<CountState>, String>,
    mut sink: impl FnMut(Vec<CountState>, Value) -> Result<(), String>) -> Result<usize, String> {
    let started = Instant::now();
    let (mut total, mut done) = (0usize, 0usize);
    for (batch, (documents, max_calls)) in read_plan(caps, draw).into_iter().enumerate() {
        let states = objective(&documents, max_calls)?;
        total += states.len(); done += documents.len();
        let progress = json!({"kind": "read_progress", "batch": batch, "documents": documents.len(), "max_calls": max_calls,
            "documents_done": done, "documents_total": examples, "states": states.len(), "states_total": total,
            "seconds": started.elapsed().as_secs_f64()});
        sink(states, progress)?;
    }
    Ok(total)
}

/// One microbatch of the trainer's objective with the reader on: one document per row.
#[allow(clippy::too_many_arguments)]
fn read_microbatch(model: &RelationExtractor, config: &crate::RelationExtractorConfig, examples: &[ProductionExample], pad: u32,
    relation_inventory: &crate::model::PreparedRelationInventory, device: &Device, draw: ReadDraw, documents: &[usize], max_calls: usize)
    -> Result<Vec<CountState>, String> {
    let physical = PlannedMicrobatch { placement: documents.iter().map(|&index| vec![index]).collect(),
        tokens: documents.iter().map(|&index| examples[index].tokenized.len()).max().unwrap_or(0),
        slots_per_row: draw.max_slots, oversized_document: false };
    Ok(triplet_objective(model, config, examples, &physical, draw.max_slots, max_calls,
        if draw.own { 1.0 } else { 0.0 }, draw.step, draw.rng_seed, 0, pad, relation_inventory, device, true)?.count_states)
}

/// The law's inputs of kept states, on `device`.
fn law_inputs(states: &[&CountState], device: &Device) -> Vec<CountLawInput> {
    states.iter().map(|state| CountLawInput { row: 0, document: 0, n_hat: state.n_hat, empty_mass: state.empty_mass,
        filled: (state.slots as f64 - state.empty_mass).max(0.0),
        max_slots: state.max_slots, slots: state.slots, slot_empty: Vec::new(), measures: state.measures, change: state.change,
        scalars: state.scalars.clone(), prior_log_masses: state.prior_log_masses.clone(),
        pooled: Tensor::from_data(TensorData::new(state.pooled.clone(), [1, state.pooled.len()]), device) }).collect()
}

/// The inverted dropout mask of one step on the pooled projections `[B, 2 COUNT_POOLED_WIDTH]`, drawn from `rng`.
fn pooled_dropout(rows: usize, rng: &mut StdRng, device: &Device) -> Tensor<2> {
    use rand::Rng;
    let width = 2 * COUNT_POOLED_WIDTH;
    let values = (0..rows * width).map(|_| if rng.random::<f64>() < 1.0 - POOLED_DROPOUT { (1.0 / (1.0 - POOLED_DROPOUT)) as f32 } else { 0.0 }).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, [rows, width]), device)
}

/// −log q(target) of each state `[B]` (every state has a target), with the fit's dropout mask.
fn state_nll(model: &RelationExtractor, states: &[&CountState], pooled_mask: Option<Tensor<2>>, device: &Device) -> Tensor<1> {
    let law = model.denoiser.count_log_probabilities_masked(&law_inputs(states, device), device, pooled_mask);
    let targets = Tensor::<1, Int>::from_data(TensorData::new(states.iter().map(|state| state.target.expect("fitted states have targets") as i32)
        .collect::<Vec<_>>(), [states.len()]), device);
    law.gather(1, targets.reshape([states.len(), 1])).reshape([states.len()]).neg()
}

/// Information only: each scalar group's gate σ(g); the L2 norm of `count_first`'s weights from each
/// scalar input (`scalar_rows`), each scalar group, the two pooled projections and ln(1+n̂).
pub(crate) fn input_groups(model: &RelationExtractor) -> Value {
    let weight = model.denoiser.count_first.weight.val().into_data().try_to_vec_as::<f32>().expect("count_first readback");
    let [inputs, width] = model.denoiser.count_first.weight.dims();
    let norm = |rows: &mut dyn Iterator<Item = usize>| rows.map(|row| weight[row * width..(row + 1) * width].iter().map(|w| f64::from(*w).powi(2)).sum::<f64>()).sum::<f64>().sqrt();
    let scalars = inputs - COUNT_SCALARS;
    let gates = model.denoiser.count_gates.val().into_data().try_to_vec_as::<f32>().expect("count_gates readback");
    let gate = |group: usize| 1.0 / (1.0 + (-f64::from(gates[group])).exp());
    let groups = (0..COUNT_GROUPS).map(|group| json!({"group": group, "gate": gate(group),
        "weight_norm": norm(&mut (0..COUNT_SCALARS).filter(|&k| COUNT_SCALAR_GROUPS[k] == group).map(|k| scalars + k))})).collect::<Vec<_>>();
    let rows = (0..COUNT_SCALARS).map(|k| norm(&mut std::iter::once(scalars + k))).collect::<Vec<_>>();
    json!({"scalar_groups": groups, "scalar_rows": rows, "document_projection_weight_norm": norm(&mut (0..COUNT_POOLED_WIDTH)),
        "slot_projection_weight_norm": norm(&mut (COUNT_POOLED_WIDTH..2 * COUNT_POOLED_WIDTH)), "n_hat_weight_norm": norm(&mut (scalars - 1..scalars))})
}

/// The law `log q(m)` of each state on its support, read back (no backward follows).
pub(crate) fn state_laws(model: &RelationExtractor, states: &[&CountState], device: &Device) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(states.len());
    for part in states.chunks(BATCH) {
        let width = part.iter().map(|state| state.prior_log_masses.len()).max().unwrap_or(0);
        let values = model.denoiser.count_log_probabilities(&law_inputs(part, device), device).detach()
            .into_data().try_to_vec_as::<f32>().expect("count law readback");
        for (row, state) in part.iter().enumerate() {
            out.push(values[row * width..row * width + state.prior_log_masses.len()].iter().map(|&value| f64::from(value)).collect());
        }
    }
    out
}

/// The zero-residual law: the prior slice normalized.
pub(crate) fn prior_law(state: &CountState) -> Vec<f64> {
    let top = state.prior_log_masses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = state.prior_log_masses.iter().map(|mass| (mass - top).exp()).sum::<f64>().ln() + top;
    state.prior_log_masses.iter().map(|mass| mass - total).collect()
}

/// P(m = 0), expected missing, and against `target` the NLL and the ranked probability score.
pub fn law_summary(log_law: &[f64], target: Option<usize>) -> Value {
    let probabilities = log_law.iter().map(|value| value.exp()).collect::<Vec<_>>();
    let mean = probabilities.iter().enumerate().map(|(m, p)| m as f64 * p).sum::<f64>();
    let (nll, rps) = match target {
        Some(target) => {
            let mut cumulative = 0.0;
            let rps = probabilities.iter().enumerate().map(|(k, p)| { cumulative += p; let step = if target <= k { 1.0 } else { 0.0 }; (cumulative - step).powi(2) }).sum::<f64>();
            (Some(-log_law[target]), Some(rps))
        }
        None => (None, None),
    };
    json!({"p0": probabilities.first().copied().unwrap_or(0.0), "mean": mean, "nll": nll, "rps": rps})
}

/// Mean NLL of `states` under the model, off the graph.
pub(crate) fn mean_nll(model: &RelationExtractor, states: &[&CountState], device: &Device) -> f64 {
    let laws = state_laws(model, states, device);
    laws.iter().zip(states).map(|(law, state)| -law[state.target.expect("fitted states have targets")]).sum::<f64>() / states.len().max(1) as f64
}

/// Fits the count network of `model` (pooled projections, three layers and group gates, on the
/// autodiff `device`) on `fit`, stopping on `stopping`, from the network's initial values under
/// `seed` (zero pooled projections and output: the prior), reducing the rate on plateau; returns the
/// model with the best pass's network and one line per pass.
pub(crate) fn fit(mut model: RelationExtractor, fit: &[&CountState], stopping: &[&CountState], seed: u64, device: &Device,
    mut report: impl FnMut(Value) -> Result<(), String>) -> Result<(RelationExtractor, Vec<Value>), String> {
    if fit.is_empty() || stopping.is_empty() { return Err("the count fit needs fit and stopping states".into()); }
    if fit.iter().chain(stopping).any(|state| state.target.is_none()) { return Err("the count fit reads only states with a count target".into()); }
    device.seed(seed);
    model.denoiser.reset_count_network(device);
    let mut optimizer = AdamWConfig::new().with_weight_decay(WEIGHT_DECAY).init();
    let started = Instant::now();
    let layers = |model: &RelationExtractor| { let d = &model.denoiser; (d.count_document.clone(), d.count_slot.clone(),
        d.count_first.clone(), d.count_second.clone(), d.count_output.clone(), d.count_gates.clone()) };
    let (fit_nll, stop_nll) = (mean_nll(&model, fit, device), mean_nll(&model, stopping, device));
    let mut best = (stop_nll, 0usize, layers(&model));
    let mut passes = vec![json!({"kind": "fit_pass", "pass": 0, "steps": 0, "fit_nll": fit_nll, "stopping_nll": stop_nll, "best": true, "seconds": started.elapsed().as_secs_f64()})];
    report(passes[0].clone())?;
    let (mut steps, mut since, mut rate, mut reductions) = (0usize, 0usize, LEARNING_RATE, 0usize);
    let mut order = (0..fit.len()).collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(seed);
    while passes.len() <= MAX_PASSES {
        if since >= PATIENCE {
            if reductions == RATE_REDUCTIONS { break; }
            // Plateau: continue from the best pass at a lower rate.
            let (document, slot, first, second, output, gates) = best.2.clone();
            let d = &mut model.denoiser;
            (d.count_document, d.count_slot, d.count_first, d.count_second, d.count_output, d.count_gates) = (document, slot, first, second, output, gates);
            rate *= RATE_FACTOR; reductions += 1; since = 0;
            report(json!({"kind": "fit_rate", "pass": passes.len() - 1, "from_pass": best.1, "learning_rate": rate}))?;
        }
        order.shuffle(&mut rng);
        for indices in order.chunks(BATCH) {
            let part = indices.iter().map(|&index| fit[index]).collect::<Vec<_>>();
            let mask = pooled_dropout(part.len(), &mut rng, device);
            let loss = state_nll(&model, &part, Some(mask), device).mean();
            let gradients = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(rate, model, gradients);
            steps += 1;
        }
        let (fit_nll, stop_nll) = (mean_nll(&model, fit, device), mean_nll(&model, stopping, device));
        if !fit_nll.is_finite() || !stop_nll.is_finite() { return Err(format!("non-finite count fit loss after pass {}", passes.len())); }
        let improved = stop_nll < best.0;
        if improved { best = (stop_nll, passes.len(), layers(&model)); since = 0; } else { since += 1; }
        let pass = json!({"kind": "fit_pass", "pass": passes.len(), "steps": steps, "learning_rate": rate, "fit_nll": fit_nll, "stopping_nll": stop_nll,
            "best": improved, "seconds": started.elapsed().as_secs_f64()});
        report(pass.clone())?;
        passes.push(pass);
    }
    let (_, chosen, (document, slot, first, second, output, gates)) = best;
    let d = &mut model.denoiser;
    (d.count_document, d.count_slot, d.count_first, d.count_second, d.count_output, d.count_gates) = (document, slot, first, second, output, gates);
    report(json!({"kind": "fit_chosen", "pass": chosen, "passes": passes.len() - 1, "stopping_nll": best.0,
        "input_groups": input_groups(&model)}))?;
    Ok((model, passes))
}

/// One kept state as a JSON line: identity, draw, coverage, target, the law of `model` and the
/// zero-residual law; with `pooled` the law's inputs for a later fit.
pub(crate) fn state_line(state: &CountState, example: &ProductionExample, part: &str, law: &[f64], pooled: bool) -> Value {
    let mut line = json!({"kind": "count_state", "part": part, "id": example.record.id, "source": example.record.source,
        "language": example.record.language, "record_sha256": example.record.sha256(), "branch": if state.own { "own" } else { "forward" },
        "key": state.key, "call": state.call, "level": state.level, "slots": state.slots, "gold": state.gold,
        "slots_minus_gold": state.slots as i64 - state.gold as i64, "n_hat": state.n_hat, "empty_mass": state.empty_mass,
        "max_slots": state.max_slots, "support": state.prior_log_masses.len(), "covered": state.covered,
        "revealed_covered": state.revealed_covered, "target": state.target, "beyond_capacity": state.beyond_capacity,
        "measures": measures_json(&state.measures), "change": measures_json(&state.change), "scalars": state.scalars,
        "law": law_summary(law, state.target), "prior": law_summary(&prior_law(state), state.target)});
    if pooled {
        line["pooled"] = json!(state.pooled);
        line["prior_log_masses"] = json!(state.prior_log_masses);
    }
    line
}

/// The state measures (H095, `count_features::state_measures`) of a state line; noise level and call stand beside them.
fn measures_json(measures: &StateMeasures) -> Value {
    json!({"answer_slots": measures.answer_slots, "answer_expected": measures.answer_expected, "opened": measures.opened,
        "opened_expected": measures.opened_expected, "duplicates": measures.duplicates, "resolved": measures.resolved,
        "unresolved": measures.unresolved, "slots": measures.slots, "empty_mass": measures.empty_mass})
}
fn measures_of(value: &Value) -> StateMeasures {
    let get = |key: &str| value[key].as_f64().unwrap_or(0.0);
    StateMeasures { answer_slots: get("answer_slots"), answer_expected: get("answer_expected"), opened: get("opened"),
        opened_expected: get("opened_expected"), duplicates: get("duplicates"), resolved: get("resolved"),
        unresolved: get("unresolved"), slots: get("slots"), empty_mass: get("empty_mass") }
}

/// A state written by `state_line` with its inputs.
fn state_of(line: &Value) -> Result<CountState, String> {
    let number = |key: &str| line[key].as_u64().map(|v| v as usize).ok_or_else(|| format!("state line lacks {key}"));
    Ok(CountState { example: 0, key: line["key"].as_u64().unwrap_or(0), own: line["branch"] == "own", call: number("call")?,
        level: line["level"].as_f64().unwrap_or(0.0), slots: number("slots")?, n_hat: number("n_hat")?,
        empty_mass: line["empty_mass"].as_f64().unwrap_or(0.0), max_slots: number("max_slots")?,
        pooled: serde_json::from_value(line["pooled"].clone()).map_err(|e| e.to_string())?,
        prior_log_masses: serde_json::from_value(line["prior_log_masses"].clone()).map_err(|e| e.to_string())?,
        gold: number("gold")?, covered: number("covered")?, revealed_covered: number("revealed_covered")?,
        target: line["target"].as_u64().map(|v| v as usize), beyond_capacity: line["beyond_capacity"].as_bool().unwrap_or(false),
        measures: measures_of(&line["measures"]), change: measures_of(&line["change"]),
        scalars: serde_json::from_value(line["scalars"].clone()).map_err(|e| e.to_string())? })
}

/// The `count_state` lines of a read file.
fn state_lines(path: &Path) -> Result<Vec<Value>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = Vec::new();
    for line in std::io::BufReader::new(file).lines() {
        let line: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        if line["kind"] == "count_state" { lines.push(line); }
    }
    Ok(lines)
}

/// States written by `state_line` with their inputs, read back for a fit.
pub(crate) fn read_state_lines(path: &Path, part: &str) -> Result<Vec<CountState>, String> {
    state_lines(path)?.iter().filter(|line| line["part"] == part && !line["pooled"].is_null()).map(state_of).collect()
}

/// `(part, hash)` of the split's documents in `parts` (comma-separated), each part cut to its first
/// `first` documents when given (`fit=80,stopping=30`): a prefix of the pinned order, never crossing parts.
pub(crate) fn part_hashes(split: &Value, parts: &str, first: Option<&str>) -> Result<Vec<(String, String)>, String> {
    let mut limits = BTreeMap::new();
    for item in first.into_iter().flat_map(|first| first.split(',')) {
        let (part, count) = item.split_once('=').ok_or_else(|| format!("--first item {item} is not part=N"))?;
        limits.insert(part.to_string(), count.parse::<usize>().map_err(|e| format!("--first {item}: {e}"))?);
    }
    let mut out = Vec::new();
    for part in parts.split(',') {
        let entries = split[part].as_array().ok_or_else(|| format!("split lacks part {part}"))?;
        let take = limits.get(part).copied().unwrap_or(entries.len());
        if take > entries.len() { return Err(format!("part {part} holds {} documents, {take} asked", entries.len())); }
        for entry in &entries[..take] {
            out.push((part.to_string(), entry["hash"].as_str().ok_or("split entry lacks hash")?.to_string()));
        }
    }
    Ok(out)
}

/// Exposure calls each document's own rollout took in an earlier read (its last state's call), by record hash.
pub(crate) fn rollout_calls(lines: &[Value]) -> BTreeMap<String, usize> {
    let mut calls = BTreeMap::<String, usize>::new();
    for line in lines.iter().filter(|line| line["branch"] == "own") {
        if let (Some(hash), Some(call)) = (line["record_sha256"].as_str(), line["call"].as_u64()) {
            let entry = calls.entry(hash.to_string()).or_default();
            *entry = (*entry).max(call as usize);
        }
    }
    calls
}

/// Appends one JSON line and flushes.
pub fn append(file: &mut std::fs::File, value: &Value) -> Result<(), String> {
    writeln!(file, "{value}").and_then(|()| file.flush()).map_err(|e| e.to_string())
}

/// Key set `k` draws at the trainer's step `next_step + 1_000_000 k`: key set A (0) is the draw
/// the next update would make, key set B (1) a disjoint one.
pub const KEY_SET_STRIDE: usize = 1_000_000;

fn flag<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    args.iter().position(|arg| arg == name).and_then(|index| args.get(index + 1)).map(String::as_str)
        .ok_or_else(|| format!("missing {name}"))
}

fn read_json(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| format!("{}: {e}", path.display()))
}

fn fresh(path: &Path) -> Result<std::fs::File, String> {
    std::fs::OpenOptions::new().create_new(true).append(true).open(path).map_err(|e| format!("{}: {e} (outputs must be fresh)", path.display()))
}

/// The `count_fit` binary:
/// - `select --inventory P --seed S --sizes F,S,R --refuse COHORT --out SPLIT`
/// - `read --bundle DIR --inventory P --prepared ROOT --split SPLIT --parts a,b [--first a=N,b=M] --branch own|forward
///   --key-set A|B --batch N [--call-caps READ --cap per-document|largest] --out STATES`
/// - `fit --bundle DIR --states A[,B] --seed N --out COPY --log LOG`
/// - `law --bundle DIR --states STATES --part P --out STATES`: the bundle's law on kept states (their inputs written)
pub fn command(args: &[String]) -> Result<Value, String> {
    let path = |name: &str| flag(args, name).map(std::path::PathBuf::from);
    match args.first().map(String::as_str) {
        Some("select") => {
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
        Some("read") => {
            let device = dre_core::gpu_device();
            let bundle = super::checkpoint_bundle::load_bundle(&path("--bundle")?, &device).map_err(|e| e.to_string())?;
            let resume = bundle.validated_resume.as_ref().ok_or("the bundle has no training state")?;
            let limit = |key: &str| resume.recorded_options[key].as_u64().map(|v| v as usize).ok_or_else(|| format!("the bundle records no {key}"));
            let key_set = match flag(args, "--key-set")? { "A" => 0, "B" => 1, other => return Err(format!("key set {other}")) };
            let draw = ReadDraw { step: resume.next_step + KEY_SET_STRIDE * key_set, rng_seed: resume.rng_seed,
                own: match flag(args, "--branch")? { "own" => true, "forward" => false, other => return Err(format!("branch {other}")) },
                max_slots: limit("max_slots")?, max_calls: limit("max_calls")?,
                documents_per_batch: flag(args, "--batch")?.parse().map_err(|e| format!("--batch: {e}"))? };
            let split = read_json(&path("--split")?)?;
            let inventory_path = path("--inventory")?;
            let rows = training_rows(&read_json(&inventory_path)?)?;
            let first = args.iter().position(|arg| arg == "--first").map(|_| flag(args, "--first")).transpose()?;
            let parts = part_hashes(&split, flag(args, "--parts")?, first)?;
            let hashes = parts.iter().map(|(_, hash)| hash.clone()).collect::<Vec<_>>();
            let (examples, over_length) = load_examples(&inventory_path, &rows, &hashes, &path("--prepared")?, &bundle.tokenizer, &bundle.config)?;
            let part_of = parts.iter().map(|(part, hash)| (hash.as_str(), part.as_str())).collect::<BTreeMap<_, _>>();
            // Call caps from an earlier read: each document at its own count, or every document at the largest.
            let caps = match args.iter().position(|arg| arg == "--call-caps") {
                None => vec![None; examples.len()],
                Some(_) => {
                    let calls = rollout_calls(&state_lines(&path("--call-caps")?)?);
                    match flag(args, "--cap")? {
                        "per-document" => examples.iter().map(|example| calls.get(&example.record.sha256()).copied()
                            .ok_or_else(|| format!("{} has no earlier own rollout", example.record.id)).map(Some)).collect::<Result<Vec<_>, _>>()?,
                        "largest" => vec![Some(calls.values().copied().max().ok_or("the earlier read has no own rollout")?); examples.len()],
                        other => return Err(format!("--cap {other}")),
                    }
                }
            };
            let pad = bundle.tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
            let relation_inventory = bundle.model.prepare_relation_inventory(&bundle.tokenizer, &bundle.config.ontology.relations, &device)?;
            let mut out = fresh(&path("--out")?)?;
            append(&mut out, &json!({"kind": "read_start", "bundle": bundle.dir, "step": resume.next_step, "draw_step": draw.step,
                "rng_seed": draw.rng_seed, "branch": flag(args, "--branch")?, "key_set": flag(args, "--key-set")?, "documents": examples.len(),
                "over_length": over_length, "max_slots": draw.max_slots, "max_calls": draw.max_calls, "caps": caps}))?;
            let started = Instant::now();
            let total = read_states(examples.len(), &caps, draw,
                |documents, max_calls| read_microbatch(&bundle.model, &bundle.config, &examples, pad, &relation_inventory, &device, draw, documents, max_calls),
                |states, progress| {
                    let laws = state_laws(&bundle.model, &states.iter().collect::<Vec<_>>(), &device);
                    for (state, law) in states.iter().zip(&laws) {
                        let example = &examples[state.example];
                        let part = part_of[example.record.sha256().as_str()];
                        append(&mut out, &state_line(state, example, part, law, !state.own || part != "reporting"))?;
                    }
                    eprintln!("{progress}"); append(&mut out, &progress)
                })?;
            let summary = json!({"kind": "read_complete", "documents": examples.len(), "states": total,
                "seconds": started.elapsed().as_secs_f64(), "cuda_memory": super::production_memory::cuda_memory_snapshot()});
            append(&mut out, &summary)?;
            Ok(summary)
        }
        Some("law") => {
            let device = dre_core::gpu_device();
            let bundle = super::checkpoint_bundle::load_bundle(&path("--bundle")?, &device).map_err(|e| e.to_string())?;
            let part = flag(args, "--part")?;
            let lines = state_lines(&path("--states")?)?.into_iter().filter(|line| line["part"] == part && !line["pooled"].is_null()).collect::<Vec<_>>();
            let states = lines.iter().map(state_of).collect::<Result<Vec<_>, _>>()?;
            let laws = state_laws(&bundle.model, &states.iter().collect::<Vec<_>>(), &device);
            let mut out = fresh(&path("--out")?)?;
            for ((line, state), law) in lines.iter().zip(&states).zip(&laws) {
                let mut line = line.clone();
                line["law"] = law_summary(law, state.target);
                line["law_bundle"] = json!(bundle.dir);
                append(&mut out, &line)?;
            }
            let summary = json!({"kind": "law_complete", "bundle": bundle.dir, "part": part, "states": states.len()});
            append(&mut out, &summary)?;
            Ok(summary)
        }
        Some("fit") => {
            let device = dre_core::gpu_device().autodiff();
            let source = path("--bundle")?;
            let bundle = super::checkpoint_bundle::load_bundle(&source, &device).map_err(|e| e.to_string())?;
            let mut fit_states = Vec::new();
            let mut stopping_states = Vec::new();
            for file in flag(args, "--states")?.split(',') {
                fit_states.extend(read_state_lines(Path::new(file), "fit")?);
                stopping_states.extend(read_state_lines(Path::new(file), "stopping")?);
            }
            let fit_part = fit_states.iter().filter(|state| state.target.is_some()).collect::<Vec<_>>();
            let stopping_part = stopping_states.iter().filter(|state| state.target.is_some()).collect::<Vec<_>>();
            let mut log = fresh(&path("--log")?)?;
            let seed = flag(args, "--seed")?.parse::<u64>().map_err(|e| format!("--seed: {e}"))?;
            append(&mut log, &json!({"kind": "fit_start", "bundle": source, "fit_states": fit_part.len(), "stopping_states": stopping_part.len(),
                "seed": seed, "learning_rate": LEARNING_RATE, "rate_factor": RATE_FACTOR, "rate_reductions": RATE_REDUCTIONS, "weight_decay": WEIGHT_DECAY,
                "pooled_dropout": POOLED_DROPOUT, "pooled_projection_width": COUNT_POOLED_WIDTH, "batch": BATCH,
                "patience": PATIENCE, "start": "fresh count network under the seed (zero pooled projections, output and gates)"}))?;
            let (model, passes) = fit(bundle.model, &fit_part, &stopping_part, seed, &device, |line| { eprintln!("{line}"); append(&mut log, &line) })?;
            let target = path("--out")?;
            super::checkpoint_bundle::write_weights_copy(&source, &target, &model).map_err(|e| e.to_string())?;
            let model_sha256 = super::checkpoint_bundle::checksum(&target.join(super::checkpoint_bundle::WEIGHTS_FILE)).map_err(|e| e.to_string())?;
            let done = json!({"kind": "fit_complete", "copy": target, "model_sha256": model_sha256, "passes": passes.len() - 1});
            append(&mut log, &done)?;
            Ok(done)
        }
        Some("reset") => {
            // H112: the bundle with its count network at the initial values under the seed
            // (reset_count_network: zero pooled projections, output layer and gates, so the residual
            // is exactly zero), every other tensor checked byte-identical to the source's.
            let device = burn::prelude::Device::ndarray().autodiff();
            let source = path("--bundle")?;
            let target = path("--out")?;
            let seed = flag(args, "--seed")?.parse::<u64>().map_err(|e| format!("--seed: {e}"))?;
            let mut model = super::checkpoint_bundle::load_bundle(&source, &device).map_err(|e| e.to_string())?.model;
            device.seed(seed);
            model.denoiser.reset_count_network(&device);
            super::checkpoint_bundle::write_weights_copy(&source, &target, &model).map_err(|e| e.to_string())?;
            reset_check(&source, &target, seed)
        }
        _ => Err("usage: count_fit select|read|fit|reset ...".into()),
    }
}

/// H112: checks the reset copy `target` of `source`. Every tensor outside the count network is
/// byte-identical to the source's; the count network's pooled projections, output layer and gates
/// are zero, so the count residual is exactly zero: on a batch of inputs with a flat baseline the
/// law loaded from the copy is exactly flat on each row's support. Returns the copy's model,
/// config and manifest sha256 for the look's pins.
fn reset_check(source: &Path, target: &Path, seed: u64) -> Result<Value, String> {
    use burn::store::burn_pack::Reader;
    use super::checkpoint_bundle::{CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, checksum};
    const ZERO_AFTER_RESET: [&str; 4] = ["denoiser.count_document.", "denoiser.count_slot.", "denoiser.count_output.", "denoiser.count_gates"];
    let tensors = |dir: &Path| Reader::from_file_exact(dir.join(WEIGHTS_FILE)).and_then(Reader::into_tensors).map_err(|e| e.to_string());
    let (old, new) = (tensors(source)?, tensors(target)?);
    if old.len() != new.len() { return Err("the copy's tensor inventory differs from the source's".into()); }
    let old = old.iter().map(|tensor| (tensor.name.clone(), tensor)).collect::<BTreeMap<_, _>>();
    let (mut identical, mut count) = (0usize, Vec::new());
    for tensor in &new {
        let bytes = tensor.to_bytes().map_err(|e| e.to_string())?;
        let before = old.get(&tensor.name).ok_or_else(|| format!("the source lacks {}", tensor.name))?.to_bytes().map_err(|e| e.to_string())?;
        let (bytes, before): (&[u8], &[u8]) = (&bytes, &before);
        if tensor.name.starts_with("denoiser.count_") {
            let zero = bytes.iter().all(|&byte| byte == 0);
            if !zero && ZERO_AFTER_RESET.iter().any(|prefix| tensor.name.starts_with(prefix)) {
                return Err(format!("{} is not zero after the reset", tensor.name));
            }
            count.push(json!({"name": tensor.name, "zero": zero, "payload_sha256": sha256_hex(&sha256(bytes))}));
        } else {
            if bytes != before { return Err(format!("{} differs from the source", tensor.name)); }
            identical += 1;
        }
    }
    let device = burn::prelude::Device::ndarray();
    let bundle = super::checkpoint_bundle::load_bundle(target, &device).map_err(|e| e.to_string())?;
    let width = 2 * bundle.config.denoiser.hidden;
    let rows = 8usize;
    let inputs = (0..rows).map(|row| CountLawInput { row: 0, document: 0, n_hat: 3 * row, empty_mass: 0.5 * row as f64,
        filled: 2.7 * row as f64, max_slots: 256, slots: 3 * row, slot_empty: Vec::new(), measures: Default::default(), change: Default::default(),
        scalars: (0..dre_relations::count_features::COUNT_SCALARS).map(|i| ((i * 7 + row * 13) % 11) as f32 / 5.0 - 1.0).collect(),
        prior_log_masses: vec![0.0; 1 + 5 * row],
        pooled: Tensor::from_data(TensorData::new((0..width).map(|i| ((i * 31 + row * 17) % 23) as f32 / 7.0 - 1.5).collect::<Vec<_>>(), [1, width]), &device) })
        .collect::<Vec<_>>();
    let support = inputs.iter().map(|input| input.prior_log_masses.len()).max().unwrap_or(0);
    let law = bundle.model.denoiser.count_log_probabilities(&inputs, &device).into_data().convert::<f32>().to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
    for (row, input) in inputs.iter().enumerate() {
        let values = &law[row * support..row * support + input.prior_log_masses.len()];
        if values.iter().any(|value| value.to_bits() != values[0].to_bits()) { return Err(format!("the reset law is not flat on row {row}: the residual is not zero")); }
    }
    Ok(json!({"kind": "reset_complete", "copy": target, "seed": seed, "identical_tensors": identical, "count_tensors": count, "law_rows_flat": rows,
        "model_sha256": checksum(&target.join(WEIGHTS_FILE)).map_err(|e| e.to_string())?,
        "config_sha256": checksum(&target.join(CONFIG_FILE)).map_err(|e| e.to_string())?,
        "manifest_sha256": checksum(&target.join(MANIFEST_FILE)).map_err(|e| e.to_string())?,
        "source_model_sha256": checksum(&source.join(WEIGHTS_FILE)).map_err(|e| e.to_string())?}))
}

#[cfg(test)]
#[path = "count_fit_tests.rs"]
mod tests;
