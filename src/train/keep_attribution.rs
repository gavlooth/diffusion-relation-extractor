//! H168: which inputs the fitted keep network uses, measured on the trained network and on held-out
//! states by attribution, not by retraining (AGENTS.md, 2026-12-09). The states are the stopping
//! documents' own trajectories, drawn under the fitted network with the fit's keys and labelled as
//! the fit labels them; the network is replayed on them, call by call, with one input group changed:
//! - one group shuffled across whole trajectories (each trajectory takes another trajectory's group
//!   at the same call and the same slot position; a derangement of the trajectories, drawn
//!   `BACKGROUND_DRAWS` times) and the field loss and the share of kept fields in right-together sets read
//!   again against the recorded labels;
//! - exact Shapley shares over the groups of the loss and of that share, a coalition being the
//!   groups left as they are while the others are shuffled (the shuffled background);
//! - the recurrent state set to the initial vector at a call and the rest of the trajectory replayed
//!   from there.
//! Each replay checks its own ranked prefixes against the recorded labels on the same draws.
use burn::prelude::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use dre_relations::chain_circuit::CHAIN_FIELDS;
use dre_relations::triplet_head::{KEEP_SCALARS, KEEP_VECTORS, KEEP_WIDTH, KeepNetwork, keep_input_groups, others_mean};
use super::keep_fit::{Inputs, drawn, flag, inputs, microbatch_examples};
use super::production_loop::KeepExamples;

/// The input groups: the column groups of `keep_input_groups` (each vector block and each kind of
/// scalar), then the recurrent state.
fn groups(hidden: usize) -> Vec<&'static str> {
    keep_input_groups(hidden).into_iter().map(|(name, _)| name).chain(["recurrent_state"]).collect()
}
/// Independent shuffles of the trajectories averaged for each coalition (a cost setting).
const BACKGROUND_DRAWS: usize = 5;
/// Calls, counted from zero, at which the recurrent state is reset (call zero has no state to reset).
const RESETS: [usize; 3] = [1, 5, 10];

/// The states and means of the others a baseline replay read, by trajectory and call.
struct Captured {
    previous: Vec<Vec<Tensor<2>>>,
    others: Vec<Vec<Tensor<2>>>,
}

struct Variant<'a> {
    /// Per group of `groups`, whether it is shuffled; the last is the recurrent state.
    shuffled: Vec<bool>,
    /// The trajectory each trajectory takes its shuffled groups from.
    donors: &'a [usize],
    /// The call at which the states of every trajectory with a later call return to the initial vector.
    reset: Option<usize>,
    /// The baseline's reads, for the recurrent state group when it is shuffled.
    captured: Option<&'a Captured>,
}

/// One call's field logits in row order and its chosen mask for each slot.
#[derive(Clone, Default)]
struct Read { logits: Vec<f32>, kept: Vec<usize> }

struct Reads(Vec<Vec<Read>>);

fn replay(examples: &KeepExamples, network: &KeepNetwork, variant: &Variant, capture: bool) -> (Reads, Option<Captured>) {
    let initial = network.initial.val();
    let device = initial.device();
    let count = examples.trajectories();
    let width = examples.calls(0)[0].inputs.dims()[1];
    let columns = keep_input_groups((width - KEEP_SCALARS) / KEEP_VECTORS.len());
    let state = columns.len();
    let (mut first, mut total) = (Vec::with_capacity(count), 0);
    for trajectory in 0..count {
        first.push(total);
        total += examples.calls(trajectory).iter().flat_map(|call| &call.slots).max().map_or(0, |slot| slot + 1);
    }
    let fresh = || Tensor::<2>::zeros([total, KEEP_WIDTH], &device) + initial.clone().reshape([1, KEEP_WIDTH]);
    let mut states = fresh();
    let rounds = (0..count).map(|trajectory| examples.calls(trajectory).len()).max().unwrap_or(0);
    let mut reads = Reads((0..count).map(|trajectory| vec![Read::default(); examples.calls(trajectory).len()]).collect());
    let mut captured = capture.then(|| Captured { previous: vec![Vec::new(); count], others: vec![Vec::new(); count] });
    for call in 0..rounds {
        let present = (0..count).filter(|&trajectory| call < examples.calls(trajectory).len()).collect::<Vec<_>>();
        if variant.reset == Some(call) {
            let mut reset = vec![0.0f32; total];
            for &trajectory in &present {
                let end = first.get(trajectory + 1).copied().unwrap_or(total);
                reset[first[trajectory]..end].fill(1.0);
            }
            let reset = Tensor::<2>::from_data(TensorData::new(reset, [total, 1]), &device);
            states = states * (reset.clone().neg() + 1.0) + fresh() * reset;
        }
        let (mut at, mut groups, mut sizes, mut inputs, mut previous, mut others) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (group, &trajectory) in present.iter().enumerate() {
            let record = &examples.calls(trajectory)[call];
            let rows = record.slots.len();
            at.extend(record.slots.iter().map(|&slot| (first[trajectory] + slot) as i32));
            groups.extend(std::iter::repeat_n(group, rows));
            sizes.push(rows);
            let donor = variant.donors[trajectory];
            let donated = examples.calls(donor).len().min(call + 1) - 1;
            let donor_record = &examples.calls(donor)[donated];
            let matched = Tensor::<1, Int>::from_data(TensorData::new(
                (0..rows).map(|row| (row % donor_record.slots.len()) as i32).collect::<Vec<_>>(), [rows]), &device);
            let own = record.inputs.clone();
            inputs.push(if variant.shuffled[..state].iter().any(|&shuffled| shuffled) {
                let other = donor_record.inputs.clone().select(0, matched.clone());
                Tensor::cat(columns.iter().enumerate().map(|(group, (_, range))| {
                    let source = if variant.shuffled[group] { &other } else { &own };
                    source.clone().narrow(1, range.start, range.len())
                }).collect(), 1)
            } else { own });
            if variant.shuffled[state] {
                let baseline = variant.captured.expect("a shuffled state reads the baseline's");
                previous.push(baseline.previous[donor][donated].clone().select(0, matched.clone()));
                others.push(baseline.others[donor][donated].clone().select(0, matched));
            }
        }
        let rows = at.len();
        let at = Tensor::<1, Int>::from_data(TensorData::new(at, [rows]), &device);
        let own_previous = states.clone().select(0, at.clone());
        let (previous, others) = if variant.shuffled[state] {
            (Tensor::cat(previous, 0), Tensor::cat(others, 0))
        } else {
            (own_previous.clone(), others_mean(own_previous.clone(), &groups))
        };
        if let Some(captured) = &mut captured {
            let mut start = 0;
            for (&trajectory, &rows) in present.iter().zip(&sizes) {
                captured.previous[trajectory].push(previous.clone().narrow(0, start, rows));
                captured.others[trajectory].push(others.clone().narrow(0, start, rows));
                start += rows;
            }
        }
        let read = network.step_with(Tensor::cat(inputs, 0), previous, others);
        let offered = present.iter().flat_map(|&trajectory| examples.calls(trajectory)[call].sets.iter().map(|sets| sets.offered)).collect::<Vec<_>>();
        let keep_read = network.read_call(&read, &offered).expect("keep decisions on the recorded draws");
        let values = (0..offered.len()).flat_map(|slot| keep_read.logits(slot).to_vec()).collect::<Vec<_>>();
        let decisions = keep_read.decisions;
        let mut start = 0;
        for (&trajectory, &rows) in present.iter().zip(&sizes) {
            let end = start + rows;
            reads.0[trajectory][call] = Read {
                logits: values[start * CHAIN_FIELDS..end * CHAIN_FIELDS].to_vec(),
                kept: decisions[start..end].iter().map(|decision| decision.kept).collect(),
            };
            start += rows;
        }
        if !variant.shuffled[state] {
            states = read.store_states(states, at);
        }
    }
    (reads, captured)
}

/// The loss over the labelled fields of the selected calls and what the kept fields were.
#[derive(Clone, Copy, Default)]
struct Tally { loss: f64, known: usize, kept: usize, kept_right: usize }

impl Tally {
    fn mean_loss(&self) -> f64 { self.loss / self.known.max(1) as f64 }
    fn share_right(&self) -> f64 { if self.kept == 0 { 0.0 } else { self.kept_right as f64 / self.kept as f64 } }
}

fn tally(examples: &KeepExamples, reads: &Reads, select: &dyn Fn(usize, usize) -> bool) -> Tally {
    let mut tally = Tally::default();
    for trajectory in 0..examples.trajectories() {
        for (call, record) in examples.calls(trajectory).iter().enumerate().filter(|(call, _)| select(trajectory, *call)) {
            let read = &reads.0[trajectory][call];
            for (at, &logit) in read.logits.iter().enumerate().filter(|(at, _)| record.known[*at] > 0.0) {
                let (x, y) = (f64::from(logit), f64::from(record.labels[at]));
                tally.loss += x.max(0.0) - x * y + (-x.abs()).exp().ln_1p();
                tally.known += 1;
            }
            for (&kept, &sets) in read.kept.iter().zip(&record.sets) {
                let count = kept.count_ones() as usize;
                tally.kept += count;
                if kept != 0 && sets.is_right(kept) { tally.kept_right += count; }
            }
        }
    }
    tally
}

/// How many labelled fields the keep decision differs on between two replays, and the mean absolute
/// change of their logits, over the selected calls.
fn changed(examples: &KeepExamples, a: &Reads, b: &Reads, select: &dyn Fn(usize, usize) -> bool) -> (usize, usize, f64) {
    let (mut fields, mut flips, mut distance) = (0, 0, 0.0);
    for trajectory in 0..examples.trajectories() {
        for (call, record) in examples.calls(trajectory).iter().enumerate().filter(|(call, _)| select(trajectory, *call)) {
            for at in (0..record.known.len()).filter(|&at| record.known[at] > 0.0) {
                let (a, b) = (&a.0[trajectory][call], &b.0[trajectory][call]);
                let (row, field) = (at / CHAIN_FIELDS, at % CHAIN_FIELDS);
                fields += 1;
                flips += usize::from((a.kept[row] ^ b.kept[row]) >> field & 1 != 0);
                distance += f64::from((a.logits[at] - b.logits[at]).abs());
            }
        }
    }
    (fields, flips, distance / fields.max(1) as f64)
}

/// A permutation of `0..count` with no fixed point.
fn derangement(count: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut donors = (0..count).collect::<Vec<_>>();
    donors.shuffle(rng);
    for at in 0..count {
        if donors[at] == at { donors.swap(at, (at + 1) % count); }
    }
    donors
}

fn spread(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (mean, (values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt())
}

/// Exact Shapley values of the groups for a value of each coalition (bit `g` set: group `g` as it is).
fn shapley(value: &[f64], groups: usize) -> Vec<f64> {
    let factorial = |n: usize| (1..=n).product::<usize>() as f64;
    (0..groups).map(|group| (0..1usize << groups).filter(|mask| mask >> group & 1 == 0).map(|mask| {
        let size = mask.count_ones() as usize;
        factorial(size) * factorial(groups - 1 - size) / factorial(groups) * (value[mask | 1 << group] - value[mask])
    }).sum()).collect()
}

fn attribution(examples: &KeepExamples, network: &KeepNetwork) -> Result<Value, String> {
    let count = examples.trajectories();
    if count < 2 { return Err("attribution needs at least two trajectories".into()); }
    let width = examples.calls(0)[0].inputs.dims()[1];
    let names = groups((width - KEEP_SCALARS) / KEEP_VECTORS.len());
    let (size, all) = (names.len(), (1usize << names.len()) - 1);
    let everything = |_: usize, _: usize| true;
    let none = (0..count).collect::<Vec<_>>();
    let (baseline, captured) = replay(examples, network, &Variant { shuffled: vec![false; size], donors: &none, reset: None, captured: None }, true);
    let captured = captured.expect("the baseline replay was captured");
    let base = tally(examples, &baseline, &everything);
    // Every coalition: loss and share right of the kept fields, mean and spread over the background draws.
    let (mut loss, mut share) = (vec![0.0f64; all + 1], vec![0.0f64; all + 1]);
    let mut table = Vec::new();
    for mask in 0..=all {
        let shuffled = (0..size).map(|group| mask >> group & 1 == 0).collect::<Vec<_>>();
        let draws = if mask == all { 1 } else { BACKGROUND_DRAWS };
        let (mut losses, mut shares, mut flips) = (Vec::new(), Vec::new(), Vec::new());
        for draw in 0..draws {
            let donors = derangement(count, &mut StdRng::seed_from_u64(1_000 + draw as u64));
            let (reads, _) = replay(examples, network, &Variant { shuffled: shuffled.clone(), donors: &donors, reset: None, captured: Some(&captured) }, false);
            let tally = tally(examples, &reads, &everything);
            losses.push(tally.mean_loss());
            shares.push(tally.share_right());
            let (fields, changed, _) = changed(examples, &baseline, &reads, &everything);
            flips.push(changed as f64 / fields.max(1) as f64);
        }
        let ((loss_mean, loss_sd), (share_mean, share_sd), (flip_mean, _)) = (spread(&losses), spread(&shares), spread(&flips));
        (loss[mask], share[mask]) = (loss_mean, share_mean);
        table.push(json!({"present": names.iter().enumerate().filter(|(group, _)| mask >> group & 1 == 1).map(|(_, name)| *name).collect::<Vec<_>>(),
            "loss": loss_mean, "loss_sd": loss_sd, "share_right_of_kept": share_mean, "share_sd": share_sd, "decisions_changed": flip_mean}));
    }
    let single = (0..size).map(|group| {
        let mask = all & !(1usize << group);
        (names[group].to_string(), json!({"loss": loss[mask], "loss_change": loss[mask] - base.mean_loss(),
            "share_right_of_kept": share[mask], "share_change": share[mask] - base.share_right(),
            "decisions_changed": table[mask]["decisions_changed"]}))
    }).collect::<serde_json::Map<_, _>>();
    let loss_value = (0..=all).map(|mask| loss[0] - loss[mask]).collect::<Vec<_>>();
    let share_value = (0..=all).map(|mask| share[mask] - share[0]).collect::<Vec<_>>();
    let (loss_shapley, share_shapley) = (shapley(&loss_value, size), shapley(&share_value, size));
    let shares_of = |values: &[f64]| { let total = values.iter().sum::<f64>(); values.iter().map(|value| value / total).collect::<Vec<_>>() };
    let shapley_table = names.iter().enumerate().map(|(group, name)| (name.to_string(), json!({
        "loss_credit": loss_shapley[group], "loss_share": shares_of(&loss_shapley)[group],
        "share_right_credit": share_shapley[group], "share_right_share": shares_of(&share_shapley)[group]}))).collect::<serde_json::Map<_, _>>();
    let mut resets = serde_json::Map::new();
    for &at in &RESETS {
        let after = |trajectory: usize, call: usize| examples.calls(trajectory).len() > at && call >= at;
        let trajectories = (0..count).filter(|&trajectory| examples.calls(trajectory).len() > at).count();
        if trajectories == 0 { resets.insert(format!("call_{at}"), json!({"trajectories": 0})); continue; }
        let (reset, _) = replay(examples, network, &Variant { shuffled: vec![false; size], donors: &none, reset: Some(at), captured: None }, false);
        let (before, now) = (tally(examples, &baseline, &after), tally(examples, &reset, &after));
        let (fields, flips, distance) = changed(examples, &baseline, &reset, &after);
        resets.insert(format!("call_{at}"), json!({"trajectories": trajectories, "labelled_fields": fields,
            "loss": before.mean_loss(), "loss_after_reset": now.mean_loss(), "loss_change": now.mean_loss() - before.mean_loss(),
            "share_right_of_kept": before.share_right(), "share_right_after_reset": now.share_right(),
            "share_change": now.share_right() - before.share_right(),
            "kept_fields": before.kept, "kept_fields_after_reset": now.kept,
            "decisions_changed": flips as f64 / fields.max(1) as f64, "mean_logit_change": distance}));
    }
    Ok(json!({
        "trajectories": count,
        "slot_reads": examples.rows(),
        "labelled_fields": examples.labelled(),
        "background_draws": BACKGROUND_DRAWS,
        "groups": names,
        "baseline": {"loss": base.mean_loss(), "kept_fields": base.kept, "labelled_fields": base.known, "share_right_of_kept": base.share_right()},
        "one_group_shuffled": single,
        "shapley": shapley_table,
        "shapley_check": {"loss_total": loss[0] - loss[all], "loss_credits_sum": loss_shapley.iter().sum::<f64>(),
            "share_total": share[all] - share[0], "share_credits_sum": share_shapley.iter().sum::<f64>()},
        "coalitions": table,
        "reset_recurrent_state": resets,
    }))
}

/// `attribute --bundle DIR --inventory P --prepared ROOT --split SPLIT [--first stopping=M] --batch N --out FILE`:
/// draws the split's `stopping` documents' trajectories under the bundle's keep network and writes the attribution.
pub(super) fn command(args: &[String]) -> Result<Value, String> {
    let Inputs { bundle, draw, examples, stopping_documents, pad, relations, plain_device, batch, over_length, .. } = inputs(args, "stopping")?;
    let out = std::path::PathBuf::from(flag(args, "--out")?);
    if out.exists() { return Err(format!("{} exists; the result needs a fresh file", out.display())); }
    let batches = stopping_documents.chunks(batch).map(<[usize]>::to_vec).collect::<Vec<_>>();
    let trajectories = drawn(&bundle.model, &batches, draw.step, &mut |model, documents, step|
        microbatch_examples(model, &bundle.config, &examples, pad, &relations, &plain_device, draw, documents, step))?;
    let network = bundle.model.denoiser.keep_network.valid();
    let mut result = attribution(&trajectories, &network)?;
    result["documents"] = json!(stopping_documents.len());
    result["over_length"] = over_length;
    result["bundle"] = json!(flag(args, "--bundle")?);
    std::fs::write(&out, serde_json::to_string_pretty(&result).expect("attribution serializes")).map_err(|e| e.to_string())?;
    Ok(json!({"kind": "attributed", "out": out, "trajectories": trajectories.trajectories(), "slot_reads": trajectories.rows()}))
}
