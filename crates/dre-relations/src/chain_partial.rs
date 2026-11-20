//! Tuple-set constraints inside one slot and the partial-label likelihood (plan §A1.6,
//! §A1.7). A slot with absent tuples 𝒩, a gap constraint or supplied mention pairs
//! is evaluated as rows: the document's own transfer and one row per excluded set,
//! M(F) − Σ M(X), each set factorised as relations × subject pairs × object pairs.
//! The labelled facts A₁ < … < A_L as an ordered subsequence: the counter recursion
//! (match: M(A_{k+1}) to k + 1; gap: M(F) − M(A_{k+1}) − M(𝒩) at k), its exact
//! log P(E) and one exact posterior draw of the alignment and each fact's alternative.
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{Segment, SlotProgram, Transfer, log_add, program_rows, renormalise, safe_log, slot_program};
use crate::plan::{float, int};

/// One leaf of a segment entry: the field leaf of a document's slot as the evidence
/// gives it, or the leaf of one value g_z(v) (with soft evidence where hidden).
#[derive(Debug, Clone, Copy)]
enum Leaf { Plain(usize), Value(usize, usize) }

fn allowed(evidence: &ChainEvidence, slot: usize, field: usize, value: usize) -> bool {
    match &evidence.fields[slot][field] { FieldEvidence::Values(values) => values.contains(&value), FieldEvidence::Hidden => true }
}

/// Leaf rows `[P,S]` of one field at one slot for a list of specifications.
fn leaf_rows(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, slot: usize, specs: &[Leaf]) -> Tensor<2> {
    let bank = &banks[field];
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let plain = leaves[field].clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]);
    let values: Vec<(usize, usize)> = specs.iter().filter_map(|spec| match *spec { Leaf::Value(d, v) => Some((d, v)), Leaf::Plain(_) => None }).collect();
    let bank_rows = if values.is_empty() { plain } else {
        let count = values.len();
        let flat = |f: &dyn Fn(usize, usize) -> usize| int(values.iter().map(|&(d, v)| f(d, v) as i32).collect(), [count], &device);
        let potential = bank.potential.clone().reshape([documents * slots * classes]).select(0, flat(&|d, v| (d * slots + slot) * classes + v));
        let mut score = potential;
        if let Some(soft) = &bank.soft {
            score = score + soft.clone().reshape([documents * slots * classes]).select(0, flat(&|d, v| (d * slots + slot) * classes + v));
        }
        let table = bank.table.clone().reshape([documents * classes, states]).select(0, flat(&|d, v| d * classes + v));
        let normaliser = bank.normaliser.clone().reshape([documents * slots, states]).select(0, flat(&|d, _| d * slots + slot));
        Tensor::cat(vec![plain, score.reshape([count, 1]).expand([count, states]) + table - normaliser], 0)
    };
    let mut next = documents;
    let order: Vec<i32> = specs.iter().map(|spec| match *spec {
        Leaf::Plain(d) => d as i32,
        Leaf::Value(..) => { next += 1; (next - 1) as i32 }
    }).collect();
    bank_rows.select(0, int(order, [specs.len()], &device))
}

/// Builder of one slot's rows and segments.
struct Rows<'a> {
    banks: &'a [FieldBank; CHAIN_FIELDS],
    leaves: &'a [Tensor<3>; CHAIN_FIELDS],
    slot: usize,
    sources: Vec<usize>,
    gates: Vec<usize>,
    targets: Vec<Vec<(usize, f32)>>,
    owners: [Vec<usize>; 3],
    specs: [Vec<[Leaf; 2]>; 3],
}

impl<'a> Rows<'a> {
    fn new(banks: &'a [FieldBank; CHAIN_FIELDS], leaves: &'a [Tensor<3>; CHAIN_FIELDS], slot: usize) -> Self {
        Self { banks, leaves, slot, sources: Vec::new(), gates: Vec::new(), targets: Vec::new(),
            owners: Default::default(), specs: Default::default() }
    }

    fn row(&mut self, source: usize, document: usize, targets: Vec<(usize, f32)>) -> usize {
        self.sources.push(source);
        self.gates.push(document);
        self.targets.push(targets);
        self.sources.len() - 1
    }

    fn entry(&mut self, segment: usize, row: usize, leaves: [Leaf; 2]) {
        self.owners[segment].push(row);
        self.specs[segment].push(leaves);
    }

    /// The document's own slot: plain leaves, or supplied mention pairs.
    fn plain(&mut self, row: usize, document: usize, evidence: &ChainEvidence) {
        self.entry(0, row, [Leaf::Plain(document); 2]);
        for (segment, fields) in [(1, [1, 2]), (2, [3, 4])] {
            match &evidence.supplied_mentions {
                Some(mentions) => for &[start, end] in mentions {
                    if allowed(evidence, self.slot, fields[0], start) && allowed(evidence, self.slot, fields[1], end) {
                        self.entry(segment, row, [Leaf::Value(document, start), Leaf::Value(document, end)]);
                    }
                },
                None => self.entry(segment, row, [Leaf::Plain(document); 2]),
            }
        }
    }

    /// A tuple set inside the evidence (and inside the supplied mentions).
    fn set(&mut self, row: usize, document: usize, evidence: &ChainEvidence, set: &TupleSet) {
        for &r in &set.relations {
            if allowed(evidence, self.slot, 0, r) { self.entry(0, row, [Leaf::Value(document, r); 2]); }
        }
        for (segment, pairs, fields) in [(1, &set.subjects, [1, 2]), (2, &set.objects, [3, 4])] {
            for &[start, end] in pairs {
                let supplied = evidence.supplied_mentions.as_ref().is_none_or(|m| m.contains(&[start, end]));
                if supplied && allowed(evidence, self.slot, fields[0], start) && allowed(evidence, self.slot, fields[1], end) {
                    self.entry(segment, row, [Leaf::Value(document, start), Leaf::Value(document, end)]);
                }
            }
        }
    }

    fn program(self, outputs: usize) -> SlotProgram {
        let segments = std::array::from_fn(|segment| {
            let fields: [usize; 2] = [[0, 0], [1, 2], [3, 4]][segment];
            let count = if segment == 0 { 1 } else { 2 };
            Segment {
                owners: self.owners[segment].clone(),
                leaves: (0..count).map(|side| {
                    let specs: Vec<Leaf> = self.specs[segment].iter().map(|pair| pair[side]).collect();
                    leaf_rows(self.banks, self.leaves, fields[side], self.slot, &specs)
                }).collect(),
            }
        });
        SlotProgram { sources: self.sources, gates: self.gates, segments, targets: self.targets, outputs }
    }
}

/// The tuple sets slot i must avoid: 𝒩, and A_k on gap slots before p_k.
fn exclusions(evidence: &ChainEvidence, slot: usize) -> Vec<&TupleSet> {
    let mut sets: Vec<&TupleSet> = evidence.absent.iter().collect();
    if let Some(gap) = &evidence.gap_constraint {
        if let Some(k) = gap.positions.iter().position(|&p| p > slot) {
            if !gap.positions.contains(&slot) { sets.push(&gap.facts[k]); }
        }
    }
    sets
}

/// Slot programs for evidences with tuple-set constraints or supplied mentions.
pub(crate) fn slot_programs(call: &ChainCall, evidence: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
    leaves: &[Tensor<3>; CHAIN_FIELDS]) -> Vec<Option<SlotProgram>> {
    let (documents, slots, _) = call.dims();
    (0..slots).map(|slot| {
        let special = (0..documents).any(|d| slot < call.counts[d]
            && (evidence[d].supplied_mentions.is_some() || !exclusions(&evidence[d], slot).is_empty()));
        if !special { return None; }
        let mut rows = Rows::new(banks, leaves, slot);
        for (document, evidence) in evidence.iter().enumerate() {
            let row = rows.row(document, document, vec![(document, 1.0)]);
            if slot >= call.counts[document] { rows.entry(0, row, [Leaf::Plain(document); 2]);
                rows.entry(1, row, [Leaf::Plain(document); 2]); rows.entry(2, row, [Leaf::Plain(document); 2]); continue; }
            rows.plain(row, document, evidence);
            for set in exclusions(evidence, slot) {
                let row = rows.row(document, document, vec![(document, -1.0)]);
                rows.set(row, document, evidence, set);
            }
        }
        Some(rows.program(documents))
    }).collect()
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy").into_iter().map(f64::from).collect()
}

fn draw(log_weights: &[f64], uniform: f64) -> usize {
    let shift = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(shift.is_finite(), "a draw from an impossible event");
    let total: f64 = log_weights.iter().map(|w| (w - shift).exp()).sum();
    let mut cumulative = 0.0;
    let mut last = 0;
    for (index, &w) in log_weights.iter().enumerate() {
        if w == f64::NEG_INFINITY { continue; }
        last = index;
        cumulative += (w - shift).exp() / total;
        if uniform < cumulative { return index; }
    }
    last
}

impl ChainCall {
    /// The counter recursion of plan §A1.7 for every document at once, all fields
    /// hidden. Row (d, k) = "document d, k labelled facts matched". An exhaustive
    /// document has no gaps: slot k holds fact k and the chain stops at L.
    #[allow(clippy::too_many_arguments)]
    fn counter_program(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool],
        banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], hidden: &[ChainEvidence], offsets: &[usize],
        slot: usize, only: Option<(usize, usize)>) -> SlotProgram {
        let mut rows = Rows::new(banks, leaves, slot);
        let outputs = *offsets.last().unwrap();
        for (document, facts) in facts.iter().enumerate() {
            let labelled = facts.len();
            let count = self.counts[document];
            for k in 0..=labelled {
                let source = offsets[document] + k;
                if let Some((d, kk)) = only { if (d, kk) != (document, k) { continue; } }
                // Band: k ≤ slot matched before this slot and L − k ≤ count − slot still possible.
                if slot >= count || k > slot || labelled - k > count - slot { continue; }
                if exhaustive[document] {
                    if k == slot && k < labelled {
                        let row = rows.row(source, document, vec![(source + 1, 1.0)]);
                        rows.set(row, document, &hidden[document], &facts[k]);
                    }
                    continue;
                }
                let row = rows.row(source, document, vec![(source, 1.0)]);
                rows.plain(row, document, &hidden[document]);
                if k < labelled {
                    let row = rows.row(source, document, vec![(source, -1.0), (source + 1, 1.0)]);
                    rows.set(row, document, &hidden[document], &facts[k]);
                }
                for set in &absent[document] {
                    let row = rows.row(source, document, vec![(source, -1.0)]);
                    rows.set(row, document, &hidden[document], set);
                }
            }
        }
        rows.program(outputs)
    }

    /// Partly labelled documents (plan §A1.7): the exact log P(E) of the labelled facts
    /// as an ordered subsequence avoiding `absent`, and one posterior draw of the
    /// alignment and each fact's alternative.
    pub fn labelled_subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], uniforms: &ChainUniforms)
        -> SubsequenceDraw {
        self.subsequence(facts, absent, &vec![false; facts.len()], uniforms)
    }

    /// Exhaustive documents (plan §A1.7): slots 0..L−1 hold the gold facts, END at L.
    /// log P of that event and one posterior draw of each fact's alternative.
    pub fn exhaustive_alternatives(&self, facts: &[Vec<TupleSet>], uniforms: &ChainUniforms) -> SubsequenceDraw {
        self.subsequence(facts, &vec![Vec::new(); facts.len()], &vec![true; facts.len()], uniforms)
    }

    /// Both events in one call: exhaustive documents (flag set) take the exhaustive event, the
    /// others the labelled subsequence avoiding `absent`.
    pub fn subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool], uniforms: &ChainUniforms)
        -> SubsequenceDraw {
        let call = self.lifted();
        let (documents, slots, states) = call.dims();
        assert_eq!(facts.len(), documents);
        assert_eq!(absent.len(), documents);
        let hidden: Vec<ChainEvidence> = call.counts.iter().map(|&n| ChainEvidence::hidden(n)).collect();
        let banks = call.banks(&hidden, false);
        let inputs = call.inputs(&hidden, &hidden, false);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let device = inputs.end.device();
        let mut offsets = vec![0];
        for list in facts { offsets.push(offsets.last().unwrap() + list.len() + 1); }
        let rows = *offsets.last().unwrap();
        let row_document: Vec<usize> = (0..documents).flat_map(|d| std::iter::repeat_n(d, facts[d].len() + 1)).collect();
        let row_index = int(row_document.iter().map(|&d| d as i32).collect(), [rows], &device);
        let first = int((0..documents).map(|d| offsets[d] as i32).collect(), [documents], &device);
        let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, call.groups, call.groups]))
            .reshape([documents, slots, states]);
        let slot_gates = |slot: usize| inputs.gate(slot);
        let slot_normaliser = |slot: usize| normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]);
        // Forward over (counter, state) rows with a zero probe after every slot, so the
        // gradient of log P(E) gives every row's continuation mass.
        let (stop0, cont0) = intrinsic.stop_initial(inputs.stop_initial_gate.clone());
        let start = (intrinsic.initial(inputs.initial_gates.clone()) + cont0.clone().reshape([documents, 1]).expand([documents, states])).exp();
        let mut total: Vec<Tensor<1>> = (0..documents).map(|d| {
            let possible = facts[d].is_empty();
            let value = stop0.clone().slice([d..d + 1]) + inputs.boundary_end(0).slice([d..d + 1]);
            if possible { value } else { Tensor::full([1], f32::NEG_INFINITY, &device) }
        }).collect();
        let (mut x, mut scale) = renormalise(Tensor::<2>::zeros([rows, states], &device)
            .select_assign(0, first.clone(), start, burn::tensor::IndexingUpdateOp::Add),
            Tensor::<1>::zeros([rows], &device));
        let mut probes = Vec::new();
        let mut outs = Vec::new();
        for slot in 0..slots {
            let (gates, n) = (slot_gates(slot), slot_normaliser(slot));
            if slot > 0 {
                (x, scale) = renormalise(transfer.forward(x, gates.clone().select(0, row_index.clone()), n.clone().select(0, row_index.clone())), scale);
            }
            let program = call.counter_program(facts, absent, exhaustive, &banks, &inputs.leaves, &hidden, &offsets, slot, None);
            let (out, out_scale) = slot_program(&program, x, scale, &transfer, gates, n);
            let probe = Tensor::<2>::zeros([rows, states], &device).require_grad();
            let out = out + probe.clone();
            probes.push(probe);
            outs.push((out.clone().detach(), out_scale.clone().detach()));
            let (stop, cont) = inputs.stop(&intrinsic, slot + 1);
            let (stop, cont) = (stop.select(0, row_index.clone()), cont.select(0, row_index.clone()));
            let stopped = out_scale.clone() + safe_log((out.clone() * stop.exp()).sum_dim(1).reshape([rows]));
            for d in 0..documents {
                let last = offsets[d + 1] - 1;
                let value = stopped.clone().slice([last..last + 1]) + inputs.boundary_end(slot + 1).slice([d..d + 1]);
                total[d] = log_add(total[d].clone(), value);
            }
            x = out * cont.exp();
            scale = out_scale;
        }
        let log_probability = Tensor::cat(total, 0);
        let host_log_probability = host(log_probability.clone());
        let grads = log_probability.clone().sum().backward();
        // log B_i[(d,k)](z): continuation mass after slot i from (k, z).
        let continuation: Vec<Vec<f64>> = probes.iter().zip(&outs).map(|(probe, (_, s))| {
            let grad = host(probe.grad(&grads).expect("probe gradient"));
            let s = host(s.clone());
            (0..rows * states).map(|i| {
                let row = i / states;
                grad[i].max(0.0).ln() + host_log_probability[row_document[row]] - s[row]
            }).collect()
        }).collect();
        let stop_logs: Vec<(Vec<f64>, Vec<f64>)> = (1..=slots).map(|b| { let (s, c) = inputs.stop(&intrinsic, b); (host(s), host(c)) }).collect();
        let ends = host(inputs.end.clone());
        let start_host = host(intrinsic.initial(inputs.initial_gates.clone()).detach());
        let (stop0_host, cont0_host) = (host(stop0.detach()), host(cont0.detach()));
        // Forward draw: at each boundary stop (only with all L matched) or continue to
        // (k′, z′) after the next slot, weighted by the exact continuation mass.
        let mut positions = vec![Vec::new(); documents];
        let mut alternatives = vec![Vec::new(); documents];
        for d in 0..documents {
            if !host_log_probability[d].is_finite() { continue; }
            let labelled = facts[d].len();
            let u = &uniforms.documents[d];
            assert!(u.len() >= ChainUniforms::per_document(call.counts[d]));
            let (mut k, mut state): (usize, Option<usize>) = (0, None);
            for slot in 0..=call.counts[d] {
                // Source message at R of this slot for one row, its stop option.
                let stop_option = if k == labelled {
                    let end = ends[d * (slots + 1) + slot];
                    match state {
                        None => stop0_host[d] + end,
                        Some(z) => stop_logs[slot - 1].0[d * states + z] + end,
                    }
                } else { f64::NEG_INFINITY };
                if slot == call.counts[d] { break; }
                let source: Vec<f32> = match state {
                    None => (0..states).map(|z| (start_host[d * states + z] + cont0_host[d]).exp() as f32).collect(),
                    Some(z) => (0..states).map(|zz| if zz == z { stop_logs[slot - 1].1[d * states + z].exp() as f32 } else { 0.0 }).collect(),
                };
                let mut x1 = float(source, [1, states], &device);
                let gates = slot_gates(slot).slice([d..d + 1]);
                let n = slot_normaliser(slot).slice([d..d + 1]);
                if state.is_some() { x1 = transfer.forward(x1, gates.clone(), n.clone()); }
                let mut program = call.counter_program(facts, absent, exhaustive, &banks, &inputs.leaves, &hidden, &offsets, slot, Some((d, k)));
                program.sources.iter_mut().for_each(|s| *s = 0);
                program.gates.iter_mut().for_each(|g| *g = 0);
                let (y, s) = slot_program(&program, x1.clone().detach(), Tensor::zeros([1], &device), &transfer, gates.clone().detach(), n.clone().detach());
                let (y, s) = (host(y), host(s));
                let mut options = vec![stop_option];
                let mut labels = vec![None];
                for next in [k, k + 1] {
                    if next > labelled { continue; }
                    let row = offsets[d] + next;
                    for z in 0..states {
                        options.push(y[row * states + z].ln() + s[row] + continuation[slot][row * states + z]);
                        labels.push(Some((next, z)));
                    }
                }
                let choice = labels[draw(&options, u[1 + 4 * slot])];
                let Some((next, z)) = choice else { break };
                if next == k + 1 {
                    positions[d].push(slot);
                    alternatives[d].push(call.draw_alternative(&banks, &inputs.leaves, &hidden[d], &facts[d][k], d, slot,
                        x1.clone(), &transfer, gates, n, z, [u[2 + 4 * slot], u[3 + 4 * slot], u[4 + 4 * slot]]));
                }
                k = next;
                state = Some(z);
            }
        }
        SubsequenceDraw { log_probability: host_log_probability, positions, alternatives }
    }

    /// One labelled fact's alternative given the state entering slot `slot` (message
    /// `x1` at R) and the state z′ at its o₁: object pair, then subject pair, then relation.
    #[allow(clippy::too_many_arguments)]
    fn draw_alternative(&self, banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], hidden: &ChainEvidence,
        set: &TupleSet, document: usize, slot: usize, x1: Tensor<2>, transfer: &Transfer, gates: Tensor<3>, n: Tensor<2>,
        end: usize, uniforms: [f64; 3]) -> [usize; CHAIN_FIELDS] {
        let states = self.dims().2;
        // Weight of each restricted set at state z′ after o₁.
        let weigh = |choices: Vec<TupleSet>| -> Vec<f64> {
            let mut rows = Rows::new(banks, leaves, slot);
            for choice in &choices {
                let row = rows.row(0, document, vec![]);
                rows.set(row, document, hidden, choice);
            }
            let mut program = rows.program(choices.len());
            program.gates.iter_mut().for_each(|g| *g = 0);
            let (y, s) = program_rows(&program, x1.clone().detach(), Tensor::zeros([1], &x1.device()), transfer,
                gates.clone().detach(), n.clone().detach(), false);
            let (y, s) = (host(y), host(s));
            (0..choices.len()).map(|r| y[r * states + end].ln() + s[r]).collect()
        };
        let object = set.objects[draw(&weigh(set.objects.iter().map(|&o| TupleSet { objects: vec![o], ..set.clone() }).collect()), uniforms[0])];
        let subject = set.subjects[draw(&weigh(set.subjects.iter().map(|&s| TupleSet { subjects: vec![s], objects: vec![object], ..set.clone() })
            .collect()), uniforms[1])];
        let relation = set.relations[draw(&weigh(set.relations.iter().map(|&r| TupleSet { relations: vec![r], subjects: vec![subject],
            objects: vec![object] }).collect()), uniforms[2])];
        [relation, subject[0], subject[1], object[0], object[1]]
    }
}
