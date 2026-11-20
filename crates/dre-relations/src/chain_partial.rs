//! Tuple-set constraints inside one slot and the partial-label likelihood (plan §A1.6,
//! §A1.7). A slot with absent tuples 𝒩, a gap constraint or supplied mention pairs
//! is evaluated as rows: the document's own transfer and one row per excluded set,
//! M(F) − Σ M(X), each set factorised as relations × subject pairs × object pairs.
//! The labelled facts A₁ < … < A_L as an ordered subsequence: the counter recursion
//! (match: M(A_{k+1}) to k + 1; gap: M(F) − M(A_{k+1}) − M(𝒩) at k) as one program for
//! every slot, its exact log P(E) from the forward messages, and one exact posterior draw
//! of the alignment (backward from the kept forward messages) and each fact's alternative.
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{Links, Segment, SlotProgram, Transfer, combine, program_rows, renormalise, weigh};
use crate::plan::{boolean, float, int};

/// One leaf of a segment entry: the field leaf of a document's slot as the evidence
/// gives it, or the leaf of one value g_z(v) (with soft evidence where hidden).
#[derive(Debug, Clone, Copy)]
enum Leaf { Plain(usize), Value(usize, usize) }

fn allowed(evidence: &ChainEvidence, slot: usize, field: usize, value: usize) -> bool {
    match &evidence.fields[slot][field] { FieldEvidence::Values(values) => values.contains(&value), FieldEvidence::Hidden => true }
}

fn indices(list: &[usize], device: &Device) -> Tensor<1, Int> {
    int(list.iter().map(|&index| index as i32).collect(), [list.len()], device)
}

/// Leaf rows `[P,S]` of one field for a list of (slot, specification).
fn leaf_rows(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, specs: &[(usize, Leaf)]) -> Tensor<2> {
    let bank = &banks[field];
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let plain: Vec<usize> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Plain(d) => Some(d * slots + slot), Leaf::Value(..) => None }).collect();
    let values: Vec<(usize, usize, usize)> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Value(d, v) => Some((d, slot, v)), Leaf::Plain(_) => None }).collect();
    if specs.is_empty() { return Tensor::zeros([0, states], &device); }
    let mut parts = Vec::new();
    if !plain.is_empty() { parts.push(leaves[field].clone().reshape([documents * slots, states]).select(0, indices(&plain, &device))); }
    if !values.is_empty() {
        let count = values.len();
        let at = indices(&values.iter().map(|&(d, slot, v)| (d * slots + slot) * classes + v).collect::<Vec<_>>(), &device);
        let mut score = bank.potential.clone().reshape([documents * slots * classes]).select(0, at.clone());
        if let Some(soft) = &bank.soft { score = score + soft.clone().reshape([documents * slots * classes]).select(0, at); }
        let table = bank.table.clone().reshape([documents * classes, states])
            .select(0, indices(&values.iter().map(|&(d, _, v)| d * classes + v).collect::<Vec<_>>(), &device));
        let normaliser = bank.normaliser.clone().reshape([documents * slots, states])
            .select(0, indices(&values.iter().map(|&(d, slot, _)| d * slots + slot).collect::<Vec<_>>(), &device));
        parts.push(score.reshape([count, 1]).expand([count, states]) + table - normaliser);
    }
    let (mut next_plain, mut next_value) = (0, plain.len());
    let order: Vec<usize> = specs.iter().map(|&(_, spec)| match spec {
        Leaf::Plain(_) => { next_plain += 1; next_plain - 1 }
        Leaf::Value(..) => { next_value += 1; next_value - 1 }
    }).collect();
    Tensor::cat(parts, 0).select(0, indices(&order, &device))
}

/// Entry leaves of one field at every slot without repeating the slot-free parts: the
/// value's log ψ/γ (+ soft evidence) `[Q,E]` (zero for a plain leaf), its log π row `[E,S]`
/// (zero for a plain leaf), and a per-slot row of `[Q,2D,S]` read at `rows`: −n of the
/// entry's document for a value, the document's own leaf for a plain one.
struct SlotLeaves { score: Tensor<2>, base: Tensor<2>, rows: Tensor<1, Int>, table: Tensor<3> }

impl SlotLeaves {
    fn new(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, specs: &[Leaf]) -> Self {
        let bank = &banks[field];
        let [documents, slots, classes] = bank.potential.dims();
        let states = bank.normaliser.dims()[2];
        let device = bank.potential.device();
        let count = specs.len();
        let value = |spec: &Leaf| match *spec { Leaf::Value(d, v) => (d, v), Leaf::Plain(d) => (d, 0) };
        let plain = boolean(specs.iter().map(|spec| matches!(spec, Leaf::Plain(_))).collect(), [1, count], &device);
        let at = indices(&(0..slots).flat_map(|slot| specs.iter().map(move |spec| { let (d, v) = value(spec); (d * slots + slot) * classes + v }))
            .collect::<Vec<_>>(), &device);
        let mut score = bank.potential.clone().reshape([documents * slots * classes]).select(0, at.clone());
        if let Some(soft) = &bank.soft { score = score + soft.clone().reshape([documents * slots * classes]).select(0, at); }
        let score = score.reshape([slots, count]).mask_fill(plain.clone().expand([slots, count]), 0.0);
        let base = bank.table.clone().reshape([documents * classes, states])
            .select(0, indices(&specs.iter().map(|spec| { let (d, v) = value(spec); d * classes + v }).collect::<Vec<_>>(), &device))
            .mask_fill(plain.reshape([count, 1]).expand([count, states]), 0.0);
        let rows = indices(&specs.iter().map(|spec| match *spec { Leaf::Value(d, _) => d, Leaf::Plain(d) => documents + d }).collect::<Vec<_>>(), &device);
        let table = Tensor::cat(vec![bank.normaliser.clone().neg(), leaves[field].clone()], 0).swap_dims(0, 1);
        Self { score, base, rows, table }
    }

    /// `[E,S]` at one slot.
    fn at(&self, slot: usize) -> Tensor<2> {
        let [_, count] = self.score.dims();
        let [_, rows, states] = self.table.dims();
        self.score.clone().slice([slot..slot + 1]).reshape([count, 1]) + self.base.clone()
            + self.table.clone().slice([slot..slot + 1]).reshape([rows, states]).select(0, self.rows.clone())
    }
}

/// Builder of rows and segments; entries take the slot current when they are added.
struct Rows<'a> {
    banks: &'a [FieldBank; CHAIN_FIELDS],
    leaves: &'a [Tensor<3>; CHAIN_FIELDS],
    slot: usize,
    sources: Vec<usize>,
    gates: Vec<usize>,
    targets: Vec<Vec<(usize, f32)>>,
    owners: [Vec<usize>; 3],
    specs: [Vec<(usize, [Leaf; 2])>; 3],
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
        self.specs[segment].push((self.slot, leaves));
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
                    let specs: Vec<(usize, Leaf)> = self.specs[segment].iter().map(|&(slot, pair)| (slot, pair[side])).collect();
                    leaf_rows(self.banks, self.leaves, fields[side], &specs)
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

/// log Σ exp, exact at −∞.
fn log_sum(log_weights: &[f64]) -> f64 {
    let shift = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !shift.is_finite() { return shift; }
    shift + log_weights.iter().map(|w| (w - shift).exp()).sum::<f64>().ln()
}

/// The counter recursion of plan §A1.7 for every document at once, all fields hidden, as one
/// program for every slot. Counter row (d, k) = "document d, k labelled facts matched". A
/// program row runs one tuple set (or the document's own slot F) from counter row `source`
/// and adds sign · its output after o₁ to one counter row: F (k → k, +1), A_k (k → k, −1 and
/// k → k + 1, +1), each absent set (k → k, −1). An exhaustive document has only A_k
/// (k → k + 1), so slot k holds fact k. Rows outside the band k ≤ slot, L − k ≤ count − slot
/// carry zero mass or never reach the stop, so one program serves every slot.
struct Counter {
    row_document: Tensor<1, Int>,
    /// Per segment (relation, subject pair, object pair): each entry's row.
    owner: [Tensor<1, Int>; 3],
    /// Relation entries' source counter rows; object entries' target counter rows.
    source: Tensor<1, Int>,
    target: Tensor<1, Int>,
    /// Entries into their rows, per segment.
    into_rows: [Links; 3],
    /// Object entries into their target counters with the row's sign (forward), relation
    /// entries into their source counters with the row's sign (adjoint).
    into_targets: Links,
    into_sources: Links,
    /// Entry leaves per field (R, s₀, s₁, o₀, o₁).
    leaves: [SlotLeaves; CHAIN_FIELDS],
}

impl Counter {
    /// `None` when no document has a row (every document exhaustive with no fact, or no slot).
    fn new(counts: &[usize], facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool],
        banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], offsets: &[usize]) -> Option<Self> {
        let device = banks[0].potential.device();
        let mut rows = Rows::new(banks, leaves, 0);
        // A set with an empty list has no tuple: its rows are zero and are left out.
        let usable = |set: &TupleSet| !set.relations.is_empty() && !set.subjects.is_empty() && !set.objects.is_empty();
        for (document, facts) in facts.iter().enumerate() {
            if counts[document] == 0 { continue; }
            let hidden = ChainEvidence::hidden(counts[document]);
            for k in 0..=facts.len() {
                let counter = offsets[document] + k;
                let mut add = |set: Option<&TupleSet>, target: usize, sign: f32| {
                    if set.is_some_and(|set| !usable(set)) { return; }
                    let row = rows.row(counter, document, vec![(target, sign)]);
                    match set { Some(set) => rows.set(row, document, &hidden, set), None => rows.plain(row, document, &hidden) }
                };
                if exhaustive[document] {
                    if k < facts.len() { add(Some(&facts[k]), counter + 1, 1.0); }
                    continue;
                }
                add(None, counter, 1.0);
                if k < facts.len() {
                    add(Some(&facts[k]), counter, -1.0);
                    add(Some(&facts[k]), counter + 1, 1.0);
                }
                for set in &absent[document] { add(Some(set), counter, -1.0); }
            }
        }
        if rows.sources.is_empty() { return None; }
        let count = rows.sources.len();
        let counters = *offsets.last().unwrap();
        let target: Vec<(usize, f32)> = rows.targets.iter().map(|targets| targets[0]).collect();
        let owners = &rows.owners;
        let links = |segment: usize, to: &dyn Fn(usize) -> (usize, f32), outputs: usize| Links::new(&owners[segment].iter().enumerate()
            .map(|(entry, &row)| { let (to, sign) = to(row); (entry, to, sign) }).collect::<Vec<_>>(), outputs, &device);
        Some(Self {
            row_document: indices(&rows.gates, &device),
            owner: std::array::from_fn(|segment| indices(&owners[segment], &device)),
            source: indices(&owners[0].iter().map(|&row| rows.sources[row]).collect::<Vec<_>>(), &device),
            target: indices(&owners[2].iter().map(|&row| target[row].0).collect::<Vec<_>>(), &device),
            into_rows: std::array::from_fn(|segment| links(segment, &|row| (row, 1.0), count)),
            into_targets: links(2, &|row| target[row], counters),
            into_sources: links(0, &|row| (rows.sources[row], target[row].1), counters),
            leaves: std::array::from_fn(|field| {
                let (segment, side) = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)][field];
                let specs: Vec<Leaf> = rows.specs[segment].iter().map(|(_, pair)| pair[side]).collect();
                SlotLeaves::new(banks, leaves, field, &specs)
            }),
        })
    }

    /// An endpoint-pair segment's entries: leaf, transfer, leaf (reversed for the adjoint).
    #[allow(clippy::too_many_arguments)]
    fn pair(&self, segment: usize, slot: usize, y: Tensor<2>, s: Tensor<1>, transfer: &Transfer, gates: &Tensor<3>,
        normaliser: &Tensor<2>, adjoint: bool) -> (Tensor<2>, Tensor<1>) {
        let owner = self.owner[segment].clone();
        let (g, n) = (gates.clone().select(0, owner.clone()), normaliser.clone().select(0, owner));
        let fields = [2 * segment - 1, 2 * segment];
        let [first, second] = if adjoint { [fields[1], fields[0]] } else { fields };
        let (y, s) = weigh(y, s, self.leaves[first].at(slot));
        let moved = if adjoint { transfer.backward(y, g, n) } else { transfer.forward(y, g, n) };
        let (y, s) = renormalise(moved, s);
        weigh(y, s, self.leaves[second].at(slot))
    }

    /// Counter messages at R of `slot` `[K,S]` to the counter messages after its o₁.
    fn forward(&self, slot: usize, x: Tensor<2>, scale: Tensor<1>, transfer: &Transfer, gates: &Tensor<3>, normaliser: &Tensor<2>)
        -> (Tensor<2>, Tensor<1>) {
        let (gates, normaliser) = (gates.clone().select(0, self.row_document.clone()), normaliser.clone().select(0, self.row_document.clone()));
        let (y, s) = weigh(x.select(0, self.source.clone()), scale.select(0, self.source.clone()), self.leaves[0].at(slot));
        let (mut x, mut scale) = combine(y, s, &self.into_rows[0]);
        for segment in 1..3 {
            (x, scale) = renormalise(transfer.forward(x, gates.clone(), normaliser.clone()), scale);
            let owner = self.owner[segment].clone();
            let (y, s) = self.pair(segment, slot, x.select(0, owner.clone()), scale.select(0, owner), transfer, &gates, &normaliser, false);
            (x, scale) = combine(y, s, if segment == 1 { &self.into_rows[1] } else { &self.into_targets });
        }
        (x, scale)
    }

    /// The transpose: weights after o₁ of `slot` `[K,S]` to each counter row's weight at R,
    /// Σ over rows from that counter of sign · M_row y_target. Signs are applied only at
    /// the counters, where every sum is the mass of an event.
    fn adjoint(&self, slot: usize, y: Tensor<2>, scale: Tensor<1>, transfer: &Transfer, gates: &Tensor<3>, normaliser: &Tensor<2>)
        -> (Tensor<2>, Tensor<1>) {
        let (gates, normaliser) = (gates.clone().select(0, self.row_document.clone()), normaliser.clone().select(0, self.row_document.clone()));
        let (v, s) = self.pair(2, slot, y.select(0, self.target.clone()), scale.select(0, self.target.clone()), transfer, &gates, &normaliser, true);
        let (mut x, mut scale) = combine(v, s, &self.into_rows[2]);
        (x, scale) = renormalise(transfer.backward(x, gates.clone(), normaliser.clone()), scale);
        let owner = self.owner[1].clone();
        let (v, s) = self.pair(1, slot, x.select(0, owner.clone()), scale.select(0, owner), transfer, &gates, &normaliser, true);
        (x, scale) = combine(v, s, &self.into_rows[1]);
        (x, scale) = renormalise(transfer.backward(x, gates, normaliser), scale);
        let owner = self.owner[0].clone();
        let (v, s) = weigh(x.select(0, owner.clone()), scale.select(0, owner), self.leaves[0].at(slot));
        combine(v, s, &self.into_sources)
    }
}

/// A matched fact found by the backward draw: its slot, the state at the previous o₁ (none
/// at slot 0: the start law) and the state at its own o₁.
#[derive(Debug, Clone, Copy)]
struct Match { slot: usize, fact: usize, previous: Option<usize>, end: usize }

impl ChainCall {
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
    /// others the labelled subsequence avoiding `absent`. One forward pass over (counter, state)
    /// rows keeps every slot's message; log P(E) sums the stops of the last counter row; the
    /// draw goes backward: the stop boundary and state, then at each slot the previous
    /// (counter, state) in proportion to its forward message times the slot's transpose.
    pub fn subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool], uniforms: &ChainUniforms)
        -> SubsequenceDraw {
        let call = self.without_autodiff();
        let (documents, slots, states) = call.dims();
        assert_eq!(facts.len(), documents);
        assert_eq!(absent.len(), documents);
        assert_eq!(exhaustive.len(), documents);
        assert!(slots > 0, "a call with slots");
        let hidden: Vec<ChainEvidence> = call.counts.iter().map(|&n| ChainEvidence::hidden(n)).collect();
        let banks = call.banks(&hidden, false);
        let inputs = call.inputs(&hidden, &hidden, false);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let device = inputs.end.device();
        let mut offsets = vec![0];
        for list in facts { offsets.push(offsets.last().unwrap() + list.len() + 1); }
        let counters = *offsets.last().unwrap();
        let counter_document: Vec<usize> = (0..documents).flat_map(|d| std::iter::repeat_n(d, facts[d].len() + 1)).collect();
        let by_counter = indices(&counter_document, &device);
        let program = Counter::new(&call.counts, facts, absent, exhaustive, &banks, &inputs.leaves, &offsets);
        let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, call.groups, call.groups]))
            .reshape([documents, slots, states]);
        let slot_normaliser = |slot: usize| normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]);
        let (stop0, cont0) = intrinsic.stop_initial(inputs.stop_initial_gate.clone());
        let initial = intrinsic.initial(inputs.initial_gates.clone());
        let start = (initial.clone() + cont0.clone().reshape([documents, 1]).expand([documents, states])).exp();
        let (mut x, mut scale) = renormalise(Tensor::<2>::zeros([counters, states], &device)
            .select_assign(0, indices(&offsets[..documents], &device), start, burn::tensor::IndexingUpdateOp::Add),
            Tensor::<1>::zeros([counters], &device));
        let (mut messages, mut scales, mut stops, mut conts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for slot in 0..slots {
            let (gates, n) = (inputs.gate(slot), slot_normaliser(slot));
            if slot > 0 {
                (x, scale) = renormalise(transfer.forward(x, gates.clone().select(0, by_counter.clone()), n.clone().select(0, by_counter.clone())), scale);
            }
            let (out, out_scale) = match &program {
                Some(program) => program.forward(slot, x, scale, &transfer, &gates, &n),
                None => (Tensor::zeros([counters, states], &device), Tensor::full([counters], f32::NEG_INFINITY, &device)),
            };
            let (stop, cont) = inputs.stop(&intrinsic, slot + 1);
            x = out.clone() * cont.clone().select(0, by_counter.clone()).exp();
            scale = out_scale.clone();
            messages.push(out);
            scales.push(out_scale);
            stops.push(stop);
            conts.push(cont);
        }
        // One host copy of what the draw reads: messages after each slot's o₁ `[Q,K,S]` with
        // their scales `[Q,K]`, stop / continue logs at boundary c ≥ 1 (index c − 1) `[Q,D,S]`.
        let alpha = host(Tensor::stack::<3>(messages, 0));
        let alpha_scale = host(Tensor::stack::<2>(scales, 0));
        let stop = host(Tensor::stack::<3>(stops, 0));
        let cont = host(Tensor::stack::<3>(conts, 0));
        let ends = host(inputs.end.clone());
        let initial = host(initial);
        let stop0 = host(stop0);
        let message = |slot: usize, row: usize, z: usize| alpha_scale[slot * counters + row] + alpha[(slot * counters + row) * states + z].ln();
        // log P(E) and the stop: boundary c and the state at o₁ of slot c − 1 (none at c = 0).
        let mut log_probability = vec![f64::NEG_INFINITY; documents];
        let mut current: Vec<Option<(usize, usize, usize)>> = vec![None; documents];
        for d in 0..documents {
            let labelled = facts[d].len();
            let row = offsets[d] + labelled;
            let mut options = vec![if labelled == 0 { stop0[d] + ends[d * (slots + 1)] } else { f64::NEG_INFINITY }];
            let mut labels = vec![None];
            for c in 1..=call.counts[d] {
                for z in 0..states {
                    options.push(message(c - 1, row, z) + stop[((c - 1) * documents + d) * states + z] + ends[d * (slots + 1) + c]);
                    labels.push(Some((c - 1, labelled, z)));
                }
            }
            log_probability[d] = log_sum(&options);
            if !log_probability[d].is_finite() { continue; }
            let u = &uniforms.documents[d];
            assert!(u.len() >= ChainUniforms::per_document(call.counts[d]));
            current[d] = labels[draw(&options, u[0])];
        }
        // Backward: from (k′, z′) after slot i, the previous (k, z) after slot i − 1 with weight
        // α_{i−1}(k, z) · continue(z) · [W_i M_{k→k′}](z, z′); k = k′ − 1 is a match of fact k at i.
        let mut matches: Vec<Vec<Match>> = vec![Vec::new(); documents];
        for slot in (0..slots).rev() {
            let active: Vec<usize> = (0..documents).filter(|&d| current[d].is_some_and(|(at, _, _)| at == slot)).collect();
            if active.is_empty() { continue; }
            if slot == 0 {
                for &d in &active {
                    let (_, k, z) = current[d].take().unwrap();
                    assert!(k <= 1, "slot 0 follows the start with no match");
                    if k == 1 { matches[d].push(Match { slot, fact: 0, previous: None, end: z }); }
                }
                continue;
            }
            let mut y = vec![0.0f32; counters * states];
            for &d in &active { let (_, k, z) = current[d].unwrap(); y[(offsets[d] + k) * states + z] = 1.0; }
            let (gates, n) = (inputs.gate(slot), slot_normaliser(slot));
            let program = program.as_ref().expect("a drawn path crosses a program row");
            let (g, s) = program.adjoint(slot, float(y, [counters, states], &device), Tensor::zeros([counters], &device), &transfer, &gates, &n);
            let (g, s) = renormalise(transfer.backward(g, gates.select(0, by_counter.clone()), n.select(0, by_counter.clone())), s);
            let (g, s) = (host(g), host(s));
            for &d in &active {
                let (_, k, z) = current[d].unwrap();
                let mut options = Vec::new();
                let mut labels = Vec::new();
                for previous in [Some(k), k.checked_sub(1)].into_iter().flatten() {
                    let row = offsets[d] + previous;
                    for zz in 0..states {
                        options.push(message(slot - 1, row, zz) + cont[((slot - 1) * documents + d) * states + zz] + g[row * states + zz].ln() + s[row]);
                        labels.push((previous, zz));
                    }
                }
                let (previous, zz) = labels[draw(&options, uniforms.documents[d][1 + 4 * slot])];
                if previous + 1 == k { matches[d].push(Match { slot, fact: previous, previous: Some(zz), end: z }); }
                current[d] = Some((slot - 1, previous, zz));
            }
        }
        let jobs: Vec<(usize, Match)> = matches.iter().enumerate().flat_map(|(d, list)| list.iter().rev().map(move |&m| (d, m))).collect();
        let drawn = call.draw_alternatives(&banks, &inputs.leaves, &inputs.gates, &normalisers, &transfer, &initial, facts, &jobs, uniforms);
        let mut positions = vec![Vec::new(); documents];
        let mut alternatives = vec![Vec::new(); documents];
        for (&(d, m), alternative) in jobs.iter().zip(drawn) {
            positions[d].push(m.slot);
            alternatives[d].push(alternative);
        }
        SubsequenceDraw { log_probability, positions, alternatives }
    }

    /// Each matched fact's alternative given the states around its slot (message at R from the
    /// previous o₁ state, or the start law at slot 0; the state z′ at its o₁): object pair,
    /// then subject pair, then relation, every match in one program per step.
    #[allow(clippy::too_many_arguments)]
    fn draw_alternatives(&self, banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], gates: &Tensor<4>,
        normalisers: &Tensor<3>, transfer: &Transfer, initial: &[f64], facts: &[Vec<TupleSet>], jobs: &[(usize, Match)],
        uniforms: &ChainUniforms) -> Vec<[usize; CHAIN_FIELDS]> {
        if jobs.is_empty() { return Vec::new(); }
        let (documents, slots, states) = self.dims();
        let device = normalisers.device();
        let count = jobs.len();
        let at = indices(&jobs.iter().map(|&(d, m)| d * slots + m.slot).collect::<Vec<_>>(), &device);
        let job_gates = gates.clone().reshape([documents * slots, self.groups, self.groups]).select(0, at.clone());
        let job_normaliser = normalisers.clone().reshape([documents * slots, states]).select(0, at);
        // Messages at R up to a constant per job: one-hot previous state through W_i, or the start law.
        let (mut moved, mut start) = (vec![0.0f32; count * states], vec![0.0f32; count * states]);
        for (j, &(d, m)) in jobs.iter().enumerate() {
            match m.previous {
                Some(z) => moved[j * states + z] = 1.0,
                None => for z in 0..states { start[j * states + z] = initial[d * states + z].exp() as f32; },
            }
        }
        let x1 = transfer.forward(float(moved, [count, states], &device), job_gates.clone(), job_normaliser.clone())
            + float(start, [count, states], &device);
        let hidden: Vec<ChainEvidence> = self.counts.iter().map(|&n| ChainEvidence::hidden(n)).collect();
        let choose = |options: Vec<Vec<TupleSet>>, step: usize| -> Vec<usize> {
            let mut rows = Rows::new(banks, leaves, 0);
            let mut owners = Vec::new();
            for (j, list) in options.iter().enumerate() {
                let (d, m) = jobs[j];
                rows.slot = m.slot;
                for choice in list {
                    let row = rows.row(j, j, vec![]);
                    rows.set(row, d, &hidden[d], choice);
                    owners.push(j);
                }
            }
            let program = rows.program(owners.len());
            let (y, s) = program_rows(&program, x1.clone(), Tensor::zeros([count], &device), transfer, job_gates.clone(), job_normaliser.clone(), false);
            let (y, s) = (host(y), host(s));
            let weights: Vec<f64> = owners.iter().enumerate().map(|(r, &j)| y[r * states + jobs[j].1.end].ln() + s[r]).collect();
            let mut first = 0;
            options.iter().enumerate().map(|(j, list)| {
                let (d, m) = jobs[j];
                let pick = draw(&weights[first..first + list.len()], uniforms.documents[d][2 + step + 4 * m.slot]);
                first += list.len();
                pick
            }).collect()
        };
        let sets: Vec<&TupleSet> = jobs.iter().map(|&(d, m)| &facts[d][m.fact]).collect();
        let objects: Vec<[usize; 2]> = choose(sets.iter().map(|set| set.objects.iter().map(|&o| TupleSet { objects: vec![o], ..(*set).clone() })
            .collect()).collect(), 0).into_iter().zip(&sets).map(|(i, set)| set.objects[i]).collect();
        let subjects: Vec<[usize; 2]> = choose(sets.iter().zip(&objects).map(|(set, &object)| set.subjects.iter()
            .map(|&s| TupleSet { relations: set.relations.clone(), subjects: vec![s], objects: vec![object] }).collect()).collect(), 1)
            .into_iter().zip(&sets).map(|(i, set)| set.subjects[i]).collect();
        let relations: Vec<usize> = choose(sets.iter().zip(objects.iter().zip(&subjects)).map(|(set, (&object, &subject))| set.relations.iter()
            .map(|&r| TupleSet { relations: vec![r], subjects: vec![subject], objects: vec![object] }).collect()).collect(), 2)
            .into_iter().zip(&sets).map(|(i, set)| set.relations[i]).collect();
        (0..count).map(|j| [relations[j], subjects[j][0], subjects[j][1], objects[j][0], objects[j][1]]).collect()
    }
}

/// The former path (a program per slot, probes for the continuation mass, a forward draw
/// per document), kept only to check the new one against it.
#[cfg(test)]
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

    pub(crate) fn subsequence_reference(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool], uniforms: &ChainUniforms)
        -> SubsequenceDraw {
        use crate::chain_kernels::{log_add, safe_log, slot_program};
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
