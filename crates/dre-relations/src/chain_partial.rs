//! Tuple-set constraints inside one slot and the partial-label likelihood (plan §A1.6,
//! §A1.7). A slot with absent tuples 𝒩, a gap constraint or supplied mention pairs
//! is evaluated as rows. With excluded sets the rows partition the document's allowed
//! tuples outside their union (relations in no set; subject pairs in no set with a group of
//! relations that exclude the same pairs; object pairs in no set with such a group and a group
//! of its subject pairs that exclude the same objects), so every row has nonnegative mass, no
//! mass is a difference, and the rows grow with the distinct exclusion patterns, not with the
//! sets. M(F) − Σ M(X) needed disjoint
//! sets (a conjunction with c revealed lists every absent set twice and subtracted the
//! absent mass twice: r19 step 7994) and loses all relative precision in f32 where the
//! excluded tuples carry nearly all of a state's mass.
//! The labelled facts A₁ < … < A_L as an ordered subsequence: the counter recursion
//! (match: M(A_{k+1}) to k + 1; gap: M(F) − M(A_{k+1}) − M(𝒩) at k) as one program for
//! every slot, its exact log P(E) from the forward messages, and one exact posterior draw
use std::collections::{BTreeMap, BTreeSet};

use crate::chain_kernels::{Gated, Layout, Leaf, Links, Segment, SlotProgram, Transfer, combine, complement_leaves, program_rows, renormalise, weigh};
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::failure::FailureKind;
use crate::plan::{boolean, float, int};

fn allowed(evidence: &ChainEvidence, slot: usize, field: usize, value: usize) -> bool {
    match &evidence.fields[slot][field] { FieldEvidence::Values(values) => values.contains(&value), FieldEvidence::Hidden => true }
}

fn indices(list: &[usize], device: &Device) -> Tensor<1, Int> {
    int(list.iter().map(|&index| index as i32).collect(), [list.len()], device)
}

/// Leaf rows `[P,S]` of one field for a list of (slot, specification).
fn leaf_rows(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, specs: &[(usize, Leaf)],
    masks: &[Vec<usize>]) -> Tensor<2> {
    let bank = &banks[field];
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let plain: Vec<usize> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Plain(d) => Some(d * slots + slot), _ => None }).collect();
    let values: Vec<(usize, usize, usize)> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Value(d, v) => Some((d, slot, v)), _ => None }).collect();
    let complements: Vec<(usize, usize, &[usize])> = specs.iter()
        .filter_map(|&(slot, spec)| match spec { Leaf::Except(d, m) => Some((d, slot, masks[m].as_slice())), _ => None }).collect();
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
    if !complements.is_empty() { parts.push(complement_leaves(bank, &complements)); }
    let (mut next_plain, mut next_value, mut next_complement) = (0, plain.len(), plain.len() + values.len());
    let order: Vec<usize> = specs.iter().map(|&(_, spec)| {
        let next = match spec { Leaf::Plain(_) => &mut next_plain, Leaf::Value(..) => &mut next_value, Leaf::Except(..) => &mut next_complement };
        *next += 1;
        *next - 1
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
        let value = |spec: &Leaf| match *spec {
            Leaf::Value(d, v) => (d, v),
            Leaf::Plain(d) => (d, 0),
            Leaf::Except(..) => unreachable!("the counter recursion has no complement entries"),
        };
        let plain = boolean(specs.iter().map(|spec| matches!(spec, Leaf::Plain(_))).collect(), [1, count], &device);
        let at = indices(&(0..slots).flat_map(|slot| specs.iter().map(move |spec| { let (d, v) = value(spec); (d * slots + slot) * classes + v }))
            .collect::<Vec<_>>(), &device);
        let mut score = bank.potential.clone().reshape([documents * slots * classes]).select(0, at.clone());
        if let Some(soft) = &bank.soft { score = score + soft.clone().reshape([documents * slots * classes]).select(0, at); }
        let score = score.reshape([slots, count]).mask_fill(plain.clone().expand([slots, count]), 0.0);
        let base = bank.table.clone().reshape([documents * classes, states])
            .select(0, indices(&specs.iter().map(|spec| { let (d, v) = value(spec); d * classes + v }).collect::<Vec<_>>(), &device))
            .mask_fill(plain.reshape([count, 1]).expand([count, states]), 0.0);
        let rows = indices(&specs.iter().map(|spec| match *spec { Leaf::Plain(d) => documents + d, _ => value(spec).0 }).collect::<Vec<_>>(), &device);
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
    masks: Vec<Vec<usize>>,
}

impl<'a> Rows<'a> {
    fn new(banks: &'a [FieldBank; CHAIN_FIELDS], leaves: &'a [Tensor<3>; CHAIN_FIELDS], slot: usize) -> Self {
        Self { banks, leaves, slot, sources: Vec::new(), gates: Vec::new(), targets: Vec::new(),
            owners: Default::default(), specs: Default::default(), masks: Vec::new() }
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
        self.pairs_outside(1, row, document, evidence, &BTreeSet::new());
        self.pairs_outside(2, row, document, evidence, &BTreeSet::new());
    }

    /// A complement leaf of `field` at this slot: the evidence's values outside `excluded`.
    fn except(&mut self, document: usize, evidence: &ChainEvidence, field: usize, excluded: impl Iterator<Item = usize>) -> Leaf {
        let mut mask: BTreeSet<usize> = excluded.collect();
        if let FieldEvidence::Values(values) = &evidence.fields[self.slot][field] {
            mask.extend((0..self.banks[field].potential.dims()[2]).filter(|value| !values.contains(value)));
        }
        self.masks.push(mask.into_iter().collect());
        Leaf::Except(document, self.masks.len() - 1)
    }

    /// The endpoint pairs of `segment` (1 subject, 2 object) the evidence allows, outside
    /// `excluded`: supplied mention pairs one by one; otherwise starts outside the excluded
    /// starts with any end, then each excluded start with the ends outside its excluded ends.
    /// With nothing excluded and no supplied mentions, the plain leaves.
    fn pairs_outside(&mut self, segment: usize, row: usize, document: usize, evidence: &ChainEvidence, excluded: &BTreeSet<[usize; 2]>) {
        let fields = [2 * segment - 1, 2 * segment];
        if let Some(mentions) = &evidence.supplied_mentions {
            for &[start, end] in mentions {
                if !excluded.contains(&[start, end]) && allowed(evidence, self.slot, fields[0], start) && allowed(evidence, self.slot, fields[1], end) {
                    self.entry(segment, row, [Leaf::Value(document, start), Leaf::Value(document, end)]);
                }
            }
            return;
        }
        if excluded.is_empty() { self.entry(segment, row, [Leaf::Plain(document); 2]); return; }
        let starts: BTreeSet<usize> = excluded.iter().map(|pair| pair[0]).collect();
        let first = self.except(document, evidence, fields[0], starts.iter().copied());
        self.entry(segment, row, [first, Leaf::Plain(document)]);
        for start in starts {
            if !allowed(evidence, self.slot, fields[0], start) { continue; }
            let second = self.except(document, evidence, fields[1], excluded.range([start, 0]..=[start, usize::MAX]).map(|pair| pair[1]));
            self.entry(segment, row, [Leaf::Value(document, start), second]);
        }
    }

    /// The document's own slot outside the union of `sets` (plan §A1.7) as rows of
    /// nonnegative mass that partition its allowed tuples: relations in no set; per group of
    /// relations whose excluded (subject pair → object pairs) maps are equal, subject pairs in
    /// no set with them; per such group and group of its subject pairs with equal excluded
    /// object pairs, object pairs outside those. A row's relation and subject segments sum the
    /// group's values, so the rows grow with the distinct exclusion patterns, not with the sets
    /// (one annotated pair's false labels make one group whatever their number). No mass is
    /// formed as a difference, so every message, adjoint and flow of the slot is a sum of
    /// nonnegative terms, and overlapping sets are excluded once.
    fn avoiding(&mut self, source: usize, document: usize, evidence: &ChainEvidence, sets: &[&TupleSet]) {
        let (excluded, groups) = exclusion_groups(sets.iter().copied());
        let row = self.row(source, document, vec![(document, 1.0)]);
        let relations = self.except(document, evidence, 0, excluded.into_iter());
        self.entry(0, row, [relations; 2]);
        self.pairs_outside(1, row, document, evidence, &BTreeSet::new());
        self.pairs_outside(2, row, document, evidence, &BTreeSet::new());
        for (mut relations, mut subjects) in groups {
            relations.retain(|&relation| allowed(evidence, self.slot, 0, relation));
            if relations.is_empty() { continue; }
            let row = self.row(source, document, vec![(document, 1.0)]);
            for &relation in &relations { self.entry(0, row, [Leaf::Value(document, relation); 2]); }
            self.pairs_outside(1, row, document, evidence, &subjects.keys().copied().collect());
            self.pairs_outside(2, row, document, evidence, &BTreeSet::new());
            subjects.retain(|&subject, _| evidence.supplied_mentions.as_ref().is_none_or(|m| m.contains(&subject))
                && allowed(evidence, self.slot, 1, subject[0]) && allowed(evidence, self.slot, 2, subject[1]));
            for (objects, pairs) in by_objects(subjects) {
                let row = self.row(source, document, vec![(document, 1.0)]);
                for &relation in &relations { self.entry(0, row, [Leaf::Value(document, relation); 2]); }
                for [start, end] in pairs { self.entry(1, row, [Leaf::Value(document, start), Leaf::Value(document, end)]); }
                self.pairs_outside(2, row, document, evidence, &objects);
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
                    leaf_rows(self.banks, self.leaves, fields[side], &specs, &self.masks)
                }).collect(),
                specs: (0..count).map(|side| self.specs[segment].iter().map(|&(slot, pair)| (slot, pair[side])).collect()).collect(),
            }
        });
        SlotProgram { sources: self.sources, gates: self.gates, segments, targets: self.targets, outputs, masks: self.masks }
    }
}

/// Excluded object pairs of each excluded subject pair, for one relation.
type Subjects = BTreeMap<[usize; 2], BTreeSet<[usize; 2]>>;

/// The union of `sets` as one (subject pair → object pairs) map per relation: every excluded
/// relation, and the groups of relations whose maps are equal (plan §A1.7, grouping).
fn exclusion_groups<'a>(sets: impl IntoIterator<Item = &'a TupleSet>) -> (Vec<usize>, Vec<(Vec<usize>, Subjects)>) {
    let mut excluded = BTreeMap::<usize, Subjects>::new();
    for set in sets {
        for &relation in &set.relations {
            let subjects = excluded.entry(relation).or_default();
            for &subject in &set.subjects { subjects.entry(subject).or_default().extend(set.objects.iter().copied()); }
        }
    }
    let relations = excluded.keys().copied().collect();
    let mut groups = BTreeMap::<Subjects, Vec<usize>>::new();
    for (relation, subjects) in excluded { groups.entry(subjects).or_default().push(relation); }
    (relations, groups.into_iter().map(|(subjects, relations)| (relations, subjects)).collect())
}

/// One map's subject pairs grouped by their equal object pairs.
fn by_objects(subjects: Subjects) -> BTreeMap<BTreeSet<[usize; 2]>, Vec<[usize; 2]>> {
    let mut groups = BTreeMap::<BTreeSet<[usize; 2]>, Vec<[usize; 2]>>::new();
    for (subject, objects) in subjects { groups.entry(objects).or_default().push(subject); }
    groups
}

/// The union of `sets` as disjoint products: one per group of relations with equal maps and
/// group of their subject pairs with equal object pairs. Exact for overlapping sets too.
fn disjoint_products(sets: &[TupleSet]) -> Vec<TupleSet> {
    exclusion_groups(sets).1.into_iter().flat_map(|(relations, subjects)| by_objects(subjects).into_iter()
        .map(move |(objects, subjects)| TupleSet { relations: relations.clone(), subjects, objects: objects.into_iter().collect() }))
        .collect()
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
            if slot >= call.counts[document] {
                let row = rows.row(document, document, vec![(document, 1.0)]);
                for segment in 0..3 { rows.entry(segment, row, [Leaf::Plain(document); 2]); }
                continue;
            }
            let sets = exclusions(evidence, slot);
            if sets.is_empty() {
                let row = rows.row(document, document, vec![(document, 1.0)]);
                rows.plain(row, document, evidence);
            } else {
                rows.avoiding(document, document, evidence, &sets);
            }
        }
        Some(rows.program(documents))
    }).collect()
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    dre_core::profile::host_readback("chain_partial", || tensor.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy"))
        .into_iter().map(f64::from).collect()
}

fn draw(log_weights: &[f64], uniform: f64) -> Result<usize, String> {
    let shift = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !shift.is_finite() { return Err(FailureKind::DocumentDraw.error(format_args!("a draw from an impossible event (largest log weight {shift})"))); }
    let total: f64 = log_weights.iter().map(|w| (w - shift).exp()).sum();
    let mut cumulative = 0.0;
    let mut last = 0;
    for (index, &w) in log_weights.iter().enumerate() {
        if w == f64::NEG_INFINITY { continue; }
        last = index;
        cumulative += (w - shift).exp() / total;
        if uniform < cumulative { return Ok(index); }
    }
    Ok(last)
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
/// k → k + 1, +1), each disjoint product of the absent sets (k → k, −1). An exhaustive document has only A_k
/// (k → k + 1), so slot k holds fact k. Rows outside the band k ≤ slot, L − k ≤ count − slot
/// carry zero mass or never reach the stop, so one program serves every slot.
struct Counter {
    row_layout: Layout,
    /// Per segment (relation, subject pair, object pair): entry rows and document layouts.
    owner: [Tensor<1, Int>; 3],
    entry_layout: [Layout; 3],
    /// Relation entries' source counter rows; object entries' target counter rows.
    source: Tensor<1, Int>,
    target: Tensor<1, Int>,
    /// Entries into their rows, per segment.
    into_rows: [Links; 3],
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
            // The absent sets as disjoint products: one row per exclusion pattern, not per set.
            let products = disjoint_products(&absent[document]);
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
                for set in &products { add(Some(set), counter, -1.0); }
            }
        }
        if rows.sources.is_empty() { return None; }
        let count = rows.sources.len();
        let counters = *offsets.last().unwrap();
        let target: Vec<(usize, f32)> = rows.targets.iter().map(|targets| targets[0]).collect();
        let owners = &rows.owners;
        let links = |segment: usize, to: &dyn Fn(usize) -> (usize, f32), outputs: usize| Links::new(&owners[segment].iter().enumerate()
            .map(|(entry, &row)| { let (to, sign) = to(row); (entry, to, sign) }).collect::<Vec<_>>(), outputs, &device);
        let row_documents = rows.gates.clone();
        let entry_documents: [Vec<usize>; 3] = std::array::from_fn(|segment| owners[segment].iter().map(|&row| rows.gates[row]).collect());
        Some(Self {
            row_layout: Layout::new(&row_documents, banks[0].potential.dims()[0], &device),
            owner: std::array::from_fn(|segment| indices(&owners[segment], &device)),
            entry_layout: std::array::from_fn(|segment| Layout::new(&entry_documents[segment], banks[0].potential.dims()[0], &device)),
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
    fn pair(&self, segment: usize, slot: usize, y: Tensor<2>, s: Tensor<1>, gated: &Gated, adjoint: bool) -> (Tensor<2>, Tensor<1>) {
        let fields = [2 * segment - 1, 2 * segment];
        let [first, second] = if adjoint { [fields[1], fields[0]] } else { fields };
        let (y, s) = weigh(y, s, self.leaves[first].at(slot));
        let moved = if adjoint { gated.backward(y, &self.entry_layout[segment]) } else { gated.forward(y, &self.entry_layout[segment]) };
        let (y, s) = renormalise(moved, s);
        weigh(y, s, self.leaves[second].at(slot))
    }

    /// Counter messages at R of `slot` `[K,S]` to the counter messages after its o₁.
    fn forward(&self, slot: usize, x: Tensor<2>, scale: Tensor<1>, gated: &Gated) -> (Tensor<2>, Tensor<1>) {
        let (y, s) = weigh(x.select(0, self.source.clone()), scale.select(0, self.source.clone()), self.leaves[0].at(slot));
        let (mut x, mut scale) = combine(y, s, &self.into_rows[0]);
        for segment in 1..3 {
            (x, scale) = renormalise(gated.forward(x, &self.row_layout), scale);
            let owner = self.owner[segment].clone();
            let (y, s) = self.pair(segment, slot, x.select(0, owner.clone()), scale.select(0, owner), gated, false);
            (x, scale) = combine(y, s, if segment == 1 { &self.into_rows[1] } else { &self.into_targets });
        }
        (x, scale)
    }

    /// The transpose of one slot's counter program.
    fn adjoint(&self, slot: usize, y: Tensor<2>, scale: Tensor<1>, gated: &Gated) -> (Tensor<2>, Tensor<1>) {
        let (v, s) = self.pair(2, slot, y.select(0, self.target.clone()), scale.select(0, self.target.clone()), gated, true);
        let (mut x, mut scale) = combine(v, s, &self.into_rows[2]);
        (x, scale) = renormalise(gated.backward(x, &self.row_layout), scale);
        let owner = self.owner[1].clone();
        let (v, s) = self.pair(1, slot, x.select(0, owner.clone()), scale.select(0, owner), gated, true);
        (x, scale) = combine(v, s, &self.into_rows[1]);
        (x, scale) = renormalise(gated.backward(x, &self.row_layout), scale);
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
        -> Result<SubsequenceDraw, String> {
        self.subsequence(facts, absent, &vec![false; facts.len()], uniforms)
    }

    /// Exhaustive documents (plan §A1.7): slots 0..L−1 hold the gold facts, END at L.
    /// log P of that event and one posterior draw of each fact's alternative.
    pub fn exhaustive_alternatives(&self, facts: &[Vec<TupleSet>], uniforms: &ChainUniforms) -> Result<SubsequenceDraw, String> {
        self.subsequence(facts, &vec![Vec::new(); facts.len()], &vec![true; facts.len()], uniforms)
    }

    /// Both events in one call: exhaustive documents (flag set) take the exhaustive event, the
    /// others the labelled subsequence avoiding `absent`. One forward pass over (counter, state)
    /// rows keeps every slot's message; log P(E) sums the stops of the last counter row; the
    /// draw goes backward: the stop boundary and state, then at each slot the previous
    /// (counter, state) in proportion to its forward message times the slot's transpose.
    /// Inputs and draws that cannot be taken are errors, so a training update fails and is retried
    /// or skipped instead of stopping the process.
    pub fn subsequence(&self, facts: &[Vec<TupleSet>], absent: &[Vec<TupleSet>], exhaustive: &[bool], uniforms: &ChainUniforms)
        -> Result<SubsequenceDraw, String> {
        let call = self.without_autodiff();
        let (documents, slots, states) = call.dims();
        if facts.len() != documents || absent.len() != documents || exhaustive.len() != documents || uniforms.documents.len() < documents {
            return Err(format!("subsequence inputs for {} / {} / {} / {} documents, the call has {documents}",
                facts.len(), absent.len(), exhaustive.len(), uniforms.documents.len()));
        }
        if slots == 0 { return Err("subsequence of a call without slots".into()); }
        let hidden: Vec<ChainEvidence> = call.counts.iter().map(|&n| ChainEvidence::hidden(n)).collect();
        let banks = call.banks(&hidden);
        let inputs = call.inputs(&hidden, &hidden);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let device = inputs.end.device();
        let mut offsets = vec![0];
        for list in facts { offsets.push(offsets.last().unwrap() + list.len() + 1); }
        let counters = *offsets.last().unwrap();
        let counter_document: Vec<usize> = (0..documents).flat_map(|d| std::iter::repeat_n(d, facts[d].len() + 1)).collect();
        let by_counter = indices(&counter_document, &device);
        let counter_layout = Layout::new(&counter_document, documents, &device);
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
            let gated = transfer.gated(gates, n);
            if slot > 0 {
                (x, scale) = renormalise(gated.forward(x, &counter_layout), scale);
            }
            let (out, out_scale) = match &program {
                Some(program) => program.forward(slot, x, scale, &gated),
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
            if u.len() < ChainUniforms::per_document(call.counts[d]) {
                return Err(FailureKind::DocumentDraw.error(format_args!("document {d}: {} uniforms for {} slots", u.len(), call.counts[d])));
            }
            current[d] = labels[draw(&options, u[0])?];
        }
        // Backward: from (k′, z′) after slot i, the previous (k, z) after slot i − 1 with weight
        // α_{i−1}(k, z) · continue(z) · [W_i M_{k→k′}](z, z′); k = k′ − 1 is a match of fact k at i.
        let mut matches: Vec<Vec<Match>> = vec![Vec::new(); documents];
        for slot in (0..slots).rev() {
            let active: Vec<usize> = (0..documents).filter(|&d| current[d].is_some_and(|(at, _, _)| at == slot)).collect();
            if active.is_empty() { continue; }
            if slot == 0 {
                for &d in &active {
                    let (_, k, z) = current[d].take().ok_or("an active document without a drawn state")?;
                    if k > 1 { return Err(FailureKind::DocumentDraw.error(format_args!("document {d}: the draw reached slot 0 at counter {k}; slot 0 follows the start"))); }
                    if k == 1 { matches[d].push(Match { slot, fact: 0, previous: None, end: z }); }
                }
                continue;
            }
            let mut y = vec![0.0f32; counters * states];
            for &d in &active { let (_, k, z) = current[d].ok_or("an active document without a drawn state")?; y[(offsets[d] + k) * states + z] = 1.0; }
            let (gates, n) = (inputs.gate(slot), slot_normaliser(slot));
            let gated = transfer.gated(gates, n);
            let program = program.as_ref().ok_or("a drawn path crosses a slot with no program row")?;
            let (g, s) = program.adjoint(slot, float(y, [counters, states], &device), Tensor::zeros([counters], &device), &gated);
            let (g, s) = renormalise(gated.backward(g, &counter_layout), s);
            let (g, s) = (host(g), host(s));
            for &d in &active {
                let (_, k, z) = current[d].ok_or("an active document without a drawn state")?;
                let mut options = Vec::new();
                let mut labels = Vec::new();
                for previous in [Some(k), k.checked_sub(1)].into_iter().flatten() {
                    let row = offsets[d] + previous;
                    for zz in 0..states {
                        options.push(message(slot - 1, row, zz) + cont[((slot - 1) * documents + d) * states + zz] + g[row * states + zz].ln() + s[row]);
                        labels.push((previous, zz));
                    }
                }
                let (previous, zz) = labels[draw(&options, uniforms.documents[d][1 + 4 * slot])?];
                if previous + 1 == k { matches[d].push(Match { slot, fact: previous, previous: Some(zz), end: z }); }
                current[d] = Some((slot - 1, previous, zz));
            }
        }
        let jobs: Vec<(usize, Match)> = matches.iter().enumerate().flat_map(|(d, list)| list.iter().rev().map(move |&m| (d, m))).collect();
        let drawn = call.draw_alternatives(&banks, &inputs.leaves, &inputs.gates, &normalisers, &transfer, &initial, facts, &jobs, uniforms)?;
        let mut positions = vec![Vec::new(); documents];
        let mut alternatives = vec![Vec::new(); documents];
        for (&(d, m), alternative) in jobs.iter().zip(drawn) {
            positions[d].push(m.slot);
            alternatives[d].push(alternative);
        }
        Ok(SubsequenceDraw { log_probability, positions, alternatives })
    }

    /// Each matched fact's alternative given the states around its slot (message at R from the
    /// previous o₁ state, or the start law at slot 0; the state z′ at its o₁): object pair,
    /// then subject pair, then relation, every match in one program per step.
    #[allow(clippy::too_many_arguments)]
    fn draw_alternatives(&self, banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], gates: &Tensor<4>,
        normalisers: &Tensor<3>, transfer: &Transfer, initial: &[f64], facts: &[Vec<TupleSet>], jobs: &[(usize, Match)],
        uniforms: &ChainUniforms) -> Result<Vec<[usize; CHAIN_FIELDS]>, String> {
        if jobs.is_empty() { return Ok(Vec::new()); }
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
        let job_transfer = transfer.gated(job_gates.clone(), job_normaliser.clone());
        let x1 = job_transfer.forward(float(moved, [count, states], &device), &crate::chain_kernels::Layout::own(count))
            + float(start, [count, states], &device);
        let hidden: Vec<ChainEvidence> = self.counts.iter().map(|&n| ChainEvidence::hidden(n)).collect();
        let choose = |options: Vec<Vec<TupleSet>>, step: usize| -> Result<Vec<usize>, String> {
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
            let (y, s) = program_rows(&program, x1.clone(), Tensor::zeros([count], &device), &job_transfer, None);
            let (y, s) = (host(y), host(s));
            let weights: Vec<f64> = owners.iter().enumerate().map(|(r, &j)| y[r * states + jobs[j].1.end].ln() + s[r]).collect();
            let mut first = 0;
            options.iter().enumerate().map(|(j, list)| {
                let (d, m) = jobs[j];
                let pick = draw(&weights[first..first + list.len()], uniforms.documents[d][2 + step + 4 * m.slot]);
                first += list.len();
                pick
            }).collect::<Result<Vec<_>, _>>()
        };
        let sets: Vec<&TupleSet> = jobs.iter().map(|&(d, m)| &facts[d][m.fact]).collect();
        let objects: Vec<[usize; 2]> = choose(sets.iter().map(|set| set.objects.iter().map(|&o| TupleSet { objects: vec![o], ..(*set).clone() })
            .collect()).collect(), 0)?.into_iter().zip(&sets).map(|(i, set)| set.objects[i]).collect();
        let subjects: Vec<[usize; 2]> = choose(sets.iter().zip(&objects).map(|(set, &object)| set.subjects.iter()
            .map(|&s| TupleSet { relations: set.relations.clone(), subjects: vec![s], objects: vec![object] }).collect()).collect(), 1)?
            .into_iter().zip(&sets).map(|(i, set)| set.subjects[i]).collect();
        let relations: Vec<usize> = choose(sets.iter().zip(objects.iter().zip(&subjects)).map(|(set, (&object, &subject))| set.relations.iter()
            .map(|&r| TupleSet { relations: vec![r], subjects: vec![subject], objects: vec![object] }).collect()).collect(), 2)?
            .into_iter().zip(&sets).map(|(i, set)| set.relations[i]).collect();
        Ok((0..count).map(|j| [relations[j], subjects[j][0], subjects[j][1], objects[j][0], objects[j][1]]).collect())
    }
}
