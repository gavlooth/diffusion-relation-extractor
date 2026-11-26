//! Checked-negative tuple sets are excluded by partitioning the remaining positive
//! tuples into disjoint rows. Grouping relations and subject pairs with identical
//! exclusions avoids subtracting nearly equal masses or subtracting an overlap twice.
//! Supplied mentions constrain whole start/end pairs, not independent endpoints.
use std::collections::{BTreeMap, BTreeSet};

use crate::chain_kernels::{AliasEntry, Leaf, Segment, SlotProgram, complement_leaves, endpoint_leaves, endpoint_values};
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::pointer::PointerEndpoint;
use crate::plan::int;

fn allowed(evidence: &ChainEvidence, slot: usize, field: usize, value: usize) -> bool {
    match &evidence.fields[slot][field] {
        FieldEvidence::Values(values) => values.contains(&value),
        FieldEvidence::EndpointValues(points) => points.iter().any(|point| point.token == value),
        FieldEvidence::Hidden => true,
    }
}

fn allowed_endpoint(evidence: &ChainEvidence, slot: usize, field: usize, endpoint: PointerEndpoint) -> bool {
    match &evidence.fields[slot][field] {
        FieldEvidence::Values(values) => values.contains(&endpoint.token),
        FieldEvidence::EndpointValues(points) => points.contains(&endpoint),
        FieldEvidence::Hidden => true,
    }
}

fn indices(list: &[usize], device: &Device) -> Tensor<1, Int> {
    int(list.iter().map(|&index| index as i32).collect(), [list.len()], device)
}

/// Leaf rows `[P,S]` of one field for a list of (slot, specification).
fn leaf_rows(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, specs: &[(usize, Leaf)],
    masks: &[Vec<usize>],endpoint_masks:&[Vec<PointerEndpoint>]) -> Tensor<2> {
    let bank = &banks[field];
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let plain: Vec<usize> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Plain(d) => Some(d * slots + slot), _ => None }).collect();
    let values: Vec<(usize, usize, usize)> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Value(d, v) => Some((d, slot, v)), _ => None }).collect();
    let complements: Vec<(usize, usize, &[usize])> = specs.iter()
        .filter_map(|&(slot, spec)| match spec { Leaf::Except(d, m) => Some((d, slot, masks[m].as_slice())), _ => None }).collect();
    let points: Vec<_> = specs.iter().filter_map(|&(slot, spec)| match spec {
        Leaf::EndpointValue(d, point) => Some((d, slot, point)),
        _ => None,
    }).collect();
    let sets: Vec<AliasEntry> = specs.iter().filter_map(|&(slot, spec)| match spec {
        Leaf::EndpointSet(d, m) => Some((d, slot, endpoint_masks[m].as_slice(), false)),
        Leaf::EndpointExcept(d, m) => Some((d, slot, endpoint_masks[m].as_slice(), true)),
        _ => None,
    }).collect();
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
    if !points.is_empty() { parts.push(endpoint_values(bank, &points)); }
    if !sets.is_empty() {
        let _alias = dre_core::profile::columns(dre_core::profile::Column::AliasLeaves, 0);
        parts.push(endpoint_leaves(bank, &sets));
    }
    let mut next_plain = 0;
    let mut next_value = plain.len();
    let mut next_complement = next_value + values.len();
    let mut next_point = next_complement + complements.len();
    let mut next_endpoint = next_point + points.len();
    let order: Vec<usize> = specs.iter().map(|&(_, spec)| {
        let next = match spec {
            Leaf::Plain(_) => &mut next_plain,
            Leaf::Value(..) => &mut next_value,
            Leaf::Except(..) => &mut next_complement,
            Leaf::EndpointValue(..) => &mut next_point,
            Leaf::EndpointSet(..) | Leaf::EndpointExcept(..) => &mut next_endpoint,
        };
        *next += 1;
        *next - 1
    }).collect();
    Tensor::cat(parts, 0).select(0, indices(&order, &device))
}

/// Builder of rows and segments; entries take the slot current when they are added.
struct Rows<'a> {
    banks: &'a [FieldBank; CHAIN_FIELDS],
    slot: usize,
    sources: Vec<usize>,
    gates: Vec<usize>,
    targets: Vec<Vec<(usize, f32)>>,
    owners: [Vec<usize>; 3],
    specs: [Vec<(usize, [Leaf; 2])>; 3],
    masks: Vec<Vec<usize>>,
    endpoint_masks: Vec<Vec<PointerEndpoint>>,
}

impl<'a> Rows<'a> {
    fn new(banks: &'a [FieldBank; CHAIN_FIELDS], slot: usize) -> Self {
        Self { banks, slot, sources: Vec::new(), gates: Vec::new(), targets: Vec::new(),
            owners: Default::default(), specs: Default::default(), masks: Vec::new(), endpoint_masks:Vec::new() }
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
        if let Some(empty)=self.banks[field].empty { mask.insert(empty); }
        if let FieldEvidence::Values(values) = &evidence.fields[self.slot][field] {
            mask.extend((0..self.banks[field].potential.dims()[2]).filter(|value| !values.contains(value)));
        }
        self.masks.push(mask.into_iter().collect());
        Leaf::Except(document, self.masks.len() - 1)
    }

    /// An unrestricted end still obeys exact endpoint evidence when its partner
    /// start falls outside a checked-negative set.
    fn endpoint_outside(&mut self, document: usize, evidence: &ChainEvidence, field: usize,
        excluded: &BTreeSet<PointerEndpoint>) -> Leaf {
        let points = match &evidence.fields[self.slot][field] {
            FieldEvidence::EndpointValues(allowed) => allowed.iter().copied()
                .filter(|p| !excluded.contains(p)).collect::<BTreeSet<_>>(),
            _ if excluded.is_empty() => return Leaf::Plain(document),
            FieldEvidence::Hidden => {
                self.endpoint_masks.push(excluded.iter().copied().collect());
                return Leaf::EndpointExcept(document, self.endpoint_masks.len() - 1);
            }
            FieldEvidence::Values(tokens) => {
                let [_, _, positive_tokens, bytes] = self.banks[field].byte_log_probabilities.as_ref().unwrap().dims();
                // The inactive class belongs only to the EMPTY branch; it has no byte aliases.
                tokens.iter().copied().filter(|&token| token < positive_tokens).flat_map(|token| (0..bytes).map(move |byte_offset|
                    PointerEndpoint {token, byte_offset})).filter(|p| !excluded.contains(p)).collect()
            }
        };
        self.endpoint_masks.push(points.into_iter().collect());
        Leaf::EndpointSet(document, self.endpoint_masks.len() - 1)
    }

    /// The endpoint pairs of `segment` (1 subject, 2 object) the evidence allows, outside
    /// `excluded`: supplied mention pairs one by one; otherwise starts outside the excluded
    /// starts with any end, then each excluded start with the ends outside its excluded ends.
    /// With nothing excluded and no supplied mentions, the plain leaves.
    fn pairs_outside(&mut self, segment: usize, row: usize, document: usize, evidence: &ChainEvidence, excluded: &BTreeSet<[PointerEndpoint; 2]>) {
        let fields = [2 * segment - 1, 2 * segment];
        if let Some(mentions) = &evidence.supplied_endpoint_mentions {
            for &[start, end] in mentions {
                if !excluded.contains(&[start, end]) && allowed_endpoint(evidence, self.slot, fields[0], start) && allowed_endpoint(evidence, self.slot, fields[1], end) {
                    self.entry(segment, row, [Leaf::EndpointValue(document, start), Leaf::EndpointValue(document, end)]);
                }
            }
            return;
        }
        if excluded.is_empty() {
            let empty = BTreeSet::new();
            let leaves = fields.map(|field| self.endpoint_outside(document, evidence, field, &empty));
            self.entry(segment, row, leaves);
            return;
        }
        let starts:BTreeSet<PointerEndpoint>=excluded.iter().map(|pair|pair[0]).collect();
        let first = self.endpoint_outside(document, evidence, fields[0], &starts);
        let second = self.endpoint_outside(document, evidence, fields[1], &BTreeSet::new());
        self.entry(segment, row, [first, second]);
        for start in starts {
            if !allowed_endpoint(evidence,self.slot,fields[0],start) {continue;}
            let objects:BTreeSet<PointerEndpoint>=excluded.iter().filter(|pair|pair[0]==start).map(|pair|pair[1]).collect();
            let second = self.endpoint_outside(document, evidence, fields[1], &objects);
            self.entry(segment,row,[Leaf::EndpointValue(document,start),second]);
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
    fn avoiding(&mut self, source: usize, document: usize, evidence: &ChainEvidence) {
        let (excluded, groups) = exclusion_groups(evidence.absent_at(self.slot));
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
            subjects.retain(|&subject, _| evidence.supplied_endpoint_mentions.as_ref().is_none_or(|m| m.contains(&subject))
                && allowed_endpoint(evidence, self.slot, 1, subject[0]) && allowed_endpoint(evidence, self.slot, 2, subject[1]));
            for (objects, pairs) in by_objects(subjects) {
                let row = self.row(source, document, vec![(document, 1.0)]);
                for &relation in &relations { self.entry(0, row, [Leaf::Value(document, relation); 2]); }
                for [start, end] in pairs { self.entry(1, row, [Leaf::EndpointValue(document, start), Leaf::EndpointValue(document, end)]); }
                self.pairs_outside(2, row, document, evidence, &objects);
            }
        }
    }

    /// The slot's program with its segments' leaf rows `leaves[segment][side]`.
    fn program(self, outputs: usize, leaves: [Vec<Tensor<2>>; 3]) -> SlotProgram {
        let mut leaves = leaves.into_iter();
        let segments = std::array::from_fn(|segment| {
            let count = if segment == 0 { 1 } else { 2 };
            Segment {
                owners: self.owners[segment].clone(),
                leaves: leaves.next().expect("leaves of every segment"),
                specs: (0..count).map(|side| self.specs[segment].iter().map(|&(slot, pair)| (slot, pair[side])).collect()).collect(),
            }
        });
        SlotProgram { sources: self.sources, gates: self.gates, segments, targets: self.targets, outputs, masks: self.masks, endpoint_masks:self.endpoint_masks }
    }
}

/// `leaf` with its mask indices moved past `masks` value masks and `endpoint_masks` endpoint masks.
fn offset(leaf: Leaf, masks: usize, endpoint_masks: usize) -> Leaf {
    match leaf {
        Leaf::Except(d, m) => Leaf::Except(d, m + masks),
        Leaf::EndpointSet(d, m) => Leaf::EndpointSet(d, m + endpoint_masks),
        Leaf::EndpointExcept(d, m) => Leaf::EndpointExcept(d, m + endpoint_masks),
        other => other,
    }
}

/// Excluded object pairs of each excluded subject pair, for one relation.
type Subjects = BTreeMap<[PointerEndpoint; 2], BTreeSet<[PointerEndpoint; 2]>>;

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
fn by_objects(subjects: Subjects) -> BTreeMap<BTreeSet<[PointerEndpoint; 2]>, Vec<[PointerEndpoint; 2]>> {
    let mut groups = BTreeMap::<BTreeSet<[PointerEndpoint; 2]>, Vec<[PointerEndpoint; 2]>>::new();
    for (subject, objects) in subjects { groups.entry(objects).or_default().push(subject); }
    groups
}

#[cfg(test)]
thread_local! {
    /// Tests: alias sets take slot programs again, as before their leaf was exact in the plain
    /// chain; the reference the plain path is compared with.
    pub(crate) static ALIAS_PROGRAMS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `slot` takes a slot program: some document has excluded tuples there or supplied
/// mentions. An alias set alone does not; its leaf is exact in the plain chain (`inputs_with`).
pub(crate) fn program_slot(call: &ChainCall, evidence: &[ChainEvidence], slot: usize) -> bool {
    #[cfg(test)]
    let aliases = ALIAS_PROGRAMS.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let aliases = false;
    (0..call.counts.len()).any(|d| slot < call.counts[d]
        && (evidence[d].supplied_endpoint_mentions.is_some() || evidence[d].absent_at(slot).next().is_some()
            || (aliases && evidence[d].fields[slot].iter().any(|field| matches!(field, FieldEvidence::EndpointValues(_))))))
}

/// Slot programs for evidences with tuple-set constraints or supplied mentions.
pub(crate) fn slot_programs(call: &ChainCall, evidence: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
    leaves: &[Tensor<3>; CHAIN_FIELDS]) -> Vec<Option<SlotProgram>> {
    let (documents, slots, _) = call.dims();
    let _setup = dre_core::profile::columns(dre_core::profile::Column::ProgramSetup, 0);
    let builders: Vec<Option<Rows>> = (0..slots).map(|slot| {
        if !program_slot(call, evidence, slot) { return None; }
        let mut rows = Rows::new(banks, slot);
        for (document, evidence) in evidence.iter().enumerate() {
            if slot >= call.counts[document] {
                let row = rows.row(document, document, vec![(document, 1.0)]);
                for segment in 0..3 { rows.entry(segment, row, [Leaf::Plain(document); 2]); }
                continue;
            }
            if evidence.absent_at(slot).next().is_none() {
                let row = rows.row(document, document, vec![(document, 1.0)]);
                rows.plain(row, document, evidence);
            } else {
                rows.avoiding(document, document, evidence);
            }
        }
        Some(rows)
    }).collect();
    // Each segment side's leaf rows of every program slot from one gather (each entry carries its
    // slot), then cut back into the slots' programs.
    let fields: [[usize; 2]; 3] = [[0, 0], [1, 2], [3, 4]];
    let mut cut: Vec<[Vec<Tensor<2>>; 3]> = builders.iter().flatten().map(|_| Default::default()).collect();
    for segment in 0..3 {
        for side in 0..if segment == 0 { 1 } else { 2 } {
            let (mut specs, mut masks, mut endpoint_masks, mut lengths) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for rows in builders.iter().flatten() {
                let (m, e) = (masks.len(), endpoint_masks.len());
                specs.extend(rows.specs[segment].iter().map(|&(slot, pair)| (slot, offset(pair[side], m, e))));
                masks.extend(rows.masks.iter().cloned());
                endpoint_masks.extend(rows.endpoint_masks.iter().cloned());
                lengths.push(rows.specs[segment].len());
            }
            let all = leaf_rows(banks, leaves, fields[segment][side], &specs, &masks, &endpoint_masks);
            let states = all.dims()[1];
            let mut start = 0;
            for (part, length) in cut.iter_mut().zip(lengths) {
                part[segment].push(if length == 0 { Tensor::zeros([0, states], &all.device()) } else { all.clone().slice([start..start + length]) });
                start += length;
            }
        }
    }
    let mut cut = cut.into_iter();
    builders.into_iter().map(|rows| rows.map(|rows| rows.program(documents, cut.next().expect("leaves of every program slot")))).collect()
}

