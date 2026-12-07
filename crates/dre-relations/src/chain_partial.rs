//! Checked-negative tuple sets are excluded by partitioning the remaining positive
//! tuples into disjoint rows. Grouping relations and subject pairs with identical
//! exclusions avoids subtracting nearly equal masses or subtracting an overlap twice.
//! Supplied mentions constrain whole start/end pairs, not independent endpoints.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::chain_kernels::{AliasEntry, Leaf, Segment, SlotProgram, SlotTransfers, complement_leaves, endpoint_leaves, endpoint_values, finite_shift, log_add, log_scatter};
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
    endpoint_matches(&evidence.fields[slot][field], endpoint)
}

fn endpoint_matches(evidence: &FieldEvidence, endpoint: PointerEndpoint) -> bool {
    match evidence {
        FieldEvidence::Values(values) => values.contains(&endpoint.token),
        FieldEvidence::EndpointValues(points) => points.contains(&endpoint),
        FieldEvidence::Hidden => true,
    }
}

fn indices(list: &[usize], device: &Device) -> Tensor<1, Int> {
    int(list.iter().map(|&index| index as i32).collect(), [list.len()], device)
}

pub(crate) fn paired_slot(evidence: &ChainEvidence, slot: usize) -> bool {
    evidence.ordered_endpoints || (0..2).any(|role| evidence.endpoint_pairs(slot, role).is_some())
}

pub(crate) type EndpointRow = (usize, usize, PointerEndpoint);

fn sparse_chunks(entries: &[AliasEntry], states: usize, elements: usize, mut visit: impl FnMut(&[usize], &[EndpointRow])) {
    // The log reduction holds separate point rows, selected maxima, and shifted values.
    let rows = (elements / states / 4).max(1);
    let mut points = entries.iter().enumerate().flat_map(|(index, &(document, slot, points, except))| {
        assert!(!except, "a sparse endpoint union lists its included points");
        points.iter().map(move |&point| (index, (document, slot, point)))
    });
    loop {
        let (groups, points): (Vec<_>, Vec<_>) = points.by_ref().take(rows).unzip();
        if groups.is_empty() { break; }
        visit(&groups, &points);
    }
}

/// Sum only the listed endpoint aliases, with no dense token or byte selection table.
pub(crate) fn sparse_endpoint_leaves(bank: &FieldBank, entries: &[AliasEntry]) -> Tensor<2> {
    sparse_endpoint_leaves_with_limit(bank, entries, crate::chain_gated::GATED_ELEMENTS)
}

fn sparse_endpoint_leaves_with_limit(bank: &FieldBank, entries: &[AliasEntry], elements: usize) -> Tensor<2> {
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let mut parts = Vec::new();
    let mut pending: Option<(usize, Tensor<2>)> = None;
    let mut next = 0;
    sparse_chunks(entries, states, elements, |groups, points| {
        let first = groups[0];
        let last = *groups.last().unwrap();
        let groups: Vec<_> = groups.iter().map(|group| group - first).collect();
        let mut part = log_scatter(endpoint_values(bank, points), &groups, last - first + 1);
        if let Some((index, previous)) = pending.take() {
            if index == first {
                let head = log_add(previous, part.clone().slice([0..1]));
                part = part.slice_assign([0..1], head);
            } else {
                parts.push(previous);
                next = index + 1;
            }
        }
        if first > next {
            parts.push(Tensor::full([first - next, states], f32::NEG_INFINITY, &device));
        }
        if first != last { parts.push(part.clone().slice([0..last - first])); }
        pending = Some((last, part.slice([last - first..last - first + 1])));
        next = last;
    });
    if let Some((index, previous)) = pending {
        parts.push(previous);
        next = index + 1;
    }
    if next < entries.len() {
        parts.push(Tensor::full([entries.len() - next, states], f32::NEG_INFINITY, &device));
    }
    if parts.is_empty() { Tensor::zeros([0, states], &device) } else { Tensor::cat(parts, 0) }
}

/// Split each union's incoming state mass among its exact endpoint aliases.
pub(crate) fn sparse_endpoint_masses(bank: &FieldBank, entries: &[AliasEntry], derivative: Tensor<2>, log: bool,
    consume: impl FnMut(&[EndpointRow], Tensor<2>)) {
    let totals = sparse_endpoint_leaves(bank, entries);
    sparse_endpoint_masses_from_totals(bank, entries, totals, derivative, log, crate::chain_gated::GATED_ELEMENTS, consume);
}

fn sparse_endpoint_masses_from_totals(bank: &FieldBank, entries: &[AliasEntry], totals: Tensor<2>,
    derivative: Tensor<2>, log: bool, elements: usize, mut consume: impl FnMut(&[EndpointRow], Tensor<2>)) {
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    sparse_chunks(entries, states, elements, |groups, points| {
        let groups = indices(groups, &device);
        let share = endpoint_values(bank, points) - finite_shift(totals.clone().select(0, groups.clone()));
        let incoming = derivative.clone().select(0, groups);
        consume(points, if log { share + incoming } else { share.exp() * incoming });
    });
}

/// Leaf rows `[P,S]` of one field for a list of (slot, specification).
fn leaf_rows(banks: &[FieldBank; CHAIN_FIELDS], leaves: &[Tensor<3>; CHAIN_FIELDS], field: usize, specs: &[(usize, Leaf)],
    masks: &[&[usize]], endpoint_masks: &[&[PointerEndpoint]]) -> Tensor<2> {
    let bank = &banks[field];
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.normaliser.dims()[2];
    let device = bank.potential.device();
    let plain: Vec<usize> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Plain(d) => Some(d * slots + slot), _ => None }).collect();
    let values: Vec<(usize, usize, usize)> = specs.iter().filter_map(|&(slot, spec)| match spec { Leaf::Value(d, v) => Some((d, slot, v)), _ => None }).collect();
    let complements: Vec<(usize, usize, &[usize])> = specs.iter()
        .filter_map(|&(slot, spec)| match spec { Leaf::Except(d, m) => Some((d, slot, masks[m])), _ => None }).collect();
    let points: Vec<_> = specs.iter().filter_map(|&(slot, spec)| match spec {
        Leaf::EndpointValue(d, point) => Some((d, slot, point)),
        _ => None,
    }).collect();
    let sparse: Vec<AliasEntry> = specs.iter().filter_map(|&(slot, spec)| match spec {
        Leaf::EndpointSet(d, m) => Some((d, slot, endpoint_masks[m], false)),
        _ => None,
    }).collect();
    let dense: Vec<AliasEntry> = specs.iter().filter_map(|&(slot, spec)| match spec {
        Leaf::EndpointExcept(d, m) => Some((d, slot, endpoint_masks[m], true)),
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
        let table=bank.table_rows(values.iter().map(|&(d,_,value)|(d,value)));
        let normaliser = bank.normaliser.clone().reshape([documents * slots, states])
            .select(0, indices(&values.iter().map(|&(d, slot, _)| d * slots + slot).collect::<Vec<_>>(), &device));
        parts.push(score.reshape([count, 1]).expand([count, states]) + table - finite_shift(normaliser));
    }
    if !complements.is_empty() { parts.push(complement_leaves(bank, &complements)); }
    if !points.is_empty() { parts.push(endpoint_values(bank, &points)); }
    if !sparse.is_empty() || !dense.is_empty() {
        let _alias = dre_core::profile::columns(dre_core::profile::Column::AliasLeaves, 0);
        if !sparse.is_empty() { parts.push(sparse_endpoint_leaves(bank, &sparse)); }
        if !dense.is_empty() { parts.push(endpoint_leaves(bank, &dense)); }
    }
    let mut next_plain = 0;
    let mut next_value = plain.len();
    let mut next_complement = next_value + values.len();
    let mut next_point = next_complement + complements.len();
    let mut next_sparse = next_point + points.len();
    let mut next_dense = next_sparse + sparse.len();
    let order: Vec<usize> = specs.iter().map(|&(_, spec)| {
        let next = match spec {
            Leaf::Plain(_) => &mut next_plain,
            Leaf::Value(..) => &mut next_value,
            Leaf::Except(..) => &mut next_complement,
            Leaf::EndpointValue(..) => &mut next_point,
            Leaf::EndpointSet(..) => &mut next_sparse,
            Leaf::EndpointExcept(..) => &mut next_dense,
        };
        *next += 1;
        *next - 1
    }).collect();
    Tensor::cat(parts, 0).select(0, indices(&order, &device))
}

type EndpointCoordinate = (PointerEndpoint, usize);

#[derive(Debug)]
pub(crate) struct OrderedEndpoints {
    raw: BTreeMap<PointerEndpoint, usize>,
    pub(crate) aliases: Vec<PointerEndpoint>,
    strict_bytes: bool,
    none: PointerEndpoint,
}

impl OrderedEndpoints {
    fn allows(&self, [start, end]: [PointerEndpoint; 2]) -> bool {
        if start != self.none && !self.raw.contains_key(&start) || end != self.none && !self.raw.contains_key(&end) {
            return false;
        }
        start == self.none || end == self.none || (start.token <= end.token
            && (!self.strict_bytes || self.raw[&start] < self.raw[&end]))
    }
}

/// A disjoint rectangle cover of `key(start) <= key(end)` (or `<` for strict byte order).
/// Both slices are sorted by key. Each split emits only the legal cross-half rectangle.
fn ordered_rectangles(starts: &[EndpointCoordinate], ends: &[EndpointCoordinate],
    key: impl Fn(&EndpointCoordinate) -> usize + Copy, strict: bool,
    emit: &mut impl FnMut(&[EndpointCoordinate], &[EndpointCoordinate]) -> bool) -> bool {
    if starts.is_empty() || ends.is_empty() { return true; }
    let (lo_start, hi_start) = (key(&starts[0]), key(starts.last().unwrap()));
    let (lo_end, hi_end) = (key(&ends[0]), key(ends.last().unwrap()));
    let before = |start, end| start < end || !strict && start == end;
    if before(hi_start, lo_end) { return emit(starts, ends); }
    if !before(lo_start, hi_end) { return true; }
    let lo = lo_start.min(lo_end);
    let hi = hi_start.max(hi_end);
    let middle = lo + (hi - lo) / 2;
    let (start_left, start_right) = starts.split_at(starts.partition_point(|point| key(point) <= middle));
    let (end_left, end_right) = ends.split_at(ends.partition_point(|point| key(point) <= middle));
    if !start_left.is_empty() && !end_right.is_empty() && !emit(start_left, end_right) { return false; }
    ordered_rectangles(start_left, end_left, key, strict, emit)
        && ordered_rectangles(start_right, end_right, key, strict, emit)
}

/// One ordered role in one program row. Source coordinates and field banks are shared between
/// slots. Only the current chunk holds rectangles or their state-sized leaves.
#[derive(Clone)]
pub(crate) struct OrderedPair {
    pub(crate) owner: usize,
    document: usize,
    slot: usize,
    geometry: Arc<OrderedEndpoints>,
    fields: [FieldEvidence; 2],
    excluded: BTreeSet<[PointerEndpoint; 2]>,
    #[cfg(test)]
    excluded_points: [BTreeSet<PointerEndpoint>; 2],
    banks: Arc<[FieldBank; CHAIN_FIELDS]>,
}

impl std::fmt::Debug for OrderedPair {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("OrderedPair").field("owner", &self.owner)
            .field("document", &self.document).field("slot", &self.slot)
            .field("aliases", &self.geometry.aliases.len()).finish()
    }
}

impl OrderedPair {
    fn matches(&self, side: usize, point: PointerEndpoint) -> bool {
        #[cfg(test)]
        if self.excluded_points[side].contains(&point) {
            return false;
        }
        endpoint_matches(&self.fields[side], point)
    }

    fn visit(&self, emit: &mut impl FnMut([Vec<PointerEndpoint>; 2]) -> bool) -> bool {
        let geometry = &self.geometry;
        let mut excluded_ends: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for &[start, end] in &self.excluded { excluded_ends.entry(start).or_default().insert(end); }
        let starts: Vec<_> = geometry.raw.iter().filter_map(|(&point, &raw)|
            (self.matches(0, point) && !excluded_ends.contains_key(&point)).then_some((point, raw))).collect();
        let ends: Vec<_> = geometry.raw.iter().filter_map(|(&point, &raw)|
            self.matches(1, point).then_some((point, raw))).collect();
        let none = geometry.none;
        let end_none = self.matches(1, none);
        {
            let mut rectangle = |starts: &[EndpointCoordinate], ends: &[EndpointCoordinate]| emit([
                starts.iter().map(|&(point, _)| point).collect(),
                ends.iter().map(|&(point, _)| point).collect(),
            ]);
            if !ordered_rectangles(&starts, &ends, |point| point.0.token, false, &mut |starts, ends| {
                if geometry.strict_bytes {
                    let min_end = ends.iter().map(|point| point.1).min().unwrap();
                    let max_start = starts.iter().map(|point| point.1).max().unwrap();
                    if max_start < min_end { return rectangle(starts, ends); }
                    let (mut starts, mut ends) = (starts.to_vec(), ends.to_vec());
                    starts.sort_unstable_by_key(|point| point.1);
                    ends.sort_unstable_by_key(|point| point.1);
                    ordered_rectangles(&starts, &ends, |point| point.1, true, &mut rectangle)
                } else {
                    rectangle(starts, ends)
                }
            }) { return false; }
        }
        // NONE is a separate positive class; neither endpoint constrains its partner.
        let all_ends = ends.iter().map(|&(point, _)| point).chain(end_none.then_some(none));
        if self.matches(0, none) && !excluded_ends.contains_key(&none)
            && (!ends.is_empty() || end_none)
            && !emit([vec![none], all_ends.clone().collect()]) { return false; }
        if end_none && !starts.is_empty()
            && !emit([starts.iter().map(|&(point, _)| point).collect(), vec![none]]) { return false; }
        for (start, excluded) in excluded_ends {
            if !self.matches(0, start)
                || start != none && !geometry.raw.contains_key(&start) { continue; }
            let ends: Vec<_> = all_ends.clone().filter(|&end| !excluded.contains(&end) && geometry.allows([start, end])).collect();
            if !ends.is_empty() && !emit([vec![start], ends]) { return false; }
        }
        true
    }
}

#[cfg(test)]
mod ordered_pair_tests {
    use super::*;

    #[test]
    fn wave4a_ordered_pair_skips_empty_end_rectangles_cpu() {
        let device = Device::cpu();
        let call = crate::chain_oracle::Toy::random(4402, 1, 2, 1, 2, 3, false).call(&device);
        let start = PointerEndpoint { token: 0, byte_offset: 0 };
        let end = PointerEndpoint { token: 1, byte_offset: 0 };
        let none = PointerEndpoint { token: 2, byte_offset: 0 };
        let mut pair = OrderedPair { owner: 0, document: 0, slot: 0,
            geometry: Arc::new(OrderedEndpoints { raw: BTreeMap::from([(start, 0), (end, 1)]),
                aliases: vec![start, end, none], strict_bytes: true, none }),
            fields: [FieldEvidence::EndpointValues(vec![none]), FieldEvidence::EndpointValues(Vec::new())],
            excluded: BTreeSet::new(), excluded_points: Default::default(),
            banks: Arc::new(call.banks(&[ChainEvidence::hidden(1)])) };
        assert!(pair.visit(&mut |_| panic!("a NONE start has no legal end")));
        pair.fields = [FieldEvidence::EndpointValues(vec![start]), FieldEvidence::EndpointValues(vec![end])];
        pair.excluded.insert([start, end]);
        assert!(pair.visit(&mut |_| panic!("the only legal end was excluded")));
        pair.excluded.clear();
        let mut rectangles = Vec::new();
        assert!(pair.visit(&mut |rectangle| { rectangles.push(rectangle); true }));
        assert_eq!(rectangles, [[vec![start], vec![end]]]);
    }
}

/// Per-array working allowance in FP32 elements. A transfer's flow padding can include
/// every document, while a chunk's leaves and alias work belong to one document.
const ORDERED_CHUNK_ELEMENTS: usize = 1 << 22;

#[cfg(test)]
thread_local! {
    pub(crate) static ORDERED_TEST_CHUNK_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct OrderedLeafChunk<'a> {
    pub(crate) owner: usize,
    pub(crate) points: &'a [[Vec<PointerEndpoint>; 2]],
    pub(crate) leaves: [Tensor<2>; 2],
    pub(crate) geometry: &'a Arc<OrderedEndpoints>,
    pair: &'a OrderedPair,
    segment: usize,
}

impl OrderedLeafChunk<'_> {
    pub(crate) fn bank(&self, side: usize) -> &FieldBank { &self.pair.banks[2 * self.segment - 1 + side] }

    pub(crate) fn document_slot(&self) -> (usize, usize) { (self.pair.document, self.pair.slot) }

    pub(crate) fn visit_alias_masses(&self, side: usize, derivative: Tensor<2>, log: bool,
        visit: impl FnMut(&[EndpointRow], Tensor<2>)) {
        let entries = self.points.iter().map(|points| (self.pair.document, self.pair.slot, points[side].as_slice(), false)).collect::<Vec<_>>();
        sparse_endpoint_masses_from_totals(self.bank(side), &entries, self.leaves[side].clone(), derivative, log,
            ORDERED_CHUNK_ELEMENTS, visit);
    }
}

fn ordered_leaf_rows(bank: &FieldBank, entries: &[AliasEntry]) -> Tensor<2> {
    let (mut single_rows, mut singles, mut set_rows, mut sets) = (Vec::new(),Vec::new(),Vec::new(),Vec::new());
    for (row,&entry) in entries.iter().enumerate() {
        let (document,slot,points,_) = entry;
        if let [point] = points {
            single_rows.push(row);
            singles.push((document,slot,*point));
        } else {
            set_rows.push(row);
            sets.push(entry);
        }
    }
    if singles.is_empty() { return sparse_endpoint_leaves_with_limit(bank, &sets, ORDERED_CHUNK_ELEMENTS); }
    let singles = endpoint_values(bank,&singles);
    if sets.is_empty() { return singles; }
    let device=singles.device();
    let states=singles.dims()[1];
    let sets=sparse_endpoint_leaves_with_limit(bank,&sets,ORDERED_CHUNK_ELEMENTS);
    use burn::tensor::IndexingUpdateOp::Assign;
    Tensor::zeros([entries.len(),states],&device)
        .select_assign(0,indices(&single_rows,&device),singles,Assign)
        .select_assign(0,indices(&set_rows,&device),sets,Assign)
}

impl SlotProgram {
    /// Visit one chunk of ordered leaves at a time, in the same rectangle order as the sampler.
    pub(crate) fn visit_ordered_chunks(&self, segment: usize, owner: Option<usize>, gated: &SlotTransfers,
        mut visit: impl FnMut(OrderedLeafChunk<'_>) -> bool) {
        let Some(pairs) = segment.checked_sub(1).and_then(|index| self.ordered.get(index)) else { return; };
        let (documents, groups, states) = gated.ordered_shape();
        let limit = (ORDERED_CHUNK_ELEMENTS / documents.max(1) / groups / states).max(1);
        #[cfg(test)]
        let limit = ORDERED_TEST_CHUNK_ROWS.with(|rows| rows.get()).unwrap_or(limit);
        for pair in pairs {
            if owner.is_some_and(|owner| owner != pair.owner) { continue; }
            let mut pending = Vec::new();
            let mut send = |points: &[[Vec<PointerEndpoint>; 2]]| {
                let leaves = std::array::from_fn(|side| {
                    let entries = points.iter().map(|points| (pair.document, pair.slot, points[side].as_slice(), false)).collect::<Vec<_>>();
                    ordered_leaf_rows(&pair.banks[2 * segment - 1 + side], &entries)
                });
                visit(OrderedLeafChunk { owner: pair.owner, points, leaves, geometry: &pair.geometry, pair, segment })
            };
            if !pair.visit(&mut |rectangle| {
                pending.push(rectangle);
                if pending.len() < limit { return true; }
                let more = send(&pending);
                pending.clear();
                more
            }) { return; }
            if !pending.is_empty() && !send(&pending) { return; }
        }
    }
}

/// Builder of rows and segments; entries take the slot current when they are added.
struct Rows<'a> {
    banks: &'a [FieldBank; CHAIN_FIELDS],
    geometry: &'a [Option<Arc<OrderedEndpoints>>],
    ordered_banks: &'a Option<Arc<[FieldBank; CHAIN_FIELDS]>>,
    slot: usize,
    sources: Vec<usize>,
    gates: Vec<usize>,
    plain_documents: Vec<usize>,
    targets: Vec<Vec<(usize, f32)>>,
    owners: [Vec<usize>; 3],
    specs: [Vec<(usize, [Leaf; 2])>; 3],
    masks: Vec<Vec<usize>>,
    endpoint_masks: Vec<Vec<PointerEndpoint>>,
    ordered: [Vec<OrderedPair>; 2],
    #[cfg(test)]
    excluded_points: Option<(usize, BTreeSet<PointerEndpoint>)>,
    #[cfg(test)]
    log_row_weights: Vec<f32>,
}

impl<'a> Rows<'a> {
    fn new(banks: &'a [FieldBank; CHAIN_FIELDS], geometry: &'a [Option<Arc<OrderedEndpoints>>],
        ordered_banks: &'a Option<Arc<[FieldBank; CHAIN_FIELDS]>>, slot: usize) -> Self {
        Self { banks, geometry, ordered_banks, slot, sources: Vec::new(), gates: Vec::new(), plain_documents: Vec::new(), targets: Vec::new(),
            owners: Default::default(), specs: Default::default(), masks: Vec::new(), endpoint_masks:Vec::new(), ordered: Default::default(),
            #[cfg(test)]
            excluded_points: None,
            #[cfg(test)]
            log_row_weights: Vec::new(),
        }
    }

    fn row(&mut self, source: usize, document: usize, targets: Vec<(usize, f32)>) -> usize {
        self.sources.push(source);
        self.gates.push(document);
        self.targets.push(targets);
        #[cfg(test)]
        self.log_row_weights.push(0.0);
        self.sources.len() - 1
    }

    fn entry(&mut self, segment: usize, row: usize, leaves: [Leaf; 2]) {
        self.owners[segment].push(row);
        self.specs[segment].push((self.slot, leaves));
    }

    /// The document's positive branch with no checked-negative tuple sets.
    fn positive(&mut self, row: usize, document: usize, evidence: &ChainEvidence) {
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
        #[cfg(test)]
        let union;
        #[cfg(test)]
        let excluded = if let Some((at, points)) = &self.excluded_points {
            if *at == field {
                union = excluded.union(points).copied().collect();
                &union
            } else {
                excluded
            }
        } else {
            excluded
        };
        let points = match &evidence.fields[self.slot][field] {
            FieldEvidence::EndpointValues(allowed) => allowed.iter().copied()
                .filter(|p| !excluded.contains(p)).collect::<BTreeSet<_>>(),
            _ if excluded.is_empty() => return Leaf::Plain(document),
            FieldEvidence::Hidden => {
                self.endpoint_masks.push(excluded.iter().copied().collect());
                return Leaf::EndpointExcept(document, self.endpoint_masks.len() - 1);
            }
            FieldEvidence::Values(tokens) => {
                let [_, _, positive_tokens, bytes] = self.banks[field].byte_law.as_ref().unwrap().dims();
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
        let role_pairs = evidence.endpoint_pairs(self.slot, segment - 1);
        let supplied = evidence.supplied_endpoint_mentions.as_deref();
        if let Some(mentions) = role_pairs.or(supplied) {
            let shared = role_pairs.and(supplied).map(|pairs| pairs.iter().copied().collect::<BTreeSet<_>>());
            for [start, end] in mentions.iter().copied().collect::<BTreeSet<_>>() {
                let pair = [start, end];
                if !excluded.contains(&pair) && shared.as_ref().is_none_or(|pairs| pairs.contains(&pair))
                    && self.allowed_pair_endpoints(segment, document, evidence, pair) {
                    self.entry(segment, row, [Leaf::EndpointValue(document, start), Leaf::EndpointValue(document, end)]);
                }
            }
            return;
        }
        if let Some(geometry) = &self.geometry[document] {
            self.ordered[segment - 1].push(OrderedPair { owner: row, document, slot: self.slot, geometry: Arc::clone(geometry),
                fields: fields.map(|field| evidence.fields[self.slot][field].clone()), excluded: excluded.clone(),
                #[cfg(test)]
                excluded_points: fields.map(|field| self.excluded_points.as_ref()
                    .filter(|(at, _)| *at == field).map_or_else(BTreeSet::new, |(_, points)| points.clone())),
                banks: Arc::clone(self.ordered_banks.as_ref().expect("ordered banks")) });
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
            if !self.allows_endpoint(evidence,fields[0],start) {continue;}
            let objects:BTreeSet<PointerEndpoint>=excluded.iter().filter(|pair|pair[0]==start).map(|pair|pair[1]).collect();
            let second = self.endpoint_outside(document, evidence, fields[1], &objects);
            self.entry(segment,row,[Leaf::EndpointValue(document,start),second]);
        }
    }

    fn allows_endpoint(&self, evidence: &ChainEvidence, field: usize, point: PointerEndpoint) -> bool {
        #[cfg(test)]
        if self.excluded_points.as_ref().is_some_and(|(at, points)| *at == field && points.contains(&point)) {
            return false;
        }
        allowed_endpoint(evidence, self.slot, field, point)
    }

    fn allowed_pair(&self, segment: usize, document: usize, evidence: &ChainEvidence, pair: [PointerEndpoint; 2]) -> bool {
        evidence.endpoint_pairs(self.slot, segment - 1).is_none_or(|pairs| pairs.contains(&pair))
            && evidence.supplied_endpoint_mentions.as_ref().is_none_or(|pairs| pairs.contains(&pair))
            && self.allowed_pair_endpoints(segment, document, evidence, pair)
    }

    fn allowed_pair_endpoints(&self, segment: usize, document: usize, evidence: &ChainEvidence, pair: [PointerEndpoint; 2]) -> bool {
        let fields = [2 * segment - 1, 2 * segment];
        self.geometry[document].as_ref().is_none_or(|geometry| geometry.allows(pair))
            && fields.into_iter().zip(pair).all(|(field, point)| {
                let [documents, _, tokens, bytes] = self.banks[field].byte_law.as_ref().unwrap().dims();
                document < documents && point.token < tokens && point.byte_offset < bytes
                    && self.allows_endpoint(evidence, field, point)
            })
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
            subjects.retain(|&subject, _| self.allowed_pair(1, document, evidence, subject));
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
        SlotProgram { sources: self.sources, gates: self.gates, plain_documents: self.plain_documents,
            segments, targets: self.targets, outputs, masks: self.masks, endpoint_masks:self.endpoint_masks, ordered: self.ordered,
            #[cfg(test)]
            log_row_weights: self.log_row_weights.iter().any(|weight| *weight != 0.0).then_some(self.log_row_weights),
        }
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

/// Whether one document needs a paired or exclusion program at this slot.
pub(crate) fn program_document(evidence: &ChainEvidence, slot: usize) -> bool {
    #[cfg(test)]
    let aliases = ALIAS_PROGRAMS.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let aliases = false;
    evidence.supplied_endpoint_mentions.is_some() || evidence.absent_at(slot).next().is_some()
        || paired_slot(evidence, slot)
        || (aliases && evidence.fields[slot].iter().any(|field| matches!(field, FieldEvidence::EndpointValues(_))))
}

pub(crate) fn program_slot(call: &ChainCall, evidence: &[ChainEvidence], slot: usize) -> bool {
    (0..call.counts.len()).any(|d| slot < call.counts[d] && program_document(&evidence[d], slot))
}

#[cfg(test)]
pub(crate) struct WeightedBranch {
    pub(crate) fields: [FieldEvidence; CHAIN_FIELDS],
    pub(crate) excluded_points: Option<(usize, BTreeSet<PointerEndpoint>)>,
    pub(crate) log_weight: f32,
}

#[cfg(test)]
pub(crate) type WeightedBranches = [Vec<Option<Vec<WeightedBranch>>>];

/// Slot programs for evidences with tuple-set constraints or supplied mentions.
pub(crate) fn slot_programs(call: &ChainCall, evidence: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
    leaves: &[Tensor<3>; CHAIN_FIELDS], #[cfg(test)] weighted: Option<&WeightedBranches>) -> Vec<Option<SlotProgram>> {
    let (documents, slots, _) = call.dims();
    let _setup = dre_core::profile::columns(dre_core::profile::Column::ProgramSetup, 0);
    let none = PointerEndpoint { token: call.byte_dims(0)[2] - 1, byte_offset: 0 };
    let geometry: Vec<_> = evidence.iter().enumerate().map(|(document, evidence)|
        (evidence.ordered_endpoints && call.counts[document] != 0).then(|| {
            let raw: BTreeMap<_, _> = call.endpoint_coordinates(document).into_iter().collect();
            let aliases = raw.keys().copied().chain([none]).collect();
            Arc::new(OrderedEndpoints { raw, aliases, strict_bytes: call.endpoint_order.is_some(), none })
        })).collect();
    let ordered_banks = geometry.iter().any(Option::is_some).then(|| Arc::new((*banks).clone()));
    #[cfg(test)]
    let mut branch_evidence = weighted.map(|_| evidence.to_vec());
    let builders: Vec<Option<Rows>> = (0..slots).map(|slot| {
        let required = program_slot(call, evidence, slot);
        #[cfg(test)]
        let required = required || weighted.is_some_and(|docs| docs.iter().any(|doc| doc.get(slot).is_some_and(Option::is_some)));
        if !required { return None; }
        let mut rows = Rows::new(banks, &geometry, &ordered_banks, slot);
        for (document, evidence) in evidence.iter().enumerate() {
            #[cfg(test)]
            if let Some(branches) = weighted.and_then(|docs| docs[document].get(slot)).and_then(Option::as_ref) {
                let local = &mut branch_evidence.as_mut().expect("weighted evidence")[document];
                for branch in branches {
                    let old = std::mem::replace(&mut local.fields[slot], branch.fields.clone());
                    rows.excluded_points = branch.excluded_points.clone();
                    let first = rows.sources.len();
                    rows.avoiding(document, document, local);
                    rows.log_row_weights[first..].fill(branch.log_weight);
                    local.fields[slot] = old;
                }
                rows.excluded_points = None;
                continue;
            }
            if slot >= call.counts[document] || !program_document(evidence, slot) {
                rows.plain_documents.push(document);
                continue;
            }
            if evidence.absent_at(slot).next().is_none() {
                let row = rows.row(document, document, vec![(document, 1.0)]);
                rows.positive(row, document, evidence);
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
                masks.extend(rows.masks.iter().map(Vec::as_slice));
                endpoint_masks.extend(rows.endpoint_masks.iter().map(Vec::as_slice));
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

