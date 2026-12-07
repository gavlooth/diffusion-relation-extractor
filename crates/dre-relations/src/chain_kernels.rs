//! Device message passing for the chain circuit: the block-gated transitions
//! (Eq. (11), never materialised), the local-EMPTY forward recursion and the matching
//! backward recursion. A message is a `[rows, S]` tensor of log masses per state (−∞ where
//! a state has no mass) shifted to row maximum 0, with each row's log scale `[rows]`
//! beside it: state z holds e^{x[z] + scale}. Leaves, EMPTY branches and posteriors meet
//! messages by sums in log space, so a state keeps its mass however far it lies below the
//! row's largest (linear f32 spans about 87 nats; a leaf at decoding temperature 0.1 can
//! span more than that across states). Only the transfer's matrix product is linear.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use std::sync::Arc;

use crate::chain_circuit::CHAIN_FIELDS;
use crate::chain_log_product::{log_product, log_product_masses};
use crate::chain_partial::{OrderedEndpoints, OrderedLeafChunk, OrderedPair};

/// Smallest positive normal f32; masses at or below zero read as −∞ in log space.
const TINY: f32 = f32::MIN_POSITIVE;

/// log x with exact −∞ at zero and no infinite or NaN adjoint.
pub(crate) fn safe_log<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let zero = x.clone().lower_equal_elem(0.0);
    x.clamp_min(TINY).log().mask_fill(zero, f32::NEG_INFINITY)
}

/// A finite stand-in for a shift that may be −∞; the shift cancels exactly.
pub(crate) fn finite_shift<const D: usize>(shift: Tensor<D>) -> Tensor<D> {
    let infinite = shift.clone().is_inf();
    shift.mask_fill(infinite, 0.0)
}

/// Shift each row of a log message to maximum 0 and add the shift to `scale`; a row
/// without mass stays −∞ and its scale becomes −∞.
pub(crate) fn renormalise(x: Tensor<2>, scale: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let top = x.clone().max_dim(1);
    (x - finite_shift(top.clone()), scale + top.reshape([rows]))
}

/// log Σ_z e^{x[z]} per row `[rows]` (−∞ for a row without mass).
pub(crate) fn log_total(x: Tensor<2>) -> Tensor<1> {
    let [rows, _] = x.dims();
    let top = finite_shift(x.clone().max_dim(1));
    (safe_log((x - top.clone()).exp().sum_dim(1)) + top).reshape([rows])
}

/// Each state's log mass x + scale of a message `[rows,S]`.
pub(crate) fn log_masses((x, scale): (Tensor<2>, Tensor<1>)) -> Tensor<2> {
    let [rows, _] = x.dims();
    x + scale.reshape([rows, 1])
}

/// e^a + e^b elementwise, in log space.
pub(crate) fn log_add<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    let top = finite_shift(a.clone().max_pair(b.clone()));
    safe_log((a - top.clone()).exp() + (b - top.clone()).exp()) + top
}

/// Log-sum-exp along one axis of a possibly empty-support message.
pub(crate) fn log_sum_dim<const D:usize>(x:Tensor<D>,dim:usize)->Tensor<D> {
    let top=finite_shift(x.clone().max_dim(dim));
    safe_log((x-top.clone()).exp().sum_dim(dim))+top
}

#[derive(Debug,Clone)]
struct TransitionWeights {
    grouped:crate::chain_gated::GroupedTransition,
    /// log W minus its block maximum, [S,S].
    scaled_log_weights:Tensor<2>,
    block_max:Tensor<3>,
    /// log Σ_{z′∈h} W(z,z′), [1,G,S].
    log_row_group:Tensor<3>,
}

impl TransitionWeights {
    fn new(log_transition:Tensor<2>,groups:usize)->Self {
        let [states,columns]=log_transition.dims();
        assert_eq!(states,columns);
        assert_eq!(states%groups,0);
        let width=states/groups;
        let log_row_group=log_sum_dim(log_transition.clone().reshape([states,groups,width]).swap_dims(0,1),2)
            .reshape([1,groups,states]);
        let blocks=log_transition.reshape([groups,width,groups,width]);
        let block_max=finite_shift(blocks.clone().max_dim(3).max_dim(1));
        let scaled_log_weights=(blocks-block_max.clone()).reshape([states,states]);
        let grouped=crate::chain_gated::GroupedTransition::new(scaled_log_weights.clone(),groups);
        Self {grouped,scaled_log_weights,block_max:block_max.reshape([1,groups,groups]),log_row_group}
    }
}

/// One tied W or one W per edge, with the same Eq. (11) block-gated product.
/// log K_e(z,z′) = log W_e(z,z′) + log E_e[g(z),g(z′)] − log n_e(z).
#[derive(Debug,Clone)]
pub(crate) struct Transfer {
    weights: Vec<TransitionWeights>,
    pub groups:usize,
    pub width:usize,
    pub states:usize,
}

impl Transfer {
    pub fn new(log_transition:Tensor<2>,groups:usize)->Self {
        let states=log_transition.dims()[0];
        Self {weights:vec![TransitionWeights::new(log_transition,groups)],groups,width:states/groups,states}
    }

    pub fn new_typed(log_transitions:Tensor<3>,groups:usize)->Self {
        let [edges,states,columns]=log_transitions.dims();
        assert_eq!([edges,columns],[CHAIN_FIELDS,states]);
        let weights=(0..edges).map(|edge| TransitionWeights::new(
            log_transitions.clone().narrow(0,edge,1).reshape([states,states]),groups
        )).collect();
        Self {weights,groups,width:states/groups,states}
    }

    fn weight_edge(&self,edge:usize)->usize {
        if self.weights.len()==1 { 0 } else { edge }
    }

    pub(crate) fn edge_count(&self,gate_edges:usize)->usize {
        assert!(gate_edges==1||gate_edges==CHAIN_FIELDS);
        self.weights.len().max(gate_edges)
    }

    /// log n(z) for log-gates [N,G,G], [N,S].
    #[cfg(test)]
    fn normaliser(&self,log_gates:Tensor<3>)->Tensor<2> {
        self.normalise_roles(0,1,log_gates)
    }

    fn normalise_roles(&self,first:usize,count:usize,log_gates:Tensor<3>)->Tensor<2> {
        let rows=log_gates.dims()[0];
        if rows==0 {return Tensor::zeros([0,self.states],&log_gates.device());}
        let row_groups=if self.weights.len()==1 || count==1 {
            self.weights[self.weight_edge(first)].log_row_group.clone()
        } else {
            Tensor::cat(self.weights[first..first+count].iter().map(|weight| weight.log_row_group.clone()).collect(),0)
        };
        crate::chain_gated::normalisers(log_gates,row_groups)
    }

    #[cfg(test)]
    fn gated(&self,log_gates:Tensor<3>,log_normaliser:Tensor<2>)->Gated {
        self.gated_edge(0,log_gates,log_normaliser)
    }

    fn gated_edge(&self,edge:usize,log_gates:Tensor<3>,log_normaliser:Tensor<2>)->Gated {
        let documents=log_gates.dims()[0];
        let weights=&self.weights[self.weight_edge(edge)];
        Gated {grouped:weights.grouped.clone(),log_gates:log_gates.reshape([documents,self.groups*self.groups]),
            block_max:weights.block_max.clone(),log_row_group:weights.log_row_group.clone(),
            log_normaliser,groups:self.groups}
    }

    /// Picked slots already enter at R. Build their four internal edges from
    /// [rows,1|5,G,G] without normalizing the unused incoming edge.
    pub(crate) fn within_slot(&self,gates:Tensor<4>)->SlotTransfers {
        let [rows,gate_edges,groups,_]=gates.dims();
        let edges=self.edge_count(gate_edges);
        let first=if edges==1 {0} else {1};
        let count=edges-first;
        let gates=if gate_edges==1 {gates.expand([rows,count,groups,groups])} else {gates.narrow(1,first,count)};
        let normalisers=self.normalise_roles(first,count,gates.clone().reshape([rows*count,groups,groups]))
            .reshape([rows,count,self.states]);
        let gates=(0..count).map(|offset| {
            let gate=gates.clone().narrow(1,offset,1).reshape([rows,groups,groups]);
            let normaliser=normalisers.clone().narrow(1,offset,1).reshape([rows,self.states]);
            self.gated_edge(first+offset,gate,normaliser)
        }).collect();
        SlotTransfers { first, gates }
    }

    fn slot_normalisers(&self,gates:Tensor<5>)->Tensor<2> {
        let [documents,slots,gate_edges,groups,_]=gates.dims();
        let edges=self.edge_count(gate_edges);
        let rows=documents*slots;
        let gates=if gate_edges==edges {gates} else {gates.expand([documents,slots,edges,groups,groups])};
        self.normalise_roles(0,edges,gates.reshape([rows*edges,groups,groups]))
    }
}

pub(crate) struct SlotTransfers {
    first: usize,
    gates: Vec<Gated>,
}

impl SlotTransfers {
    pub(crate) fn at(&self,edge:usize)->&Gated {
        &self.gates[if self.gates.len()==1 {0} else {edge-self.first}]
    }

    fn documents(&self)->usize { self.gates[0].documents() }

    pub(crate) fn ordered_shape(&self) -> (usize, usize, usize) {
        let gate = &self.gates[0];
        (gate.documents(), gate.groups, gate.log_normaliser.dims()[1])
    }
}

#[derive(Debug,Clone)]
pub(crate) struct Gated {
    grouped:crate::chain_gated::GroupedTransition,
    log_gates:Tensor<2>,
    block_max:Tensor<3>,
    log_row_group:Tensor<3>,
    log_normaliser:Tensor<2>,
    groups:usize,
}

impl Gated {
    pub fn documents(&self)->usize {self.log_gates.dims()[0]}

    fn for_rows(&self, layout: &Layout) -> Self {
        Self {
            grouped: self.grouped.clone(),
            log_gates: layout.rows_of(self.log_gates.clone()),
            block_max: self.block_max.clone(),
            log_row_group: self.log_row_group.clone(),
            log_normaliser: layout.rows_of(self.log_normaliser.clone()),
            groups: self.groups,
        }
    }

    fn log_gates(&self,layout:&Layout)->Tensor<3> {
        layout.rows_of(self.log_gates.clone()).reshape([layout.rows,self.groups,self.groups])
    }

    fn forward_input(&self,x:Tensor<2>,normaliser:&Tensor<2>)->Tensor<2> {
        // A state with no supported transition contributes no mass.
        (x-finite_shift(normaliser.clone())).mask_fill(normaliser.clone().equal_elem(f32::NEG_INFINITY),f32::NEG_INFINITY)
    }

    fn backward_output(&self,y:Tensor<2>,normaliser:&Tensor<2>)->Tensor<2> {
        self.forward_input(y,normaliser)
    }

    pub fn forward_message(&self,(x,scale):(Tensor<2>,Tensor<1>),layout:&Layout)->(Tensor<2>,Tensor<1>) {
        if layout.rows==0 {return (x,scale);}
        let normaliser=layout.rows_of(self.log_normaliser.clone());
        let x=self.forward_input(x,&normaliser);
        renormalise(self.grouped.product(x,self.log_gates(layout)+self.block_max.clone(),false),scale)
    }

    pub fn backward_message(&self,(y,scale):(Tensor<2>,Tensor<1>),layout:&Layout)->(Tensor<2>,Tensor<1>) {
        if layout.rows==0 {return (y,scale);}
        renormalise(self.backward_log(y,layout),scale)
    }

    fn backward_log(&self,y:Tensor<2>,layout:&Layout)->Tensor<2> {
        if layout.rows==0 {return y;}
        let normaliser=layout.rows_of(self.log_normaliser.clone());
        let moved=self.grouped.product(y,self.log_gates(layout)+self.block_max.clone(),true);
        self.backward_output(moved,&normaliser)
    }
}

/// Rows assigned to documents, padded per document to `[N,P,·]` for sums over each document's rows.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    /// Each row's document and its place d·P + rank in the padded rows; `None` when row d is
    /// document d.
    owners: Option<(Tensor<1, Int>, Tensor<1, Int>)>,
    rows: usize,
    documents: usize,
    padded: usize,
}

impl Layout {
    /// Row d is document d.
    pub fn own(documents: usize) -> Self { Self { owners: None, rows: documents, documents, padded: 1 } }

    /// Row r belongs to document `owners[r]` of `documents`.
    pub fn new(owners: &[usize], documents: usize, device: &Device) -> Self {
        if owners.iter().copied().eq(0..documents) { return Self::own(documents); }
        let mut filled = vec![0usize; documents];
        let ranks: Vec<usize> = owners.iter().map(|&d| { filled[d] += 1; filled[d] - 1 }).collect();
        let padded = filled.iter().copied().max().unwrap_or(0);
        let places = owners.iter().zip(&ranks).map(|(&d, &rank)| i32::try_from(d * padded + rank).expect("row place fits i32")).collect();
        let documents_of = owners.iter().map(|&d| i32::try_from(d).expect("document fits i32")).collect();
        Self { owners: Some((crate::plan::int(documents_of, [owners.len()], device), crate::plan::int(places, [owners.len()], device))),
            rows: owners.len(), documents, padded }
    }

    /// Each row's values of a per-document tensor `[N,W]`: `[rows,W]`.
    fn rows_of(&self, x: Tensor<2>) -> Tensor<2> {
        match &self.owners { None => x, Some((documents, _)) => x.select(0, documents.clone()) }
    }

    fn document_indices(&self) -> Option<&Tensor<1, Int>> { self.owners.as_ref().map(|(documents, _)| documents) }

    fn messages_of(&self, (x, scale): (Tensor<2>, Tensor<1>)) -> (Tensor<2>, Tensor<1>) {
        match self.document_indices() {
            None => (x, scale),
            Some(documents) => (x.select(0, documents.clone()), scale.select(0, documents.clone())),
        }
    }

    /// Replace the plain documents' rows in a program result. Here each
    /// selected document occurs exactly once.
    fn write_documents<const N: usize>(&self, target: Tensor<N>, values: Tensor<N>) -> Tensor<N> {
        match self.document_indices() {
            None => values,
            Some(documents) => target.select_assign(0, documents.clone(), values, burn::tensor::IndexingUpdateOp::Assign),
        }
    }

    /// Rows `[rows,W]` padded per document to `[N,P,W]` with the supplied fill.
    fn pad(&self, x: Tensor<2>,fill:f32) -> Tensor<3> {
        let width = x.dims()[1];
        match &self.owners {
            None => x.reshape([self.documents, 1, width]),
            Some((_, places)) => Tensor::<2>::full([self.documents * self.padded, width],fill,&x.device())
                .select_assign(0, places.clone(), x, burn::tensor::IndexingUpdateOp::Assign)
                .reshape([self.documents, self.padded, width]),
        }
    }
}

/// Intrinsic ω in log space; the local normalisers of ρ under its gates
/// are part of each derivative in a gate and held in the Eq. (9) flows.
#[derive(Debug, Clone)]
pub(crate) struct Intrinsic {
    pub log_initial: Tensor<1>,
}

impl Intrinsic {
    pub fn new(log_initial:Tensor<1>)->Self { Self {log_initial} }

    /// Gated initial law log ρ′ `[N,S]` for log-gates by state `[N,S]`.
    pub fn initial(&self, gates: Tensor<2>) -> Tensor<2> {
        let [rows, states] = gates.dims();
        let weights = self.log_initial.clone().unsqueeze_dim::<2>(0) + gates;
        let shift = finite_shift(weights.clone().max_dim(1));
        let total = safe_log((weights.clone() - shift.clone()).exp().sum_dim(1)) + shift;
        weights - total.reshape([rows, 1]).expand([rows, states])
    }
}

/// Everything one evidence contributes to the chain of each document.
/// Padded slots are identities and contribute no leaves or transition flows.
#[derive(Debug, Clone)]
pub(crate) struct ChainInputs {
    /// log leaf `[D,Q,S]` per field (zero for a hidden field without soft evidence).
    pub leaves: [Tensor<3>; 5],
    /// Log totals of the ordinary field events before leaf normalization or alias replacement.
    pub event_totals: [Tensor<3>; 5],
    /// Local EMPTY branch leaf `[D,Q,S]`.
    pub empty:Tensor<3>,
    /// Live prefix length per document, available without reading the device mask.
    pub slot_counts: Vec<usize>,
    pub padded:Tensor<3,Bool>,
    /// The transition log-gates `[D,Q,1|5,G,G]`.
    pub gates: Tensor<5>,
    pub initial_gates:Tensor<2>,
    /// Slots whose transfer is not the plain chain (tuple-set constraints, supplied
    /// mention pairs); `None` everywhere for plain evidence.
    pub programs: Vec<Option<SlotProgram>>,
    /// With `Some`, each document is a stretch of a longer chain: its first slot starts from
    /// `start` instead of the initial law, and its last slot's output meets `end`.
    pub boundary: Option<Boundary>,
}

/// The messages around a stretch of slots: `start` the scaled forward message entering its
/// first slot after that slot's transfer, `end` the scaled backward message after its last slot
/// (`[D,S]` with log scales `[D]`).
#[derive(Debug, Clone)]
pub(crate) struct Boundary {
    pub start: (Tensor<2>, Tensor<1>),
    pub end: (Tensor<2>, Tensor<1>),
}

/// One leaf of a segment entry: the field leaf of a document's slot as the evidence
/// gives it, the leaf of one value g_z(v) (with soft evidence where hidden), or the
/// leaf of the evidence's values outside the program's value list `masks[m]`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Leaf { Plain(usize), Value(usize, usize), Except(usize, usize),
    EndpointValue(usize,crate::pointer::PointerEndpoint),EndpointSet(usize,usize),EndpointExcept(usize,usize) }

/// Rows `[E,W]` of entries owned by documents `owners`, padded per document to `[D,P,W]` (P the
/// most entries of one document) for one product with each document's table, `fill` in the
/// unused rows; also each entry's row in the padded `[D·P]`.
pub(crate) fn per_document(rows: Tensor<2>, owners: &[usize], documents: usize, fill: f32) -> (Tensor<3>, Tensor<1, Int>) {
    let [count, width] = rows.dims();
    let device = rows.device();
    let mut per_document = vec![0usize; documents];
    let place: Vec<usize> = owners.iter().map(|&d| { per_document[d] += 1; per_document[d] - 1 }).collect();
    let depth = per_document.iter().copied().max().unwrap_or(0).max(1);
    let flat: Vec<i32> = owners.iter().zip(&place).map(|(&d, &p)| (d * depth + p) as i32).collect();
    let used: Vec<bool> = (0..documents * depth).map(|row| row % depth < per_document[row / depth]).collect();
    let flat = crate::plan::int(flat, [count], &device);
    let padded = Tensor::<2>::zeros([documents * depth, width], &device)
        .select_assign(0, flat.clone(), rows, burn::tensor::IndexingUpdateOp::Add)
        .mask_fill(crate::plan::boolean(used, [documents * depth, 1], &device).bool_not().expand([documents * depth, width]), fill);
    (padded.reshape([documents, depth, width]), flat)
}

/// Entry rows of log ψ/γ plus soft evidence, with excluded values at −∞.
pub(crate) fn complement_event_rows(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])]) -> Tensor<2> {
    let [documents, slots, classes] = bank.potential.dims();
    let device = bank.potential.device();
    let count = entries.len();
    let mut excluded = vec![false; count * classes];
    for (entry, &(_, _, values)) in entries.iter().enumerate() {
        for &value in values { excluded[entry * classes + value] = true; }
    }
    let at = crate::plan::int(entries.iter().map(|&(d, slot, _)| (d * slots + slot) as i32).collect(), [count], &device);
    let gather = |values: &Tensor<3>| values.clone().reshape([documents * slots, classes]).select(0, at.clone());
    let mut rows = gather(&bank.potential);
    if let Some(soft) = &bank.soft { rows = rows + gather(soft); }
    rows.mask_fill(crate::plan::boolean(excluded, [count, classes], &device), f32::NEG_INFINITY)
}

/// Pad each document's entry rows for its forward product with π.
pub(crate) fn complement_events(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])]) -> (Tensor<3>, Tensor<1, Int>) {
    let owners: Vec<usize> = entries.iter().map(|&(d, _, _)| d).collect();
    per_document(complement_event_rows(bank, entries), &owners, bank.potential.dims()[0], f32::NEG_INFINITY)
}

/// Complement leaves `[E,S]`: log Σ over the entry's values of ψ/γ π, minus the slot's normaliser.
pub(crate) fn complement_leaves(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])]) -> Tensor<2> {
    let [documents, slots, _] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (events, flat) = complement_events(bank, entries);
    let width = events.dims()[1];
    let at: Vec<i32> = entries.iter().map(|&(d, slot, _)| (d * slots + slot) as i32).collect();
    log_product(events, bank.table.clone()).reshape([documents * width, states]).select(0, flat)
        - finite_shift(bank.normaliser.clone().reshape([documents * slots, states]).select(0, crate::plan::int(at, [entries.len()], &device)))
}

/// The log masses of complement entries with log leaf posteriors `[E,S]`: per entry `[E,V]`, each
/// value's posterior mass in log space.
pub(crate) fn complement_log_masses(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])], posterior: Tensor<2>)
    -> Tensor<2> {
    let [documents, _, classes] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (events, flat) = complement_events(bank, entries);
    let width = events.dims()[1];
    let incoming = Tensor::<2>::full([documents * width, states], f32::NEG_INFINITY, &device)
        .select_assign(0, flat.clone(), posterior, burn::tensor::IndexingUpdateOp::Assign).reshape([documents, width, states]);
    log_product_masses(events, bank.table.clone(), incoming).reshape([documents * width, classes]).select(0, flat)
}

/// An endpoint alias-set entry: (document, slot, aliases, whether they are excluded).
pub(crate) type AliasEntry<'a> = (usize, usize, &'a [crate::pointer::PointerEndpoint], bool);

/// Exact endpoint rows of `entries`, factored into token events `[E,V]` and conditional byte
/// laws `[E,V,C]`, also as log masses. The finite byte log probabilities define legal aliases; an
/// entry's points select aliases, or exclude them when its flag is set.
pub(crate) fn endpoint_events(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry]) -> (Tensor<2>, Tensor<3>, Tensor<3>) {
    let [documents, slots, classes] = bank.potential.dims();
    let bytes = bank.byte_law.as_ref().expect("endpoint byte law");
    let byte_classes = bytes.dims()[3];
    let device = bank.potential.device();
    let count = entries.len();
    let mut selected = Vec::with_capacity(count * classes * byte_classes);
    for &(_, _, points, except) in entries {
        let start = selected.len();
        selected.resize(start + classes * byte_classes, except);
        for point in points {
            assert!(point.token < classes && point.byte_offset < byte_classes, "endpoint outside byte support");
            selected[start + point.token * byte_classes + point.byte_offset] = !except;
        }
    }
    let at = crate::plan::int(entries.iter().map(|&(d, slot, _, _)| (d * slots + slot) as i32).collect(), [count], &device);
    let list=entries.iter().map(|&(d,slot,_,_)|(d,slot)).collect::<Vec<_>>();
    let log_bytes = bytes.rows(&list)
        / f64::from(bank.byte_temperature);
    let log_bytes = log_bytes.mask_fill(crate::plan::boolean(selected, [count, classes, byte_classes], &device).bool_not(),
        f32::NEG_INFINITY);
    let shift = finite_shift(log_bytes.clone().max_dim(2));
    let weights = (log_bytes.clone() - shift.clone()).exp();
    let total = weights.clone().sum_dim(2);
    let conditional = weights / total.clone().clamp_min(TINY);
    let log_total = safe_log(total) + shift;
    let log_conditional = (log_bytes.clone() - finite_shift(log_total.clone()))
        .mask_fill(log_bytes.equal_elem(f32::NEG_INFINITY), f32::NEG_INFINITY);
    let log_sum = log_total.reshape([count, classes]);
    let rows = |t: &Tensor<3>| t.clone().reshape([documents * slots, classes]).select(0, at.clone());
    let mut event = rows(&bank.potential);
    if let Some(sum) = &bank.byte_sum { event = event - finite_shift(rows(sum)); }
    if let Some(soft) = &bank.soft { event = event + rows(soft); }
    (event + log_sum, conditional, log_conditional)
}

/// One entry of `endpoint_events`: token event `[1,1,V]` and log conditional byte law `[1,V,C]`.
#[cfg(test)]
fn endpoint_event(bank: &crate::chain_circuit::FieldBank, document: usize, slot: usize,
    points: &[crate::pointer::PointerEndpoint], except: bool) -> (Tensor<3>, Tensor<3>) {
    let (event, _, log_conditional) = endpoint_events(bank, &[(document, slot, points, except)]);
    let classes = event.dims()[1];
    (event.reshape([1, 1, classes]), log_conditional)
}

pub(crate) fn endpoint_leaves(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry]) -> Tensor<2> {
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (mut singles, mut sets, mut complements) = (Vec::new(), Vec::new(), Vec::new());
    let (mut single_rows, mut set_rows, mut complement_rows) = (Vec::new(), Vec::new(),Vec::new());
    for (row, &(doc, slot, points, except)) in entries.iter().enumerate() {
        if let ([point], false) = (points, except) {
            singles.push((doc, slot, *point));
            single_rows.push(row as i32);
        } else if except {
            complements.push((doc,slot,points,except));
            complement_rows.push(row as i32);
        } else {
            sets.push((doc, slot, points, except));
            set_rows.push(row as i32);
        }
    }
    if single_rows.len()==entries.len() {return if singles.is_empty() {Tensor::zeros([0,states],&device)} else {singleton_alias_leaves(bank,&singles)};}
    if set_rows.len()==entries.len() {return crate::chain_partial::sparse_endpoint_leaves(bank,&sets);}
    if complement_rows.len()==entries.len() {return endpoint_set_leaves(bank,&complements);}
    let at = |rows: Vec<i32>| {
        let count = rows.len();
        crate::plan::int(rows, [count], &device)
    };
    let mut leaves=Tensor::<2>::zeros([entries.len(),states],&device);
    if !singles.is_empty() {leaves=leaves.select_assign(0,at(single_rows),singleton_alias_leaves(bank,&singles),IndexingUpdateOp::Assign);}
    if !sets.is_empty() {leaves=leaves.select_assign(0,at(set_rows),crate::chain_partial::sparse_endpoint_leaves(bank,&sets),IndexingUpdateOp::Assign);}
    if !complements.is_empty() {leaves=leaves.select_assign(0,at(complement_rows),endpoint_set_leaves(bank,&complements),IndexingUpdateOp::Assign);}
    leaves
}

/// Exact endpoint leaves `[E,S]` of alias sets and complements: log Σ over each entry's
/// aliases of ψ P(b|t) π, minus the slot's normaliser; one product per document.
fn endpoint_set_leaves(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry]) -> Tensor<2> {
    let [documents, slots, _] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (events, _, _) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let depth = events.dims()[1];
    let at = crate::plan::int(entries.iter().map(|&(d, slot, _, _)| (d * slots + slot) as i32).collect(), [entries.len()], &device);
    log_product(events, bank.table.clone()).reshape([documents * depth, states]).select(0, flat)
        - finite_shift(bank.normaliser.clone().reshape([documents * slots, states]).select(0, at))
}

/// The derivatives of alias-set leaves with leaf derivatives `[E,S]`: per entry in its token
/// event `[E,V]` and its alias masses `[E,V,C]` (token share times the conditional byte law),
/// and in log π `[D,V,S]`; the normaliser's is −`derivative` at each entry's slot.
#[cfg(test)]
pub(crate) fn endpoint_derivatives(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry], derivative: Tensor<2>)
    -> (Tensor<2>, Tensor<3>, Tensor<3>) {
    let [documents, _, classes] = bank.potential.dims();
    let (events, conditional, _) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let (incoming, _) = per_document(derivative, &owners, documents, 0.0);
    let depth = events.dims()[1];
    let (token, table) = crate::chain_log_product::log_product_derivative(events, bank.table.clone(), incoming);
    let token = token.reshape([documents * depth, classes]).select(0, flat);
    let masses = token.clone().reshape([entries.len(), classes, 1]) * conditional;
    (token, masses, table)
}

/// The log masses of alias-set entries with log leaf posteriors `[E,S]`: per entry its tokens `[E,V]`
/// and its aliases `[E,V,C]` (token mass plus the log conditional byte law), in log space.
pub(crate) fn endpoint_log_masses(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry], posterior: Tensor<2>)
    -> (Tensor<2>, Tensor<3>) {
    let [documents, _, classes] = bank.potential.dims();
    let (events, _, conditional) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let (incoming, _) = per_document(posterior, &owners, documents, f32::NEG_INFINITY);
    let depth = events.dims()[1];
    let token = log_product_masses(events, bank.table.clone(), incoming).reshape([documents * depth, classes]).select(0, flat);
    let masses = token.clone().reshape([entries.len(), classes, 1]) + conditional;
    (token, masses)
}

/// Batched singleton endpoint leaves `[E,S]`, without materializing each row's
/// token/byte support. Byte normalization is already represented by `byte_sum`.
pub(crate) fn endpoint_values(bank: &crate::chain_circuit::FieldBank,
    entries: &[(usize, usize, crate::pointer::PointerEndpoint)]) -> Tensor<2> {
    if entries.is_empty() { return Tensor::zeros([0, bank.table.dims()[2]], &bank.table.device()); }
    let (score,table,normaliser)=endpoint_value_rows(bank,entries);
    score+table-finite_shift(normaliser)
}

fn endpoint_value_rows(bank: &crate::chain_circuit::FieldBank,
    entries: &[(usize, usize, crate::pointer::PointerEndpoint)]) -> (Tensor<2>,Tensor<2>,Tensor<2>) {
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let count = entries.len();
    assert!(count > 0);
    let bytes = bank.byte_law.as_ref().expect("endpoint byte law");
    let byte_classes = bytes.dims()[3];
    assert!(entries.iter().all(|&(_, _, point)| point.token < classes && point.byte_offset < byte_classes),
        "endpoint outside byte support");
    let index = |values: Vec<i32>| crate::plan::int(values, [count], &device);
    let tokens = index(entries.iter().map(|&(d, q, p)| ((d * slots + q) * classes + p.token) as i32).collect());
    let mut score = bank.potential.clone().reshape([documents * slots * classes]).select(0, tokens.clone());
    if let Some(sum) = &bank.byte_sum {
        score = score - finite_shift(sum.clone().reshape([documents * slots * classes]).select(0, tokens.clone()));
    }
    if let Some(soft) = &bank.soft {
        score = score + soft.clone().reshape([documents * slots * classes]).select(0, tokens);
    }
    score = score + bytes.gather(entries) / f64::from(bank.byte_temperature);
    let table=bank.table_rows(entries.iter().map(|&(d,_,point)|(d,point.token)));
    let normaliser = bank.normaliser.clone().reshape([documents * slots, states])
        .select(0, index(entries.iter().map(|&(d, q, _)| (d * slots + q) as i32).collect()));
    (score.reshape([count, 1]), table, normaliser)
}

/// A selected byte has one term in the product. Read that term directly but keep the dense
/// product's column shift, exp/log, additions, and tiny-mass repair in the same order.
fn singleton_alias_leaves(bank: &crate::chain_circuit::FieldBank,
    entries: &[(usize, usize, crate::pointer::PointerEndpoint)]) -> Tensor<2> {
    let (score, table, normaliser) = endpoint_value_rows(bank, entries);
    let [documents, classes, states] = bank.table.dims();
    let device = bank.table.device();
    let at = crate::plan::int(entries.iter().map(|&(doc,_,_)| if documents == 1 {0} else {doc as i32}).collect(),
        [entries.len()], &device);
    let top = bank.table.clone().max_dim(1).reshape([documents, states]).select(0, at);
    let shifted = (table.clone() - finite_shift(top.clone())).exp();
    let repair = shifted.clone().lower_equal_elem(crate::chain_log_product::threshold(classes));
    let no_mass = score.clone().equal_elem(f32::NEG_INFINITY).expand([entries.len(),states])
        .bool_or(top.clone().equal_elem(f32::NEG_INFINITY));
    let repaired = score.clone() + table + 0.0;
    ((safe_log(shifted) + score + top).mask_where(repair, repaired)
        .mask_fill(no_mass, f32::NEG_INFINITY)) - finite_shift(normaliser)
}

/// Entries of one segment of a slot: each entry belongs to a row and carries one
/// log leaf, or two log leaves with a transfer between them (an endpoint pair).
/// A row's segment output is the sum of its entries. `specs[side][entry]` names the
/// slot and leaf each row of `leaves[side]` was read from.
#[derive(Debug, Clone)]
pub(crate) struct Segment {
    pub owners: Vec<usize>,
    pub leaves: Vec<Tensor<2>>,
    pub specs: Vec<Vec<(usize, Leaf)>>,
}

/// A positive slot is a sum of rows in the same fact-state coordinates. Each row
/// multiplies its relation, subject-pair and object-pair masses at its root. The
/// compiler maps each row to its document's gate and output. Tuple-set constraints use rows of
/// nonnegative mass that partition the document's allowed tuples outside the excluded sets
/// (plan §A1.7), each adding 1 · output; `masks[m]` lists the values a `Leaf::Except(_, m)`
/// leaves out.
#[derive(Debug, Clone)]
pub(crate) struct SlotProgram {
    pub sources: Vec<usize>,
    pub gates: Vec<usize>,
    /// Documents at this slot whose positive branch uses the ordinary leaves.
    pub plain_documents: Vec<usize>,
    pub segments: [Segment; 3],
    pub targets: Vec<Vec<(usize, f32)>>,
    #[cfg(test)]
    pub(crate) log_row_weights: Option<Vec<f32>>,
    pub outputs: usize,
    pub masks: Vec<Vec<usize>>,
    pub endpoint_masks:Vec<Vec<crate::pointer::PointerEndpoint>>,
    /// Ordered subject and object rows. The stream retains source coordinates and field
    /// predicates, producing rectangles only while a slot uses them.
    pub ordered: [Vec<OrderedPair>; 2],
}

impl SlotProgram {
    /// The programs of several slots as one program over their slots' documents: program k's
    /// document d is document k·D + d of the stack (`documents` = D). For contraction only: the
    /// segments' specs and the value masks stay with the slots' own programs.
    pub fn stacked(programs: &[&SlotProgram], documents: usize) -> SlotProgram {
        let (mut sources, mut gates, mut targets, mut plain_documents) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut owners: [Vec<usize>; 3] = Default::default();
        let mut leaves: [Vec<Vec<Tensor<2>>>; 3] = Default::default();
        let mut ordered: [Vec<OrderedPair>; 2] = Default::default();
        #[cfg(test)]
        let log_row_weights = programs.iter().any(|program| program.log_row_weights.is_some()).then(|| {
            programs.iter().flat_map(|program| (0..program.sources.len()).map(move |row|
                program.log_row_weight(row))).collect()
        });
        for (k, program) in programs.iter().enumerate() {
            let (rows, shift) = (sources.len(), k * documents);
            sources.extend(program.sources.iter().map(|&source| source + shift));
            gates.extend(program.gates.iter().map(|&gate| gate + shift));
            plain_documents.extend(program.plain_documents.iter().map(|&document| document + shift));
            targets.extend(program.targets.iter().map(|links| links.iter().map(|&(target, weight)| (target + shift, weight)).collect::<Vec<_>>()));
            for (target, pairs) in ordered.iter_mut().zip(&program.ordered) {
                target.extend(pairs.iter().cloned().map(|mut pair| { pair.owner += rows; pair }));
            }
            for (segment, part) in program.segments.iter().enumerate() {
                owners[segment].extend(part.owners.iter().map(|&row| row + rows));
                if leaves[segment].is_empty() { leaves[segment] = vec![Vec::new(); part.leaves.len()]; }
                for (side, leaf) in part.leaves.iter().enumerate() { leaves[segment][side].push(leaf.clone()); }
            }
        }
        let mut owners = owners.into_iter();
        let mut leaves = leaves.into_iter();
        SlotProgram {
            sources, gates, targets, plain_documents, outputs: programs.len() * documents, masks: Vec::new(), endpoint_masks: Vec::new(), ordered,
            #[cfg(test)]
            log_row_weights,
            segments: std::array::from_fn(|_| Segment {
                owners: owners.next().expect("three segments"),
                leaves: leaves.next().expect("three segments").into_iter().map(|sides| Tensor::cat(sides, 0)).collect(),
                specs: Vec::new(),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn log_row_weight(&self, row: usize) -> f32 {
        self.log_row_weights.as_ref().map_or(0.0, |weights| weights[row])
    }
}

/// Weigh each row by e^{leaf}: a sum in log space.
pub(crate) fn weigh(x: Tensor<2>, scale: Tensor<1>, leaf: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    renormalise(x + leaf, scale)
}

/// Weighted links from input rows to output rows: output t = Σ weight · input r over its
/// links. Program rows carry nonnegative mass (`SlotProgram`), so the weights are too.
#[derive(Debug, Clone)]
pub(crate) struct Links {
    from: Tensor<1, Int>,
    to: Tensor<1, Int>,
    /// log weight per link `[count]`.
    weight: Tensor<1>,
    count: usize,
    pub outputs: usize,
}

impl Links {
    pub fn new(links: &[(usize, usize, f32)], outputs: usize, device: &Device) -> Self {
        assert!(links.iter().all(|link| link.2 >= 0.0), "program rows add nonnegative mass");
        let count = links.len();
        let index = |pick: fn(&(usize, usize, f32)) -> usize| crate::plan::int(links.iter().map(|link| pick(link) as i32).collect(), [count], device);
        Self { from: index(|link| link.0), to: index(|link| link.1),
            weight: crate::plan::float(links.iter().map(|link| link.2.ln()).collect(), [count], device), count, outputs }
    }

    #[cfg(test)]
    pub(crate) fn from_log(links: &[(usize, usize, f32)], outputs: usize, device: &Device) -> Self {
        assert!(links.iter().all(|link| link.2.is_finite() || link.2 == f32::NEG_INFINITY));
        let count = links.len();
        let index = |pick: fn(&(usize, usize, f32)) -> usize| crate::plan::int(
            links.iter().map(|link| pick(link) as i32).collect(), [count], device,
        );
        Self {
            from: index(|link| link.0),
            to: index(|link| link.1),
            weight: crate::plan::float(links.iter().map(|link| link.2).collect(), [count], device),
            count,
            outputs,
        }
    }
}

fn nothing(outputs: usize, states: usize, device: &Device) -> (Tensor<2>, Tensor<1>) {
    (Tensor::full([outputs, states], f32::NEG_INFINITY, device), Tensor::full([outputs], f32::NEG_INFINITY, device))
}

/// Σ weight · y_r into the outputs, state by state in log space: each output on the largest
/// scale among its links (a device maximum), each state on its largest contribution, so no
/// row's mass at a state flushes against another row's.
pub(crate) fn combine(y: Tensor<2>, scale: Tensor<1>, links: &Links) -> (Tensor<2>, Tensor<1>) {
    let (device, states) = (y.device(), y.dims()[1]);
    if links.count == 0 { return nothing(links.outputs, states, &device); }
    let scale = scale.select(0, links.from.clone()) + links.weight.clone();
    let top = Tensor::<1>::full([links.outputs], f32::NEG_INFINITY, &device)
        .select_assign(0, links.to.clone(), scale.clone(), burn::tensor::IndexingUpdateOp::Max);
    let shift = finite_shift(top.clone()).select(0, links.to.clone());
    let y = y.select(0, links.from.clone()) + (scale - shift).reshape([links.count, 1]);
    let peak = finite_shift(Tensor::<2>::full([links.outputs, states], f32::NEG_INFINITY, &device)
        .select_assign(0, links.to.clone(), y.clone(), burn::tensor::IndexingUpdateOp::Max));
    let x = Tensor::<2>::zeros([links.outputs, states], &device)
        .select_assign(0, links.to.clone(), (y - peak.clone().select(0, links.to.clone())).exp(), burn::tensor::IndexingUpdateOp::Add);
    renormalise(safe_log(x) + peak, top)
}

/// The log rows `[E,W]` summed into `outputs` rows, row e into `to[e]`, in log space `[outputs,W]`.
pub(crate) fn log_scatter(rows: Tensor<2>, to: &[usize], outputs: usize) -> Tensor<2> {
    let device = rows.device();
    let links: Vec<(usize, usize, f32)> = to.iter().enumerate().map(|(row, &output)| (row, output, 1.0)).collect();
    log_masses(combine(rows, Tensor::zeros([to.len()], &device), &Links::new(&links, outputs, &device)))
}

pub(crate) type Message = (Tensor<2>, Tensor<1>);

fn message_row(message: &Message, row: usize) -> Message {
    (message.0.clone().narrow(0,row,1), message.1.clone().narrow(0,row,1))
}

fn repeat_message(message: Message, rows: usize) -> Message {
    let states = message.0.dims()[1];
    (message.0.expand([rows,states]), message.1.expand([rows]))
}

/// A streamed rectangle's log mass by its start state, before the edge from the root.
pub(crate) fn ordered_tail(segment: usize, chunk: &OrderedLeafChunk<'_>, gated: &SlotTransfers,
    document: usize) -> Tensor<2> {
    let count = chunk.points.len();
    let device = chunk.leaves[0].device();
    let entry_layout = Layout::new(&vec![document; count], gated.documents(), &device);
    chunk.leaves[0].clone() + gated.at(2*segment).backward_log(chunk.leaves[1].clone(), &entry_layout)
}

#[derive(Debug, Clone)]
pub(crate) struct ProgramEmissions {
    /// Full positive log mass per program row and root state.
    pub(crate) rows: Tensor<2>,
    /// The ordinary pair entries' log mass per start state.
    pub(crate) role_tail: [Tensor<2>; 2],
    relation: Tensor<2>,
    roles: [Tensor<2>; 2],
}

/// Contract each segment independently into the common root of its program row.
pub(crate) fn program_emissions(program: &SlotProgram, gated: &SlotTransfers) -> ProgramEmissions {
    let (documents, _, states) = gated.ordered_shape();
    let device = gated.gates[0].log_normaliser.device();
    let rows = program.sources.len();
    let relation = if program.segments[0].owners.is_empty() { Tensor::full([rows,states], f32::NEG_INFINITY,&device) }
        else { log_scatter(program.segments[0].leaves[0].clone(),&program.segments[0].owners,rows) };
    let [subject, object] = [1,2].map(|segment_index| {
        let segment = &program.segments[segment_index];
        let edge = 2*segment_index;
        let (tail,mut root) = if segment.owners.is_empty() {
            (Tensor::zeros([0,states],&device), Tensor::full([rows,states],f32::NEG_INFINITY,&device))
        } else {
            let owners: Vec<_> = segment.owners.iter().map(|&row| program.gates[row]).collect();
            let layout = Layout::new(&owners, documents, &device);
            let tail = segment.leaves[0].clone() + gated.at(edge).backward_log(segment.leaves[1].clone(),&layout);
            let root = gated.at(edge-1).backward_log(tail.clone(),&layout);
            (tail,log_scatter(root,&segment.owners,rows))
        };
        program.visit_ordered_chunks(segment_index,None,gated,|chunk| {
            let owner = chunk.owner;
            let document = program.gates[owner];
            let tail = ordered_tail(segment_index,&chunk,gated,document);
            let layout = Layout::new(&vec![document; chunk.points.len()],documents,&device);
            let mass = log_sum_dim(gated.at(edge-1).backward_log(tail,&layout),0);
            let previous = root.clone().narrow(0,owner,1);
            root = root.clone().slice_assign([owner..owner+1,0..states],log_add(previous,mass));
            true
        });
        (tail,root)
    });
    let rows = relation.clone() + subject.1.clone() + object.1.clone();
    ProgramEmissions { rows, role_tail:[subject.0,object.0], relation, roles:[subject.1,object.1] }
}

/// The links from a program's rows to its outputs.
fn target_links(program: &SlotProgram, device: &Device) -> Links {
    #[cfg(test)]
    if program.log_row_weights.is_some() {
        let links = program.targets.iter().enumerate().flat_map(|(row, targets)| {
            targets.iter().map(move |&(target, weight)| {
                (row, target, weight.ln() + program.log_row_weight(row))
            })
        }).collect::<Vec<_>>();
        return Links::from_log(&links, program.outputs, device);
    }
    let links: Vec<(usize, usize, f32)> = program.targets.iter().enumerate()
        .flat_map(|(row, targets)| targets.iter().map(move |&(target, weight)| (row, target, weight))).collect();
    Links::new(&links, program.outputs, device)
}

fn program_root(program: &SlotProgram, rows: Tensor<2>) -> Tensor<2> {
    let device = rows.device();
    debug_assert!(program.sources.iter().zip(&program.targets).all(|(&source,targets)|
        targets.iter().all(|&(target,_)| source==target)), "a tree program stays at its document root");
    log_masses(combine(rows,Tensor::zeros([program.sources.len()],&device),&target_links(program,&device)))
}

impl ChainInputs {
    pub fn dims(&self) -> (usize, usize) { let [d, q, _] = self.leaves[0].dims(); (d, q) }

    fn slot<const N: usize, const M: usize>(tensor: &Tensor<N>, slot: usize) -> Tensor<M> {
        let mut ranges: [std::ops::Range<usize>; N] = std::array::from_fn(|axis| 0..tensor.dims()[axis]);
        ranges[1] = slot..slot + 1;
        let dims = tensor.dims();
        let mut out = [0usize; M];
        out[0] = dims[0];
        out[1..].copy_from_slice(&dims[2..]);
        tensor.clone().slice(ranges).reshape(out)
    }

    pub fn leaf(&self, slot: usize, field: usize) -> Tensor<2> { Self::slot::<3, 2>(&self.leaves[field], slot) }
    pub fn gate(&self, slot: usize) -> Tensor<4> { Self::slot::<5, 4>(&self.gates, slot) }
    pub fn empty(&self,slot:usize)->Tensor<2> {Self::slot::<3,2>(&self.empty,slot)}
    pub fn padding(&self,slot:usize)->Tensor<2,Bool> {let [d,_,_]=self.padded.dims();self.padded.clone().slice([0..d,slot..slot+1,0..1]).reshape([d,1])}
}

/// Messages at each slot's fact root. Entry precedes edge 0, relation_entry
/// follows it, and out includes the local EMPTY and positive emissions. Sampling
/// also uses positive, the incoming root message weighted just by the positive arm.
#[derive(Debug, Clone)]
pub(crate) struct Forward {
    pub log_evidence: Tensor<1>,
    pub log_normalisers:Tensor<2>,
    pub entry: Vec<(Tensor<2>, Tensor<1>)>,
    pub out: Vec<(Tensor<2>, Tensor<1>)>,
    pub relation_entry:Vec<(Tensor<2>,Tensor<1>)>,
    pub positive:Vec<(Tensor<2>,Tensor<1>)>,
    emissions: Vec<Tensor<2>>,
    pub(crate) plain: Option<PlainEmissions>,
    pub(crate) programs: Vec<Option<ProgramEmissions>>,
}

/// The gated transitions of every slot use the precomputed log normalisers.
pub(crate) fn slot_transfers<'a>(inputs:&'a ChainInputs,transfer:&'a Transfer,log_normalisers:Tensor<2>)->impl Fn(usize)->SlotTransfers+'a {
    let (documents,slots)=inputs.dims();
    let gate_edges=inputs.gates.dims()[2];
    let edges=transfer.edge_count(gate_edges);
    let normalisers=log_normalisers.reshape([documents,slots,edges,transfer.states]);
    move |slot: usize| {
        let gates=inputs.gate(slot);
        let normalisers=normalisers.clone().narrow(1,slot,1).reshape([documents,edges,transfer.states]);
        let gates=(0..edges).map(|edge| {
            let gate=gates.clone().narrow(1,if gate_edges==1 {0} else {edge},1)
                .reshape([documents,transfer.groups,transfer.groups]);
            let normaliser=normalisers.clone().narrow(1,edge,1).reshape([documents,transfer.states]);
            transfer.gated_edge(edge,gate,normaliser)
        }).collect();
        SlotTransfers { first:0, gates }
    }
}

fn root_transfers<'a>(inputs:&ChainInputs,transfer:&'a Transfer,log_normalisers:Tensor<2>)->impl Fn(usize)->Gated+'a {
    let (documents,slots)=inputs.dims();
    let edges=transfer.edge_count(inputs.gates.dims()[2]);
    let groups=transfer.groups;
    let gate=inputs.gates.clone().narrow(2,0,1).reshape([documents,slots,groups,groups]);
    let normaliser=log_normalisers.reshape([documents,slots,edges,transfer.states]).narrow(2,0,1)
        .reshape([documents,slots,transfer.states]);
    move |slot| transfer.gated_edge(0,gate.clone().narrow(1,slot,1).reshape([documents,groups,groups]),
        normaliser.clone().narrow(1,slot,1).reshape([documents,transfer.states]))
}

/// a + b state by state in log space: both rows on the larger scale, each state on its
/// larger branch.
pub(crate) fn add_messages(a:(Tensor<2>,Tensor<1>),b:(Tensor<2>,Tensor<1>))->(Tensor<2>,Tensor<1>) {
    let [d,_]=a.0.dims();let shift=finite_shift(a.1.clone().max_pair(b.1.clone()));
    let (x,y)=(a.0+(a.1-shift.clone()).reshape([d,1]),b.0+(b.1-shift.clone()).reshape([d,1]));
    let top=finite_shift(x.clone().max_pair(y.clone()));
    renormalise(safe_log((x-top.clone()).exp()+(y-top.clone()).exp())+top,shift)
}

/// The column counter (`dre_core::profile::columns`) of one sweep's `slot`.
pub(crate) fn column_guard(inputs: &ChainInputs, slot: usize) -> Option<dre_core::profile::ColumnGuard> {
    use dre_core::profile::Column;
    dre_core::profile::columns(if inputs.programs[slot].is_some() { Column::SweepProgram } else { Column::SweepPlain }, 1)
}

fn plain_layout(program: Option<&SlotProgram>, documents: usize, device: &Device) -> Option<Layout> {
    match program {
        None => Some(Layout::own(documents)),
        Some(program) if !program.plain_documents.is_empty() => Some(Layout::new(&program.plain_documents, documents, device)),
        Some(_) => None,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PlainEmissions {
    /// Document-major flattened [D*Q,S], with −∞ at programmed and padded cells.
    pub(crate) positive: Tensor<2>,
    pub(crate) tails: [Tensor<2>;2],
    roles: [Tensor<2>;2],
}

fn plain_emissions(gated: &SlotTransfers, layout: &Layout, leaf: impl Fn(usize)->Tensor<2>) -> PlainEmissions {
    let [subject,object] = [1,3].map(|start| {
        let tail = layout.rows_of(leaf(start)) + gated.at(start+1).backward_log(layout.rows_of(leaf(start+1)),layout);
        let root = gated.at(start).backward_log(tail.clone(),layout);
        (tail,root)
    });
    let positive = layout.rows_of(leaf(0)) + subject.1.clone() + object.1.clone();
    PlainEmissions { positive, tails:[subject.0,object.0], roles:[subject.1,object.1] }
}

/// The ordinary role products share the same matrices across all slots.
/// Stack only the plain cells for each product before scanning the fact roots.
fn batched_plain(inputs: &ChainInputs, transfer: &Transfer, normalisers: Tensor<2>) -> PlainEmissions {
    let (documents,slots) = inputs.dims();
    let states = transfer.states;
    let rows = documents*slots;
    let device=inputs.gates.device();
    let active = plain_cells(inputs);
    let blank=|| Tensor::full([rows,states],f32::NEG_INFINITY,&device);
    if active.is_empty() {
        return PlainEmissions { positive:blank(),tails:std::array::from_fn(|_|blank()),roles:std::array::from_fn(|_|blank()) };
    }
    let layout = Layout::new(&active,rows,&device);
    let result = plain_emissions(&cell_transfers(inputs, transfer, normalisers), &layout,
        |field|inputs.leaves[field].clone().reshape([rows,states]));
    let expand=|values| layout.write_documents(blank(),values);
    PlainEmissions {positive:expand(result.positive),tails:result.tails.map(expand),roles:result.roles.map(expand)}
}

fn plain_cells(inputs: &ChainInputs) -> Vec<usize> {
    let (_, slots) = inputs.dims();
    inputs.slot_counts.iter().enumerate().flat_map(|(document, &count)| {
        (0..count)
            .filter(move |&slot| inputs.programs[slot].as_ref()
                .is_none_or(|program| program.plain_documents.contains(&document)))
            .map(move |slot| document * slots + slot)
    }).collect()
}

/// Each lane is a flattened document/slot cell, using its own gates and normalisers.
fn cell_transfers(inputs: &ChainInputs, transfer: &Transfer, normalisers: Tensor<2>) -> SlotTransfers {
    let (documents, slots) = inputs.dims();
    let rows = documents * slots;
    let (groups, states) = (transfer.groups, transfer.states);
    let gate_edges = inputs.gates.dims()[2];
    let edges = transfer.edge_count(gate_edges);
    let gates = inputs.gates.clone().reshape([rows,gate_edges,groups,groups]);
    let normalisers = normalisers.reshape([rows,edges,states]);
    let first = usize::from(edges!=1);
    let gates = (first..edges).map(|edge| transfer.gated_edge(edge,
        gates.clone().narrow(1,if gate_edges==1 {0} else {edge},1).reshape([rows,groups,groups]),
        normalisers.clone().narrow(1,edge,1).reshape([rows,states]))).collect();
    SlotTransfers {first,gates}
}

/// Apply a picked slot's positive root emission to its incoming root message.
pub(crate) fn positive_slot(program: Option<&SlotProgram>, entry: (Tensor<2>, Tensor<1>), gated: &SlotTransfers,
    leaf: impl Fn(usize) -> Tensor<2>) -> Message {
    let layout = plain_layout(program, gated.documents(), &entry.0.device());
    let programmed = program.map(|program| program_root(program,program_emissions(program,gated).rows));
    let positive = match layout {
        Some(layout) => {
            let ordinary=plain_emissions(gated,&layout,leaf).positive;
            match programmed {
                Some(programmed)=>layout.write_documents(programmed,ordinary),
                None=>ordinary,
            }
        }
        None => programmed.expect("program documents"),
    };
    weigh(entry.0,entry.1,positive)
}

/// The circuit's partition function per document under `inputs`; with `keep`
/// every slot's messages are retained for backward sweeps and draws.
pub(crate) fn forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    forward_inner(inputs, intrinsic, transfer, keep, keep, None)
}

/// Keep the root messages and the two role emissions used by likelihood backward.
/// Sampling additionally needs the outgoing and positive-branch root messages.
pub(crate) fn likelihood_forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer,
    normalisers: Option<Tensor<2>>) -> Forward {
    forward_inner(inputs, intrinsic, transfer, true, false, normalisers)
}

#[cfg(test)]
thread_local! {
    static SWEEP_COUNTS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
pub(crate) fn sweep_counts() -> (usize, usize) {
    SWEEP_COUNTS.with(std::cell::Cell::get)
}

fn forward_inner(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool, keep_outputs: bool,
    normalisers: Option<Tensor<2>>) -> Forward {
    #[cfg(test)]
    SWEEP_COUNTS.with(|counts| {
        let (forward, backward) = counts.get();
        counts.set((forward + 1, backward));
    });
    let (documents, slots) = inputs.dims();
    let device=inputs.gates.device();
    if slots==0 {return Forward {log_evidence:Tensor::zeros([documents],&device),
        log_normalisers:Tensor::zeros([0,transfer.states],&device),entry:Vec::new(),
        out:Vec::new(),relation_entry:Vec::new(),positive:Vec::new(),emissions:Vec::new(),plain:None,programs:Vec::new()};}
    let log_normalisers=normalisers.unwrap_or_else(||transfer.slot_normalisers(inputs.gates.clone()));
    let gated=slot_transfers(inputs,transfer,log_normalisers.clone());
    let inlet=root_transfers(inputs,transfer,log_normalisers.clone());
    let states=transfer.states;
    let plain=batched_plain(inputs,transfer,log_normalisers.clone());
    let ordinary=plain.positive.clone().reshape([documents,slots,states]);
    let mut programs=Vec::with_capacity(slots);
    let mut emissions=Vec::with_capacity(slots);
    // Programs need only their own gates and leaves. Gather all slot emissions
    // before scanning the chain, including streamed ordered endpoint programs.
    let positive_roots:Vec<_>=(0..slots).map(|slot| {
        let _column=column_guard(inputs,slot);
        let ordinary=ordinary.clone().narrow(1,slot,1).reshape([documents,states]);
        let (root,program)=match &inputs.programs[slot] {
            Some(program)=>{
                let emitted=program_emissions(program,&gated(slot));
                let root=program_root(program,emitted.rows.clone());
                let root=match plain_layout(Some(program),documents,&device) {
                    Some(layout)=>layout.write_documents(root,layout.rows_of(ordinary)),
                    None=>root,
                };
                (root,Some(emitted))
            }
            None=>(ordinary,None),
        };
        if keep {programs.push(program);}
        root
    }).collect();
    let (mut x, mut scale) = match &inputs.boundary {
        Some(boundary) => boundary.start.clone(),
        None => renormalise(intrinsic.initial(inputs.initial_gates.clone()), Tensor::zeros([documents],&device)),
    };
    let (mut relation_entry,mut positive)=(Vec::new(),Vec::new());
    let (mut entry, mut out) = (Vec::new(), Vec::new());
    let layout = Layout::own(documents);
    for (slot,positive_root) in positive_roots.into_iter().enumerate() {
        let original=(x.clone(),scale.clone());
        if keep { entry.push(original.clone()); }
        if slot > 0 { (x, scale) = inlet(slot).forward_message((x, scale), &layout); }
        let at_relation=(x.clone(),scale.clone());
        if keep { relation_entry.push(at_relation.clone()); }
        if keep_outputs { positive.push(weigh(x.clone(),scale.clone(),positive_root.clone())); }
        let emission=log_add(positive_root,inputs.empty(slot));
        if keep {emissions.push(emission.clone());}
        (x,scale)=weigh(x,scale,emission);
        // Padding is an identity, never an additional latent transition or flow.
        let padding=inputs.padding(slot);
        x=x.mask_where(padding.clone().expand([documents,transfer.states]),original.0);
        scale=scale.mask_where(padding.reshape([documents]),original.1);
        if keep_outputs {out.push((x.clone(),scale.clone()));}
    }
    let log_evidence = match &inputs.boundary {
        Some(Boundary { end: (b, s), .. }) => scale + s.clone() + log_total(x + b.clone()),
        None => scale + log_total(x),
    };
    Forward {log_evidence,log_normalisers,entry,out,relation_entry,positive,emissions,plain:keep.then_some(plain),programs}
}

/// Derivatives of log Z (per document) in every input of the recursion, from one
/// backward sweep. Each is a posterior expectation: a leaf's is α ∘ e^leaf ∘ β / Z. A posterior
/// query (`Differentiate::posterior`) holds them as log masses: the leaves, the entries' rows and EMPTY.
pub(crate) struct Derivatives {
    /// `[D,Q,S]` per field: the leaves of plain positions and of plain program entries.
    pub leaves: [Tensor<3>; 5],
    /// Program entries of one value, per field: their leaf derivatives.
    pub values: [Option<ValueRows>; 5],
    /// Complement entries, per field: their leaf derivatives, for the chain rule through
    /// `complement_derivatives`.
    pub complements: [Option<ComplementDerivatives>; 5],
    pub endpoint_values: [Option<EndpointDerivatives>; 5],
    pub endpoint_complements: [Option<EndpointComplementDerivatives>; 5],
    pub ordered_endpoints: [Option<OrderedEndpointDerivatives>; 5],
    /// `[D,Q,1|5,G,G]` the transition gates E (through the products and the normalisers n), and the
    /// initial gates `[D,S]`; formed with `Differentiate::gates`.
    pub gates: Option<Tensor<5>>,
    pub initial_gates: Option<Tensor<2>>,
    pub empty:Tensor<3>,
    /// Per document, the derivatives in log ω with every local normaliser held:
    /// the Eq. (9) flows.
    pub flows: Option<DocumentFlows>,
}

/// Eq.(9) flows per document: log ρ `[D,S]` and log W `[D,5,S,S]`.
/// A weighted sweep has one row for the sum over documents.
pub(crate) struct DocumentFlows {
    pub initial: Tensor<2>,
    pub transition: Tensor<4>,
}

/// Value entries of one field: each one's (document, slot, value) and its leaf derivative, rows of
/// `derivative` `[E,S]` (an entry's leaf is score + log π row − normaliser).
pub(crate) struct ValueRows { pub entries: Vec<(usize, usize, usize)>, pub derivative: Tensor<2> }

/// Complement entries of one field: each one's (document, slot, excluded values) and its
/// leaf derivative, rows of `derivative` `[E,S]`.
pub(crate) struct ComplementDerivatives { pub entries: Vec<(usize, usize, Vec<usize>)>, pub derivative: Tensor<2> }
/// Singleton endpoint-row state masses `[E,S]`, retained for direct sparse adjoints.
pub(crate) struct EndpointDerivatives {
    pub entries: Vec<(usize, usize, crate::pointer::PointerEndpoint)>,
    pub derivative: Tensor<2>,
}
pub(crate) struct EndpointComplementDerivatives {pub entries:Vec<(usize,usize,Vec<crate::pointer::PointerEndpoint>,bool)>,pub derivative:Tensor<2>}

struct OrderedAliasRows {
    geometry: Arc<OrderedEndpoints>,
    mass: Option<Tensor<1>>,
}

/// Endpoint result gradients, rather than a retained state vector per rectangle. Byte masses
/// use one scalar per legal alias; state axes remain only on the shared token table and normalisers.
pub(crate) struct OrderedEndpointDerivatives {
    aliases: Vec<Option<OrderedAliasRows>>,
    shape: [usize; 4],
    table: Option<Tensor<2>>,
    normaliser: Option<Tensor<2>>,
}

impl OrderedEndpointDerivatives {
    fn new(shape: [usize; 4], states: usize, log: bool, device: &Device) -> Self {
        let [documents, slots, tokens, _] = shape;
        Self { aliases: (0..documents).map(|_| None).collect(), shape,
            table: (!log).then(|| Tensor::zeros([documents * tokens, states], device)),
            normaliser: (!log).then(|| Tensor::zeros([documents * slots, states], device)) }
    }

    fn add_chunk(&mut self, chunk: &OrderedLeafChunk<'_>, side: usize, derivative: Tensor<2>, log: bool) {
        let (document, slot) = chunk.document_slot();
        let [_, slots, tokens, _] = self.shape;
        let device = derivative.device();
        let index = |values: Vec<i32>| {
            let count = values.len();
            crate::plan::int(values, [count], &device)
        };
        if let Some(normaliser) = self.normaliser.take() {
            let owners = index(vec![(document * slots + slot) as i32]);
            self.normaliser = Some(normaliser.select_assign(0,owners,derivative.clone().sum_dim(0).neg(),IndexingUpdateOp::Add));
        }
        let legal = &chunk.geometry.aliases;
        let alias = self.aliases[document].get_or_insert_with(|| OrderedAliasRows {
            geometry: Arc::clone(chunk.geometry),
            mass: Some(Tensor::full([slots * legal.len()], if log { f32::NEG_INFINITY } else { 0.0 }, &device)),
        });
        let table = &mut self.table;
        chunk.visit_alias_masses(side, derivative, log, |points, mass| {
            let selected: Vec<i32> = points.iter().map(|&(_, _, point)| {
                let at = legal.binary_search(&point).expect("ordered point is in the source domain");
                (slot * legal.len() + at) as i32
            }).collect();
            let previous = alias.mass.take().expect("ordered alias masses");
            let updated = if log {
                let mut unique = selected.clone();
                unique.sort_unstable();
                unique.dedup();
                let to = selected.iter().map(|at| unique.binary_search(at).unwrap()).collect::<Vec<_>>();
                let terms = log_total(mass).reshape([points.len(),1]);
                let rows = log_scatter(terms,&to,unique.len()).reshape([unique.len()]);
                let at = index(unique);
                let merged = log_add(previous.clone().select(0,at.clone()),rows);
                previous.select_assign(0,at,merged,IndexingUpdateOp::Assign)
            } else {
                let at = index(points.iter().map(|&(_, _, p)| (document * tokens + p.token) as i32).collect());
                let old = table.take().expect("a gradient has a token table");
                *table = Some(old.select_assign(0,at,mass.clone(),IndexingUpdateOp::Add));
                previous.select_assign(0,index(selected),mass.sum_dim(1).reshape([points.len()]),IndexingUpdateOp::Add)
            };
            alias.mass = Some(updated);
        });
    }

    fn visit_alias_points(&self, mut visit: impl FnMut(&[crate::chain_circuit::ByteEntry], Tensor<1>)) {
        let [_,slots,_,bytes]=self.shape;
        for (document, rows) in self.aliases.iter().enumerate() {
            let Some(rows) = rows else { continue; };
            let legal = &rows.geometry.aliases;
            let mass = rows.mass.as_ref().expect("ordered alias masses");
            // The byte adjoint expands a selected alias into one conditional byte row.
            let tile = ((1 << 20) / bytes / legal.len()).max(1);
            for start in (0..slots).step_by(tile) {
                let end = (start + tile).min(slots);
                let points=(start..end).flat_map(|slot|legal.iter().map(move |&point|(document,slot,point))).collect::<Vec<_>>();
                let values=mass.clone().narrow(0,start*legal.len(),points.len());
                visit(&points,values);
            }
        }
    }

    /// Merge compact log masses into the existing posterior result. The tiled indices
    /// need no separate padded alias plane.
    pub(crate) fn merge_aliases(&self, alias: Tensor<4>) -> Tensor<4> {
        assert_eq!(alias.dims(),self.shape);
        let device = alias.device();
        let [_,slots,tokens,bytes]=self.shape;
        let mut output = Some(alias.reshape([self.shape.iter().product::<usize>()]));
        self.visit_alias_points(|points,values| {
            let at=crate::plan::int(points.iter().map(|&(d,q,p)|i32::try_from(((d*slots+q)*tokens+p.token)*bytes+p.byte_offset)
                .expect("ordered endpoint alias index fits i32")).collect(),[points.len()],&device);
            let old = output.take().expect("alias result");
            let values = log_add(old.clone().select(0,at.clone()),values);
            output = Some(old.select_assign(0,at,values,IndexingUpdateOp::Assign));
        });
        output.expect("alias result").reshape(self.shape)
    }

    /// Add each ordered endpoint's mass at its token without constructing byte rows.
    pub(crate) fn merge_tokens(&self, tokens: Tensor<3>) -> Tensor<3> {
        let [documents,slots,classes,_]=self.shape;
        assert_eq!(tokens.dims(),[documents,slots,classes]);
        let device=tokens.device();
        let mut output=Some(tokens.reshape([documents*slots*classes]));
        self.visit_alias_points(|points,values| {
            let addresses=points.iter().map(|&(d,q,p)|((d*slots+q)*classes+p.token) as i32).collect::<Vec<_>>();
            let mut unique=addresses.clone();
            unique.sort_unstable();unique.dedup();
            let groups=addresses.iter().map(|address|unique.binary_search(address).expect("ordered token index")).collect::<Vec<_>>();
            let count=unique.len();
            let sums=log_scatter(values.reshape([points.len(),1]),&groups,count).reshape([count]);
            let at=crate::plan::int(unique,[count],&device);
            let old=output.take().expect("token result");
            let merged=log_add(old.clone().select(0,at.clone()),sums);
            output=Some(old.select_assign(0,at,merged,IndexingUpdateOp::Assign));
        });
        output.expect("token result").reshape([documents,slots,classes])
    }

    /// Token, table and normaliser gradients, with the scaled byte contributions
    /// emitted only at legal aliases.
    pub(crate) fn into_sparse_gradients(mut self, temperature: f32, device: &Device,
        mut record: impl FnMut(&[crate::chain_circuit::ByteEntry],Tensor<1>))->(Tensor<3>,Tensor<3>,Tensor<3>) {
        let [documents,slots,tokens,_]=self.shape;
        let tokens_len=documents*slots*tokens;
        let mut token_gradient=Some(Tensor::<1>::zeros([tokens_len],device));
        self.visit_alias_points(|points,values| {
            let token_at=crate::plan::int(points.iter().map(|&(d,q,p)|((d*slots+q)*tokens+p.token) as i32).collect(),[points.len()],device);
            let old=token_gradient.take().expect("token gradient");
            token_gradient=Some(old.select_assign(0,token_at,values.clone(),IndexingUpdateOp::Add));
            record(points,values/f64::from(temperature));
        });
        let table = self.table.take().expect("ordered endpoint table gradient");
        let states = table.dims()[1];
        let normaliser = self.normaliser.take().expect("ordered endpoint normaliser gradient");
        (token_gradient.expect("token gradient").reshape([documents,slots,tokens]),
            table.reshape([documents,tokens,states]),normaliser.reshape([documents,slots,states]))
    }
}

/// What a differentiating sweep needs beyond the inputs: whether it is a posterior query, which
/// forms only the leaf and EMPTY posteriors, as log masses so a value keeps its mass however far
/// below f32's range it lies, and no gate derivatives; and whether to form the flows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Differentiate { pub posterior: bool, pub flows: bool }

pub(crate) struct WeightedFlows<'a> {
    pub documents: &'a Tensor<1>,
    pub flows_only: bool,
    pub signs: FlowSigns,
}

/// Which signs can occur in the supplied document weights.
#[derive(Clone, Copy)]
pub(crate) enum FlowSigns {
    Signed,
    Nonnegative,
    Nonpositive,
    Zero,
}

impl FlowSigns {
    pub(crate) fn from_host(weights: &[f64]) -> Self {
        match (weights.iter().all(|&weight| weight >= 0.0), weights.iter().all(|&weight| weight <= 0.0)) {
            (true, true) => Self::Zero,
            (true, false) => Self::Nonnegative,
            (false, true) => Self::Nonpositive,
            (false, false) => Self::Signed,
        }
    }
}

/// The backward sweep's products: the adjoint entering each slot's EMPTY branch, and the
/// derivatives when asked.
pub(crate) struct Backward {
    pub derivatives: Option<Derivatives>,
    pub empty_beta:Vec<(Tensor<2>,Tensor<1>)>,
}

/// Buffered row factors for one edge's gated pair counts.
#[derive(Default)]
struct FlowFactors {
    forward: Vec<Tensor<4>>,
    backward: Vec<Tensor<3>>,
    gates: Vec<Tensor<4>>,
    owners: Vec<Tensor<1, Int>>,
    rows: usize,
}

const FLOW_FACTOR_ELEMENTS: usize = 1 << 22;

/// The document VJP can have either sign. Keep its absolute weight with the
/// log factors and subtract the two nonnegative contractions after summing.
struct FlowWeights {
    values: Tensor<1>,
    documents: Tensor<1, Int>,
    positive: Option<Tensor<1>>,
    negative: Option<Tensor<1>>,
}

impl FlowWeights {
    fn new(values: Tensor<1>, signs: FlowSigns) -> Self {
        let [documents] = values.dims();
        let end = i32::try_from(documents).expect("document count fits i32");
        let documents = crate::plan::int((0..end).collect(), [documents], &values.device());
        let (positive, negative) = match signs {
            FlowSigns::Signed => {
                let log = values.clone().abs().log();
                let in_sign = |excluded| log.clone().mask_fill(excluded, f32::NEG_INFINITY);
                (Some(in_sign(values.clone().lower_equal_elem(0.0))),
                    Some(in_sign(values.clone().greater_equal_elem(0.0))))
            }
            FlowSigns::Nonnegative => (Some(values.clone().log()), None),
            FlowSigns::Nonpositive => (None, Some(values.clone().abs().log())),
            FlowSigns::Zero => (None, None),
        };
        Self { values, documents, positive, negative }
    }
}

/// Accumulators of one sweep that differentiates.
struct Sweep<'a> {
    transfer: &'a Transfer,
    log_z: Tensor<1>,
    documents: usize,
    gates: bool,
    flows: bool,
    /// A posterior query: every derivative is kept as its log (`Differentiate::posterior`).
    log: bool,
    gate_edges: usize,
    /// Current slot's derivative in log E [D,G,G] per gate bank.
    gate_gradient: [Option<Tensor<3>>; CHAIN_FIELDS],
    /// Program contributions to the plain leaves, indexed by slot.
    slot_leaves: [Vec<Option<Tensor<2>>>; 5],
    slot_gates: [Vec<Option<Tensor<3>>>; CHAIN_FIELDS],
    values: [EntryChunks<(usize, usize, usize)>; 5],
    complements: [EntryChunks<(usize, usize, Vec<usize>)>; 5],
    endpoint_values: [EntryChunks<(usize, usize, crate::pointer::PointerEndpoint)>; 5],
    endpoint_complements: [EntryChunks<(usize, usize, Vec<crate::pointer::PointerEndpoint>, bool)>; 5],
    ordered_endpoints: [Option<OrderedEndpointDerivatives>; 5],
    transition: [Option<Tensor<3>>; CHAIN_FIELDS],
    flow_weights: Option<FlowWeights>,
    flow_factors: [FlowFactors; CHAIN_FIELDS],
}

struct EntryChunks<E> {
    entries: Vec<E>,
    derivatives: Vec<Tensor<2>>,
}

impl<E> Default for EntryChunks<E> {
    fn default() -> Self { Self { entries: Vec::new(), derivatives: Vec::new() } }
}

impl<E> EntryChunks<E> {
    fn push(&mut self, entries: Vec<E>, derivative: Tensor<2>) {
        self.entries.extend(entries);
        self.derivatives.push(derivative);
    }

    fn finish(mut self) -> Option<(Vec<E>, Tensor<2>)> {
        let derivative = match self.derivatives.len() {
            0 => return None,
            1 => self.derivatives.pop().unwrap(),
            _ => Tensor::cat(self.derivatives, 0),
        };
        Some((self.entries, derivative))
    }
}

impl Sweep<'_> {
    /// Contract the buffered factors for one edge's Eq. (9) counts. A weighted
    /// tile uses one shared pair matrix with its owner weight on each row.
    fn flush_flows(&mut self, edge: usize) {
        let FlowFactors { forward, backward, gates, owners, rows } = std::mem::take(&mut self.flow_factors[edge]);
        if rows == 0 { return; }
        fn join<K: burn::tensor::kind::Basic, const N: usize>(mut parts: Vec<Tensor<N, K>>, axis: usize) -> Tensor<N, K> {
            if parts.len() == 1 { parts.pop().unwrap() } else { Tensor::cat(parts, axis) }
        }
        let (groups, width, states) = (self.transfer.groups, self.transfer.width, self.transfer.states);
        let documents = if owners.is_empty() { self.documents } else { 1 };
        let weights = self.transfer.weights[self.transfer.weight_edge(edge)].scaled_log_weights.clone()
            .reshape([1, groups, width, groups, width]);
        let gates = join(gates, 1).swap_dims(1, 2).reshape([documents, groups, rows, groups, 1]);
        let beta = join(backward, 1).reshape([documents, 1, rows, groups, width]);
        let left = join(forward, 3).reshape([documents * groups, width, rows]);
        let right = (beta + gates).reshape([documents * groups, rows, states]);
        let contract = |left| {
            (log_product(left, right.clone()).reshape([documents, groups, width, groups, width])
                + weights.clone()).exp().reshape([documents, states, states])
        };
        let direct = if let Some(weights) = &self.flow_weights {
            let owners = join(owners, 0);
            let one_sign = |weight: &Tensor<1>| {
                contract(left.clone() + weight.clone().select(0, owners.clone()).reshape([1, 1, rows]))
            };
            match (&weights.positive, &weights.negative) {
                (Some(positive), Some(negative)) => one_sign(positive) - one_sign(negative),
                (Some(positive), None) => one_sign(positive),
                (None, Some(negative)) => one_sign(negative).neg(),
                (None, None) => unreachable!("at least one weight sign occurs"),
            }
        } else {
            contract(left)
        };
        let transition = &mut self.transition[edge];
        *transition = Some(match transition.take() { Some(sum) => sum + direct, None => direct });
    }

    /// The backward message and shifted gates stay separate until the tile is flushed.
    /// The weighted reduction axis consists of actual rows, each with its document owner.
    fn buffer_flows(&mut self, edge: usize, layout: &Layout, active: Option<&[usize]>,
        forward: Tensor<2>, backward: Tensor<2>, gates: Tensor<3>) {
        let (groups, width, states) = (self.transfer.groups, self.transfer.width, self.transfer.states);
        let (forward, backward, gates, owners, max_rows) = if let Some(weights) = &self.flow_weights {
            let (forward, backward, gates, owners) = match active {
                Some(active) => {
                    if active.is_empty() { return; }
                    debug_assert!(layout.document_indices().is_none());
                    let device = forward.device();
                    let at = crate::plan::int(active.iter().map(|&doc| doc as i32).collect(), [active.len()], &device);
                    (forward.select(0, at.clone()), backward.select(0, at.clone()), gates.select(0, at.clone()), at)
                }
                None => (forward, backward, gates, layout.document_indices().unwrap_or(&weights.documents).clone()),
            };
            let rows = owners.dims()[0];
            (forward.reshape([1, rows, groups, width]).permute([0, 2, 3, 1]),
                backward.reshape([1, rows, states]), gates.reshape([1, rows, groups, groups]),
                Some(owners), (FLOW_FACTOR_ELEMENTS / (groups * states).max(1)).max(1))
        } else {
            let documents = self.documents;
            let padded = layout.padded;
            let pad = |values| layout.pad(values, f32::NEG_INFINITY);
            (pad(forward).reshape([documents, padded, groups, width]).permute([0, 2, 3, 1]),
                pad(backward), pad(gates.reshape([layout.rows, groups * groups])).reshape([documents, padded, groups, groups]),
                None, (FLOW_FACTOR_ELEMENTS / (documents * groups * states).max(1)).clamp(1, 64))
        };

        let mut start = 0;
        let rows = backward.dims()[1];
        while start < rows {
            let tile = &mut self.flow_factors[edge];
            let count = (rows - start).min(max_rows - tile.rows);
            tile.forward.push(forward.clone().narrow(3, start, count));
            tile.backward.push(backward.clone().narrow(1, start, count));
            tile.gates.push(gates.clone().narrow(1, start, count));
            if let Some(owners) = &owners { tile.owners.push(owners.clone().narrow(0, start, count)); }
            tile.rows += count;
            start += count;
            if tile.rows == max_rows { self.flush_flows(edge); }
        }
    }

    /// s + t − log Z per row `[rows,1]`, rows of documents `owners`: the log weight that
    /// makes a forward message and an adjoint met at one place a posterior.
    fn weight(&self, s: Tensor<1>, t: Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        let [rows] = s.dims();
        let log_z = match owners { Some(owners) => self.log_z.clone().select(0, owners.clone()), None => self.log_z.clone() };
        let absent=log_z.clone().equal_elem(f32::NEG_INFINITY);
        (s+t-finite_shift(log_z)).mask_fill(absent,f32::NEG_INFINITY).reshape([rows,1])
    }

    /// The derivative of a leaf from the message after it and the adjoint there, formed in
    /// log space before one exponential; a posterior query keeps the log.
    fn posterior(&self, after: &(Tensor<2>, Tensor<1>), b: &Tensor<2>, s: &Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        let log = after.0.clone() + b.clone() + self.weight(after.1.clone(), s.clone(), owners);
        if self.log { log } else { log.exp() }
    }

    fn add_leaf(&mut self, slot: usize, field: usize, value: Tensor<2>) {
        let leaf = &mut self.slot_leaves[field][slot];
        *leaf = Some(match leaf.take() {
            Some(sum) if self.log => log_add(sum, value),
            Some(sum) => sum + value,
            None => value,
        });
    }

    fn ordered_endpoint(&mut self, field: usize, chunk: &OrderedLeafChunk<'_>, side: usize, derivative: Tensor<2>) {
        let bank = chunk.bank(side);
        let shape = bank.byte_law.as_ref().expect("ordered endpoint byte law").dims();
        let (states,log,device) = (self.transfer.states,self.log,derivative.device());
        self.ordered_endpoints[field].get_or_insert_with(|| OrderedEndpointDerivatives::new(shape,states,log,&device))
            .add_chunk(chunk,side,derivative,log);
    }

    /// Whether a transfer's adjoint records anything beyond the message (`transfer`); otherwise
    /// the plain adjoint gives the same message.
    fn records_transfers(&self) -> bool { self.gates || self.flows }

    fn records_leaves(&self) -> bool { self.gates || self.log }

    /// Each edge contributes posterior pair masses. A log gate receives its
    /// block's mass minus the mass leaving each source state times that state's
    /// prior share of the block. The Eq. (9) flows keep the normalizer fixed.
    #[allow(clippy::too_many_arguments)]
    fn transfer(&mut self, edge: usize, gated: &Gated, layout: &Layout, x: &Message,
        (b,s): Message, propagate: bool, active_flow_rows: Option<&[usize]>) -> Option<Message> {
        let (message, gradient) = self.transfer_rows(edge, gated, layout, x, (b, s), propagate, active_flow_rows);
        self.add_slot_gate(edge, layout, gradient);
        message
    }

    fn add_slot_gate(&mut self, edge: usize, layout: &Layout, gradient: Option<Tensor<3>>) {
        if let Some(gradient) = gradient {
            let rows = layout.rows;
            let documents = self.documents;
            let groups = self.transfer.groups;
            let gradient = layout.pad(gradient.reshape([rows,groups*groups]),0.0)
                .sum_dim(1).reshape([documents,groups,groups]);
            let bank=if self.gate_edges==1 {0} else {edge};
            self.gate_gradient[bank]=Some(match self.gate_gradient[bank].take() {Some(sum)=>sum+gradient,None=>gradient});
        }
    }

    /// Gate rows identify cells, while message scales and Eq. (9) weights belong to documents.
    #[allow(clippy::too_many_arguments)]
    fn transfer_rows(&mut self, edge: usize, gated: &Gated, document_rows: &Layout, x: &Message,
        (b,s): Message, propagate: bool, active_flow_rows: Option<&[usize]>) -> (Option<Message>, Option<Tensor<3>>) {
        let [rows,_]=b.dims();
        if rows==0 {return (propagate.then_some((b,s)), None);}
        let groups=self.transfer.groups;
        let normaliser=gated.log_normaliser.clone();
        let a=gated.forward_input(x.0.clone()+self.weight(x.1.clone(),s.clone(),document_rows.document_indices()),&normaliser);
        let log_gates=gated.log_gates.clone().reshape([rows,groups,groups]);
        let shifted=log_gates.clone()+gated.block_max.clone();
        let (moved, gradient)=if self.gates {
            let (moved,gradient)=gated.grouped.transposed_with_gate_gradient(b.clone(),shifted.clone(),a.clone(),
                log_gates,gated.log_row_group.clone(),normaliser.clone());
            (Some(moved), Some(gradient))
        } else { (propagate.then(||gated.grouped.product(b.clone(),shifted.clone(),true)), None) };
        if self.flows && self.flow_weights.as_ref().is_none_or(|weights| weights.positive.is_some() || weights.negative.is_some()) {
            self.buffer_flows(edge, document_rows, active_flow_rows, a, b, shifted);
        }
        (propagate.then(||renormalise(gated.backward_output(moved.expect("propagated transfer"),&normaliser),s)), gradient)
    }

    /// Collect the root and streamed program gate derivatives of one slot.
    fn close_gates(&mut self) {
        if self.gates {
            for bank in 0..self.gate_edges {
                self.slot_gates[bank].push(self.gate_gradient[bank].take());
            }
        }
    }
}

struct RoleRows {
    root: Message,
    leaves: [Tensor<2>; 2],
    tail: Tensor<2>,
}

struct RoleAdjoints {
    leaves: Option<[Tensor<2>; 2]>,
    gates: [Option<Tensor<3>>; 2],
}

/// A batch of independent start/end arms. Each root includes the relation and the opposite role.
fn role_adjoint(sweep: &mut Sweep, start: usize, gate_rows: &Layout, document_rows: &Layout,
    gated: &SlotTransfers, RoleRows { root, leaves: [first, second], tail }: RoleRows) -> RoleAdjoints {
    let owners = document_rows.document_indices();
    let rows = first.dims()[0];
    let own = Layout::own(rows);
    let first_edge = gated.at(start).for_rows(gate_rows);
    let second_edge = gated.at(start + 1).for_rows(gate_rows);
    let zero = Tensor::<1>::zeros([rows], &first.device());
    let prefix = first_edge.forward_message(root.clone(), &own);
    let at_end = weigh(prefix.0.clone(), prefix.1.clone(), first);
    let gates = if sweep.records_transfers() {
        let (_, first) = sweep.transfer_rows(start, &first_edge, document_rows, &root,
            (tail.clone(), zero.clone()), false, None);
        let (_, end) = sweep.transfer_rows(start + 1, &second_edge, document_rows, &at_end,
            (second.clone(), zero.clone()), false, None);
        [first, end]
    } else { [None, None] };
    let leaves = sweep.records_leaves().then(|| {
        let start_mass = sweep.posterior(&prefix, &tail, &zero, owners);
        let end_prefix = second_edge.forward_message(at_end, &own);
        let end_mass = sweep.posterior(&end_prefix, &second, &zero, owners);
        [start_mass, end_mass]
    });
    RoleAdjoints { leaves, gates }
}

/// Scatter local edge adjoints to the gate bank of each document/slot cell, across all batches.
#[derive(Default)]
struct CellGateAdjoints {
    banks: [Option<Tensor<2>>; CHAIN_FIELDS],
}

impl CellGateAdjoints {
    fn add(&mut self, start: usize, gate_edges: usize, cells: &Layout, gradients: [Option<Tensor<3>>; 2]) {
        for (side, gradient) in gradients.into_iter().enumerate() {
            let Some(gradient) = gradient else { continue; };
            let [rows, groups, _] = gradient.dims();
            let bank = &mut self.banks[if gate_edges == 1 { 0 } else { start + side }];
            let values = gradient.reshape([rows, groups * groups]);
            *bank = Some(match cells.document_indices() {
                Some(index) => bank.take().unwrap_or_else(|| Tensor::zeros([cells.documents, groups * groups], &values.device()))
                    .select_assign(0, index.clone(), values, IndexingUpdateOp::Add),
                None => bank.take().map_or_else(|| values.clone(), |sum| sum + values.clone()),
            });
        }
    }

    fn finish(self, slots_gradients: [Vec<Option<Tensor<3>>>; CHAIN_FIELDS], gates: &Tensor<5>) -> Tensor<5> {
        let [documents, slots, banks, groups, _] = gates.dims();
        let device = gates.device();
        // The root scan and streamed rectangles supplied the base; add the
        // ordinary rows to their existing bank, including tied gate bank zero.
        let shape = [documents, slots, groups, groups];
        Tensor::stack(self.banks.into_iter().zip(slots_gradients).take(banks).map(|(local, mut base)| {
            let local = local.map(|gradient| gradient.reshape(shape));
            if base.iter().all(Option::is_none) {
                return local.unwrap_or_else(|| Tensor::zeros(shape, &device));
            }
            base.reverse();
            let zero = Tensor::zeros([documents, groups, groups], &device);
            let base = Tensor::<3>::stack::<4>(base.into_iter().map(|gradient| gradient.unwrap_or_else(|| zero.clone())).collect(), 1);
            local.map_or_else(|| base.clone(), |local| local + base.clone())
        }).collect(), 2)
    }
}

fn batched_plain_adjoint(sweep: &mut Sweep, inputs: &ChainInputs, gated: &SlotTransfers, root: Message,
    emission: &PlainEmissions, gradients: &mut CellGateAdjoints) -> [Option<Tensor<3>>; CHAIN_FIELDS] {
    let (documents, slots) = inputs.dims();
    let states = root.0.dims()[1];
    let device = root.0.device();
    let active = plain_cells(inputs);
    if active.is_empty() { return Default::default(); }
    let cells = Layout::new(&active, documents * slots, &device);
    let owners = active.iter().map(|&cell| cell / slots).collect::<Vec<_>>();
    let owners = Layout::new(&owners, documents, &device);
    let root = cells.messages_of(root);
    let leaf = |field: usize| cells.rows_of(inputs.leaves[field].clone().reshape([documents * slots, states]));
    let roles = emission.roles.each_ref().map(|values| cells.rows_of(values.clone()));
    let relation=leaf(0);
    let fill = if sweep.log { f32::NEG_INFINITY } else { 0.0 };
    let expand = |values| {
        cells.write_documents(Tensor::full([documents * slots, states], fill, &device), values)
            .reshape([documents, slots, states])
    };
    let mut leaves: [Option<Tensor<3>>; CHAIN_FIELDS] = Default::default();
    if sweep.records_leaves() {
        let at = weigh(root.0.clone(), root.1.clone(), roles[0].clone() + roles[1].clone());
        let zero = Tensor::<1>::zeros([cells.rows], &device);
        leaves[0] = Some(expand(sweep.posterior(&at, &relation, &zero, owners.document_indices())));
    }
    for role in 0..2 {
        let start = 1 + 2 * role;
        let root = weigh(root.0.clone(), root.1.clone(), relation.clone() + roles[1-role].clone());
        let result = role_adjoint(sweep, start, &cells, &owners, gated, RoleRows {
            root, leaves: [leaf(start), leaf(start+1)], tail: cells.rows_of(emission.tails[role].clone()),
        });
        gradients.add(start, sweep.gate_edges, &cells, result.gates);
        if let Some([first, end]) = result.leaves {
            leaves[start] = Some(expand(first));
            leaves[start + 1] = Some(expand(end));
        }
    }
    leaves
}

struct SegmentRows<'a> {
    slot: usize,
    program: &'a SlotProgram,
    rows: RoleRows,
}

#[derive(Default)]
struct SegmentBatch<'a> {
    rows: [Vec<SegmentRows<'a>>; 2],
    counts: [usize; 2],
}

impl<'a> SegmentBatch<'a> {
    fn push(&mut self, role: usize, row: SegmentRows<'a>) {
        self.counts[role] += row.rows.tail.dims()[0];
        self.rows[role].push(row);
    }

    fn flush(&mut self, role: usize, slots: usize, sweep: &mut Sweep, gated: &SlotTransfers, gradients: &mut CellGateAdjoints) {
        let count = std::mem::take(&mut self.counts[role]);
        if count == 0 { return; }
        let rows = std::mem::take(&mut self.rows[role]);
        let device = rows[0].rows.tail.device();
        let documents = sweep.documents;
        let start = 1 + 2 * role;
        let mut cell_indices = Vec::with_capacity(count);
        let mut owner_indices = Vec::with_capacity(count);
        let mut roots = Vec::with_capacity(rows.len());
        let mut scales = Vec::with_capacity(rows.len());
        let mut first = Vec::with_capacity(rows.len());
        let mut second = Vec::with_capacity(rows.len());
        let mut tails = Vec::with_capacity(rows.len());
        let mut output = Vec::with_capacity(rows.len());
        for SegmentRows { slot, program, rows: RoleRows { root: (root, scale), leaves: [a, b], tail } } in rows {
            let owners = &program.segments[1 + role].owners;
            owner_indices.extend(owners.iter().map(|&row| program.gates[row]));
            cell_indices.extend(owners.iter().map(|&row| program.gates[row] * slots + slot));
            output.push((slot, program, owners.len()));
            roots.push(root);
            scales.push(scale);
            first.push(a);
            second.push(b);
            tails.push(tail);
        }
        let cells = Layout::new(&cell_indices, documents * slots, &device);
        let owners = Layout::new(&owner_indices, documents, &device);
        let result = role_adjoint(sweep, start, &cells, &owners, gated, RoleRows {
            root: (Tensor::cat(roots, 0), Tensor::cat(scales, 0)),
            leaves: [Tensor::cat(first, 0), Tensor::cat(second, 0)], tail: Tensor::cat(tails, 0),
        });
        gradients.add(start, sweep.gate_edges, &cells, result.gates);
        if let Some(derivatives) = result.leaves {
            let mut offset = 0;
            for (slot, program, count) in output {
                for (side, derivative) in derivatives.iter().enumerate() {
                    sweep.entries(slot, start + side, &program.segments[1 + role].specs[side], &program.masks,
                        &program.endpoint_masks, derivative.clone().narrow(0, offset, count), &device);
                }
                offset += count;
            }
        }
    }
}

fn program_adjoint<'a>(sweep: &mut Sweep, slot: usize, program: &'a SlotProgram, emission: &ProgramEmissions,
    gated: &SlotTransfers, root: &Message, segments: &mut SegmentBatch<'a>) {
    let rows=program.sources.len();
    if rows==0 {return;}
    let device=root.0.device();
    let documents=gated.documents();
    let index=|list:&[usize]|crate::plan::int(list.iter().map(|&row|row as i32).collect(),[list.len()],&device);
    let source=index(&program.sources);
    let weights:Vec<_>=program.targets.iter().enumerate().map(|(_row,targets)| {
        let weight = targets.iter().map(|&(_,weight)|weight).sum::<f32>().ln();
        #[cfg(test)]
        let weight = weight + program.log_row_weight(_row);
        weight
    }).collect();
    let root=(root.0.clone().select(0,source.clone()),root.1.clone().select(0,source)+crate::plan::float(weights,[rows],&device));
    let select=|message:&Message, owners:&[usize]| {
        let at=index(owners);
        (message.0.clone().select(0,at.clone()),message.1.clone().select(0,at))
    };
    let layout=|owners:&[usize]| {
        let owners:Vec<_>=owners.iter().map(|&row|program.gates[row]).collect();
        Layout::new(&owners,documents,&device)
    };
    let relation=&program.segments[0];
    if sweep.records_leaves() && !relation.owners.is_empty() {
        let at=weigh(root.0.clone(),root.1.clone(),emission.roles[0].clone()+emission.roles[1].clone());
        let at=select(&at,&relation.owners);
        let layout=layout(&relation.owners);
        let zero=Tensor::<1>::zeros([layout.rows],&device);
        let derivative=sweep.posterior(&at,&relation.leaves[0],&zero,layout.document_indices());
        sweep.entries(slot,0,&relation.specs[0],&program.masks,&program.endpoint_masks,derivative,&device);
    }
    for role in 0..2 {
        let segment=&program.segments[1+role];
        let start=1+2*role;
        let context=weigh(root.0.clone(),root.1.clone(),emission.relation.clone()+emission.roles[1-role].clone());
        if !segment.owners.is_empty() {
            segments.push(role, SegmentRows { slot, program, rows: RoleRows {
                root: select(&context, &segment.owners),
                leaves: [segment.leaves[0].clone(), segment.leaves[1].clone()],
                tail: emission.role_tail[role].clone(),
            } });
        }
        program.visit_ordered_chunks(1+role,None,gated,|chunk| {
            let document=program.gates[chunk.owner];
            let count=chunk.points.len();
            let layout=Layout::new(&vec![document;count],documents,&device);
            let at=repeat_message(message_row(&context,chunk.owner),count);
            let tail=ordered_tail(1+role,&chunk,gated,document);
            let result = role_adjoint(sweep, start, &layout, &layout, gated,
                RoleRows { root: at, leaves: chunk.leaves.clone(), tail });
            for (side, gradient) in result.gates.into_iter().enumerate() {
                sweep.add_slot_gate(start + side, &layout, gradient);
            }
            if let Some(derivatives)=result.leaves {
                for (side,derivative) in derivatives.into_iter().enumerate() { sweep.ordered_endpoint(start+side,&chunk,side,derivative); }
            }
            true
        });
    }
}

impl Sweep<'_> {
    /// Entry derivatives `[E,S]` of one field: plain entries into the slot's leaf derivative (in log
    /// space for a posterior query), value and complement entries kept with their values.
    fn entries(&mut self, slot: usize, field: usize, specs: &[(usize, Leaf)], masks: &[Vec<usize>], endpoint_masks:&[Vec<crate::pointer::PointerEndpoint>], derivative: Tensor<2>, device: &Device) {
        let (mut plain, mut plain_rows, mut values, mut value_rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut complements, mut complement_rows) = (Vec::new(), Vec::new());
        let (mut endpoint_sets, mut endpoint_set_rows) = (Vec::new(), Vec::new());
        let (mut endpoints, mut endpoint_rows) = (Vec::new(), Vec::new());
        for (row, &(at, leaf)) in specs.iter().enumerate() {
            debug_assert_eq!(at, slot);
            match leaf {
                Leaf::Plain(d) => { plain.push(d); plain_rows.push(row); }
                Leaf::Value(d, v) => { values.push((d, slot, v)); value_rows.push(row); }
                Leaf::Except(d, m) => { complements.push((d, slot, masks[m].clone())); complement_rows.push(row); }
                Leaf::EndpointValue(d, v) => { endpoints.push((d, slot, v)); endpoint_rows.push(row); }
                Leaf::EndpointSet(d,m)|Leaf::EndpointExcept(d,m)=> {endpoint_sets.push((d,slot,endpoint_masks[m].clone(),matches!(leaf,Leaf::EndpointExcept(..))));endpoint_set_rows.push(row);}
            }
        }
        let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], device);
        let states = derivative.dims()[1];
        if !plain.is_empty() {
            let rows = derivative.clone().select(0, index(&plain_rows));
            let leaf = if self.log { log_scatter(rows, &plain, self.documents) } else {
                Tensor::<2>::zeros([self.documents, states], device).select_assign(0, index(&plain), rows, burn::tensor::IndexingUpdateOp::Add)
            };
            self.add_leaf(slot, field, leaf);
        }
        if !complements.is_empty() {
            let rows = derivative.clone().select(0, index(&complement_rows));
            self.complements[field].push(complements, rows);
        }
        if !endpoints.is_empty() {
            let mass = derivative.clone().select(0, index(&endpoint_rows));
            self.endpoint_values[field].push(endpoints, mass);
        }
        if !endpoint_sets.is_empty() {
            let mass=derivative.clone().select(0,index(&endpoint_set_rows));
            self.endpoint_complements[field].push(endpoint_sets, mass);
        }
        if !values.is_empty() {
            let rows = derivative.select(0, index(&value_rows));
            self.values[field].push(values, rows);
        }
    }
}

/// Root-to-root backward sweep. Each site's two local role adjoints receive
/// its root context multiplied by the relation and the opposite role.
pub(crate) fn backward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    differentiate: Option<Differentiate>) -> Backward {
    backward_inner(inputs,intrinsic,transfer,forward,differentiate,None)
}

pub(crate) fn backward_weighted(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    flows: bool, weights: WeightedFlows<'_>) -> Backward {
    backward_inner(inputs,intrinsic,transfer,forward,Some(Differentiate{posterior:false,flows}),Some(weights))
}

fn backward_inner(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    differentiate: Option<Differentiate>, weights: Option<WeightedFlows<'_>>) -> Backward {
    #[cfg(test)]
    SWEEP_COUNTS.with(|counts| {
        let (forward, backward) = counts.get();
        counts.set((forward, backward + 1));
    });
    let (documents,slots)=inputs.dims();
    let states=transfer.states;
    let device=inputs.gates.device();
    let flow_rows=if weights.is_some(){1}else{documents};
    let flows_only=weights.as_ref().is_some_and(|weights|weights.flows_only);
    if slots==0 {return Backward {empty_beta:Vec::new(),derivatives:differentiate.map(|d|Derivatives {
        leaves:std::array::from_fn(|_|Tensor::zeros([documents,0,states],&device)),values:Default::default(),complements:Default::default(),
        endpoint_values:Default::default(),endpoint_complements:Default::default(),ordered_endpoints:Default::default(),
        gates:(!d.posterior&&!flows_only).then(||Tensor::zeros(inputs.gates.dims(),&device)),
        initial_gates:(!d.posterior&&!flows_only).then(||Tensor::zeros([documents,states],&device)),
        empty:Tensor::zeros([documents,0,states],&device),
        flows:d.flows.then(||DocumentFlows {initial:Tensor::zeros([flow_rows,states],&device),
            transition:Tensor::zeros([flow_rows,CHAIN_FIELDS,states,states],&device)}),
    })};}
    let gated=slot_transfers(inputs,transfer,forward.log_normalisers.clone());
    let inlet=root_transfers(inputs,transfer,forward.log_normalisers.clone());
    let own=Layout::own(documents);
    let mut empty_beta=Vec::with_capacity(slots);
    let mut inlet_gradient=vec![None;slots];
    let mut sweep=differentiate.map(|Differentiate { posterior,flows }|Sweep {
        transfer,log_z:forward.log_evidence.clone(),documents,gates:!posterior&&!flows_only,flows,log:posterior,
        gate_edges:inputs.gates.dims()[2],gate_gradient:Default::default(),
        slot_leaves:std::array::from_fn(|_|vec![None;slots]),slot_gates:Default::default(),values:Default::default(),complements:Default::default(),
        endpoint_values:Default::default(),endpoint_complements:Default::default(),ordered_endpoints:Default::default(),
        transition:Default::default(),flow_factors:Default::default(),
        flow_weights:weights.map(|weights|FlowWeights::new(weights.documents.clone(), weights.signs)),
    });
    let mut next=inputs.boundary.as_ref().map(|limit|limit.end.clone()).unwrap_or_else(||
        (Tensor::zeros([documents,states],&device),Tensor::zeros([documents],&device)));
    for slot in (0..slots).rev() {
        let output=next;
        empty_beta.push(output.clone());
        let padding=inputs.padding(slot).expand([documents,states]);
        let active=(output.0.clone().mask_fill(padding.clone(),f32::NEG_INFINITY),output.1.clone());
        let (b,s)=weigh(active.0,active.1,forward.emissions[slot].clone());
        let propagated=if slot>0 {
            let current=inlet(slot);
            match sweep.as_mut() {
                Some(sweep) if sweep.records_transfers() => {
                    let active = (sweep.flows && sweep.flow_weights.is_some()
                        && inputs.slot_counts.iter().any(|&count| count <= slot)).then(|| {
                        inputs.slot_counts.iter().enumerate()
                            .filter_map(|(doc, &count)| (slot < count).then_some(doc)).collect::<Vec<_>>()
                    });
                    sweep.transfer(0, &current, &own, &forward.entry[slot], (b, s), true, active.as_deref())
                        .expect("propagated root transfer")
                }
                _=>current.backward_message((b,s),&own),
            }
        }else{(b,s)};
        next=add_messages(propagated,(output.0.mask_fill(padding.bool_not(),f32::NEG_INFINITY),output.1));
        if let Some(sweep)=sweep.as_mut(){inlet_gradient[slot]=sweep.gate_gradient[0].take();}
    }
    empty_beta.reverse();
    let derivatives=sweep.map(|mut sweep|{
        // The root scan is serial. Local arms reuse the root messages, with
        // the ordinary rows batched and the endpoint rectangles streamed.
        let mut segments = SegmentBatch::default();
        let mut gradients = CellGateAdjoints::default();
        let cells = cell_transfers(inputs, transfer, forward.log_normalisers.clone());
        let per_batch = (crate::chain_gated::GATED_ELEMENTS / (transfer.groups * states).max(1)).max(1);
        let rows = documents * slots;
        let flatten = |messages: &[Message]| (
            Tensor::<2>::stack::<3>(messages.iter().map(|row| row.0.clone()).collect(), 1).reshape([rows, states]),
            Tensor::<1>::stack::<2>(messages.iter().map(|row| row.1.clone()).collect(), 1).reshape([rows]),
        );
        let (prefix, prefix_scale) = flatten(&forward.relation_entry);
        let (suffix, suffix_scale) = flatten(&empty_beta);
        let suffix = suffix.mask_fill(inputs.padded.clone().reshape([rows, 1]).expand([rows, states]), f32::NEG_INFINITY);
        // EMPTY is a sibling of the positive arms and uses the same root context.
        let owner_indices = (0..rows).map(|row| row / slots).collect::<Vec<_>>();
        let owners = Layout::new(&owner_indices, documents, &device);
        let empty = if sweep.records_leaves() {
            let after = weigh(prefix.clone(), prefix_scale.clone(), inputs.empty.clone().reshape([rows, states]));
            sweep.posterior(&after, &suffix, &suffix_scale, owners.document_indices()).reshape([documents, slots, states])
        } else { Tensor::zeros([documents, 0, states], &device) };
        let root = renormalise(prefix + suffix, prefix_scale + suffix_scale);
        let slot_roots = (root.0.clone().reshape([documents, slots, states]), root.1.clone().reshape([documents, slots]));
        for slot in (0..slots).rev() {
            let _column=column_guard(inputs,slot);
            sweep.gate_gradient[0]=inlet_gradient[slot].take();
            if let Some(program)=inputs.programs[slot].as_ref() {
                let at_root = (slot_roots.0.clone().narrow(1, slot, 1).reshape([documents, states]),
                    slot_roots.1.clone().narrow(1, slot, 1).reshape([documents]));
                program_adjoint(&mut sweep,slot,program,forward.programs[slot].as_ref().expect("program emissions"),
                    &gated(slot),&at_root,&mut segments);
                for role in 0..2 {
                    if segments.counts[role] >= per_batch {
                        segments.flush(role, slots, &mut sweep, &cells, &mut gradients);
                    }
                }
            }
            sweep.close_gates();
        }
        for role in 0..2 { segments.flush(role, slots, &mut sweep, &cells, &mut gradients); }
        let mut plain = batched_plain_adjoint(&mut sweep, inputs, &cells, root,
            forward.plain.as_ref().expect("plain emissions"), &mut gradients);
        let initial=sweep.records_transfers().then(||{
            if inputs.boundary.is_some(){return Tensor::zeros([documents,states],&device);}
            sweep.posterior(&forward.entry[0],&next.0,&next.1,None)
                .mask_fill(inputs.padding(0).expand([documents,states]),0.0)
        });
        let initial_gates=sweep.gates.then(||{
            let initial=initial.clone().expect("initial posterior with gates");
            let log_initial=intrinsic.initial(inputs.initial_gates.clone());
            let total=initial.clone().sum_dim(1);
            initial-log_initial.exp()*total
        });
        let flows=sweep.flows.then(||{
            for edge in 0..CHAIN_FIELDS {sweep.flush_flows(edge);}
            let initial=initial.expect("initial posterior with flows");
            let initial=match &sweep.flow_weights {
                Some(weights)=>weights.values.clone().reshape([1,documents]).matmul(initial),
                None=>initial,
            };
            let transition=Tensor::<3>::stack::<4>(sweep.transition.iter_mut().map(|flow|flow.take()
                .unwrap_or_else(||Tensor::zeros([flow_rows,states,states],&device))).collect(),1);
            DocumentFlows{initial,transition}
        });
        Derivatives{
            leaves:std::array::from_fn(|field| {
                if flows_only { return Tensor::zeros([documents, 0, states], &device); }
                let program = std::mem::take(&mut sweep.slot_leaves[field]);
                let ordinary = plain[field].take();
                if program.iter().all(Option::is_none) && let Some(ordinary) = ordinary.as_ref() {
                    return ordinary.clone();
                }
                let fill = if sweep.log { f32::NEG_INFINITY } else { 0.0 };
                let program = Tensor::<2>::stack::<3>(program.into_iter().map(|part|
                    part.unwrap_or_else(|| Tensor::full([documents, states], fill, &device))).collect(), 1);
                match ordinary {
                    Some(ordinary) if sweep.log => log_add(ordinary, program),
                    Some(ordinary) => ordinary + program,
                    None => program,
                }
            }),
            values:sweep.values.map(|parts|parts.finish().map(|(entries,derivative)|ValueRows{entries,derivative})),
            complements:sweep.complements.map(|parts|parts.finish().map(|(entries,derivative)|ComplementDerivatives{entries,derivative})),
            endpoint_values:sweep.endpoint_values.map(|parts|parts.finish().map(|(entries,derivative)|EndpointDerivatives{entries,derivative})),
            endpoint_complements:sweep.endpoint_complements.map(|parts|parts.finish().map(|(entries,derivative)|EndpointComplementDerivatives{entries,derivative})),
            ordered_endpoints:std::mem::take(&mut sweep.ordered_endpoints),
            gates:sweep.gates.then(||gradients.finish(sweep.slot_gates, &inputs.gates)),initial_gates,empty,flows,
        }
    });
    Backward{derivatives,empty_beta:if flows_only {Vec::new()} else {empty_beta}}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{chain_circuit::FieldBank,plan::float,pointer::PointerEndpoint};

    fn check_gated_sweep(device: &Device) {
        let (documents, groups, width) = (3, 3, 4);
        let states = groups * width;
        let owners = [2, 0, 2, 1, 0];
        let rows = owners.len();
        let missing = f32::NEG_INFINITY;
        let mut weights = (0..states * states).map(|i| {
            if i % 9 == 0 { missing } else { -(((i * 13 + 4) % 23) as f32) * 0.21 }
        }).collect::<Vec<_>>();
        weights[states..2 * states].fill(missing);
        weights[2 * states..3 * states].fill(missing);
        weights[2 * states + 9] = -320.0;
        weights[3 * states + 9] = -480.0;
        let gates = vec![
            0.0, -0.5, -225.0, -3.2, 0.0, -0.9, missing, -0.3, 0.0,
            missing, missing, missing, missing, missing, missing, missing, missing, missing,
            missing, missing, -215.0, -3.0, missing, 0.0, -0.7, 0.0, missing,
        ];
        let x = (0..rows * states).map(|i| {
            if i % 5 == 0 || i / states == 2 { missing } else { -(((i * 7 + 4) % 23) as f32) * 0.4 }
        }).collect::<Vec<_>>();
        let mut b = (0..rows * states).map(|i| {
            if i % 7 == 0 { missing } else { -(((i * 13 + 3) % 19) as f32) * 0.23 }
        }).collect::<Vec<_>>();
        b[..states].fill(missing);
        b[9] = 0.0;
        let scales = [0.2, -0.5, 1.2, -0.4, 0.1];
        let left = float(x.clone(), [rows, states], device);
        let right = float(b.clone(), [rows, states], device);
        let transfer = Transfer::new(float(weights.clone(), [states, states], device), groups);
        let all_gates = float(gates.clone(), [documents, groups, groups], device);
        let norms = transfer.normaliser(all_gates.clone());
        let gated = transfer.gated(all_gates, norms.clone());
        let layout = Layout::new(&owners, documents, device);
        let row_norms = layout.rows_of(norms.clone());
        let row_gates = gated.log_gates(&layout);
        let scale = || float(scales.to_vec(), [rows], device);
        let forward = log_masses(gated.forward_message((left.clone(), scale()), &layout));
        let backward = log_masses(gated.backward_message((right.clone(), scale()), &layout));
        let source = gated.forward_input(left, &row_norms);
        let (moved, gradient) = gated.grouped.transposed_with_gate_gradient(
            right, row_gates.clone() + gated.block_max, source, row_gates, gated.log_row_group, row_norms,
        );

        fn log_sum(terms: impl Iterator<Item=f64> + Clone) -> f64 {
            let top = terms.clone().fold(f64::NEG_INFINITY, f64::max);
            if top == f64::NEG_INFINITY { return top; }
            top + terms.map(|term| (term-top).exp()).sum::<f64>().ln()
        }
        fn compare<const D: usize>(actual: Tensor<D>, expected: &[f64]) {
            let actual = actual.into_data().to_vec::<f32>().unwrap();
            assert_eq!(actual.len(), expected.len());
            for (index, (a, &e)) in actual.into_iter().zip(expected).enumerate() {
                if e == f64::NEG_INFINITY { assert_eq!(a, f32::NEG_INFINITY, "index {index}"); }
                else {
                    assert!((f64::from(a) - e).abs() < 3e-5 + 2e-6 * e.abs(), "index {index}: {a} versus {e}");
                }
            }
        }

        let edge = |doc: usize, from: usize, to: usize| {
            f64::from(weights[from * states + to])
                + f64::from(gates[(doc * groups + from / width) * groups + to / width])
        };
        let norm = |doc, from| log_sum((0..states).map(|to| edge(doc, from, to)));
        let expected_norms = (0..documents).flat_map(|doc|(0..states).map(move |from|norm(doc,from))).collect::<Vec<_>>();
        compare(norms, &expected_norms);
        let (mut expected_fwd, mut expected_bwd, mut expected_moved) = (Vec::new(),Vec::new(),Vec::new());
        let mut expected_gradient = vec![0.0; rows * groups * groups];
        for (row, &doc) in owners.iter().enumerate() {
            let at = |state| row * states + state;
            let source = |state| {
                let n = norm(doc,state);
                if n == f64::NEG_INFINITY { n } else { f64::from(x[at(state)]) - n }
            };
            for to in 0..states {
                let moved = log_sum((0..states).map(|from|source(from) + edge(doc,from,to)));
                expected_fwd.push(moved + f64::from(scales[row]));
            }
            for from in 0..states {
                let n = norm(doc,from);
                let moved = log_sum((0..states).map(|to|edge(doc,from,to) + f64::from(b[at(to)])));
                expected_moved.push(moved);
                expected_bwd.push(if n == f64::NEG_INFINITY { n } else { moved - n + f64::from(scales[row]) });
                if n == f64::NEG_INFINITY { continue; }
                for to_group in 0..groups {
                    let at_gate = (row * groups + from / width) * groups + to_group;
                    let range = to_group * width..(to_group + 1) * width;
                    let mass: f64 = range.clone().map(|to|
                        (source(from) + edge(doc,from,to) + f64::from(b[at(to)])).exp()).sum();
                    let prior = log_sum(range.map(|to|edge(doc,from,to))) - n;
                    expected_gradient[at_gate] += mass - (source(from) + moved + prior).exp();
                }
            }
        }
        compare(forward, &expected_fwd);
        compare(backward, &expected_bwd);
        compare(moved, &expected_moved);
        compare(gradient, &expected_gradient);
        assert!(expected_moved[2] < -500.0 && expected_moved[2].is_finite());
    }

    #[test]
    fn fused_gated_sweep_matches_dense_messages_and_gate_adjoints_cpu() {
        check_gated_sweep(&Device::ndarray());
        check_gated_sweep(&Device::cpu());
    }

    fn check_tree(device: &Device) {
        const D:usize=2;
        const Q:usize=3;
        const E:usize=CHAIN_FIELDS;
        const S:usize=4;
        const G:usize=2;
        let initial=[-0.5_f32,0.1,-0.3,0.7];
        let padding=[false,false,false,false,false,true];
        let weights:Vec<_>=(0..E*S*S).map(|i|((i*13+7)%29) as f32 * -0.09).collect();
        let gates:Vec<_>=(0..D*Q*E*G*G).map(|i|((i*17+3)%37) as f32 * -0.07).collect();
        let fields:[Vec<f32>;E]=std::array::from_fn(|field|(0..D*Q*S).map(|i|{
            if field==0 && i/S==1 {f32::NEG_INFINITY}
            else {((field*11+i*19)%23) as f32 * -0.04}
        }).collect());
        let empty:Vec<f32>=(0..D*Q*S).map(|i|-0.9-i as f32*0.05).collect();
        let intrinsic=Intrinsic::new(float(initial.to_vec(),[S],device));
        let transfer=Transfer::new_typed(float(weights.clone(),[E,S,S],device),G);
        let mut inputs=ChainInputs{
            leaves:std::array::from_fn(|field|float(fields[field].clone(),[D,Q,S],device)),
            event_totals:std::array::from_fn(|_|Tensor::zeros([D,Q,S],device)),
            empty:float(empty.clone(),[D,Q,S],device),
            slot_counts: vec![Q, Q - 1],
            padded:crate::plan::boolean(padding.to_vec(),[D,Q,1],device),
            gates:float(gates.clone(),[D,Q,E,G,G],device),
            initial_gates:Tensor::zeros([D,S],device),programs:vec![None;Q],boundary:None,
        };
        // Distinct programmed slots share the batch, each with a separate plain document.
        // Duplicate rows of one positive branch also exercise the gate scatter's sum.
        for (slot, document) in [(0, 0), (1, 1)] {
            let program = SlotProgram {
                sources: vec![document; 2], gates: vec![document; 2],
                segments: [[0].as_slice(), &[1, 2], &[3, 4]].map(|fields| Segment {
                    owners: vec![0, 1],
                    leaves: fields.iter().map(|&field| inputs.leaf(slot, field).narrow(0, document, 1).expand([2, S])).collect(),
                    specs: fields.iter().map(|_| vec![(slot, Leaf::Plain(document)); 2]).collect(),
                }),
                targets: vec![vec![(document, 0.25)], vec![(document, 0.75)]],
                log_row_weights: None,
                outputs: D, masks: Vec::new(), endpoint_masks: Vec::new(),
                plain_documents: vec![1 - document], ordered: Default::default(),
            };
            inputs.programs[slot] = Some(program);
        }
        assert_eq!(plain_cells(&inputs), vec![1, 2, Q]);

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Coordinate { Transition(usize), Leaf(usize, usize), Empty(usize), Initial(usize) }
        let dense=|document:usize,gate:&[f64],coordinate:Option<(Coordinate,f64)>|{
            let perturb = |at| coordinate.filter(|&(selected, _)| at == selected).map_or(1.0, |(_, delta)| delta.exp());
            let mut forward=initial.map(|value|f64::from(value).exp());
            let total=forward.iter().sum::<f64>();
            for (state, value) in forward.iter_mut().enumerate() {
                *value *= perturb(Coordinate::Initial(state)) / total;
            }
            for slot in 0..Q {
                let row=document*Q+slot;
                if padding[row]{continue;}
                let edge=|role:usize,from:usize,into:usize|{
                    let gate_at=|to|((row*E+role)*G+from/(S/G))*G+to/(S/G);
                    let weight_at=|to|(role*S+from)*S+to;
                    let raw=|to:usize|(f64::from(weights[weight_at(to)])+gate[gate_at(to)]).exp();
                    let normaliser=(0..S).map(raw).sum::<f64>();
                    // Eq. (9) holds the normalizer fixed when perturbing log W.
                    raw(into)*perturb(Coordinate::Transition(weight_at(into)))/normaliser
                };
                if slot>0 {
                    forward=std::array::from_fn(|root|(0..S).map(|from|forward[from]*edge(0,from,root)).sum());
                }
                for (root,value) in forward.iter_mut().enumerate(){
                    let leaf = |field: usize, state| {
                        let at = row * S + state;
                        f64::from(fields[field][at]).exp() * perturb(Coordinate::Leaf(field, at))
                    };
                    let role=|start:usize|(0..S).map(|a|
                        edge(start,root,a)*leaf(start,a)
                            *(0..S).map(|b|edge(start+1,a,b)*leaf(start+1,b)).sum::<f64>()
                    ).sum::<f64>();
                    let positive=leaf(0,root)*role(1)*role(3);
                    let at = row * S + root;
                    *value *= positive + f64::from(empty[at]).exp() * perturb(Coordinate::Empty(at));
                }
            }
            forward.iter().sum::<f64>().ln()
        };
        let mut gate:Vec<_>=gates.into_iter().map(f64::from).collect();
        let compare=|actual:f32,expected:f64|{
            assert!((f64::from(actual)-expected).abs()<4e-5+2e-6*expected.abs(),"{actual} versus {expected}");
        };
        let pass=likelihood_forward(&inputs,&intrinsic,&transfer,None);
        let values=pass.log_evidence.clone().into_data().to_vec::<f32>().unwrap();
        let unweighted=backward(&inputs,&intrinsic,&transfer,&pass,Some(Differentiate{posterior:false,flows:true})).derivatives.unwrap();
        let actual_gate=unweighted.gates.unwrap().into_data().to_vec::<f32>().unwrap();
        let actual_leaves = unweighted.leaves.map(|leaf| leaf.into_data().to_vec::<f32>().unwrap());
        let actual_empty = unweighted.empty.into_data().to_vec::<f32>().unwrap();
        let actual_initial_gate = unweighted.initial_gates.unwrap().into_data().to_vec::<f32>().unwrap();
        let flows=unweighted.flows.unwrap();
        assert_eq!(flows.transition.dims(),[D,E,S,S]);
        let actual_initial = flows.initial.into_data().to_vec::<f32>().unwrap();
        let actual_flow=flows.transition.into_data().to_vec::<f32>().unwrap();
        const DELTA:f64=0.0001;
        for (document,z) in values.into_iter().enumerate(){
            compare(z,dense(document,&gate,None));
            for i in document*Q*E*G*G..(document+1)*Q*E*G*G{
                let base=gate[i];
                gate[i]=base+DELTA;
                let high=dense(document,&gate,None);
                gate[i]=base-DELTA;
                let low=dense(document,&gate,None);
                gate[i]=base;
                compare(actual_gate[i],(high-low)/(2.0*DELTA));
                let slot=i/(E*G*G)%Q;
                let edge=i/(G*G)%E;
                if slot==0 && edge==0 || document==0 && slot==1 && edge>0 || padding[document*Q+slot]{
                    assert_eq!(actual_gate[i],0.0);
                }
            }
            let gradient = |at| (dense(document, &gate, Some((at, DELTA)))
                - dense(document, &gate, Some((at, -DELTA)))) / (2.0 * DELTA);
            for i in 0..E*S*S {
                compare(actual_flow[document*E*S*S+i], gradient(Coordinate::Transition(i)));
            }
            for index in document * Q * S .. (document + 1) * Q * S {
                compare(actual_empty[index], gradient(Coordinate::Empty(index)));
                if padding[index / S] { assert_eq!(actual_empty[index], 0.0); }
                for (field, values) in actual_leaves.iter().enumerate() {
                    compare(values[index], gradient(Coordinate::Leaf(field, index)));
                    if padding[index / S] { assert_eq!(values[index], 0.0); }
                }
            }
            let prior_total = initial.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
            for (state, &log_prior) in initial.iter().enumerate() {
                let expected = gradient(Coordinate::Initial(state));
                compare(actual_initial[document*S + state], expected);
                compare(actual_initial_gate[document*S + state], expected - f64::from(log_prior).exp() / prior_total);
            }
        }
        for weights in [[0.75_f64, -1.25], [0.0, 1.25], [-0.75, 0.0], [0.0, 0.0]] {
            let documents = float(weights.map(|value| value as f32).to_vec(), [D], device);
            let sweep = |signs| {
                backward_weighted(&inputs, &intrinsic, &transfer, &pass, true,
                    WeightedFlows { documents: &documents, flows_only: true, signs })
                    .derivatives.unwrap().flows.unwrap()
            };
            let reference = sweep(FlowSigns::Signed);
            let weighted = sweep(FlowSigns::from_host(&weights));
            for (fast, signed, unweighted) in [
                (weighted.initial.into_data(), reference.initial.into_data(), &actual_initial),
                (weighted.transition.into_data(), reference.transition.into_data(), &actual_flow),
            ] {
                let fast = fast.to_vec::<f32>().unwrap();
                let signed = signed.to_vec::<f32>().unwrap();
                let cells = fast.len();
                for (i, (actual, signed)) in fast.into_iter().zip(signed).enumerate() {
                    compare(actual, f64::from(signed));
                    compare(actual, weights[0] * f64::from(unweighted[i]) + weights[1] * f64::from(unweighted[cells + i]));
                }
            }
        }
        let mut impossible = inputs.clone();
        impossible.programs.fill(None);
        let unsupported = Tensor::full([1, 1, S], f32::NEG_INFINITY, device);
        impossible.leaves[0] = impossible.leaves[0].clone().slice_assign([0..1, 0..1, 0..S], unsupported.clone());
        impossible.empty = impossible.empty.clone().slice_assign([0..1, 0..1, 0..S], unsupported);
        let impossible_pass = likelihood_forward(&impossible, &intrinsic, &transfer, None);
        let log_z = impossible_pass.log_evidence.clone().into_data().to_vec::<f32>().unwrap();
        assert_eq!(log_z[0], f32::NEG_INFINITY);
        assert!(log_z[1].is_finite());
        let derivatives = backward(&impossible, &intrinsic, &transfer, &impossible_pass,
            Some(Differentiate { posterior: false, flows: true })).derivatives.unwrap();
        for field in derivatives.leaves.into_iter().chain([derivatives.empty]) {
            assert!(field.narrow(0, 0, 1).into_data().to_vec::<f32>().unwrap().iter().all(|&x| x == 0.0));
        }
        assert!(derivatives.gates.unwrap().narrow(0, 0, 1).into_data().to_vec::<f32>().unwrap().iter().all(|&x| x == 0.0));
        let impossible_flows = derivatives.flows.unwrap();
        assert!(impossible_flows.initial.narrow(0, 0, 1).into_data().to_vec::<f32>().unwrap().iter().all(|&x| x == 0.0));
        assert!(impossible_flows.transition.narrow(0, 0, 1).into_data().to_vec::<f32>().unwrap().iter().all(|&x| x == 0.0));
        inputs.programs.fill(None);
        inputs.leaves=std::array::from_fn(|field|if field==0 {
            float(empty.iter().map(|&log|(1.0-log.exp()).ln()).collect(),[D,Q,S],device)
        }else{Tensor::zeros([D,Q,S],device)});
        for z in forward(&inputs,&intrinsic,&transfer,false).log_evidence.into_data().to_vec::<f32>().unwrap(){
            compare(z,0.0);
        }
    }

    #[test]
    fn wave5a_tree_partition_gate_adjoints_and_five_edge_flows_match_dense_cpu(){
        check_tree(&Device::ndarray());
        check_tree(&Device::cpu());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn wave5a_tree_partition_gate_adjoints_and_five_edge_flows_match_dense_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        check_tree(&dre_core::gpu_device());
    }

    #[test]
    fn off_peak_log_gates_and_transition_weights_keep_finite_flows_cpu() {
        let device=Device::ndarray();
        let absent=f32::NEG_INFINITY;
        let intrinsic=Intrinsic::new(float(vec![0.0,absent,absent,absent],[4],&device));
        let transfer=Transfer::new(float(vec![
            0.0,-2.0,-250.0,-251.0,
            0.0,-3.0,-252.0,-253.0,
            absent,absent,-1.0,absent,
            absent,absent,absent,absent,
        ],[4,4],&device),2);
        let inputs=ChainInputs {
            leaves:std::array::from_fn(|field| match field {
                0=>float(vec![0.0,absent,absent,absent],[1,1,4],&device),
                1=>float(vec![absent,absent,0.0,absent],[1,1,4],&device),
                _=>Tensor::zeros([1,1,4],&device),
            }),
            event_totals:std::array::from_fn(|_|Tensor::zeros([1,1,4],&device)),
            empty:Tensor::full([1,1,4],absent,&device),
            slot_counts: vec![1],
            padded:crate::plan::boolean(vec![false],[1,1,1],&device),
            gates:float(vec![0.0,-180.0,absent,0.0],[1,1,1,2,2],&device),
            initial_gates:Tensor::zeros([1,4],&device),programs:vec![None],boundary:None,
        };
        let pass=forward(&inputs,&intrinsic,&transfer,true);
        let z=pass.log_evidence.clone().into_scalar::<f32>();
        let expected=-430.0-(1.0+(-2.0f32).exp()).ln();
        assert!((z-expected).abs()<2e-4,"{z} vs {expected}");
        let derivative=backward(&inputs,&intrinsic,&transfer,&pass,Some(Differentiate{posterior:false,flows:true}))
            .derivatives.unwrap();
        let gate=derivative.gates.unwrap().to_data().to_vec::<f32>().unwrap();
        for (actual,expected) in gate.into_iter().zip([-1.0,1.0,0.0,0.0]) {
            assert!((actual-expected).abs()<2e-4,"{actual} vs {expected}");
        }
        let flow=derivative.flows.unwrap().transition.to_data().to_vec::<f32>().unwrap();
        assert!(flow.iter().all(|&mass|mass.is_finite()&&mass>=0.0));
        assert!(flow[..16].iter().all(|&mass|mass==0.0));
        assert!((flow[16+2]-1.0).abs()<2e-4,"{}",flow[16+2]);
        assert!((flow[2*16+10]-1.0).abs()<2e-4,"{}",flow[2*16+10]);
        assert!((flow.iter().sum::<f32>()-4.0).abs()<2e-4);
    }

    #[test]
    fn wave4a_endpoint_leaf_normalisers_keep_impossible_states_at_negative_infinity_cpu() {
        for device in [Device::ndarray(), Device::cpu()] {
            let support = || float(vec![f32::NEG_INFINITY,0.0], [1,1,2], &device);
            let bank = FieldBank {
                empty: None, potential: Tensor::zeros([1,1,1],&device), soft: None,
                table: support(), normaliser: support(), empty_normaliser: None,
                byte_law: Some(crate::chain_circuit::ByteLaw::Dense(Tensor::zeros([1,1,1,1],&device))), byte_sum: None, byte_temperature: 1.0,
            };
            let point = PointerEndpoint { token: 0, byte_offset: 0 };
            let points = [point];
            for leaves in [complement_leaves(&bank,&[(0,0,&[])]),
                endpoint_set_leaves(&bank,&[(0,0,&points,false)]),
                endpoint_values(&bank,&[(0,0,point)]), singleton_alias_leaves(&bank,&[(0,0,point)])] {
                assert_eq!(leaves.into_data().to_vec::<f32>().unwrap(), [f32::NEG_INFINITY, 0.0]);
            }
        }
    }

    #[test]
    fn restricted_byte_draw_keeps_log_probability_below_linear_f32_range_cpu() {
        let device=Device::ndarray();
        let bank=FieldBank {
            empty:None, potential:Tensor::zeros([1,1,1],&device),soft:None,
            table:Tensor::zeros([1,1,1],&device),normaliser:Tensor::zeros([1,1,1],&device),empty_normaliser:None,
            byte_law:Some(crate::chain_circuit::ByteLaw::Dense(float(vec![0.0,-20.0,-5.0],[1,1,1,3],&device))),
            byte_sum:None,byte_temperature:0.1,
        };
        let point=|byte_offset|PointerEndpoint{token:0,byte_offset};
        let (token,bytes)=endpoint_event(&bank,0,0,&[point(0),point(1)],false);
        assert!(token.into_scalar::<f32>().abs()<1e-6);
        let bytes=bytes.to_data().to_vec::<f32>().unwrap();
        assert_eq!(bytes[0],0.0);
        assert!((bytes[1]+200.0).abs()<1e-4);
        assert_eq!(bytes[2],f32::NEG_INFINITY);
    }
}
