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
use crate::chain_log_product::{log_product, log_product_derivative, log_product_masses};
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
        let normaliser=layout.rows_of(self.log_normaliser.clone());
        let moved=self.grouped.product(y,self.log_gates(layout)+self.block_max.clone(),true);
        renormalise(self.backward_output(moved,&normaliser),scale)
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
    pub log_transition: Tensor<2>,
    pub log_initial: Tensor<1>,
}

impl Intrinsic {
    pub fn from_parameters(log_initial:Tensor<1>,log_transition:Tensor<2>)->Self { Self {log_initial,log_transition} }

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

/// Event rows of complement leaves: entry e = (document, slot, excluded values) reads log ψ/γ
/// (+ soft evidence) of its document and slot with the excluded values at −∞. The rows are
/// padded per document to `[D,P,V]` for one product with the document's π; also returns each
/// entry's row in the padded `[D·P]`.
pub(crate) fn complement_events(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])]) -> (Tensor<3>, Tensor<1, Int>) {
    let [documents, slots, classes] = bank.potential.dims();
    let device = bank.potential.device();
    let count = entries.len();
    let mut excluded = vec![false; count * classes];
    for (entry, &(_, _, values)) in entries.iter().enumerate() {
        for &value in values { excluded[entry * classes + value] = true; }
    }
    let at: Vec<i32> = entries.iter().map(|&(d, slot, _)| (d * slots + slot) as i32).collect();
    let mut event = bank.potential.clone();
    if let Some(soft) = &bank.soft { event = event + soft.clone(); }
    let rows = event.reshape([documents * slots, classes]).select(0, crate::plan::int(at, [count], &device))
        .mask_fill(crate::plan::boolean(excluded, [count, classes], &device), f32::NEG_INFINITY);
    let owners: Vec<usize> = entries.iter().map(|&(d, _, _)| d).collect();
    per_document(rows, &owners, documents, f32::NEG_INFINITY)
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

/// The derivatives of complement leaves with leaf derivatives `[E,S]`: per entry in its event
/// row (log ψ/γ + soft evidence of its document and slot) `[E,V]`, and in log π `[D,V,S]`; the
/// normaliser's is −`derivative` at each entry's slot.
pub(crate) fn complement_derivatives(bank: &crate::chain_circuit::FieldBank, entries: &[(usize, usize, &[usize])], derivative: Tensor<2>)
    -> (Tensor<2>, Tensor<3>) {
    let [documents, _, classes] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (events, flat) = complement_events(bank, entries);
    let width = events.dims()[1];
    let incoming = Tensor::<2>::zeros([documents * width, states], &device)
        .select_assign(0, flat.clone(), derivative, burn::tensor::IndexingUpdateOp::Add).reshape([documents, width, states]);
    let (event, table) = log_product_derivative(events, bank.table.clone(), incoming);
    (event.reshape([documents * width, classes]).select(0, flat), table)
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
    let bytes = bank.byte_log_probabilities.as_ref().expect("endpoint byte law");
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
    let log_bytes = bytes.clone().reshape([documents * slots, classes, byte_classes]).select(0, at.clone())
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
    if let Some(sum) = &bank.byte_sum { event = event - rows(sum); }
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
    let (mut singles, mut sets) = (Vec::new(), Vec::new());
    let (mut single_rows, mut set_rows) = (Vec::new(), Vec::new());
    for (row, &(doc, slot, points, except)) in entries.iter().enumerate() {
        if let ([point], false) = (points, except) {
            singles.push((doc, slot, *point));
            single_rows.push(row as i32);
        } else {
            sets.push((doc, slot, points, except));
            set_rows.push(row as i32);
        }
    }
    if singles.is_empty() { return endpoint_set_leaves(bank, entries); }
    let singleton = singleton_alias_leaves(bank, &singles);
    if sets.is_empty() { return singleton; }
    let at = |rows: Vec<i32>| {
        let count = rows.len();
        crate::plan::int(rows, [count], &device)
    };
    Tensor::<2>::zeros([entries.len(),states],&device)
        .select_assign(0,at(single_rows),singleton,burn::tensor::IndexingUpdateOp::Assign)
        .select_assign(0,at(set_rows),endpoint_set_leaves(bank,&sets),burn::tensor::IndexingUpdateOp::Assign)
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
pub(crate) fn endpoint_derivatives(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry], derivative: Tensor<2>)
    -> (Tensor<2>, Tensor<3>, Tensor<3>) {
    let [documents, _, classes] = bank.potential.dims();
    let (events, conditional, _) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let (incoming, _) = per_document(derivative, &owners, documents, 0.0);
    let depth = events.dims()[1];
    let (token, table) = log_product_derivative(events, bank.table.clone(), incoming);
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
    let bytes = bank.byte_log_probabilities.as_ref().expect("endpoint byte law");
    let byte_classes = bytes.dims()[3];
    assert!(entries.iter().all(|&(_, _, point)| point.token < classes && point.byte_offset < byte_classes),
        "endpoint outside byte support");
    let index = |values: Vec<i32>| crate::plan::int(values, [count], &device);
    let tokens = index(entries.iter().map(|&(d, q, p)| ((d * slots + q) * classes + p.token) as i32).collect());
    let mut score = bank.potential.clone().reshape([documents * slots * classes]).select(0, tokens.clone());
    if let Some(sum) = &bank.byte_sum {
        score = score - sum.clone().reshape([documents * slots * classes]).select(0, tokens.clone());
    }
    if let Some(soft) = &bank.soft {
        score = score + soft.clone().reshape([documents * slots * classes]).select(0, tokens);
    }
    let at = index(entries.iter().map(|&(d, q, p)| (((d * slots + q) * classes + p.token) * byte_classes + p.byte_offset) as i32).collect());
    score = score + bytes.clone().reshape([documents * slots * classes * byte_classes]).select(0, at)
        / f64::from(bank.byte_temperature);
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

/// A slot evaluated as rows. Row r starts from input message `sources[r]` with the
/// gates of document `gates[r]`, runs the relation, subject-pair and object-pair
/// segments with a transfer between them, and adds `weight · output` to each of its
/// `targets` (weights nonnegative). Plain evidence with tuple-set constraints: rows of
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
            segments: std::array::from_fn(|_| Segment {
                owners: owners.next().expect("three segments"),
                leaves: leaves.next().expect("three segments").into_iter().map(|sides| Tensor::cat(sides, 0)).collect(),
                specs: Vec::new(),
            }),
        }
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

    /// The same links read backwards, into the `inputs` rows they came from.
    fn transposed(&self, inputs: usize) -> Self {
        Self { from: self.to.clone(), to: self.from.clone(), weight: self.weight.clone(), count: self.count, outputs: inputs }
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

/// The messages one segment of a program saw on its way forward: its rows before the
/// transfer into it (the selected sources for the first), its entries after the first
/// and after the second leaf.
pub(crate) struct SegmentTape {
    pub(crate) before: (Tensor<2>, Tensor<1>),
    pub(crate) first: Option<(Tensor<2>, Tensor<1>)>,
    pub(crate) second: Option<(Tensor<2>, Tensor<1>)>,
}

pub(crate) type Message = (Tensor<2>, Tensor<1>);

fn message_row(message: &Message, row: usize) -> Message {
    (message.0.clone().narrow(0,row,1), message.1.clone().narrow(0,row,1))
}

fn repeat_message(message: Message, rows: usize) -> Message {
    let states = message.0.dims()[1];
    (message.0.expand([rows,states]), message.1.expand([rows]))
}

fn ordered_entries_after_gate(segment: usize, chunk: &OrderedLeafChunk<'_>, gated: &SlotTransfers,
    document: usize, start: Message) -> (Message, Message) {
    let count = chunk.points.len();
    let device = start.0.device();
    let entry_layout = Layout::new(&vec![document; count], gated.documents(), &device);
    let (a, s) = repeat_message(start, count);
    let first = weigh(a, s, chunk.leaves[0].clone());
    let (a, s) = gated.at(2 * segment).forward_message(first.clone(), &entry_layout);
    (first, weigh(a, s, chunk.leaves[1].clone()))
}

/// Recompute a selected row's current rectangles for FFBS from its pre-transfer tape.
pub(crate) fn ordered_entry_messages(segment: usize, chunk: &OrderedLeafChunk<'_>, gated: &SlotTransfers,
    document: usize, before: Message) -> (Message, Message) {
    let layout = Layout::new(&[document], gated.documents(), &before.0.device());
    let start = gated.at(2 * segment - 1).forward_message(before, &layout);
    ordered_entries_after_gate(segment, chunk, gated, document, start)
}

fn add_ordered_entries(total: &mut Message, owner: usize, values: Message) {
    let states = values.0.dims()[1];
    let device = values.0.device();
    let mass = log_sum_dim(log_masses(values), 0);
    let joined = add_messages(message_row(total, owner), renormalise(mass, Tensor::zeros([1], &device)));
    total.0 = total.0.clone().slice_assign([owner..owner+1, 0..states], joined.0);
    total.1 = total.1.clone().slice_assign([owner..owner+1], joined.1);
}

/// Every row's message after o₁ `[rows,S]` with its scale; with `tape` each segment's
/// messages are recorded for the backward sweep.
pub(crate) fn program_rows(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &SlotTransfers,
    mut tape: Option<&mut Vec<SegmentTape>>) -> (Tensor<2>, Tensor<1>) {
    let device = x.device();
    let states = x.dims()[1];
    let rows = program.sources.len();
    let documents = gated.documents();
    let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], &device);
    let sources = index(&program.sources);
    let (mut x_rows, mut scale_rows) = (x.select(0, sources.clone()), scale.select(0, sources));
    let row_layout = Layout::new(&program.gates, documents, &device);
    for (k, segment) in program.segments.iter().enumerate() {
        let before = (x_rows.clone(), scale_rows.clone());
        if k > 0 {
            (x_rows, scale_rows) = gated.at(2*k-1).forward_message((x_rows, scale_rows), &row_layout);
        }
        let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
        let links = Links::new(&links, rows, &device);
        let mut first = None;
        let mut second = None;
        let after_gate = (x_rows, scale_rows);
        let mut sum = if segment.owners.is_empty() { nothing(rows, states, &device) } else {
            let entries = index(&segment.owners);
            let (mut y, mut s) = weigh(after_gate.0.clone().select(0, entries.clone()), after_gate.1.clone().select(0, entries),
                segment.leaves[0].clone());
            if tape.is_some() { first = Some((y.clone(), s.clone())); }
            if let Some(leaf) = segment.leaves.get(1) {
                let owners: Vec<usize> = segment.owners.iter().map(|&row| program.gates[row]).collect();
                (y, s) = gated.at(2*k).forward_message((y, s), &Layout::new(&owners, documents, &device));
                (y, s) = weigh(y, s, leaf.clone());
                if tape.is_some() { second = Some((y.clone(), s.clone())); }
            }
            combine(y, s, &links)
        };
        program.visit_ordered_chunks(k,None,gated,|chunk| {
            let owner = chunk.owner;
            let (_, after) = ordered_entries_after_gate(k,&chunk,gated,program.gates[owner],message_row(&after_gate,owner));
            add_ordered_entries(&mut sum,owner,after);
            true
        });
        if let Some(tape) = tape.as_mut() { tape.push(SegmentTape { before, first, second }); }
        (x_rows, scale_rows) = sum;
    }
    (x_rows, scale_rows)
}

/// The links from a program's rows to its outputs.
fn target_links(program: &SlotProgram, device: &Device) -> Links {
    let links: Vec<(usize, usize, f32)> = program.targets.iter().enumerate()
        .flat_map(|(row, targets)| targets.iter().map(move |&(target, weight)| (row, target, weight))).collect();
    Links::new(&links, program.outputs, device)
}

/// One slot of a program: input messages at R to the outputs after o₁.
fn slot_program(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &SlotTransfers) -> (Tensor<2>, Tensor<1>) {
    if program.sources.is_empty() { return nothing(program.outputs, x.dims()[1], &x.device()); }
    let device = x.device();
    let (y, s) = program_rows(program, x, scale, gated, None);
    combine(y, s, &target_links(program, &device))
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

/// Scaled forward messages, retained with `keep`. Per slot i: `entry[i]` the message
/// before the transfer into slot i (slot 0: the normalized start law),
/// `alpha[i][f]` the message before field f's leaf for a plain slot; for a program slot
/// whose rows are its documents, `alpha[i][k]` the message before segment k (before R's
/// leaf, after R's leaf, after the subject pair), empty for other program slots; `out[i]`
/// the message after slot i's last leaf. Likelihood passes keep only `entry` and
/// `log_normalisers`, and rebuild the plain slot's field messages during backward.
#[derive(Debug, Clone)]
pub(crate) struct Forward {
    pub log_evidence: Tensor<1>,
    pub log_normalisers:Tensor<2>,
    pub entry: Vec<(Tensor<2>, Tensor<1>)>,
    pub alpha: Vec<Vec<(Tensor<2>, Tensor<1>)>>,
    pub out: Vec<(Tensor<2>, Tensor<1>)>,
    pub relation_entry:Vec<(Tensor<2>,Tensor<1>)>,
    pub positive:Vec<(Tensor<2>,Tensor<1>)>,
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

/// Advance the plain documents through the five fields, optionally retaining each field's input.
fn plain_slot_forward(gated: &SlotTransfers, layout: &Layout, entry: (Tensor<2>, Tensor<1>),
    leaf: impl Fn(usize) -> Tensor<2>, keep: bool) -> ((Tensor<2>, Tensor<1>), Vec<(Tensor<2>, Tensor<1>)>) {
    let (mut x, mut scale) = layout.messages_of(entry);
    let mut positions = Vec::new();
    for field in 0..CHAIN_FIELDS {
        if keep { positions.push((x.clone(), scale.clone())); }
        (x, scale) = weigh(x, scale, layout.rows_of(leaf(field)));
        if field+1<CHAIN_FIELDS { (x, scale) = gated.at(field+1).forward_message((x, scale), layout); }
    }
    ((x, scale), positions)
}

/// The positive branch of one slot. Only documents with joint evidence enter
/// the program. Other documents use the ordinary five-field chain.
pub(crate) fn positive_slot(program: Option<&SlotProgram>, entry: (Tensor<2>, Tensor<1>), gated: &SlotTransfers,
    leaf: impl Fn(usize) -> Tensor<2>, keep: bool) -> ((Tensor<2>, Tensor<1>), Vec<(Tensor<2>, Tensor<1>)>) {
    let layout = plain_layout(program, gated.documents(), &entry.0.device());
    let programmed = program.map(|program| slot_program(program, entry.0.clone(), entry.1.clone(), gated));
    let Some(layout) = layout else { return (programmed.expect("program documents"), Vec::new()); };
    let ((x, scale), positions) = plain_slot_forward(gated, &layout, entry, leaf, keep);
    let result = match programmed {
        Some((y, s)) => (layout.write_documents(y, x), layout.write_documents(s, scale)),
        None => (x, scale),
    };
    (result, positions)
}

/// The circuit's partition function per document under `inputs`; with `keep`
/// every slot's messages are retained for backward sweeps and draws.
pub(crate) fn forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    forward_inner(inputs, intrinsic, transfer, keep, keep, None)
}

/// Keep the boundaries and the plain field messages used by likelihood backward.
/// Sampling additionally needs the outgoing and positive-branch messages.
pub(crate) fn likelihood_forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer,
    normalisers: Option<Tensor<2>>) -> Forward {
    forward_inner(inputs, intrinsic, transfer, true, false, normalisers)
}

fn forward_inner(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool, keep_outputs: bool,
    normalisers: Option<Tensor<2>>) -> Forward {
    let (documents, slots) = inputs.dims();
    let device=inputs.gates.device();
    if slots==0 {return Forward {log_evidence:Tensor::zeros([documents],&device),
        log_normalisers:Tensor::zeros([0,transfer.states],&device),entry:Vec::new(),alpha:Vec::new(),
        out:Vec::new(),relation_entry:Vec::new(),positive:Vec::new()};}
    let log_normalisers=normalisers.unwrap_or_else(||transfer.slot_normalisers(inputs.gates.clone()));
    let gated=slot_transfers(inputs,transfer,log_normalisers.clone());
    let (mut x, mut scale) = match &inputs.boundary {
        Some(boundary) => boundary.start.clone(),
        None => renormalise(intrinsic.initial(inputs.initial_gates.clone()), Tensor::zeros([documents],&device)),
    };
    let (mut relation_entry,mut positive)=(Vec::new(),Vec::new());
    let (mut entry, mut alpha, mut out) = (Vec::new(), Vec::new(), Vec::new());
    let layout = Layout::own(documents);
    for slot in 0..slots {
        let _column = column_guard(inputs, slot);
        let gated = gated(slot);
        let original=(x.clone(),scale.clone());
        if keep { entry.push(original.clone()); }
        if slot > 0 { (x, scale) = gated.at(0).forward_message((x, scale), &layout); }
        let at_relation=(x.clone(),scale.clone());
        if keep { relation_entry.push(at_relation.clone()); }
        let ((positive_x, positive_scale), positions) = positive_slot(inputs.programs[slot].as_ref(), (x, scale),
            &gated, |field| inputs.leaf(slot, field), keep);
        (x, scale) = (positive_x, positive_scale);
        if keep { alpha.push(positions); }
        if keep_outputs { positive.push((x.clone(),scale.clone())); }
        (x,scale)=add_messages((x,scale),weigh(at_relation.0,at_relation.1,inputs.empty(slot)));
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
    Forward {log_evidence,log_normalisers,entry,alpha,out,relation_entry,positive}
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
    /// `[D,5,S,S]` adjoint of the role log weights with gated row normalization.
    /// A weighted sweep reduces the document axis to `[1,5,S,S]`.
    pub log_transition: Option<Tensor<4>>,
    pub initial_gates: Option<Tensor<2>>,
    pub empty:Tensor<3>,
    /// Per document, the derivatives in log ω with every local normaliser held:
    /// the Eq. (9) flows.
    pub flows: Option<DocumentFlows>,
}

/// Eq.(9) flows per document: log ρ `[D,S]` and log W `[D,S,S]`.
/// For a weighted sweep, both have one row for the sum over documents.
pub(crate) struct DocumentFlows {
    pub initial: Tensor<2>,
    pub transition: Tensor<3>,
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

    fn visit_alias_tiles(&self, device: &Device, mut visit: impl FnMut(Tensor<1,Int>, Tensor<1>)) {
        let [_,slots,tokens,bytes] = self.shape;
        for (document, rows) in self.aliases.iter().enumerate() {
            let Some(rows) = rows else { continue; };
            let legal = &rows.geometry.aliases;
            let mass = rows.mass.as_ref().expect("ordered alias masses");
            // A million indices or values takes 4 MiB, capped only for temporary workspace.
            let tile = ((1 << 20) / legal.len()).max(1);
            for start in (0..slots).step_by(tile) {
                let end = (start + tile).min(slots);
                let selected = (start..end).flat_map(|slot| {
                    let base = (document * slots + slot) * tokens * bytes;
                    legal.iter().map(move |point| i32::try_from(base + point.token * bytes + point.byte_offset)
                        .expect("ordered endpoint alias index fits i32"))
                }).collect::<Vec<_>>();
                let count = selected.len();
                let at = crate::plan::int(selected,[count],device);
                let values = mass.clone().narrow(0,start*legal.len(),count);
                visit(at, values);
            }
        }
    }

    /// Merge compact log masses into the existing posterior result. The tiled indices
    /// need no separate padded alias plane.
    pub(crate) fn merge_aliases(&self, alias: Tensor<4>) -> Tensor<4> {
        assert_eq!(alias.dims(),self.shape);
        let device = alias.device();
        let mut output = Some(alias.reshape([self.shape.iter().product::<usize>()]));
        self.visit_alias_tiles(&device,|at,values| {
            let old = output.take().expect("alias result");
            let values = log_add(old.clone().select(0,at.clone()),values);
            output = Some(old.select_assign(0,at,values,IndexingUpdateOp::Assign));
        });
        output.expect("alias result").reshape(self.shape)
    }

    /// Token gradient, merged scaled byte gradient, positive table contribution, and
    /// negative normaliser contribution. Scatter into the byte result once, so the
    /// unscaled alias masses can stay compact.
    pub(crate) fn into_gradients(mut self, existing_bytes: Option<Tensor<4>>, temperature: f32, device: &Device)
        -> (Tensor<3>,Tensor<4>,Tensor<3>,Tensor<3>) {
        let [documents,slots,tokens,bytes] = self.shape;
        let tokens_len=documents*slots*tokens;
        let mut token_gradient=Some(Tensor::<1>::zeros([tokens_len],device));
        let mut bytes_gradient=Some(existing_bytes.unwrap_or_else(|| Tensor::zeros(self.shape,device))
            .reshape([tokens_len*bytes]));
        self.visit_alias_tiles(device,|at,values| {
            let token_at=at.clone().div_scalar(bytes as i64);
            let old=token_gradient.take().expect("token gradient");
            token_gradient=Some(old.select_assign(0,token_at,values.clone(),IndexingUpdateOp::Add));
            let old=bytes_gradient.take().expect("byte gradient");
            bytes_gradient=Some(old.select_assign(0,at,values/f64::from(temperature),IndexingUpdateOp::Add));
        });
        let table = self.table.take().expect("ordered endpoint table gradient");
        let states = table.dims()[1];
        let normaliser = self.normaliser.take().expect("ordered endpoint normaliser gradient");
        (token_gradient.expect("token gradient").reshape([documents,slots,tokens]),
            bytes_gradient.expect("byte gradient").reshape(self.shape),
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
    pub shared_inbound: bool,
    pub flows_only: bool,
}

/// The backward sweep's products: the adjoint entering each slot's EMPTY branch, and the
/// derivatives when asked.
pub(crate) struct Backward {
    pub derivatives: Option<Derivatives>,
    pub empty_beta:Vec<(Tensor<2>,Tensor<1>)>,
}

/// Buffered row factors for the gated pair counts of one W, plus its
/// normalization adjoint when that W is tracked.
#[derive(Default)]
struct FlowFactors {
    forward: Vec<Tensor<4>>,
    backward: Vec<Tensor<3>>,
    gates: Vec<Tensor<4>>,
    prior_forward: Vec<Tensor<4>>,
    rows: usize,
}

/// The document VJP can have either sign. Keep its absolute weight with the
/// log factors and subtract the two nonnegative contractions after summing.
struct FlowWeights {
    values: Tensor<1>,
    log_in_sign: [Tensor<4>; 2],
}

impl FlowWeights {
    fn new(values: Tensor<1>) -> Self {
        let [documents] = values.dims();
        let log = values.clone().abs().log();
        let in_sign = |excluded| log.clone().mask_fill(excluded, f32::NEG_INFINITY).reshape([documents,1,1,1]);
        Self { log_in_sign: [in_sign(values.clone().lower_equal_elem(0.0)),
            in_sign(values.clone().greater_equal_elem(0.0))], values }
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
    /// Current slot's plain leaf derivatives per field `[D,S]`.
    leaves: [Option<Tensor<2>>; 5],
    /// Per slot (pushed last to first).
    slot_leaves: [Vec<Tensor<2>>; 5],
    slot_gates: Vec<Tensor<4>>,
    values: [Option<ValueRows>; 5],
    complements: [Option<ComplementDerivatives>; 5],
    endpoint_values: [Option<EndpointDerivatives>; 5],
    endpoint_complements: [Option<EndpointComplementDerivatives>; 5],
    ordered_endpoints: [Option<OrderedEndpointDerivatives>; 5],
    empty:Vec<Tensor<2>>,
    transition: Option<Tensor<3>>,
    log_transition: [Option<Tensor<3>>; CHAIN_FIELDS],
    first_role_gradient: usize,
    flow_weights: Option<FlowWeights>,
    flow_factors: [FlowFactors; CHAIN_FIELDS],
}

impl Sweep<'_> {
    fn tracks_role(&self, edge: usize) -> bool { edge >= self.first_role_gradient }

    /// Contract factors `[D,G,width,K] × [D,G,K,H]` with an optional signed
    /// document weight. Weighted products make the document index part of K,
    /// so the resulting pair mass is never materialized once per document.
    fn contract_flows(&self, left: Tensor<4>, right: Tensor<4>, log_weight: Tensor<4>) -> Tensor<3> {
        let [documents,groups,width,depth] = left.dims();
        let columns = right.dims()[3];
        let [_,_,out_groups,out_width] = log_weight.dims();
        let states = groups * width;
        let destinations = out_groups * out_width;
        let linear = |product: Tensor<3>, rows| (product.reshape([rows,groups,width,out_groups,columns/out_groups])
            + log_weight.clone().unsqueeze_dim::<5>(0)).exp().reshape([rows,states,destinations]);
        if let Some(weights) = &self.flow_weights {
            let right = right.swap_dims(0,1).reshape([groups,documents*depth,columns]);
            let signed = |sign: Tensor<4>| {
                let left = (left.clone() + sign).permute([1,2,0,3]).reshape([groups,width,documents*depth]);
                linear(log_product(left,right.clone()),1)
            };
            return signed(weights.log_in_sign[0].clone()) - signed(weights.log_in_sign[1].clone());
        }
        linear(log_product(left.reshape([documents*groups,width,depth]),
            right.reshape([documents*groups,depth,columns])), documents)
    }

    /// Contract the buffered factors for one W. The direct terms also feed
    /// the aggregate Eq.(9) counts. A tracked W has an additional prior term.
    fn flush_flows(&mut self, edge: usize) {
        let factors=std::mem::take(&mut self.flow_factors[edge]);
        if factors.rows==0 { return; }
        let (documents, states) = (self.documents, self.transfer.states);
        fn join<const N: usize>(mut parts: Vec<Tensor<N>>, axis: usize) -> Tensor<N> {
            if parts.len()==1 {parts.pop().unwrap()} else {Tensor::cat(parts,axis)}
        }
        let (groups,width)=(self.transfer.groups,self.transfer.width);
        let rows=factors.rows;
        let weights=self.transfer.weights[edge].scaled_log_weights.clone().reshape([groups,width,groups,width]);
        let gates=join(factors.gates,1).swap_dims(1,2);
        let beta=join(factors.backward,1).reshape([documents,1,rows,groups,width]);
        let right=(beta+gates.clone().reshape([documents,groups,rows,groups,1])).reshape([documents,groups,rows,states]);
        let direct=self.contract_flows(join(factors.forward,3),right,weights.clone());
        if self.flows {
            self.transition=Some(match self.transition.take() { Some(sum)=>sum+direct.clone(),None=>direct.clone() });
        }
        if self.tracks_role(edge) {
            let prior=self.contract_flows(join(factors.prior_forward,3),gates,weights);
            let gradient=direct-prior;
            self.log_transition[edge]=Some(match self.log_transition[edge].take() {
                Some(sum)=>sum+gradient,None=>gradient,
            });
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

    fn add_leaf(&mut self, field: usize, value: Tensor<2>) {
        self.leaves[field] = Some(match self.leaves[field].take() {
            Some(sum) if self.log => log_add(sum, value),
            Some(sum) => sum + value,
            None => value,
        });
    }

    fn ordered_endpoint(&mut self, field: usize, chunk: &OrderedLeafChunk<'_>, side: usize, derivative: Tensor<2>) {
        let bank = chunk.bank(side);
        let shape = bank.byte_log_probabilities.as_ref().expect("ordered endpoint byte law").dims();
        let (states,log,device) = (self.transfer.states,self.log,derivative.device());
        self.ordered_endpoints[field].get_or_insert_with(|| OrderedEndpointDerivatives::new(shape,states,log,&device))
            .add_chunk(chunk,side,derivative,log);
    }

    /// Whether a transfer's adjoint records anything beyond the message (`transfer`); otherwise
    /// the plain adjoint gives the same message.
    fn records_transfers(&self) -> bool { self.gates || self.flows || self.first_role_gradient < CHAIN_FIELDS }

    fn records_leaves(&self) -> bool { self.gates || self.log }

    /// Each edge contributes posterior pair masses. A log gate receives its
    /// block's mass minus the mass leaving each source state times that state's
    /// prior share of the block. The Eq. (9) flows keep the normalizer fixed.
    fn transfer(&mut self, edge: usize, gated: &Gated, layout: &Layout, owners: Option<&Tensor<1, Int>>, x: &(Tensor<2>, Tensor<1>),
        b: Tensor<2>, s: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
        let [rows,states]=b.dims();
        if rows==0 {return (b,s);}
        let (documents,groups,width)=(self.documents,self.transfer.groups,self.transfer.width);
        let normaliser=layout.rows_of(gated.log_normaliser.clone());
        let a=gated.forward_input(x.0.clone()+self.weight(x.1.clone(),s.clone(),owners),&normaliser);
        let log_gates=gated.log_gates(layout);
        let shifted=log_gates.clone()+gated.block_max.clone();
        let moved=if self.gates {
            let (moved,gradient)=gated.grouped.transposed_with_gate_gradient(b.clone(),shifted.clone(),a.clone(),
                log_gates,gated.log_row_group.clone(),normaliser.clone());
            let gradient=layout.pad(gradient.reshape([rows,groups*groups]),0.0)
                .sum_dim(1).reshape([documents,groups,groups]);
            let bank=if self.gate_edges==1 {0} else {edge};
            self.gate_gradient[bank]=Some(match self.gate_gradient[bank].take() {Some(sum)=>sum+gradient,None=>gradient});
            moved
        } else {
            gated.grouped.product(b.clone(),shifted.clone(),true)
        };
        let train_role=self.tracks_role(edge);
        if self.flows || train_role {
            // Sum over buffered rows in log space. Folding each block's log W
            // maximum into the right factor leaves only centered log W to add
            // after the product. Exponentiate only the resulting pair masses.
            let padded=layout.padded;
            let pack_forward=|values| layout.pad(values,f32::NEG_INFINITY).reshape([documents,padded,groups,width]).permute([0,2,3,1]);
            // Only the edge being flushed expands the right factor to
            // [D,G,K,S]. Other edges hold its separate beta and gate factors.
            let max_k=(4_194_304/(documents*groups*states).max(1)).clamp(1,64);
            let bank=self.transfer.weight_edge(edge);
            let forward = pack_forward(a.clone());
            let backward = layout.pad(b,f32::NEG_INFINITY);
            let gates = layout.pad(shifted.reshape([rows,groups*groups]),f32::NEG_INFINITY)
                .reshape([documents,padded,groups,groups]);
            let prior = train_role.then(|| {
                // a + moved is the posterior source-state occupancy in log
                // space. The second normalization supplies K in its adjoint.
                pack_forward(gated.forward_input(a+moved.clone(),&normaliser))
            });
            // A single large program may supply several buffers' worth of rows.
            for start in (0..padded).step_by(max_k) {
                let count = (padded-start).min(max_k);
                let pending = self.flow_factors[bank].rows;
                if pending>0 && pending+count>max_k { self.flush_flows(bank); }
                let factors = &mut self.flow_factors[bank];
                factors.forward.push(forward.clone().narrow(3,start,count));
                factors.backward.push(backward.clone().narrow(1,start,count));
                factors.gates.push(gates.clone().narrow(1,start,count));
                if let Some(prior) = &prior { factors.prior_forward.push(prior.clone().narrow(3,start,count)); }
                factors.rows += count;
                if factors.rows>=max_k { self.flush_flows(bank); }
            }
        }
        renormalise(gated.backward_output(moved,&normaliser),s)
    }

    /// Close the current slot: its gate derivative and its leaf derivatives.
    fn close(&mut self, states: usize, device: &Device) {
        let documents = self.documents;
        let groups = self.transfer.groups;
        if self.gates {
            let banks=self.gate_gradient[..self.gate_edges].iter_mut().map(|gradient| gradient.take()
                .unwrap_or_else(||Tensor::zeros([documents,groups,groups],device))).collect();
            self.slot_gates.push(Tensor::<3>::stack::<4>(banks,1));
        }
        if self.records_leaves() {
            for field in 0..5 {
                let none = if self.log { f32::NEG_INFINITY } else { 0.0 };
                let leaf = self.leaves[field].take().unwrap_or_else(|| Tensor::full([documents, states], none, device));
                self.slot_leaves[field].push(leaf);
            }
        }
    }
}

/// Adjoint of the ordinary five-field chain on the documents outside the program.
fn plain_slot_adjoint(mut sweep: Option<&mut Sweep>, inputs: &ChainInputs, slot: usize, layout: &Layout,
    gated: &SlotTransfers, alpha: &[(Tensor<2>, Tensor<1>)], output: (Tensor<2>, Tensor<1>)) -> (Tensor<2>, Tensor<1>) {
    let (mut b, mut s) = layout.messages_of(output);
    let documents = layout.document_indices();
    let leaf = |field| layout.rows_of(inputs.leaf(slot, field));
    for field in (0..CHAIN_FIELDS).rev() {
        let current = leaf(field);
        if let Some(sweep) = sweep.as_deref_mut().filter(|sweep| sweep.records_leaves()) {
            let after = weigh(alpha[field].0.clone(), alpha[field].1.clone(), current.clone());
            let mut derivative = sweep.posterior(&after, &b, &s, documents);
            if documents.is_some() {
                let fill = if sweep.log { f32::NEG_INFINITY } else { 0.0 };
                let full = Tensor::full([layout.documents, b.dims()[1]], fill, &b.device());
                derivative = layout.write_documents(full, derivative);
            }
            sweep.add_leaf(field, derivative);
        }
        (b, s) = weigh(b, s, current);
        if field > 0 {
            (b, s) = match sweep.as_deref_mut() {
                Some(sweep) if sweep.records_transfers() => {
                    let before = weigh(alpha[field-1].0.clone(), alpha[field-1].1.clone(), leaf(field-1));
                    sweep.transfer(field, gated.at(field), layout, documents, &before, b, s)
                }
                _ => gated.at(field).backward_message((b, s), layout),
            };
        }
    }
    (b, s)
}

/// Adjoint through one program slot from its outputs back to its input messages. With `sweep`
/// the slot's forward messages are recomputed from `input` and its derivatives formed.
#[allow(clippy::too_many_arguments)]
fn program_adjoint(mut sweep: Option<&mut Sweep>, slot: usize, program: &SlotProgram, input: &(Tensor<2>, Tensor<1>), gated: &SlotTransfers,
    b: Tensor<2>, s: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
    let device = b.device();
    let states = b.dims()[1];
    let documents = gated.documents();
    if program.sources.is_empty() { return nothing(documents, states, &device); }
    let rows = program.sources.len();
    let tape = sweep.is_some().then(|| {
        let mut tape = Vec::new();
        program_rows(program, input.0.clone(), input.1.clone(), gated, Some(&mut tape));
        tape
    });
    let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], &device);
    let row_owners = index(&program.gates);
    let row_layout = Layout::new(&program.gates, documents, &device);
    let (mut b, mut s) = combine(b, s, &target_links(program, &device).transposed(rows));
    for k in (0..3).rev() {
        let segment = &program.segments[k];
        let segment_tape = tape.as_ref().map(|tape| &tape[k]);
        let row_output = (b.clone(),s.clone());
        if segment.owners.is_empty() {
            (b, s) = nothing(rows, states, &device);
        } else {
            let owners = index(&segment.owners);
            let entry_documents: Vec<usize> = segment.owners.iter().map(|&row| program.gates[row]).collect();
            let entry_owners = index(&entry_documents);
            let entry_layout = Layout::new(&entry_documents, documents, &device);
            let (mut e, mut es) = (b.clone().select(0, owners.clone()), s.clone().select(0, owners));
            let fields = [[0, 0], [1, 2], [3, 4]][k];
            if let Some(leaf) = segment.leaves.get(1) {
                if let (Some(sweep), Some(after)) = (sweep.as_deref_mut().filter(|sweep| sweep.records_leaves()), segment_tape.and_then(|tape| tape.second.as_ref())) {
                    let derivative = sweep.posterior(after, &e, &es, Some(&entry_owners));
                    sweep.entries(slot, fields[1], &segment.specs[1], &program.masks, &program.endpoint_masks, derivative, &device);
                }
                (e, es) = weigh(e, es, leaf.clone());
                let edge=fields[1];
                (e, es) = match (sweep.as_deref_mut(), segment_tape) {
                    (Some(sweep), Some(tape)) if sweep.records_transfers() => {
                        let first = tape.first.as_ref().expect("entries of a segment with leaves");
                        sweep.transfer(edge,gated.at(edge), &entry_layout, Some(&entry_owners), first, e, es)
                    }
                    _ => gated.at(edge).backward_message((e, es), &entry_layout),
                };
            }
            if let (Some(sweep), Some(tape)) = (sweep.as_deref_mut().filter(|sweep| sweep.records_leaves()), segment_tape) {
                let first = tape.first.as_ref().expect("entries of a segment with leaves");
                let derivative = sweep.posterior(first, &e, &es, Some(&entry_owners));
                sweep.entries(slot, fields[0], &segment.specs[0], &program.masks, &program.endpoint_masks, derivative, &device);
            }
            (e, es) = weigh(e, es, segment.leaves[0].clone());
            let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
            (b, s) = combine(e, es, &Links::new(&links, rows, &device));
        }
        if k > 0 {
            if !program.ordered[k-1].is_empty() {
                let edge = 2*k;
                let after_gate = segment_tape.map(|tape| gated.at(edge-1)
                    .forward_message(tape.before.clone(),&row_layout));
                let mut sum = (b,s);
                program.visit_ordered_chunks(k,None,gated,|chunk| {
                    let owner = chunk.owner;
                    let count = chunk.points.len();
                    let document = program.gates[owner];
                    let documents_of_entries = vec![document; count];
                    let layout = Layout::new(&documents_of_entries,documents,&device);
                    let entry_owners = index(&documents_of_entries);
                    let forward = after_gate.as_ref().map(|input|
                        ordered_entries_after_gate(k,&chunk,gated,document,message_row(input,owner)));
                    let (mut e,mut es) = repeat_message(message_row(&row_output,owner),count);
                    if let (Some(sweep),Some((_,second))) = (sweep.as_deref_mut().filter(|sweep| sweep.records_leaves()),&forward) {
                        let derivative = sweep.posterior(second,&e,&es,Some(&entry_owners));
                        sweep.ordered_endpoint(edge,&chunk,1,derivative);
                    }
                    (e,es) = weigh(e,es,chunk.leaves[1].clone());
                    (e,es) = match (sweep.as_deref_mut(),&forward) {
                        (Some(sweep),Some((first,_))) if sweep.records_transfers() =>
                            sweep.transfer(edge,gated.at(edge),&layout,Some(&entry_owners),first,e,es),
                        _ => gated.at(edge).backward_message((e,es),&layout),
                    };
                    if let (Some(sweep),Some((first,_))) = (sweep.as_deref_mut().filter(|sweep| sweep.records_leaves()),&forward) {
                        let derivative = sweep.posterior(first,&e,&es,Some(&entry_owners));
                        sweep.ordered_endpoint(edge-1,&chunk,0,derivative);
                    }
                    (e,es) = weigh(e,es,chunk.leaves[0].clone());
                    add_ordered_entries(&mut sum,owner,(e,es));
                    true
                });
                (b,s) = sum;
            }
            let edge=2*k-1;
            (b, s) = match (sweep.as_deref_mut(), segment_tape) {
                (Some(sweep), Some(tape)) if sweep.records_transfers() => sweep.transfer(edge,gated.at(edge), &row_layout, Some(&row_owners), &tape.before, b, s),
                _ => gated.at(edge).backward_message((b, s), &row_layout),
            };
        }
    }
    let links: Vec<(usize, usize, f32)> = program.sources.iter().enumerate().map(|(row, &source)| (row, source, 1.0)).collect();
    combine(b, s, &Links::new(&links, documents, &device))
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
            self.add_leaf(field, leaf);
        }
        if !complements.is_empty() {
            let rows = derivative.clone().select(0, index(&complement_rows));
            self.complements[field] = Some(match self.complements[field].take() {
                Some(ComplementDerivatives { mut entries, derivative }) => {
                    entries.extend(complements);
                    ComplementDerivatives { entries, derivative: Tensor::cat(vec![derivative, rows], 0) }
                }
                None => ComplementDerivatives { entries: complements, derivative: rows },
            });
        }
        if !endpoints.is_empty() {
            let mass = derivative.clone().select(0, index(&endpoint_rows));
            self.endpoint_values[field] = Some(match self.endpoint_values[field].take() {
                Some(EndpointDerivatives { mut entries, derivative }) => {
                    entries.extend(endpoints);
                    EndpointDerivatives { entries, derivative: Tensor::cat(vec![derivative, mass], 0) }
                }
                None => EndpointDerivatives { entries: endpoints, derivative: mass },
            });
        }
        if !endpoint_sets.is_empty() {
            let mass=derivative.clone().select(0,index(&endpoint_set_rows));
            self.endpoint_complements[field]=Some(match self.endpoint_complements[field].take() {
                Some(EndpointComplementDerivatives {mut entries,derivative})=>{entries.extend(endpoint_sets);EndpointComplementDerivatives {entries,derivative:Tensor::cat(vec![derivative,mass],0)}},
                None=>EndpointComplementDerivatives {entries:endpoint_sets,derivative:mass},
            });
        }
        if !values.is_empty() {
            let rows = derivative.select(0, index(&value_rows));
            self.values[field] = Some(match self.values[field].take() {
                Some(ValueRows { mut entries, derivative }) => {
                    entries.extend(values);
                    ValueRows { entries, derivative: Tensor::cat(vec![derivative, rows], 0) }
                }
                None => ValueRows { entries: values, derivative: rows },
            });
        }
    }
}

/// The backward sweep over the forward messages kept by `forward(.., keep = true)`.
/// β messages run from the last boundary to the start; a program slot's adjoint is the
/// transpose of its program (weights carried, `combine` reversed). With `differentiate` the
/// sweep recomputes a program slot's forward messages from the slot's input and forms the
/// derivatives of log Z in every input (and the per-document ω flows when asked).
pub(crate) fn backward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    differentiate: Option<Differentiate>) -> Backward {
    backward_inner(inputs, intrinsic, transfer, forward, differentiate, None)
}

pub(crate) fn backward_weighted(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    flows: bool, weights: WeightedFlows<'_>) -> Backward {
    backward_inner(inputs, intrinsic, transfer, forward, Some(Differentiate { posterior: false, flows }), Some(weights))
}

fn backward_inner(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    differentiate: Option<Differentiate>, weights: Option<WeightedFlows<'_>>) -> Backward {
    let (documents, slots) = inputs.dims();
    let states = transfer.states;
    let device = inputs.gates.device();
    let flow_rows = if weights.is_some() { 1 } else { documents };
    let flows_only = weights.as_ref().is_some_and(|weights| weights.flows_only);
    let first_role_gradient = if transfer.weights.len() == 1 || flows_only || differentiate.is_none_or(|d| d.posterior) {
        CHAIN_FIELDS
    } else { usize::from(weights.as_ref().is_some_and(|weights| weights.shared_inbound)) };
    if slots==0 {return Backward {empty_beta:Vec::new(),derivatives:differentiate.map(|d|Derivatives {
        leaves:std::array::from_fn(|_|Tensor::zeros([documents,0,states],&device)),values:Default::default(),complements:Default::default(),
        endpoint_values:Default::default(),endpoint_complements:Default::default(),ordered_endpoints:Default::default(),
        gates:(!d.posterior&&!flows_only).then(||Tensor::zeros(inputs.gates.dims(),&device)),
        log_transition:(first_role_gradient<CHAIN_FIELDS).then(||Tensor::zeros([flow_rows,CHAIN_FIELDS,states,states],&device)),
        initial_gates:(!d.posterior&&!flows_only).then(||Tensor::zeros([documents,states],&device)),empty:Tensor::zeros([documents,0,states],&device),
        flows:d.flows.then(||DocumentFlows {initial:Tensor::zeros([flow_rows,states],&device),transition:Tensor::zeros([flow_rows,states,states],&device)})
    })};}
    let gated=slot_transfers(inputs,transfer,forward.log_normalisers.clone());
    let own = Layout::own(documents);
    let mut empty_beta=Vec::new();
    let mut sweep = differentiate.map(|Differentiate { posterior, flows }| Sweep {
        transfer, log_z: forward.log_evidence.clone(), documents, gates: !posterior&&!flows_only, flows, log: posterior,
        gate_edges:inputs.gates.dims()[2],gate_gradient:Default::default(),
        leaves: Default::default(), slot_leaves: Default::default(), slot_gates: Vec::new(), values: Default::default(), complements: Default::default(),endpoint_values:Default::default(),endpoint_complements:Default::default(),ordered_endpoints:Default::default(),
        empty:Vec::new(), transition: None, log_transition:Default::default(),
        first_role_gradient, flow_weights:weights.map(|weights| FlowWeights::new(weights.documents.clone())),
        flow_factors:Default::default(),
    });
    // Adjoint of the message before the transfer into slot + 1.
    let mut next: Option<(Tensor<2>, Tensor<1>)> = None;
    let mut start = None;
    for slot in (0..slots).rev() {
        let _column = column_guard(inputs, slot);
        let current = gated(slot);
        let program = inputs.programs[slot].as_ref();
        let plain = plain_layout(program, documents, &device);
        let (at_relation, alpha) = (&forward.relation_entry[slot], &forward.alpha[slot]);
        let (output_b,output_s)=next.take().unwrap_or_else(||match &inputs.boundary {
            Some(boundary)=>boundary.end.clone(),
            None=>(Tensor::zeros([documents,states],&device),Tensor::zeros([documents],&device)),
        });
        if !flows_only { empty_beta.push((output_b.clone(),output_s.clone())); }
        let padding=inputs.padding(slot);
        let output = (output_b.clone().mask_fill(padding.clone().expand([documents,states]),f32::NEG_INFINITY),output_s.clone());
        if let Some(sweep)=sweep.as_mut().filter(|sweep| sweep.records_leaves()) {
            let after=weigh(at_relation.0.clone(),at_relation.1.clone(),inputs.empty(slot));
            sweep.empty.push(sweep.posterior(&after,&output.0,&output.1,None));
        }
        let programmed = program.map(|program| program_adjoint(sweep.as_mut(), slot, program, at_relation,
            &current, output.0.clone(), output.1.clone()));
        let (mut b, mut s) = match plain.as_ref() {
            Some(layout) => {
                let (x, scale) = plain_slot_adjoint(sweep.as_mut(), inputs, slot, layout, &current, alpha, output.clone());
                match programmed {
                    Some((y, other_scale)) => (layout.write_documents(y, x), layout.write_documents(other_scale, scale)),
                    None => (x, scale),
                }
            }
            None => programmed.expect("program documents"),
        };
        (b,s)=add_messages((b,s),weigh(output.0,output.1,inputs.empty(slot)));
        if slot > 0 {
            (b, s) = match sweep.as_mut() {
                Some(sweep) if sweep.records_transfers() => sweep.transfer(0,current.at(0), &own, None, &forward.entry[slot], b, s),
                _ => current.at(0).backward_message((b, s), &own),
            };
            (b,s)=add_messages((b,s),(output_b.mask_fill(padding.clone().bool_not().expand([documents,states]),f32::NEG_INFINITY),output_s));
            next = Some((b, s));
        } else {
            start = Some((b, s));
        }
        if let Some(sweep) = sweep.as_mut() { sweep.close(states, &device); }
    }
    empty_beta.reverse();
    let derivatives = sweep.map(|mut sweep| {
        let reverse = |mut list: Vec<Tensor<2>>| { list.reverse(); list };
        let (b, s) = start.expect("a call with slots");
        let initial = sweep.records_transfers().then(||
            sweep.posterior(&forward.entry[0], &b, &s, None).mask_fill(inputs.padding(0).expand([documents,states]),0.0));
        let initial_gates = sweep.gates.then(|| {
            let initial = initial.clone().expect("an initial posterior with gates");
            let log_initial = intrinsic.initial(inputs.initial_gates.clone());
            let initial_total = initial.clone().sum_dim(1);
            initial - log_initial.exp() * initial_total
        });
        let stack = |list: Vec<Tensor<2>>| if flows_only { Tensor::zeros([documents,0,states],&device) }
            else { Tensor::<2>::stack::<3>(reverse(list), 1) };
        let empty=stack(std::mem::take(&mut sweep.empty));
        for edge in 0..transfer.weights.len() { sweep.flush_flows(edge); }
        let log_transition=(first_role_gradient<CHAIN_FIELDS).then(|| Tensor::<3>::stack::<4>(
            sweep.log_transition.iter_mut().map(|value|value.take()
                .unwrap_or_else(||Tensor::zeros([flow_rows,states,states],&device))).collect(),1
        ));
        let flows = sweep.flows.then(|| DocumentFlows {
            initial: {
                let initial = initial.expect("an initial posterior with flows");
                match &sweep.flow_weights {
                    Some(weights) => weights.values.clone().reshape([1,documents]).matmul(initial),
                    None => initial,
                }
            },
            transition: sweep.transition.take()
                .unwrap_or_else(|| Tensor::zeros([flow_rows, states, states], &device)),
        });
        let mut gates = std::mem::take(&mut sweep.slot_gates);
        gates.reverse();
        Derivatives {
            leaves: std::array::from_fn(|field| stack(std::mem::take(&mut sweep.slot_leaves[field]))),
            values: std::mem::take(&mut sweep.values), complements: std::mem::take(&mut sweep.complements),
            endpoint_values: std::mem::take(&mut sweep.endpoint_values),
            endpoint_complements:std::mem::take(&mut sweep.endpoint_complements),
            ordered_endpoints:std::mem::take(&mut sweep.ordered_endpoints),
            gates: sweep.gates.then(|| Tensor::<4>::stack::<5>(gates, 1)), log_transition, initial_gates, empty, flows,
        }
    });
    Backward { derivatives,empty_beta }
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

    fn check_h149_typed_edges(device: &Device) {
        const D: usize = 2;
        const Q: usize = 3;
        const E: usize = CHAIN_FIELDS;
        const S: usize = 4;
        const G: usize = 2;
        let initial = [-0.5_f32, 0.1, -0.3, 0.7];
        let padding = [false, false, false, false, false, true];
        let weights: Vec<f32> = (0..E*S*S).map(|i| ((i * 13 + 7) % 29) as f32 * -0.09).collect();
        let gates: Vec<f32> = (0..D*Q*E*G*G).map(|i| ((i * 17 + 3) % 37) as f32 * -0.07).collect();
        let fields: [Vec<f32>; E] = std::array::from_fn(|field| (0..D*Q*S).map(|i| {
            if field == 0 && i / S == 1 { f32::NEG_INFINITY }
            else { ((field * 11 + i * 19) % 23) as f32 * -0.04 }
        }).collect());
        let empty: Vec<f32> = (0..D*Q*S).map(|i| -0.9 - i as f32 * 0.05).collect();
        let intrinsic = Intrinsic::from_parameters(
            float(initial.to_vec(), [S], device),
            float(weights[..S*S].to_vec(), [S,S], device),
        );
        let mut inputs = ChainInputs {
            leaves: std::array::from_fn(|field| float(fields[field].clone(), [D,Q,S], device)),
            event_totals: std::array::from_fn(|_| Tensor::zeros([D,Q,S], device)),
            empty: float(empty.clone(), [D,Q,S], device),
            padded: crate::plan::boolean(padding.to_vec(), [D,Q,1], device),
            gates: float(gates.clone(), [D,Q,E,G,G], device),
            initial_gates: Tensor::zeros([D,S], device),
            programs: vec![None; Q],
            boundary: None,
        };
        // In the first slot, run one document through a positive program and
        // run the other through the ordinary chain. Both have the same leaf law.
        inputs.programs[0] = Some(SlotProgram {
            sources: vec![1],
            gates: vec![1],
            segments: [[0].as_slice(), &[1,2], &[3,4]].map(|fields| Segment {
                owners: vec![0],
                leaves: fields.iter().map(|&field| inputs.leaf(0, field).narrow(0, 1, 1)).collect(),
                specs: fields.iter().map(|_| vec![(0, Leaf::Plain(1))]).collect(),
            }),
            targets: vec![vec![(1, 1.0)]],
            outputs: D,
            masks: Vec::new(),
            endpoint_masks: Vec::new(),
            plain_documents: vec![0],
            ordered: Default::default(),
        });

        // Independent dense recursion. Index the raw scores at each edge, and
        // differentiate the final log partition by central differences in f64.
        let dense = |document: usize, log_gates: &[f64], log_weights: &[f64]| {
            let mut message = initial.map(|value| f64::from(value).exp());
            let total = message.iter().sum::<f64>();
            message.iter_mut().for_each(|value| *value /= total);
            for slot in 0..Q {
                let row = document * Q + slot;
                if padding[row] { continue; }
                let advance = |message: [f64; S], edge: usize| {
                    let mut moved = [0.0; S];
                    for (from, source) in message.into_iter().enumerate() {
                        let destination: [f64; S] = std::array::from_fn(|to| {
                            let gate = ((row*E + edge)*G + from/(S/G))*G + to/(S/G);
                            (log_weights[(edge*S + from)*S + to] + log_gates[gate]).exp()
                        });
                        let total = destination.iter().sum::<f64>();
                        for (value, weight) in moved.iter_mut().zip(destination) {
                            *value += source * weight / total;
                        }
                    }
                    moved
                };
                if slot > 0 { message = advance(message, 0); }
                let mut positive = message;
                for (field, leaf) in fields.iter().enumerate() {
                    if field > 0 { positive = advance(positive, field); }
                    for (state, value) in positive.iter_mut().enumerate() {
                        *value *= f64::from(leaf[row*S + state]).exp();
                    }
                }
                for (state, value) in message.iter_mut().enumerate() {
                    *value = positive[state] + *value * f64::from(empty[row*S + state]).exp();
                }
            }
            message.iter().sum::<f64>().ln()
        };
        let mut double_gates: Vec<_> = gates.into_iter().map(f64::from).collect();
        let mut double_weights: Vec<_> = weights.iter().copied().map(f64::from).collect();
        let compare = |actual: f32, expected: f64| {
            assert!((f64::from(actual) - expected).abs() < 3e-5 + 2e-6 * expected.abs(), "{actual} versus {expected}");
        };
        let transfer = Transfer::new_typed(float(weights, [E,S,S], device), G);
        let all_slots = slot_transfers(&inputs, &transfer, transfer.slot_normalisers(inputs.gates.clone()));
        let picked = transfer.within_slot(inputs.gate(1));
        let full = all_slots(1);
        for edge in 1..E {
            let normaliser = |slot: &SlotTransfers| slot.at(edge).log_normaliser.clone().into_data().to_vec::<f32>().unwrap();
            assert_eq!(normaliser(&picked), normaliser(&full));
        }
        for compact in [false, true] {
            let pass = if compact { likelihood_forward(&inputs, &intrinsic, &transfer, None) }
                else { forward(&inputs, &intrinsic, &transfer, true) };
            let actual_z = pass.log_evidence.clone().into_data().to_vec::<f32>().unwrap();
            let derivative = backward(&inputs, &intrinsic, &transfer, &pass,
                Some(Differentiate { posterior: false, flows: true })).derivatives.unwrap();
            let actual_gates = derivative.gates.unwrap().into_data().to_vec::<f32>().unwrap();
            let actual_weights = derivative.log_transition.unwrap().into_data().to_vec::<f32>().unwrap();
            const DELTA: f64 = 0.0001;
            for (document, z) in actual_z.into_iter().enumerate() {
                compare(z, dense(document, &double_gates, &double_weights));
                for i in document*Q*E*G*G..(document+1)*Q*E*G*G {
                    let original = double_gates[i];
                    double_gates[i] = original + DELTA;
                    let high = dense(document, &double_gates, &double_weights);
                    double_gates[i] = original - DELTA;
                    let low = dense(document, &double_gates, &double_weights);
                    double_gates[i] = original;
                    compare(actual_gates[i], (high-low) / (2.0*DELTA));
                    let slot = i / (E*G*G) % Q;
                    let edge = i / (G*G) % E;
                    if slot == 0 && edge == 0 || document == 0 && slot == 1 && edge > 0
                        || padding[document*Q + slot] { assert_eq!(actual_gates[i], 0.0); }
                }
                for i in 0..E*S*S {
                    let original = double_weights[i];
                    double_weights[i] = original + DELTA;
                    let high = dense(document, &double_gates, &double_weights);
                    double_weights[i] = original - DELTA;
                    let low = dense(document, &double_gates, &double_weights);
                    double_weights[i] = original;
                    compare(actual_weights[document*E*S*S + i], (high-low) / (2.0*DELTA));
                }
            }
        }

        // Warm start ties every role's W and E at step zero. Keep the mixed
        // program and compare it to the same call with only one gate bank.
        let mut tied = inputs.clone();
        tied.gates = tied.gates.narrow(2, 0, 1);
        let shared = Transfer::new(intrinsic.log_transition.clone(), G);
        let legacy = forward(&tied, &intrinsic, &shared, false).log_evidence.into_data().to_vec::<f32>().unwrap();
        tied.gates = tied.gates.expand([D,Q,E,G,G]);
        let lifted_log_weights = intrinsic.log_transition.clone().unsqueeze_dim::<3>(0).expand([E,S,S]);
        let lifted = Transfer::new_typed(lifted_log_weights, G);
        let actual = forward(&tied, &intrinsic, &lifted, false).log_evidence.into_data().to_vec::<f32>().unwrap();
        assert_eq!(actual, legacy);
    }

    #[test]
    fn h149_typed_edges_match_dense_forward_and_adjoint_cpu() {
        check_h149_typed_edges(&Device::ndarray());
        check_h149_typed_edges(&Device::cpu());
    }

    #[test]
    fn off_peak_log_gates_and_transition_weights_keep_finite_flows_cpu() {
        let device=Device::ndarray();
        let absent=f32::NEG_INFINITY;
        let intrinsic=Intrinsic::from_parameters(float(vec![0.0,absent,absent,absent],[4],&device),float(vec![
            0.0,-2.0,-250.0,-251.0,
            0.0,-3.0,-252.0,-253.0,
            absent,absent,-1.0,absent,
            absent,absent,absent,absent,
        ],[4,4],&device));
        let transfer=Transfer::new(intrinsic.log_transition.clone(),2);
        let inputs=ChainInputs {
            leaves:std::array::from_fn(|field| match field {
                0=>float(vec![0.0,absent,absent,absent],[1,1,4],&device),
                1=>float(vec![absent,absent,0.0,absent],[1,1,4],&device),
                _=>Tensor::zeros([1,1,4],&device),
            }),
            event_totals:std::array::from_fn(|_|Tensor::zeros([1,1,4],&device)),
            empty:Tensor::full([1,1,4],absent,&device),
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
        assert!((flow[2]-1.0).abs()<2e-4,"{}",flow[2]);
        assert!((flow[10]-3.0).abs()<2e-4,"{}",flow[10]);
        assert!((flow.iter().sum::<f32>()-4.0).abs()<2e-4);
    }

    #[test]
    fn wave4a_endpoint_leaf_normalisers_keep_impossible_states_at_negative_infinity_cpu() {
        for device in [Device::ndarray(), Device::cpu()] {
            let support = || float(vec![f32::NEG_INFINITY,0.0], [1,1,2], &device);
            let bank = FieldBank {
                empty: None, potential: Tensor::zeros([1,1,1],&device), soft: None,
                table: support(), normaliser: support(), empty_normaliser: None,
                byte_log_probabilities: Some(Tensor::zeros([1,1,1,1],&device)), byte_sum: None, byte_temperature: 1.0,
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
            byte_log_probabilities:Some(float(vec![0.0,-20.0,-5.0],[1,1,1,3],&device)),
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
