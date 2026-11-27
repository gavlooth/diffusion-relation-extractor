//! Device message passing for the chain circuit: the block-gated shared transition
//! (Eq. (11), never materialised), the scaled local-EMPTY forward recursion and
//! the matching backward recursion. Messages are `[documents, S]` rows normalised
//! after every position; their log scales are carried beside them.
use burn::prelude::*;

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

/// log Σ_v exp(a[d,q,v] + b[d,v,z]) by a shifted matrix product, `[D,Q,S]`.
/// Exact for any shift; the shifts are the row maxima of each side.
pub(crate) fn log_product(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    let left = finite_shift(a.clone().max_dim(2));
    let right = finite_shift(b.clone().max_dim(1));
    safe_log((a - left.clone()).exp().matmul((b - right.clone()).exp())) + left + right
}

/// ∂/∂a `[D,Q,V]` and ∂/∂b `[D,V,S]` of Σ_{q,z} d[q,z] · log_product(a, b)[q,z]: each
/// value's share e^{a + b − log_product} of state z, weighted by d and summed.
pub(crate) fn log_product_derivative(a: Tensor<3>, b: Tensor<3>, derivative: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let left = finite_shift(a.clone().max_dim(2));
    let right = finite_shift(b.clone().max_dim(1));
    let (a, b) = ((a - left).exp(), (b - right).exp());
    let total = a.clone().matmul(b.clone());
    let empty = total.clone().lower_equal_elem(0.0);
    let ratio = (derivative / total.clamp_min(TINY)).mask_fill(empty, 0.0);
    (a.clone() * ratio.clone().matmul(b.clone().swap_dims(1, 2)), b * a.swap_dims(1, 2).matmul(ratio))
}

/// Normalise each row to sum one and add log of its sum to `scale`.
pub(crate) fn renormalise(x: Tensor<2>, scale: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let total = x.clone().sum_dim(1);
    let x = x / total.clone().clamp_min(TINY);
    (x, scale + safe_log(total).reshape([rows]))
}

/// The shared transition W with per-document Eq. (11) block gates.
/// W_i(z,z′) = W(z,z′) E_i[g(z),g(z′)] / n_i(z), n_i(z) = Σ_c E_i[g(z),c] R(z,c),
/// R(z,c) = Σ_{z′∈c} W(z,z′).
#[derive(Debug, Clone)]
pub(crate) struct Transfer {
    /// W `[S,S]` (probabilities).
    weights: Tensor<2>,
    /// R `[S,G]`: W is trained by Eq. (9), so n_i carries no flow.
    row_group: Tensor<2>,
    pub groups: usize,
    pub width: usize,
    pub states: usize,
}

impl Transfer {
    pub fn new(log_transition: Tensor<2>, groups: usize) -> Self {
        let [states, columns] = log_transition.dims();
        assert_eq!(states, columns);
        assert_eq!(states % groups, 0);
        let width = states / groups;
        let weights = log_transition.exp();
        let row_group = weights.clone().reshape([states, groups, width]).sum_dim(2).reshape([states, groups]);
        Self { weights, row_group, groups, width, states }
    }

    /// n(z) for gates `[N,G,G]` (exp of the log-gates), `[N,S]`.
    pub fn normaliser(&self, gates: Tensor<3>) -> Tensor<2> {
        let [rows, groups, _] = gates.dims();
        let by_state = gates.unsqueeze_dim::<4>(2).expand([rows, groups, self.width, groups])
            .reshape([rows, self.states, groups]);
        (by_state * self.row_group.clone().unsqueeze_dim::<3>(0)).sum_dim(2).reshape([rows, self.states])
    }

    /// The gated transitions of N documents: gates `[N,G,G]`, their normalisers `[N,S]`.
    pub fn gated(&self, gates: Tensor<3>, normaliser: Tensor<2>) -> Gated {
        let [documents, states] = normaliser.dims();
        Gated { weights: self.weights.clone(), gates, normaliser: normaliser.reshape([documents, 1, states]) }
    }

    /// ∂/∂E `[N,G,G]` from ∂/∂n `[N,S]`: n(z) = Σ_c E[g(z),c] R(z,c) is linear in E.
    pub fn normaliser_derivative(&self, derivative: Tensor<2>) -> Tensor<3> {
        let [rows, _] = derivative.dims();
        (derivative.unsqueeze_dim::<3>(2) * self.row_group.clone().unsqueeze_dim::<3>(0))
            .reshape([rows, self.groups, self.width, self.groups]).sum_dim(2).reshape([rows, self.groups, self.groups])
    }
}

/// The gated transitions W_d of N documents. Every product over rows assigned to these
/// documents is one batched matrix product (`chain_gated`); W_d is never kept.
#[derive(Debug, Clone)]
pub(crate) struct Gated {
    weights: Tensor<2>,
    gates: Tensor<3>,
    /// n_d `[N,1,S]`.
    normaliser: Tensor<3>,
}

impl Gated {
    pub fn documents(&self) -> usize { self.gates.dims()[0] }

    /// x W_d for each row of x `[rows,S]`, d the row's document under `layout`.
    pub fn forward(&self, x: Tensor<2>, layout: &Layout) -> Tensor<2> {
        if layout.rows == 0 { return x; }
        let u = layout.pad(x) / self.normaliser.clone();
        layout.unpad(crate::chain_gated::gated_product(u, self.weights.clone(), self.gates.clone(), false))
    }

    /// W_d y for each row of y `[rows,S]`.
    pub fn backward(&self, y: Tensor<2>, layout: &Layout) -> Tensor<2> {
        if layout.rows == 0 { return y; }
        let moved = crate::chain_gated::gated_product(layout.pad(y), self.weights.clone(), self.gates.clone(), true);
        layout.unpad(moved / self.normaliser.clone())
    }
}

/// Rows assigned to documents, padded per document to `[N,P,S]` for one batched product.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    /// Each row's place d·P + rank in the padded rows; `None` when row d is document d.
    places: Option<Tensor<1, Int>>,
    rows: usize,
    documents: usize,
    padded: usize,
}

impl Layout {
    /// Row d is document d.
    pub fn own(documents: usize) -> Self { Self { places: None, rows: documents, documents, padded: 1 } }

    /// Row r belongs to document `owners[r]` of `documents`.
    pub fn new(owners: &[usize], documents: usize, device: &Device) -> Self {
        if owners.iter().copied().eq(0..documents) { return Self::own(documents); }
        let mut filled = vec![0usize; documents];
        let ranks: Vec<usize> = owners.iter().map(|&d| { filled[d] += 1; filled[d] - 1 }).collect();
        let padded = filled.iter().copied().max().unwrap_or(0);
        let places = owners.iter().zip(&ranks).map(|(&d, &rank)| i32::try_from(d * padded + rank).expect("row place fits i32")).collect();
        Self { places: Some(crate::plan::int(places, [owners.len()], device)), rows: owners.len(), documents, padded }
    }

    fn pad(&self, x: Tensor<2>) -> Tensor<3> {
        let states = x.dims()[1];
        match &self.places {
            None => x.reshape([self.documents, 1, states]),
            Some(places) => Tensor::<2>::zeros([self.documents * self.padded, states], &x.device())
                .select_assign(0, places.clone(), x, burn::tensor::IndexingUpdateOp::Add)
                .reshape([self.documents, self.padded, states]),
        }
    }

    fn unpad(&self, y: Tensor<3>) -> Tensor<2> {
        let [_, padded, states] = y.dims();
        let y = y.reshape([self.documents * padded, states]);
        match &self.places { None => y, Some(places) => y.select(0, places.clone()) }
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
    /// Local EMPTY branch leaf `[D,Q,S]`.
    pub empty:Tensor<3>,
    pub padded:Tensor<3,Bool>,
    /// exp of the transition log-gates `[D,Q,G,G]`.
    pub gates: Tensor<4>,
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
        - bank.normaliser.clone().reshape([documents * slots, states]).select(0, crate::plan::int(at, [entries.len()], &device))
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

/// An endpoint alias-set entry: (document, slot, aliases, whether they are excluded).
pub(crate) type AliasEntry<'a> = (usize, usize, &'a [crate::pointer::PointerEndpoint], bool);

/// Exact endpoint rows of `entries`, factored into token events `[E,V]` and conditional byte
/// laws `[E,V,C]`. The finite byte log probabilities define legal aliases; an entry's points
/// select aliases, or exclude them when its flag is set.
pub(crate) fn endpoint_events(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry]) -> (Tensor<2>, Tensor<3>) {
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
    let weights = (log_bytes - shift.clone()).exp();
    let total = weights.clone().sum_dim(2);
    let conditional = weights / total.clone().clamp_min(TINY);
    let log_sum = (safe_log(total) + shift).reshape([count, classes]);
    let rows = |t: &Tensor<3>| t.clone().reshape([documents * slots, classes]).select(0, at.clone());
    let mut event = rows(&bank.potential);
    if let Some(sum) = &bank.byte_sum { event = event - rows(sum); }
    if let Some(soft) = &bank.soft { event = event + rows(soft); }
    (event + log_sum, conditional)
}

/// One entry of `endpoint_events`: token event `[1,1,V]`, conditional byte law `[1,V,C]`.
pub(crate) fn endpoint_event(bank: &crate::chain_circuit::FieldBank, document: usize, slot: usize,
    points: &[crate::pointer::PointerEndpoint], except: bool) -> (Tensor<3>, Tensor<3>) {
    let (event, conditional) = endpoint_events(bank, &[(document, slot, points, except)]);
    let classes = event.dims()[1];
    (event.reshape([1, 1, classes]), conditional)
}

/// Exact endpoint leaves `[E,S]` of alias-set entries: log Σ over each entry's aliases of
/// ψ P(b|t) π, minus the slot's normaliser; one product per document.
pub(crate) fn endpoint_leaves(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry]) -> Tensor<2> {
    let [documents, slots, _] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let (events, _) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let depth = events.dims()[1];
    let at = crate::plan::int(entries.iter().map(|&(d, slot, _, _)| (d * slots + slot) as i32).collect(), [entries.len()], &device);
    log_product(events, bank.table.clone()).reshape([documents * depth, states]).select(0, flat)
        - bank.normaliser.clone().reshape([documents * slots, states]).select(0, at)
}

/// The derivatives of alias-set leaves with leaf derivatives `[E,S]`: per entry in its token
/// event `[E,V]` and its alias masses `[E,V,C]` (token share times the conditional byte law),
/// and in log π `[D,V,S]`; the normaliser's is −`derivative` at each entry's slot.
pub(crate) fn endpoint_derivatives(bank: &crate::chain_circuit::FieldBank, entries: &[AliasEntry], derivative: Tensor<2>)
    -> (Tensor<2>, Tensor<3>, Tensor<3>) {
    let [documents, _, classes] = bank.potential.dims();
    let (events, conditional) = endpoint_events(bank, entries);
    let owners: Vec<usize> = entries.iter().map(|entry| entry.0).collect();
    let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
    let (incoming, _) = per_document(derivative, &owners, documents, 0.0);
    let depth = events.dims()[1];
    let (token, table) = log_product_derivative(events, bank.table.clone(), incoming);
    let token = token.reshape([documents * depth, classes]).select(0, flat);
    let masses = token.clone().reshape([entries.len(), classes, 1]) * conditional;
    (token, masses, table)
}

/// Batched singleton endpoint leaves `[E,S]`, without materializing each row's
/// token/byte support. Byte normalization is already represented by `byte_sum`.
pub(crate) fn endpoint_values(bank: &crate::chain_circuit::FieldBank,
    entries: &[(usize, usize, crate::pointer::PointerEndpoint)]) -> Tensor<2> {
    let [documents, slots, classes] = bank.potential.dims();
    let states = bank.table.dims()[2];
    let device = bank.potential.device();
    let count = entries.len();
    if count == 0 { return Tensor::zeros([0, states], &device); }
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
    let table = bank.table.clone().reshape([documents * classes, states])
        .select(0, index(entries.iter().map(|&(d, _, p)| (d * classes + p.token) as i32).collect()));
    let normaliser = bank.normaliser.clone().reshape([documents * slots, states])
        .select(0, index(entries.iter().map(|&(d, q, _)| (d * slots + q) as i32).collect()));
    score.reshape([count, 1]) + table - normaliser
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
/// segments with a transfer between them, and adds `sign · output` to each of its
/// `targets`. Plain evidence with tuple-set constraints: rows of nonnegative mass that
/// partition the document's allowed tuples outside the excluded sets (plan §A1.7), each
/// adding +1 · output; `masks[m]` lists the values a `Leaf::Except(_, m)` leaves out.
#[derive(Debug, Clone)]
pub(crate) struct SlotProgram {
    pub sources: Vec<usize>,
    pub gates: Vec<usize>,
    pub segments: [Segment; 3],
    pub targets: Vec<Vec<(usize, f32)>>,
    pub outputs: usize,
    pub masks: Vec<Vec<usize>>,
    pub endpoint_masks:Vec<Vec<crate::pointer::PointerEndpoint>>,
}

impl SlotProgram {
    /// One row per document, from its own input to its own output: the slot of evidence with
    /// supplied mentions and no excluded sets, whose rows' messages are the document's.
    pub fn rows_are_documents(&self) -> bool {
        self.sources.iter().copied().eq(0..self.outputs) && self.gates == self.sources
            && self.targets.iter().enumerate().all(|(row, targets)| targets.as_slice() == [(row, 1.0)])
    }

    /// The programs of several slots as one program over their slots' documents: program k's
    /// document d is document k·D + d of the stack (`documents` = D). For contraction only: the
    /// segments' specs and the value masks stay with the slots' own programs.
    pub fn stacked(programs: &[&SlotProgram], documents: usize) -> SlotProgram {
        let (mut sources, mut gates, mut targets) = (Vec::new(), Vec::new(), Vec::new());
        let mut owners: [Vec<usize>; 3] = Default::default();
        let mut leaves: [Vec<Vec<Tensor<2>>>; 3] = Default::default();
        for (k, program) in programs.iter().enumerate() {
            let (rows, shift) = (sources.len(), k * documents);
            sources.extend(program.sources.iter().map(|&source| source + shift));
            gates.extend(program.gates.iter().map(|&gate| gate + shift));
            targets.extend(program.targets.iter().map(|links| links.iter().map(|&(target, sign)| (target + shift, sign)).collect::<Vec<_>>()));
            for (segment, part) in program.segments.iter().enumerate() {
                owners[segment].extend(part.owners.iter().map(|&row| row + rows));
                if leaves[segment].is_empty() { leaves[segment] = vec![Vec::new(); part.leaves.len()]; }
                for (side, leaf) in part.leaves.iter().enumerate() { leaves[segment][side].push(leaf.clone()); }
            }
        }
        let mut owners = owners.into_iter();
        let mut leaves = leaves.into_iter();
        SlotProgram {
            sources, gates, targets, outputs: programs.len() * documents, masks: Vec::new(), endpoint_masks: Vec::new(),
            segments: std::array::from_fn(|_| Segment {
                owners: owners.next().expect("three segments"),
                leaves: leaves.next().expect("three segments").into_iter().map(|sides| Tensor::cat(sides, 0)).collect(),
                specs: Vec::new(),
            }),
        }
    }
}

/// Multiply rows by exp(leaf) with a per-row shift carried into the scale.
pub(crate) fn weigh(x: Tensor<2>, scale: Tensor<1>, leaf: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let shift = finite_shift(leaf.clone().max_dim(1));
    renormalise(x * (leaf - shift.clone()).exp(), scale + shift.reshape([rows]))
}

/// Scale each row of a signed message (an adjoint inside a slot program) to largest
/// magnitude one and add log of that magnitude to `scale`.
pub(crate) fn renormalise_signed(x: Tensor<2>, scale: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let top = x.clone().abs().max_dim(1);
    let x = x / top.clone().clamp_min(TINY);
    (x, scale + safe_log(top).reshape([rows]))
}

/// `weigh` for signed messages.
fn weigh_signed(x: Tensor<2>, scale: Tensor<1>, leaf: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let shift = finite_shift(leaf.clone().max_dim(1));
    renormalise_signed(x * (leaf - shift.clone()).exp(), scale + shift.reshape([rows]))
}

/// Signed links from input rows to output rows: output t = Σ sign · input r over its links.
#[derive(Debug, Clone)]
pub(crate) struct Links {
    from: Tensor<1, Int>,
    to: Tensor<1, Int>,
    sign: Tensor<2>,
    count: usize,
    pub outputs: usize,
}

impl Links {
    pub fn new(links: &[(usize, usize, f32)], outputs: usize, device: &Device) -> Self {
        let count = links.len();
        let index = |pick: fn(&(usize, usize, f32)) -> usize| crate::plan::int(links.iter().map(|link| pick(link) as i32).collect(), [count], device);
        Self { from: index(|link| link.0), to: index(|link| link.1),
            sign: crate::plan::float(links.iter().map(|link| link.2).collect(), [count, 1], device), count, outputs }
    }

    /// The same links read backwards, into the `inputs` rows they came from.
    fn transposed(&self, inputs: usize) -> Self {
        Self { from: self.to.clone(), to: self.from.clone(), sign: self.sign.clone(), count: self.count, outputs: inputs }
    }
}

/// Σ sign · y_r into the outputs on a common per-output scale (the largest contributing
/// scale, a device maximum), before normalisation; `None` without links.
fn linked(y: Tensor<2>, scale: Tensor<1>, links: &Links) -> Option<(Tensor<2>, Tensor<1>)> {
    if links.count == 0 { return None; }
    let device = y.device();
    let states = y.dims()[1];
    let scale = scale.select(0, links.from.clone());
    let top = Tensor::<1>::full([links.outputs], f32::NEG_INFINITY, &device)
        .select_assign(0, links.to.clone(), scale.clone(), burn::tensor::IndexingUpdateOp::Max);
    let shift = finite_shift(top.clone()).select(0, links.to.clone());
    let factor = (scale - shift).exp().reshape([links.count, 1]) * links.sign.clone();
    let x = Tensor::<2>::zeros([links.outputs, states], &device)
        .select_assign(0, links.to.clone(), y.select(0, links.from.clone()) * factor, burn::tensor::IndexingUpdateOp::Add);
    Some((x, top))
}

fn nothing(outputs: usize, states: usize, device: &Device) -> (Tensor<2>, Tensor<1>) {
    (Tensor::zeros([outputs, states], device), Tensor::full([outputs], f32::NEG_INFINITY, device))
}

/// Σ sign · y_r into the outputs; negative roundoff is clamped to zero.
pub(crate) fn combine(y: Tensor<2>, scale: Tensor<1>, links: &Links) -> (Tensor<2>, Tensor<1>) {
    let (device, states) = (y.device(), y.dims()[1]);
    match linked(y, scale, links) {
        Some((x, top)) => renormalise(x.clamp_min(0.0), top),
        None => nothing(links.outputs, states, &device),
    }
}

/// `combine` for signed messages.
fn combine_signed(y: Tensor<2>, scale: Tensor<1>, links: &Links) -> (Tensor<2>, Tensor<1>) {
    let (device, states) = (y.device(), y.dims()[1]);
    match linked(y, scale, links) {
        Some((x, top)) => renormalise_signed(x, top),
        None => nothing(links.outputs, states, &device),
    }
}

/// The messages one segment of a program saw on its way forward: its rows before the
/// transfer into it (the selected sources for the first), its entries after the first
/// and after the second leaf.
pub(crate) struct SegmentTape {
    pub(crate) before: (Tensor<2>, Tensor<1>),
    pub(crate) first: Option<(Tensor<2>, Tensor<1>)>,
    pub(crate) second: Option<(Tensor<2>, Tensor<1>)>,
}

/// Every row's message after o₁ `[rows,S]` with its scale; with `tape` each segment's
/// messages are recorded for the backward sweep.
pub(crate) fn program_rows(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &Gated,
    mut tape: Option<&mut Vec<SegmentTape>>) -> (Tensor<2>, Tensor<1>) {
    let device = x.device();
    let rows = program.sources.len();
    let documents = gated.documents();
    let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], &device);
    let sources = index(&program.sources);
    let (mut x_rows, mut scale_rows) = (x.select(0, sources.clone()), scale.select(0, sources));
    let row_layout = Layout::new(&program.gates, documents, &device);
    for (k, segment) in program.segments.iter().enumerate() {
        let before = (x_rows.clone(), scale_rows.clone());
        if k > 0 {
            (x_rows, scale_rows) = renormalise(gated.forward(x_rows, &row_layout), scale_rows);
        }
        let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
        let links = Links::new(&links, rows, &device);
        if segment.owners.is_empty() {
            if let Some(tape) = tape.as_mut() { tape.push(SegmentTape { before, first: None, second: None }); }
            (x_rows, scale_rows) = combine(x_rows, scale_rows, &links);
            continue;
        }
        let entries = index(&segment.owners);
        let (mut y, mut s) = weigh(x_rows.clone().select(0, entries.clone()), scale_rows.clone().select(0, entries),
            segment.leaves[0].clone());
        let first = (y.clone(), s.clone());
        let mut second = None;
        if let Some(leaf) = segment.leaves.get(1) {
            let owners: Vec<usize> = segment.owners.iter().map(|&row| program.gates[row]).collect();
            (y, s) = renormalise(gated.forward(y, &Layout::new(&owners, documents, &device)), s);
            (y, s) = weigh(y, s, leaf.clone());
            second = Some((y.clone(), s.clone()));
        }
        if let Some(tape) = tape.as_mut() { tape.push(SegmentTape { before, first: Some(first), second }); }
        (x_rows, scale_rows) = combine(y, s, &links);
    }
    (x_rows, scale_rows)
}

/// The links from a program's rows to its outputs.
fn target_links(program: &SlotProgram, device: &Device) -> Links {
    let links: Vec<(usize, usize, f32)> = program.targets.iter().enumerate()
        .flat_map(|(row, targets)| targets.iter().map(move |&(target, sign)| (row, target, sign))).collect();
    Links::new(&links, program.outputs, device)
}

/// One slot of a program: input messages at R to the outputs after o₁.
pub(crate) fn slot_program(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &Gated) -> (Tensor<2>, Tensor<1>) {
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
    pub fn gate(&self, slot: usize) -> Tensor<3> { Self::slot::<4, 3>(&self.gates, slot) }
    pub fn empty(&self,slot:usize)->Tensor<2> {Self::slot::<3,2>(&self.empty,slot)}
    pub fn padding(&self,slot:usize)->Tensor<2,Bool> {let [d,_,_]=self.padded.dims();self.padded.clone().slice([0..d,slot..slot+1,0..1]).reshape([d,1])}
}

/// Scaled forward messages, retained with `keep`. Per slot i: `entry[i]` the message
/// before the transfer into slot i (slot 0: the normalized start law),
/// `alpha[i][f]` the message before field f's leaf for a plain slot; for a program slot
/// whose rows are its documents, `alpha[i][k]` the message before segment k (before R's
/// leaf, after R's leaf, after the subject pair), empty for other program slots; `out[i]`
/// the message after slot i's last leaf.
#[derive(Debug, Clone)]
pub(crate) struct Forward {
    pub log_evidence: Tensor<1>,
    pub entry: Vec<(Tensor<2>, Tensor<1>)>,
    pub alpha: Vec<Vec<(Tensor<2>, Tensor<1>)>>,
    pub out: Vec<(Tensor<2>, Tensor<1>)>,
    pub relation_entry:Vec<(Tensor<2>,Tensor<1>)>,
    pub positive:Vec<(Tensor<2>,Tensor<1>)>,
}

/// The gated transitions of every slot, normalisers `[D,Q,S]` computed once.
fn slot_transfers<'a>(inputs: &'a ChainInputs, transfer: &'a Transfer) -> impl Fn(usize) -> Gated + 'a {
    let (documents, slots) = inputs.dims();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, transfer.states]);
    move |slot: usize| transfer.gated(inputs.gate(slot),
        normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, transfer.states]))
}

/// The circuit's partition function per document under `inputs`; with `keep`
/// every slot's messages are retained for backward sweeps and draws.
pub(crate) fn add_messages(a:(Tensor<2>,Tensor<1>),b:(Tensor<2>,Tensor<1>))->(Tensor<2>,Tensor<1>) {
    let [d,_]=a.0.dims();let shift=finite_shift(a.1.clone().max_pair(b.1.clone()));
    renormalise(a.0*(a.1-shift.clone()).exp().reshape([d,1])+b.0*(b.1-shift.clone()).exp().reshape([d,1]),shift)
}

/// The column counter (`dre_core::profile::columns`) of one sweep's `slot`.
pub(crate) fn column_guard(inputs: &ChainInputs, slot: usize) -> Option<dre_core::profile::ColumnGuard> {
    use dre_core::profile::Column;
    dre_core::profile::columns(if inputs.programs[slot].is_some() { Column::SweepProgram } else { Column::SweepPlain }, 1)
}

pub(crate) fn forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    let (documents, slots) = inputs.dims();
    let device=inputs.gates.device();
    if slots==0 {return Forward {log_evidence:Tensor::zeros([documents],&device),entry:Vec::new(),alpha:Vec::new(),out:Vec::new(),relation_entry:Vec::new(),positive:Vec::new()};}
    let gated = slot_transfers(inputs, transfer);
    let (mut x, mut scale) = match &inputs.boundary {
        Some(boundary) => boundary.start.clone(),
        None => renormalise(intrinsic.initial(inputs.initial_gates.clone()).exp(), Tensor::zeros([documents],&device)),
    };
    let (mut relation_entry,mut positive)=(Vec::new(),Vec::new());
    let (mut entry, mut alpha, mut out) = (Vec::new(), Vec::new(), Vec::new());
    let layout = Layout::own(documents);
    for slot in 0..slots {
        let _column = column_guard(inputs, slot);
        let gated = gated(slot);
        let original=(x.clone(),scale.clone());
        if keep { entry.push(original.clone()); }
        if slot > 0 { (x, scale) = renormalise(gated.forward(x, &layout), scale); }
        let at_relation=(x.clone(),scale.clone());
        if keep { relation_entry.push(at_relation.clone()); }
        let mut positions = Vec::new();
        if let Some(program) = &inputs.programs[slot] {
            if keep && program.rows_are_documents() {
                let mut tape = Vec::new();
                let (y, s) = program_rows(program, x, scale, &gated, Some(&mut tape));
                positions = tape.into_iter().map(|segment| segment.before).collect();
                let links = target_links(program, &y.device());
                (x, scale) = combine(y, s, &links);
            } else {
                (x, scale) = slot_program(program, x, scale, &gated);
            }
        } else {
            for field in 0..5 {
                if keep { positions.push((x.clone(), scale.clone())); }
                (x, scale) = weigh(x, scale, inputs.leaf(slot, field));
                if field < 4 { (x, scale) = renormalise(gated.forward(x, &layout), scale); }
            }
        }
        if keep { alpha.push(positions); positive.push((x.clone(),scale.clone())); }
        (x,scale)=add_messages((x,scale),weigh(at_relation.0,at_relation.1,inputs.empty(slot)));
        // Padding is an identity, never an additional latent transition or flow.
        let padding=inputs.padding(slot);
        x=x.mask_where(padding.clone().expand([documents,transfer.states]),original.0);
        scale=scale.mask_where(padding.reshape([documents]),original.1);
        if keep {out.push((x.clone(),scale.clone()));}
    }
    let log_evidence = match &inputs.boundary {
        Some(Boundary { end: (b, s), .. }) => scale + s.clone() + safe_log((x * b.clone()).sum_dim(1).reshape([documents])),
        None => scale + safe_log(x.sum_dim(1).reshape([documents])),
    };
    Forward { log_evidence, entry, alpha, out, relation_entry,positive }
}

/// Derivatives of log Z (per document) in every input of the recursion, from one
/// backward sweep. Each is a posterior expectation: a leaf's is α ∘ e^leaf ∘ β / Z.
pub(crate) struct Derivatives {
    /// `[D,Q,S]` per field: the leaves of plain positions and of plain program entries.
    pub leaves: [Tensor<3>; 5],
    /// Program entries of one value, per field: their summed derivatives in the value's
    /// score, its log π row and the slot's normaliser.
    pub values: [Option<ValueDerivatives>; 5],
    /// Complement entries, per field: their leaf derivatives, for the chain rule through
    /// `complement_derivatives`.
    pub complements: [Option<ComplementDerivatives>; 5],
    pub endpoint_values: [Option<EndpointDerivatives>; 5],
    pub endpoint_complements: [Option<EndpointComplementDerivatives>; 5],
    /// `[D,Q,G,G]` the transition gates E (through the products and the normalisers n), and the
    /// initial gates `[D,S]`; formed with `Differentiate::gates`.
    pub gates: Option<Tensor<4>>,
    pub initial_gates: Option<Tensor<2>>,
    pub empty:Tensor<3>,
    /// Per document, the derivatives in log ω with every local normaliser held:
    /// the Eq. (9) flows.
    pub flows: Option<DocumentFlows>,
}

/// Eq.(9) flows per document: log ρ `[D,S]` and log W `[D,S,S]`.
pub(crate) struct DocumentFlows {
    pub initial: Tensor<2>,
    pub transition: Tensor<3>,
}

/// Value entries' derivatives of one field, flat: score `[D·Q·V]`, log π rows `[D·V,S]`,
/// normaliser rows `[D·Q,S]` (an entry's leaf is score + log π row − normaliser).
pub(crate) struct ValueDerivatives { pub score: Tensor<1>, pub table: Tensor<2>, pub normaliser: Tensor<2> }

/// Complement entries of one field: each one's (document, slot, excluded values) and its
/// leaf derivative, rows of `derivative` `[E,S]`.
pub(crate) struct ComplementDerivatives { pub entries: Vec<(usize, usize, Vec<usize>)>, pub derivative: Tensor<2> }
/// Singleton endpoint-row state masses `[E,S]`, retained for direct sparse adjoints.
pub(crate) struct EndpointDerivatives {
    pub entries: Vec<(usize, usize, crate::pointer::PointerEndpoint)>,
    pub derivative: Tensor<2>,
}
pub(crate) struct EndpointComplementDerivatives {pub entries:Vec<(usize,usize,Vec<crate::pointer::PointerEndpoint>,bool)>,pub derivative:Tensor<2>}

/// What a differentiating sweep needs beyond the inputs: whether to form the derivatives in the
/// transition and initial gates (a posterior query reads only the leaf and EMPTY derivatives),
/// whether to form the flows, and the value axis of each field.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Differentiate { pub gates: bool, pub flows: bool, pub classes: [usize; 5] }

/// The backward sweep's products: the adjoint entering each slot's EMPTY branch, and the
/// derivatives when asked.
pub(crate) struct Backward {
    pub derivatives: Option<Derivatives>,
    pub empty_beta:Vec<(Tensor<2>,Tensor<1>)>,
}

/// Accumulators of one sweep that differentiates.
struct Sweep<'a> {
    transfer: &'a Transfer,
    log_z: Tensor<1>,
    documents: usize,
    gates: bool,
    flows: bool,
    classes: [usize; 5],
    slots: usize,
    /// Current slot: its gate derivative from the products `[D,G,G]` (formed only with `gates`), Σ (x/n)ᵀ β
    /// over its transfers `[D,S,S]` (formed only with `flows`, for the per-document W flows), and ∂/∂n `[D,S]`
    /// (formed only with `gates`).
    direct: Option<Tensor<3>>,
    products: Option<Tensor<3>>,
    normaliser: Option<Tensor<2>>,
    /// Current slot's plain leaf derivatives per field `[D,S]`.
    leaves: [Option<Tensor<2>>; 5],
    /// Per slot (pushed last to first).
    slot_leaves: [Vec<Tensor<2>>; 5],
    slot_gates: Vec<Tensor<3>>,
    values: [Option<ValueDerivatives>; 5],
    complements: [Option<ComplementDerivatives>; 5],
    endpoint_values: [Option<EndpointDerivatives>; 5],
    endpoint_complements: [Option<EndpointComplementDerivatives>; 5],
    empty:Vec<Tensor<2>>,
    transition: Option<Tensor<3>>,
}

impl Sweep<'_> {
    /// e^{s + t − log Z} per row, rows of documents `owners`.
    fn weight(&self, s: Tensor<1>, t: Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        let [rows] = s.dims();
        let log_z = match owners { Some(owners) => self.log_z.clone().select(0, owners.clone()), None => self.log_z.clone() };
        (s + t - log_z).exp().reshape([rows, 1])
    }

    /// The derivative of a leaf from the message after it and the adjoint there.
    fn posterior(&self, after: &(Tensor<2>, Tensor<1>), b: &Tensor<2>, s: &Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        after.0.clone() * b.clone() * self.weight(after.1.clone(), s.clone(), owners)
    }

    fn add_leaf(&mut self, field: usize, value: Tensor<2>) {
        self.leaves[field] = Some(match self.leaves[field].take() { Some(sum) => sum + value, None => value });
    }

    /// Whether a transfer's adjoint records anything beyond the message (`transfer`); otherwise
    /// the plain adjoint gives the same message.
    fn records_transfers(&self) -> bool { self.gates || self.flows }

    /// Adjoint through x ↦ (x/n_d) (W ⊙ E_d) for rows of `layout`, recording the
    /// slot's transfer statistics; x the forward message into the transfer.
    fn transfer(&mut self, gated: &Gated, layout: &Layout, owners: Option<&Tensor<1, Int>>, x: &(Tensor<2>, Tensor<1>),
        b: Tensor<2>, s: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
        let moved = gated.backward(b.clone(), layout);
        if layout.rows > 0 {
            let u = layout.pad(x.0.clone() * self.weight(x.1.clone(), s.clone(), owners)) / gated.normaliser.clone();
            let b = layout.pad(b);
            if self.gates {
                let direct = crate::chain_gated::gated_gate_derivative(u.clone(), b.clone(), self.transfer.weights.clone(), self.transfer.groups);
                self.direct = Some(match self.direct.take() { Some(sum) => sum + direct, None => direct });
            }
            if self.flows {
                let products = u.clone().swap_dims(1, 2).matmul(b);
                self.products = Some(match self.products.take() { Some(sum) => sum + products, None => products });
            }
            if self.gates {
                let [documents, _, states] = u.dims();
                let normaliser = (u * layout.pad(moved.clone())).sum_dim(1).reshape([documents, states]).neg();
                self.normaliser = Some(match self.normaliser.take() { Some(sum) => sum + normaliser, None => normaliser });
            }
        }
        renormalise_signed(moved, s)
    }

    /// Close slot `slot`: its gate derivative and its share of the W flows.
    fn close(&mut self, gates: Tensor<3>, states: usize, device: &Device) {
        let documents = self.documents;
        let groups = self.transfer.groups;
        if self.gates {
            let mut gate = Tensor::<3>::zeros([documents, groups, groups], device);
            if let Some(direct) = self.direct.take() { gate = gate + direct; }
            if let Some(normaliser) = self.normaliser.take() { gate = gate + self.transfer.normaliser_derivative(normaliser); }
            self.slot_gates.push(gate);
        }
        if let Some(products) = self.products.take() {
            let transition = crate::chain_gated::gated_flows(products, gates);
            self.transition = Some(match self.transition.take() { Some(sum) => sum + transition, None => transition });
        }
        for field in 0..5 {
            let leaf = self.leaves[field].take().unwrap_or_else(|| Tensor::zeros([documents, states], device));
            self.slot_leaves[field].push(leaf);
        }
    }
}

/// Adjoint through one program slot from its outputs back to its input messages. With `sweep`
/// the slot's forward messages are recomputed from `input` and its derivatives formed.
#[allow(clippy::too_many_arguments)]
fn program_adjoint(mut sweep: Option<&mut Sweep>, slot: usize, program: &SlotProgram, input: &(Tensor<2>, Tensor<1>), gated: &Gated,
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
    let (mut b, mut s) = combine_signed(b, s, &target_links(program, &device).transposed(rows));
    for k in (0..3).rev() {
        let segment = &program.segments[k];
        let segment_tape = tape.as_ref().map(|tape| &tape[k]);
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
                if let (Some(sweep), Some(after)) = (sweep.as_deref_mut(), segment_tape.and_then(|tape| tape.second.as_ref())) {
                    let derivative = sweep.posterior(after, &e, &es, Some(&entry_owners));
                    sweep.entries(slot, fields[1], &segment.specs[1], &program.masks, &program.endpoint_masks, derivative, &device);
                }
                (e, es) = weigh_signed(e, es, leaf.clone());
                (e, es) = match (sweep.as_deref_mut(), segment_tape) {
                    (Some(sweep), Some(tape)) if sweep.records_transfers() => {
                        let first = tape.first.as_ref().expect("entries of a segment with leaves");
                        sweep.transfer(gated, &entry_layout, Some(&entry_owners), first, e, es)
                    }
                    _ => renormalise_signed(gated.backward(e, &entry_layout), es),
                };
            }
            if let (Some(sweep), Some(tape)) = (sweep.as_deref_mut(), segment_tape) {
                let first = tape.first.as_ref().expect("entries of a segment with leaves");
                let derivative = sweep.posterior(first, &e, &es, Some(&entry_owners));
                sweep.entries(slot, fields[0], &segment.specs[0], &program.masks, &program.endpoint_masks, derivative, &device);
            }
            (e, es) = weigh_signed(e, es, segment.leaves[0].clone());
            let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
            (b, s) = combine_signed(e, es, &Links::new(&links, rows, &device));
        }
        if k > 0 {
            (b, s) = match (sweep.as_deref_mut(), segment_tape) {
                (Some(sweep), Some(tape)) if sweep.records_transfers() => sweep.transfer(gated, &row_layout, Some(&row_owners), &tape.before, b, s),
                _ => renormalise_signed(gated.backward(b, &row_layout), s),
            };
        }
    }
    let links: Vec<(usize, usize, f32)> = program.sources.iter().enumerate().map(|(row, &source)| (row, source, 1.0)).collect();
    combine_signed(b, s, &Links::new(&links, documents, &device))
}

impl Sweep<'_> {
    /// Entry derivatives `[E,S]` of one field: plain entries into the slot's leaf
    /// derivative, value entries into the field's score, log π and normaliser sums,
    /// complement entries kept with their value lists.
    fn entries(&mut self, slot: usize, field: usize, specs: &[(usize, Leaf)], masks: &[Vec<usize>], endpoint_masks:&[Vec<crate::pointer::PointerEndpoint>], derivative: Tensor<2>, device: &Device) {
        let (mut plain, mut plain_rows, mut values, mut value_rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut complements, mut complement_rows) = (Vec::new(), Vec::new());
        let (mut endpoint_sets, mut endpoint_set_rows) = (Vec::new(), Vec::new());
        let (mut endpoints, mut endpoint_rows) = (Vec::new(), Vec::new());
        for (row, &(at, leaf)) in specs.iter().enumerate() {
            debug_assert_eq!(at, slot);
            match leaf {
                Leaf::Plain(d) => { plain.push(d); plain_rows.push(row); }
                Leaf::Value(d, v) => { values.push((d, v)); value_rows.push(row); }
                Leaf::Except(d, m) => { complements.push((d, slot, masks[m].clone())); complement_rows.push(row); }
                Leaf::EndpointValue(d, v) => { endpoints.push((d, slot, v)); endpoint_rows.push(row); }
                Leaf::EndpointSet(d,m)|Leaf::EndpointExcept(d,m)=> {endpoint_sets.push((d,slot,endpoint_masks[m].clone(),matches!(leaf,Leaf::EndpointExcept(..))));endpoint_set_rows.push(row);}
            }
        }
        let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], device);
        let states = derivative.dims()[1];
        if !plain.is_empty() {
            let leaf = Tensor::<2>::zeros([self.documents, states], device).select_assign(0, index(&plain),
                derivative.clone().select(0, index(&plain_rows)), burn::tensor::IndexingUpdateOp::Add);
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
        if values.is_empty() { return; }
        let (documents, slots, classes, count) = (self.documents, self.slots, self.classes[field], values.len());
        let derivative = derivative.select(0, index(&value_rows));
        let sums = self.values[field].take().unwrap_or_else(|| ValueDerivatives {
            score: Tensor::zeros([documents * slots * classes], device), table: Tensor::zeros([documents * classes, states], device),
            normaliser: Tensor::zeros([documents * slots, states], device),
        });
        let add = burn::tensor::IndexingUpdateOp::Add;
        let score_at: Vec<usize> = values.iter().map(|&(d, v)| (d * slots + slot) * classes + v).collect();
        let table_at: Vec<usize> = values.iter().map(|&(d, v)| d * classes + v).collect();
        let normaliser_at: Vec<usize> = values.iter().map(|&(d, _)| d * slots + slot).collect();
        self.values[field] = Some(ValueDerivatives {
            score: sums.score.select_assign(0, index(&score_at), derivative.clone().sum_dim(1).reshape([count]), add),
            table: sums.table.select_assign(0, index(&table_at), derivative.clone(), add),
            normaliser: sums.normaliser.select_assign(0, index(&normaliser_at), derivative.neg(), add),
        });
    }
}

/// The backward sweep over the forward messages kept by `forward(.., keep = true)`.
/// β messages run from the last boundary to the start; a program slot's adjoint is the
/// transpose of its program (signs carried, `combine` reversed). With `differentiate` the
/// sweep recomputes a program slot's forward messages from the slot's input and forms the
/// derivatives of log Z in every input (and the per-document ω flows when asked).
pub(crate) fn backward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, forward: &Forward,
    differentiate: Option<Differentiate>) -> Backward {
    let (documents, slots) = inputs.dims();
    let states = transfer.states;
    let device = inputs.gates.device();
    if slots==0 {return Backward {empty_beta:Vec::new(),derivatives:differentiate.map(|d|Derivatives {
        leaves:std::array::from_fn(|_|Tensor::zeros([documents,0,states],&device)),values:Default::default(),complements:Default::default(),
        endpoint_values:Default::default(),endpoint_complements:Default::default(),gates:d.gates.then(||Tensor::zeros(inputs.gates.dims(),&device)),
        initial_gates:d.gates.then(||Tensor::zeros([documents,states],&device)),empty:Tensor::zeros([documents,0,states],&device),
        flows:d.flows.then(||DocumentFlows {initial:Tensor::zeros([documents,states],&device),transition:Tensor::zeros([documents,states,states],&device)})
    })};}
    let gated = slot_transfers(inputs, transfer);
    let own = Layout::own(documents);
    let mut empty_beta=Vec::new();
    let mut sweep = differentiate.map(|Differentiate { gates, flows, classes }| Sweep {
        transfer, log_z: forward.log_evidence.clone(), documents, gates, flows, classes, slots, direct: None, products: None, normaliser: None,
        leaves: Default::default(), slot_leaves: Default::default(), slot_gates: Vec::new(), values: Default::default(), complements: Default::default(),endpoint_values:Default::default(),endpoint_complements:Default::default(),
        empty:Vec::new(), transition: None,
    });
    // Adjoint of the message before the transfer into slot + 1.
    let mut next: Option<(Tensor<2>, Tensor<1>)> = None;
    let mut start = None;
    for slot in (0..slots).rev() {
        let _column = column_guard(inputs, slot);
        let current = gated(slot);
        let (output_b,output_s)=next.take().unwrap_or_else(||match &inputs.boundary {
            Some(boundary)=>boundary.end.clone(),
            None=>(Tensor::ones([documents,states],&device),Tensor::zeros([documents],&device)),
        });
        empty_beta.push((output_b.clone(),output_s.clone()));
        if let Some(sweep)=sweep.as_mut() {
            let after=weigh(forward.relation_entry[slot].0.clone(),forward.relation_entry[slot].1.clone(),inputs.empty(slot));
            sweep.empty.push(sweep.posterior(&after,&output_b,&output_s,None));
        }
        let padding=inputs.padding(slot);
        let (mut b,mut s)=(output_b.clone().mask_fill(padding.clone().expand([documents,states]),0.0),output_s.clone());
        if let Some(program) = &inputs.programs[slot] {
            let input = if slot > 0 {
                let entry = &forward.entry[slot];
                renormalise(current.forward(entry.0.clone(), &own), entry.1.clone())
            } else { forward.entry[0].clone() };
            (b, s) = program_adjoint(sweep.as_mut(), slot, program, &input, &current, b, s);
        } else {
            let alpha = &forward.alpha[slot];
            for field in (0..5).rev() {
                let leaf = inputs.leaf(slot, field);
                if let Some(sweep) = sweep.as_mut() {
                    let after = weigh(alpha[field].0.clone(), alpha[field].1.clone(), leaf.clone());
                    let derivative = sweep.posterior(&after, &b, &s, None);
                    sweep.add_leaf(field, derivative);
                }
                (b, s) = weigh_signed(b, s, leaf);
                if field > 0 {
                    (b, s) = match sweep.as_mut() {
                        Some(sweep) if sweep.records_transfers() => {
                            let before = weigh(alpha[field - 1].0.clone(), alpha[field - 1].1.clone(), inputs.leaf(slot, field - 1));
                            sweep.transfer(&current, &own, None, &before, b, s)
                        }
                        _ => renormalise_signed(current.backward(b, &own), s),
                    };
                }
            }
        }
        (b,s)=add_messages((b,s),weigh_signed(output_b.clone(),output_s.clone(),inputs.empty(slot)));
        if slot > 0 {
            (b, s) = match sweep.as_mut() {
                Some(sweep) if sweep.records_transfers() => sweep.transfer(&current, &own, None, &forward.entry[slot], b, s),
                _ => renormalise_signed(current.backward(b, &own), s),
            };
            (b,s)=add_messages((b,s),(output_b.mask_fill(padding.clone().bool_not().expand([documents,states]),0.0),output_s));
            next = Some((b, s));
        } else {
            start = Some((b, s));
        }
        if let Some(sweep) = sweep.as_mut() { sweep.close(inputs.gate(slot), states, &device); }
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
        let empty=Tensor::<2>::stack::<3>(reverse(std::mem::take(&mut sweep.empty)),1);
        let flows = sweep.flows.then(|| DocumentFlows {
            initial: initial.clone().expect("an initial posterior with flows"),
            transition: sweep.transition.take().map(|t| t * transfer.weights.clone().unsqueeze_dim::<3>(0))
                .unwrap_or_else(|| Tensor::zeros([documents, states, states], &device)),
        });
        let stack = |list: Vec<Tensor<2>>| Tensor::<2>::stack::<3>(reverse(list), 1);
        let mut gates = std::mem::take(&mut sweep.slot_gates);
        gates.reverse();
        Derivatives {
            leaves: std::array::from_fn(|field| stack(std::mem::take(&mut sweep.slot_leaves[field]))),
            values: std::mem::take(&mut sweep.values), complements: std::mem::take(&mut sweep.complements),
            endpoint_values: std::mem::take(&mut sweep.endpoint_values),
            endpoint_complements:std::mem::take(&mut sweep.endpoint_complements),
            gates: sweep.gates.then(|| Tensor::<3>::stack::<4>(gates, 1)), initial_gates, empty, flows,
        }
    });
    Backward { derivatives,empty_beta }
}
