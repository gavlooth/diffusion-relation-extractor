//! Device message passing for the chain circuit: the block-gated shared transition
//! (Eq. (11), never materialised), the local-EMPTY forward recursion and the matching
//! backward recursion. A message is a `[rows, S]` tensor of log masses per state (−∞ where
//! a state has no mass) shifted to row maximum 0, with each row's log scale `[rows]`
//! beside it: state z holds e^{x[z] + scale}. Leaves, EMPTY branches and posteriors meet
//! messages by sums in log space, so a state keeps its mass however far it lies below the
//! row's largest (linear f32 spans about 87 nats; a leaf at decoding temperature 0.1 can
//! span more than that across states). Only the transfer's matrix product is linear.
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

/// Width in nats of a level of `log_product`: a factor e^x with x ∈ (−LEVEL, 0] is above
/// 2^-62, so a product of two is above 2^-124, a normal f32 (normals reach 2^(MIN_EXP − 1) =
/// 2^-126) with two binary orders to spare for rounding.
const LEVEL: f32 = ((-f32::MIN_EXP - 1) / 2) as f32 * std::f32::consts::LN_2;

/// log Σ_k e^{x[k]} along `dim` (−∞ where nothing has mass).
fn log_sum<const D: usize>(x: Tensor<D>, dim: usize) -> Tensor<D> {
    let top = finite_shift(x.clone().max_dim(dim));
    safe_log((x - top.clone()).exp().sum_dim(dim)) + top
}

/// The pieces of log Σ_v e^{a[d,q,v] + b[d,v,z]} for a `[D,Q,V]` and b `[D,V,S]`. Each side is
/// cut into levels of LEVEL nats below its largest entry, a per row q, b per column z: entry x
/// of level m enters as e^{x − (top − m·LEVEL)} ∈ (2^-62, 1] and its level's shift
/// top − m·LEVEL is kept beside it. A pair of levels (m, l) is one block of the matrix product
/// (all pairs in one batched product, levels stacked along Q and S), every term of a block is a
/// normal f32, and the blocks meet in log space. So no term is lost to f32's range however far
/// apart the potentials and the table's entries lie; one row and one column shift for the whole
/// product lost every term of a state whose values all sat more than about 87 nats below them.
struct Levels {
    /// a's levels `[D, Ma·Q, V]` and their shifts `[D, Ma·Q, 1]`.
    a: Tensor<3>,
    a_shift: Tensor<3>,
    /// b's levels `[D, V, Mb·S]` and their shifts `[D, 1, Mb·S]`.
    b: Tensor<3>,
    b_shift: Tensor<3>,
    /// The blocks' linear masses `[D, Ma·Q, Mb·S]`.
    product: Tensor<3>,
    counts: [usize; 2],
}

impl Levels {
    fn new(a: Tensor<3>, b: Tensor<3>) -> Self {
        // Each entry's level ⌊(top − x)/LEVEL⌋ (+∞ at −∞; a NaN stays in level 0 and reaches the
        // product) and its row's or column's top.
        let depth = |x: &Tensor<3>, axis: usize| {
            let top = finite_shift(x.clone().max_dim(axis));
            let depth = (top.clone() - x.clone()).div_scalar(LEVEL).floor();
            (depth.clone().mask_fill(depth.is_nan(), 0.0), top)
        };
        let ((a_depth, a_top), (b_depth, b_top)) = (depth(&a, 2), depth(&b, 1));
        let counts = if a.dims().contains(&0) || b.dims().contains(&0) { [1, 1] } else {
            let deepest = |depth: &Tensor<3>| depth.clone().mask_fill(depth.clone().is_inf(), 0.0).max();
            let deepest = Tensor::cat(vec![deepest(&a_depth), deepest(&b_depth)], 0);
            let deepest = dre_core::profile::host_readback("chain_kernels",
                || deepest.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy"));
            [deepest[0] as usize + 1, deepest[1] as usize + 1]
        };
        let levels = |x: Tensor<3>, depth: Tensor<3>, top: Tensor<3>, count: usize, stack: usize| {
            let relative = x - top.clone();
            let (factors, shifts): (Vec<_>, Vec<_>) = (0..count).map(|m| {
                let lift = m as f32 * LEVEL;
                ((relative.clone().mask_fill(depth.clone().not_equal_elem(m as f32), f32::NEG_INFINITY) + lift).exp(), top.clone() - lift)
            }).unzip();
            (Tensor::cat(factors, stack), Tensor::cat(shifts, stack))
        };
        let (a, a_shift) = levels(a, a_depth, a_top, counts[0], 1);
        let (b, b_shift) = levels(b, b_depth, b_top, counts[1], 2);
        let product = a.clone().matmul(b.clone());
        Self { a, a_shift, b, b_shift, product, counts }
    }

    /// log Σ_v e^{a + b} `[D,Q,S]`: the blocks' log masses summed over both sides' levels.
    fn total(&self) -> Tensor<3> {
        let [documents, rows, columns] = self.product.dims();
        let [a_levels, b_levels] = self.counts;
        let (q, s) = (rows / a_levels, columns / b_levels);
        let blocks = safe_log(self.product.clone()) + self.a_shift.clone() + self.b_shift.clone();
        let over_a = log_sum(blocks.reshape([documents, a_levels, q * columns]), 1);
        log_sum(over_a.reshape([documents, q, b_levels, s]), 2).reshape([documents, q, s])
    }
}

/// log Σ_v exp(a[d,q,v] + b[d,v,z]) `[D,Q,S]`, exact over f32's whole range (`Levels`).
pub(crate) fn log_product(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    Levels::new(a, b).total()
}

/// ∂/∂a `[D,Q,V]` and ∂/∂b `[D,V,S]` of Σ_{q,z} d[q,z] · log_product(a, b)[q,z]: each
/// value's share e^{a + b − log_product} of state z, weighted by d and summed. In each block
/// (m, l) the share is a's level entry times b's times e^{shifts − log_product}, at most 2^124
/// where the block has mass (its terms are within 2^-124 of its shifts and log_product holds
/// them); blocks without mass give nothing.
pub(crate) fn log_product_derivative(a: Tensor<3>, b: Tensor<3>, derivative: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let ([documents, q, v], s) = (a.dims(), b.dims()[2]);
    let levels = Levels::new(a, b);
    let [a_levels, b_levels] = levels.counts;
    let spread = |x: Tensor<3>| x.repeat_dim(1, a_levels).repeat_dim(2, b_levels);
    let empty = levels.product.clone().lower_equal_elem(0.0);
    let ratio = (spread(derivative) * (levels.a_shift.clone() + levels.b_shift.clone() - spread(levels.total())).exp())
        .mask_fill(empty, 0.0);
    let Levels { a, b, .. } = levels;
    let a_part = (a.clone() * ratio.clone().matmul(b.clone().swap_dims(1, 2))).reshape([documents, a_levels, q, v]).sum_dim(1);
    let b_part = (b * a.swap_dims(1, 2).matmul(ratio)).reshape([documents, v, b_levels, s]).sum_dim(2);
    (a_part.reshape([documents, q, v]), b_part.reshape([documents, v, s]))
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
        let [documents, groups, _] = gates.dims();
        Gated { weights: self.weights.clone(), log_gates: safe_log(gates).reshape([documents, groups * groups]),
            log_normaliser: safe_log(normaliser), groups }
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
    /// log E_d `[N,G·G]`.
    log_gates: Tensor<2>,
    /// log n_d `[N,S]`.
    log_normaliser: Tensor<2>,
    groups: usize,
}

impl Gated {
    pub fn documents(&self) -> usize { self.log_gates.dims()[0] }

    /// log Σ_z e^{a[z]} W(z,z′) E_r[g(z),g(z′)] per row of a `[rows,S]` (with `transposed`,
    /// log Σ_{z′} W(z,z′) E_r[g(z),g(z′)] e^{a[z′]}), E_r the gates of the row's document. Each
    /// source group of a is shifted to its largest entry and its gates carry that shift; each
    /// target group takes its largest gated shift. The product's gate weights are then at most
    /// one, so a term flushes only against a larger term of its own source group through W:
    /// however far apart the gates and the groups' masses lie, every target keeps the largest
    /// group's mass.
    fn log_product(&self, a: Tensor<2>, layout: &Layout, transposed: bool) -> Tensor<2> {
        let [rows, states] = a.dims();
        let (groups, width) = (self.groups, states / self.groups);
        let top = a.clone().reshape([rows, groups, width]).max_dim(2);
        let u = (a.reshape([rows, groups, width]) - finite_shift(top.clone())).exp().reshape([rows, 1, states]);
        // log E[c,h] + the source group's shift: c's for the product, h's for its transpose.
        let log_gates = layout.rows_of(self.log_gates.clone()).reshape([rows, groups, groups]);
        let (weighted, axis) = if transposed { (log_gates + top.reshape([rows, 1, groups]), 2) } else { (log_gates + top, 1) };
        let target = finite_shift(weighted.clone().max_dim(axis));
        let coefficients = (weighted - target.clone()).exp();
        let product = crate::chain_gated::gated_product(u, self.weights.clone(), coefficients, transposed).reshape([rows, states]);
        let target = target.reshape([rows, groups, 1]).expand([rows, groups, width]).reshape([rows, states]);
        safe_log(product) + target
    }

    /// A message moved by x ↦ x W_d for each row of x, d the row's document under `layout`.
    pub fn forward_message(&self, (x, scale): (Tensor<2>, Tensor<1>), layout: &Layout) -> (Tensor<2>, Tensor<1>) {
        if layout.rows == 0 { return (x, scale); }
        let normaliser = layout.rows_of(self.log_normaliser.clone());
        renormalise(self.log_product(x - normaliser, layout, false), scale)
    }

    /// A message moved by y ↦ W_d y.
    pub fn backward_message(&self, (y, scale): (Tensor<2>, Tensor<1>), layout: &Layout) -> (Tensor<2>, Tensor<1>) {
        if layout.rows == 0 { return (y, scale); }
        renormalise(self.log_product(y, layout, true) - layout.rows_of(self.log_normaliser.clone()), scale)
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

    /// Rows `[rows,W]` padded per document to `[N,P,W]` with zero rows.
    fn pad(&self, x: Tensor<2>) -> Tensor<3> {
        let width = x.dims()[1];
        match &self.owners {
            None => x.reshape([self.documents, 1, width]),
            Some((_, places)) => Tensor::<2>::zeros([self.documents * self.padded, width], &x.device())
                .select_assign(0, places.clone(), x, burn::tensor::IndexingUpdateOp::Add)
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
/// segments with a transfer between them, and adds `weight · output` to each of its
/// `targets` (weights nonnegative). Plain evidence with tuple-set constraints: rows of
/// nonnegative mass that partition the document's allowed tuples outside the excluded sets
/// (plan §A1.7), each adding 1 · output; `masks[m]` lists the values a `Leaf::Except(_, m)`
/// leaves out.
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
            targets.extend(program.targets.iter().map(|links| links.iter().map(|&(target, weight)| (target + shift, weight)).collect::<Vec<_>>()));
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
            (x_rows, scale_rows) = gated.forward_message((x_rows, scale_rows), &row_layout);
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
            (y, s) = gated.forward_message((y, s), &Layout::new(&owners, documents, &device));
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
        .flat_map(|(row, targets)| targets.iter().map(move |&(target, weight)| (row, target, weight))).collect();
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

/// The circuit's partition function per document under `inputs`; with `keep`
/// every slot's messages are retained for backward sweeps and draws.
pub(crate) fn forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    let (documents, slots) = inputs.dims();
    let device=inputs.gates.device();
    if slots==0 {return Forward {log_evidence:Tensor::zeros([documents],&device),entry:Vec::new(),alpha:Vec::new(),out:Vec::new(),relation_entry:Vec::new(),positive:Vec::new()};}
    let gated = slot_transfers(inputs, transfer);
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
        if slot > 0 { (x, scale) = gated.forward_message((x, scale), &layout); }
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
                if field < 4 { (x, scale) = gated.forward_message((x, scale), &layout); }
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
        Some(Boundary { end: (b, s), .. }) => scale + s.clone() + log_total(x + b.clone()),
        None => scale + log_total(x),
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
    /// Current slot: its gate derivative from the products `[D,G,G]` and ∂/∂n `[D,S]` (formed
    /// only with `gates`).
    direct: Option<Tensor<3>>,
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
    /// s + t − log Z per row `[rows,1]`, rows of documents `owners`: the log weight that
    /// makes a forward message and an adjoint met at one place a posterior.
    fn weight(&self, s: Tensor<1>, t: Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        let [rows] = s.dims();
        let log_z = match owners { Some(owners) => self.log_z.clone().select(0, owners.clone()), None => self.log_z.clone() };
        (s + t - log_z).reshape([rows, 1])
    }

    /// The derivative of a leaf from the message after it and the adjoint there, formed in
    /// log space before one exponential.
    fn posterior(&self, after: &(Tensor<2>, Tensor<1>), b: &Tensor<2>, s: &Tensor<1>, owners: Option<&Tensor<1, Int>>) -> Tensor<2> {
        (after.0.clone() + b.clone() + self.weight(after.1.clone(), s.clone(), owners)).exp()
    }

    fn add_leaf(&mut self, field: usize, value: Tensor<2>) {
        self.leaves[field] = Some(match self.leaves[field].take() { Some(sum) => sum + value, None => value });
    }

    /// Whether a transfer's adjoint records anything beyond the message (`transfer`); otherwise
    /// the plain adjoint gives the same message.
    fn records_transfers(&self) -> bool { self.gates || self.flows }

    /// Adjoint through x ↦ (x/n_d) (W ⊙ E_d) for rows of `layout`, recording the slot's
    /// transfer statistics; x the forward message into the transfer. A row's pair (z, z′) has
    /// posterior mass e^{a(z)} W(z,z′) E[g(z),g(z′)] e^{b(z′)}, a = x + its scale + s − log Z −
    /// log n: each side enters the products in linear space shifted to its groups' largest
    /// entries, and the shifts meet the gates per group pair in log space, as in the transfer.
    fn transfer(&mut self, gated: &Gated, layout: &Layout, owners: Option<&Tensor<1, Int>>, x: &(Tensor<2>, Tensor<1>),
        b: Tensor<2>, s: Tensor<1>) -> (Tensor<2>, Tensor<1>) {
        let moved = gated.log_product(b.clone(), layout, true);
        let normaliser = layout.rows_of(gated.log_normaliser.clone());
        if layout.rows > 0 {
            let (documents, [rows, states]) = (self.documents, b.dims());
            let (groups, width) = (self.transfer.groups, states / self.transfer.groups);
            let a = x.0.clone() + self.weight(x.1.clone(), s.clone(), owners) - normaliser.clone();
            let per_document = |rows: Tensor<2>| { let width = rows.dims()[1]; layout.pad(rows).sum_dim(1).reshape([documents, width]) };
            if self.gates {
                // ∂/∂n(z) = −(the pair masses leaving z) / n(z).
                let leaving = (a.clone() + moved.clone() - normaliser.clone()).exp();
                let normaliser = per_document(leaving).neg();
                self.normaliser = Some(match self.normaliser.take() { Some(sum) => sum + normaliser, None => normaliser });
            }
            let shifted = |v: Tensor<2>| {
                let top = v.clone().reshape([rows, groups, width]).max_dim(2);
                ((v.reshape([rows, groups, width]) - finite_shift(top.clone())).exp().reshape([rows, states]), top.reshape([rows, groups]))
            };
            let ((u, from), (v, to)) = (shifted(a), shifted(b));
            // log of each group pair's shifts `[rows,G,G]`, c the source group of the pair and h its target.
            let pair = from.reshape([rows, groups, 1]) + to.reshape([rows, 1, groups]);
            if self.gates {
                let sums = crate::chain_gated::gated_gate_derivative(u.clone().reshape([rows, 1, states]), v.clone().reshape([rows, 1, states]),
                    self.transfer.weights.clone(), groups);
                let direct = per_document((sums * pair.clone().exp()).reshape([rows, groups * groups])).reshape([documents, groups, groups]);
                self.direct = Some(match self.direct.take() { Some(sum) => sum + direct, None => direct });
            }
            if self.flows {
                // Σ_rows e^{pair + log E} u(z) v(z′) per document `[D,S,S]`: the pair masses over W. Each
                // source group c's sum is one product over the document's rows, v weighted by c's row.
                let gates = layout.rows_of(gated.log_gates.clone()).reshape([rows, groups, groups]);
                let weighted = (v.reshape([rows, 1, groups, width]) * (pair + gates).exp().reshape([rows, groups, groups, 1]))
                    .reshape([rows, groups * states]);
                let padded = layout.padded;
                let u = layout.pad(u).reshape([documents, padded, groups, width]).permute([0, 2, 3, 1]);
                let weighted = layout.pad(weighted).reshape([documents, padded, groups, states]).swap_dims(1, 2);
                let flows = u.matmul(weighted).reshape([documents, states, states]);
                self.transition = Some(match self.transition.take() { Some(sum) => sum + flows, None => flows });
            }
        }
        renormalise(moved - normaliser, s)
    }

    /// Close the current slot: its gate derivative and its leaf derivatives.
    fn close(&mut self, states: usize, device: &Device) {
        let documents = self.documents;
        let groups = self.transfer.groups;
        if self.gates {
            let mut gate = Tensor::<3>::zeros([documents, groups, groups], device);
            if let Some(direct) = self.direct.take() { gate = gate + direct; }
            if let Some(normaliser) = self.normaliser.take() { gate = gate + self.transfer.normaliser_derivative(normaliser); }
            self.slot_gates.push(gate);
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
    let (mut b, mut s) = combine(b, s, &target_links(program, &device).transposed(rows));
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
                (e, es) = weigh(e, es, leaf.clone());
                (e, es) = match (sweep.as_deref_mut(), segment_tape) {
                    (Some(sweep), Some(tape)) if sweep.records_transfers() => {
                        let first = tape.first.as_ref().expect("entries of a segment with leaves");
                        sweep.transfer(gated, &entry_layout, Some(&entry_owners), first, e, es)
                    }
                    _ => gated.backward_message((e, es), &entry_layout),
                };
            }
            if let (Some(sweep), Some(tape)) = (sweep.as_deref_mut(), segment_tape) {
                let first = tape.first.as_ref().expect("entries of a segment with leaves");
                let derivative = sweep.posterior(first, &e, &es, Some(&entry_owners));
                sweep.entries(slot, fields[0], &segment.specs[0], &program.masks, &program.endpoint_masks, derivative, &device);
            }
            (e, es) = weigh(e, es, segment.leaves[0].clone());
            let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
            (b, s) = combine(e, es, &Links::new(&links, rows, &device));
        }
        if k > 0 {
            (b, s) = match (sweep.as_deref_mut(), segment_tape) {
                (Some(sweep), Some(tape)) if sweep.records_transfers() => sweep.transfer(gated, &row_layout, Some(&row_owners), &tape.before, b, s),
                _ => gated.backward_message((b, s), &row_layout),
            };
        }
    }
    let links: Vec<(usize, usize, f32)> = program.sources.iter().enumerate().map(|(row, &source)| (row, source, 1.0)).collect();
    combine(b, s, &Links::new(&links, documents, &device))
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
/// transpose of its program (weights carried, `combine` reversed). With `differentiate` the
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
        transfer, log_z: forward.log_evidence.clone(), documents, gates, flows, classes, slots, direct: None, normaliser: None,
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
            None=>(Tensor::zeros([documents,states],&device),Tensor::zeros([documents],&device)),
        });
        empty_beta.push((output_b.clone(),output_s.clone()));
        if let Some(sweep)=sweep.as_mut() {
            let after=weigh(forward.relation_entry[slot].0.clone(),forward.relation_entry[slot].1.clone(),inputs.empty(slot));
            sweep.empty.push(sweep.posterior(&after,&output_b,&output_s,None));
        }
        let padding=inputs.padding(slot);
        let (mut b,mut s)=(output_b.clone().mask_fill(padding.clone().expand([documents,states]),f32::NEG_INFINITY),output_s.clone());
        if let Some(program) = &inputs.programs[slot] {
            let input = if slot > 0 {
                let entry = &forward.entry[slot];
                current.forward_message(entry.clone(), &own)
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
                (b, s) = weigh(b, s, leaf);
                if field > 0 {
                    (b, s) = match sweep.as_mut() {
                        Some(sweep) if sweep.records_transfers() => {
                            let before = weigh(alpha[field - 1].0.clone(), alpha[field - 1].1.clone(), inputs.leaf(slot, field - 1));
                            sweep.transfer(&current, &own, None, &before, b, s)
                        }
                        _ => current.backward_message((b, s), &own),
                    };
                }
            }
        }
        (b,s)=add_messages((b,s),weigh(output_b.clone(),output_s.clone(),inputs.empty(slot)));
        if slot > 0 {
            (b, s) = match sweep.as_mut() {
                Some(sweep) if sweep.records_transfers() => sweep.transfer(&current, &own, None, &forward.entry[slot], b, s),
                _ => current.backward_message((b, s), &own),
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
