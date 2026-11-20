//! Device message passing for the chain circuit: the block-gated shared transition
//! (Eq. (11), never materialised), the scaled forward recursion with stop nodes and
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

/// log(eᵃ + eᵇ), exact at −∞ on either or both sides.
pub(crate) fn log_add<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    let shift = finite_shift(a.clone().detach().max_pair(b.clone().detach()));
    safe_log((a - shift.clone()).exp() + (b - shift.clone()).exp()) + shift
}

/// log Σ_v exp(a[d,q,v] + b[d,v,z]) by a shifted matrix product, `[D,Q,S]`.
/// Exact for any shift; the shifts are the row maxima of each side.
pub(crate) fn log_product(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    let left = finite_shift(a.clone().detach().max_dim(2));
    let right = finite_shift(b.clone().detach().max_dim(1));
    safe_log((a - left.clone()).exp().matmul((b - right.clone()).exp())) + left + right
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
    /// W `[S,S]` (probabilities; tracked only in flow passes).
    weights: Tensor<2>,
    /// R `[S,G]`, never tracked: W is trained by Eq. (9), not by gradient.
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
        let row_group = weights.clone().detach().reshape([states, groups, width]).sum_dim(2).reshape([states, groups]);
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

/// Intrinsic ω in log space. With `fixed` the local normalisers of ρ, s and s₀
/// under their gates are detached, so ∂ log Z / ∂ log ω are the Eq. (9) flows.
#[derive(Debug, Clone)]
pub(crate) struct Intrinsic {
    pub log_transition: Tensor<2>,
    pub log_initial: Tensor<1>,
    pub log_stop: Tensor<1>,
    pub log_continue: Tensor<1>,
    pub log_stop_initial: Tensor<1>,
    pub log_continue_initial: Tensor<1>,
    pub fixed: bool,
    /// Keep gates in local normalisers but not the ω leaves used by a combined NLL/flow pass.
    pub fixed_omega: bool,
}

impl Intrinsic {
    /// From the stored parameters (log ρ, log W, stop logits), without gradient.
    pub fn from_parameters(log_initial: Tensor<1>, log_transition: Tensor<2>, stop: Tensor<1>, stop_initial: Tensor<1>) -> Self {
        let log_sigmoid = burn::tensor::activation::log_sigmoid::<1>;
        Self {
            log_transition: log_transition.detach(), log_initial: log_initial.detach(),
            log_stop: log_sigmoid(stop.clone().detach()), log_continue: log_sigmoid(stop.detach().neg()),
            log_stop_initial: log_sigmoid(stop_initial.clone().detach()), log_continue_initial: log_sigmoid(stop_initial.detach().neg()),
            fixed: false, fixed_omega: false,
        }
    }

    fn local(&self, normaliser: Tensor<1>) -> Tensor<1> { if self.fixed { normaliser.detach() } else { normaliser } }

    /// Gated stop and continue logs `[N,S]` for log-gates by state `[N,S]`.
    pub fn stop(&self, gates: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let [rows, states] = gates.dims();
        let stop = self.log_stop.clone().unsqueeze_dim::<2>(0) + gates.clone();
        let cont = self.log_continue.clone().unsqueeze_dim::<2>(0).expand([rows, states]);
        let total = if self.fixed_omega {
            log_add(self.log_stop.clone().detach().unsqueeze_dim::<2>(0) + gates.clone(),
                self.log_continue.clone().detach().unsqueeze_dim::<2>(0).expand([rows, states]))
        } else { self.local(log_add(stop.clone(), cont.clone()).reshape([rows * states])).reshape([rows, states]) };
        (stop - total.clone(), cont - total)
    }

    /// Gated slot-0 stop and continue logs `[N]` for log-gates `[N]`.
    pub fn stop_initial(&self, gates: Tensor<1>) -> (Tensor<1>, Tensor<1>) {
        let [rows] = gates.dims();
        let stop = self.log_stop_initial.clone().expand([rows]) + gates.clone();
        let cont = self.log_continue_initial.clone().expand([rows]);
        let total = if self.fixed_omega {
            log_add(self.log_stop_initial.clone().detach().expand([rows]) + gates.clone(),
                self.log_continue_initial.clone().detach().expand([rows]))
        } else { self.local(log_add(stop.clone(), cont.clone())) };
        (stop - total.clone(), cont - total)
    }

    /// Gated initial law log ρ′ `[N,S]` for log-gates by state `[N,S]`.
    pub fn initial(&self, gates: Tensor<2>) -> Tensor<2> {
        let [rows, states] = gates.dims();
        let weights = self.log_initial.clone().unsqueeze_dim::<2>(0) + gates.clone();
        let shift = finite_shift(weights.clone().detach().max_dim(1));
        let local_weights = if self.fixed_omega {
            self.log_initial.clone().detach().unsqueeze_dim::<2>(0) + gates
        } else { weights.clone() };
        let total = safe_log((local_weights.clone() - shift.clone()).exp().sum_dim(1)) + shift;
        weights - self.local(total.reshape([rows])).reshape([rows, 1]).expand([rows, states])
    }
}

/// Everything one evidence contributes to the chain of each document.
/// Slots past a document's count repeat its last slot and are never reached.
#[derive(Debug, Clone)]
pub(crate) struct ChainInputs {
    /// log leaf `[D,Q,S]` per field (zero for a hidden field without soft evidence).
    pub leaves: [Tensor<3>; 5],
    /// log END factor at boundary c `[D,Q+1]`, −∞ where stopping there is impossible.
    pub end: Tensor<2>,
    /// The soft-evidence part of `end` alone, finite everywhere.
    pub soft_end: Tensor<2>,
    /// exp of the transition log-gates `[D,Q,G,G]`.
    pub gates: Tensor<4>,
    /// stop log-gates by state `[D,Q,S]` at the boundary before slot i.
    pub stop_gates: Tensor<3>,
    /// ρ log-gates by state `[D,S]` and the s₀ log-gate `[D]`.
    pub initial_gates: Tensor<2>,
    pub stop_initial_gate: Tensor<1>,
    /// Boundary c is the document's slot count (stop forced) `[D,Q+1]`.
    pub forced: Tensor<2, Bool>,
    /// Slots whose transfer is not the plain chain (tuple-set constraints, supplied
    /// mention pairs); `None` everywhere for plain evidence.
    pub programs: Vec<Option<SlotProgram>>,
}

/// Entries of one segment of a slot: each entry belongs to a row and carries one
/// log leaf, or two log leaves with a transfer between them (an endpoint pair).
/// A row's segment output is the sum of its entries.
#[derive(Debug, Clone)]
pub(crate) struct Segment {
    pub owners: Vec<usize>,
    pub leaves: Vec<Tensor<2>>,
}

/// A slot evaluated as rows. Row r starts from input message `sources[r]` with the
/// gates of document `gates[r]`, runs the relation, subject-pair and object-pair
/// segments with a transfer between them, and adds `sign · output` to each of its
/// `targets`. Plain evidence with tuple-set constraints: one row per document (+1)
/// and one per excluded set (−1), i.e. M(F) − Σ M(X) (plan §A1.7).
#[derive(Debug, Clone)]
pub(crate) struct SlotProgram {
    pub sources: Vec<usize>,
    pub gates: Vec<usize>,
    pub segments: [Segment; 3],
    pub targets: Vec<Vec<(usize, f32)>>,
    pub outputs: usize,
}

/// Multiply rows by exp(leaf) with a per-row shift carried into the scale.
pub(crate) fn weigh(x: Tensor<2>, scale: Tensor<1>, leaf: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    let [rows, _] = x.dims();
    let shift = finite_shift(leaf.clone().detach().max_dim(1));
    renormalise(x * (leaf - shift.clone()).exp(), scale + shift.reshape([rows]))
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
}

/// Σ sign · y_r into the outputs on a common per-output scale (the largest contributing
/// scale, a device maximum); negative roundoff is clamped to zero.
pub(crate) fn combine(y: Tensor<2>, scale: Tensor<1>, links: &Links) -> (Tensor<2>, Tensor<1>) {
    let device = y.device();
    let states = y.dims()[1];
    if links.count == 0 {
        return (Tensor::zeros([links.outputs, states], &device), Tensor::full([links.outputs], f32::NEG_INFINITY, &device));
    }
    let scale = scale.select(0, links.from.clone());
    let top = Tensor::<1>::full([links.outputs], f32::NEG_INFINITY, &device)
        .select_assign(0, links.to.clone(), scale.clone().detach(), burn::tensor::IndexingUpdateOp::Max);
    let shift = finite_shift(top.clone()).select(0, links.to.clone());
    let factor = (scale - shift).exp().reshape([links.count, 1]) * links.sign.clone();
    let x = Tensor::<2>::zeros([links.outputs, states], &device)
        .select_assign(0, links.to.clone(), y.select(0, links.from.clone()) * factor, burn::tensor::IndexingUpdateOp::Add).clamp_min(0.0);
    renormalise(x, top)
}

/// Every row's message after o₁ `[rows,S]` with its scale.
pub(crate) fn program_rows(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &Gated) -> (Tensor<2>, Tensor<1>) {
    let device = x.device();
    let rows = program.sources.len();
    let documents = gated.documents();
    let index = |list: &[usize]| crate::plan::int(list.iter().map(|&d| d as i32).collect(), [list.len()], &device);
    let sources = index(&program.sources);
    let (mut x_rows, mut scale_rows) = (x.select(0, sources.clone()), scale.select(0, sources));
    let row_layout = Layout::new(&program.gates, documents, &device);
    for (k, segment) in program.segments.iter().enumerate() {
        if k > 0 {
            (x_rows, scale_rows) = renormalise(gated.forward(x_rows, &row_layout), scale_rows);
        }
        let links: Vec<(usize, usize, f32)> = segment.owners.iter().enumerate().map(|(entry, &owner)| (entry, owner, 1.0)).collect();
        let links = Links::new(&links, rows, &device);
        if segment.owners.is_empty() { (x_rows, scale_rows) = combine(x_rows, scale_rows, &links); continue; }
        let entries = index(&segment.owners);
        let (mut y, mut s) = weigh(x_rows.clone().select(0, entries.clone()), scale_rows.clone().select(0, entries),
            segment.leaves[0].clone());
        if let Some(second) = segment.leaves.get(1) {
            let owners: Vec<usize> = segment.owners.iter().map(|&row| program.gates[row]).collect();
            (y, s) = renormalise(gated.forward(y, &Layout::new(&owners, documents, &device)), s);
            (y, s) = weigh(y, s, second.clone());
        }
        (x_rows, scale_rows) = combine(y, s, &links);
    }
    (x_rows, scale_rows)
}

/// One slot of a program: input messages at R to the outputs after o₁.
pub(crate) fn slot_program(program: &SlotProgram, x: Tensor<2>, scale: Tensor<1>, gated: &Gated) -> (Tensor<2>, Tensor<1>) {
    if program.sources.is_empty() {
        let (device, states) = (x.device(), x.dims()[1]);
        return (Tensor::zeros([program.outputs, states], &device), Tensor::full([program.outputs], f32::NEG_INFINITY, &device));
    }
    let (y, s) = program_rows(program, x, scale, gated);
    let links: Vec<(usize, usize, f32)> = program.targets.iter().enumerate()
        .flat_map(|(row, targets)| targets.iter().map(move |&(target, sign)| (row, target, sign))).collect();
    let device = y.device();
    combine(y, s, &Links::new(&links, program.outputs, &device))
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
    pub fn boundary_end(&self, boundary: usize) -> Tensor<1> { Self::slot::<2, 1>(&self.end, boundary) }

    /// Gated stop / continue logs at boundary c ≥ 1, forced stop where c is the count.
    pub fn stop(&self, intrinsic: &Intrinsic, boundary: usize) -> (Tensor<2>, Tensor<2>) {
        let (documents, slots) = self.dims();
        let states = self.leaves[0].dims()[2];
        let device = self.end.device();
        if boundary >= slots {
            return (Tensor::zeros([documents, states], &device), Tensor::full([documents, states], f32::NEG_INFINITY, &device));
        }
        let forced = self.forced.clone().slice([0..documents, boundary..boundary + 1]).expand([documents, states]);
        let (stop, cont) = intrinsic.stop(Self::slot::<3, 2>(&self.stop_gates, boundary));
        (stop.mask_fill(forced.clone(), 0.0), cont.mask_fill(forced, f32::NEG_INFINITY))
    }
}

/// Scaled forward messages. `alpha[p]` is the message at position p = 5i + f before
/// that position's leaf; `out[i]` the message after slot i's last leaf.
#[derive(Debug, Clone)]
pub(crate) struct Forward {
    pub log_evidence: Tensor<1>,
    pub alpha: Vec<(Tensor<2>, Tensor<1>)>,
    pub out: Vec<(Tensor<2>, Tensor<1>)>,
    /// log mass of stopping at boundary c before its END factor `[D]`, c = 0..=Q.
    pub stops: Vec<Tensor<1>>,
}

/// The circuit's partition function per document under `inputs`; with `keep`
/// every message is retained for backward passes and draws.
pub(crate) fn forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    let (documents, slots) = inputs.dims();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, transfer.states]);
    let gated = |slot: usize| transfer.gated(inputs.gate(slot), normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, transfer.states]));
    let (stop0, cont0) = intrinsic.stop_initial(inputs.stop_initial_gate.clone());
    let mut total = stop0.clone() + inputs.boundary_end(0);
    let mut stops = vec![stop0];
    let (mut x, mut scale) = renormalise(intrinsic.initial(inputs.initial_gates.clone()).exp(), cont0);
    let (mut alpha, mut out) = (Vec::new(), Vec::new());
    for slot in 0..slots {
        let gated = gated(slot);
        let layout = Layout::own(documents);
        if slot > 0 { (x, scale) = renormalise(gated.forward(x, &layout), scale); }
        if let Some(program) = &inputs.programs[slot] {
            assert!(!keep, "per-position messages exist only for plain evidence");
            (x, scale) = slot_program(program, x, scale, &gated);
        } else {
            for field in 0..5 {
                if keep { alpha.push((x.clone(), scale.clone())); }
                (x, scale) = weigh(x, scale, inputs.leaf(slot, field));
                if field < 4 { (x, scale) = renormalise(gated.forward(x, &layout), scale); }
            }
        }
        if keep { out.push((x.clone(), scale.clone())); }
        let (stop, cont) = inputs.stop(intrinsic, slot + 1);
        let stopped = scale.clone() + safe_log((x.clone() * stop.exp()).sum_dim(1).reshape([documents]));
        total = log_add(total, stopped.clone() + inputs.boundary_end(slot + 1));
        stops.push(stopped);
        x = x * cont.exp();
    }
    Forward { log_evidence: total, alpha, out, stops }
}

/// Scaled backward messages: `beta[p]` is the mass of everything after p given its state.
pub(crate) fn backward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer) -> Vec<(Tensor<2>, Tensor<1>)> {
    let (documents, slots) = inputs.dims();
    assert!(inputs.programs.iter().all(Option::is_none), "backward messages exist only for plain evidence");
    let states = transfer.states;
    let device = inputs.end.device();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, states]);
    let gated = |slot: usize| transfer.gated(inputs.gate(slot), normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]));
    let mut beta = vec![(Tensor::<2>::zeros([documents, states], &device), Tensor::<1>::zeros([documents], &device)); 5 * slots];
    let mut next: Option<(Tensor<2>, Tensor<1>)> = None;
    for slot in (0..slots).rev() {
        let current = gated(slot);
        let (stop, cont) = inputs.stop(intrinsic, slot + 1);
        let end = inputs.boundary_end(slot + 1);
        let (b, s) = match next.take() {
            None => (stop.exp(), end),
            Some((y, scale_y)) => {
                let shift = finite_shift(end.clone().max_pair(scale_y.clone()));
                let stopped = stop.exp() * (end - shift.clone()).exp().reshape([documents, 1]);
                let carried = cont.exp() * gated(slot + 1).backward(y, &Layout::own(documents))
                    * (scale_y - shift.clone()).exp().reshape([documents, 1]);
                (stopped + carried, shift)
            }
        };
        let (mut b, mut s) = renormalise(b, s);
        let layout = Layout::own(documents);
        for field in (0..5).rev() {
            beta[5 * slot + field] = (b.clone(), s.clone());
            let leaf = inputs.leaf(slot, field);
            let shift = finite_shift(leaf.clone().max_dim(1));
            let y = b * (leaf - shift.clone()).exp();
            let scale_y = s + shift.reshape([documents]);
            if field == 0 {
                next = Some((y, scale_y));
                b = Tensor::zeros([documents, states], &device);
                s = Tensor::zeros([documents], &device);
            } else {
                (b, s) = renormalise(current.backward(y, &layout), scale_y);
            }
        }
    }
    beta
}
