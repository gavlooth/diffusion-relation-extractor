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

/// The shared transition W with per-row Eq. (11) block gates.
/// W_i(z,z′) = W(z,z′) E_i[g(z),g(z′)] / n_i(z), n_i(z) = Σ_c E_i[g(z),c] R(z,c),
/// R(z,c) = Σ_{z′∈c} W(z,z′). Cost per row S² + S·G.
#[derive(Debug, Clone)]
pub(crate) struct Transfer {
    /// W rows grouped `[G,b,S]` (probabilities; tracked only in flow passes).
    blocks: Tensor<3>,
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
        let w = log_transition.exp();
        let row_group = w.clone().detach().reshape([states, groups, width]).sum_dim(2).reshape([states, groups]);
        Self { blocks: w.reshape([groups, width, states]), row_group, groups, width, states }
    }

    /// n(z) for gates `[N,G,G]` (exp of the log-gates), `[N,S]`.
    pub fn normaliser(&self, gates: Tensor<3>) -> Tensor<2> {
        let [rows, groups, _] = gates.dims();
        let by_state = gates.unsqueeze_dim::<4>(2).expand([rows, groups, self.width, groups])
            .reshape([rows, self.states, groups]);
        (by_state * self.row_group.clone().unsqueeze_dim::<3>(0)).sum_dim(2).reshape([rows, self.states])
    }

    /// E[g, group(z′)] `[N,G,S]`.
    fn columns(&self, gates: Tensor<3>) -> Tensor<3> {
        let [rows, groups, _] = gates.dims();
        gates.unsqueeze_dim::<4>(3).expand([rows, groups, groups, self.width]).reshape([rows, groups, self.states])
    }

    /// x W_i, rows `[N,S]`.
    pub fn forward(&self, x: Tensor<2>, gates: Tensor<3>, normaliser: Tensor<2>) -> Tensor<2> {
        let [rows, states] = x.dims();
        let u = (x / normaliser).reshape([rows, self.groups, self.width]).swap_dims(0, 1);
        let mixed = u.matmul(self.blocks.clone()).swap_dims(0, 1);
        (mixed * self.columns(gates)).sum_dim(1).reshape([rows, states])
    }

    /// W_i y, rows `[N,S]`.
    pub fn backward(&self, y: Tensor<2>, gates: Tensor<3>, normaliser: Tensor<2>) -> Tensor<2> {
        let [rows, states] = y.dims();
        let weighted = self.columns(gates) * y.unsqueeze_dim::<3>(1);
        let back = self.blocks.clone().matmul(weighted.permute([1, 2, 0]));
        back.permute([2, 0, 1]).reshape([rows, states]) / normaliser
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
}

impl Intrinsic {
    /// From the stored parameters (log ρ, log W, stop logits), without gradient.
    pub fn from_parameters(log_initial: Tensor<1>, log_transition: Tensor<2>, stop: Tensor<1>, stop_initial: Tensor<1>) -> Self {
        let log_sigmoid = burn::tensor::activation::log_sigmoid::<1>;
        Self {
            log_transition: log_transition.detach(), log_initial: log_initial.detach(),
            log_stop: log_sigmoid(stop.clone().detach()), log_continue: log_sigmoid(stop.detach().neg()),
            log_stop_initial: log_sigmoid(stop_initial.clone().detach()), log_continue_initial: log_sigmoid(stop_initial.detach().neg()),
            fixed: false,
        }
    }

    fn local(&self, normaliser: Tensor<1>) -> Tensor<1> { if self.fixed { normaliser.detach() } else { normaliser } }

    /// Gated stop and continue logs `[N,S]` for log-gates by state `[N,S]`.
    pub fn stop(&self, gates: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let [rows, states] = gates.dims();
        let stop = self.log_stop.clone().unsqueeze_dim::<2>(0) + gates;
        let cont = self.log_continue.clone().unsqueeze_dim::<2>(0).expand([rows, states]);
        let total = self.local(log_add(stop.clone(), cont.clone()).reshape([rows * states])).reshape([rows, states]);
        (stop - total.clone(), cont - total)
    }

    /// Gated slot-0 stop and continue logs `[N]` for log-gates `[N]`.
    pub fn stop_initial(&self, gates: Tensor<1>) -> (Tensor<1>, Tensor<1>) {
        let [rows] = gates.dims();
        let stop = self.log_stop_initial.clone().expand([rows]) + gates;
        let cont = self.log_continue_initial.clone().expand([rows]);
        let total = self.local(log_add(stop.clone(), cont.clone()));
        (stop - total.clone(), cont - total)
    }

    /// Gated initial law log ρ′ `[N,S]` for log-gates by state `[N,S]`.
    pub fn initial(&self, gates: Tensor<2>) -> Tensor<2> {
        let [rows, states] = gates.dims();
        let weights = self.log_initial.clone().unsqueeze_dim::<2>(0) + gates;
        let shift = finite_shift(weights.clone().detach().max_dim(1));
        let total = safe_log((weights.clone() - shift.clone()).exp().sum_dim(1)) + shift;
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
    let states = transfer.states;
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, states]);
    let normaliser = |slot: usize| normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]);
    let (stop0, cont0) = intrinsic.stop_initial(inputs.stop_initial_gate.clone());
    let mut total = stop0.clone() + inputs.boundary_end(0);
    let mut stops = vec![stop0];
    let (mut x, mut scale) = renormalise(intrinsic.initial(inputs.initial_gates.clone()).exp(), cont0);
    let (mut alpha, mut out) = (Vec::new(), Vec::new());
    for slot in 0..slots {
        let (gates, n) = (inputs.gate(slot), normaliser(slot));
        if slot > 0 {
            x = transfer.forward(x, gates.clone(), n.clone());
            (x, scale) = renormalise(x, scale);
        }
        for field in 0..5 {
            if keep { alpha.push((x.clone(), scale.clone())); }
            let leaf = inputs.leaf(slot, field);
            let shift = finite_shift(leaf.clone().detach().max_dim(1));
            x = x * (leaf - shift.clone()).exp();
            scale = scale + shift.reshape([documents]);
            if field < 4 { x = transfer.forward(x, gates.clone(), n.clone()); }
            (x, scale) = renormalise(x, scale);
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

/// Scaled backward messages: `beta[p]` is the mass of everything after position p
/// given its state, excluding p's own leaf, so α_p ∘ ℓ_p ∘ β_p is the state posterior
/// and α_p ∘ β_p the leave-one-out weight of position p.
pub(crate) fn backward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer) -> Vec<(Tensor<2>, Tensor<1>)> {
    let (documents, slots) = inputs.dims();
    let states = transfer.states;
    let device = inputs.end.device();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, states]);
    let normaliser = |slot: usize| normalisers.clone().slice([0..documents, slot..slot + 1]).reshape([documents, states]);
    let mut beta = vec![(Tensor::<2>::zeros([documents, states], &device), Tensor::<1>::zeros([documents], &device)); 5 * slots];
    // y = ℓ ∘ β of the position after the current one, with its scale; none after the last slot.
    let mut next: Option<(Tensor<2>, Tensor<1>)> = None;
    for slot in (0..slots).rev() {
        let (gates, n) = (inputs.gate(slot), normaliser(slot));
        // β at o₁ of this slot: stop at boundary slot + 1, or continue into the next slot's R.
        let (stop, cont) = inputs.stop(intrinsic, slot + 1);
        let end = inputs.boundary_end(slot + 1);
        let (b, s) = match next.take() {
            None => (stop.exp(), end),
            Some((y, scale_y)) => {
                let shift = finite_shift(end.clone().max_pair(scale_y.clone()));
                let stopped = stop.exp() * (end - shift.clone()).exp().reshape([documents, 1]);
                let carried = cont.exp() * transfer.backward(y, inputs.gate(slot + 1), normaliser(slot + 1))
                    * (scale_y - shift.clone()).exp().reshape([documents, 1]);
                (stopped + carried, shift)
            }
        };
        let (mut b, mut s) = renormalise(b, s);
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
                (b, s) = renormalise(transfer.backward(y, gates.clone(), n.clone()), scale_y);
            }
        }
    }
    beta
}
