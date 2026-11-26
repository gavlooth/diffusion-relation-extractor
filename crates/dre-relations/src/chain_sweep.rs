//! The forward sweep of plain slots (`chain_kernels::forward` for inputs without slot programs
//! or boundary) with the S×S work kept as batched matrix products and the small per-slot work
//! fused: each of a slot's five transfers is one group-wise product U[c] = u_c W_c `[G,D,S]` over
//! every row at once, followed by ONE row-parallel step (`SweepOps::sweep_step`) that forms
//! y = Σ_c E[c, g(z′)] U[c, z′], renormalises, weighs the next field's leaf (shift, exp, sum),
//! divides by the next transfer's normaliser and, at the slot's last field, adds the EMPTY branch
//! and restores padded slots. A slot is ten launches instead of about 250 tensor operations.
//!
//! The step's state `[3,D,S+1]` holds, per row, the current message, the slot's relation entry
//! and the slot's original message, each followed by its log scale. Its outputs are the next
//! state, the next product's input u = x/n as `[G,D,b]` (S = G·b) and the messages `Forward`
//! keeps `[4,D,S+1]`: the relation entry (field 0), the message before the field's leaf, the
//! positive branch and the slot's output (field 4).
use burn::backend::{Backend, TensorMetadata, backend_extension, fusion::custom::TensorSpec,
    ops::FloatTensorOps, tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
#[cfg(any(test, feature = "cpu-oracle"))]
use burn::backend::{DispatchKindConversion, DispatchTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;

use crate::chain_kernels::{ChainInputs, Forward, Intrinsic, Transfer, renormalise, safe_log};
#[cfg(any(test, feature = "cpu-oracle"))]
use crate::chain_kernels::{add_messages, weigh};

/// Rows of the kept output: relation entry, before the field's leaf, positive branch, slot output.
const KEPT: usize = 4;

#[allow(clippy::too_many_arguments)]
fn step_meta(_partial: &TensorSpec, state: &TensorSpec, gates: &TensorSpec, _normalisers: &TensorSpec, _leaves: &TensorSpec,
    _empty: &TensorSpec, _padded: &TensorSpec, _slot: &usize, _field: &usize, _start: &bool) -> (TensorSpec, TensorSpec, TensorSpec) {
    let [documents, width] = [state.shape[1], state.shape[2]];
    let (states, groups) = (width - 1, gates.shape[2]);
    (TensorSpec::new(Shape::new([3, documents, width]), DType::F32),
        TensorSpec::new(Shape::new([groups, documents, states / groups]), DType::F32),
        TensorSpec::new(Shape::new([KEPT, documents, width]), DType::F32))
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
trait SweepOps: Backend {
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = step_meta)]
    fn sweep_step(partial: FloatTensor<Self>, state: FloatTensor<Self>, gates: FloatTensor<Self>, normalisers: FloatTensor<Self>,
        leaves: FloatTensor<Self>, empty: FloatTensor<Self>, padded: FloatTensor<Self>, slot: usize, field: usize, start: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

/// One step of row d (one workgroup per row; lane z holds states z, z + T, …).
#[cube(launch)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn step_kernel(partial: &View<f32>, state: &View<f32>, gates: &View<f32>, normalisers: &View<f32>, leaves: &View<f32>,
    empty: &View<f32>, padded: &View<f32>, next: &mut View<f32>, product: &mut View<f32>, kept: &mut View<f32>,
    q: usize, field: usize, start: u32,
    #[comptime] states: usize, #[comptime] groups: usize, #[comptime] threads: usize) {
    let lane = UNIT_POS as usize;
    let d = CUBE_POS as usize;
    let slots = leaves.shape(2);
    let width = states / groups;
    let n0 = next.stride(0);
    let n1 = next.stride(1);
    let n2 = next.stride(2);
    let k0 = kept.stride(0);
    let k1 = kept.stride(1);
    let k2 = kept.stride(2);
    let p0 = product.stride(0);
    let p1 = product.stride(1);
    let p2 = product.stride(2);
    let s0 = state.stride(0);
    let s1 = state.stride(1);
    let s2 = state.stride(2);
    let mut x = Shared::<[f32]>::new_slice(states);
    let mut e = Shared::<[f32]>::new_slice(states);
    let mut red = Shared::<[f32]>::new_slice(threads);
    let zero = 0.0f32.runtime();
    let negative_infinity = f32::ln(zero);
    let tiny = f32::new(1.1754944e-38f32);
    let mut sx = state[d * s1 + states * s2];
    let mut sr = state[s0 + d * s1 + states * s2];
    let mut so = state[2 * s0 + d * s1 + states * s2];
    // x: the start message, or the gate-weighted sum of the product, renormalised.
    let mut z = lane;
    while z < states {
        if start == 1 { x[z] = state[d * s1 + z * s2]; }
        else {
            let h = z / width;
            let mut total = zero;
            let mut c = 0usize.runtime();
            while c < groups {
                total += gates[d * gates.stride(0) + q * gates.stride(1) + c * gates.stride(2) + h * gates.stride(3)]
                    * partial[c * partial.stride(0) + d * partial.stride(1) + z * partial.stride(2)];
                c += 1;
            }
            x[z] = total;
        }
        z += threads;
    }
    sync_cube();
    if start == 0 {
        let mut sum = zero;
        z = lane;
        while z < states { sum += x[z]; z += threads; }
        red[lane] = sum;
        sync_cube();
        let mut stride = (threads / 2).runtime();
        while stride > 0 { if lane < stride { red[lane] += red[lane + stride]; } sync_cube(); stride /= 2; }
        let total = red[0];
        sync_cube();
        let divisor = f32::max(total, tiny);
        let mut log_total = negative_infinity;
        if total > zero { log_total = f32::ln(divisor); }
        z = lane;
        while z < states { x[z] = x[z] / divisor; z += threads; }
        sx = sx + log_total;
        sync_cube();
    }
    // The relation entry (field 0) and, at the start, the slot's original message; the message
    // before this field's leaf.
    z = lane;
    while z < states {
        if field == 0 { next[n0 + d * n1 + z * n2] = x[z]; kept[d * k1 + z * k2] = x[z]; }
        else { next[n0 + d * n1 + z * n2] = state[s0 + d * s1 + z * s2]; }
        if start == 1 { next[2 * n0 + d * n1 + z * n2] = x[z]; } else { next[2 * n0 + d * n1 + z * n2] = state[2 * s0 + d * s1 + z * s2]; }
        kept[k0 + d * k1 + z * k2] = x[z];
        z += threads;
    }
    if field == 0 { sr = sx; }
    if start == 1 { so = sx; }
    if lane == 0 {
        if field == 0 { kept[d * k1 + states * k2] = sx; }
        kept[k0 + d * k1 + states * k2] = sx;
    }
    sync_cube();
    // Weigh by the field's leaf, then (field 4) the EMPTY branch from the relation entry.
    let mut branch = 0usize.runtime();
    let mut branches = 1usize.runtime();
    if field == 4 { branches = 2; }
    while branch < branches {
        let mut top = negative_infinity;
        z = lane;
        while z < states {
            let mut leaf = zero;
            if branch == 0 { leaf = leaves[field * leaves.stride(0) + d * leaves.stride(1) + q * leaves.stride(2) + z * leaves.stride(3)]; }
            else { leaf = empty[d * empty.stride(0) + q * empty.stride(1) + z * empty.stride(2)]; }
            top = f32::max(top, leaf);
            z += threads;
        }
        red[lane] = top;
        sync_cube();
        let mut stride = (threads / 2).runtime();
        while stride > 0 { if lane < stride { red[lane] = f32::max(red[lane], red[lane + stride]); } sync_cube(); stride /= 2; }
        top = red[0];
        sync_cube();
        let mut shift = zero;
        if !f32::is_inf(top) { shift = top; }
        let mut sum = zero;
        z = lane;
        while z < states {
            if branch == 0 {
                let leaf = leaves[field * leaves.stride(0) + d * leaves.stride(1) + q * leaves.stride(2) + z * leaves.stride(3)];
                x[z] = x[z] * f32::exp(leaf - shift);
                sum += x[z];
            } else {
                let leaf = empty[d * empty.stride(0) + q * empty.stride(1) + z * empty.stride(2)];
                e[z] = next[n0 + d * n1 + z * n2] * f32::exp(leaf - shift);
                sum += e[z];
            }
            z += threads;
        }
        red[lane] = sum;
        sync_cube();
        stride = threads / 2;
        while stride > 0 { if lane < stride { red[lane] += red[lane + stride]; } sync_cube(); stride /= 2; }
        let total = red[0];
        sync_cube();
        let divisor = f32::max(total, tiny);
        let mut log_total = negative_infinity;
        if total > zero { log_total = f32::ln(divisor); }
        z = lane;
        while z < states { if branch == 0 { x[z] = x[z] / divisor; } else { e[z] = e[z] / divisor; } z += threads; }
        if branch == 0 { sx = sx + shift + log_total; } else { sr = sr + shift + log_total; }
        sync_cube();
        branch += 1;
    }
    if field == 4 {
        // The positive branch; then both branches on their common scale, padding, the output.
        z = lane;
        while z < states { kept[2 * k0 + d * k1 + z * k2] = x[z]; z += threads; }
        if lane == 0 { kept[2 * k0 + d * k1 + states * k2] = sx; }
        let mut common = f32::max(sx, sr);
        if f32::is_inf(common) { common = zero; }
        let mut sum = zero;
        z = lane;
        while z < states { x[z] = x[z] * f32::exp(sx - common) + e[z] * f32::exp(sr - common); sum += x[z]; z += threads; }
        red[lane] = sum;
        sync_cube();
        let mut stride = (threads / 2).runtime();
        while stride > 0 { if lane < stride { red[lane] += red[lane + stride]; } sync_cube(); stride /= 2; }
        let total = red[0];
        sync_cube();
        let divisor = f32::max(total, tiny);
        let mut log_total = negative_infinity;
        if total > zero { log_total = f32::ln(divisor); }
        sx = common + log_total;
        let pad = padded[d * padded.stride(0) + q * padded.stride(1)] > 0.5f32;
        z = lane;
        while z < states {
            x[z] = x[z] / divisor;
            if pad { x[z] = next[2 * n0 + d * n1 + z * n2]; }
            kept[3 * k0 + d * k1 + z * k2] = x[z];
            // The output is the next slot's original message.
            next[2 * n0 + d * n1 + z * n2] = x[z];
            z += threads;
        }
        if pad { sx = so; }
        so = sx;
        if lane == 0 { kept[3 * k0 + d * k1 + states * k2] = sx; }
        sync_cube();
    }
    // The next product's input: x / n of this slot's next transfer, or of the next slot's first.
    let mut target = q;
    if field == 4 { target = q + 1; }
    if target < slots {
        z = lane;
        while z < states {
            let n = normalisers[d * normalisers.stride(0) + target * normalisers.stride(1) + z * normalisers.stride(2)];
            product[(z / width) * p0 + d * p1 + (z % width) * p2] = x[z] / n;
            z += threads;
        }
    }
    z = lane;
    while z < states { next[d * n1 + z * n2] = x[z]; z += threads; }
    if lane == 0 {
        next[d * n1 + states * n2] = sx;
        next[n0 + d * n1 + states * n2] = sr;
        next[2 * n0 + d * n1 + states * n2] = so;
    }
}

impl SweepOps for CubeBackend {
    fn sweep_step(partial: CubeTensor, state: CubeTensor, gates: CubeTensor, normalisers: CubeTensor, leaves: CubeTensor,
        empty: CubeTensor, padded: CubeTensor, slot: usize, field: usize, start: bool) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [_, documents, width] = state.shape().dims::<3>();
        let (states, groups) = (width - 1, gates.shape()[2]);
        let device = state.device.clone();
        let next = Self::float_empty(Shape::new([3, documents, width]), &device, burn::tensor::FloatDType::F32);
        let product = Self::float_empty(Shape::new([groups, documents, states / groups]), &device, burn::tensor::FloatDType::F32);
        let kept = Self::float_empty(Shape::new([KEPT, documents, width]), &device, burn::tensor::FloatDType::F32);
        if documents == 0 { return (next, product, kept); }
        let threads = states.next_power_of_two().clamp(32, 1024);
        let client = state.client.clone();
        step_kernel::launch(&client, CubeCount::Static(documents as u32, 1, 1), CubeDim::new_1d(threads as u32),
            partial.into_tensor_arg(), state.into_tensor_arg(), gates.into_tensor_arg(), normalisers.into_tensor_arg(),
            leaves.into_tensor_arg(), empty.into_tensor_arg(), padded.into_tensor_arg(), next.clone().into_tensor_arg(),
            product.clone().into_tensor_arg(), kept.clone().into_tensor_arg(), slot, field, u32::from(start), states, groups, threads);
        (next, product, kept)
    }
}

/// The CPU oracle: the same step with `chain_kernels`' tensor operations.
#[cfg(any(test, feature = "cpu-oracle"))]
impl SweepOps for burn::backend::NdArray {
    fn sweep_step(partial: FloatTensor<Self>, state: FloatTensor<Self>, gates: FloatTensor<Self>, normalisers: FloatTensor<Self>,
        leaves: FloatTensor<Self>, empty: FloatTensor<Self>, padded: FloatTensor<Self>, slot: usize, field: usize, start: bool)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        reference::<Self>(partial, state, gates, normalisers, leaves, empty, padded, slot, field, start)
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
#[allow(clippy::too_many_arguments)]
fn reference<B: Backend>(partial: FloatTensor<B>, state: FloatTensor<B>, gates: FloatTensor<B>, normalisers: FloatTensor<B>,
    leaves: FloatTensor<B>, empty: FloatTensor<B>, padded: FloatTensor<B>, q: usize, field: usize, start: bool)
    -> (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>) where DispatchTensor: DispatchKindConversion<B> {
    let state = Tensor::<3>::from_primitive::<B>(state);
    let (gates, normalisers) = (Tensor::<4>::from_primitive::<B>(gates), Tensor::<3>::from_primitive::<B>(normalisers));
    let (leaves, empty, padded) = (Tensor::<4>::from_primitive::<B>(leaves), Tensor::<3>::from_primitive::<B>(empty), Tensor::<2>::from_primitive::<B>(padded));
    let [_, documents, width] = state.dims();
    let (states, groups, slots) = (width - 1, gates.dims()[2], leaves.dims()[2]);
    let block = states / groups;
    let row = |k: usize| { let r = state.clone().slice([k..k + 1, 0..documents, 0..width]).reshape([documents, width]);
        (r.clone().slice([0..documents, 0..states]), r.slice([0..documents, states..width]).reshape([documents])) };
    let at = |tensor: &Tensor<3>, slot: usize| tensor.clone().slice([0..documents, slot..slot + 1, 0..states]).reshape([documents, states]);
    let (mut x, mut scale) = if start { row(0) } else {
        let partial = Tensor::<3>::from_primitive::<B>(partial).reshape([groups, documents, groups, block]);
        let gate = gates.clone().slice([0..documents, q..q + 1, 0..groups, 0..groups]).reshape([documents, groups, groups])
            .swap_dims(0, 1).reshape([groups, documents, groups, 1]);
        renormalise((partial * gate).sum_dim(0).reshape([documents, states]), row(0).1)
    };
    let relation = if field == 0 { (x.clone(), scale.clone()) } else { row(1) };
    let original = if start { (x.clone(), scale.clone()) } else { row(2) };
    let pack = |(x, s): &(Tensor<2>, Tensor<1>)| Tensor::cat(vec![x.clone(), s.clone().reshape([documents, 1])], 1).reshape([1, documents, width]);
    let mut kept = vec![pack(&relation), pack(&(x.clone(), scale.clone()))];
    (x, scale) = weigh(x, scale, leaves.clone().slice([field..field + 1, 0..documents, q..q + 1, 0..states]).reshape([documents, states]));
    let mut original_next = original.clone();
    let mut relation_next = relation.clone();
    if field == 4 {
        kept.push(pack(&(x.clone(), scale.clone())));
        let branch = weigh(relation.0.clone(), relation.1.clone(), at(&empty, q));
        relation_next = (relation.0.clone(), branch.1.clone());
        (x, scale) = add_messages((x, scale), branch);
        let padding = padded.clone().slice([0..documents, q..q + 1]).greater_elem(0.5);
        x = x.mask_where(padding.clone().expand([documents, states]), original.0.clone());
        scale = scale.mask_where(padding.reshape([documents]), original.1.clone());
        kept.push(pack(&(x.clone(), scale.clone())));
        original_next = (x.clone(), scale.clone());
    } else {
        kept.push(pack(&(x.clone(), scale.clone())));
        kept.push(pack(&(x.clone(), scale.clone())));
    }
    let target = if field == 4 { q + 1 } else { q };
    let product = if target < slots { (x.clone() / at(&normalisers, target)).reshape([documents, groups, block]).swap_dims(0, 1) }
        else { Tensor::zeros([groups, documents, block], &x.device()) };
    let next = Tensor::cat(vec![pack(&(x, scale)), pack(&relation_next), pack(&original_next)], 0);
    let primitive = |tensor: Tensor<3>| tensor.try_into_primitive::<B>().expect("a plain-device tensor of the operation's backend");
    (primitive(next), primitive(product), primitive(Tensor::cat(kept, 0)))
}

/// `chain_kernels::forward` of plain inputs (no slot programs, no boundary): per slot five
/// group-wise products and five steps; with `keep` the messages `Forward` keeps.
pub(crate) fn stepped_forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> Forward {
    assert!(inputs.programs.iter().all(Option::is_none) && inputs.boundary.is_none(), "the stepped sweep takes plain slots only");
    let (documents, slots) = inputs.dims();
    let (states, groups) = (transfer.states, transfer.groups);
    let device = inputs.gates.device();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, groups, groups])).reshape([documents, slots, states]);
    let (x, scale) = renormalise(intrinsic.initial(inputs.initial_gates.clone()).exp(), Tensor::zeros([documents], &device));
    let start = (x, scale);
    let packed = Tensor::cat(vec![start.0.clone(), start.1.clone().reshape([documents, 1])], 1).reshape([1, documents, states + 1]);
    let mut state = Tensor::cat(vec![packed.clone(), packed.clone(), packed], 0);
    let weights = intrinsic.log_transition.clone().exp().reshape([groups, states / groups, states]);
    let leaves = Tensor::stack::<4>(inputs.leaves.to_vec(), 0);
    let padded = inputs.padded.clone().reshape([documents, slots]).float();
    let unused = Tensor::<3>::zeros([1, 1, 1], &device);
    let mut product = Tensor::<3>::zeros([groups, documents, states / groups], &device);
    let message = |kept: &Tensor<3>, k: usize| {
        let row = kept.clone().slice([k..k + 1, 0..documents, 0..states + 1]).reshape([documents, states + 1]);
        (row.clone().slice([0..documents, 0..states]), row.slice([0..documents, states..states + 1]).reshape([documents]))
    };
    let (mut entry, mut alpha, mut out, mut relation_entry, mut positive) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for slot in 0..slots {
        let mut positions = Vec::new();
        if keep { entry.push(if slot == 0 { start.clone() } else { out.last().cloned().expect("the previous slot's output") }); }
        for field in 0..5 {
            let first = slot == 0 && field == 0;
            let partial = if first { unused.clone() } else { product.matmul(weights.clone()) };
            let (next, following, kept): (Tensor<3>, Tensor<3>, Tensor<3>) = {
                let (a, b, c) = <burn::backend::Dispatch as SweepOps>::sweep_step(partial.into_dispatch(), state.into_dispatch(),
                    inputs.gates.clone().into_dispatch(), normalisers.clone().into_dispatch(), leaves.clone().into_dispatch(),
                    inputs.empty.clone().into_dispatch(), padded.clone().into_dispatch(), slot, field, first);
                (Tensor::from_dispatch(a), Tensor::from_dispatch(b), Tensor::from_dispatch(c))
            };
            (state, product) = (next, following);
            if keep {
                if field == 0 { relation_entry.push(message(&kept, 0)); }
                positions.push(message(&kept, 1));
                if field == 4 { positive.push(message(&kept, 2)); out.push(message(&kept, 3)); }
            }
        }
        if keep { alpha.push(positions); }
    }
    let last = state.slice([0..1, 0..documents, 0..states + 1]).reshape([documents, states + 1]);
    let log_evidence = last.clone().slice([0..documents, states..states + 1]).reshape([documents])
        + safe_log(last.slice([0..documents, 0..states]).sum_dim(1).reshape([documents]));
    Forward { log_evidence, entry, alpha, out, relation_entry, positive }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain_circuit::{ChainDocument, ChainEvidence};
    use crate::chain_kernels::forward;
    use crate::chain_oracle::Toy;
    use burn::prelude::Device;

    fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f32> { tensor.into_data().convert::<f32>().to_vec::<f32>().unwrap() }

    /// Largest difference, relative to max(1, |reference|); equal infinities count as equal.
    fn worst(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        actual.iter().zip(expected).map(|(&a, &b)| if a == b { 0.0 } else { (a - b).abs() / b.abs().max(1.0) })
            .fold(0.0f32, |worst, value| if value.is_nan() { f32::INFINITY } else { worst.max(value) })
    }

    /// The stepped sweep against `forward` on `D` copies of a random toy chain of `Q` slots at the
    /// decoding temperature 0.1 (the leaves carry the split relation normalisers), every third
    /// document with half the slots (the rest padded): log Z and every kept message with its
    /// scale. Returns the worst difference.
    fn equality(device: &Device, documents: usize, slots: usize, states: usize, groups: usize) -> f32 {
        let mut call = Toy::random(11 + slots as u64, slots, states, groups, 5, 6, true).at_temperature(0.1).call_repeated(device, documents);
        call.counts = (0..documents).map(|d| if d % 3 == 2 { slots.div_ceil(2) } else { slots }).collect();
        call.documents = call.counts.iter().enumerate().map(|(row, &count)| ChainDocument { row, source_document: 0, slots: (0..count).collect() }).collect();
        let condition = call.counts.iter().map(|&count| ChainEvidence::hidden(count)).collect::<Vec<_>>();
        let intrinsic = call.intrinsic(); let transfer = call.transfer(&intrinsic);
        let inputs = call.inputs(&condition, &condition);
        let tensor = forward(&inputs, &intrinsic, &transfer, true);
        let stepped = stepped_forward(&inputs, &intrinsic, &transfer, true);
        let mut worst_difference = worst(&host(stepped.log_evidence.clone()), &host(tensor.log_evidence.clone()));
        let pairs = |forward: &Forward, q: usize| [vec![forward.entry[q].clone(), forward.relation_entry[q].clone()], forward.alpha[q].clone(),
            vec![forward.positive[q].clone(), forward.out[q].clone()]].concat();
        for q in 0..slots {
            for ((x, s), (ex, es)) in pairs(&stepped, q).into_iter().zip(pairs(&tensor, q)) {
                worst_difference = worst_difference.max(worst(&host(x), &host(ex))).max(worst(&host(s), &host(es)));
            }
        }
        worst_difference
    }

    fn equality_grid(device: &Device, states: usize, groups: usize) {
        let mut failures = Vec::new();
        for documents in [1, 4, 52] {
            for slots in [1, 8, 32, 128] {
                let difference = equality(device, documents, slots, states, groups);
                println!("{}", serde_json::json!({"kind": "stepped_forward_equality", "D": documents, "Q": slots, "S": states, "G": groups, "worst": difference}));
                if !(difference <= 1e-5) { failures.push(format!("D {documents} Q {slots}: {difference}")); }
            }
        }
        assert!(failures.is_empty(), "stepped forward differs: {failures:?}");
    }

    #[test]
    fn stepped_forward_equals_the_tensor_sweep_cpu() { equality_grid(&Device::ndarray(), 16, 4); }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn stepped_forward_equals_the_tensor_sweep_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
        equality_grid(&device, 64, 8);
        for (documents, slots) in [(4, 32), (52, 32)] {
            let difference = equality(&device, documents, slots, 1024, 32);
            println!("{}", serde_json::json!({"kind": "stepped_forward_equality", "D": documents, "Q": slots, "S": 1024, "G": 32, "worst": difference}));
            assert!(difference <= 1e-5, "stepped forward differs at S 1024, D {documents} Q {slots}: {difference}");
        }
    }

    /// Forward sweep seconds, tensor operations and fusion blocks at S = 1024, G = 32: the tensor
    /// path against the stepped sweep, with and without kept messages; five repetitions each.
    #[test]
    #[ignore = "CUDA timing; run with DRE_TEST_GPU=1"]
    fn stepped_forward_timings_gpu() {
        use dre_core::profile::fusion_counts;
        let device = dre_core::gpu_device();
        for (documents, slots) in [(1, 32), (4, 32), (52, 32), (4, 128)] {
            let call = Toy::random(7, slots, 1024, 32, 638, 300, true).call_repeated(&device, documents);
            let condition = vec![ChainEvidence::hidden(slots); documents];
            let intrinsic = call.intrinsic(); let transfer = call.transfer(&intrinsic);
            let inputs = call.inputs(&condition, &condition);
            let cell = |name: &str, run: &mut dyn FnMut()| {
                device.sync().unwrap();
                let warm = std::time::Instant::now(); run(); device.sync().unwrap(); let warm = warm.elapsed().as_secs_f64();
                let first = fusion_counts();
                let mut times = (0..5).map(|_| { device.sync().unwrap(); let timer = std::time::Instant::now(); run(); device.sync().unwrap(); timer.elapsed().as_secs_f64() })
                    .collect::<Vec<_>>();
                times.sort_by(f64::total_cmp);
                let counts = fusion_counts().since(first);
                println!("{}", serde_json::json!({"primitive": name, "D": documents, "Q": slots, "median_seconds": times[2], "min_seconds": times[0],
                    "max_seconds": times[4], "warmup_seconds": warm, "operations": counts.operations as f64 / 5.0, "blocks": counts.blocks as f64 / 5.0}));
            };
            for keep in [true, false] {
                cell(&format!("forward_tensor_keep_{keep}"), &mut || { let _ = forward(&inputs, &intrinsic, &transfer, keep); });
                cell(&format!("forward_stepped_keep_{keep}"), &mut || { let _ = stepped_forward(&inputs, &intrinsic, &transfer, keep); });
            }
        }
    }
}
