//! The forward sweep of plain slots (`chain_kernels::forward` for inputs without slot programs
//! or boundary) as one operation: one workgroup per document row runs the whole slot loop (the
//! transfer into the slot, the five leaf weighings with their transfers, the EMPTY branch and
//! padding), so a sweep is one launch instead of about 250 tensor operations per slot. Not wired
//! into production; `forward` stays the reference.
//!
//! Inputs: log leaves `[5,D,Q,S]`, the EMPTY leaf `[D,Q,S]`, padding `[D,Q]` (1 at padded slots),
//! the exponentiated gates `[D,Q,G,G]` with their normalisers `[D,Q,S]`, W `[S,S]` (probabilities)
//! and the start message `[D,S+1]` (normalized message, then its log scale). Output `[P,D,S+1]`:
//! row 0 the message after the last slot with its scale; with `keep` (P = 1 + 9Q) rows 1 + 9q + k
//! the messages of slot q as `Forward` keeps them: k = 0 entry, 1 relation entry, 2–6 before
//! field f's leaf, 7 positive, 8 out.
use burn::backend::{Backend, TensorMetadata, backend_extension, fusion::custom::TensorSpec,
    ops::FloatTensorOps, tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
#[cfg(any(test, feature = "cpu-oracle"))]
use burn::backend::{DispatchKindConversion, DispatchTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;

use crate::chain_kernels::{ChainInputs, Intrinsic, Transfer, renormalise, safe_log};
#[cfg(any(test, feature = "cpu-oracle"))]
use crate::chain_kernels::{add_messages, weigh};

/// Messages kept per slot.
pub(crate) const KEPT: usize = 9;

fn sweep_meta(leaves: &TensorSpec, _empty: &TensorSpec, _padded: &TensorSpec, _gates: &TensorSpec, _normalisers: &TensorSpec,
    _weights: &TensorSpec, _start: &TensorSpec, keep: &bool) -> TensorSpec {
    let [_, documents, slots, states] = [leaves.shape[0], leaves.shape[1], leaves.shape[2], leaves.shape[3]];
    TensorSpec::new(Shape::new([if *keep { 1 + KEPT * slots } else { 1 }, documents, states + 1]), DType::F32)
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
trait SweepOps: Backend {
    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = sweep_meta)]
    fn plain_forward_sweep(leaves: FloatTensor<Self>, empty: FloatTensor<Self>, padded: FloatTensor<Self>, gates: FloatTensor<Self>,
        normalisers: FloatTensor<Self>, weights: FloatTensor<Self>, start: FloatTensor<Self>, keep: bool) -> FloatTensor<Self>;
}

/// Document `d`'s workgroup: lane z holds states z, z + T, …; the message `x`, the slot's
/// original `o`, its relation entry `r` and the EMPTY branch `e` live in shared memory. A slot is
/// twelve steps, each ending with a renormalisation of its target: the transfer into the slot
/// (not at slot 0), five leaf weighings with the four transfers between them, the EMPTY branch
/// weighing and the sum of the two branches.
#[cube(launch)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn forward_sweep_kernel(leaves: &View<f32>, empty: &View<f32>, padded: &View<f32>, gates: &View<f32>, normalisers: &View<f32>,
    weights: &View<f32>, start: &View<f32>, output: &mut View<f32>,
    #[comptime] states: usize, #[comptime] groups: usize, #[comptime] threads: usize, #[comptime] keep: bool) {
    let lane = UNIT_POS as usize;
    let d = CUBE_POS as usize;
    let slots = leaves.shape(2);
    let width = states / groups;
    let o0 = output.stride(0);
    let o1 = output.stride(1);
    let o2 = output.stride(2);
    let mut x = Shared::<[f32]>::new_slice(states);
    let mut o = Shared::<[f32]>::new_slice(states);
    let mut r = Shared::<[f32]>::new_slice(states);
    let mut e = Shared::<[f32]>::new_slice(states);
    let mut red = Shared::<[f32]>::new_slice(threads);
    let zero = 0.0f32.runtime();
    let negative_infinity = f32::ln(zero);
    let tiny = f32::new(1.1754944e-38f32);
    let mut z = lane;
    while z < states { x[z] = start[d * start.stride(0) + z * start.stride(1)]; z += threads; }
    let mut sx = start[d * start.stride(0) + states * start.stride(1)];
    let mut so = sx;
    let mut sr = sx;
    let mut se = sx;
    sync_cube();
    let mut q = 0usize.runtime();
    while q < slots {
        // Entry: the slot's original message.
        z = lane;
        while z < states {
            o[z] = x[z];
            if comptime!(keep) { output[(1 + KEPT * q) * o0 + d * o1 + z * o2] = x[z]; }
            z += threads;
        }
        so = sx;
        if comptime!(keep) { if lane == 0 { output[(1 + KEPT * q) * o0 + d * o1 + states * o2] = sx; } }
        sync_cube();
        let mut step = 0usize.runtime();
        while step < 12 {
            // Steps: 0 transfer into the slot; 1, 3, 5, 7, 9 weigh field (step − 1)/2; 2, 4, 6, 8
            // transfer; 10 weigh the EMPTY branch from the relation entry; 11 add the branches.
            let transfer = (step == 0 && q > 0) || (step >= 2 && step <= 8 && step % 2 == 0);
            let field_step = step % 2 == 1 && step <= 9;
            let active = transfer || field_step || step >= 10;
            if comptime!(keep) {
                if field_step {
                    let row = 1 + KEPT * q + 2 + (step - 1) / 2;
                    z = lane;
                    while z < states { output[row * o0 + d * o1 + z * o2] = x[z]; z += threads; }
                    if lane == 0 { output[row * o0 + d * o1 + states * o2] = sx; }
                }
            }
            let mut shift = zero;
            if transfer {
                // u = x / n into e, then x ← Σ_c E[c, g(z′)] Σ_{z∈c} u[z] W[z, z′].
                z = lane;
                while z < states {
                    e[z] = x[z] / normalisers[d * normalisers.stride(0) + q * normalisers.stride(1) + z * normalisers.stride(2)];
                    z += threads;
                }
                sync_cube();
                z = lane;
                while z < states {
                    let h = z / width;
                    let mut total = zero;
                    let mut c = 0usize.runtime();
                    while c < groups {
                        let mut part = zero;
                        let mut j = 0usize.runtime();
                        while j < width {
                            let source = c * width + j;
                            part += e[source] * weights[source * weights.stride(0) + z * weights.stride(1)];
                            j += 1;
                        }
                        total += gates[d * gates.stride(0) + q * gates.stride(1) + c * gates.stride(2) + h * gates.stride(3)] * part;
                        c += 1;
                    }
                    x[z] = total;
                    z += threads;
                }
            } else if field_step || step == 10 {
                // Weigh by exp(leaf − shift), shift the finite maximum of the leaf.
                let field = (step - 1) / 2;
                let mut top = negative_infinity;
                z = lane;
                while z < states {
                    let mut leaf = zero;
                    if step == 10 { leaf = empty[d * empty.stride(0) + q * empty.stride(1) + z * empty.stride(2)]; }
                    else { leaf = leaves[field * leaves.stride(0) + d * leaves.stride(1) + q * leaves.stride(2) + z * leaves.stride(3)]; }
                    top = f32::max(top, leaf);
                    z += threads;
                }
                red[lane] = top;
                sync_cube();
                let mut stride = (threads / 2).runtime();
                while stride > 0 {
                    if lane < stride { red[lane] = f32::max(red[lane], red[lane + stride]); }
                    sync_cube();
                    stride /= 2;
                }
                top = red[0];
                sync_cube();
                if !f32::is_inf(top) { shift = top; }
                z = lane;
                while z < states {
                    let mut leaf = zero;
                    if step == 10 {
                        leaf = empty[d * empty.stride(0) + q * empty.stride(1) + z * empty.stride(2)];
                        e[z] = r[z] * f32::exp(leaf - shift);
                    } else {
                        leaf = leaves[field * leaves.stride(0) + d * leaves.stride(1) + q * leaves.stride(2) + z * leaves.stride(3)];
                        x[z] = x[z] * f32::exp(leaf - shift);
                    }
                    z += threads;
                }
            } else if step == 11 {
                // The two branches on their common scale.
                let mut common = f32::max(sx, se);
                if f32::is_inf(common) { common = zero; }
                shift = common;
                z = lane;
                while z < states { x[z] = x[z] * f32::exp(sx - common) + e[z] * f32::exp(se - common); z += threads; }
            }
            sync_cube();
            if active {
                // Renormalise the target: e at the EMPTY weighing, x otherwise.
                let mut sum = zero;
                z = lane;
                while z < states { if step == 10 { sum += e[z]; } else { sum += x[z]; } z += threads; }
                red[lane] = sum;
                sync_cube();
                let mut stride = (threads / 2).runtime();
                while stride > 0 {
                    if lane < stride { red[lane] += red[lane + stride]; }
                    sync_cube();
                    stride /= 2;
                }
                let total = red[0];
                sync_cube();
                let divisor = f32::max(total, tiny);
                let mut log_total = negative_infinity;
                if total > zero { log_total = f32::ln(divisor); }
                z = lane;
                while z < states { if step == 10 { e[z] = e[z] / divisor; } else { x[z] = x[z] / divisor; } z += threads; }
                if step == 10 { se = sr + shift + log_total; }
                else if step == 11 { sx = shift + log_total; }
                else { sx = sx + shift + log_total; }
                sync_cube();
            }
            if step == 0 {
                // The relation entry.
                z = lane;
                while z < states {
                    r[z] = x[z];
                    if comptime!(keep) { output[(1 + KEPT * q + 1) * o0 + d * o1 + z * o2] = x[z]; }
                    z += threads;
                }
                sr = sx;
                if comptime!(keep) { if lane == 0 { output[(1 + KEPT * q + 1) * o0 + d * o1 + states * o2] = sx; } }
                sync_cube();
            }
            if comptime!(keep) {
                if step == 9 {
                    z = lane;
                    while z < states { output[(1 + KEPT * q + 7) * o0 + d * o1 + z * o2] = x[z]; z += threads; }
                    if lane == 0 { output[(1 + KEPT * q + 7) * o0 + d * o1 + states * o2] = sx; }
                }
            }
            step += 1;
        }
        // Padding is an identity.
        if padded[d * padded.stride(0) + q * padded.stride(1)] > 0.5f32 {
            z = lane;
            while z < states { x[z] = o[z]; z += threads; }
            sx = so;
        }
        if comptime!(keep) {
            z = lane;
            while z < states { output[(1 + KEPT * q + 8) * o0 + d * o1 + z * o2] = x[z]; z += threads; }
            if lane == 0 { output[(1 + KEPT * q + 8) * o0 + d * o1 + states * o2] = sx; }
        }
        sync_cube();
        q += 1;
    }
    z = lane;
    while z < states { output[d * o1 + z * o2] = x[z]; z += threads; }
    if lane == 0 { output[d * o1 + states * o2] = sx; }
}

impl SweepOps for CubeBackend {
    fn plain_forward_sweep(leaves: CubeTensor, empty: CubeTensor, padded: CubeTensor, gates: CubeTensor, normalisers: CubeTensor,
        weights: CubeTensor, start: CubeTensor, keep: bool) -> CubeTensor {
        let [_, documents, slots, states] = leaves.shape().dims::<4>();
        let groups = gates.shape()[2];
        let output = Self::float_zeros(Shape::new([if keep { 1 + KEPT * slots } else { 1 }, documents, states + 1]), &leaves.device,
            burn::tensor::FloatDType::F32);
        if documents == 0 { return output; }
        let threads = states.next_power_of_two().clamp(32, 1024);
        let client = leaves.client.clone();
        forward_sweep_kernel::launch(&client, CubeCount::Static(documents as u32, 1, 1), CubeDim::new_1d(threads as u32),
            leaves.into_tensor_arg(), empty.into_tensor_arg(), padded.into_tensor_arg(), gates.into_tensor_arg(),
            normalisers.into_tensor_arg(), weights.into_tensor_arg(), start.into_tensor_arg(), output.clone().into_tensor_arg(),
            states, groups, threads, keep);
        output
    }
}

/// The CPU oracle: `chain_kernels::forward`'s plain-slot recursion with the same tensor operations,
/// packed as the kernel packs it.
#[cfg(any(test, feature = "cpu-oracle"))]
impl SweepOps for burn::backend::NdArray {
    fn plain_forward_sweep(leaves: FloatTensor<Self>, empty: FloatTensor<Self>, padded: FloatTensor<Self>, gates: FloatTensor<Self>,
        normalisers: FloatTensor<Self>, weights: FloatTensor<Self>, start: FloatTensor<Self>, keep: bool) -> FloatTensor<Self> {
        reference::<Self>(leaves, empty, padded, gates, normalisers, weights, start, keep)
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
#[allow(clippy::too_many_arguments)]
fn reference<B: Backend>(leaves: FloatTensor<B>, empty: FloatTensor<B>, padded: FloatTensor<B>, gates: FloatTensor<B>,
    normalisers: FloatTensor<B>, weights: FloatTensor<B>, start: FloatTensor<B>, keep: bool) -> FloatTensor<B>
    where DispatchTensor: DispatchKindConversion<B> {
    let leaves = Tensor::<4>::from_primitive::<B>(leaves);
    let (empty, padded) = (Tensor::<3>::from_primitive::<B>(empty), Tensor::<2>::from_primitive::<B>(padded));
    let (gates, normalisers) = (Tensor::<4>::from_primitive::<B>(gates), Tensor::<3>::from_primitive::<B>(normalisers));
    let (weights, start) = (Tensor::<2>::from_primitive::<B>(weights), Tensor::<2>::from_primitive::<B>(start));
    let [_, documents, slots, states] = leaves.dims();
    let groups = gates.dims()[2];
    let at = |tensor: &Tensor<3>, q: usize| tensor.clone().slice([0..documents, q..q + 1, 0..states]).reshape([documents, states]);
    let leaf = |field: usize, q: usize| leaves.clone().slice([field..field + 1, 0..documents, q..q + 1, 0..states]).reshape([documents, states]);
    let gate = |q: usize| gates.clone().slice([0..documents, q..q + 1, 0..groups, 0..groups]).reshape([documents, groups, groups]);
    let transfer = |x: Tensor<2>, q: usize| {
        let u = (x / at(&normalisers, q)).reshape([documents, 1, states]);
        crate::chain_gated::gated_product(u, weights.clone(), gate(q), false).reshape([documents, states])
    };
    let pack = |(x, scale): &(Tensor<2>, Tensor<1>)| Tensor::cat(vec![x.clone(), scale.clone().reshape([documents, 1])], 1)
        .reshape([1, documents, states + 1]);
    let mut x = start.clone().slice([0..documents, 0..states]);
    let mut scale = start.slice([0..documents, states..states + 1]).reshape([documents]);
    let mut kept = Vec::new();
    for q in 0..slots {
        let original = (x.clone(), scale.clone());
        if keep { kept.push(pack(&original)); }
        if q > 0 { (x, scale) = renormalise(transfer(x, q), scale); }
        let at_relation = (x.clone(), scale.clone());
        if keep { kept.push(pack(&at_relation)); }
        for field in 0..5 {
            if keep { kept.push(pack(&(x.clone(), scale.clone()))); }
            (x, scale) = weigh(x, scale, leaf(field, q));
            if field < 4 { (x, scale) = renormalise(transfer(x, q), scale); }
        }
        if keep { kept.push(pack(&(x.clone(), scale.clone()))); }
        (x, scale) = add_messages((x, scale), weigh(at_relation.0, at_relation.1, at(&empty, q)));
        let padding = padded.clone().slice([0..documents, q..q + 1]).greater_elem(0.5);
        x = x.mask_where(padding.clone().expand([documents, states]), original.0);
        scale = scale.mask_where(padding.reshape([documents]), original.1);
        if keep { kept.push(pack(&(x.clone(), scale.clone()))); }
    }
    let rows = std::iter::once(pack(&(x, scale))).chain(kept).collect::<Vec<_>>();
    Tensor::cat(rows, 0).try_into_primitive::<B>().expect("a plain-device tensor of the operation's backend")
}

/// The fused sweep's result: the message after the last slot with its scale, and with `keep`
/// the kept messages `[9Q,D,S+1]` (slot q's message k at row 9q + k; last column the scale).
pub(crate) struct FusedForward { pub last: (Tensor<2>, Tensor<1>), pub kept: Option<Tensor<3>> }

impl FusedForward {
    /// log Z per document (no boundary).
    pub fn log_evidence(&self) -> Tensor<1> {
        let [documents, _] = self.last.0.dims();
        self.last.1.clone() + safe_log(self.last.0.clone().sum_dim(1).reshape([documents]))
    }
}

/// `chain_kernels::forward` of plain inputs (no slot programs, no boundary) as one operation.
pub(crate) fn fused_forward(inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, keep: bool) -> FusedForward {
    assert!(inputs.programs.iter().all(Option::is_none) && inputs.boundary.is_none(), "the fused sweep takes plain slots only");
    let (documents, slots) = inputs.dims();
    let states = transfer.states;
    let device = inputs.gates.device();
    let normalisers = transfer.normaliser(inputs.gates.clone().reshape([documents * slots, transfer.groups, transfer.groups]))
        .reshape([documents, slots, states]);
    let (x, scale) = renormalise(intrinsic.initial(inputs.initial_gates.clone()).exp(), Tensor::zeros([documents], &device));
    let start = Tensor::cat(vec![x, scale.reshape([documents, 1])], 1);
    let leaves = Tensor::stack::<4>(inputs.leaves.to_vec(), 0);
    let padded = inputs.padded.clone().reshape([documents, slots]).float();
    let output: Tensor<3> = Tensor::from_dispatch(<burn::backend::Dispatch as SweepOps>::plain_forward_sweep(leaves.into_dispatch(),
        inputs.empty.clone().into_dispatch(), padded.into_dispatch(), inputs.gates.clone().into_dispatch(), normalisers.into_dispatch(),
        intrinsic.log_transition.clone().exp().into_dispatch(), start.into_dispatch(), keep));
    let last = output.clone().slice([0..1, 0..documents, 0..states + 1]).reshape([documents, states + 1]);
    let kept = keep.then(|| output.slice([1..1 + KEPT * slots, 0..documents, 0..states + 1]));
    FusedForward { last: (last.clone().slice([0..documents, 0..states]), last.slice([0..documents, states..states + 1]).reshape([documents])), kept }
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

    /// The fused sweep against `forward` on `D` copies of a random toy chain of `Q` slots, every
    /// third document with fewer real slots (the rest padded): log Z and every kept message with its
    /// scale, at 1e-5. Returns the worst difference.
    fn equality(device: &Device, documents: usize, slots: usize, states: usize, groups: usize) -> f32 {
        let mut call = Toy::random(11 + slots as u64, slots, states, groups, 5, 6, true).call_repeated(device, documents);
        call.counts = (0..documents).map(|d| if d % 3 == 2 { slots / 2 } else { slots }).collect();
        call.documents = call.counts.iter().enumerate().map(|(row, &count)| ChainDocument { row, source_document: 0, slots: (0..count).collect() }).collect();
        let condition = call.counts.iter().map(|&count| ChainEvidence::hidden(count)).collect::<Vec<_>>();
        let intrinsic = call.intrinsic(); let transfer = call.transfer(&intrinsic);
        let inputs = call.inputs(&condition, &condition);
        let tensor = forward(&inputs, &intrinsic, &transfer, true);
        let fused = fused_forward(&inputs, &intrinsic, &transfer, true);
        let mut worst_difference = worst(&host(fused.log_evidence()), &host(tensor.log_evidence.clone()));
        let kept = fused.kept.expect("kept messages");
        for q in 0..slots {
            let expected = [vec![tensor.entry[q].clone(), tensor.relation_entry[q].clone()], tensor.alpha[q].clone(),
                vec![tensor.positive[q].clone(), tensor.out[q].clone()]].concat();
            for (k, (message, scale)) in expected.into_iter().enumerate() {
                let row = kept.clone().slice([KEPT * q + k..KEPT * q + k + 1, 0..documents, 0..states + 1]).reshape([documents, states + 1]);
                worst_difference = worst_difference.max(worst(&host(row.clone().slice([0..documents, 0..states])), &host(message)));
                worst_difference = worst_difference.max(worst(&host(row.slice([0..documents, states..states + 1]).reshape([documents])), &host(scale)));
            }
        }
        worst_difference
    }

    fn equality_grid(device: &Device, states: usize, groups: usize) {
        let mut failures = Vec::new();
        for documents in [1, 4, 52] {
            for slots in [1, 8, 32, 128] {
                let difference = equality(device, documents, slots, states, groups);
                println!("{}", serde_json::json!({"kind": "fused_forward_equality", "D": documents, "Q": slots, "S": states, "G": groups, "worst": difference}));
                if !(difference <= 1e-5) { failures.push(format!("D {documents} Q {slots}: {difference}")); }
            }
        }
        assert!(failures.is_empty(), "fused forward differs: {failures:?}");
    }

    #[test]
    fn fused_forward_equals_the_tensor_sweep_cpu() { equality_grid(&Device::ndarray(), 16, 4); }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn fused_forward_equals_the_tensor_sweep_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
        equality_grid(&device, 64, 8);
        for (documents, slots) in [(4, 32), (52, 32)] {
            let difference = equality(&device, documents, slots, 1024, 32);
            println!("{}", serde_json::json!({"kind": "fused_forward_equality", "D": documents, "Q": slots, "S": 1024, "G": 32, "worst": difference}));
            assert!(difference <= 1e-5, "fused forward differs at S 1024, D {documents} Q {slots}: {difference}");
        }
    }

    /// Forward sweep seconds, tensor operations and fusion blocks: the tensor path against the
    /// fused kernel at S = 1024, G = 32 (`single_operation_timings_gpu` size), messages kept.
    #[test]
    #[ignore = "CUDA timing; run with DRE_TEST_GPU=1"]
    fn fused_forward_timings_gpu() {
        use dre_core::profile::fusion_counts;
        let device = dre_core::gpu_device();
        for (documents, slots) in [(1, 32), (4, 32), (52, 32), (4, 128)] {
            let call = Toy::random(7, slots, 1024, 32, 638, 300, true).call_repeated(&device, documents);
            let condition = vec![ChainEvidence::hidden(slots); documents];
            let intrinsic = call.intrinsic(); let transfer = call.transfer(&intrinsic);
            let inputs = call.inputs(&condition, &condition);
            let mut cell = |name: &str, run: &mut dyn FnMut()| {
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
            cell("forward_sweep_tensor", &mut || { let _ = forward(&inputs, &intrinsic, &transfer, true); });
            cell("forward_sweep_fused", &mut || { let _ = fused_forward(&inputs, &intrinsic, &transfer, true); });
        }
    }
}
