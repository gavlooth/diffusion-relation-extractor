//! Original ordered-prefix oracle for cumsum and SameEntity pooling.
use super::{LinkBatch, LinkMention, SameEntityLinkerConfig};
use burn::prelude::{Bool, Device, Int, Tensor, TensorData};
use burn::backend::{Backend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::{calculate_cube_count_elemwise, prelude::*, std::FastDivmod,
    std::tensor::layout::linear::LinearViewMut};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;

fn original_meta(input: &TensorSpec, _dim: &usize) -> TensorSpec { input.clone() }

#[backend_extension(Cube, Autodiff, Fusion)]
trait OriginalCumsumOps: Backend {
    #[fusion(meta = original_meta)]
    fn original_cumsum(input: FloatTensor<Self>, dim: usize) -> FloatTensor<Self>;
}

// The 19cdc0dc vendor kernel, specialized to FP32 SumOp. Each output independently
// re-adds its entire prefix, starting at +0, in increasing token order.
#[cube(launch_unchecked, address_type = "dynamic")]
fn original_kernel(
    input: &View<f32>, mut output: LinearViewMut<'_, f32>,
    shape: Sequence<FastDivmod<usize>>, #[comptime] dim: usize,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) { terminate!(); }
    let rank = comptime![shape.len()];
    let dim_stride = input.stride(dim);
    let mut remainder = ABSOLUTE_POS;
    let mut offset = 0;
    let mut dim_idx = 0;
    #[unroll]
    for i in 0..shape.len() {
        let i = comptime![rank - i - 1];
        let (rem, local_idx) = shape.index(i).div_mod(remainder);
        remainder = rem;
        if i == dim { dim_idx = local_idx; } else { offset += local_idx * input.stride(i); }
    }
    let mut result = 0.0f32;
    for i in 0..=dim_idx { result += input[offset + i * dim_stride]; }
    output.write(ABSOLUTE_POS, result);
}

impl OriginalCumsumOps for CubeBackend {
    fn original_cumsum(input: CubeTensor, dim: usize) -> CubeTensor {
        let output = Self::float_empty(input.shape(), &input.device, DType::F32.into());
        let elements = output.meta.num_elements();
        if elements > 0 {
            let cube_dim = CubeDim::new(&input.client, elements);
            let cube_count = calculate_cube_count_elemwise(&input.client, elements, cube_dim);
            let mut shape = SequenceArg::<FastDivmod<usize>>::new();
            for &extent in input.meta.shape().iter() { shape.push(extent); }
            unsafe {
                original_kernel::launch_unchecked(&input.client, cube_count, cube_dim,
                    circuit_address_type([&input, &output]), input.clone().into_tensor_arg(),
                    output.clone().into_linear_view(), shape, dim);
            }
        }
        output
    }
}

impl<B: Backend + OriginalCumsumOps, C: CheckpointStrategy> OriginalCumsumOps for Autodiff<B, C> {
    fn original_cumsum(input: FloatTensor<Self>, dim: usize) -> FloatTensor<Self> {
        #[derive(Debug)] struct OriginalBackward;
        impl<B: Backend + OriginalCumsumOps> Backward<B, 1> for OriginalBackward {
            type State = usize;
            fn backward(self, ops: Ops<usize, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let grad = grads.consume::<B>(&ops.node);
                let reversed = B::float_flip(grad, &[ops.state]);
                let sum = B::original_cumsum(reversed, ops.state);
                let result = B::float_flip(sum, &[ops.state]);
                if let Some(parent) = &ops.parents[0] { grads.register::<B>(parent.id, result); }
            }
        }
        let prep = OriginalBackward.prepare::<C>([input.node()]).compute_bound().stateful();
        let result = B::original_cumsum(input.into_primitive(), dim);
        match prep {
            OpsKind::Tracked(prep) => prep.finish(dim, result),
            OpsKind::UnTracked(prep) => prep.finish(result),
        }
    }
}

fn original_cumsum(input: Tensor<3>, dim: usize) -> Tensor<3> {
    // NdArray is unchanged; the custom op exercises the old vendor code only on Cube devices.
    if input.clone().inner().device() == Device::ndarray() { return input.cumsum(dim); }
    Tensor::from_dispatch(<Dispatch as OriginalCumsumOps>::original_cumsum(input.into_dispatch(), dim))
}

fn data<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec_as().unwrap()
}
fn same_bits(actual: &[f32], original: &[f32]) {
    assert_eq!(actual.len(), original.len());
    for (index, (&actual, &original)) in actual.iter().zip(original).enumerate() {
        assert_eq!(actual.to_bits(), original.to_bits(), "FP32 bits at {index}: {actual:?} vs {original:?}");
    }
}
fn cancellation(index: usize) -> f32 {
    [16_777_216.0, 1.0, -16_777_216.0, -0.0, 0.25, -0.5, f32::MIN_POSITIVE][index % 7]
}

fn scan_cases(device: &Device) {
    for (shape, dim, view) in [([2, 769, 3], 1, 0), ([3, 513, 2], 1, 1),
        ([769, 2, 3], 0, 0), ([2, 3, 513], 2, 0), ([2, 1, 3], 1, 0),
        ([2, 2, 3], 1, 0), ([2, 17, 3], 1, 2), ([2, 0, 3], 1, 0),
        ([0, 17, 3], 1, 0), ([2, 17, 0], 1, 0)] {
        let storage_shape = if view == 1 { [shape[2], shape[1] + 1, shape[0]] }
            else if view == 2 { [1, 1, shape[2]] } else { shape };
        let storage = (0..storage_shape.iter().product()).map(cancellation).collect::<Vec<_>>();
        let mut input = Tensor::<3>::from_data(TensorData::new(storage, storage_shape), device);
        if view == 1 { input = input.swap_dims(0, 2).slice([0..shape[0], 0..shape[1]]); }
        if view == 2 { input = input.expand(shape); }
        let input = input.require_grad();
        let actual = input.clone().cumsum(dim);
        let original = original_cumsum(input.clone(), dim);
        assert_eq!(actual.dims(), shape);
        same_bits(&data(actual.clone()), &data(original.clone()));
        let weights = Tensor::<3>::from_data(TensorData::new(
            (0..shape.iter().product()).map(|index| cancellation(index + 2)).collect::<Vec<_>>(), shape), device);
        let actual_grads = (actual * weights.clone()).sum().backward();
        let original_grads = (original * weights).sum().backward();
        same_bits(&data(input.grad(&actual_grads).unwrap()), &data(input.grad(&original_grads).unwrap()));
    }
    // Both poison inside the scan and poison selected out before the scan. Quiet
    // NaN payloads and opposite infinities check bit equality, not approximate equality.
    for masked in [false, true] {
        let shape = [2, 33, 3];
        let input = Tensor::<3>::from_data(TensorData::new((0..198).map(|index| {
            if index % 5 == 0 { [f32::from_bits(0x7fc0_1234), f32::NEG_INFINITY, f32::INFINITY][index % 3] }
            else { cancellation(index) }
        }).collect::<Vec<_>>(), shape), device).require_grad();
        let missing = Tensor::<3, Bool>::from_data(TensorData::new((0..198)
            .map(|index| masked && index % 5 == 0).collect::<Vec<_>>(), shape), device);
        // Independent leaves keep the mask's tape separate: Burn has no retain_graph.
        let original_input = input.clone().detach().require_grad();
        let actual = input.clone().mask_fill(missing.clone(), 0.0).cumsum(1);
        let original = original_cumsum(original_input.clone().mask_fill(missing, 0.0), 1);
        same_bits(&data(actual.clone()), &data(original.clone()));
        let weights = Tensor::<3>::from_data(TensorData::new((0..198).map(cancellation).collect::<Vec<_>>(), shape), device);
        let actual_grads = (actual * weights.clone()).sum().backward();
        let original_grads = (original * weights).sum().backward();
        same_bits(&data(input.grad(&actual_grads).unwrap()), &data(original_input.grad(&original_grads).unwrap()));
    }
    // Integer cumsum shares the generic vendor kernel, including transposed input.
    let input = Tensor::<3, Int>::from_data(TensorData::new((0..1026)
        .map(|index| index % 7 - 3).collect::<Vec<i32>>(), [2, 171, 3]), device).swap_dims(0, 2);
    let values = input.clone().into_data().try_to_vec_as::<i32>().unwrap();
    let mut expected = values.clone();
    for a in 0..3 { for c in 0..2 { let mut sum = 0; for t in 0..171 {
        let offset = (a * 171 + t) * 2 + c; sum += values[offset]; expected[offset] = sum;
    }}}
    assert_eq!(input.cumsum(1).into_data().try_to_vec_as::<i32>().unwrap(), expected);
}

fn mention(row: usize, first: usize, last: usize) -> LinkMention {
    LinkMention { row, document: 0, token_start: first, token_end: last,
        byte_start: first, byte_end: last, text: String::new() }
}

// The original pooling implementation, with its unconditional masked prefix.
fn original_mentions(source: Tensor<3>, all: &[LinkMention], used: &[usize]) -> Tensor<2> {
    let [rows, tokens, hidden] = source.dims(); let device = source.device(); let count = used.len();
    let mut starts = Vec::new(); let mut ends = Vec::new(); let mut upper = Vec::new();
    let mut lower = Vec::new(); let mut widths = Vec::new(); let mut interiors = Vec::new();
    for m in used.iter().map(|&m| &all[m]) {
        starts.push((m.row * tokens + m.token_start) as i32);
        ends.push((m.row * tokens + m.token_end - 1) as i32);
        let first = m.token_start + 1; let last = (m.token_end - 1).max(first);
        upper.push((m.row * (tokens + 1) + last) as i32);
        lower.push((m.row * (tokens + 1) + first) as i32);
        widths.push((last - first).max(1) as f32);
        if first < last { interiors.push((m.row, first, last)); }
    }
    let outside = crate::plan::source_union_missing(rows, tokens, interiors, &device);
    let clean = source.clone().mask_fill(outside, 0.0);
    let prefix = Tensor::cat(vec![Tensor::zeros([rows, 1, hidden], &device), original_cumsum(clean, 1)], 1)
        .reshape([rows * (tokens + 1), hidden]);
    let flat = source.reshape([rows * tokens, hidden]);
    let int = |values| Tensor::<1, Int>::from_data(TensorData::new(values, [count]), &device);
    let widths = Tensor::<2>::from_data(TensorData::new(widths, [count, 1]), &device);
    let interior = (prefix.clone().select(0, int(upper)) - prefix.select(0, int(lower))) / widths;
    Tensor::cat(vec![flat.clone().select(0, int(starts)), flat.select(0, int(ends)), interior], 1)
}

fn mention_cases(device: &Device) {
    let linker = SameEntityLinkerConfig::new().with_source_hidden(3).init(device);
    let all = [mention(0, 0, 1), mention(0, 6, 8), mention(0, 2, 769),
        mention(0, 3, 10), mention(1, 14, 19), mention(1, 21, 24), mention(0, 768, 769)];
    // Reordered/repeated selectors, overlapping and disjoint long interiors, an
    // unused long mention, and no used mentions. One/two tokens have zero-length interiors.
    for used in [vec![1, 0, 6, 1], vec![4, 3, 2, 0, 1, 3], vec![5, 4], vec![]] {
        let mut required = vec![false; 3 * 769];
        for &m in &used { let m = &all[m];
            for t in m.token_start..m.token_end { required[m.row * 769 + t] = true; }
        }
        for poison in 0..3 {
            let values = (0..3 * 769 * 3).map(|index| {
                if (poison == 1 && !required[index / 3]) || (poison == 2 && index % 5 == 0) {
                    [f32::from_bits(0x7fc0_1234), f32::NEG_INFINITY, f32::INFINITY][index % 3]
                } else if required[index / 3] { cancellation(index) }
                else { 0.0 }
            }).collect::<Vec<_>>();
            let input = Tensor::<3>::from_data(TensorData::new(values, [3, 769, 3]), device).require_grad();
            let actual = linker.mention_vectors(input.clone(), &all, &used);
            let original = original_mentions(input.clone(), &all, &used);
            same_bits(&data(actual.clone()), &data(original.clone()));
            let weights = Tensor::<2>::from_data(TensorData::new((0..used.len() * 9)
                .map(|index| (index % 19) as f32 / 8.0 - 1.0).collect::<Vec<_>>(), [used.len(), 9]), device);
            let actual_grads = (actual * weights.clone()).sum().backward();
            let original_grads = (original * weights).sum().backward();
            same_bits(&data(input.grad(&actual_grads).unwrap()), &data(input.grad(&original_grads).unwrap()));
        }
    }
    // Empty/impossible pair groups do not pool any mentions or inspect source values.
    let batch = LinkBatch::within_documents(vec![mention(0, 0, 1)]).unwrap();
    let input = Tensor::<3>::full([1, 1, 3], f32::NAN, device).require_grad();
    assert!(data(linker.forward(input.clone(), &batch, None)).is_empty());
    assert_eq!(data(linker.training_loss(input, &batch, None, &[]).loss), [0.0]);
    assert!(LinkBatch::within_documents(vec![mention(0, 1, 1)]).is_err());
}

#[test]
fn mention_prefix_exact_outputs_and_gradients_ndarray() {
    mention_cases(&Device::ndarray().autodiff());
}
#[test]
fn cumsum_original_kernel_exact_outputs_and_gradients_cube_cpu() {
    scan_cases(&Device::cpu().autodiff());
}
#[test]
fn mention_prefix_original_kernel_exact_outputs_and_gradients_cube_cpu() {
    mention_cases(&Device::cpu().autodiff());
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA admission; requires DRE_TEST_GPU=1"]
fn cumsum_and_mention_prefix_original_kernel_exact_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    scan_cases(&device);
    mention_cases(&device);
}
