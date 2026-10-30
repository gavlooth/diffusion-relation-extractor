//! One-kernel compensated addition of two log values.
//!
//! The tensor form of `LogValue + LogValue` issues about twenty tiny operations,
//! each recorded on the autodiff tape and queued separately; on the production
//! device the host spends most of its time issuing them. This kernel performs the
//! same FP32 arithmetic in the same order (`scalar::add_pair`), so forward values
//! are bit-identical.
//!
//! Gradient: the result's large coordinate equals the exact real sum of all four
//! inputs, so each input receives the large coordinate's adjoint (negated for a
//! subtracted right operand). The residual coordinate is identically zero in real
//! arithmetic and carries no adjoint. This is the exact derivative; the tensor form
//! reached the same value only up to FP32 rounding of cancelling terms.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::Shape;
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;
use crate::circuit_log::scalar::{LogPair, add_pair};

// Like Burn's internal address_type! selector, keep addresses unsigned and
// derive their width from the complete backing buffers. Logical products and
// strides also matter for broadcast views and metadata, even when storage is
// small. In particular, an I32 choice/value dtype says nothing about addresses.
pub(crate) fn metadata_address_type(shape: &[usize], strides: &[usize], required: AddressType) -> AddressType {
    let mut address_type = required;
    let mut elements = Some(1usize);
    for &extent in shape {
        address_type = address_type.max(AddressType::from_len(extent));
        elements = elements.and_then(|count| count.checked_mul(extent));
    }
    // Width selection must never wrap its host-side product back into U32.
    address_type = address_type.max(elements.map(AddressType::from_len).unwrap_or(AddressType::U64));
    for &stride in strides { address_type = address_type.max(AddressType::from_len(stride)); }
    address_type
}

pub(crate) fn circuit_address_type<const N: usize>(tensors: [&CubeTensor; N]) -> AddressType {
    let mut address_type = AddressType::U32;
    for tensor in tensors {
        address_type = address_type.max(metadata_address_type(tensor.meta.shape(),
            tensor.meta.strides(), tensor.required_address_type()));
    }
    address_type
}

/// Elementwise broadcast of the four input shapes: each dimension is 1 or the common extent.
fn broadcast(shapes: [&[usize]; 4]) -> Vec<usize> {
    let mut result = vec![1usize; shapes[0].len()];
    for shape in shapes {
        assert_eq!(shape.len(), result.len(), "log value ranks differ");
        for (extent, &dim) in result.iter_mut().zip(shape) {
            if dim != 1 {
                assert!(*extent == 1 || *extent == dim, "log value shapes do not broadcast");
                *extent = dim;
            }
        }
    }
    result
}

fn forward_meta(left_high: &TensorSpec, left_low: &TensorSpec, right_high: &TensorSpec, right_low: &TensorSpec,
    _subtract: &bool) -> (TensorSpec, TensorSpec) {
    let shape = broadcast([&left_high.shape, &left_low.shape, &right_high.shape, &right_low.shape]);
    let output = TensorSpec::new(Shape::from(shape), DType::F32);
    (output.clone(), output)
}

#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait LogValueAddOps: Backend {
    /// Inputs of equal rank; size-one dimensions broadcast.
    #[fusion(meta = forward_meta)]
    fn log_value_add(left_high: FloatTensor<Self>, left_low: FloatTensor<Self>, right_high: FloatTensor<Self>,
        right_low: FloatTensor<Self>, subtract: bool) -> (FloatTensor<Self>, FloatTensor<Self>);
}

/// Offset in `view` of the element at output coordinate `coordinate` along the compile-time `dim`.
/// A size-one input dimension broadcasts; otherwise its extent equals the output's.
#[cube]
fn term(view: &View<f32>, #[comptime] dim: usize, coordinate: usize) -> usize {
    if view.shape(dim) == 1 { 0usize } else { coordinate * view.stride(dim) }
}

/// `rank` is compile-time so every shape/stride lookup uses a constant dimension index,
/// as the other circuit kernels do.
#[cube(launch, address_type = "dynamic")]
fn add_kernel(left_high: &View<f32>, left_low: &View<f32>, right_high: &View<f32>, right_low: &View<f32>,
    output_high: &mut View<f32>, output_low: &mut View<f32>, #[comptime] rank: usize, #[comptime] subtract: bool) {
    // `index` counts logical elements. Allocations may be row-pitched (CUDA pads rows), so the
    // outputs are addressed through their strides like the inputs, never as a flat buffer.
    let index = ABSOLUTE_POS as usize;
    let mut elements = 1usize;
    #[unroll]
    for dim in 0..rank {
        elements *= output_high.shape(dim);
    }
    if index >= elements { terminate!(); }
    let mut remainder = index;
    let mut left_high_at = 0usize;
    let mut left_low_at = 0usize;
    let mut right_high_at = 0usize;
    let mut right_low_at = 0usize;
    let mut output_high_at = 0usize;
    let mut output_low_at = 0usize;
    #[unroll]
    for step in 0..rank {
        let dim = comptime!(rank - 1 - step);
        let extent = output_high.shape(dim);
        let coordinate = remainder % extent;
        remainder /= extent;
        left_high_at += term(left_high, dim, coordinate);
        left_low_at += term(left_low, dim, coordinate);
        right_high_at += term(right_high, dim, coordinate);
        right_low_at += term(right_low, dim, coordinate);
        output_high_at += coordinate * output_high.stride(dim);
        output_low_at += coordinate * output_low.stride(dim);
    }
    let left = LogPair { high: left_high[left_high_at], low: left_low[left_low_at] };
    let mut high = right_high[right_high_at];
    let mut low = right_low[right_low_at];
    if comptime!(subtract) {
        high = -high;
        low = -low;
    }
    let result = add_pair(left, LogPair { high, low });
    output_high[output_high_at] = result.high;
    output_low[output_low_at] = result.low;
}

fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let groups = elements.div_ceil(128);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "log value addition exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}

impl LogValueAddOps for CubeBackend {
    fn log_value_add(left_high: CubeTensor, left_low: CubeTensor, right_high: CubeTensor, right_low: CubeTensor,
        subtract: bool) -> (CubeTensor, CubeTensor) {
        let shape = Shape::from(broadcast([&left_high.shape(), &left_low.shape(), &right_high.shape(), &right_low.shape()]));
        let output_high = Self::float_empty(shape.clone(), &left_high.device, DType::F32.into());
        let output_low = Self::float_empty(shape.clone(), &left_high.device, DType::F32.into());
        let elements = shape.num_elements();
        if elements > 0 {
            let client = left_high.client.clone();
            add_kernel::launch(&client, dispatch(&client, elements), CubeDim::new_1d(128),
                circuit_address_type([&left_high, &left_low, &right_high, &right_low, &output_high, &output_low]),
                left_high.into_tensor_arg(), left_low.into_tensor_arg(), right_high.into_tensor_arg(),
                right_low.into_tensor_arg(), output_high.clone().into_tensor_arg(), output_low.clone().into_tensor_arg(),
                shape.num_dims(), subtract);
        }
        (output_high, output_low)
    }
}

impl<B: Backend + LogValueAddOps, C: CheckpointStrategy> LogValueAddOps for Autodiff<B, C> {
    fn log_value_add(left_high: FloatTensor<Self>, left_low: FloatTensor<Self>, right_high: FloatTensor<Self>,
        right_low: FloatTensor<Self>, subtract: bool) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct AddBackward;
        impl<B: Backend> Backward<B, 4> for AddBackward {
            type State = (bool, [Vec<usize>; 4]);
            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let grad = grads.consume::<B>(&ops.node);
                let (subtract, shapes) = ops.state;
                let output = grad.shape().to_vec();
                // Sum the adjoint over the dimensions an input was broadcast along.
                let reduce = |mut value: B::FloatTensorPrimitive, shape: &[usize]| {
                    for (dim, (&input, &out)) in shape.iter().zip(output.iter()).enumerate() {
                        if input == 1 && out != 1 { value = B::float_sum_dim(value, dim); }
                    }
                    value
                };
                let negated = if subtract { Some(B::float_neg(grad.clone())) } else { None };
                for (index, node) in ops.parents.into_iter().enumerate() {
                    let Some(node) = node else { continue };
                    let source = match (&negated, index >= 2) { (Some(negated), true) => negated.clone(), _ => grad.clone() };
                    grads.register::<B>(node.id, reduce(source, &shapes[index]));
                }
            }
        }
        let nodes = [left_high.node(), left_low.node(), right_high.node(), right_low.node()];
        let shapes = [left_high.shape().to_vec(), left_low.shape().to_vec(), right_high.shape().to_vec(), right_low.shape().to_vec()];
        let (high, low) = B::log_value_add(left_high.into_primitive(), left_low.into_primitive(),
            right_high.into_primitive(), right_low.into_primitive(), subtract);
        let high = match AddBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((subtract, shapes), high),
            OpsKind::UnTracked(prep) => prep.finish(high),
        };
        (high, Self::from_inner(low))
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod address_tests {
    use super::*;

    #[test]
    fn circuit_address_width_preserves_large_strides_without_tensor_allocation_cpu() {
        // Only host metadata is constructed: the logical tensor has two
        // elements, but its second element is beyond signed-I32 coordinates.
        for stride in [(1usize << 31) + 17, (1usize << 32) + 17] {
            let shape = [2usize, 1, 1];
            let strides = [stride, 1, 1];
            let last = shape.iter().zip(strides).map(|(&size, step)| (size - 1) * step).sum::<usize>();
            assert_eq!(last, stride);
            let required = AddressType::from_len(last + 1);
            let actual = metadata_address_type(&shape, &strides, required);
            assert_eq!(actual, if stride > u32::MAX as usize { AddressType::U64 } else { AddressType::U32 });
            assert_eq!(last as u64, stride as u64);
        }
        // A broadcast can have a large logical product with tiny storage; its
        // dispatch/bounds arithmetic must still not wrap at 2^32.
        assert_eq!(metadata_address_type(&[65536, 65536], &[0, 0], AddressType::U32), AddressType::U64);
        // Even a size-one dimension's metadata must retain its entire stride.
        assert_eq!(metadata_address_type(&[1], &[(1usize << 32) + 17], AddressType::U32), AddressType::U64);
        // Zero storage does not excuse truncating a different raw dimension;
        // nor may an overflowing host product silently select U32.
        assert_eq!(metadata_address_type(&[0, 1usize << 32], &[0, 0], AddressType::U32), AddressType::U64);
        assert_eq!(metadata_address_type(&[usize::MAX, 2], &[0, 0], AddressType::U32), AddressType::U64);
    }
}
