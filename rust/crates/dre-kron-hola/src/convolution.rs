//! Document-local short depthwise convolution with a fused forward and analytic gradients.

use burn::backend::{
    AutodiffBackend, Backend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor},
    wgpu::{CubeBackend, CubeTensor},
};
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;
use burn::cubecl::prelude::*;
use cubecl::frontend::Tensor as View;
use dre_core::BatchLayout;

// Keep the tap gradient's partials small while giving long packed rows more groups.
const TOKEN_TILE: usize = 128;

pub(crate) fn causal_depthwise(input: Tensor<3>, weight: Tensor<2>, layout: &BatchLayout) -> Tensor<3> {
    let [batch, tokens, channels] = input.dims();
    let [kernel, width] = weight.dims();
    assert_eq!([batch, tokens], [layout.host.batch(), layout.host.tokens()]);
    assert_eq!(width, channels);
    assert!(batch > 0 && kernel > 0 && tokens > 0 && channels > 0);
    assert_eq!(input.dtype(), DType::F32);
    assert_eq!(weight.dtype(), DType::F32);
    Tensor::from_dispatch(Dispatch::depthwise(
        input.into_dispatch(), weight.into_dispatch(),
        layout.doc_start.clone().into_dispatch(), layout.doc_end.clone().into_dispatch(),
    ))
}

fn forward_meta(x: &TensorSpec, _w: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec) -> TensorSpec {
    x.clone()
}

fn backward_meta(x: &TensorSpec, w: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec, _g: &TensorSpec)
    -> (TensorSpec, TensorSpec) {
    (x.clone(), w.clone())
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait DepthwiseOps: Backend {
    #[fusion(meta = forward_meta)]
    fn depthwise(x: FloatTensor<Self>, w: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta = backward_meta)]
    fn depthwise_backward(x: FloatTensor<Self>, w: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>,
        upstream: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[cube]
fn token_position<I: Int>(positions: &View<I>, b: usize, t: usize) -> i32 {
    i32::cast_from(positions[b * positions.stride(0) + t * positions.stride(1)])
}

#[cube]
fn source_index<F: Float>(x: &View<F>, b: usize, t: usize, c: usize) -> usize {
    b * x.stride(0) + t * x.stride(1) + c * x.stride(2)
}

// Both directions use the same per-document token ordering as the tensor they read.
#[cube(launch)]
fn token_kernel<I: Int>(
    x: &View<f32>, taps: &View<f32>, starts: &View<I>, ends: &View<I>, out: &mut View<f32>,
    #[comptime] transpose: bool, #[define(I)] _positions: ElemType,
) {
    let index = ABSOLUTE_POS as usize;
    let channels = x.shape(2);
    let time = x.shape(1);
    let row = index / (time * channels);
    if row >= x.shape(0) { terminate!(); }
    let time_index = index / channels % time;
    let channel = index % channels;
    let first = token_position(starts, row, time_index);
    let last = token_position(ends, row, time_index);
    let mut total = 0.0f32;
    if last >= first {
        let reach = if comptime!(transpose) {
            last as usize - time_index
        } else {
            time_index - first as usize
        };
        let count = usize::min(taps.shape(0), reach + 1usize);
        let mut tap = 0usize;
        while tap < count {
            let neighbor = if comptime!(transpose) { time_index + tap } else { time_index - tap };
            let value = x[source_index(x, row, neighbor, channel)];
            total += value * taps[tap * taps.stride(0) + channel * taps.stride(1)];
            tap += 1usize;
        }
    }
    let dst = row * out.stride(0) + time_index * out.stride(1) + channel * out.stride(2);
    out[dst] = total;
}

#[cube(launch)]
fn tap_partials_kernel<I: Int>(
    x: &View<f32>, upstream: &View<f32>, starts: &View<I>, ends: &View<I>,
    partials: &mut View<f32>, #[define(I)] _positions: ElemType,
) {
    let index = ABSOLUTE_POS as usize;
    let channels = x.shape(2);
    let taps = partials.shape(1);
    let tile = index / (taps * channels);
    if tile >= partials.shape(0) { terminate!(); }
    let tap = index / channels % taps;
    let channel = index % channels;
    let time = x.shape(1);
    let mut flat = tile * TOKEN_TILE;
    let end = usize::min(flat + TOKEN_TILE, x.shape(0) * time);
    let mut total = 0.0f32;
    while flat < end {
        let row = flat / time;
        let token = flat % time;
        let first = token_position(starts, row, token);
        let last = token_position(ends, row, token);
        if last >= first && token >= first as usize + tap {
            total += x[source_index(x, row, token - tap, channel)] * upstream[source_index(upstream, row, token, channel)];
        }
        flat += 1usize;
    }
    let dst = tile * partials.stride(0) + tap * partials.stride(1) + channel * partials.stride(2);
    partials[dst] = total;
}

fn token_mix(x: CubeTensor, w: CubeTensor, starts: CubeTensor, ends: CubeTensor, transpose: bool) -> CubeTensor {
    let shape = x.shape();
    let groups = shape.num_elements().div_ceil(128);
    let out = CubeBackend::float_empty(shape, &x.device, DType::F32.into());
    let positions = dtype_to_storage_type(starts.dtype);
    assert_eq!(starts.dtype, ends.dtype);
    token_kernel::launch(
        &x.client.clone(), crate::kron::count(&x, groups), CubeDim::new_1d(128),
        x.into_tensor_arg(), w.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
        out.clone().into_tensor_arg(), transpose, positions,
    );
    out
}

impl DepthwiseOps for CubeBackend {
    fn depthwise(x: CubeTensor, w: CubeTensor, starts: CubeTensor, ends: CubeTensor) -> CubeTensor {
        token_mix(x, w, starts, ends, false)
    }

    fn depthwise_backward(x: CubeTensor, w: CubeTensor, starts: CubeTensor, ends: CubeTensor, upstream: CubeTensor)
        -> (CubeTensor, CubeTensor) {
        let [batch, time, channels] = x.shape().dims::<3>();
        let [taps, _] = w.shape().dims::<2>();
        let tiles = (batch * time).div_ceil(TOKEN_TILE);
        let dx = token_mix(upstream.clone(), w, starts.clone(), ends.clone(), true);
        let part_shape = Shape::from([tiles, taps, channels]);
        let groups = part_shape.num_elements().div_ceil(128);
        let partials = Self::float_empty(part_shape, &x.device, DType::F32.into());
        let positions = dtype_to_storage_type(starts.dtype);
        tap_partials_kernel::launch(
            &x.client.clone(), crate::kron::count(&x, groups), CubeDim::new_1d(128),
            x.into_tensor_arg(), upstream.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(),
            partials.clone().into_tensor_arg(), positions,
        );
        let dw = Self::float_reshape(Self::float_sum_dim(partials, 0), Shape::from([taps, channels]));
        (dx, dw)
    }
}

impl<B: Backend + DepthwiseOps, C: CheckpointStrategy> DepthwiseOps for Autodiff<B, C> {
    fn depthwise(x: FloatTensor<Self>, w: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct DepthwiseBackward;
        impl<B: Backend + DepthwiseOps> Backward<B, 2> for DepthwiseBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, IntTensor<B>, IntTensor<B>);
            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let upstream = grads.consume::<B>(&ops.node);
                let (x, w, starts, ends) = ops.state;
                let (dx, dw) = B::depthwise_backward(x, w, starts, ends, upstream);
                if let Some(node) = &ops.parents[0] { grads.register::<B>(node.id, dx); }
                if let Some(node) = &ops.parents[1] { grads.register::<B>(node.id, dw); }
            }
        }
        let parents = [x.node(), w.node()];
        let (x, w) = (x.into_primitive(), w.into_primitive());
        match DepthwiseBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let out = B::depthwise(x.clone(), w.clone(), starts.clone(), ends.clone());
                prep.finish((x, w, starts, ends), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::depthwise(x, w, starts, ends)),
        }
    }

    fn depthwise_backward(x: FloatTensor<Self>, w: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>,
        upstream: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dw) = B::depthwise_backward(x.into_primitive(), w.into_primitive(), starts, ends, upstream.into_primitive());
        (Self::from_inner(dx), Self::from_inner(dw))
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod cpu {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    use burn::tensor::TensorData;

    fn position(tensor: &NdArrayTensor, row: usize, token: usize) -> i64 {
        match tensor {
            NdArrayTensor::I32(x) => i64::from(x.view()[[row, token]]),
            NdArrayTensor::I64(x) => x.view()[[row, token]],
            _ => panic!("depthwise convolution needs integer document positions"),
        }
    }

    impl DepthwiseOps for NdArray {
        fn depthwise(x: NdArrayTensor, w: NdArrayTensor, starts: NdArrayTensor, ends: NdArrayTensor) -> NdArrayTensor {
            let shape = x.shape();
            let [batch, time, channels] = shape.dims::<3>();
            let taps = w.shape()[0];
            let (NdArrayTensor::F32(x), NdArrayTensor::F32(w)) = (&x, &w) else {
                panic!("depthwise convolution needs FP32 values and taps")
            };
            let (x, w) = (x.view(), w.view());
            let mut out = vec![0.0f32; shape.num_elements()];
            for row in 0..batch {
                for token in 0..time {
                    let first = position(&starts, row, token);
                    if position(&ends, row, token) < first { continue; }
                    for tap in 0..taps.min(token - first as usize + 1) {
                        for c in 0..channels {
                            out[(row * time + token) * channels + c] += x[[row, token - tap, c]] * w[[tap, c]];
                        }
                    }
                }
            }
            Self::float_from_data(TensorData::new(out, shape), &Default::default())
        }

        fn depthwise_backward(x: NdArrayTensor, w: NdArrayTensor, starts: NdArrayTensor, ends: NdArrayTensor,
            upstream: NdArrayTensor) -> (NdArrayTensor, NdArrayTensor) {
            let x_shape = x.shape();
            let w_shape = w.shape();
            let [batch, time, channels] = x_shape.dims::<3>();
            let taps = w_shape[0];
            let (NdArrayTensor::F32(x), NdArrayTensor::F32(w), NdArrayTensor::F32(dy)) = (&x, &w, &upstream) else {
                panic!("depthwise convolution needs FP32 values and gradients")
            };
            let (x, w, dy) = (x.view(), w.view(), dy.view());
            let mut dx = vec![0.0f32; x_shape.num_elements()];
            let mut dw = vec![0.0f32; w_shape.num_elements()];
            for row in 0..batch {
                for token in 0..time {
                    let first = position(&starts, row, token);
                    if position(&ends, row, token) < first { continue; }
                    for tap in 0..taps.min(token - first as usize + 1) {
                        for c in 0..channels {
                            let g = dy[[row, token, c]];
                            dx[(row * time + token - tap) * channels + c] += g * w[[tap, c]];
                            dw[tap * channels + c] += g * x[[row, token - tap, c]];
                        }
                    }
                }
            }
            (Self::float_from_data(TensorData::new(dx, x_shape), &Default::default()),
             Self::float_from_data(TensorData::new(dw, w_shape), &Default::default()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::{Device, TensorData};
    use dre_core::DocumentLayout;

    #[test]
    fn wave5c_depthwise_tiled_tap_vjp_cube_cpu() {
        let cpu = cubecl::Device::cpu().expect("enable the CubeCL CPU runtime for this kernel test");
        let device = Device::new(cpu).autodiff();
        let docs = [vec![2, 127], vec![1], vec![]];
        let time = 130;
        let shape = [docs.len(), time, 2];
        let layout = BatchLayout::new(DocumentLayout::packed(docs.to_vec(), time), &device);
        let mut input = vec![f32::NAN; shape.iter().product()];
        let mut upstream = input.clone();
        let taps = [1.0f32, 2.0, -0.5, 0.25, 0.5, -0.5];
        let mut output = vec![0.0f32; input.len()];
        let mut dx = output.clone();
        let mut dw = vec![0.0f32; taps.len()];
        for (row, documents) in docs.iter().enumerate() {
            let first = row * time * 2;
            let used = documents.iter().sum::<usize>() * 2;
            for index in first..first + used {
                input[index] = (index % 11) as f32 - 5.0;
                upstream[index] = (index % 7) as f32 - 3.0;
            }
            let mut first = first;
            for &length in documents {
                for token in 0..length {
                    for lag in 0..3.min(token + 1) {
                        for channel in 0..2 {
                            let target = first + token * 2 + channel;
                            let source = first + (token - lag) * 2 + channel;
                            let tap = lag * 2 + channel;
                            output[target] += input[source] * taps[tap];
                            dx[source] += upstream[target] * taps[tap];
                            dw[tap] += upstream[target] * input[source];
                        }
                    }
                }
                first += length * 2;
            }
        }
        let x = Tensor::from_data(TensorData::new(input, shape), &device).require_grad();
        let w = Tensor::from_data(TensorData::new(taps.to_vec(), [3, 2]), &device).require_grad();
        let expected = causal_depthwise(x.clone(), w.clone(), &layout);
        assert_eq!(expected.clone().into_data().try_to_vec::<f32>().unwrap(), output);
        let dy = Tensor::from_data(TensorData::new(upstream, shape), &device);
        let grads = (expected * dy).sum().backward();
        assert_eq!(x.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(), dx);
        assert_eq!(w.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap(), dw);
    }
}
