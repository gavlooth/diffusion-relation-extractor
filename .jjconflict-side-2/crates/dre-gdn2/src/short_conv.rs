//! Document-local short convolution, with one tape entry and an explicit transpose.
use burn::backend::{Backend, AutodiffBackend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Tensor, Int as TensorInt};
use burn::tensor::DType;

fn forward_meta(x: &TensorSpec, _w: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec) -> TensorSpec { x.clone() }
fn backward_meta(x: &TensorSpec, w: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _grad: &TensorSpec) -> (TensorSpec, TensorSpec) { (x.clone(), w.clone()) }

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait ShortConvOps: Backend {
    #[fusion(meta = forward_meta)]
    fn short_conv(x: FloatTensor<Self>, w: FloatTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta = backward_meta)]
    fn short_conv_backward(x: FloatTensor<Self>, w: FloatTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
}

pub(super) fn forward(x: Tensor<3>, w: Tensor<2>, start: Tensor<2, TensorInt>, end: Tensor<2, TensorInt>) -> Tensor<3> {
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(w.dtype(), DType::F32);
    Tensor::from_dispatch(Dispatch::short_conv(x.into_dispatch(), w.into_dispatch(), start.into_dispatch(), end.into_dispatch()))
}

// float_empty may return row-aligned storage. Threads enumerate logical elements;
// every output address must use that tensor's strides, just like its input reads.
#[cube(launch)]
fn forward_kernel<I: Int>(x: &View<f32>, w: &View<f32>, start: &View<I>, end: &View<I>, out: &mut View<f32>, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= out.shape(0) * out.shape(1) * out.shape(2) { terminate!(); }
    let channels = x.shape(2); let tokens = x.shape(1);
    let c = index % channels; let t = (index / channels) % tokens; let b = index / (channels * tokens);
    let s = i32::cast_from(start[b * start.stride(0) + t * start.stride(1)]);
    let e = i32::cast_from(end[b * end.stride(0) + t * end.stride(1)]);
    let mut total = 0.0f32;
    let mut lag = 0usize;
    while lag < w.shape(0) {
        let mut value = 0.0f32;
        if e >= s && t as i32 - s >= lag as i32 && t >= lag {
            value = x[b * x.stride(0) + (t - lag) * x.stride(1) + c * x.stride(2)];
        }
        let product = value * w[lag * w.stride(0) + c * w.stride(1)];
        total += product;
        lag += 1;
    }
    let destination = b * out.stride(0) + t * out.stride(1) + c * out.stride(2);
    out[destination] = total;
}

#[cube(launch)]
fn input_backward_kernel<I: Int>(w: &View<f32>, start: &View<I>, end: &View<I>, grad: &View<f32>, dx: &mut View<f32>, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= dx.shape(0) * dx.shape(1) * dx.shape(2) { terminate!(); }
    let channels = dx.shape(2); let tokens = dx.shape(1);
    let c = index % channels; let t = (index / channels) % tokens; let b = index / (channels * tokens);
    let mut total = 0.0f32;
    let mut remaining = w.shape(0);
    while remaining > 0 {
        remaining -= 1; let lag = remaining; let target = t + lag;
        if target < tokens {
            let s = i32::cast_from(start[b * start.stride(0) + target * start.stride(1)]);
            let e = i32::cast_from(end[b * end.stride(0) + target * end.stride(1)]);
            if e >= s && t as i32 >= s {
                let product = grad[b * grad.stride(0) + target * grad.stride(1) + c * grad.stride(2)] * w[lag * w.stride(0) + c * w.stride(1)];
                total += product;
            }
        }
    }
    let destination = b * dx.stride(0) + t * dx.stride(1) + c * dx.stride(2);
    dx[destination] = total;
}

#[cube(launch)]
fn weight_backward_kernel<I: Int>(x: &View<f32>, start: &View<I>, end: &View<I>, grad: &View<f32>, dw: &mut View<f32>, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= dw.shape(0) * dw.shape(1) { terminate!(); }
    let channels = x.shape(2); let lag = index / channels; let c = index % channels;
    let mut total = 0.0f32; let mut b = 0usize;
    while b < x.shape(0) {
        let mut row_sum = 0.0f32; let mut t = 0usize;
        while t < x.shape(1) {
            let s = i32::cast_from(start[b * start.stride(0) + t * start.stride(1)]);
            let e = i32::cast_from(end[b * end.stride(0) + t * end.stride(1)]);
            let mut value = 0.0f32;
            if e >= s && t as i32 - s >= lag as i32 && t >= lag {
                value = x[b * x.stride(0) + (t - lag) * x.stride(1) + c * x.stride(2)];
            }
            let product = value * grad[b * grad.stride(0) + t * grad.stride(1) + c * grad.stride(2)];
            row_sum += product; t += 1;
        }
        total += row_sum; b += 1;
    }
    let destination = lag * dw.stride(0) + c * dw.stride(1);
    dw[destination] = total;
}

fn cubes(client: &Client, count: usize) -> CubeCount {
    let groups = count.div_ceil(256);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}
impl ShortConvOps for CubeBackend {
    fn short_conv(x: CubeTensor, w: CubeTensor, start: CubeTensor, end: CubeTensor) -> CubeTensor {
        let out = Self::float_empty(x.shape(), &x.device, DType::F32.into());
        if out.shape().num_elements() > 0 {
            let client = x.client.clone(); let ty = dtype_to_storage_type(start.dtype);
            forward_kernel::launch(&client, cubes(&client, out.shape().num_elements()), CubeDim::new_1d(256), x.into_tensor_arg(), w.into_tensor_arg(), start.into_tensor_arg(), end.into_tensor_arg(), out.clone().into_tensor_arg(), ty);
        }
        out
    }
    fn short_conv_backward(x: CubeTensor, w: CubeTensor, start: CubeTensor, end: CubeTensor, grad: CubeTensor) -> (CubeTensor, CubeTensor) {
        let dx = Self::float_empty(x.shape(), &x.device, DType::F32.into());
        let dw = Self::float_empty(w.shape(), &w.device, DType::F32.into());
        let client = x.client.clone(); let ty = dtype_to_storage_type(start.dtype);
        if dx.shape().num_elements() > 0 {
            input_backward_kernel::launch(&client, cubes(&client, dx.shape().num_elements()), CubeDim::new_1d(256), w.clone().into_tensor_arg(), start.clone().into_tensor_arg(), end.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dx.clone().into_tensor_arg(), ty);
        }
        if dw.shape().num_elements() > 0 {
            weight_backward_kernel::launch(&client, cubes(&client, dw.shape().num_elements()), CubeDim::new_1d(256), x.into_tensor_arg(), start.into_tensor_arg(), end.into_tensor_arg(), grad.into_tensor_arg(), dw.clone().into_tensor_arg(), ty);
        }
        (dx, dw)
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod cpu {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    use burn::tensor::TensorData;

    fn integer(tensor: &NdArrayTensor, b: usize, t: usize) -> i64 {
        match tensor {
            NdArrayTensor::I64(storage) => storage.view()[[b, t]],
            NdArrayTensor::I32(storage) => i64::from(storage.view()[[b, t]]),
            _ => panic!("document limits require integer storage"),
        }
    }
    impl ShortConvOps for NdArray {
        fn short_conv(x: NdArrayTensor, w: NdArrayTensor, start: NdArrayTensor, end: NdArrayTensor) -> NdArrayTensor {
            let shape = x.shape(); let [batch, tokens, channels] = shape.dims::<3>();
            let (NdArrayTensor::F32(xs), NdArrayTensor::F32(ws)) = (&x, &w) else { panic!("short convolution requires FP32"); };
            let x = xs.view(); let w = ws.view();
            let mut output = vec![0.0f32; batch * tokens * channels];
            for b in 0..batch { for t in 0..tokens { for c in 0..channels {
                let s = integer(&start, b, t); let e = integer(&end, b, t);
                let mut total = 0.0f32;
                for lag in 0..w.shape()[0] {
                    let value = if e >= s && t >= lag && t as i64 - s >= lag as i64 { x[[b, t - lag, c]] } else { 0.0 };
                    total += value * w[[lag, c]];
                }
                output[(b * tokens + t) * channels + c] = total;
            }}}
            Self::float_from_data(TensorData::new(output, shape), &Default::default())
        }
        fn short_conv_backward(x: NdArrayTensor, w: NdArrayTensor, start: NdArrayTensor, end: NdArrayTensor, grad: NdArrayTensor) -> (NdArrayTensor, NdArrayTensor) {
            let shape = x.shape(); let wshape = w.shape(); let [batch, tokens, channels] = shape.dims::<3>();
            let (NdArrayTensor::F32(xs), NdArrayTensor::F32(ws), NdArrayTensor::F32(gs)) = (&x, &w, &grad) else { panic!("short convolution requires FP32"); };
            let x = xs.view(); let w = ws.view(); let grad = gs.view();
            let mut dx = vec![0.0f32; batch * tokens * channels];
            let mut dw = vec![0.0f32; wshape.num_elements()];
            for b in 0..batch { for t in 0..tokens { for c in 0..channels {
                let mut total = 0.0f32;
                for lag in (0..w.shape()[0]).rev() {
                    let target = t + lag;
                    if target < tokens && integer(&end, b, target) >= integer(&start, b, target) && t as i64 >= integer(&start, b, target) {
                        total += grad[[b, target, c]] * w[[lag, c]];
                    }
                }
                dx[(b * tokens + t) * channels + c] = total;
            }}}
            for lag in 0..w.shape()[0] { for c in 0..channels {
                let mut total = 0.0f32;
                for b in 0..batch {
                    let mut row_sum = 0.0f32;
                    for t in 0..tokens {
                        let s = integer(&start, b, t); let e = integer(&end, b, t);
                        let value = if e >= s && t >= lag && t as i64 - s >= lag as i64 { x[[b, t - lag, c]] } else { 0.0 };
                        row_sum += value * grad[[b, t, c]];
                    }
                    total += row_sum;
                }
                dw[lag * channels + c] = total;
            }}
            (Self::float_from_data(TensorData::new(dx, shape), &Default::default()), Self::float_from_data(TensorData::new(dw, wshape), &Default::default()))
        }
    }
}

impl<B: Backend + ShortConvOps, C: CheckpointStrategy> ShortConvOps for Autodiff<B, C> {
    fn short_conv(x: FloatTensor<Self>, w: FloatTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)] struct ShortBackward;
        impl<B: Backend + ShortConvOps> Backward<B, 2> for ShortBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, IntTensor<B>, IntTensor<B>);
            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let grad = grads.consume::<B>(&ops.node);
                let (x, w, start, end) = ops.state;
                let (dx, dw) = B::short_conv_backward(x, w, start, end, grad);
                if let Some(parent) = &ops.parents[0] { grads.register::<B>(parent.id, dx); }
                if let Some(parent) = &ops.parents[1] { grads.register::<B>(parent.id, dw); }
            }
        }
        let nodes = [x.node(), w.node()]; let x = x.into_primitive(); let w = w.into_primitive();
        let output = B::short_conv(x.clone(), w.clone(), start.clone(), end.clone());
        match ShortBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((x, w, start, end), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn short_conv_backward(x: FloatTensor<Self>, w: FloatTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (dx, dw) = B::short_conv_backward(x.into_primitive(), w.into_primitive(), start, end, grad.into_primitive());
        (Self::from_inner(dx), Self::from_inner(dw))
    }
}
