//! Adjacent-pair rotary transform. Its adjoint needs only the cached coefficients
//! and document metadata, regardless of how many heads share them.

use burn::backend::{
    AutodiffBackend, Backend, Dispatch, TensorMetadata,
    autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    backend_extension,
    cubecl::dtype_to_storage_type,
    fusion::custom::TensorSpec,
    ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor},
    wgpu::{CubeBackend, CubeTensor},
};
use burn::cubecl::frontend::Tensor as View;
use burn::cubecl::prelude::*;
use burn::prelude::{Int as TensorInt, Tensor};
use burn::tensor::DType;

fn rotary_meta(
    input: &TensorSpec,
    _cosine: &TensorSpec,
    _sine: &TensorSpec,
    _ends: &TensorSpec,
    _inverse: &bool,
) -> TensorSpec {
    input.clone()
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait RotaryOps: Backend {
    #[fusion(meta = rotary_meta)]
    fn rotate_pairs(
        input: FloatTensor<Self>,
        cosine: FloatTensor<Self>,
        sine: FloatTensor<Self>,
        ends: IntTensor<Self>,
        inverse: bool,
    ) -> FloatTensor<Self>;
}

#[cube(launch)]
fn rotate_kernel<I: Int>(
    input: &View<f32>,
    cosine: &View<f32>,
    sine: &View<f32>,
    ends: &View<I>,
    output: &mut View<f32>,
    #[comptime] inverse: bool,
    #[define(I)] _dtype: ElemType,
) {
    let element = ABSOLUTE_POS as usize;
    let channels = input.shape(3);
    let pairs = channels / 2usize;
    let time = input.shape(2);
    let heads = input.shape(1);
    let b = element / (pairs * time * heads);
    if b >= input.shape(0) {
        terminate!();
    }
    let h = element / (pairs * time) % heads;
    let t = element / pairs % time;
    let i = element % pairs;
    let channel = 2usize * i;
    let mut real = 0.0f32;
    let mut imag = 0.0f32;
    if ends[b * ends.stride(0) + t * ends.stride(1)] >= I::cast_from(t as u32) {
        let c = cosine[b * cosine.stride(0) + t * cosine.stride(1) + i * cosine.stride(2)];
        let mut s = sine[b * sine.stride(0) + t * sine.stride(1) + i * sine.stride(2)];
        if comptime!(inverse) {
            s = -s;
        }
        let src = b * input.stride(0)
            + h * input.stride(1)
            + t * input.stride(2)
            + channel * input.stride(3);
        let x = input[src];
        let y = input[src + input.stride(3)];
        real = x * c - y * s;
        imag = y * c + x * s;
    }
    let dst = b * output.stride(0)
        + h * output.stride(1)
        + t * output.stride(2)
        + channel * output.stride(3);
    let next = dst + output.stride(3);
    output[dst] = real;
    output[next] = imag;
}

impl RotaryOps for CubeBackend {
    fn rotate_pairs(
        input: CubeTensor,
        cosine: CubeTensor,
        sine: CubeTensor,
        ends: CubeTensor,
        inverse: bool,
    ) -> CubeTensor {
        let shape = input.shape();
        let count = shape.num_elements() / 2;
        let output = Self::float_empty(shape, &input.device, DType::F32.into());
        if count > 0 {
            let client = input.client.clone();
            let dtype = dtype_to_storage_type(ends.dtype);
            let dispatch =
                crate::attention_kernel::attention_cube_count(&client, count.div_ceil(128));
            rotate_kernel::launch(
                &client,
                dispatch,
                CubeDim::new_1d(128),
                input.into_tensor_arg(),
                cosine.into_tensor_arg(),
                sine.into_tensor_arg(),
                ends.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                inverse,
                dtype,
            );
        }
        output
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod cpu {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    use burn::tensor::TensorData;

    impl RotaryOps for NdArray {
        fn rotate_pairs(
            input: NdArrayTensor,
            cosine: NdArrayTensor,
            sine: NdArrayTensor,
            ends: NdArrayTensor,
            inverse: bool,
        ) -> NdArrayTensor {
            let shape = input.shape();
            let elements = shape.num_elements();
            let [batch, heads, time, channels] = shape.dims::<4>();
            let (NdArrayTensor::F32(x), NdArrayTensor::F32(c), NdArrayTensor::F32(s)) =
                (&input, &cosine, &sine)
            else {
                panic!("rotary coefficients and source projections require FP32");
            };
            let (x, c, s) = (x.view(), c.view(), s.view());
            let mut out = vec![0.0f32; elements];
            for b in 0..batch {
                for t in 0..time {
                    let end = match &ends {
                        NdArrayTensor::I32(v) => i64::from(v.view()[[b, t]]),
                        NdArrayTensor::I64(v) => v.view()[[b, t]],
                        _ => panic!("rotary document ends require integer storage"),
                    };
                    if end < t as i64 {
                        continue;
                    }
                    for h in 0..heads {
                        let first = ((b * heads + h) * time + t) * channels;
                        for d in (0..channels).step_by(2) {
                            let coeff = [b, t, d / 2];
                            let cos = c[coeff];
                            let sin = if inverse { -s[coeff] } else { s[coeff] };
                            let even = x[[b, h, t, d]];
                            let odd = x[[b, h, t, d + 1]];
                            out[first + d] = even * cos - odd * sin;
                            out[first + d + 1] = odd * cos + even * sin;
                        }
                    }
                }
            }
            Self::float_from_data(TensorData::new(out, shape), &Default::default())
        }
    }
}

impl<B: Backend + RotaryOps, C: CheckpointStrategy> RotaryOps for Autodiff<B, C> {
    fn rotate_pairs(
        input: FloatTensor<Self>,
        cosine: FloatTensor<Self>,
        sine: FloatTensor<Self>,
        ends: IntTensor<Self>,
        inverse: bool,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct RotateBackward;

        impl<B: Backend + RotaryOps> Backward<B, 1> for RotateBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, IntTensor<B>, bool);

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _: &mut Checkpointer,
            ) {
                let upstream = grads.consume::<B>(&ops.node);
                if let Some(parent) = &ops.parents[0] {
                    let (cosine, sine, ends, inverse) = ops.state;
                    let grad = B::rotate_pairs(upstream, cosine, sine, ends, !inverse);
                    grads.register::<B>(parent.id, grad);
                }
            }
        }

        let node = input.node();
        let cosine = Self::inner(cosine);
        let sine = Self::inner(sine);
        let output = B::rotate_pairs(
            input.into_primitive(),
            cosine.clone(),
            sine.clone(),
            ends.clone(),
            inverse,
        );
        match RotateBackward
            .prepare::<C>([node])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => prep.finish((cosine, sine, ends, inverse), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
}

pub(crate) fn rotate(
    input: Tensor<4>,
    cosine: Tensor<3>,
    sine: Tensor<3>,
    ends: Tensor<2, TensorInt>,
) -> Tensor<4> {
    assert_eq!(input.dtype(), DType::F32);
    let ends = ends.inner();
    let (cosine, sine, ends) = if let Some(strategy) = input.gradient_checkpointing_strategy() {
        (
            cosine
                .autodiff()
                .with_gradient_checkpointing_strategy(strategy),
            sine.autodiff()
                .with_gradient_checkpointing_strategy(strategy),
            ends.autodiff()
                .with_gradient_checkpointing_strategy(strategy),
        )
    } else {
        (cosine, sine, ends)
    };
    Tensor::from_dispatch(Dispatch::rotate_pairs(
        input.into_dispatch(),
        cosine.into_dispatch(),
        sine.into_dispatch(),
        ends.into_dispatch(),
        false,
    ))
}
