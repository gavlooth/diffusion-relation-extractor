//! Ordered smoothing and its reflected transpose, without expanded channel storage.
use burn::backend::{Backend, AutodiffBackend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Tensor, Int as TensorInt};
use burn::tensor::{DType, TensorData};
use crate::FILTER_TAPS;

/// The inverse lists include every occurrence of a reflected position. Within a row,
/// taps run backwards, matching the reverse of the forward addition chain.
pub(super) struct Smoothing {
    sources: Tensor<1, TensorInt>,
    offsets: Tensor<1, TensorInt>,
    occurrences: Tensor<1, TensorInt>,
    filter: Tensor<1>,
}
impl Smoothing {
    pub(super) fn for_layout(layout: &dre_core::BatchLayout, levels: usize, autodiff: bool) -> Self {
        let tables = layout.tables(dre_core::LayoutTableKey::Wavelet(levels), |host, device| {
        let sources = crate::tap_sources(host, levels);
        let rows = host.batch() * host.tokens();
        let count = levels * FILTER_TAPS * rows;
        assert!(count <= i32::MAX as usize);
        let offset_count = levels * (rows + 1);
        let occurrence_count = levels * FILTER_TAPS * rows;
        let mut offsets = vec![0i32; offset_count];
        let mut occurrences = vec![0i32; occurrence_count];
        for level in 0..levels {
            let off = &mut offsets[level * (rows + 1)..][..rows + 1];
            let source = &sources[level * FILTER_TAPS * rows..][..FILTER_TAPS * rows];
            for &row in source { off[row as usize + 1] += 1; }
            for row in 0..rows { off[row + 1] += off[row]; }
            let mut cursor = off[..rows].to_vec();
            for k in (0..FILTER_TAPS).rev() { for target in 0..rows {
                let row = source[k * rows + target] as usize;
                occurrences[level * FILTER_TAPS * rows + cursor[row] as usize] = (k * rows + target) as i32;
                cursor[row] += 1;
            }}
        }
        dre_core::LayoutTables {
            indices: vec![
                Tensor::from_data(TensorData::new(sources, [count]), device),
                Tensor::from_data(TensorData::new(offsets, [offset_count]), device),
                Tensor::from_data(TensorData::new(occurrences, [occurrence_count]), device),
            ],
            constants: vec![Tensor::from_data(TensorData::new(crate::smoothing_filter().map(|v| v as f32).to_vec(), [FILTER_TAPS]), device)],
        }
        });
        let index = |i: usize| {
            let value = tables.indices[i].clone();
            if autodiff { value.autodiff() } else { value }
        };
        let filter = tables.constants[0].clone();
        Self {
            sources: index(0), offsets: index(1), occurrences: index(2),
            filter: if autodiff { filter.autodiff() } else { filter },
        }
    }
    pub(super) fn forward(&self, input: Tensor<2>, level: usize) -> Tensor<2> {
        assert_eq!(input.dtype(), DType::F32);
        Tensor::from_dispatch(Dispatch::smooth(input.into_dispatch(), self.sources.clone().into_dispatch(), self.offsets.clone().into_dispatch(), self.occurrences.clone().into_dispatch(), self.filter.clone().into_dispatch(), level))
    }
}
fn meta(x: &TensorSpec, _sources: &TensorSpec, _offsets: &TensorSpec, _occurrences: &TensorSpec, _filter: &TensorSpec, _level: &usize) -> TensorSpec { x.clone() }
fn transpose_meta(grad: &TensorSpec, _offsets: &TensorSpec, _occurrences: &TensorSpec, _filter: &TensorSpec, _level: &usize) -> TensorSpec { grad.clone() }
#[backend_extension(Cube, NdArray: cfg(feature = "cpu-oracle"), Autodiff, Fusion)]
trait SmoothingOps: Backend {
    #[fusion(meta = meta)]
    fn smooth(x: FloatTensor<Self>, sources: IntTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self>;
    #[fusion(meta = transpose_meta)]
    fn smooth_transpose(grad: FloatTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self>;
}
// Optimized allocations can pad channel rows; logical indices are not storage offsets.
#[cube(launch)]
fn forward_kernel<I: Int>(x: &View<f32>, sources: &View<I>, filter: &View<f32>, out: &mut View<f32>, level: usize, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= out.shape(0) * out.shape(1) { terminate!(); }
    let rows = x.shape(0); let channels = x.shape(1); let row = index / channels; let c = index % channels;
    let first = u32::cast_from(sources[(level * 20usize * rows + row) * sources.stride(0)]) as usize;
    let mut total = x[first * x.stride(0) + c * x.stride(1)] * filter[0];
    let mut k = 1usize;
    while k < 20usize {
        let source = u32::cast_from(sources[((level * 20usize + k) * rows + row) * sources.stride(0)]) as usize;
        let product = x[source * x.stride(0) + c * x.stride(1)] * filter[k * filter.stride(0)];
        total += product; k += 1;
    }
    let destination = row * out.stride(0) + c * out.stride(1);
    out[destination] = total;
}
#[cube(launch)]
fn transpose_kernel<I: Int>(grad: &View<f32>, offsets: &View<I>, occurrences: &View<I>, filter: &View<f32>, out: &mut View<f32>, level: usize, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= out.shape(0) * out.shape(1) { terminate!(); }
    let rows = grad.shape(0); let channels = grad.shape(1); let row = index / channels; let c = index % channels;
    let base = level * (rows + 1usize);
    let mut occurrence = u32::cast_from(offsets[(base + row) * offsets.stride(0)]) as usize;
    let end = u32::cast_from(offsets[(base + row + 1usize) * offsets.stride(0)]) as usize;
    let mut total = 0.0f32;
    while occurrence < end {
        let encoded = u32::cast_from(occurrences[(level * 20usize * rows + occurrence) * occurrences.stride(0)]) as usize;
        let k = encoded / rows; let target = encoded % rows;
        let product = grad[target * grad.stride(0) + c * grad.stride(1)] * filter[k * filter.stride(0)];
        total += product; occurrence += 1;
    }
    let destination = row * out.stride(0) + c * out.stride(1);
    out[destination] = total;
}
fn cubes(client: &Client, count: usize) -> CubeCount {
    let groups = count.div_ceil(256); let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize); let y = groups.div_ceil(x);
    assert!(y <= max_y as usize); CubeCount::Static(x as u32, y as u32, 1)
}
impl SmoothingOps for CubeBackend {
    fn smooth(x: CubeTensor, sources: CubeTensor, _offsets: CubeTensor, _occurrences: CubeTensor, filter: CubeTensor, level: usize) -> CubeTensor {
        let out = Self::float_empty(x.shape(), &x.device, DType::F32.into());
        if out.shape().num_elements() > 0 {
            let client = x.client.clone(); let ty = dtype_to_storage_type(sources.dtype);
            forward_kernel::launch(&client, cubes(&client, out.shape().num_elements()), CubeDim::new_1d(256), x.into_tensor_arg(), sources.into_tensor_arg(), filter.into_tensor_arg(), out.clone().into_tensor_arg(), level, ty);
        }
        out
    }
    fn smooth_transpose(grad: CubeTensor, offsets: CubeTensor, occurrences: CubeTensor, filter: CubeTensor, level: usize) -> CubeTensor {
        let out = Self::float_empty(grad.shape(), &grad.device, DType::F32.into());
        if out.shape().num_elements() > 0 {
            let client = grad.client.clone(); let ty = dtype_to_storage_type(offsets.dtype);
            transpose_kernel::launch(&client, cubes(&client, out.shape().num_elements()), CubeDim::new_1d(256), grad.into_tensor_arg(), offsets.into_tensor_arg(), occurrences.into_tensor_arg(), filter.into_tensor_arg(), out.clone().into_tensor_arg(), level, ty);
        }
        out
    }
}
#[cfg(feature = "cpu-oracle")]
mod cpu {
    use super::*;
    use burn::backend::{NdArray, ndarray::NdArrayTensor};
    fn integer(tensor: &NdArrayTensor, index: usize) -> usize {
        match tensor {
            NdArrayTensor::I64(s) => s.view()[[index]] as usize,
            NdArrayTensor::I32(s) => s.view()[[index]] as usize,
            _ => panic!("smoothing indices require integer storage"),
        }
    }
    impl SmoothingOps for NdArray {
        fn smooth(x: NdArrayTensor, sources: NdArrayTensor, _offsets: NdArrayTensor, _occurrences: NdArrayTensor, filter: NdArrayTensor, level: usize) -> NdArrayTensor {
            let shape = x.shape(); let [rows, channels] = shape.dims::<2>();
            let (NdArrayTensor::F32(xs), NdArrayTensor::F32(fs)) = (&x, &filter) else { panic!("smoothing requires FP32"); };
            let x = xs.view(); let filter = fs.view(); let mut out = vec![0.0f32; rows * channels];
            for row in 0..rows { for c in 0..channels {
                let source = integer(&sources, level * FILTER_TAPS * rows + row);
                let mut total = x[[source, c]] * filter[[0]];
                for k in 1..FILTER_TAPS {
                    let source = integer(&sources, (level * FILTER_TAPS + k) * rows + row);
                    total += x[[source, c]] * filter[[k]];
                }
                out[row * channels + c] = total;
            }}
            Self::float_from_data(TensorData::new(out, shape), &Default::default())
        }
        fn smooth_transpose(grad: NdArrayTensor, offsets: NdArrayTensor, occurrences: NdArrayTensor, filter: NdArrayTensor, level: usize) -> NdArrayTensor {
            let shape = grad.shape(); let [rows, channels] = shape.dims::<2>();
            let (NdArrayTensor::F32(gs), NdArrayTensor::F32(fs)) = (&grad, &filter) else { panic!("smoothing requires FP32"); };
            let grad = gs.view(); let filter = fs.view(); let mut out = vec![0.0f32; rows * channels];
            for row in 0..rows { for c in 0..channels {
                let start = integer(&offsets, level * (rows + 1) + row);
                let end = integer(&offsets, level * (rows + 1) + row + 1);
                let mut total = 0.0f32;
                for occurrence in start..end {
                    let encoded = integer(&occurrences, level * FILTER_TAPS * rows + occurrence);
                    total += grad[[encoded % rows, c]] * filter[[encoded / rows]];
                }
                out[row * channels + c] = total;
            }}
            Self::float_from_data(TensorData::new(out, shape), &Default::default())
        }
    }
}
impl<B: Backend + SmoothingOps, C: CheckpointStrategy> SmoothingOps for Autodiff<B, C> {
    fn smooth(x: FloatTensor<Self>, sources: IntTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self> {
        #[derive(Debug)] struct SmoothBackward;
        impl<B: Backend + SmoothingOps> Backward<B, 1> for SmoothBackward {
            type State = (IntTensor<B>, IntTensor<B>, FloatTensor<B>, usize);
            fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let grad = grads.consume::<B>(&ops.node);
                if let Some(parent) = &ops.parents[0] {
                    let (offsets, occurrences, filter, level) = ops.state;
                    grads.register::<B>(parent.id, B::smooth_transpose(grad, offsets, occurrences, filter, level));
                }
            }
        }
        let node = x.node(); let filter = filter.into_primitive();
        let output = B::smooth(x.into_primitive(), sources, offsets.clone(), occurrences.clone(), filter.clone(), level);
        match SmoothBackward.prepare::<C>([node]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((offsets, occurrences, filter, level), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn smooth_transpose(grad: FloatTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self> {
        Self::from_inner(B::smooth_transpose(grad.into_primitive(), offsets, occurrences, filter.into_primitive(), level))
    }
}
