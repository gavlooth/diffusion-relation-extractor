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

pub(super) struct Smoothing {
    starts: Tensor<2, TensorInt>,
    ends: Tensor<2, TensorInt>,
    transpose: Option<(Tensor<1, TensorInt>, Tensor<1, TensorInt>)>,
    filter: Tensor<1>,
}
impl Smoothing {
    pub(super) fn for_layout(layout: &dre_core::BatchLayout, levels: usize, input: &Tensor<3>) -> Self {
        let strategy = input.gradient_checkpointing_strategy();
        let rows = layout.host.batch() * layout.host.tokens();
        assert!(rows <= i32::MAX as usize);
        // Zero levels do not smooth. Their cache key holds the filter shared by every level.
        let filter = layout.tables(dre_core::LayoutTableKey::Wavelet(0), |_, device| dre_core::LayoutTables {
            indices: Vec::new(),
            constants: vec![Tensor::from_data(
                TensorData::new(crate::smoothing_filter().map(|v| v as f32).to_vec(), [FILTER_TAPS]), device)],
        });
        let filter = filter.constants[0].clone();
        let transpose = input.is_tracked().then(|| {
            let tables = layout.tables(dre_core::LayoutTableKey::Wavelet(levels), |host, device| {
                let occurrence_count = levels * FILTER_TAPS * rows;
                assert!(occurrence_count <= i32::MAX as usize);
                let mut offsets = Vec::with_capacity(levels * (rows + 1));
                let mut occurrences = Vec::with_capacity(occurrence_count);
                for level in 0..levels {
                    let dilation = 1usize << level;
                    let mut off = vec![0i32; rows + 1];
                    for k in 0..FILTER_TAPS {
                        crate::visit_tap_sources(host, dilation, k, |_, source| off[source + 1] += 1);
                    }
                    for row in 0..rows { off[row + 1] += off[row]; }
                    let mut cursor = off[..rows].to_vec();
                    let base = occurrences.len();
                    occurrences.resize(base + FILTER_TAPS * rows, 0);
                    // Reverse tap order and ascending targets match the original transpose.
                    for k in (0..FILTER_TAPS).rev() {
                        crate::visit_tap_sources(host, dilation, k, |target, source| {
                            occurrences[base + cursor[source] as usize] = (k * rows + target) as i32;
                            cursor[source] += 1;
                        });
                    }
                    offsets.extend(off);
                }
                let offset_count = offsets.len();
                dre_core::LayoutTables {
                    indices: vec![
                        Tensor::from_data(TensorData::new(offsets, [offset_count]), device),
                        Tensor::from_data(TensorData::new(occurrences, [occurrence_count]), device),
                    ],
                    constants: Vec::new(),
                }
            });
            let strategy = strategy.expect("tracked smoothing input uses autodiff");
            let on_input_device = |value: &Tensor<1, TensorInt>| {
                value.clone().autodiff().with_gradient_checkpointing_strategy(strategy)
            };
            (on_input_device(&tables.indices[0]), on_input_device(&tables.indices[1]))
        });
        let on_input_device = |value: &Tensor<2, TensorInt>| {
            let value = value.clone().inner();
            if let Some(strategy) = strategy {
                value.autodiff().with_gradient_checkpointing_strategy(strategy)
            } else {
                value
            }
        };
        let filter = if let Some(strategy) = strategy {
            filter.autodiff().with_gradient_checkpointing_strategy(strategy)
        } else {
            filter
        };
        Self {
            starts: on_input_device(&layout.doc_start), ends: on_input_device(&layout.doc_end), transpose,
            filter,
        }
    }
    pub(super) fn forward(&self, input: Tensor<2>, level: usize) -> Tensor<2> {
        assert_eq!(input.dtype(), DType::F32);
        let x = input.into_dispatch();
        let starts = self.starts.clone().into_dispatch();
        let ends = self.ends.clone().into_dispatch();
        let filter = self.filter.clone().into_dispatch();
        Tensor::from_dispatch(match &self.transpose {
            Some((offsets, occurrences)) => Dispatch::smooth(x, starts, ends, offsets.clone().into_dispatch(), occurrences.clone().into_dispatch(), filter, level),
            None => Dispatch::smooth_forward(x, starts, ends, filter, level),
        })
    }
}
fn forward_meta(x: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec, _filter: &TensorSpec, _level: &usize) -> TensorSpec { x.clone() }
fn meta(x: &TensorSpec, _starts: &TensorSpec, _ends: &TensorSpec, _offsets: &TensorSpec, _occurrences: &TensorSpec, _filter: &TensorSpec, _level: &usize) -> TensorSpec { x.clone() }
fn transpose_meta(grad: &TensorSpec, _offsets: &TensorSpec, _occurrences: &TensorSpec, _filter: &TensorSpec, _level: &usize) -> TensorSpec { grad.clone() }
#[backend_extension(Cube, NdArray: cfg(feature = "cpu-oracle"), Autodiff, Fusion)]
trait SmoothingOps: Backend {
    #[fusion(meta = forward_meta)]
    fn smooth_forward(x: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self>;
    #[fusion(meta = meta)]
    fn smooth(x: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self>;
    #[fusion(meta = transpose_meta)]
    fn smooth_transpose(grad: FloatTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self>;
}
#[cube]
fn add_modulo(a: u32, b: u32, period: u32) -> u32 {
    let remaining = period - b;
    if a >= remaining { a - remaining } else { a + b }
}
#[cube]
fn reflected(phase: u32, length: u32, period: u32) -> usize {
    let value = if phase < length { phase } else { period - 1u32 - phase };
    value as usize
}
// Optimized allocations can pad channel rows; logical indices are not storage offsets.
#[cube(launch)]
fn forward_kernel<I: Int>(x: &View<f32>, starts: &View<I>, ends: &View<I>, filter: &View<f32>, out: &mut View<f32>, level: usize, #[define(I)] _ty: ElemType) {
    let index = ABSOLUTE_POS as usize;
    if index >= out.shape(0) * out.shape(1) { terminate!(); }
    let channels = x.shape(1); let row = index / channels; let c = index % channels;
    let tokens = starts.shape(1); let b = row / tokens; let t = row % tokens;
    let start = i32::cast_from(starts[b * starts.stride(0) + t * starts.stride(1)]);
    let end = i32::cast_from(ends[b * ends.stride(0) + t * ends.stride(1)]);
    let mut base = row;
    let mut length = 1u32;
    let mut period = 2u32;
    let mut phase = 0u32;
    let mut step = 0u32;
    if end >= start {
        base = b * tokens + start as usize;
        length = (end - start + 1i32) as u32;
        period = 2u32 * length;
        // With twenty taps, the right reach is 10 at level zero and 19 * 2^(level-1) otherwise.
        // Reduce both it and the dilation as they double to keep every phase within the period.
        let mut right = if level == 0usize { 10u32 } else { 19u32 };
        if right >= period { right = right % period; }
        step = 1u32;
        let mut remaining = level;
        while remaining > 0usize {
            step = add_modulo(step, step, period);
            remaining -= 1usize;
            if remaining > 0usize { right = add_modulo(right, right, period); }
        }
        phase = add_modulo(u32::cast_from(row - base), right, period);
    }
    let first = base + reflected(phase, length, period);
    let mut total = x[first * x.stride(0) + c * x.stride(1)] * filter[0];
    let mut k = 1usize;
    while k < 20usize {
        phase = if phase >= step { phase - step } else { phase + (period - step) };
        let source = base + reflected(phase, length, period);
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
    let groups = count.div_ceil(256);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let y = groups.div_ceil(max_x as usize);
    let x = groups.div_ceil(y);
    assert!(y <= max_y as usize, "wavelet grid exceeds the device's y limit");
    // Both kernels use CubeCL's default 32-bit addresses, including their padded lanes.
    assert!(count <= u32::MAX as usize && x * y <= u32::MAX as usize / 256 + 1,
        "wavelet grid exceeds 32-bit addressing");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl SmoothingOps for CubeBackend {
    fn smooth_forward(x: CubeTensor, starts: CubeTensor, ends: CubeTensor, filter: CubeTensor, level: usize) -> CubeTensor {
        let out = Self::float_empty(x.shape(), &x.device, DType::F32.into());
        if out.shape().num_elements() > 0 {
            let client = x.client.clone(); let ty = dtype_to_storage_type(starts.dtype);
            forward_kernel::launch(&client, cubes(&client, out.shape().num_elements()), CubeDim::new_1d(256), x.into_tensor_arg(), starts.into_tensor_arg(), ends.into_tensor_arg(), filter.into_tensor_arg(), out.clone().into_tensor_arg(), level, ty);
        }
        out
    }
    fn smooth(x: CubeTensor, starts: CubeTensor, ends: CubeTensor, _offsets: CubeTensor, _occurrences: CubeTensor, filter: CubeTensor, level: usize) -> CubeTensor {
        Self::smooth_forward(x, starts, ends, filter, level)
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
    fn bound(tensor: &NdArrayTensor, row: usize, token: usize) -> i64 {
        match tensor {
            NdArrayTensor::I64(s) => s.view()[[row, token]],
            NdArrayTensor::I32(s) => i64::from(s.view()[[row, token]]),
            _ => panic!("smoothing bounds require integer storage"),
        }
    }
    impl SmoothingOps for NdArray {
        fn smooth_forward(x: NdArrayTensor, starts: NdArrayTensor, ends: NdArrayTensor, filter: NdArrayTensor, level: usize) -> NdArrayTensor {
            let shape = x.shape(); let [rows, channels] = shape.dims::<2>();
            let (NdArrayTensor::F32(xs), NdArrayTensor::F32(fs)) = (&x, &filter) else { panic!("smoothing requires FP32"); };
            let x = xs.view(); let filter = fs.view(); let mut out = vec![0.0f32; rows * channels];
            let tokens = starts.shape()[1];
            let dilation = 1usize << level;
            let (_, right) = crate::level_reach(dilation);
            for row in 0..rows {
                let (batch, token) = (row / tokens, row % tokens);
                let start = bound(&starts, batch, token);
                let end = bound(&ends, batch, token);
                let source: [usize; FILTER_TAPS] = std::array::from_fn(|k| {
                    if end < start { return row; }
                    let offset = token as i64 - start + right as i64 - (k * dilation) as i64;
                    batch * tokens + start as usize + crate::symmetric_position(offset, (end - start + 1) as usize)
                });
                for c in 0..channels {
                    let mut total = x[[source[0], c]] * filter[[0]];
                    for k in 1..FILTER_TAPS {
                        total += x[[source[k], c]] * filter[[k]];
                    }
                    out[row * channels + c] = total;
                }
            }
            Self::float_from_data(TensorData::new(out, shape), &Default::default())
        }
        fn smooth(x: NdArrayTensor, starts: NdArrayTensor, ends: NdArrayTensor, _offsets: NdArrayTensor, _occurrences: NdArrayTensor, filter: NdArrayTensor, level: usize) -> NdArrayTensor {
            Self::smooth_forward(x, starts, ends, filter, level)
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
    fn smooth_forward(x: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self> {
        Self::from_inner(B::smooth_forward(x.into_primitive(), starts, ends, filter.into_primitive(), level))
    }
    fn smooth(x: FloatTensor<Self>, starts: IntTensor<Self>, ends: IntTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self> {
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
        let output = B::smooth_forward(x.into_primitive(), starts, ends, filter.clone(), level);
        match SmoothBackward.prepare::<C>([node]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((offsets, occurrences, filter, level), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn smooth_transpose(grad: FloatTensor<Self>, offsets: IntTensor<Self>, occurrences: IntTensor<Self>, filter: FloatTensor<Self>, level: usize) -> FloatTensor<Self> {
        Self::from_inner(B::smooth_transpose(grad.into_primitive(), offsets, occurrences, filter.into_primitive(), level))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dre_core::{BatchLayout, DocumentLayout};

    fn packed_layout(device: &burn::prelude::Device) -> BatchLayout {
        BatchLayout::new(DocumentLayout::packed(vec![vec![1, 2, 19, 20], vec![7, 3], vec![]], 49), device)
    }

    fn tracked_and_untracked(device: burn::prelude::Device) {
        let layout = packed_layout(&device);
        let shape = [layout.host.batch(), layout.host.tokens(), 3];
        let rows = shape[0] * shape[1];
        let plain_input = Tensor::from_data(TensorData::new(
            (0..shape.iter().product()).map(|i| (i as f32 * 0.13).sin()).collect::<Vec<_>>(), shape), &device);
        let plain = Smoothing::for_layout(&layout, 6, &plain_input);
        assert!(plain.transpose.is_none());
        let bits = |value: Tensor<2>| value.inner().into_data().try_to_vec_as::<f32>().unwrap()
            .into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let autodiff_device = device.autodiff();
        for device in [autodiff_device.clone(), autodiff_device.gradient_checkpointing()] {
            let input = Tensor::from_data(plain_input.clone().into_data(), &device);
            let untracked = Smoothing::for_layout(&layout, 6, &input);
            assert!(untracked.transpose.is_none());
            let tracked_input = input.clone().require_grad();
            let tracked = Smoothing::for_layout(&layout, 6, &tracked_input);
            let (offsets, occurrences) = tracked.transpose.as_ref().unwrap();
            let strategy = input.gradient_checkpointing_strategy();
            assert_eq!(tracked.starts.gradient_checkpointing_strategy(), strategy);
            assert_eq!(tracked.ends.gradient_checkpointing_strategy(), strategy);
            assert_eq!(tracked.filter.gradient_checkpointing_strategy(), strategy);
            assert_eq!(offsets.gradient_checkpointing_strategy(), strategy);
            assert_eq!(occurrences.gradient_checkpointing_strategy(), strategy);
            // A layout with cached transpose rows still uses the plain operation when frozen.
            let frozen = Smoothing::for_layout(&layout, 6, &input);
            assert!(frozen.transpose.is_none());
            for level in 0..6 {
                let expected = bits(tracked.forward(tracked_input.clone().reshape([rows, 3]), level));
                assert_eq!(bits(plain.forward(plain_input.clone().reshape([rows, 3]), level)), expected);
                assert_eq!(bits(untracked.forward(input.clone().reshape([rows, 3]), level)), expected);
                assert_eq!(bits(frozen.forward(input.clone().reshape([rows, 3]), level)), expected);
            }
            tracked.forward(tracked_input.clone().reshape([rows, 3]), 5).sum().backward();
        }
    }

    #[cfg(feature = "cpu-oracle")]
    #[test]
    fn wavelet_smoothing_tracks_transpose_only_when_needed_cpu() {
        tracked_and_untracked(burn::prelude::Device::ndarray());
    }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn wavelet_smoothing_tracks_transpose_only_when_needed_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        tracked_and_untracked(dre_core::gpu_device());
    }

    #[test]
    #[ignore = "CUDA; requires DRE_TEST_GPU=1"]
    fn wavelet_smoothing_reflects_every_source_index_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
        let layout = packed_layout(&device);
        let shape = [layout.host.batch(), layout.host.tokens(), 1];
        let rows = shape[0] * shape[1];
        let values = (1..=rows).map(|row| row as f32).collect::<Vec<_>>();
        let input = Tensor::from_data(TensorData::new(values.clone(), shape), &device);
        let sources = crate::tap_sources(&layout.host, 6);
        let mut smoothing = Smoothing::for_layout(&layout, 6, &input);
        for tap in 0..FILTER_TAPS {
            // A single unit tap makes the output equal its selected source exactly.
            let mut filter = [0.0f32; FILTER_TAPS];
            filter[tap] = 1.0;
            smoothing.filter = Tensor::from_data(TensorData::new(filter.to_vec(), [FILTER_TAPS]), &device);
            for level in 0..6 {
                let offset = (level * FILTER_TAPS + tap) * rows;
                let expected = sources[offset..offset+rows].iter().map(|&row| values[row as usize]).collect::<Vec<_>>();
                let actual = smoothing.forward(input.clone().reshape([rows, 1]), level)
                    .into_data().try_to_vec_as::<f32>().unwrap();
                assert_eq!(actual, expected, "level {level}, tap {tap}");
            }
        }
    }
}
