//! Production FP32 attention over CSR rows: complete same-document rows, H049 phase-2 rows (an
//! unmaterialised slot reads the materialised slots and itself, a materialised slot only the
//! materialised ones) and private padding self edges.
//! Each hardware plane handles one slot/head, with lanes sharing channel reductions and retaining only their own channels.
//! Backward recomputes probabilities without gathered keys/values or edge-by-channel activations.
//! The query adjoint walks a slot's own CSR row (the keys it reads); the key/value adjoint walks
//! the reverse CSR row (the queries that read it), so an asymmetric graph gets the exact VJP.
//! Normalization state is `[slots,heads,2]`: separate FP32 maximum and shifted total, never rounded LSE.
//! CPU unit tests use the existing dense masked-attention oracle with the same CSR edge set.
//! Ignored CUDA tests compare the CSR kernels with independent dense f64 values and analytic Q/K/V adjoints.
use burn::backend::{Backend, AutodiffBackend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::Shape;
use cubecl::frontend::{Array, Tensor as View};
use cubecl::features::Plane as PlaneFeature;

fn forward_meta(q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec,
    _reverse_offsets: &TensorSpec, _reverse_edges: &TensorSpec) -> (TensorSpec, TensorSpec) {
    (q.clone(), TensorSpec::new(Shape::new([q.shape[0], q.shape[1], 2]), burn::tensor::DType::F32))
}
fn backward_meta(q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec,
    _reverse_offsets: &TensorSpec, _reverse_edges: &TensorSpec,
    _output: &TensorSpec, _normalization: &TensorSpec, _grad: &TensorSpec) -> (TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone())
}
/// `offsets`/`edges`: the keys each query reads; `reverse_offsets`/`reverse_edges`: the
/// transpose, the queries that read each key (read by the key/value adjoint only).
#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait EntityGraphOps: Backend {
    #[fusion(meta = forward_meta)]
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
        reverse_offsets: IntTensor<Self>, reverse_edges: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
        reverse_offsets: IntTensor<Self>, reverse_edges: IntTensor<Self>,
        output: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[cube(launch)]
fn graph_forward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    output: &mut View<f32>, normalization: &mut View<f32>, #[comptime] width: usize, #[comptime] lane_width: usize,
    #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_Y as usize + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let heads = q.shape(1);
    // Whole planes leave together, so every reduction has all of its lanes.
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let qb = slot * q.stride(0) + head * q.stride(1);
    let ob = slot * output.stride(0) + head * output.stride(1);
    let channels = comptime!((width + lane_width - 1) / lane_width);
    let cached_channels = comptime!(if lane_width > 1 { channels } else { 1 });
    let mut query = Array::<f32>::new(cached_channels);
    let mut accum = Array::<f32>::new(channels);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        accum[channel] = 0.0;
        if comptime!(lane_width > 1) {
            query[channel] = 0.0;
            if d < width { query[channel] = q[qb + d * q.stride(2)]; }
        }
    }
    let mut maximum = f32::cast_from(f32::MIN);
    let mut total = f32::cast_from(0.0_f32);
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    while edge < end {
        let other = u32::cast_from(edges[edge]) as usize;
        let kb = other * k.stride(0) + head * k.stride(1);
        let vb = other * v.stride(0) + head * v.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                let query_value = if comptime!(lane_width > 1) { query[channel] } else { q[qb + d * q.stride(2)] };
                dot += query_value * k[kb + d * k.stride(2)];
            }
        }
        if comptime!(lane_width > 1) { dot = plane_sum(dot); }
        let score = dot * scale;
        let next = if score > maximum { score } else { maximum };
        let alpha = (maximum - next).exp();
        let probability = (score - next).exp();
        total = total * alpha + probability;
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width { accum[channel] = accum[channel] * alpha + probability * v[vb + d * v.stride(2)]; }
        }
        maximum = next;
        edge += 1usize;
    }
    let output_stride = output.stride(2);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if d < width { output[ob + d * output_stride] = accum[channel] / total; }
    }
    if lane == 0 {
        let destination = slot * normalization.stride(0) + head * normalization.stride(1);
        let total_index = destination + normalization.stride(2);
        // Keep the shifted total separate: a large FP32 maximum can absorb ln(total).
        normalization[destination] = maximum;
        normalization[total_index] = total;
    }
}

#[cube(launch)]
fn graph_query_backward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    output: &View<f32>, normalization: &View<f32>, grad: &View<f32>, dq: &mut View<f32>, delta: &mut View<f32>,
    #[comptime] width: usize, #[comptime] lane_width: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_Y as usize + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let qb = slot * q.stride(0) + head * q.stride(1);
    let gb = slot * grad.stride(0) + head * grad.stride(1);
    let ob = slot * output.stride(0) + head * output.stride(1);
    let channels = comptime!((width + lane_width - 1) / lane_width);
    let cached_channels = comptime!(if lane_width > 1 { channels } else { 1 });
    let mut query = Array::<f32>::new(cached_channels);
    let mut upstream = Array::<f32>::new(cached_channels);
    let mut accum = Array::<f32>::new(channels);
    let mut correction = f32::cast_from(0.0_f32);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        accum[channel] = 0.0;
        if comptime!(lane_width > 1) {
            query[channel] = 0.0;
            upstream[channel] = 0.0;
            if d < width {
                query[channel] = q[qb + d * q.stride(2)];
                upstream[channel] = grad[gb + d * grad.stride(2)];
            }
        }
        if d < width { correction += grad[gb + d * grad.stride(2)] * output[ob + d * output.stride(2)]; }
    }
    if comptime!(lane_width > 1) { correction = plane_sum(correction); }
    if lane == 0 {
        let delta_destination = slot * delta.stride(0) + head * delta.stride(1);
        delta[delta_destination] = correction;
    }
    let normalization_offset = slot * normalization.stride(0) + head * normalization.stride(1);
    let maximum = normalization[normalization_offset];
    let total = normalization[normalization_offset + normalization.stride(2)];
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    while edge < end {
        let other = u32::cast_from(edges[edge]) as usize;
        let kb = other * k.stride(0) + head * k.stride(1);
        let vb = other * v.stride(0) + head * v.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        let mut gv = f32::cast_from(0.0_f32);
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                let query_value = if comptime!(lane_width > 1) { query[channel] } else { q[qb + d * q.stride(2)] };
                let gradient = if comptime!(lane_width > 1) { upstream[channel] } else { grad[gb + d * grad.stride(2)] };
                dot += query_value * k[kb + d * k.stride(2)];
                gv += gradient * v[vb + d * v.stride(2)];
            }
        }
        if comptime!(lane_width > 1) {
            dot = plane_sum(dot);
            gv = plane_sum(gv);
        }
        let probability = (dot * scale - maximum).exp() / total;
        let ds = probability * (gv - correction) * scale;
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width { accum[channel] += ds * k[kb + d * k.stride(2)]; }
        }
        edge += 1usize;
    }
    let destination = slot * dq.stride(0) + head * dq.stride(1);
    let destination_stride = dq.stride(2);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if d < width { dq[destination + d * destination_stride] = accum[channel]; }
    }
}

#[cube(launch)]
fn graph_key_value_backward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, reverse_offsets: &View<I>, reverse_edges: &View<I>,
    delta: &View<f32>, normalization: &View<f32>, grad: &View<f32>, dk: &mut View<f32>, dv: &mut View<f32>,
    #[comptime] width: usize, #[comptime] lane_width: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_Y as usize + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let kb = slot * k.stride(0) + head * k.stride(1);
    let vb = slot * v.stride(0) + head * v.stride(1);
    let channels = comptime!((width + lane_width - 1) / lane_width);
    let cached_channels = comptime!(if lane_width > 1 { channels } else { 1 });
    let mut key = Array::<f32>::new(cached_channels);
    let mut value = Array::<f32>::new(cached_channels);
    let mut key_grad = Array::<f32>::new(channels);
    let mut value_grad = Array::<f32>::new(channels);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        key_grad[channel] = 0.0;
        value_grad[channel] = 0.0;
        if comptime!(lane_width > 1) {
            key[channel] = 0.0;
            value[channel] = 0.0;
            if d < width {
                key[channel] = k[kb + d * k.stride(2)];
                value[channel] = v[vb + d * v.stride(2)];
            }
        }
    }
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    // Every query that reads this key, with its multiplicity: the reverse CSR row.
    let mut edge = u32::cast_from(reverse_offsets[slot]) as usize;
    let end = u32::cast_from(reverse_offsets[slot + 1usize]) as usize;
    while edge < end {
        let other = u32::cast_from(reverse_edges[edge]) as usize;
        let qb = other * q.stride(0) + head * q.stride(1);
        let gb = other * grad.stride(0) + head * grad.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        let mut gv = f32::cast_from(0.0_f32);
        let correction = delta[other * delta.stride(0) + head * delta.stride(1)];
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                let key_value = if comptime!(lane_width > 1) { key[channel] } else { k[kb + d * k.stride(2)] };
                let value_value = if comptime!(lane_width > 1) { value[channel] } else { v[vb + d * v.stride(2)] };
                dot += q[qb + d * q.stride(2)] * key_value;
                gv += grad[gb + d * grad.stride(2)] * value_value;
            }
        }
        if comptime!(lane_width > 1) {
            dot = plane_sum(dot);
            gv = plane_sum(gv);
        }
        let normalization_offset = other * normalization.stride(0) + head * normalization.stride(1);
        let probability = (dot * scale - normalization[normalization_offset]).exp()
            / normalization[normalization_offset + normalization.stride(2)];
        let ds = probability * (gv - correction) * scale;
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                key_grad[channel] += ds * q[qb + d * q.stride(2)];
                value_grad[channel] += probability * grad[gb + d * grad.stride(2)];
            }
        }
        edge += 1usize;
    }
    let key_destination = slot * dk.stride(0) + head * dk.stride(1);
    let value_destination = slot * dv.stride(0) + head * dv.stride(1);
    let key_stride = dk.stride(2);
    let value_stride = dv.stride(2);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if d < width {
            dk[key_destination + d * key_stride] = key_grad[channel];
            dv[value_destination + d * value_stride] = value_grad[channel];
        }
    }
}

fn launch_dimensions(plane_ops: bool, plane_size_min: u32, plane_size_max: u32) -> (usize, CubeDim) {
    // Variable-size subgroups cannot guarantee one cooperative row per hardware plane.
    // Width one compiles out every plane operation and restores 32 serial rows per block.
    if plane_ops && plane_size_min == plane_size_max && plane_size_max > 1 {
        (plane_size_max as usize, CubeDim::new_2d(plane_size_max, 4))
    } else {
        (1, CubeDim::new_2d(1, 32))
    }
}

fn dispatch(client: &Client, rows: usize, rows_per_cube: u32) -> CubeCount {
    let groups = rows.div_ceil(rows_per_cube as usize);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "entity graph dispatch exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}
impl EntityGraphOps for CubeBackend {
    fn entity_graph_forward(q: CubeTensor, k: CubeTensor, v: CubeTensor, offsets: CubeTensor, edges: CubeTensor,
        _reverse_offsets: CubeTensor, _reverse_edges: CubeTensor) -> (CubeTensor, CubeTensor) {
        let [slots, heads, width] = q.shape().dims::<3>();
        let device = q.device.clone();
        let output = CubeBackend::float_empty(q.shape(), &device, burn::tensor::DType::F32.into());
        let normalization = CubeBackend::float_empty(Shape::new([slots, heads, 2]), &device, burn::tensor::DType::F32.into());
        if slots > 0 {
            let client = q.client.clone();
            let types = dtype_to_storage_type(offsets.dtype);
            let properties = client.properties();
            let (lane_width, cube_dim) = launch_dimensions(properties.features.plane.contains(PlaneFeature::Ops),
                properties.hardware.plane_size_min, properties.hardware.plane_size_max);
            graph_forward_kernel::launch(&client, dispatch(&client, slots * heads, cube_dim.y), cube_dim,
                q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), offsets.into_tensor_arg(), edges.into_tensor_arg(),
                output.clone().into_tensor_arg(), normalization.clone().into_tensor_arg(), width, lane_width, types);
        }
        (output, normalization)
    }
    fn entity_graph_backward(q: CubeTensor, k: CubeTensor, v: CubeTensor, offsets: CubeTensor, edges: CubeTensor,
        reverse_offsets: CubeTensor, reverse_edges: CubeTensor,
        output: CubeTensor, normalization: CubeTensor, grad: CubeTensor) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [slots, heads, width] = q.shape().dims::<3>();
        let device = q.device.clone();
        let dq = CubeBackend::float_empty(q.shape(), &device, burn::tensor::DType::F32.into());
        let dk = CubeBackend::float_empty(k.shape(), &device, burn::tensor::DType::F32.into());
        let dv = CubeBackend::float_empty(v.shape(), &device, burn::tensor::DType::F32.into());
        let delta = CubeBackend::float_empty(Shape::new([slots, heads]), &device, burn::tensor::DType::F32.into());
        if slots > 0 {
            let client = q.client.clone();
            let properties = client.properties();
            let (lane_width, cube_dim) = launch_dimensions(properties.features.plane.contains(PlaneFeature::Ops),
                properties.hardware.plane_size_min, properties.hardware.plane_size_max);
            let count = dispatch(&client, slots * heads, cube_dim.y);
            let types = dtype_to_storage_type(offsets.dtype);
            graph_query_backward_kernel::launch(&client, count.clone(), cube_dim,
                q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), offsets.into_tensor_arg(), edges.into_tensor_arg(),
                output.into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dq.clone().into_tensor_arg(), delta.clone().into_tensor_arg(), width, lane_width, types);
            graph_key_value_backward_kernel::launch(&client, count, cube_dim,
                q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), reverse_offsets.into_tensor_arg(), reverse_edges.into_tensor_arg(),
                delta.into_tensor_arg(), normalization.into_tensor_arg(), grad.into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), width, lane_width, types);
        }
        (dq, dk, dv)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    q: B::FloatTensorPrimitive, k: B::FloatTensorPrimitive, v: B::FloatTensorPrimitive,
    offsets: B::IntTensorPrimitive, edges: B::IntTensorPrimitive,
    reverse_offsets: B::IntTensorPrimitive, reverse_edges: B::IntTensorPrimitive,
    output: B::FloatTensorPrimitive, normalization: B::FloatTensorPrimitive,
}
impl<B: Backend + EntityGraphOps, C: CheckpointStrategy> EntityGraphOps for Autodiff<B, C> {
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
        reverse_offsets: IntTensor<Self>, reverse_edges: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct GraphBackward;
        impl<B: Backend + EntityGraphOps> Backward<B, 3> for GraphBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nq, nk, nv] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { q, k, v, offsets, edges, reverse_offsets, reverse_edges, output, normalization } = ops.state;
                let (dq, dk, dv) = B::entity_graph_backward(q, k, v, offsets, edges, reverse_offsets, reverse_edges, output, normalization, grad);
                if let Some(n) = nq { grads.register::<B>(n.id, dq); }
                if let Some(n) = nk { grads.register::<B>(n.id, dk); }
                if let Some(n) = nv { grads.register::<B>(n.id, dv); }
            }
        }
        let nodes = [q.node(), k.node(), v.node()];
        let (q, k, v) = (q.into_primitive(), k.into_primitive(), v.into_primitive());
        let (output, normalization) = B::entity_graph_forward(q.clone(), k.clone(), v.clone(), offsets.clone(), edges.clone(),
            reverse_offsets.clone(), reverse_edges.clone());
        let state = BackwardState { q, k, v, offsets, edges, reverse_offsets, reverse_edges, output: output.clone(), normalization: normalization.clone() };
        match GraphBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => (prep.finish(state, output), <Self as AutodiffBackend>::from_inner(normalization)),
            OpsKind::UnTracked(prep) => (prep.finish(output), <Self as AutodiffBackend>::from_inner(normalization)),
        }
    }
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
        reverse_offsets: IntTensor<Self>, reverse_edges: IntTensor<Self>,
        output: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dq, dk, dv) = B::entity_graph_backward(Self::inner(q), Self::inner(k), Self::inner(v), offsets, edges, reverse_offsets, reverse_edges,
            Self::inner(output), Self::inner(normalization), Self::inner(grad));
        (Self::from_inner(dq), Self::from_inner(dk), Self::from_inner(dv))
    }
}

pub(crate) fn entity_graph_attention(q: burn::Tensor<3>, k: burn::Tensor<3>, v: burn::Tensor<3>, slots: &crate::plan::SlotTensors) -> burn::Tensor<3> {
    let [n, heads, width] = q.dims();
    assert!(heads > 0 && width > 0);
    assert_eq!(n, slots.batch * slots.slots_per_row);
    assert_eq!(k.dims(), q.dims());
    assert_eq!(v.dims(), q.dims());
    assert_eq!(slots.graph_offsets.dims(), [n + 1]);
    assert_eq!(slots.graph_reverse_offsets.dims(), [n + 1]);
    assert_eq!(slots.graph_reverse_edges.dims(), slots.graph_edges.dims());
    for tensor in [&q, &k, &v] {
        assert_eq!(tensor.dtype(), burn::tensor::DType::F32, "entity graph reductions require FP32");
    }
    // CPU unit tests read the graph through the existing exact masked-attention oracle.
    // Production execution continues through fused CSR attention without a dense adjacency allocation.
    #[cfg(any(test,feature="cpu-oracle"))]
    if q.clone().inner().device()==burn::tensor::Device::ndarray() {
        let (batch,slots_per_row)=(slots.batch,slots.slots_per_row);
        let offsets=slots.graph_offsets.to_data().try_to_vec_as::<i32>().expect("CPU graph offsets");
        let edges=slots.graph_edges.to_data().try_to_vec_as::<i32>().expect("CPU graph edges");
        let mut outside=vec![true;batch*slots_per_row*slots_per_row];
        for query in 0..n {
            let row=query/slots_per_row;
            for &key in &edges[offsets[query] as usize..offsets[query+1] as usize] {
                let key=key as usize;
                assert_eq!(key/slots_per_row,row,"graph edge must stay in its physical row");
                outside[query*slots_per_row+key%slots_per_row]=false;
            }
        }
        let outside=burn::Tensor::<3,burn::tensor::Bool>::from_data(
            burn::tensor::TensorData::new(outside,[batch,slots_per_row,slots_per_row]),&q.device());
        let split=|tensor:burn::Tensor<3>|tensor.reshape([batch,slots_per_row,heads,width]).swap_dims(1,2);
        return crate::read::exact_read(split(q),split(k),split(v),outside)
            .swap_dims(1,2).reshape([n,heads,width]);
    }
    let (output, _) = <burn::backend::Dispatch as EntityGraphOps>::entity_graph_forward(
        q.into_dispatch(), k.into_dispatch(), v.into_dispatch(),
        slots.graph_offsets.clone().into_dispatch(), slots.graph_edges.clone().into_dispatch(),
        slots.graph_reverse_offsets.clone().into_dispatch(), slots.graph_reverse_edges.clone().into_dispatch());
    burn::Tensor::from_dispatch(output)
}

#[cfg(test)]
mod graph_attention_tests {
    use super::launch_dimensions;
    use burn::cubecl::prelude::CubeDim;

    #[test]
    fn graph_launch_requires_plane_operations_and_fixed_width() {
        assert_eq!(launch_dimensions(true, 32, 32), (32, CubeDim::new_2d(32, 4)));
        assert_eq!(launch_dimensions(true, 64, 64), (64, CubeDim::new_2d(64, 4)));
        for (plane_ops, minimum, maximum) in [
            (false, 32, 32),
            (false, 64, 64),
            (false, 1, 1),
            (true, 1, 1),
            (true, 32, 64),
        ] {
            assert_eq!(launch_dimensions(plane_ops, minimum, maximum), (1, CubeDim::new_2d(1, 32)));
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "graph_attention_tests.rs"]
mod csr_reference_tests;
