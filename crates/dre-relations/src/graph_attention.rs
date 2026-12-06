//! Production FP32 attention over CSR rows: other slots of the same document, or a private
//! self edge for singleton and padding slots.
//! Each hardware plane handles one slot/head, with lanes sharing channel reductions and retaining only their own channels.
//! Backward recomputes probabilities without gathered keys/values or edge-by-channel activations.
//! The query adjoint walks a slot's own CSR row (the keys it reads); the key/value adjoint walks
//! the same row: the graph is symmetric and the queries that read a key are the keys it reads.
//! Normalization state is `[slots,heads,2]`: separate FP32 maximum and shifted total, never rounded LSE.
//! A negative total marks a private self edge that has no scores to normalize.
//! CPU unit tests use the existing dense masked-attention oracle with the same CSR edge set.
//! Ignored CUDA tests compare the CSR kernels with independent dense f64 values and analytic Q/K/V adjoints.
use burn::backend::{Backend, AutodiffBackend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Shape, Tensor};
use cubecl::frontend::{Array, Tensor as View};
use cubecl::features::Plane as PlaneFeature;

fn forward_meta(q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec) -> (TensorSpec, TensorSpec) {
    (q.clone(), TensorSpec::new(Shape::new([q.shape[0], q.shape[1], 2]), burn::tensor::DType::F32))
}
fn backward_meta(q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec,
    _output: &TensorSpec, _normalization: &TensorSpec, _grad: &TensorSpec) -> (TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone())
}
#[cube]
fn private_self_edge<I: Int>(edges: &View<I>, slot: usize, start: usize, end: usize) -> bool {
    if end == start + 1usize {
        u32::cast_from(edges[start]) as usize == slot
    } else {
        false
    }
}
/// `offsets`/`edges`: the keys each query reads (a symmetric graph: also the queries that read
/// each key).
#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait EntityGraphOps: Backend {
    #[fusion(meta = forward_meta)]
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>)
        -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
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
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    if private_self_edge::<I>(edges, slot, edge, end) {
        let value = slot * v.stride(0) + head * v.stride(1);
        let out_stride = output.stride(2);
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                output[ob + d * out_stride] = v[value + d * v.stride(2)];
            }
        }
        if lane == 0 {
            let destination = slot * normalization.stride(0) + head * normalization.stride(1);
            let norm_stride = normalization.stride(2);
            normalization[destination] = 0.0f32;
            normalization[destination + norm_stride] = -1.0f32;
        }
        terminate!();
    }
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
        if d < width {
            output[ob + d * output_stride] = if total > 0.0_f32 { accum[channel] / total } else { 0.0_f32 };
        }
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
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    let destination = slot * dq.stride(0) + head * dq.stride(1);
    let delta_destination = slot * delta.stride(0) + head * delta.stride(1);
    if private_self_edge::<I>(edges, slot, edge, end) {
        let dq_stride = dq.stride(2);
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width { dq[destination + d * dq_stride] = 0.0f32; }
        }
        if lane == 0 { delta[delta_destination] = 0.0f32; }
        terminate!();
    }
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
        delta[delta_destination] = correction;
    }
    let normalization_offset = slot * normalization.stride(0) + head * normalization.stride(1);
    let maximum = normalization[normalization_offset];
    let total = normalization[normalization_offset + normalization.stride(2)];
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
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
        let probability = if total > 0.0_f32 { (dot * scale - maximum).exp() / total } else { 0.0_f32 };
        let ds = probability * (gv - correction) * scale;
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width { accum[channel] += ds * k[kb + d * k.stride(2)]; }
        }
        edge += 1usize;
    }
    let destination_stride = dq.stride(2);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if d < width { dq[destination + d * destination_stride] = accum[channel]; }
    }
}

#[cube(launch)]
fn graph_key_value_backward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    delta: &View<f32>, normalization: &View<f32>, grad: &View<f32>, dk: &mut View<f32>, dv: &mut View<f32>,
    #[comptime] width: usize, #[comptime] lane_width: usize, #[comptime] planes: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize;
    let lane = UNIT_POS_X as usize;
    let plane = UNIT_POS_Y as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let kb = slot * k.stride(0) + head * k.stride(1);
    let vb = slot * v.stride(0) + head * v.stride(1);
    let channels = comptime!((width + lane_width - 1) / lane_width);
    // Every query that reads this key is listed in its own row of the symmetric graph.
    let first = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    let key_destination = slot * dk.stride(0) + head * dk.stride(1);
    let value_destination = slot * dv.stride(0) + head * dv.stride(1);
    if private_self_edge::<I>(edges, slot, first, end) {
        let upstream = slot * grad.stride(0) + head * grad.stride(1);
        let dk_stride = dk.stride(2);
        let dv_stride = dv.stride(2);
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if plane == 0 && d < width {
                dk[key_destination + d * dk_stride] = 0.0f32;
                dv[value_destination + d * dv_stride] = grad[upstream + d * grad.stride(2)];
            }
        }
        terminate!();
    }
    // All planes read one key/value tile and reduce disjoint incoming edge groups.
    let mut key = Shared::<[f32]>::new_slice(width);
    let mut value = Shared::<[f32]>::new_slice(width);
    let mut key_grad = Array::<f32>::new(channels);
    let mut value_grad = Array::<f32>::new(channels);
    let mut query = Array::<f32>::new(channels);
    let mut upstream = Array::<f32>::new(channels);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        key_grad[channel] = 0.0;
        value_grad[channel] = 0.0;
        if plane == 0 && d < width {
            key[d] = k[kb + d * k.stride(2)];
            value[d] = v[vb + d * v.stride(2)];
        }
    }
    sync_cube();
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    let mut edge = first + plane;
    while edge < end {
        let other = u32::cast_from(edges[edge]) as usize;
        let qb = other * q.stride(0) + head * q.stride(1);
        let gb = other * grad.stride(0) + head * grad.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        let mut gv = f32::cast_from(0.0_f32);
        let correction = delta[other * delta.stride(0) + head * delta.stride(1)];
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                let query_value = q[qb + d * q.stride(2)];
                let upstream_value = grad[gb + d * grad.stride(2)];
                query[channel] = query_value;
                upstream[channel] = upstream_value;
                dot += query_value * key[d];
                gv += upstream_value * value[d];
            }
        }
        if comptime!(lane_width > 1) {
            dot = plane_sum(dot);
            gv = plane_sum(gv);
        }
        let normalization_offset = other * normalization.stride(0) + head * normalization.stride(1);
        let other_total = normalization[normalization_offset + normalization.stride(2)];
        let probability = if other_total > 0.0_f32 {
            (dot * scale - normalization[normalization_offset]).exp() / other_total
        } else {
            0.0_f32
        };
        let ds = probability * (gv - correction) * scale;
        #[unroll]
        for channel in 0..channels {
            let d = lane + channel * lane_width;
            if d < width {
                key_grad[channel] += ds * query[channel];
                value_grad[channel] += probability * upstream[channel];
            }
        }
        edge += planes;
    }
    let partial_size = comptime!(planes * width);
    let mut partial_keys = Shared::<[f32]>::new_slice(partial_size);
    let mut partial_values = Shared::<[f32]>::new_slice(partial_size);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if d < width {
            partial_keys[plane * width + d] = key_grad[channel];
            partial_values[plane * width + d] = value_grad[channel];
        }
    }
    sync_cube();
    let key_stride = dk.stride(2);
    let value_stride = dv.stride(2);
    #[unroll]
    for channel in 0..channels {
        let d = lane + channel * lane_width;
        if plane == 0 && d < width {
            let mut key_total = partial_keys[d];
            let mut value_total = partial_values[d];
            #[unroll]
            for other_plane in 1..planes {
                key_total += partial_keys[other_plane * width + d];
                value_total += partial_values[other_plane * width + d];
            }
            dk[key_destination + d * key_stride] = key_total;
            dv[value_destination + d * value_stride] = value_total;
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
    fn entity_graph_forward(q: CubeTensor, k: CubeTensor, v: CubeTensor, offsets: CubeTensor, edges: CubeTensor) -> (CubeTensor, CubeTensor) {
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
            graph_query_backward_kernel::launch(&client, count, cube_dim,
                q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), offsets.clone().into_tensor_arg(), edges.clone().into_tensor_arg(),
                output.into_tensor_arg(), normalization.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dq.clone().into_tensor_arg(), delta.clone().into_tensor_arg(), width, lane_width, types);
            // Four groups of incoming edges share one tile, matching the plane count of
            // the cooperative forward launch.
            const KEY_VALUE_PLANES:u32 = 4;
            let key_value_dim=CubeDim::new_2d(cube_dim.x,KEY_VALUE_PLANES);
            graph_key_value_backward_kernel::launch(&client, dispatch(&client, slots * heads, 1), key_value_dim,
                q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), offsets.into_tensor_arg(), edges.into_tensor_arg(),
                delta.into_tensor_arg(), normalization.into_tensor_arg(), grad.into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(),
                width, lane_width, KEY_VALUE_PLANES as usize, types);
        }
        (dq, dk, dv)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    q: B::FloatTensorPrimitive, k: B::FloatTensorPrimitive, v: B::FloatTensorPrimitive,
    offsets: B::IntTensorPrimitive, edges: B::IntTensorPrimitive,
    output: B::FloatTensorPrimitive, normalization: B::FloatTensorPrimitive,
}
impl<B: Backend + EntityGraphOps, C: CheckpointStrategy> EntityGraphOps for Autodiff<B, C> {
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>)
        -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct GraphBackward;
        impl<B: Backend + EntityGraphOps> Backward<B, 3> for GraphBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nq, nk, nv] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { q, k, v, offsets, edges, output, normalization } = ops.state;
                let (dq, dk, dv) = B::entity_graph_backward(q, k, v, offsets, edges, output, normalization, grad);
                if let Some(n) = nq { grads.register::<B>(n.id, dq); }
                if let Some(n) = nk { grads.register::<B>(n.id, dk); }
                if let Some(n) = nv { grads.register::<B>(n.id, dv); }
            }
        }
        let nodes = [q.node(), k.node(), v.node()];
        let (q, k, v) = (q.into_primitive(), k.into_primitive(), v.into_primitive());
        let (output, normalization) = B::entity_graph_forward(q.clone(), k.clone(), v.clone(), offsets.clone(), edges.clone());
        let state = BackwardState { q, k, v, offsets, edges, output: output.clone(), normalization: normalization.clone() };
        match GraphBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => (prep.finish(state, output), <Self as AutodiffBackend>::from_inner(normalization)),
            OpsKind::UnTracked(prep) => (prep.finish(output), <Self as AutodiffBackend>::from_inner(normalization)),
        }
    }
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>,
        output: FloatTensor<Self>, normalization: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dq, dk, dv) = B::entity_graph_backward(Self::inner(q), Self::inner(k), Self::inner(v), offsets, edges,
            Self::inner(output), Self::inner(normalization), Self::inner(grad));
        (Self::from_inner(dq), Self::from_inner(dk), Self::from_inner(dv))
    }
}

/// Dense oracle for small graphs. The dummy self key keeps normalization defined on
/// own-only rows, with Q, K and V replaced before any products.
pub(crate) fn dense_graph_attention(
    q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, outside: Tensor<3, Bool>, own_only: Tensor<2, Bool>,
) -> Tensor<4> {
    let [batch, heads, slots, width] = q.dims();
    let mask = own_only.reshape([batch, 1, slots, 1]).expand([batch, heads, slots, width]);
    crate::read::exact_read(
        q.mask_fill(mask.clone(), 0.0),
        k.mask_fill(mask.clone(), 0.0),
        v.clone().mask_fill(mask.clone(), 0.0),
        outside,
    ).mask_where(mask, v)
}

pub(crate) fn entity_graph_attention(
    q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, slots: &crate::plan::SlotTensors,
) -> (Tensor<3>, Tensor<2, Bool>) {
    let [n, heads, width] = q.dims();
    assert!(heads > 0 && width > 0);
    assert_eq!(n, slots.batch * slots.slots_per_row);
    assert_eq!(k.dims(), q.dims());
    assert_eq!(v.dims(), q.dims());
    assert_eq!(slots.graph_offsets.dims(), [n + 1]);
    for tensor in [&q, &k, &v] {
        assert_eq!(tensor.dtype(), burn::tensor::DType::F32, "entity graph reductions require FP32");
    }
    let (batch, slots_per_row) = (slots.batch, slots.slots_per_row);
    if n == 0 {
        return (v, crate::plan::boolean(Vec::new(), [batch, slots_per_row], &q.device()));
    }
    // CPU unit tests read the graph through the existing exact masked-attention oracle.
    // Production execution continues through fused CSR attention without a dense adjacency allocation.
    #[cfg(any(test,feature="cpu-oracle"))]
    if q.clone().inner().device()==burn::tensor::Device::ndarray() {
        let offsets=slots.graph_offsets.to_data().try_to_vec_as::<i32>().expect("CPU graph offsets");
        let edges=slots.graph_edges.to_data().try_to_vec_as::<i32>().expect("CPU graph edges");
        let mut outside=vec![true;batch*slots_per_row*slots_per_row];
        let mut own_only = Vec::with_capacity(n);
        for query in 0..n {
            let row=query/slots_per_row;
            let keys = &edges[offsets[query] as usize..offsets[query+1] as usize];
            own_only.push(keys == [query as i32]);
            for &key in keys {
                let key=key as usize;
                assert_eq!(key/slots_per_row,row,"graph edge must stay in its physical row");
                outside[query*slots_per_row+key%slots_per_row]=false;
            }
        }
        let outside=crate::plan::boolean(outside,[batch,slots_per_row,slots_per_row],&q.device());
        let own_only=crate::plan::boolean(own_only,[batch,slots_per_row],&q.device());
        let split=|tensor:Tensor<3>|tensor.reshape([batch,slots_per_row,heads,width]).swap_dims(1,2);
        let output = dense_graph_attention(split(q),split(k),split(v),outside,own_only.clone())
            .swap_dims(1,2).reshape([n,heads,width]);
        return (output, own_only);
    }
    let (output, normalization) = <burn::backend::Dispatch as EntityGraphOps>::entity_graph_forward(
        q.into_dispatch(), k.into_dispatch(), v.into_dispatch(),
        slots.graph_offsets.clone().into_dispatch(), slots.graph_edges.clone().into_dispatch());
    let own_only = Tensor::<3>::from_dispatch(normalization)
        .narrow(1, 0, 1).narrow(2, 1, 1).lower_elem(0.0).reshape([batch, slots_per_row]);
    (Tensor::from_dispatch(output), own_only)
}

#[cfg(test)]
mod graph_attention_tests {
    use super::{dense_graph_attention, entity_graph_attention, launch_dimensions};
    use burn::cubecl::prelude::CubeDim;
    use burn::prelude::*;
    use dre_core::DocumentLayout;

    use crate::field_state::FieldReference;
    use crate::plan::SlotPlan;
    use crate::pointer::{SourcePointerContext, SourcePointerDocument};

    #[test]
    fn wave5b_graph_shared_key_value_tile_matches_dense_adjoint_cpu() {
        let device = Device::cpu().autodiff();
        let layout = DocumentLayout::packed(vec![vec![3], vec![1, 2]], 3);
        let plan = SlotPlan::queries(&layout, &[vec![3], vec![1, 1]]).unwrap();
        let slots = crate::plan::SlotTensors {
            graph_offsets: crate::plan::int(vec![0, 2, 4, 6, 7, 8, 9], [7], &device),
            graph_edges: crate::plan::int(vec![1, 2, 0, 2, 0, 1, 3, 4, 5], [9], &device),
            ..plan.tensors(&device)
        };
        let outside = crate::plan::boolean(
            vec![true, false, false, false, true, false, false, false, true,
                false, true, true, true, false, true, true, true, false],
            [2, 3, 3], &device,
        );
        let own_only = crate::plan::boolean(vec![false, false, false, true, true, true], [2, 3], &device);
        let make = |field: usize| {
            Tensor::<3>::from_data(TensorData::new(
                (0..24).map(|i| ((i * 13 + field * 5) % 17) as f32 * 0.125 - 1.0).collect::<Vec<_>>(),
                [6, 2, 2],
            ), &device)
        };
        let read = |t: &Tensor<3>| t.to_data().try_to_vec_as::<f32>().unwrap();
        let run = |tiled: bool| {
            let inputs: [_; 3] = std::array::from_fn(|field| make(field).require_grad());
            let [q, k, v] = inputs.clone();
            let output = if tiled {
                let (output, private) = entity_graph_attention(q, k, v, &slots);
                assert_eq!(private.to_data(), own_only.to_data());
                output
            } else {
                let split = |tensor: Tensor<3>| tensor.reshape([2, 3, 2, 2]).swap_dims(1, 2);
                dense_graph_attention(split(q), split(k), split(v), outside.clone(), own_only.clone())
                    .swap_dims(1, 2).reshape([6, 2, 2])
            };
            let values = read(&output);
            let gradients = (output * make(3)).sum().backward();
            let adjoints = inputs.map(|input| read(&input.grad(&gradients).unwrap()));
            (values, adjoints)
        };
        let (actual, actual_grads) = run(true);
        let (expected, expected_grads) = run(false);
        for (a, e) in std::iter::once(actual).chain(actual_grads)
            .zip(std::iter::once(expected).chain(expected_grads)) {
            for (a, e) in a.into_iter().zip(e) {
                assert!(a.is_finite() && (a-e).abs() < 3e-6, "{a} != {e}");
            }
        }
    }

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

    #[test]
    fn h151_off_diagonal_packed_graph_matches_f64_and_identity_adjoint_cpu() {
        let device = Device::ndarray().autodiff();
        let layout = DocumentLayout::packed(vec![vec![1, 1, 1]], 3);
        let plan = SlotPlan::queries(&layout, &[vec![3, 2, 1]]).unwrap().with_slot_padding(7)
            .permute_slots(&[vec![3, 0, 5, 1, 4, 2]]).unwrap();
        let documents = std::array::from_fn::<_, 3, _>(|document| SourcePointerDocument {
            row: 0, document, first_token: document, text: "a", token_offsets: &[(0, 1)],
        });
        let context = SourcePointerContext::new(
            &plan, Tensor::zeros([1, 3, 1], &device), &documents, Tensor::zeros([1], &device),
        ).unwrap();
        let slots = FieldReference::new(&plan, &context).unwrap().slots(&plan.tensors(&device));
        assert_eq!(slots.graph_offsets.to_data().try_to_vec_as::<i32>().unwrap(), [0, 1, 3, 4, 6, 7, 9, 10]);
        assert_eq!(slots.graph_edges.to_data().try_to_vec_as::<i32>().unwrap(), [4, 3, 5, 2, 1, 5, 0, 1, 3, 6]);

        const WIDTH: usize = 2;
        const SLOTS: usize = 7;
        let neighbors: [&[usize]; SLOTS] = [&[4], &[3, 5], &[2], &[1, 5], &[0], &[1, 3], &[6]];
        let own_only = [false, false, true, false, false, false, true];
        let offset = |slot: usize, channel: usize| slot * WIDTH + channel;
        let query = std::array::from_fn::<_, {SLOTS * WIDTH}, _>(|index| {
            if own_only[index / WIDTH] { f32::MAX } else { (index as f32 - 4.0) / 8.0 }
        });
        let key = query.map(|value| -value);
        let mut value = std::array::from_fn::<_, { SLOTS * WIDTH }, _>(|index| {
            if own_only[index / WIDTH] { 1e20 } else { (index as f32 + 1.0) / 4.0 }
        });
        value[offset(2, 0)] = -0.0;
        let upstream = std::array::from_fn::<_, { SLOTS * WIDTH }, _>(|index| {
            if own_only[index / WIDTH] { 1e20 } else { (index as f32 - 3.0) / 8.0 }
        });
        let tensor = |data: [f32; SLOTS * WIDTH]| {
            Tensor::<3>::from_data(TensorData::new(data.to_vec(), [SLOTS, 1, WIDTH]), &device)
        };
        let [q, k, v] = [query, key, value].map(|data| tensor(data).require_grad());
        let (output, bypass) = entity_graph_attention(q.clone(), k.clone(), v.clone(), &slots);
        assert_eq!(bypass.to_data().try_to_vec_as::<bool>().unwrap(), own_only);

        let mut expected = [0.0; SLOTS * WIDTH];
        let mut expected_grads = [[0.0; SLOTS * WIDTH]; 3];
        let scale = (WIDTH as f64).sqrt().recip();
        for (row, keys) in neighbors.into_iter().enumerate() {
            if own_only[row] {
                for channel in 0..WIDTH {
                    let index = offset(row, channel);
                    expected[index] = f64::from(value[index]);
                    expected_grads[2][index] = f64::from(upstream[index]);
                }
                continue;
            }
            let masses = keys.iter().map(|&other| {
                let dot: f64 = (0..WIDTH).map(|d| {
                    f64::from(query[offset(row, d)]) * f64::from(key[offset(other, d)])
                }).sum();
                (dot * scale).exp()
            }).collect::<Vec<_>>();
            let total: f64 = masses.iter().sum();
            for (&other, &mass) in keys.iter().zip(&masses) {
                for channel in 0..WIDTH {
                    expected[offset(row, channel)] += (mass / total) * f64::from(value[offset(other, channel)]);
                }
            }
            for (&other, mass) in keys.iter().zip(masses) {
                let probability = mass / total;
                let score_grad: f64 = (0..WIDTH).map(|d| f64::from(upstream[offset(row, d)])
                    * (f64::from(value[offset(other, d)]) - expected[offset(row, d)])).sum();
                for channel in 0..WIDTH {
                    let own = offset(row, channel);
                    let neighbor = offset(other, channel);
                    expected_grads[0][own] += scale * probability * score_grad * f64::from(key[neighbor]);
                    expected_grads[1][neighbor] += scale * probability * score_grad * f64::from(query[own]);
                    expected_grads[2][neighbor] += probability * f64::from(upstream[own]);
                }
            }
        }
        let close = |actual: Vec<f32>, expected: [f64; SLOTS * WIDTH]| {
            for (a, e) in actual.into_iter().zip(expected) {
                assert!(a.is_finite() && (f64::from(a) - e).abs() < 1e-6, "{a} != {e}");
            }
        };
        let actual = output.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(actual[offset(2, 0)].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(actual[offset(0, 0)], value[offset(4, 0)]);
        assert_eq!(actual[offset(4, 0)], value[offset(0, 0)]);
        close(actual, expected);
        let centered = output.clone() - output.detach();
        let grads = (centered * tensor(upstream)).sum().backward();
        for (input, expected) in [q, k, v].into_iter().zip(expected_grads) {
            close(input.grad(&grads).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), expected);
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "graph_attention_tests.rs"]
mod csr_reference_tests;
