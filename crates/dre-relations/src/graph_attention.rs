//! Production FP32 attention over the symmetric entity-sharing CSR graph. Backward recomputes probabilities;
//! neither direction materializes gathered keys/values or an edge-by-channel activation tensor.
//! CPU unit tests use the existing dense masked-attention oracle with the same complete CSR edge set.
use burn::backend::{Backend, AutodiffBackend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::Shape;
use cubecl::frontend::{Array, Tensor as View};

fn forward_meta(q: &TensorSpec, _k: &TensorSpec, _v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec) -> (TensorSpec, TensorSpec) {
    (q.clone(), TensorSpec::new(Shape::new([q.shape[0], q.shape[1]]), burn::tensor::DType::F32))
}
fn backward_meta(q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, _offsets: &TensorSpec, _edges: &TensorSpec,
    _output: &TensorSpec, _lse: &TensorSpec, _grad: &TensorSpec) -> (TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone())
}
#[backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait EntityGraphOps: Backend {
    #[fusion(meta = forward_meta)]
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = backward_meta)]
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>, output: FloatTensor<Self>, lse: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[cube(launch)]
fn graph_forward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    output: &mut View<f32>, lse: &mut View<f32>, #[comptime] width: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let qb = slot * q.stride(0) + head * q.stride(1);
    let ob = slot * output.stride(0) + head * output.stride(1);
    let mut accum = Array::<f32>::new(width);
    let mut d = 0usize;
    while d < width { accum[d] = 0.0; d += 1usize; }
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
        d = 0usize;
        while d < width { dot += q[qb + d * q.stride(2)] * k[kb + d * k.stride(2)]; d += 1usize; }
        let score = dot * scale;
        let next = if score > maximum { score } else { maximum };
        let alpha = (maximum - next).exp();
        let probability = (score - next).exp();
        total = total * alpha + probability;
        d = 0usize;
        while d < width { accum[d] = accum[d] * alpha + probability * v[vb + d * v.stride(2)]; d += 1usize; }
        maximum = next;
        edge += 1usize;
    }
    d = 0usize;
    let output_stride = output.stride(2);
    while d < width { output[ob + d * output_stride] = accum[d] / total; d += 1usize; }
    let lse_destination = slot * lse.stride(0) + head * lse.stride(1);
    lse[lse_destination] = maximum + total.ln();
}

#[cube(launch)]
fn graph_query_backward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    output: &View<f32>, lse: &View<f32>, grad: &View<f32>, dq: &mut View<f32>, delta: &mut View<f32>,
    #[comptime] width: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let qb = slot * q.stride(0) + head * q.stride(1);
    let gb = slot * grad.stride(0) + head * grad.stride(1);
    let ob = slot * output.stride(0) + head * output.stride(1);
    let mut correction = f32::cast_from(0.0_f32);
    let mut d = 0usize;
    while d < width { correction += grad[gb + d * grad.stride(2)] * output[ob + d * output.stride(2)]; d += 1usize; }
    let delta_destination = slot * delta.stride(0) + head * delta.stride(1);
    delta[delta_destination] = correction;
    let mut accum = Array::<f32>::new(width);
    d = 0usize;
    while d < width { accum[d] = 0.0; d += 1usize; }
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    while edge < end {
        let other = u32::cast_from(edges[edge]) as usize;
        let kb = other * k.stride(0) + head * k.stride(1);
        let vb = other * v.stride(0) + head * v.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        let mut gv = f32::cast_from(0.0_f32);
        d = 0usize;
        while d < width {
            dot += q[qb + d * q.stride(2)] * k[kb + d * k.stride(2)];
            gv += grad[gb + d * grad.stride(2)] * v[vb + d * v.stride(2)];
            d += 1usize;
        }
        let probability = (dot * scale - lse[slot * lse.stride(0) + head * lse.stride(1)]).exp();
        let ds = probability * (gv - correction) * scale;
        d = 0usize;
        while d < width { accum[d] += ds * k[kb + d * k.stride(2)]; d += 1usize; }
        edge += 1usize;
    }
    d = 0usize;
    let destination = slot * dq.stride(0) + head * dq.stride(1);
    let destination_stride = dq.stride(2);
    while d < width { dq[destination + d * destination_stride] = accum[d]; d += 1usize; }
}

#[cube(launch)]
fn graph_key_value_backward_kernel<I: Int>(q: &View<f32>, k: &View<f32>, v: &View<f32>, offsets: &View<I>, edges: &View<I>,
    delta: &View<f32>, lse: &View<f32>, grad: &View<f32>, dk: &mut View<f32>, dv: &mut View<f32>,
    #[comptime] width: usize, #[define(I)] _types: ElemType) {
    let row = CUBE_POS as usize * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    let heads = q.shape(1);
    if row >= q.shape(0) * heads { terminate!(); }
    let slot = row / heads;
    let head = row % heads;
    let kb = slot * k.stride(0) + head * k.stride(1);
    let vb = slot * v.stride(0) + head * v.stride(1);
    let mut key_grad = Array::<f32>::new(width);
    let mut value_grad = Array::<f32>::new(width);
    let mut d = 0usize;
    while d < width { key_grad[d] = 0.0; value_grad[d] = 0.0; d += 1usize; }
    let scale = 1.0_f32 / f32::cast_from(width).sqrt();
    // Entity sharing is symmetric: neighbors of this key are exactly its incoming query slots.
    let mut edge = u32::cast_from(offsets[slot]) as usize;
    let end = u32::cast_from(offsets[slot + 1usize]) as usize;
    while edge < end {
        let other = u32::cast_from(edges[edge]) as usize;
        let qb = other * q.stride(0) + head * q.stride(1);
        let gb = other * grad.stride(0) + head * grad.stride(1);
        let mut dot = f32::cast_from(0.0_f32);
        let mut gv = f32::cast_from(0.0_f32);
        let correction = delta[other * delta.stride(0) + head * delta.stride(1)];
        d = 0usize;
        while d < width {
            dot += q[qb + d * q.stride(2)] * k[kb + d * k.stride(2)];
            gv += grad[gb + d * grad.stride(2)] * v[vb + d * v.stride(2)];
            d += 1usize;
        }
        let probability = (dot * scale - lse[other * lse.stride(0) + head * lse.stride(1)]).exp();
        let ds = probability * (gv - correction) * scale;
        d = 0usize;
        while d < width {
            key_grad[d] += ds * q[qb + d * q.stride(2)];
            value_grad[d] += probability * grad[gb + d * grad.stride(2)];
            d += 1usize;
        }
        edge += 1usize;
    }
    d = 0usize;
    let key_destination = slot * dk.stride(0) + head * dk.stride(1);
    let value_destination = slot * dv.stride(0) + head * dv.stride(1);
    let key_stride = dk.stride(2);
    let value_stride = dv.stride(2);
    while d < width {
        dk[key_destination + d * key_stride] = key_grad[d];
        dv[value_destination + d * value_stride] = value_grad[d];
        d += 1usize;
    }
}

fn dispatch(client: &Client, rows: usize) -> CubeCount {
    let groups = rows.div_ceil(32);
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
        let lse = CubeBackend::float_empty(Shape::new([slots, heads]), &device, burn::tensor::DType::F32.into());
        if slots > 0 {
            let client = q.client.clone();
            let types = dtype_to_storage_type(offsets.dtype);
            graph_forward_kernel::launch(&client, dispatch(&client, slots * heads), CubeDim::new_1d(32),
                q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), offsets.into_tensor_arg(), edges.into_tensor_arg(),
                output.clone().into_tensor_arg(), lse.clone().into_tensor_arg(), width, types);
        }
        (output, lse)
    }
    fn entity_graph_backward(q: CubeTensor, k: CubeTensor, v: CubeTensor, offsets: CubeTensor, edges: CubeTensor, output: CubeTensor, lse: CubeTensor, grad: CubeTensor) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [slots, heads, width] = q.shape().dims::<3>();
        let device = q.device.clone();
        let dq = CubeBackend::float_empty(q.shape(), &device, burn::tensor::DType::F32.into());
        let dk = CubeBackend::float_empty(k.shape(), &device, burn::tensor::DType::F32.into());
        let dv = CubeBackend::float_empty(v.shape(), &device, burn::tensor::DType::F32.into());
        let delta = CubeBackend::float_empty(Shape::new([slots, heads]), &device, burn::tensor::DType::F32.into());
        if slots > 0 {
            let client = q.client.clone();
            let count = dispatch(&client, slots * heads);
            let types = dtype_to_storage_type(offsets.dtype);
            graph_query_backward_kernel::launch(&client, count.clone(), CubeDim::new_1d(32),
                q.clone().into_tensor_arg(), k.clone().into_tensor_arg(), v.clone().into_tensor_arg(), offsets.clone().into_tensor_arg(), edges.clone().into_tensor_arg(),
                output.into_tensor_arg(), lse.clone().into_tensor_arg(), grad.clone().into_tensor_arg(), dq.clone().into_tensor_arg(), delta.clone().into_tensor_arg(), width, types);
            graph_key_value_backward_kernel::launch(&client, count, CubeDim::new_1d(32),
                q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), offsets.into_tensor_arg(), edges.into_tensor_arg(),
                delta.into_tensor_arg(), lse.into_tensor_arg(), grad.into_tensor_arg(), dk.clone().into_tensor_arg(), dv.clone().into_tensor_arg(), width, types);
        }
        (dq, dk, dv)
    }
}
#[derive(Clone, Debug)]
struct BackwardState<B: Backend> {
    q: B::FloatTensorPrimitive, k: B::FloatTensorPrimitive, v: B::FloatTensorPrimitive,
    offsets: B::IntTensorPrimitive, edges: B::IntTensorPrimitive,
    output: B::FloatTensorPrimitive, lse: B::FloatTensorPrimitive,
}
impl<B: Backend + EntityGraphOps, C: CheckpointStrategy> EntityGraphOps for Autodiff<B, C> {
    fn entity_graph_forward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)] struct GraphBackward;
        impl<B: Backend + EntityGraphOps> Backward<B, 3> for GraphBackward {
            type State = BackwardState<B>;
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [nq, nk, nv] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let BackwardState { q, k, v, offsets, edges, output, lse } = ops.state;
                let (dq, dk, dv) = B::entity_graph_backward(q, k, v, offsets, edges, output, lse, grad);
                if let Some(n) = nq { grads.register::<B>(n.id, dq); }
                if let Some(n) = nk { grads.register::<B>(n.id, dk); }
                if let Some(n) = nv { grads.register::<B>(n.id, dv); }
            }
        }
        let nodes = [q.node(), k.node(), v.node()];
        let (q, k, v) = (q.into_primitive(), k.into_primitive(), v.into_primitive());
        let (output, lse) = B::entity_graph_forward(q.clone(), k.clone(), v.clone(), offsets.clone(), edges.clone());
        let state = BackwardState { q, k, v, offsets, edges, output: output.clone(), lse: lse.clone() };
        match GraphBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => (prep.finish(state, output), <Self as AutodiffBackend>::from_inner(lse)),
            OpsKind::UnTracked(prep) => (prep.finish(output), <Self as AutodiffBackend>::from_inner(lse)),
        }
    }
    fn entity_graph_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, offsets: IntTensor<Self>, edges: IntTensor<Self>, output: FloatTensor<Self>, lse: FloatTensor<Self>, grad: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dq, dk, dv) = B::entity_graph_backward(Self::inner(q), Self::inner(k), Self::inner(v), offsets, edges, Self::inner(output), Self::inner(lse), Self::inner(grad));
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
    for tensor in [&q, &k, &v] {
        assert_eq!(tensor.dtype(), burn::tensor::DType::F32, "entity graph reductions require FP32");
    }
    // CPU unit tests retain the complete graph through the existing exact masked-attention oracle.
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
        slots.graph_offsets.clone().into_dispatch(), slots.graph_edges.clone().into_dispatch());
    burn::Tensor::from_dispatch(output)
}
