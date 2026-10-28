//! Dispatch/autodiff boundary for exact original-source HOLA reads.
use burn::backend::{
    AutodiffBackend, Backend, Dispatch,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    backend_extension, tensor::FloatTensor, fusion::custom::TensorSpec, wgpu::CubeBackend,
};
use burn::prelude::Tensor;
use crate::hola::HolaPlan;

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
pub trait HolaOps: Backend {
    #[fusion(meta = |q: &TensorSpec, _k, v: &TensorSpec, _scores, _map, _documents, _sink, capacity: &usize, _span, snapshots: &usize| {
        let [batch, time, heads, _] = q.shape.dims::<4>();
        (
            v.clone(),
            TensorSpec::new([(*snapshots * heads * *capacity).max(1)].into(), q.dtype),
            TensorSpec::new([batch, time, heads].into(), q.dtype),
            TensorSpec::new([batch, time, heads, 2].into(), q.dtype),
        )
    })]
    fn hola_read(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        scores: FloatTensor<Self>, map: FloatTensor<Self>, documents: FloatTensor<Self>,
        sink: FloatTensor<Self>, capacity: usize, span: usize, snapshots: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = |q: &TensorSpec, k: &TensorSpec, v: &TensorSpec, _map, sink: &TensorSpec, _schedule, _expiry, _output, _stats, _upstream, _capacity, _span| {
        (q.clone(), k.clone(), v.clone(), sink.clone())
    })]
    fn hola_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        map: FloatTensor<Self>, sink: FloatTensor<Self>, schedule: FloatTensor<Self>,
        expiry: FloatTensor<Self>, output: FloatTensor<Self>, stats: FloatTensor<Self>,
        upstream: FloatTensor<Self>, capacity: usize, span: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl HolaOps for CubeBackend {
    fn hola_read(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        scores: FloatTensor<Self>, map: FloatTensor<Self>, documents: FloatTensor<Self>,
        sink: FloatTensor<Self>, capacity: usize, span: usize, snapshots: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        crate::hola::run_read(q, k, v, scores, map, documents, sink, capacity, span, snapshots)
    }
    fn hola_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        map: FloatTensor<Self>, sink: FloatTensor<Self>, schedule: FloatTensor<Self>,
        expiry: FloatTensor<Self>, output: FloatTensor<Self>, stats: FloatTensor<Self>,
        upstream: FloatTensor<Self>, capacity: usize, span: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        crate::hola::run_backward(q, k, v, map, sink, schedule, expiry, output, stats, upstream, capacity, span)
    }
}

impl<B: Backend + HolaOps, C: CheckpointStrategy> HolaOps for Autodiff<B, C> {
    fn hola_read(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        scores: FloatTensor<Self>, map: FloatTensor<Self>, documents: FloatTensor<Self>,
        sink: FloatTensor<Self>, capacity: usize, span: usize, snapshots: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct ReadBackward;
        impl<B: Backend + HolaOps> Backward<B, 4> for ReadBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>,
                FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>,
                (usize, usize));
            fn backward(self, ops: Ops<Self::State, 4>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let upstream = grads.consume::<B>(&ops.node);
                let (q, k, v, map, sink, schedule, expiry, output, stats, (capacity, span)) = ops.state;
                let (dq, dk, dv, ds) = B::hola_backward(q, k, v, map, sink, schedule, expiry, output, stats, upstream, capacity, span);
                let [nq, nk, nv, ns] = ops.parents;
                if let Some(node) = nq { grads.register::<B>(node.id, dq); }
                if let Some(node) = nk { grads.register::<B>(node.id, dk); }
                if let Some(node) = nv { grads.register::<B>(node.id, dv); }
                if let Some(node) = ns { grads.register::<B>(node.id, ds); }
            }
        }
        let parents = [q.node(), k.node(), v.node(), sink.node()];
        let (q, k, v, scores, map, documents, sink) = (q.into_primitive(), k.into_primitive(), v.into_primitive(),
            scores.into_primitive(), map.into_primitive(), documents.into_primitive(), sink.into_primitive());
        let (output, schedule, expiry, stats) = B::hola_read(q.clone(), k.clone(), v.clone(), scores,
            map.clone(), documents, sink.clone(), capacity, span, snapshots);
        // Ranking is detached metadata; no rank surrogate or score gradient.
        // The original Q/K/V and sink are the four differentiable parents.
        let schedule_ad = Self::from_inner(schedule.clone());
        let expiry_ad = Self::from_inner(expiry.clone());
        let stats_ad = Self::from_inner(stats.clone());
        let output_ad = match ReadBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((q, k, v, map, sink, schedule, expiry, output.clone(), stats, (capacity, span)), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        };
        (output_ad, schedule_ad, expiry_ad, stats_ad)
    }

    fn hola_backward(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>,
        map: FloatTensor<Self>, sink: FloatTensor<Self>, schedule: FloatTensor<Self>,
        expiry: FloatTensor<Self>, output: FloatTensor<Self>, stats: FloatTensor<Self>,
        upstream: FloatTensor<Self>, capacity: usize, span: usize)
        -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (dq, dk, dv, ds) = B::hola_backward(q.into_primitive(), k.into_primitive(), v.into_primitive(),
            map.into_primitive(), sink.into_primitive(), schedule.into_primitive(), expiry.into_primitive(),
            output.into_primitive(), stats.into_primitive(), upstream.into_primitive(), capacity, span);
        (Self::from_inner(dq), Self::from_inner(dk), Self::from_inner(dv), Self::from_inner(ds))
    }
}

/// Read previous completed directional chunks' top-surprise source positions
/// plus causal current-logical-chunk positions (including self).
///
/// Q/K are independently learned-RMS-normalized pre-floor features, not the
/// recurrence's L2-normalized Q/K. V is the original pre-floor source value.
/// All four tensors are [batch,time,head,channel], score width 1; sink is [head]
/// and represents a zero-valued attention entry with a learned logit. Q/K widths
/// are 32, V width is 64. Padding emits zero. Selection has no gradient; exact
/// first-order VJPs reach every original Q/K/V and sink used by the read.
/// This is directional memory causality, not a claim that the whole encoder is causal.
pub fn read(q: Tensor<4>, k: Tensor<4>, raw_v: Tensor<4>, scores: Tensor<4>,
    plan: &HolaPlan, sink: Tensor<1>) -> Tensor<4> {
    let [batch, time, heads, keys] = q.dims();
    assert_eq!(plan.shape(), [batch, time]);
    assert_eq!(keys, 32);
    assert_eq!(k.dims(), [batch, time, heads, 32]);
    assert_eq!(raw_v.dims(), [batch, time, heads, 64]);
    assert_eq!(scores.dims(), [batch, time, heads, 1]);
    assert_eq!(sink.dims(), [heads]);
    let (output, _, _, _) = <Dispatch as HolaOps>::hola_read(q.into_dispatch(), k.into_dispatch(),
        raw_v.into_dispatch(), scores.into_dispatch(), plan.map.clone().into_dispatch(),
        plan.documents.clone().into_dispatch(), sink.into_dispatch(), plan.capacity,
        plan.logical_span, plan.snapshots);
    Tensor::from_dispatch(output)
}
