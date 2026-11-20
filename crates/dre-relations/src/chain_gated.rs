//! The gated transition product x · (W ⊙ (E_d ⊗ 1)) for every document d at once, as one
//! batched matrix product, with a hand-written backward that rebuilds the gated matrix
//! instead of keeping it: autodiff holds only the input, W and the gates.
//!
//! Shapes: x `[D,P,S]` (P rows per document), W `[S,S]`, gates E `[D,G,G]` with S = G·b.
//! With `transposed` the product is x · (W ⊙ (E_d ⊗ 1))ᵀ.
use burn::backend::{Backend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}},
    tensor::FloatTensor, wgpu::CubeBackend};
use burn::prelude::{Shape, Tensor};

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff, Fusion)]
trait GatedOps: Backend {
    #[fusion(dtype = x, shape = x)]
    fn gated_product(x: FloatTensor<Self>, weights: FloatTensor<Self>, gates: FloatTensor<Self>, transposed: bool) -> FloatTensor<Self>;
}

/// `[D,G,b,G,b]` views of W and of the gates expanded over each block.
fn blocks<B: Backend>(weights: FloatTensor<B>, gates: FloatTensor<B>) -> (FloatTensor<B>, FloatTensor<B>, [usize; 3]) {
    let [states, _] = weights.shape().dims::<2>();
    let [documents, groups, _] = gates.shape().dims::<3>();
    let width = states / groups;
    let full = Shape::new([documents, groups, width, groups, width]);
    let w = B::float_expand(B::float_reshape(weights, Shape::new([1, groups, width, groups, width])), full.clone());
    let e = B::float_expand(B::float_reshape(gates, Shape::new([documents, groups, 1, groups, 1])), full);
    (w, e, [documents, groups, states])
}

/// W ⊙ (E_d ⊗ 1) `[D,S,S]`.
fn matrix<B: Backend>(weights: FloatTensor<B>, gates: FloatTensor<B>) -> FloatTensor<B> {
    let (w, e, [documents, _, states]) = blocks::<B>(weights, gates);
    B::float_reshape(B::float_mul(w, e), Shape::new([documents, states, states]))
}

fn product<B: Backend>(x: FloatTensor<B>, weights: FloatTensor<B>, gates: FloatTensor<B>, transposed: bool) -> FloatTensor<B> {
    let m = matrix::<B>(weights, gates);
    B::float_matmul(x, if transposed { B::float_swap_dims(m, 1, 2) } else { m })
}

impl GatedOps for CubeBackend {
    fn gated_product(x: FloatTensor<Self>, weights: FloatTensor<Self>, gates: FloatTensor<Self>, transposed: bool) -> FloatTensor<Self> {
        product::<Self>(x, weights, gates, transposed)
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
impl GatedOps for burn::backend::NdArray {
    fn gated_product(x: FloatTensor<Self>, weights: FloatTensor<Self>, gates: FloatTensor<Self>, transposed: bool) -> FloatTensor<Self> {
        product::<Self>(x, weights, gates, transposed)
    }
}

impl<B: Backend + GatedOps, C: CheckpointStrategy> GatedOps for Autodiff<B, C> {
    fn gated_product(x: FloatTensor<Self>, weights: FloatTensor<Self>, gates: FloatTensor<Self>, transposed: bool) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct ProductBackward;
        impl<B: Backend + GatedOps> Backward<B, 3> for ProductBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, bool);
            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let delta = grads.consume::<B>(&ops.node);
                let (x, weights, gates, transposed) = ops.state;
                let [x_node, weights_node, gates_node] = ops.parents;
                if let Some(node) = &x_node {
                    grads.register::<B>(node.id, B::gated_product(delta.clone(), weights.clone(), gates.clone(), !transposed));
                }
                if weights_node.is_none() && gates_node.is_none() { return; }
                // ∂/∂M of Σ δ · out: xᵀδ for x M, δᵀx for x Mᵀ, `[D,S,S]`, never kept.
                let gradient = if transposed { B::float_matmul(B::float_swap_dims(delta, 1, 2), x) }
                    else { B::float_matmul(B::float_swap_dims(x, 1, 2), delta) };
                let (w, e, [documents, groups, states]) = blocks::<B>(weights, gates);
                let width = states / groups;
                let gradient = B::float_reshape(gradient, Shape::new([documents, groups, width, groups, width]));
                if let Some(node) = &gates_node {
                    let summed = B::float_sum_dim(B::float_sum_dim(B::float_mul(gradient.clone(), w), 4), 2);
                    grads.register::<B>(node.id, B::float_reshape(summed, Shape::new([documents, groups, groups])));
                }
                if let Some(node) = &weights_node {
                    let summed = B::float_sum_dim(B::float_mul(gradient, e), 0);
                    grads.register::<B>(node.id, B::float_reshape(summed, Shape::new([states, states])));
                }
            }
        }
        let parents = [x.node(), weights.node(), gates.node()];
        let (x, weights, gates) = (x.into_primitive(), weights.into_primitive(), gates.into_primitive());
        let output = B::gated_product(x.clone(), weights.clone(), gates.clone(), transposed);
        match ProductBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((x, weights, gates, transposed), output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
}

/// x · (W ⊙ (E_d ⊗ 1)) (or its transpose) for x `[D,P,S]`, W `[S,S]`, gates `[D,G,G]`.
pub(crate) fn gated_product(x: Tensor<3>, weights: Tensor<2>, gates: Tensor<3>, transposed: bool) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as GatedOps>::gated_product(x.into_dispatch(), weights.into_dispatch(), gates.into_dispatch(), transposed))
}

/// From P = Σ (x/n)ᵀ β `[D,S,S]` over the transfers of one slot (x the message into the
/// product, β the adjoint out of it): ∂/∂E_d `[D,G,G]` = Σ over each block of P ⊙ W, and
/// with `flows` P ⊙ (E_d ⊗ 1) `[D,S,S]`, which times W is the slot's share of ∂/∂ log W.
pub(crate) fn gated_derivatives(products: Tensor<3>, weights: Tensor<2>, gates: Tensor<3>, flows: bool) -> (Tensor<3>, Option<Tensor<3>>) {
    let [documents, states, _] = products.dims();
    let groups = gates.dims()[1];
    let width = states / groups;
    let blocks = products.reshape([documents, groups, width, groups, width]);
    let direct = (blocks.clone() * weights.reshape([1, groups, width, groups, width])).sum_dim(4).sum_dim(2)
        .reshape([documents, groups, groups]);
    let transition = flows.then(|| (blocks * gates.reshape([documents, groups, 1, groups, 1])).reshape([documents, states, states]));
    (direct, transition)
}
