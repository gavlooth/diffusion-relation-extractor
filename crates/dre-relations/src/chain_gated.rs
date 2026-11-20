//! The gated transition product x · (W ⊙ (E_d ⊗ 1)) for every document d at once, as one
//! batched matrix product on the plain device, and the derivatives of a slot's products in
//! E and W from Σ (x/n)ᵀ β (the chain's backward sweep; no autodiff records the product).
//!
//! Shapes: x `[D,P,S]` (P rows per document), W `[S,S]`, gates E `[D,G,G]` with S = G·b.
//! With `transposed` the product is x · (W ⊙ (E_d ⊗ 1))ᵀ.
use burn::backend::{Backend, Dispatch, TensorMetadata, backend_extension, tensor::FloatTensor, wgpu::CubeBackend};
use burn::prelude::{Shape, Tensor};

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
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
