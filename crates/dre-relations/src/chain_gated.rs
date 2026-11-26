//! The gated transition product x · (W ⊙ (E_d ⊗ 1)) for every document d at once, group-wise:
//! E_d is constant on the b×b blocks of W (S = G·b), so
//!   y[z′] = Σ_c E_d[c, g(z′)] · Σ_{z∈c} x[z] W[z, z′],
//! one matrix product batched over the G source groups (W read once for every row) and a
//! gate-weighted sum over c. No `[D,S,S]` matrix is formed; the largest tensor is the
//! `[G, rows, S]` partial product (rows = D·P). The gate derivative of a transfer is read from the
//! same partial product; only the per-document W flows (when asked) form `[D,S,S]`.
//!
//! Shapes: x `[D,P,S]` (P rows per document), W `[S,S]`, gates E `[D,G,G]` with S = G·b.
//! With `transposed` the product is x · (W ⊙ (E_d ⊗ 1))ᵀ = x · (Wᵀ ⊙ (E_dᵀ ⊗ 1)).
use burn::backend::{Backend, Dispatch, TensorMetadata, backend_extension, tensor::FloatTensor, wgpu::CubeBackend};
use burn::prelude::{Shape, Tensor};

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
trait GatedOps: Backend {
    #[fusion(dtype = x, shape = x)]
    fn gated_product(x: FloatTensor<Self>, weights: FloatTensor<Self>, gates: FloatTensor<Self>, transposed: bool) -> FloatTensor<Self>;
}

/// U = Σ_{z∈c} x[z] W[z, ·] `[G, D, P, G, b]` (source group c, document, row, target group h, offset j).
fn partial<B: Backend>(x: FloatTensor<B>, weights: FloatTensor<B>, groups: usize) -> FloatTensor<B> {
    let [documents, rows, states] = x.shape().dims::<3>();
    let width = states / groups;
    let x = B::float_reshape(x, Shape::new([documents * rows, groups, width]));
    let x = B::float_swap_dims(x, 0, 1);
    let w = B::float_reshape(weights, Shape::new([groups, width, states]));
    let u = B::float_matmul(x, w);
    B::float_reshape(u, Shape::new([groups, documents, rows, groups, width]))
}

/// The gates as `[G(c), D, 1, G(h), 1]` (from E_d[c,h]).
fn gate_blocks<B: Backend>(gates: FloatTensor<B>) -> FloatTensor<B> {
    let [documents, groups, _] = gates.shape().dims::<3>();
    let e = B::float_swap_dims(gates, 0, 1);
    B::float_reshape(e, Shape::new([groups, documents, 1, groups, 1]))
}

fn product<B: Backend>(x: FloatTensor<B>, weights: FloatTensor<B>, gates: FloatTensor<B>, transposed: bool) -> FloatTensor<B> {
    let [documents, rows, states] = x.shape().dims::<3>();
    let groups = gates.shape().dims::<3>()[1];
    let (weights, gates) = if transposed { (B::float_swap_dims(weights, 0, 1), B::float_swap_dims(gates, 1, 2)) } else { (weights, gates) };
    let u = partial::<B>(x, weights, groups);
    let y = B::float_sum_dim(B::float_mul(u, gate_blocks::<B>(gates)), 0);
    B::float_reshape(y, Shape::new([documents, rows, states]))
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

/// Elements of the `[G, rows, S]` partial product one kernel may form: 2^26 f32, 256 MiB, far
/// below the 2^32 elements past which a kernel needs 64-bit addressing (CubeCL 0.11.1 panics in
/// `FastDivmod::register` there). Larger products are split over documents.
pub(crate) const GATED_ELEMENTS: usize = 1 << 26;

/// Documents per kernel for x `[D,P,S]` and G groups (at least one).
fn documents_per_kernel(x: &Tensor<3>, groups: usize) -> usize {
    let [_, rows, states] = x.dims();
    (GATED_ELEMENTS / (groups * rows * states).max(1)).max(1)
}

/// x · (W ⊙ (E_d ⊗ 1)) (or its transpose) for x `[D,P,S]`, W `[S,S]`, gates `[D,G,G]`.
pub(crate) fn gated_product(x: Tensor<3>, weights: Tensor<2>, gates: Tensor<3>, transposed: bool) -> Tensor<3> {
    let [documents, _, _] = x.dims();
    let per = documents_per_kernel(&x, gates.dims()[1]);
    let one = |x: Tensor<3>, gates: Tensor<3>| Tensor::from_dispatch(<Dispatch as GatedOps>::gated_product(
        x.into_dispatch(), weights.clone().into_dispatch(), gates.into_dispatch(), transposed));
    if documents <= per { return one(x, gates); }
    Tensor::cat(x.split(per, 0).into_iter().zip(gates.split(per, 0)).map(|(x, gates)| one(x, gates)).collect(), 0)
}

/// One transfer's gate derivative ∂/∂E_d[c,h] = Σ_{p, z∈c, z′∈h} x[d,p,z] β[d,p,z′] W[z,z′] `[D,G,G]`
/// for x the (normalised) message into the product and β the adjoint out of it, both `[D,P,S]`:
/// Σ_{p,j} β[d,p,h,j] · U[c,d,p,h,j] with U the product's partial (no `[D,S,S]` formed).
pub(crate) fn gated_gate_derivative(x: Tensor<3>, beta: Tensor<3>, weights: Tensor<2>, groups: usize) -> Tensor<3> {
    let [documents, _, _] = x.dims();
    let per = documents_per_kernel(&x, groups);
    let one = |x: Tensor<3>, beta: Tensor<3>| {
        let [documents, rows, states] = x.dims();
        let width = states / groups;
        let u = x.reshape([documents * rows, groups, width]).swap_dims(0, 1).matmul(weights.clone().reshape([groups, width, states]))
            .reshape([groups, documents, rows, groups, width]);
        let direct = (u * beta.reshape([1, documents, rows, groups, width])).sum_dim(4).sum_dim(2);
        direct.reshape([groups, documents, groups]).swap_dims(0, 1)
    };
    if documents <= per { return one(x, beta); }
    Tensor::cat(x.split(per, 0).into_iter().zip(beta.split(per, 0)).map(|(x, beta)| one(x, beta)).collect(), 0)
}

/// The per-document Eq. (9) W flows of a slot from P = Σ (x/n)ᵀ β `[D,S,S]` over its transfers:
/// P ⊙ (E_d ⊗ 1), which times W is the slot's share of ∂/∂ log W. Formed only when flows are asked.
pub(crate) fn gated_flows(products: Tensor<3>, gates: Tensor<3>) -> Tensor<3> {
    let [documents, states, _] = products.dims();
    let groups = gates.dims()[1];
    let width = states / groups;
    (products.reshape([documents, groups, width, groups, width]) * gates.reshape([documents, groups, 1, groups, 1]))
        .reshape([documents, states, states])
}
