//! The block-weighted transition product x · (W ⊙ (E_d ⊗ 1)) for every block of rows d at once,
//! group-wise: E_d is constant on the b×b blocks of W (S = G·b), so
//!   y[z′] = Σ_c E_d[c, g(z′)] · Σ_{z∈c} x[z] W[z, z′],
//! one matrix product batched over the G source groups (W read once for every row) and a
//! weighted sum over c. No `[D,S,S]` matrix is formed; the largest tensor is the `[G, rows, S]`
//! partial product (rows = D·P). The chain's transfers (`chain_kernels::Gated`) pass one row per
//! block, whose E_d are that row's gates with its source groups' shifts folded in, each at most
//! one. The gate derivative of a transfer is read from the same partial product.
//!
//! Shapes: x `[D,P,S]` (P rows per block), W `[S,S]`, weights E `[D,G,G]` with S = G·b.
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

/// Computes both x · (W ⊙ (E_d ⊗ 1))ᵀ (`[D,P,S]`) and the block sums
/// Σ_{p, z∈c, z′∈h} u[d,p,z] x[d,p,z′] W[z,z′] (`[D,G,G]`) from one shared partial matmul
/// `P[h,d,p,c,j] = Σ_{z′∈h} x[d,p,z′] Wᵀ[z′,(c,j)]`, halving backward transition GEMMs.
pub(crate) fn gated_transposed_with_gate_derivative(
    x: Tensor<3>,
    u: Tensor<3>,
    weights: Tensor<2>,
    gates: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let [documents, _, _] = x.dims();
    let groups = gates.dims()[1];
    let per = documents_per_kernel(&x, groups);
    let weights_t = weights.swap_dims(0, 1);
    let one = |x: Tensor<3>, u: Tensor<3>, gates: Tensor<3>| {
        let [documents, rows, states] = x.dims();
        let width = states / groups;
        let part = x.reshape([documents * rows, groups, width]).swap_dims(0, 1)
            .matmul(weights_t.clone().reshape([groups, width, states]))
            .reshape([groups, documents, rows, groups, width]);
        let gate_weights = gates.swap_dims(1, 2).swap_dims(0, 1)
            .reshape([groups, documents, 1, groups, 1]);
        let product = (part.clone() * gate_weights).sum_dim(0).reshape([documents, rows, states]);
        let direct = (part * u.reshape([1, documents, rows, groups, width]))
            .sum_dim(4).sum_dim(2)
            .reshape([groups, documents, groups])
            .permute([1, 2, 0]);
        (product, direct)
    };
    if documents <= per { return one(x, u, gates); }
    let (mut products, mut directs) = (Vec::new(), Vec::new());
    for ((x, u), gates) in x.split(per, 0).into_iter().zip(u.split(per, 0)).zip(gates.split(per, 0)) {
        let (product, direct) = one(x, u, gates);
        products.push(product);
        directs.push(direct);
    }
    (Tensor::cat(products, 0), Tensor::cat(directs, 0))
}

/// Block sums Σ_{p, z∈c, z′∈h} x[d,p,z] β[d,p,z′] W[z,z′] `[D,G,G]` of x the linear rows into the
/// product and β the linear adjoint rows out of it, both `[D,P,S]` (reference for parity tests).
#[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;

    #[test]
    fn gated_transposed_with_gate_derivative_matches_separate_calls_cpu() {
        let device = Device::ndarray();
        let (d, p, g, width) = (5, 3, 4, 6);
        let s = g * width;
        let x = Tensor::<3>::random([d, p, s], burn::tensor::Distribution::Uniform(0.0, 1.0), &device);
        let u = Tensor::<3>::random([d, p, s], burn::tensor::Distribution::Uniform(0.0, 1.0), &device);
        let w = Tensor::<2>::random([s, s], burn::tensor::Distribution::Uniform(0.0, 1.0), &device);
        let gates = Tensor::<3>::random([d, g, g], burn::tensor::Distribution::Uniform(0.0, 1.0), &device);
        let (prod_fused, dir_fused) = gated_transposed_with_gate_derivative(x.clone(), u.clone(), w.clone(), gates.clone());
        let prod_ref = gated_product(x.clone(), w.clone(), gates, true);
        let dir_ref = gated_gate_derivative(u, x, w, g);
        let max_err = |a: Tensor<3>, b: Tensor<3>| (a - b).abs().max().into_scalar::<f32>();
        assert!(max_err(prod_fused, prod_ref) < 1e-5);
        assert!(max_err(dir_fused, dir_ref) < 1e-5);
    }
}
