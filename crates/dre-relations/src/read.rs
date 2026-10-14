//! Head split/merge and the exact masked cross-attention used by the sparse global-attention layers
//! ([`crate::sparse_global_attention`], spec §4.1):
//!
//! ```text
//! read = softmax(Q Kᵀ / √head_dim + mask) V,     q: [B, H, C, Dh],   k, v: [B, H, T, Dh]
//! ```
//!
//! over **all** positions of the row; positions of other documents packed into the same row and padding
//! positions are masked to `-inf` before the softmax. Query length is the slot chunk size `C`.

use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::DType;

/// Projection-like matrix products keep the annotation simplex and downstream reductions in FP32.
pub(crate) fn mixed_matmul<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>, mixed: bool) -> Tensor<D> {
    if mixed {
        lhs.cast(DType::BF16).matmul(rhs.cast(DType::BF16)).cast(DType::F32)
    } else {
        lhs.matmul(rhs)
    }
}

/// `[B, T, heads·head_dim] -> [B, heads, T, head_dim]`.
pub fn split_heads(x: Tensor<3>, heads: usize) -> Tensor<4> {
    let [b, t, width] = x.dims();
    x.reshape([b, t, heads, width / heads]).swap_dims(1, 2)
}

/// `[B, heads, T, head_dim] -> [B, T, heads·head_dim]`.
pub fn merge_heads(x: Tensor<4>) -> Tensor<3> {
    let [b, heads, t, head_dim] = x.dims();
    x.swap_dims(1, 2).reshape([b, t, heads * head_dim])
}

/// Exact masked attention of `q: [B, H, C, Dh]` over `k, v: [B, H, T, Dh]`; `outside: [B, C, T]` is `true`
/// for keys a query must not see. Every query row must keep at least one key.
pub fn exact_read(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    read_weights(q, k, outside).matmul(v.cast(DType::F32))
}

/// Exact FP32 attention weights, `[B, H, C, T]` (masked keys get exactly 0). The slot-chunk axis is not a
/// second token axis; scores are materialized per chunk as counted by spec §6.6.
pub fn read_weights(q: Tensor<4>, k: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    let [b, heads, c, head_dim] = q.dims();
    let t = k.dims()[2];
    let scores = q.cast(DType::F32).matmul(k.cast(DType::F32).swap_dims(2, 3)).mul_scalar(1.0 / (head_dim as f64).sqrt());
    let mask = outside.unsqueeze_dim::<4>(1).expand([b, heads, c, t]);
    softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3)
}
