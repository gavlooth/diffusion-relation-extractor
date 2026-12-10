//! Paper norm-floor normalization, distinct from HOLA's learned RMS norms.

use burn::prelude::*;

/// `x / max(||x||₂, 1e-12)`, with the floor before sqrt for a finite zero VJP.
/// The recurrent scan, not this function, owns the query's `1/sqrt(K)` scale.
pub(crate) fn l2_floor(x: Tensor<4>) -> Tensor<4> {
    x.clone() / x.square().sum_dim(3).clamp_min(1e-24).sqrt()
}
