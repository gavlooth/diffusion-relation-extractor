//! Differentiable short depthwise convolution on one directional document ordering.

use burn::prelude::*;
use dre_core::BatchLayout;

/// Lag zero reads the current token. The bias-free Q/K/V projections preserve zero padding.
pub(crate) fn causal_depthwise(zero_padded_input: Tensor<3>, weight: Tensor<2>, layout: &BatchLayout) -> Tensor<3> {
    let [batch, tokens, channels] = zero_padded_input.dims();
    let [kernel, width] = weight.dims();
    assert_eq!(width, channels);
    assert!(kernel > 0 && tokens > 0);
    let prefix = kernel.min(tokens) - 1;
    let tap = |lag| weight.clone().slice([lag..lag + 1, 0..channels]).reshape([1, 1, channels]);
    let mut result = zero_padded_input.clone() * tap(0);
    if prefix > 0 {
        let zeros = Tensor::zeros([batch, prefix, channels], (&zero_padded_input.device(), zero_padded_input.dtype()));
        let padded = Tensor::cat(vec![zeros, zero_padded_input], 1);
        for lag in 1..=prefix {
            let start = prefix - lag;
            let shifted = padded.clone().slice([0..batch, start..start + tokens, 0..channels]);
            // Padding and the first token of each document both have position zero.
            let before_start = layout.position_ids.clone().lower_elem(lag as i64).unsqueeze_dim::<3>(2);
            result = result + shifted.mask_fill(before_start, 0.0) * tap(lag);
        }
    }
    result
}
