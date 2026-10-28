//! Differentiable short depthwise convolution on one directional document ordering.

use burn::prelude::*;
use dre_core::BatchLayout;

/// Lag zero is the current token. Neither the input nor the weight VJP reads padding.
pub(crate) fn causal_depthwise(input: Tensor<3>, weight: Tensor<2>, layout: &BatchLayout) -> Tensor<3> {
    let [batch, tokens, channels] = input.dims();
    let [kernel, width] = weight.dims();
    assert_eq!(width, channels);
    assert!(kernel > 0 && tokens > 0);
    let invalid = layout.valid.clone().lower_elem(0.5);
    let input = input.mask_fill(invalid.clone(), 0.0);
    let positions = Tensor::<1, Int>::arange(0..tokens as i64, &input.device()).reshape([1, tokens, 1]);
    let relative = positions - layout.doc_start.clone().unsqueeze_dim::<3>(2);
    let mut result = None;
    for lag in 0..kernel.min(tokens) {
        let shifted = if lag == 0 {
            input.clone()
        } else {
            Tensor::cat(vec![
                Tensor::zeros([batch, lag, channels], &input.device()),
                input.clone().slice([0..batch, 0..tokens - lag, 0..channels]),
            ], 1)
        };
        // Explicit document-relative position is required at starts equal to zero.
        let inactive = relative.clone().lower_elem(lag as i64).bool_or(invalid.clone());
        let tap = weight.clone().slice([lag..lag + 1, 0..channels]).reshape([1, 1, channels]);
        let contribution = shifted.mask_fill(inactive, 0.0) * tap;
        result = Some(match result { None => contribution, Some(previous) => previous + contribution });
    }
    result.expect("nonempty short convolution").mask_fill(invalid, 0.0)
}
