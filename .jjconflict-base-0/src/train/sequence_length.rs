//! Token-axis rounding shared by production physical packing.

/// Round the longest row up to the length bucket without truncating source tokens.
pub fn padded_length(longest: usize, length_bucket: usize, max_tokens: usize) -> usize {
    longest.div_ceil(length_bucket.max(1)).saturating_mul(length_bucket.max(1)).min(max_tokens).max(longest)
}
