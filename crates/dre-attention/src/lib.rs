//! Local sliding-window attention and hybrid document-local global-relay sparse attention.

/// Fixed maximum source-token distance in either direction for every local attention path.
/// Simplification E15 (design choice): local source attention is deliberately limited to same-document keys
/// within ±24 positions (at most 49); it has no global-token or dilated-window path here. The windowed softmax
/// is exact on that restricted support, but this support restriction changes the model's attention graph.
pub const LOCAL_ATTENTION_RADIUS: usize = 24;

#[cfg(test)]
mod fixed_radius_tests;

mod layer;
mod rotary;
#[cfg(test)]
mod spike;
pub mod kernel;
mod attention_kernel;
mod oracle;
mod relay_attention_kernel;
mod relay;

pub use layer::{LocalAttention, LocalAttentionConfig};
pub use layer::ROTARY_MAX_TOKENS;
pub use relay::{LocalGlobalRelayAttention, LocalGlobalRelayAttentionConfig};

#[cfg(all(test, feature = "cuda"))]
mod bf16_tests;
#[cfg(test)]
mod relay_tests;
#[cfg(test)]
mod tests;
