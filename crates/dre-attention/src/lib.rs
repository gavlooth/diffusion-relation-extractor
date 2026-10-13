//! Windowed bidirectional local attention for the document encoder.

mod layer;
mod spike;
pub mod kernel;
mod attention_kernel;
mod oracle;

pub use layer::{LocalAttention, LocalAttentionConfig};

#[cfg(test)]
mod tests;
