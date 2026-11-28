//! Factorized token embedding (spec §1.2): `E: [V, 256]` lookup, then `P: 256 → 640` projection.
//!
//! Simplification E01 (design choice): the 640-wide encoder input factors through a learned 256-wide
//! token representation; this removes 384 independent input coordinates per token versus a full-width table.
//!
//! ```text
//! ids [B,T] → E[ids] [B,T,256] → select valid → · P [B,T,640] → select valid
//! ```
//!
//! `P` has no bias, so the module holds exactly `V·d_emb + d_emb·d` weights (33,718,272 at current sizes).
//! No absolute position table: position information comes from rotary encoding inside local attention
//! (spec §1.2). There is no vocabulary-sized output head anywhere in the encoder.
//!
//! Initialization: Burn defaults, `E ~ N(0, 1)` and `P ~ U(−1/√d_emb, 1/√d_emb)`.

use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use dre_core::BatchLayout;

#[derive(Config, Debug)]
pub struct FactorizedEmbeddingConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Tokenizer vocabulary size `V`, including specials and byte-fallback pieces.
    #[config(default = 131072)]
    pub vocab_size: usize,
    /// Lookup width `d_emb`.
    #[config(default = 256)]
    pub embedding_dim: usize,
    /// Model width `d`.
    #[config(default = 640)]
    pub d_model: usize,
}

impl FactorizedEmbeddingConfig {
    pub fn init(&self, device: &Device) -> FactorizedEmbedding {
        FactorizedEmbedding {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            table: EmbeddingConfig::new(self.vocab_size, self.embedding_dim).init(device),
            projection: LinearConfig::new(self.embedding_dim, self.d_model).with_bias(false).init(device),
        }
    }
}

#[derive(Module, Debug)]
pub struct FactorizedEmbedding {
    mixed: bool,
    /// `E: [V, d_emb]`.
    pub table: Embedding,
    /// `P: [d_emb, d]`, no bias.
    pub projection: Linear,
}

impl FactorizedEmbedding {
    /// `[B, T]` token ids to `[B, T, d]` features, exactly 0 at padded positions.
    ///
    /// The ids are borrowed and only read: the lookup works on a new handle to the same values, and nothing in
    /// the encoder writes token ids (spec §0.1, §13 `forbid_mutating_source_ids`). Every id must be below `V`.
    pub fn forward(&self, input_ids: &Tensor<2, Int>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens] = input_ids.dims();
        assert_eq!(
            [batch, tokens],
            [layout.host.batch(), layout.host.tokens()],
            "input ids [B, T] differ from the batch layout"
        );
        // Select before the trainable projection: multiplying a dirty lookup by zero afterward
        // leaves NaNs in both the output and the projection's weight gradient.
        let invalid = layout.valid.clone().equal_elem(0.0);
        let embedded = self.table.forward(input_ids.clone());
        let shape = embedded.dims();
        let embedded = embedded.mask_fill(invalid.clone().expand(shape), 0.0);
        let features = dre_core::project(&self.projection, embedded, self.mixed);
        let shape = features.dims();
        features.mask_fill(invalid.expand(shape), 0.0)
    }
}
