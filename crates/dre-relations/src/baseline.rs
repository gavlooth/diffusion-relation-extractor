//! Single-pass relation head of training phase 1 (spec §8.2, PLAN M5): pair features, one exact read over the
//! final bank of the slot's document, relation logits.
//!
//! ```text
//! b = p + CrossAttn(p; K, V),  K, V = W_{k,v} H_final  [B, heads, T, head_dim]
//! ℓ = W_rel RMSNorm(b) + c                              [B, M, R], zero at padded slots
//! ```
//!
//! Train with [`crate::training::relation_loss`] at temperature 1. The bank projection is the head's own; the
//! denoiser of phase 2 has separate banks.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use dre_core::BatchLayout;

use crate::entities::PairFeatures;
use crate::plan::SlotTensors;
use crate::read::{GlobalRead, GlobalReadConfig, split_heads};

#[derive(Config, Debug)]
pub struct BaselineHeadConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    #[config(default = 64)]
    pub labels: usize,
}

impl BaselineHeadConfig {
    pub fn init(&self, device: &Device) -> BaselineRelationHead {
        let width = self.heads * self.head_dim;
        BaselineRelationHead {
            key: LinearConfig::new(self.hidden, width).init(device),
            value: LinearConfig::new(self.hidden, width).init(device),
            read: GlobalReadConfig::new()
                .with_hidden(self.hidden)
                .with_heads(self.heads)
                .with_head_dim(self.head_dim)
                .init(device),
            norm: RmsNormConfig::new(self.hidden).init(device),
            output: LinearConfig::new(self.hidden, self.labels).init(device),
            heads: self.heads,
        }
    }
}

#[derive(Module, Debug)]
pub struct BaselineRelationHead {
    pub key: Linear,
    pub value: Linear,
    pub read: GlobalRead,
    pub norm: RmsNorm,
    pub output: Linear,
    heads: usize,
}

impl BaselineRelationHead {
    /// Relation logits `[B, M, R]`; the read runs over slot chunks of `slot_chunk`.
    pub fn forward(
        &self,
        pairs: &PairFeatures,
        h_final: Tensor<3>,
        layout: &BatchLayout,
        slots: &SlotTensors,
        slot_chunk: usize,
    ) -> Tensor<3> {
        assert!(slot_chunk > 0, "slot_chunk must be positive");
        let (b, m) = (slots.batch, slots.slots_per_row);
        let h_final = h_final * layout.valid.clone();
        let key = split_heads(self.key.forward(h_final.clone()), self.heads);
        let value = split_heads(self.value.forward(h_final), self.heads);
        let chunks = (0..m).step_by(slot_chunk).map(|start| {
            let range = start..(start + slot_chunk).min(m);
            let read = self.read.forward(
                pairs.pairs.clone().slice([0..b, range.clone()]),
                key.clone(),
                value.clone(),
                slots.outside_document(range.clone()),
            );
            let valid = slots.slot_valid.clone().slice([0..b, range]).unsqueeze_dim::<3>(2);
            self.output.forward(self.norm.forward(read)) * valid
        });
        Tensor::cat(chunks.collect(), 1)
    }
}
