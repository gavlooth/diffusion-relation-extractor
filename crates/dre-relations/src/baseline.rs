//! Single-pass relation head of training phase 1 (spec §8.2, PLAN M5): pair features, one exact read over the
//! final bank of the slot's document, relation logits.
//!
//! ```text
//! b = p + CrossAttn(p; K, V),  K, V = W_{k,v} H_final  [B, heads, T, head_dim]
//! ℓ = W_rel RMSNorm(b) + c                              [B, M, R], zero at padded slots
//! ```
//!
//! Train with [`crate::training::relation_loss`] at temperature 1. The read is the head's own instance of the
//! stage-15 layer type [`SparseGlobalAttention2`]; the denoiser of phase 2 has separate layers and parameters.

use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use dre_core::{BatchLayout, Precision, project};

use crate::entities::PairFeatures;
use crate::plan::SlotTensors;
use crate::sparse_global_attention::{SparseGlobalAttention2, SparseGlobalAttentionConfig};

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
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
}

impl BaselineHeadConfig {
    pub fn init(&self, device: &Device) -> BaselineRelationHead {
        // The shared sparse-global component failed its BF16 f64 gradient gate; keep its projections FP32.
        let read = SparseGlobalAttentionConfig::new()
            .with_hidden(self.hidden).with_heads(self.heads).with_head_dim(self.head_dim).with_precision(Precision::Fp32);
        BaselineRelationHead {
            read: SparseGlobalAttention2::new(&read, device),
            norm: RmsNormConfig::new(self.hidden).init(device),
            output: LinearConfig::new(self.hidden, self.labels).init(device),
            mixed: self.precision == Precision::Bf16Mixed,
        }
    }
}

#[derive(Module, Debug)]
pub struct BaselineRelationHead {
    pub read: SparseGlobalAttention2,
    pub norm: RmsNorm,
    pub output: Linear,
    mixed: bool,
}

impl BaselineRelationHead {
    /// Relation logits `[B, M, R]`; the read runs over slot chunks of `slot_chunk`. A batch without candidate
    /// slots (`M = 0`) returns `[B, 0, R]` without reading the bank.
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
        if m == 0 {
            return Tensor::empty([b, 0, self.output.weight.dims()[1]], &h_final.device());
        }
        let bank = self.read.project_bank(h_final.mask_fill(layout.valid.clone().lower_elem(0.5),0.0));
        let chunks = (0..m).step_by(slot_chunk).map(|start| {
            let range = start..(start + slot_chunk).min(m);
            let invalid = slots.slot_valid.clone().slice([0..b,range.clone()]).lower_elem(0.5).unsqueeze_dim::<3>(2);
            let read = self.read.forward(
                pairs.pairs.clone().slice([0..b, range.clone()]).mask_fill(invalid.clone(),0.0),
                &bank,
                slots.outside_document(range.clone()),
            );
            project(&self.output, self.norm.forward(read.mask_fill(invalid.clone(),0.0)), self.mixed).mask_fill(invalid,0.0)
        });
        Tensor::cat(chunks.collect(), 1)
    }
}
