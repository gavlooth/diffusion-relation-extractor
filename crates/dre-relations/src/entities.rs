//! Mention pooling, entity pooling and directed pair features (spec §1.3, §5).
//!
//! ```text
//! ẽ_{i,m} = W_e [h_start ; h_end ; AttnPool(H_span)]          per mention, H = H_final
//! e_i     = MentionPool_m ẽ_{i,m}  (+ type embedding when the type is known)
//! p_ij    = W_p [e_i ; e_j ; e_i ⊙ e_j ; φ(i,j)]
//! φ(i,j)  = [E_dist(bucket) + E_dir(direction) ; c_i ; c_j]
//! ```
//!
//! `AttnPool` is a softmax over the span's tokens of a learned score `w_a·h_t`; `MentionPool` is a softmax over the
//! entity's mentions of a learned score `w_m·ẽ_m`. Distance and direction come from the closest mention pair of the
//! two entities; `c_i, c_j` are the entity confidences (1 for provided entities). Because the slot is ordered,
//! `[e_i ; e_j]` already changes under a swap; the direction feature keeps the textual order as well.

use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;
use dre_core::{Precision, project};

use crate::plan::{DISTANCE_BUCKETS, SlotTensors};

#[derive(Config, Debug)]
pub struct PairEncoderConfig {
    /// Width of `H_final`, of entity vectors and of pair features.
    #[config(default = 512)]
    pub hidden: usize,
    /// Width of the learned distance/direction part of `φ`.
    #[config(default = 64)]
    pub distance_features: usize,
    /// Number of known entity types; 0 disables type embeddings.
    #[config(default = 0)]
    pub entity_types: usize,
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
}

impl PairEncoderConfig {
    pub fn init(&self, device: &Device) -> PairEncoder {
        let h = self.hidden;
        PairEncoder {
            span_score: LinearConfig::new(h, 1).init(device),
            mention_projection: LinearConfig::new(3 * h, h).init(device),
            mention_score: LinearConfig::new(h, 1).init(device),
            type_embedding: (self.entity_types > 0).then(|| EmbeddingConfig::new(self.entity_types, h).init(device)),
            distance_embedding: EmbeddingConfig::new(DISTANCE_BUCKETS, self.distance_features).init(device),
            direction_embedding: EmbeddingConfig::new(2, self.distance_features).init(device),
            pair_projection: LinearConfig::new(3 * h + self.distance_features + 2, h).init(device),
            hidden: h,
            entity_types: self.entity_types,
            mixed: self.precision == Precision::Bf16Mixed,
        }
    }
}

#[derive(Module, Debug)]
pub struct PairEncoder {
    /// `w_a`: token score inside a mention span.
    pub span_score: Linear,
    /// `W_e`: `[3h, h]`.
    pub mention_projection: Linear,
    /// `w_m`: mention score inside an entity.
    pub mention_score: Linear,
    pub type_embedding: Option<Embedding>,
    pub distance_embedding: Embedding,
    pub direction_embedding: Embedding,
    /// `W_p`: `[3h + d_φ + 2, h]`.
    pub pair_projection: Linear,
    hidden: usize,
    entity_types: usize,
    mixed: bool,
}

/// Entity vectors and the pair features of every slot.
#[derive(Debug, Clone)]
pub struct PairFeatures {
    /// `e_i`, `[N_e, h]` in the plan's flat entity order.
    pub entities: Tensor<2>,
    /// `p_ij`, `[B, M, h]`; zero at padded slots.
    pub pairs: Tensor<3>,
}

impl PairFeatures {
    pub fn without_autodiff(&self) -> Self {
        Self { entities: self.entities.clone().inner(), pairs: self.pairs.clone().inner() }
    }
}

impl PairEncoder {
    /// `ẽ_{i,m}` for every mention, `[N_m, h]`. `h_final: [B, T, h]`.
    pub fn mentions(&self, h_final: Tensor<3>, slots: &SlotTensors) -> Tensor<2> {
        let [b, t, h] = h_final.dims();
        assert_eq!(h, self.hidden, "H_final width");
        let flat = h_final.reshape([b * t, h]);
        let [mention_count, span] = slots.mention_token_missing.dims();

        let tokens = flat.clone().select(0, slots.mention_tokens.clone()).reshape([mention_count, span, h]);
        let scores = project(&self.span_score, tokens.clone(), self.mixed)
            .reshape([mention_count, span])
            .mask_fill(slots.mention_token_missing.clone(), f32::NEG_INFINITY);
        let weights = softmax(scores, 1).unsqueeze_dim::<3>(2);
        let pooled = (tokens * weights).sum_dim(1).reshape([mention_count, h]);

        let start = flat.clone().select(0, slots.mention_start.clone());
        let end = flat.select(0, slots.mention_end.clone());
        project(&self.mention_projection, Tensor::cat(vec![start, end, pooled], 1), self.mixed)
    }

    /// `e_i` for every entity, `[N_e, h]`, from mention vectors `[N_m, h]`.
    pub fn pool_mentions(&self, mentions: Tensor<2>, slots: &SlotTensors) -> Tensor<2> {
        let [entity_count, per_entity] = slots.entity_mention_missing.dims();
        let h = self.hidden;
        let gathered = mentions.select(0, slots.entity_mentions.clone()).reshape([entity_count, per_entity, h]);
        let scores = project(&self.mention_score, gathered.clone(), self.mixed)
            .reshape([entity_count, per_entity])
            .mask_fill(slots.entity_mention_missing.clone(), f32::NEG_INFINITY);
        let weights = softmax(scores, 1).unsqueeze_dim::<3>(2);
        let entities = (gathered * weights).sum_dim(1).reshape([entity_count, h]);
        if let Some(kind) = slots.largest_entity_type {
            assert!(
                kind < self.entity_types,
                "entity type {kind} given but the pair encoder has {} types",
                self.entity_types
            );
        }
        match &self.type_embedding {
            Some(types) => {
                let typed = types.weight.val().select(0, slots.entity_type.clone());
                entities + typed * slots.entity_type_known.clone()
            }
            None => entities,
        }
    }

    /// `p_ij` for every slot, `[B, M, h]`, from entity vectors `[N_e, h]`.
    pub fn pairs(&self, entities: Tensor<2>, slots: &SlotTensors) -> Tensor<3> {
        let (b, m, h) = (slots.batch, slots.slots_per_row, self.hidden);
        let subject = entities.clone().select(0, slots.subject.clone());
        let object = entities.select(0, slots.object.clone());
        let distance = self.distance_embedding.weight.val().select(0, slots.distance_bucket.clone())
            + self.direction_embedding.weight.val().select(0, slots.direction.clone());
        let product = subject.clone() * object.clone();
        let input = Tensor::cat(vec![subject, object, product, distance, slots.confidence.clone()], 1);
        project(&self.pair_projection, input, self.mixed).reshape([b, m, h]) * slots.slot_valid.clone().unsqueeze_dim::<3>(2)
    }

    /// Entity vectors and pair features from `H_final: [B, T, h]`.
    pub fn forward(&self, h_final: Tensor<3>, slots: &SlotTensors) -> PairFeatures {
        let mentions = self.mentions(h_final, slots);
        let entities = self.pool_mentions(mentions, slots);
        let pairs = self.pairs(entities.clone(), slots);
        PairFeatures { entities, pairs }
    }
}
