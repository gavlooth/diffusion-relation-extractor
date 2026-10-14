//! The assembled extractor: encoder → pair features → phase-1 baseline head and the phase-2 annotation denoiser.

use burn::module::ParamId;
use burn::prelude::*;
use dre_core::BatchLayout;
use dre_encoder::{EARLY_BANK_STAGE, Encoder, EncoderOutput, FINAL_BANK_STAGE, StageOperator};
use dre_relations::{
    AnnotationDenoiser, BaselineRelationHead, DenoiseOutput, DenoiseSchedule, PairEncoder, PairFeatures, SlotPlan,
    SlotTensors, SparseGlobalAttention1, SparseGlobalAttention2,
};

use crate::config::{ConfigError, RelationExtractorConfig};

// `S1` reads the encoder's `H_early` and `S2` its `H_final` (spec §4, §4.1).
const _: () = assert!(SparseGlobalAttention1::SOURCE_BANK_STAGE == EARLY_BANK_STAGE);
const _: () = assert!(SparseGlobalAttention2::SOURCE_BANK_STAGE == FINAL_BANK_STAGE);

#[derive(Module, Debug)]
pub struct RelationExtractor {
    pub encoder: Encoder,
    pub pairs: PairEncoder,
    pub baseline: BaselineRelationHead,
    pub denoiser: AnnotationDenoiser,
}

impl RelationExtractorConfig {
    /// Builds the model after [`RelationExtractorConfig::validate`].
    pub fn init(&self, device: &Device) -> Result<RelationExtractor, ConfigError> {
        self.validate()?;
        Ok(RelationExtractor {
            encoder: self.encoder.init(device).map_err(|error| ConfigError::Encoder(error.to_string()))?,
            pairs: self.pairs.init(device),
            baseline: self.baseline.init(device),
            denoiser: self.denoiser.init(device),
        })
    }
}

impl RelationExtractor {
    /// Parameter ids of every Lngram n-gram table (trained with their own learning-rate multiplier and decay).
    pub fn lngram_table_ids(&self) -> Vec<ParamId> {
        self.encoder
            .backbone
            .stages
            .iter()
            .filter_map(|stage| match &stage.operator {
                StageOperator::Lngram(lngram) => Some(lngram),
                _ => None,
            })
            .flat_map(|lngram| lngram.tables.iter().map(|table| table.weight.id))
            .collect()
    }

    /// `H_early`, `H_final` of a batch; `input_ids` is only read.
    pub fn encode(&self, input_ids: &Tensor<2, Int>, layout: &BatchLayout) -> EncoderOutput {
        self.encoder.forward(input_ids, layout)
    }

    /// Phase-1 relation logits `[B, M, R]`.
    pub fn baseline_logits(
        &self,
        encoded: &EncoderOutput,
        layout: &BatchLayout,
        slots: &SlotTensors,
        slot_chunk: usize,
    ) -> Tensor<3> {
        let pairs = self.pairs.forward(encoded.h_final.clone(), slots);
        self.baseline.forward(&pairs, encoded.h_final.clone(), layout, slots, slot_chunk)
    }

    /// Pair features of the slots.
    pub fn pair_features(&self, encoded: &EncoderOutput, slots: &SlotTensors) -> PairFeatures {
        self.pairs.forward(encoded.h_final.clone(), slots)
    }

    /// Full inference episode of the denoiser from the uniform prior (spec §6.5, §9).
    pub fn denoise(
        &self,
        encoded: &EncoderOutput,
        layout: &BatchLayout,
        plan: &SlotPlan,
        slots: &SlotTensors,
        schedule: &DenoiseSchedule,
    ) -> DenoiseOutput {
        let pairs = self.pair_features(encoded, slots);
        let cache = self.denoiser.prepare(encoded.h_early.clone(), encoded.h_final.clone(), layout);
        self.denoiser.run(plan, &pairs, &cache, slots, schedule, None)
    }
}
