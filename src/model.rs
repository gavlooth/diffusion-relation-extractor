//! The assembled extractor, including the five jointly learned output and refinement modules.

use burn::module::ParamId;
use burn::prelude::*;
use dre_core::BatchLayout;
use dre_encoder::{EARLY_BANK_STAGE, Encoder, EncoderOutput, FINAL_BANK_STAGE, StageOperator};
use dre_relations::{
    AnnotationDenoiser, BaselineRelationHead, PairEncoder, PairFeatures, SlotTensors,
    SparseGlobalAttention1, SparseGlobalAttention2,
    BoundaryPairScorer, FactOutputDecider, DuplicateFactDetector, SameEntityLinker, SameEntityLinkerConfig,
};
use dre_relations::remask::RefinementDecider;
use serde::Serialize;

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
    pub energy: dre_relations::energy_guidance::EnergyGuidance,
    pub boundary_pair_scorer: BoundaryPairScorer,
    pub fact_output_decider: FactOutputDecider,
    pub duplicate_fact_detector: DuplicateFactDetector,
    pub same_entity_linker: SameEntityLinker,
    pub refinement_decider: RefinementDecider,
}

/// Native module shape counts; no forward computation or parameter data is read.
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder: usize,
    pub pairs: usize,
    pub baseline: usize,
    pub denoiser: usize,
    /// Included in `denoiser`; exposed separately so refinement capacity is auditable.
    pub retained_context_markers: usize,
    /// Included in `denoiser`; the normalized joint annotation distribution.
    pub joint_circuit: usize,
    pub energy: usize,
    pub boundary_pair_scorer: usize,
    pub fact_output_decider: usize,
    pub duplicate_fact_detector: usize,
    pub same_entity_linker: usize,
    pub refinement_decider: usize,
    pub learned_output_total: usize,
    pub total: usize,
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
            energy: self.energy.init(device),
            boundary_pair_scorer: BoundaryPairScorer::new(self.denoiser.hidden,device),
            fact_output_decider: FactOutputDecider::new(self.denoiser.hidden,self.denoiser.labels,device),
            duplicate_fact_detector: DuplicateFactDetector::new(self.denoiser.hidden,self.denoiser.labels,device),
            same_entity_linker: SameEntityLinkerConfig::new().with_source_hidden(self.denoiser.hidden).init(device),
            refinement_decider: RefinementDecider::new(self.denoiser.hidden,8,device),
        })
    }
}

impl RelationExtractor {
    pub fn parameter_inventory(&self) -> ParameterInventory {
        let encoder=self.encoder.num_params();
        let pairs=self.pairs.num_params();
        let baseline=self.baseline.num_params();
        let denoiser=self.denoiser.num_params();
        let energy=self.energy.num_params();
        let boundary_pair_scorer=self.boundary_pair_scorer.num_params();
        let fact_output_decider=self.fact_output_decider.num_params();
        let duplicate_fact_detector=self.duplicate_fact_detector.num_params();
        let same_entity_linker=self.same_entity_linker.num_params();
        let refinement_decider=self.refinement_decider.num_params();
        let learned_output_total=boundary_pair_scorer+fact_output_decider+duplicate_fact_detector+same_entity_linker+refinement_decider;
        ParameterInventory {encoder,pairs,baseline,denoiser,retained_context_markers:self.denoiser.retained_markers.num_params(),
            joint_circuit:self.denoiser.joint_circuit.num_params(),
            energy,boundary_pair_scorer,fact_output_decider,duplicate_fact_detector,same_entity_linker,
            refinement_decider,learned_output_total,total:encoder+pairs+baseline+denoiser+energy+learned_output_total}
    }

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
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_inventory_is_in_denoiser_and_total_exactly_once() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            crate::config::OntologyConfig::synthetic());
        config.encoder.backbone.lngram.routes=4;
        config.encoder.backbone.lngram.bits_per_route=4;
        config.encoder.backbone.lngram.memory_dim=8;
        config.encoder.backbone.swiglu.d_ff=64;
        let model=config.init(&Device::ndarray()).unwrap();
        let inventory=model.parameter_inventory();
        let k=config.denoiser.circuit_states;
        assert_eq!(inventory.joint_circuit,k*(config.denoiser.labels+9*config.denoiser.hidden+4*k+10));
        assert_eq!(inventory.denoiser,model.denoiser.num_params());
        assert_eq!(inventory.total,model.num_params());
        assert_eq!(inventory.total,inventory.encoder+inventory.pairs+inventory.baseline+inventory.denoiser
            +inventory.energy+inventory.learned_output_total);
        assert_eq!(inventory.refinement_decider,512*(config.denoiser.hidden+118+512)
            +512+2*512+512*512+512+2*512+512*8+512*20+20);
    }
}
