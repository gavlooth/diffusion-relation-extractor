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
use dre_relations::remask::RemaskDecider;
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
    pub remask_decider: RemaskDecider,
}

/// Native module shape counts; no forward computation or parameter data is read.
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder: usize,
    pub pairs: usize,
    pub baseline: usize,
    pub denoiser: usize,
    pub energy: usize,
    pub boundary_pair_scorer: usize,
    pub fact_output_decider: usize,
    pub duplicate_fact_detector: usize,
    pub same_entity_linker: usize,
    pub remask_decider: usize,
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
            remask_decider: RemaskDecider::new(self.denoiser.hidden,8,device),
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
        let remask_decider=self.remask_decider.num_params();
        let learned_output_total=boundary_pair_scorer+fact_output_decider+duplicate_fact_detector+same_entity_linker+remask_decider;
        ParameterInventory {encoder,pairs,baseline,denoiser,energy,boundary_pair_scorer,fact_output_decider,
            duplicate_fact_detector,same_entity_linker,remask_decider,learned_output_total,total:encoder+pairs+baseline+denoiser+energy+learned_output_total}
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
    use crate::config::{OntologyConfig,TextConfig};
    use dre_relations::fact_output::{FACT_SCALAR_FEATURES,fact_output_feature_width};
    use dre_relations::duplicate_fact::duplicate_fact_feature_width;
    use dre_relations::learned_output::LEARNED_OUTPUT_WIDTH;

    fn mlp_count(input:usize)->usize {
        let width=512;
        input*width+width+2*width+width*width+width+2*width
    }
    fn binary_count(input:usize)->usize {mlp_count(input)+512+1}

    #[test]
    fn exp004_all_output_heads_have_the_fixed_architecture_parameter_inventory() {
        let device=Device::ndarray();
        assert_eq!(LEARNED_OUTPUT_WIDTH,512);
        assert_eq!(FACT_SCALAR_FEATURES,27);
        for (hidden,relations) in [(2,3),(512,942)] {
            let boundary=BoundaryPairScorer::new(hidden,&device);
            let fact=FactOutputDecider::new(hidden,relations,&device);
            let duplicate=DuplicateFactDetector::new(hidden,relations,&device);
            let link_config=SameEntityLinkerConfig::new().with_source_hidden(hidden);
            let linker=link_config.init(&device);
            let remask=RemaskDecider::new(hidden,8,&device);
            let width=512;
            let attention=4*(width*width+width);
            assert_eq!(fact_output_feature_width(hidden,relations),hidden+2*relations+27);
            assert_eq!(boundary.num_params(),mlp_count(4*hidden+32+5)+65*32+attention+2*width+width+1);
            assert_eq!(fact.num_params(),binary_count(fact_output_feature_width(hidden,relations)));
            assert_eq!(duplicate.num_params(),binary_count(duplicate_fact_feature_width(hidden,relations)));
            assert_eq!(linker.num_params(),binary_count(link_config.input_width()));
            assert_eq!(remask.num_params(),mlp_count(hidden+602)+8*512+512*7+7);
            assert_eq!(remask.num_params(),512*hidden+581_127);
        }
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("count-only.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
        let model=config.init(&device).unwrap();
        let inventory=model.parameter_inventory();
        assert_eq!(inventory.total,model.num_params());
        assert_eq!(inventory.learned_output_total,inventory.boundary_pair_scorer+inventory.fact_output_decider+
            inventory.duplicate_fact_detector+inventory.same_entity_linker+inventory.remask_decider);
        assert!(inventory.learned_output_total>0);
    }
}
