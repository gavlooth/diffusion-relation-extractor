//! The current extractor: unchanged source encoder and one whole-triplet denoiser.
use burn::module::ParamId;
use burn::prelude::*;
use dre_core::BatchLayout;
use dre_encoder::{Encoder,EncoderOutput,StageOperator};
use dre_relations::{DuplicateFactDetector,SameEntityLinker,SameEntityLinkerConfig};
use dre_relations::triplet_head::TripletDenoiser;
use serde::Serialize;
use crate::config::{ConfigError,RelationExtractorConfig};

#[derive(Module,Debug)]
pub struct RelationExtractor {
    pub encoder:Encoder,
    pub denoiser:TripletDenoiser,
    pub duplicate_fact_detector:DuplicateFactDetector,
    pub same_entity_linker:SameEntityLinker,
}
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder:usize,pub denoiser:usize,pub joint_circuit:usize,
    pub duplicate_fact_detector:usize,pub same_entity_linker:usize,pub total:usize,
}
impl RelationExtractorConfig {
    pub fn init(&self,device:&Device)->Result<RelationExtractor,ConfigError> {
        self.validate()?;
        Ok(RelationExtractor {
            encoder:self.encoder.init(device).map_err(|e|ConfigError::Encoder(e.to_string()))?,
            denoiser:self.denoiser.init(device),
            duplicate_fact_detector:DuplicateFactDetector::new(self.denoiser.hidden,self.denoiser.labels,device),
            same_entity_linker:SameEntityLinkerConfig::new().with_source_hidden(self.denoiser.hidden).init(device),
        })
    }
}
impl RelationExtractor {
    pub fn parameter_inventory(&self)->ParameterInventory {
        let encoder=self.encoder.num_params();let denoiser=self.denoiser.num_params();
        let duplicate_fact_detector=self.duplicate_fact_detector.num_params();let same_entity_linker=self.same_entity_linker.num_params();
        ParameterInventory {encoder,denoiser,joint_circuit:self.denoiser.joint_circuit.num_params(),duplicate_fact_detector,same_entity_linker,
            total:encoder+denoiser+duplicate_fact_detector+same_entity_linker}
    }
    pub fn lngram_table_ids(&self)->Vec<ParamId> {
        self.encoder.backbone.stages.iter().filter_map(|stage|match &stage.operator{StageOperator::Lngram(lngram)=>Some(lngram),_=>None})
            .flat_map(|lngram|lngram.tables.iter().map(|table|table.weight.id)).collect()
    }
    pub fn encode(&self,input_ids:&Tensor<2,Int>,layout:&BatchLayout)->EncoderOutput {self.encoder.forward(input_ids,layout)}
}
