//! The current extractor: unchanged source encoder and one whole-triplet denoiser.
use burn::module::{Param,ParamId};
use burn::nn::Linear;
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use dre_core::BatchLayout;
use dre_encoder::{Encoder,EncoderOutput,StageOperator};
use dre_relations::{DuplicateFactDetector,SameEntityLinker,SameEntityLinkerConfig};
use dre_relations::triplet_head::TripletDenoiser;
use dre_relations::span_prior::{SpanPrior,SpanPriorOutput};
use serde::Serialize;
use crate::config::{ConfigError,RelationExtractorConfig};

#[derive(Module,Debug)]
pub struct RelationExtractor {
    pub encoder:Encoder,
    pub relation_definition_projection:Linear,
    pub denoiser:TripletDenoiser,
    pub mention_head:SpanPrior,
    pub duplicate_fact_detector:DuplicateFactDetector,
    pub same_entity_linker:SameEntityLinker,
}
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder:usize,pub relation_definition_projection:usize,pub denoiser:usize,pub joint_circuit:usize,
    pub span_prior:usize,
    pub duplicate_fact_detector:usize,pub same_entity_linker:usize,pub total:usize,
}
impl RelationExtractorConfig {
    pub fn init(&self,device:&Device)->Result<RelationExtractor,ConfigError> {
        self.validate()?;
        Ok(RelationExtractor {
            encoder:self.encoder.init(device).map_err(|e|ConfigError::Encoder(e.to_string()))?,
            relation_definition_projection:Linear {
                weight:Param::from_tensor(Tensor::eye(self.denoiser.hidden,device)),bias:None,
            },
            denoiser:self.denoiser.init(device),
            mention_head:self.span_prior.init(device),
            duplicate_fact_detector:DuplicateFactDetector::new(self.denoiser.hidden,device),
            same_entity_linker:SameEntityLinkerConfig::new().with_source_hidden(self.denoiser.hidden).init(device),
        })
    }
}
impl RelationExtractor {
    pub fn parameter_inventory(&self)->ParameterInventory {
        let encoder=self.encoder.num_params();let denoiser=self.denoiser.num_params();
        let duplicate_fact_detector=self.duplicate_fact_detector.num_params();let same_entity_linker=self.same_entity_linker.num_params();
        let span_prior=self.mention_head.num_params();
        let relation_definition_projection=self.relation_definition_projection.num_params();
        ParameterInventory {encoder,relation_definition_projection,denoiser,span_prior,joint_circuit:self.denoiser.joint_circuit.num_params(),duplicate_fact_detector,same_entity_linker,
            total:encoder+relation_definition_projection+denoiser+span_prior+duplicate_fact_detector+same_entity_linker}
    }
    pub fn lngram_table_ids(&self)->Vec<ParamId> {
        self.encoder.backbone.stages.iter().filter_map(|stage|match &stage.operator{StageOperator::Lngram(lngram)=>Some(lngram),_=>None})
            .flat_map(|lngram|lngram.tables.iter().map(|table|table.weight.id)).collect()
    }
    pub fn encode(&self,input_ids:&Tensor<2,Int>,layout:&BatchLayout)->EncoderOutput {self.encoder.forward(input_ids,layout)}
    /// Encode the current ordered inventory once, using the source encoder's weights.
    /// IDs and native namespaces never enter the text; each definition is an isolated document.
    /// Every relation consumer receives definition vectors projected after RMS normalization.
    /// With `freeze_encoder=true`, training freezes the projection together with the definition encoder.
    pub fn encode_relations(&self,tokenizer:&dre_text::SentencePieceTokenizer,
        definitions:&[crate::ontology::RelationDefinition],device:&Device)->Result<Tensor<2>,String> {
        if definitions.is_empty(){return Err("relation definitions must not be empty".into());}
        let pad=tokenizer.special_id("<pad>").ok_or("tokenizer has no <pad>")?;
        let sequences=definitions.iter().map(|definition|{
            if definition.name.trim().is_empty()||definition.description.trim().is_empty(){
                return Err(format!("relation {} needs a nonempty name and description",definition.id));
            }
            let text=format!("{}\n{}",definition.name,definition.description);
            let source=crate::text::TokenizedSource::new(tokenizer,dre_text::SourceText::new(&text))
                .map_err(|error|error.to_string())?;
            if source.is_empty()||source.len()>self.encoder.max_tokens {
                return Err(format!("relation {} has {} tokens; expected 1..={}",
                    definition.id,source.len(),self.encoder.max_tokens));
            }
            Ok(source.ids().to_vec())
        }).collect::<Result<Vec<_>,String>>()?;
        let inventory=sequences.len();
        let longest=sequences.iter().map(Vec::len).max().expect("nonempty definitions");
        let row_limit=self.encoder.max_tokens.min(512).max(longest);
        let mut lengths:Vec<Vec<usize>>=vec![Vec::new()];
        let mut placements=Vec::with_capacity(inventory);
        let mut used=0;
        for sequence in &sequences{
            if used+sequence.len()>row_limit{lengths.push(Vec::new());used=0;}
            placements.push((lengths.len()-1,used));
            lengths.last_mut().expect("current row").push(sequence.len());
            used+=sequence.len();
        }
        let tokens=lengths.iter().map(|row|row.iter().sum::<usize>()).max().expect("nonempty rows");
        let rows=lengths.len();
        let mut ids=vec![pad as i32;rows*tokens];
        let mut owners=vec![0i32;rows*tokens];
        for (index,(sequence,&(row,start))) in sequences.iter().zip(&placements).enumerate(){
            let owner=i32::try_from(index).map_err(|_|"relation inventory exceeds tensor index range")?;
            for (column,&id) in sequence.iter().enumerate(){
                ids[row*tokens+start+column]=id as i32;owners[row*tokens+start+column]=owner;
            }
        }
        let layout=BatchLayout::new(dre_core::DocumentLayout::packed(lengths,tokens),device);
        let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[rows,tokens]),device);
        let encoded=self.encode(&input,&layout);
        let hidden=encoded.h_final.dims()[2];
        let owners=Tensor::<1,Int>::from_data(TensorData::new(owners,[rows*tokens]),device);
        let sums=Tensor::<2>::zeros([inventory,hidden],device).select_assign(0,owners,
            (encoded.h_final*layout.valid).reshape([rows*tokens,hidden]),IndexingUpdateOp::Add);
        let counts=Tensor::<2>::from_data(TensorData::new(sequences.iter().map(|s|s.len() as f32).collect::<Vec<_>>(),[inventory,1]),device);
        let pooled=sums/counts;
        // Match the retired learned label rows' Normal(0,0.02) scale before the
        // shared learned projection. Both operations stay attached to the encoder.
        let rms=pooled.clone().square().mean_dim(1).clamp_min(1e-12).sqrt();
        Ok(self.relation_definition_projection.forward(pooled/rms*0.02))
    }
    pub fn prepare_source_prior(&self,h_final:Tensor<3>,layout:&BatchLayout)->SpanPriorOutput {
        self.mention_head.forward(h_final,layout)
    }
    /// Four already-weighted endpoint channels, ordered SS, SE, OS, OE.
    pub fn source_token_priors(&self,output:&SpanPriorOutput,layout:&BatchLayout)->[Tensor<2>;4] {
        let priors=output.token_priors(layout);let strengths=self.mention_head.endpoint_prior_strengths();
        std::array::from_fn(|field|priors[field%2].clone()*strengths[field].clone().reshape([1,1]))
    }
}
