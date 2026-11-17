//! The current 640-wide source encoder and one 512-wide whole-triplet denoiser.
use burn::module::{Param,ParamId};
use burn::nn::{Linear,LinearConfig};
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
    /// Shared residual map from the added encoder channels into the unchanged head banks.
    pub encoder_bank_projection:Linear,
    pub relation_definition_projection:Linear,
    pub denoiser:TripletDenoiser,
    pub mention_head:SpanPrior,
    pub duplicate_fact_detector:DuplicateFactDetector,
    pub same_entity_linker:SameEntityLinker,
}

/// Immutable tokenization, packing and pooling selectors shared by an update's
/// relation-encoder calls. No learned value or neural graph is cached here.
pub struct PreparedRelationInventory {
    input:Tensor<2,Int>,
    layout:BatchLayout,
    owners:Tensor<1,Int>,
    counts:Tensor<2>,
}
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder:usize,pub encoder_bank_projection:usize,pub relation_definition_projection:usize,pub denoiser:usize,pub joint_circuit:usize,
    pub span_prior:usize,
    pub duplicate_fact_detector:usize,pub same_entity_linker:usize,pub total:usize,
}
impl RelationExtractorConfig {
    pub fn init(&self,device:&Device)->Result<RelationExtractor,ConfigError> {
        self.validate()?;
        Ok(RelationExtractor {
            encoder:self.encoder.init(device).map_err(|e|ConfigError::Encoder(e.to_string()))?,
            encoder_bank_projection:LinearConfig::new(self.encoder.embedding.d_model-self.denoiser.hidden,self.denoiser.hidden)
                .with_bias(false).init(device),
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
        let encoder_bank_projection=self.encoder_bank_projection.num_params();
        ParameterInventory {encoder,encoder_bank_projection,relation_definition_projection,denoiser,span_prior,joint_circuit:self.denoiser.joint_circuit.num_params(),duplicate_fact_detector,same_entity_linker,
            total:encoder+encoder_bank_projection+relation_definition_projection+denoiser+span_prior+duplicate_fact_detector+same_entity_linker}
    }
    pub fn lngram_table_ids(&self)->Vec<ParamId> {
        self.encoder.backbone.stages.iter().filter_map(|stage|match &stage.operator{StageOperator::Lngram(lngram)=>Some(lngram),_=>None})
            .flat_map(|lngram|lngram.tables.iter().map(|table|table.weight.id)).collect()
    }
    /// Map both raw encoder banks before source consumers or definition pooling; relays stay raw.
    pub fn encode(&self,input_ids:&Tensor<2,Int>,layout:&BatchLayout)->EncoderOutput {
        let raw=self.encoder.forward(input_ids,layout);
        let [added,hidden]=self.encoder_bank_projection.weight.dims();
        let map=|bank:Tensor<3>|{
            assert_eq!(bank.dims()[2],hidden+added,"encoder bank width must match the residual head map");
            bank.clone().narrow(2,0,hidden)+self.encoder_bank_projection.forward(bank.narrow(2,hidden,added))
        };
        EncoderOutput {h_early:map(raw.h_early),h_final:map(raw.h_final),relays_final:raw.relays_final}
    }
    /// Prepare the ordered definition inventory independently of encoder values
    /// and RNG. Training shares this metadata, not neural passes or their VJPs.
    pub fn prepare_relation_inventory(&self,tokenizer:&dre_text::SentencePieceTokenizer,
        definitions:&[crate::ontology::RelationDefinition],device:&Device)->Result<PreparedRelationInventory,String> {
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
        let owners=Tensor::<1,Int>::from_data(TensorData::new(owners,[rows*tokens]),device);
        let counts=Tensor::<2>::from_data(TensorData::new(sequences.iter().map(|s|s.len() as f32).collect::<Vec<_>>(),[inventory,1]),device);
        Ok(PreparedRelationInventory {input,layout,owners,counts})
    }
    /// Run the unchanged neural pass for this physical microbatch, retaining its
    /// original encoder RNG position and gradient-accumulation order.
    pub fn encode_prepared_relations(&self,inventory:&PreparedRelationInventory)->Tensor<2> {
        let encoded=self.encode(&inventory.input,&inventory.layout);
        let [rows,tokens,hidden]=encoded.h_final.dims();
        let count=inventory.counts.dims()[0];
        let sums=Tensor::<2>::zeros([count,hidden],&inventory.input.device()).select_assign(0,inventory.owners.clone(),
            (encoded.h_final*inventory.layout.valid.clone()).reshape([rows*tokens,hidden]),IndexingUpdateOp::Add);
        let pooled=sums/inventory.counts.clone();
        let rms=pooled.clone().square().mean_dim(1).clamp_min(1e-12).sqrt();
        self.relation_definition_projection.forward(pooled/rms*0.02)
    }
    /// Single-call consumers use the same prepared-inventory implementation.
    pub fn encode_relations(&self,tokenizer:&dre_text::SentencePieceTokenizer,
        definitions:&[crate::ontology::RelationDefinition],device:&Device)->Result<Tensor<2>,String> {
        let inventory=self.prepare_relation_inventory(tokenizer,definitions,device)?;
        Ok(self.encode_prepared_relations(&inventory))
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
