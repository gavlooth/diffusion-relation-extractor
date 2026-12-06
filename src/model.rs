//! The current 640-wide source encoder and one 512-wide whole-triplet denoiser.
use burn::module::{Param,ParamId};
use burn::nn::{Initializer,Linear,LinearConfig,RmsNorm,RmsNormConfig};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use dre_core::BatchLayout;
use dre_encoder::{Encoder,EncoderOutput,StageOperator};
use dre_relations::{SameEntityLinker,SameEntityLinkerConfig};
use dre_relations::triplet_head::TripletDenoiser;
use dre_relations::span_prior::{SpanPrior,SpanPriorOutput};
use serde::Serialize;
use crate::config::{ConfigError,RelationExtractorConfig};

/// Initial definition RMS before the retained projection, matching the v18 input scale.
pub(crate) const RELATION_DEFINITION_GAIN_INITIAL:f32=0.02;

#[derive(Module,Debug)]
pub struct RelationExtractor {
    pub encoder:Encoder,
    /// Shared residual map from the added encoder channels into the unchanged head banks.
    pub encoder_bank_projection:Linear,
    /// Learned token attention pooling + affine RmsNorm for relation definitions (replaces flat mean + *0.02).
    pub relation_definition_pool:Linear,
    pub relation_definition_norm:RmsNorm,
    pub relation_definition_projection:Linear,
    pub denoiser:TripletDenoiser,
    pub mention_head:SpanPrior,
    pub same_entity_linker:SameEntityLinker,
}

/// Immutable tokenization, packing and pooling selectors of the relation definitions. No learned
/// value or neural graph is cached here.
pub struct PreparedRelationInventory {
    input:Tensor<2,Int>,
    layout:BatchLayout,
    owners:Tensor<1,Int>,
    /// Per-definition flat token gather indices `[count * longest]` and invalid mask `[count, longest]`
    /// for numerically stable per-definition max-shifted softmax without clamping.
    gather_indices:Tensor<1,Int>,
    gather_invalid:Tensor<2,Bool>,
    count:usize,
    longest:usize,
}
#[derive(Debug,Serialize)]
pub struct ParameterInventory {
    pub encoder:usize,pub encoder_bank_projection:usize,pub relation_definition_projection:usize,pub denoiser:usize,pub chain_circuit:usize,
    pub span_prior:usize,
    pub same_entity_linker:usize,pub total:usize,
}
impl RelationExtractorConfig {
    pub fn init(&self,device:&Device)->Result<RelationExtractor,ConfigError> {
        self.validate()?;
        let definition_norm=RmsNormConfig::new(self.denoiser.hidden);
        Ok(RelationExtractor {
            encoder:self.encoder.init(device).map_err(|e|ConfigError::Encoder(e.to_string()))?,
            encoder_bank_projection:LinearConfig::new(self.encoder.embedding.d_model-self.denoiser.hidden,self.denoiser.hidden)
                .with_bias(false).init(device),
            relation_definition_pool:LinearConfig::new(self.denoiser.hidden,1).init(device),
            relation_definition_norm:RmsNorm {
                gamma:Initializer::Constant{value:f64::from(RELATION_DEFINITION_GAIN_INITIAL)}
                    .init([definition_norm.d_model],device),
                epsilon:definition_norm.epsilon,
            },
            relation_definition_projection:Linear {
                weight:Param::from_tensor(Tensor::eye(self.denoiser.hidden,device)),bias:None,
            },
            denoiser:self.denoiser.init_with_relay_width(self.encoder.embedding.d_model,device),
            mention_head:self.span_prior.init(device),
            same_entity_linker:SameEntityLinkerConfig::new().with_source_hidden(self.denoiser.hidden).init(device),
        })
    }
}
impl RelationExtractor {
    pub fn parameter_inventory(&self)->ParameterInventory {
        let encoder=self.encoder.num_params();let denoiser=self.denoiser.num_params();
        let same_entity_linker=self.same_entity_linker.num_params();
        let span_prior=self.mention_head.num_params();
        let relation_definition_projection=self.relation_definition_projection.num_params()
            +self.relation_definition_pool.num_params()+self.relation_definition_norm.num_params();
        let encoder_bank_projection=self.encoder_bank_projection.num_params();
        ParameterInventory {encoder,encoder_bank_projection,relation_definition_projection,denoiser,span_prior,
            chain_circuit:self.denoiser.chain_circuit.num_params(),same_entity_linker,
            total:encoder+encoder_bank_projection+relation_definition_projection+denoiser+span_prior+same_entity_linker}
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
    /// Prepare the ordered definition inventory independently of encoder values. The encoder
    /// contains no random operation, so one pass serves a whole update (`UpdateRelations`).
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
        let mut gather_indices=vec![0i32;inventory*longest];
        let mut gather_invalid=vec![true;inventory*longest];
        for (index,(sequence,&(row,start))) in sequences.iter().zip(&placements).enumerate(){
            let owner=i32::try_from(index).map_err(|_|"relation inventory exceeds tensor index range")?;
            for (column,&id) in sequence.iter().enumerate(){
                let flat=row*tokens+start+column;
                ids[flat]=id as i32;owners[flat]=owner;
                gather_indices[index*longest+column]=i32::try_from(flat).map_err(|_|"relation token index overflow")?;
                gather_invalid[index*longest+column]=false;
            }
        }
        let layout=BatchLayout::new(dre_core::DocumentLayout::packed(lengths,tokens),device);
        let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[rows,tokens]),device);
        let owners=Tensor::<1,Int>::from_data(TensorData::new(owners,[rows*tokens]),device);
        let gather_indices=Tensor::<1,Int>::from_data(TensorData::new(gather_indices,[inventory*longest]),device);
        let gather_invalid=Tensor::<2,Bool>::from_bool(TensorData::new(gather_invalid,[inventory,longest]),device);
        Ok(PreparedRelationInventory {input,layout,owners,gather_indices,gather_invalid,count:inventory,longest})
    }
    /// Run only the source encoder backbone on the prepared relation definitions (`h_final [rows, tokens, hidden]`).
    /// When `freeze_encoder == true`, callers can cache this detached tensor once per run.
    pub fn encode_relation_backbone(&self,inventory:&PreparedRelationInventory)->Tensor<3> {
        self.encode(&inventory.input,&inventory.layout).h_final
    }
    /// Learned per-definition max-shifted attention pooling, RmsNorm and projection over backbone `h_final`.
    pub fn pool_relation_definitions(&self,h_final:Tensor<3>,inventory:&PreparedRelationInventory)->Tensor<2> {
        let [rows,tokens,hidden]=h_final.dims();
        let count=inventory.count;
        let device=&h_final.device();
        let flat_h=h_final.reshape([rows*tokens,hidden]);
        let invalid=inventory.layout.valid.clone().reshape([rows*tokens]).lower_elem(0.5);
        let scores=self.relation_definition_pool.forward(flat_h.clone()).reshape([rows*tokens]);
        // Exact per-definition max-shifted softmax: invariant under arbitrary constant score shifts,
        // no hard clamp, and zero NaN backward on padded positions.
        let def_max=scores.clone().select(0,inventory.gather_indices.clone())
            .reshape([count,inventory.longest])
            .mask_fill(inventory.gather_invalid.clone(),f32::NEG_INFINITY)
            .max_dim(1).squeeze_dim::<1>(1);
        let shifted=(scores-def_max.select(0,inventory.owners.clone())).mask_fill(invalid.clone(),0.0);
        let weights=shifted.exp().mask_fill(invalid,0.0);
        let weight_sums=Tensor::<1>::zeros([count],device)
            .select_assign(0,inventory.owners.clone(),weights.clone(),IndexingUpdateOp::Add).clamp_min(1e-12);
        let norm_weights=(weights/weight_sums.select(0,inventory.owners.clone())).reshape([rows*tokens,1]);
        let pooled=Tensor::<2>::zeros([count,hidden],device)
            .select_assign(0,inventory.owners.clone(),flat_h*norm_weights,IndexingUpdateOp::Add);
        self.relation_definition_projection.forward(self.relation_definition_norm.forward(pooled))
    }
    /// The definitions through the encoder, learned attention-pooled per definition, RmsNormed and projected.
    pub fn encode_prepared_relations(&self,inventory:&PreparedRelationInventory)->Tensor<2> {
        let h_final=self.encode_relation_backbone(inventory);
        self.pool_relation_definitions(h_final,inventory)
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
    /// Banded width-W interval scores `[B, T, max_width]` preserving exact `(start, end)` pairing.
    pub fn source_span_band(&self,output:&SpanPriorOutput,layout:&BatchLayout)->Tensor<3> {
        output.banded_scores(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relation_definitions_start_at_the_retained_projection_scale_cpu() {
        let config=RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            crate::OntologyConfig::synthetic(),
        );
        let device=Device::cpu().autodiff();
        let model=config.init(&device).unwrap();
        let norm=&model.relation_definition_norm;
        let pooled=Tensor::<2>::ones([1,config.denoiser.hidden],&device);
        let normalized=norm.forward(pooled);
        let output=normalized.clone().mean().into_scalar::<f32>();
        assert!((output-0.02).abs()<2e-7,"initial relation definition RMS was {output}");
        let gradients=normalized.sum().backward();
        assert!(norm.gamma.val().grad(&gradients).is_some());
    }

    #[test]
    fn raw_encoder_relays_keep_all_stream_channels_and_skip_document_padding_cpu() {
        let config=RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            crate::OntologyConfig::synthetic(),
        );
        let device=Device::cpu();
        let model=config.init(&device).unwrap();
        let encoder_width=config.encoder.embedding.d_model;
        let hidden=config.denoiser.hidden;
        let layout=BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![2,1],vec![2]],3)
            .with_document_padding(4),&device);
        let bank=Tensor::zeros([2,3,hidden],&device);
        let relays=Tensor::zeros([4,16,4,encoder_width],&device);

        assert_eq!(model.denoiser.relay_readout.weight.dims(),[4*encoder_width,hidden]);
        let cache=model.denoiser.prepare(bank.clone(),bank,Some(relays),&layout);
        assert_eq!(cache.doc_offsets,vec![0,2]);
        assert_eq!(cache.relay_docs_per_row,2);
        assert_eq!(cache.projected_relays.unwrap().dims(),[3,16,hidden]);
        device.sync().unwrap();
    }

    #[test]
    fn pool_relation_definitions_is_shift_invariant_and_trains_under_frozen_backbone_cpu() {
        let config=RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            crate::OntologyConfig::synthetic(),
        );
        let device=Device::ndarray().autodiff();
        let mut model=config.init(&device).unwrap();
        let hidden=config.denoiser.hidden;
        let layout=BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![2,3]],6),&device);
        let owners=Tensor::<1,Int>::from_data(TensorData::new(vec![0i32,0,1,1,1,0],[6]),&device);
        let gather_indices=Tensor::<1,Int>::from_data(TensorData::new(vec![0i32,1,0,2,3,4],[6]),&device);
        let gather_invalid=Tensor::<2,Bool>::from_bool(TensorData::new(vec![false,false,true,false,false,false],[2,3]),&device);
        let inventory=PreparedRelationInventory {
            input:Tensor::<2,Int>::zeros([1,6],&device),
            layout,owners,gather_indices,gather_invalid,count:2,longest:3,
        };
        let h=Tensor::<3>::random([1,6,hidden],burn::tensor::Distribution::Normal(0.0,1.0),&device).detach();
        let base=model.pool_relation_definitions(h.clone(),&inventory);
        // Shift relation_definition_pool bias by +100.0: exact max-shifted softmax must be invariant.
        let shifted_bias=(model.relation_definition_pool.bias.as_ref().unwrap().val()+100.0).detach();
        model.relation_definition_pool.bias=Some(Param::from_tensor(shifted_bias));
        let shifted=model.pool_relation_definitions(h.clone(),&inventory);
        let diff=(base.clone()-shifted).abs().max().into_scalar::<f32>();
        assert!(diff<1e-5,"pool_relation_definitions must be invariant under +100 score shift, got {diff}");
        // Frozen backbone h (detached) must still train pool, norm, and projection cleanly.
        let grads=base.powf_scalar(2.0).sum().backward();
        let pool_g=model.relation_definition_pool.weight.grad(&grads).expect("pool grad");
        let norm_g=model.relation_definition_norm.gamma.grad(&grads).expect("norm grad");
        let proj_g=model.relation_definition_projection.weight.grad(&grads).expect("proj grad");
        for (name,val) in [
            ("pool",pool_g.powf_scalar(2.0).sum().into_scalar::<f32>()),
            ("norm",norm_g.powf_scalar(2.0).sum().into_scalar::<f32>()),
            ("proj",proj_g.powf_scalar(2.0).sum().into_scalar::<f32>()),
        ] {
            assert!(val.is_finite()&&val>0.0,"expected finite nonzero {name} gradient under frozen backbone, got {val}");
        }
    }
}
