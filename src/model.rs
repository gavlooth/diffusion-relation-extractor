//! The current 640-wide source encoder and one 512-wide whole-triplet denoiser.
use burn::module::{Param,ParamId};
use burn::nn::{Initializer,Linear,LinearConfig,RmsNorm,RmsNormConfig};
use burn::prelude::*;
use burn::tensor::{DType, activation::softmax};
use dre_core::{BatchLayout, Precision};
use dre_encoder::{Encoder,EncoderOutput,StageOperator};
use dre_relations::{SameEntityLinker,SameEntityLinkerConfig};
use dre_relations::triplet_head::TripletDenoiser;
use dre_relations::span_prior::{SpanPrior,SpanPriorOutput};
use serde::Serialize;
use crate::config::{ConfigError,RelationExtractorConfig};

/// Initial definition RMS before the retained projection, matching the v18 input scale.
pub(crate) const RELATION_DEFINITION_GAIN_INITIAL:f32=0.02;
// H159 uses four independently scored, disjoint slices of the definition values.
pub(crate) const RELATION_DEFINITION_HEADS: usize = 4;

#[derive(Module, Debug)]
pub struct EncoderBankProjection {
    early: Linear,
    final_bank: Linear,
    relay_norm: RmsNorm,
    mixed: bool,
}

impl EncoderBankProjection {
    fn new(encoder_width: usize, hidden: usize, precision: Precision, device: &Device) -> Self {
        assert!(encoder_width >= hidden && hidden > 0);
        let map = || Linear {
            weight: Param::uninitialized(ParamId::new(), move |device, require_grad| {
                // Start with the residual lift folded into a trainable full-width matrix.
                let leading = Tensor::<2>::eye(hidden, device);
                let added = encoder_width - hidden;
                let weight = if added == 0 {
                    leading
                } else {
                    let limit = 1.0 / (added as f64).sqrt();
                    let tail = Tensor::random([added, hidden], burn::tensor::Distribution::Uniform(-limit, limit), device);
                    Tensor::cat(vec![leading, tail], 0)
                };
                weight.set_require_grad(require_grad)
            }, device.clone(), true, [encoder_width, hidden].into()),
            bias: None,
        };
        Self {
            early: map(),
            final_bank: map(),
            relay_norm: RmsNormConfig::new(4 * encoder_width).init(device),
            mixed: precision == Precision::Bf16Mixed,
        }
    }

    fn project(&self, bank: Tensor<3>, map: &Linear) -> Tensor<3> {
        dre_core::project(map, bank, self.mixed)
    }

    fn forward(&self, raw: EncoderOutput) -> EncoderOutput {
        let shape = raw.relays_final.dims();
        let [documents, relays, streams, width] = shape;
        let flat = raw.relays_final.cast(DType::F32).reshape([documents, relays, streams * width]);
        EncoderOutput {
            h_early: self.project(raw.h_early, &self.early),
            h_final: self.project(raw.h_final, &self.final_bank),
            relays_final: self.relay_norm.forward(flat).reshape(shape),
        }
    }
}

#[derive(Module,Debug)]
pub struct RelationExtractor {
    pub encoder:Encoder,
    /// Independent full-width maps from the encoder into each head bank.
    pub encoder_bank_projection:EncoderBankProjection,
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
            encoder_bank_projection:EncoderBankProjection::new(self.encoder.embedding.d_model, self.denoiser.hidden, self.encoder.precision, device),
            relation_definition_pool:LinearConfig::new(self.denoiser.hidden,RELATION_DEFINITION_HEADS).with_bias(false).init(device),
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
    /// Project source banks and normalize each relay over its concatenated streams.
    pub fn encode(&self,input_ids:&Tensor<2,Int>,layout:&BatchLayout)->EncoderOutput {
        self.encoder_bank_projection.forward(self.encoder.forward(input_ids,layout))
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
        let mut gather_indices=vec![0i32;inventory*longest];
        let mut gather_invalid=vec![true;inventory*longest];
        for (index,(sequence,&(row,start))) in sequences.iter().zip(&placements).enumerate(){
            for (column,&id) in sequence.iter().enumerate(){
                let flat=row*tokens+start+column;
                ids[flat]=id as i32;
                gather_indices[index*longest+column]=i32::try_from(flat).map_err(|_|"relation token index overflow")?;
                gather_invalid[index*longest+column]=false;
            }
        }
        let layout=BatchLayout::new(dre_core::DocumentLayout::packed(lengths,tokens),device);
        let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[rows,tokens]),device);
        let gather_indices=Tensor::<1,Int>::from_data(TensorData::new(gather_indices,[inventory*longest]),device);
        let gather_invalid=Tensor::<2,Bool>::from_bool(TensorData::new(gather_invalid,[inventory,longest]),device);
        Ok(PreparedRelationInventory {input,layout,gather_indices,gather_invalid,count:inventory,longest})
    }
    /// Encode the definitions through the final bank projection (`[rows,tokens,hidden]`).
    /// When the encoder and bank maps are frozen, callers can cache this detached tensor once per run.
    pub fn encode_relation_backbone(&self,inventory:&PreparedRelationInventory)->Tensor<3> {
        let layout = &inventory.layout;
        let embedded = self.encoder.embedding.forward(&inventory.input, layout);
        let streams = self.encoder.stream_init.forward(embedded, layout);
        let bank = self.encoder.backbone.forward_final(streams, layout);
        self.encoder_bank_projection.project(bank, &self.encoder_bank_projection.final_bank)
    }
    /// Learned per-definition max-shifted attention pooling, RmsNorm and projection over backbone `h_final`.
    pub fn pool_relation_definitions(&self,h_final:Tensor<3>,inventory:&PreparedRelationInventory)->Tensor<2> {
        let pooled = pool_definition_tokens(h_final, inventory, &self.relation_definition_pool);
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

fn pool_definition_tokens(
    h_final: Tensor<3>,
    inventory: &PreparedRelationInventory,
    pool: &Linear,
) -> Tensor<2> {
    let [rows, tokens, hidden] = h_final.dims();
    let count = inventory.count;
    let longest = inventory.longest;
    let heads = RELATION_DEFINITION_HEADS;
    assert_eq!(hidden % heads, 0, "definition values must split evenly across pooling heads");
    let invalid = inventory.gather_invalid.clone().reshape([count, longest, 1]);
    let values = h_final.reshape([rows * tokens, hidden]).select(0, inventory.gather_indices.clone())
        .reshape([count, longest, hidden]).mask_fill(invalid.clone().expand([count, longest, hidden]), 0.0);
    let scores = pool.forward(values.clone()).mask_fill(invalid.expand([count, longest, heads]), f32::NEG_INFINITY);
    let weights = softmax(scores, 1).reshape([count, longest, heads, 1]);
    (values.reshape([count, longest, heads, hidden / heads]) * weights)
        .sum_dim(1).reshape([count, hidden])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h159_bridge_banks_keep_the_residual_lift_and_independent_gradients_cpu() {
        let device = Device::ndarray().autodiff();
        let mut projection = EncoderBankProjection::new(6, 4, Precision::Fp32, &device);
        let old_weight = vec![0.25f32, -0.5, 1.0, 0.0, 0.5, 0.25, -1.0, 2.0];
        let copy = || Param::from_tensor(Tensor::cat(vec![
            Tensor::eye(4, &device),
            Tensor::from_data(TensorData::new(old_weight.clone(), [2, 4]), &device),
        ], 0));
        projection.early.weight = copy();
        projection.final_bank.weight = copy();
        assert_ne!(projection.early.weight.id, projection.final_bank.weight.id);
        assert!(projection.early.bias.is_none() && projection.final_bank.bias.is_none());

        let output = projection.forward(EncoderOutput {
            h_early: Tensor::from_data([[[1.0f32, 2.0, -3.0, 4.0, 0.5, -1.0]]], &device),
            h_final: Tensor::from_data([[[4.0f32, 3.0, 2.0, 1.0, -1.0, 2.0]]], &device),
            relays_final: Tensor::ones([1, 1, 4, 6], &device),
        });
        assert_eq!(output.h_early.to_data().to_vec::<f32>().unwrap(), vec![0.625, 1.5, -1.5, 2.0]);
        assert_eq!(output.h_final.to_data().to_vec::<f32>().unwrap(), vec![4.75, 4.0, -1.0, 5.0]);
        assert_eq!(output.relays_final.dims(), [1, 1, 4, 6]);
        let gradients = (output.h_early.sum() + output.h_final.sum() * 3.0).backward();
        let early = projection.early.weight.grad(&gradients).unwrap().into_data().to_vec::<f32>().unwrap();
        let final_bank = projection.final_bank.weight.grad(&gradients).unwrap().into_data().to_vec::<f32>().unwrap();
        assert_eq!(early, [1.0, 2.0, -3.0, 4.0, 0.5, -1.0].into_iter().flat_map(|x| [x; 4]).collect::<Vec<_>>());
        assert_eq!(final_bank, [12.0, 9.0, 6.0, 3.0, -3.0, 6.0].into_iter().flat_map(|x| [x; 4]).collect::<Vec<_>>());

        let frozen = projection.set_require_grad(false);
        assert!(!frozen.early.weight.val().is_require_grad());
        assert!(!frozen.final_bank.weight.val().is_require_grad());
    }

    #[test]
    fn wave5c_full_bank_projects_and_trains_leading_channels_mixed_cpu() {
        let device = Device::cpu().autodiff();
        let mut projection = EncoderBankProjection::new(640, 512, Precision::Bf16Mixed, &device);
        let leading = projection.early.weight.val().slice_dim(0, 0..512);
        assert_eq!((leading - Tensor::eye(512, &device)).abs().max().into_scalar::<f32>(), 0.0);
        let mut weight = vec![0.0f32; 640 * 512];
        weight[1] = 2.0;
        weight[639 * 512 + 1] = -0.5;
        projection.early.weight = Param::from_tensor(Tensor::from_data(TensorData::new(weight, [640, 512]), &device));
        let input = Tensor::<3>::ones([1, 1, 640], &device).require_grad();
        let output = projection.project(input.clone(), &projection.early);
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(output.clone().slice_dim(2, 1..2).into_scalar::<f32>(), 1.5);
        let gradient = output.sum().backward();
        let dx = input.grad(&gradient).unwrap().to_data().to_vec::<f32>().unwrap();
        assert_eq!(dx[0], 2.0);
        assert_eq!(dx[639], -0.5);
        let dw = projection.early.weight.grad(&gradient).unwrap();
        assert_eq!(dw.dims(), [640, 512]);
        assert_eq!(dw.min().into_scalar::<f32>(), 1.0);
    }

    #[test]
    fn wave4c_normalizes_each_relay_across_all_streams_cpu() {
        let device = Device::ndarray();
        let projection = EncoderBankProjection::new(2, 1, Precision::Fp32, &device);
        let raw = Tensor::<4>::from_data(TensorData::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 1, 4, 2]), &device);
        let bank = Tensor::zeros([1, 1, 2], &device);
        let out = projection.forward(EncoderOutput { h_early: bank.clone(), h_final: bank, relays_final: raw });
        let values = out.relays_final.into_data().to_vec::<f32>().unwrap();
        let rms = (204.0f32 / 8.0 + projection.relay_norm.epsilon as f32).sqrt();
        for (i, &v) in values[..8].iter().enumerate() {
            assert!((v - (i + 1) as f32 / rms).abs() < 1e-5);
        }
        assert_eq!(&values[8..], &[0.0; 8]);
    }

    fn test_definition_inventory(device: &Device) -> PreparedRelationInventory {
        PreparedRelationInventory {
            input: Tensor::<2, Int>::zeros([1, 6], device),
            layout: BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![2, 3]], 6), device),
            gather_indices: Tensor::<1, Int>::from_data([0i32, 1, 0, 2, 3, 4], device),
            gather_invalid: Tensor::<2, Bool>::from_bool(
                TensorData::new(vec![false, false, true, false, false, false], [2, 3]),
                device,
            ),
            count: 2,
            longest: 3,
        }
    }

    #[test]
    fn h159_bridge_definition_heads_keep_warm_pooling_and_learn_separately_cpu() {
        let device = Device::ndarray().autodiff();
        let inventory = test_definition_inventory(&device);
        let values = (0..40).map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.125)
            .chain([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN].repeat(2))
            .collect::<Vec<_>>();
        let input = || Tensor::<3>::from_data(TensorData::new(values.clone(), [1, 6, 8]), &device).require_grad();
        let old = [0.25f32, -0.25, 0.5, -0.125, 0.0, 0.125, -0.375, 0.25];
        let warm = old.into_iter().flat_map(|score| [score; 4]).collect::<Vec<_>>();
        let distinct = (0..32).map(|index| if index / 4 == (index % 4) * 2 { 1.0f32 } else { 0.0 })
            .collect::<Vec<_>>();
        let make_pool = |weight: &[f32]| Linear {
            weight: Param::from_tensor(Tensor::from_data(TensorData::new(weight.to_vec(), [8, 4]), &device)),
            bias: None,
        };
        let expected = |score: &dyn Fn(usize, usize) -> f64| {
            let mut output = Vec::new();
            for tokens in [0..2, 2..5] {
                for channel in 0..8 {
                    let head = channel / 2;
                    let weights = tokens.clone().map(|token| score(token, head).exp()).collect::<Vec<_>>();
                    let total: f64 = weights.iter().sum();
                    let sum: f64 = tokens.clone().zip(weights)
                        .map(|(token, weight)| f64::from(values[token * 8 + channel]) * weight)
                        .sum();
                    output.push(sum / total);
                }
            }
            output
        };
        let assert_close = |pooled: &Tensor<2>, reference: &[f64]| {
            let actual = pooled.to_data().to_vec::<f32>().unwrap();
            assert_eq!(actual.len(), reference.len());
            for (value, &reference) in actual.iter().zip(reference) {
                assert!((f64::from(*value) - reference).abs() < 1e-6);
            }
        };
        let warm_reference = expected(&|token, _| (0..8).map(|axis| {
            f64::from(values[token * 8 + axis]) * f64::from(old[axis])
        }).sum());
        let warm_output = pool_definition_tokens(input(), &inventory, &make_pool(&warm));
        assert_close(&warm_output, &warm_reference);

        let live_input = input();
        let pool = make_pool(&distinct);
        let output = pool_definition_tokens(live_input.clone(), &inventory, &pool);
        let distinct_reference = expected(&|token, head| f64::from(values[token * 8 + head * 2]));
        assert_close(&output, &distinct_reference);
        assert!(warm_reference.iter().zip(&distinct_reference).any(|(a, b)| (a - b).abs() > 0.01));

        let gradients = output.sum().backward();
        let input_gradient = live_input.grad(&gradients).unwrap().into_data().to_vec::<f32>().unwrap();
        assert!(input_gradient[..40].iter().all(|value| value.is_finite()));
        assert_eq!(&input_gradient[40..], &[0.0; 8]);
        let score_gradient = pool.weight.grad(&gradients).unwrap().into_data().to_vec::<f32>().unwrap();
        for head in 0..4 {
            let column = (0..8).map(|axis| score_gradient[axis * 4 + head]).collect::<Vec<_>>();
            assert!(column.iter().all(|value| value.is_finite()));
            assert!(column.iter().any(|&value| value != 0.0));
        }
    }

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
    fn wave4c_bias_free_definition_pool_trains_under_frozen_backbone_cpu() {
        let config=RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(),"0".repeat(64),32),
            crate::OntologyConfig::synthetic(),
        );
        let device=Device::ndarray().autodiff();
        device.seed(41);
        let model=config.init(&device).unwrap();
        let hidden=config.denoiser.hidden;
        let inventory=test_definition_inventory(&device);
        let h=Tensor::<3>::random([1,6,hidden],burn::tensor::Distribution::Normal(0.0,1.0),&device).detach();
        let base=model.pool_relation_definitions(h,&inventory);
        assert!(model.relation_definition_pool.bias.is_none());
        // Frozen backbone h (detached) must still train pool, norm, and projection cleanly.
        let grads=base.sum().backward();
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
