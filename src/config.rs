//! Configuration of the one current whole-triplet model. Historical bundles are import-only.
use std::fmt;
use burn::prelude::*;
use dre_encoder::{EncoderConfig,FactorizedEmbeddingConfig};
use dre_relations::triplet_head::TripletDenoiserConfig;
use dre_text::{Ontology,OverlayError};
pub const SYNTHETIC_LABELS:[&str;5]=["NO_RELATION","FOUNDED","BORN_IN","WORKS_FOR","LOCATED_IN"];
pub const NO_RELATION:&str="NO_RELATION";
pub const TRIPLET_MODEL:&str="multilingual_whole_triplet_diffusion_z16_v1";
pub const LEARNED_OUTPUT_POLICY:&str="whole_triplet_ten_round_k8_m16_z16_v1";
pub const MIXER_POLICY:&str="kron_hola_bidirectional_clean_source_v1";
pub const JOINT_WEIGHTING_POLICY:&str="document_joint_raw_event_all_ten_rounds_v1";
pub const CIRCUIT_POLICY:&str="codpula_weighted_shared_document_z16_v1";
pub const PROPOSAL_RNG_POLICY:&str="document_occurrence_round_logical_slot_sample_channel_v1";
pub const PROPOSAL_SEED_POLICY:&str=PROPOSAL_RNG_POLICY;
pub const INFERENCE_PROPOSAL_SEED_POLICY:&str=PROPOSAL_RNG_POLICY;

#[derive(Config,Debug)]
pub struct TextConfig {
    pub tokenizer_model_file:String,pub tokenizer_model_sha256:String,pub vocab_size:usize,
    #[config(default = "\"sentencepiece_unigram_byte_fallback\".to_string()")]pub tokenizer:String,
    #[config(default = "\"NFC_with_raw_utf8_offset_map\".to_string()")]pub normalize:String,
    #[config(default = "format!(\"dre-text {}\",env!(\"CARGO_PKG_VERSION\"))")]pub alignment_code_version:String,
}
#[derive(Config,Debug)]
pub struct OntologyConfig {
    pub labels:Vec<String>,pub no_relation:String,
    #[config(default = "\"synthetic-v1\".to_string()")]pub version:String,
}
impl OntologyConfig {
    pub fn synthetic()->Self {Self::new(SYNTHETIC_LABELS.iter().map(|s|s.to_string()).collect(),NO_RELATION.to_string())}
    pub fn ontology(&self)->Result<Ontology,OverlayError>{Ontology::new(self.labels.clone(),Some(&self.no_relation))}
    pub fn no_relation_index(&self)->Option<usize>{self.labels.iter().position(|s|*s==self.no_relation)}
}
#[derive(Config,Debug)]
pub struct OptimizerConfig {
    #[config(default = 2e-4)]pub learning_rate:f64,
    #[config(default = 100)]pub warmup_steps:usize,
    #[config(default = 0.1)]pub final_learning_rate_fraction:f64,
    #[config(default = 0.05)]pub weight_decay:f64,
    #[config(default = 0.9)]pub beta_1:f64,
    #[config(default = 0.999)]pub beta_2:f64,
    #[config(default = 1e-8)]pub epsilon:f64,
    #[config(default = 1.0)]pub gradient_clip_norm:f64,
    #[config(default = true)]pub lngram_tables_reference_rule:bool,
}
pub const LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER:f64=5.0;
pub const LNGRAM_TABLE_WEIGHT_DECAY:f64=0.0;
impl OptimizerConfig {
    pub fn learning_rate_at(&self,step:usize,total_steps:usize)->f64 {
        let warmup=self.warmup_steps.min(total_steps);
        if step<warmup{return self.learning_rate*(step+1) as f64/warmup as f64;}
        let progress=((step-warmup) as f64/total_steps.saturating_sub(warmup).max(1) as f64).min(1.0);
        self.learning_rate*(self.final_learning_rate_fraction+(1.0-self.final_learning_rate_fraction)*0.5*(1.0+(std::f64::consts::PI*progress).cos()))
    }
}
#[derive(Config,Debug)]
pub struct SamplingConfig {
    #[config(default = 2.0)]pub language_temperature:f64,
    #[config(default = 32)]pub length_bucket:usize,
    #[config(default = "vec![256,512,1024]")]pub candidate_buckets:Vec<usize>,
    #[config(default = 16)]pub pool_batches:usize,
}
#[derive(Config,Debug)]
pub struct GuidanceConfig {
    #[config(default = "crate::guidance::builtin_constraint_specs()")]pub constraint_specs:Vec<dre_relations::factor_constraints::OntologyConstraints>,
    #[config(default = 10)]pub max_component_slots:usize,
    #[config(default = 65_536)]pub max_assignments:usize,
    #[config(default = "Some(65_536)")]pub max_total_assignments:Option<usize>,
}
#[derive(Config,Debug)]
pub struct TrainConfig {
    #[config(default = "OptimizerConfig::new()")]pub optimizer:OptimizerConfig,
    #[config(default = "SamplingConfig::new()")]pub sampling:SamplingConfig,
    #[config(default = 1.0)]pub pointer_loss_weight:f64,
    #[config(default = 0.1)]pub evidence_loss_weight:f64,
    #[config(default = 0.1)]pub span_coverage_loss_weight:f64,
    #[config(default = 0.1)]pub tuple_ranking_loss_weight:f64,
    #[config(default = 0.1)]pub alias_loss_weight:f64,
    #[config(default = 0.1)]pub duplicate_loss_weight:f64,
    #[config(default = 0.1)]pub remask_rank_weight:f64,
    #[config(default = true)]pub freeze_encoder:bool,
    #[config(default = 100)]pub uniform_remask_steps:usize,
    #[config(default = 17)]pub model_seed:u64,
    #[config(default = 1)]pub data_seed:u64,
    #[config(default = 2)]pub heldout_seed:u64,
    #[config(default = 3)]pub sampling_seed:u64,
    #[config(default = "JOINT_WEIGHTING_POLICY.to_string()")]pub joint_weighting_policy:String,
    #[config(default = "PROPOSAL_RNG_POLICY.to_string()")]pub proposal_rng_policy:String,
    #[config(default = "PROPOSAL_SEED_POLICY.to_string()")]pub proposal_seed_policy:String,
    #[config(default = "INFERENCE_PROPOSAL_SEED_POLICY.to_string()")]pub inference_proposal_seed_policy:String,
    #[config(default = 4000)]pub train_documents:usize,
    #[config(default = 96)]pub heldout_documents:usize,
    #[config(default = 512)]pub max_document_tokens:usize,
    #[config(default = 64)]pub slot_chunk:usize,
    #[config(default = true)]pub pack_documents:bool,
    #[config(default = 512)]pub packed_row_tokens:usize,
    #[config(default = "\"fp32\".to_string()")]pub precision:String,
}
#[derive(Config,Debug)]
pub struct RelationExtractorConfig {
    pub text:TextConfig,pub ontology:OntologyConfig,pub encoder:EncoderConfig,pub denoiser:TripletDenoiserConfig,pub train:TrainConfig,
    #[config(default = "dre_relations::span_prior::SpanPriorConfig::new(28)")]
    pub span_prior:dre_relations::span_prior::SpanPriorConfig,
    #[config(default = "GuidanceConfig::new()")]pub guidance:GuidanceConfig,
    #[config(default = "TRIPLET_MODEL.to_string()")]pub model:String,
    #[config(default = "LEARNED_OUTPUT_POLICY.to_string()")]pub learned_output_policy:String,
    #[config(default = "MIXER_POLICY.to_string()")]pub mixer_policy:String,
    #[config(default = "crate::schema_domain::SCHEMA_POLICY.to_string()")]pub schema_policy:String,
    #[config(default = "Vec::new()")]pub output_schemas:Vec<crate::schema_domain::OutputSchemaConfig>,
    #[config(default = "None")]pub default_output_schema:Option<String>,
}
#[derive(Debug,Clone,PartialEq)]
pub enum ConfigError {Encoder(String),Mismatch{what:&'static str,expected:usize,found:usize},Ontology(String),Train(String)}
impl fmt::Display for ConfigError {fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{match self {
    Self::Encoder(s)=>write!(f,"encoder: {s}"),Self::Mismatch{what,expected,found}=>write!(f,"{what}: expected {expected}, found {found}"),Self::Ontology(s)=>write!(f,"ontology: {s}"),Self::Train(s)=>write!(f,"training: {s}")}}}
impl std::error::Error for ConfigError {}
impl RelationExtractorConfig {
    pub fn for_tokenizer(text:TextConfig,ontology:OntologyConfig)->Self {
        let labels=ontology.labels.len();
        let (schemas,default_schema)=crate::schema_domain::schemas_for_ontology(&ontology).expect("ontology has declared source schemas");
        let encoder=EncoderConfig::new().with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(text.vocab_size));
        Self::new(text,ontology,encoder,TripletDenoiserConfig::new().with_labels(labels),TrainConfig::new())
            .with_output_schemas(schemas).with_default_output_schema(default_schema)
    }
    pub fn no_relation_label(&self)->usize {self.ontology.no_relation_index().expect("validated NO_RELATION")}
    pub fn ontology(&self)->Result<Ontology,OverlayError>{self.ontology.ontology()}
    pub fn from_bundle_json(text:&str)->Result<Self,String> {
        let value:serde_json::Value=serde_json::from_str(text).map_err(|e|e.to_string())?;
        if value.get("model").and_then(serde_json::Value::as_str)!=Some(TRIPLET_MODEL)
            ||value.get("learned_output_policy").and_then(serde_json::Value::as_str)!=Some(LEARNED_OUTPUT_POLICY) {
            return Err("native loading requires a whole-triplet bundle; historical weights require explicit tensor migration".into());
        }
        let config:Self=serde_json::from_value(value.clone()).map_err(|e|e.to_string())?;
        if serde_json::to_value(&config).map_err(|e|e.to_string())?!=value{return Err("bundle config contains omitted or undeclared fields".into());}
        config.validate().map_err(|e|e.to_string())?;Ok(config)
    }
    pub fn posterior_policy_sha256(&self)->String {
        dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(self).expect("current config serializes")))
    }
    pub fn validate(&self)->Result<(),ConfigError> {
        self.encoder.validate().map_err(|e|ConfigError::Encoder(e.to_string()))?;
        self.ontology.ontology().map_err(|e|ConfigError::Ontology(e.to_string()))?;
        if self.denoiser.labels!=self.ontology.labels.len(){return Err(ConfigError::Mismatch{what:"relation labels",expected:self.ontology.labels.len(),found:self.denoiser.labels});}
        if self.denoiser.hidden!=self.encoder.embedding.d_model{return Err(ConfigError::Mismatch{what:"denoiser width",expected:self.encoder.embedding.d_model,found:self.denoiser.hidden});}
        if self.span_prior.source_hidden!=self.denoiser.hidden{return Err(ConfigError::Mismatch{what:"span prior width",expected:self.denoiser.hidden,found:self.span_prior.source_hidden});}
        if self.text.vocab_size!=self.encoder.embedding.vocab_size{return Err(ConfigError::Mismatch{what:"tokenizer vocabulary",expected:self.text.vocab_size,found:self.encoder.embedding.vocab_size});}
        if self.model!=TRIPLET_MODEL||self.learned_output_policy!=LEARNED_OUTPUT_POLICY||self.mixer_policy!=MIXER_POLICY{return Err(ConfigError::Train("unsupported model identity".into()));}
        if self.train.joint_weighting_policy!=JOINT_WEIGHTING_POLICY||self.train.proposal_rng_policy!=PROPOSAL_RNG_POLICY{return Err(ConfigError::Train("unsupported triplet objective or random identity".into()));}
        if self.train.slot_chunk==0||self.denoiser.slot_chunk==0||self.denoiser.circuit_states==0{return Err(ConfigError::Train("positive head execution widths required".into()));}
        for (name,weight) in [("pointer",self.train.pointer_loss_weight),("evidence",self.train.evidence_loss_weight),
            ("span coverage",self.train.span_coverage_loss_weight),("tuple ranking",self.train.tuple_ranking_loss_weight),
            ("aliases",self.train.alias_loss_weight),("duplicates",self.train.duplicate_loss_weight),("remasking",self.train.remask_rank_weight)] {
            if !weight.is_finite()||weight<0.0{return Err(ConfigError::Train(format!("{name} loss weight must be finite and nonnegative")));}
        }
        crate::schema_domain::validate_schemas(self).map_err(ConfigError::Ontology)?;
        Ok(())
    }
}
