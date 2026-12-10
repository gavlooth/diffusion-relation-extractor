//! Configuration of the one current whole-triplet model. Historical bundles are import-only.
use std::fmt;
use burn::prelude::*;
use dre_encoder::{Backbone15Config,EncoderConfig,FactorizedEmbeddingConfig};
use dre_relations::triplet_head::TripletDenoiserConfig;
use dre_text::{Ontology,OntologyError};
pub const SYNTHETIC_LABELS:[&str;5]=["NO_RELATION","FOUNDED","BORN_IN","WORKS_FOR","LOCATED_IN"];
pub const NO_RELATION:&str="NO_RELATION";
/// H070: local EMPTY, learned slot births, trusted pre-opening missing-count supervision.
/// H096: the count network scores every missing count from one state vector (pooled projections,
/// ln(1+n̂), the gated state scalars of `count_features`) against a fixed basis of m.
/// H112: v18 — the count residual belongs to the level-conditioned baseline NegBin(k + n, t·q).
/// v19: replace averaged R19 field projections with a 5H+10 -> 2H -> 2H -> H field-query MLP.
/// v20: add a single Multi-Subspace Grassmann Flow layer after graph_final to measure contribution.
/// v23: held revision is proposed and scored under the same circuit conditional.
/// v24: a learned keep network decides which offered fields a reverse call keeps (H165).
/// v25: the keep network carries a recurrent state per slot and reads the drawn relation, the drawn spans' source states and the duplicate count (H168).
/// v26: the keep network reads each kind of scalar input at its own scale, the drawn relation's EMPTY flag and the circuit's joint probability of the offered draw (H170).
/// v27: the keep network checks the set it keeps (H171), the soft-evidence strength is softplus(raw), the count network reads continuous occupancy, and the document count prior is learned.
/// v28: the keep network reopens held fields that no longer fit (H172).
pub const TRIPLET_MODEL:&str="multilingual_semantic_relation_soft_masked_slots_born_s1024_v28";
pub const LEARNED_OUTPUT_POLICY:&str="text_conditioned_relation_definition_projection_v9";
pub const MIXER_POLICY:&str="kron_hola_bidirectional_clean_source_v1";
/// Only the hidden fields of forward survivors receive the inverse-noise weight.
/// Own-trajectory targets, the rest of the joint event and the trusted count retain unit weight.
pub const JOINT_WEIGHTING_POLICY:&str="eq7_inverse_t_forward_hidden_survivors_unit_remaining_document_joint_v13";
pub const CIRCUIT_POLICY:&str="codpula_fact_root_five_intrinsic_edges_v1";
pub const CIRCUIT_OPTIMIZER_POLICY:&str="codpula_eq27_model_reach_table5_accumulation_anemone_momentum09_step_schedule_gates_1e3_soft_mask_1e2_v3";
/// Anemone momentum on the Eq.(9) flows (S2 A.1 "Anemone EM with momentum 0.9").
pub const CIRCUIT_FLOW_MOMENTUM:f64=0.9;
/// Eq.(9) step α per training phase (S2 Table 5): the circuit-first phase uses the LLaDA rows'
/// 0.3 → 0.03, the joint phase Dream's 0.2 → 0.1; flat for the first tenth, then cosine.
pub const CIRCUIT_STEP:[[f64;2];2]=[[0.3,0.03],[0.2,0.1]];
/// Target variables accumulated before one Eq.(9) step, per training phase (S2 Table 5 "Block
/// accum. threshold", which counts response blocks of 32 positions): circuit-first follows the
/// LLaDA-1.0-8B two-stage columns, 64 blocks × 32 = 2,048; joint the Dream-v0-7B joint columns,
/// 400 × 32 = 12,800. Necessary adaptation: our position is a target variable (5L + 1 per
/// document), since the facts are fields, not tokens.
pub const CIRCUIT_ACCUMULATION:[usize;2]=[64*32,400*32];
pub const CIRCUIT_STEP_FLAT_FRACTION:f64=0.1;
/// Gate head rate (S2 Table 5 "Router LR 10⁻³"), outside the global clip.
pub const GATE_LEARNING_RATE:f64=1e-3;
pub const PROPOSAL_RNG_POLICY:&str="document_occurrence_slot_birth_tau_newborn_field_reveal_h070_frozen_count_readout_own_trajectory_v5";
/// The output is each trajectory's final committed document, pooled over trajectories, with the
/// set chosen by the exact expected-F1 maximiser from those samples (plan §A4, decision 10).
pub const CANDIDATE_SELECTION_POLICY:&str="final_committed_documents_pooled_over_trajectories_exact_expected_f1_maximiser_v9";
/// S1's soft mask over the full legal support (soft_diffusion.md task adaptations; S0 §6.3), λ
/// from the full marginal's entropy. Every slot-born identity below names the current mechanism.
pub const STATE_POLICY:&str="slot_born_canonical_raw_boundary_none_revealed_or_full_support_soft_mask_v1";
/// Nested whole-fact deletion at level t, then independent masking of a survivor's fields.
pub const FORWARD_POLICY:&str="slot_born_nested_fact_deletion_then_field_masking_continuous_t_v1";
/// Count-law openings on a decreasing level, one normalized joint draw over the materialized
/// slots with local revisable EMPTY and circuit revision; the keep network, with a recurrent
/// state per slot of the trajectory, keeps or defers each hidden field of an ordinary call, a
/// call that adds nothing is followed by the last call, and the last call keeps every remaining
/// eligible field.
pub const REVERSE_POLICY:&str="slot_born_count_law_openings_local_empty_unit_temperature_circuit_revision_learned_keep_with_slot_memory_v6";
/// Source-ordered prefix diffusion (H125): gold facts are sorted canonically by minimum alias
/// source span coordinates and paired with descending order-statistic lifetimes τ_(0) ≥ … ≥ τ_(F-1),
/// so forward survivors are always the source-ordered prefix and newborn/hidden slots take remaining
/// facts in ascending source order (agreeing showing slots keep their fact). Earlier cost-matched
/// and random-lifetime bundles convert with `convert_bundle objective`.
pub const COMPLETION_POLICY:&str="slot_born_source_ordered_prefix_diffusion_v3";
/// D9: first, growth-free and terminal readouts; the gold log probability at the slots source-ordered
/// training placement gives the facts (held from the first frame, and placed again on each frame),
/// with the cost-matched number and the actual weighted decoder law beside the unit reference.
pub const REPORT_POLICY:&str="slot_born_first_settled_terminal_gold_log_p_unit_reference_and_circuit_decoder_v5";
/// How a document's slots come to exist, written into bundle manifests.
pub const SOURCE_QUERY_FORMULA:&str="h070_learned_births_under_explicit_operational_limits";
pub const SELECTION_POLICY:&str="soft_masked_diffusion_native_validation_micro_f1_v3";
/// Fixed execution policy, not a runtime window-size option.
pub const LOCAL_ATTENTION_POLICY:&str="all_local_attention_fixed_radius24_v1";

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
    pub relations:Vec<crate::ontology::RelationDefinition>,
    #[config(default = "\"semantic-definitions-v1\".to_string()")]pub version:String,
}
impl OntologyConfig {
    pub fn synthetic()->Self {
        use crate::ontology::{RelationDefinition,empty_definition};
        let relations=vec![empty_definition(),
            RelationDefinition::new("FOUNDED".into(),"Founded".into(),"The subject founded or established the object organization.".into()),
            RelationDefinition::new("BORN_IN".into(),"Born in".into(),"The subject person was born in the object place.".into()),
            RelationDefinition::new("WORKS_FOR".into(),"Works for".into(),"The subject person works for the object employer.".into()),
            RelationDefinition::new("LOCATED_IN".into(),"Located in".into(),"The subject is located in the object place.".into())];
        Self::new(SYNTHETIC_LABELS.iter().map(|s|s.to_string()).collect(),NO_RELATION.to_string(),relations).with_version("semantic-synthetic-v2".into())
    }
    pub fn from_native_labels(labels:Vec<String>)->Result<Self,String>{crate::ontology::from_native_labels(labels)}
    pub fn validate_definitions(&self)->Result<(),String>{
        if self.version.starts_with("audited-directed-")&&self.version!=crate::ontology::ONTOLOGY_VERSION {
            return Err("obsolete audited dataset labels: this bundle predates the current ontology and has no converter".into());
        }
        crate::ontology::validate_definitions(&self.relations,&self.no_relation)?;
        if self.labels.len()!=self.relations.len()||self.labels.iter().zip(&self.relations).any(|(id,definition)|id!=&definition.id){
            return Err("ordered ontology labels and relation definition IDs must match exactly".into());
        }
        if self.version==crate::ontology::ONTOLOGY_VERSION {
            crate::ontology::validate_audited_definitions(&self.relations)?;
        }
        Ok(())
    }
    pub fn ontology(&self)->Result<Ontology,OntologyError>{Ontology::new(self.labels.clone(),Some(&self.no_relation))}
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
    /// Median pre-clip `gradient_norm` over H163 updates 12081–12424, from the logs behind
    /// `docs/hand_set_values_measured.md`. This clips the upper half of that reference window.
    #[config(default = 108.21970863660191)]pub gradient_clip_norm:f64,
    #[config(default = true)]pub lngram_tables_reference_rule:bool,
    /// Rate of the six soft-mask scalars and the soft-evidence strengths (S1 App. B.1): warm-up,
    /// then constant; no weight decay, outside the global clip.
    #[config(default = 1e-2)]pub soft_mask_learning_rate:f64,
    /// First update of the current schedule: warm-up and decay count from here, so a rebuilt model
    /// starts a fresh schedule at its converted step.
    #[config(default = 0)]pub schedule_start:usize,
    /// Actual step and former schedule end used to stretch the remaining cosine.
    #[config(default = "None")]pub schedule_continuation:Option<[usize;2]>,
}
pub const LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER:f64=5.0;
pub const LNGRAM_TABLE_WEIGHT_DECAY:f64=0.0;
/// Training phase (plan §A3.4): the circuit-first phase trains ω by Eq.(9) and the leaf projections
/// with the network and the gate head frozen; the joint phase trains everything (S2 A.1).
#[derive(Debug,Clone,Copy,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
pub enum TrainingPhase {CircuitFirst,Joint}
impl OptimizerConfig {
    /// The step inside the schedule `[schedule_start, total_steps)` and the schedule's length.
    fn progress(&self,step:usize,total_steps:usize)->(usize,usize) {
        let length=total_steps.saturating_sub(self.schedule_start).max(1);
        (step.saturating_sub(self.schedule_start).min(length),length)
    }
    fn cosine_progress(&self,step:usize,total_steps:usize)->(f64,usize) {
        let Some([at,former_end])=self.schedule_continuation else {
            let (step,length)=self.progress(step,total_steps);
            return (step as f64,length);
        };
        let (offset,length)=self.progress(step.min(at),former_end);
        let elapsed=step.saturating_sub(at).min(total_steps.saturating_sub(at));
        let fraction=elapsed as f64/total_steps.saturating_sub(at).max(1) as f64;
        (offset as f64+fraction*(length-offset) as f64,length)
    }
    pub fn learning_rate_at(&self,step:usize,total_steps:usize)->f64 {
        let (step,length)=self.cosine_progress(step,total_steps);
        let warmup=self.warmup_steps.min(length);
        if step<(warmup as f64){return self.learning_rate*(step+1.0)/warmup as f64;}
        let progress=((step-warmup as f64)/length.saturating_sub(warmup).max(1) as f64).min(1.0);
        self.learning_rate*(self.final_learning_rate_fraction+(1.0-self.final_learning_rate_fraction)*0.5*(1.0+(std::f64::consts::PI*progress).cos()))
    }
    /// Warm-up then constant: the soft-mask scalars (S1 App. B.1) and the gate head.
    pub fn constant_rate_at(&self,rate:f64,step:usize,total_steps:usize)->f64 {
        let (step,length)=self.progress(step,total_steps);
        let warmup=self.warmup_steps.min(length);
        if step<warmup {rate*(step+1) as f64/warmup as f64} else {rate}
    }
    /// Eq.(9) step α of `phase` (S2 Table 5): flat for the first tenth, then cosine to the last.
    pub fn circuit_step_at(&self,phase:TrainingPhase,step:usize,total_steps:usize)->f64 {
        let [first,last]=CIRCUIT_STEP[phase as usize];
        let (step,length)=self.cosine_progress(step,total_steps);
        let flat=(CIRCUIT_STEP_FLAT_FRACTION*length as f64).ceil() as usize;
        if step<(flat as f64) {return first;}
        let progress=((step-flat as f64)/length.saturating_sub(flat).max(1) as f64).min(1.0);
        last+(first-last)*0.5*(1.0+(std::f64::consts::PI*progress).cos())
    }
}
#[derive(Config,Debug)]
pub struct GuidanceConfig {
    #[config(default = "crate::guidance::builtin_constraint_specs()")]pub constraint_specs:Vec<dre_relations::factor_constraints::OntologyConstraints>,
    #[config(default = 10)]pub max_component_slots:usize,
    #[config(default = 65_536)]pub max_assignments:usize,
    #[config(default = "Some(65_536)")]pub max_total_assignments:Option<usize>,
    /// R independent trajectories run to their final documents; a fact's probability is its
    /// trajectory frequency. R is set by measured decision stability
    /// (`experiments/tools/trajectory-stability.mjs`: the smallest R whose agreement F1 between
    /// independent trajectory sets is within one standard error of the largest R measured).
    /// Measured 2026-12-09 on the H165 fitted keep-network bundle (model step 12080,
    /// `experiments/H165-learned-keep-network/test-1/fitted-continued`): the first 10 native-54
    /// validation documents (880 tokens, 16 gold facts), 3 seeds, R in 1, 2, 4, 8. Mean agreement
    /// F1 0.270, 0.423, 0.487, 0.642 (standard errors 0.073, 0.052, 0.051, 0.031). R = 4 is 0.155
    /// below R = 8, about five of its standard errors, so the rule picks 8, the largest tried.
    /// Agreement was still rising at 8: this is the largest measured R, not a plateau.
    #[config(default = 8)]pub readout_trajectories:usize,
}
#[derive(Config,Debug)]
pub struct TrainConfig {
    #[config(default = "OptimizerConfig::new()")]pub optimizer:OptimizerConfig,
    #[config(default = "CIRCUIT_OPTIMIZER_POLICY.to_string()")]pub circuit_optimizer_policy:String,
    #[config(default = "TrainingPhase::CircuitFirst")]pub phase:TrainingPhase,
    #[config(default = true)]pub freeze_encoder:bool,
    #[config(default = 3)]pub sampling_seed:u64,
    #[config(default = "JOINT_WEIGHTING_POLICY.to_string()")]pub joint_weighting_policy:String,
    #[config(default = "PROPOSAL_RNG_POLICY.to_string()")]pub proposal_rng_policy:String,
    #[config(default = 512)]pub max_document_tokens:usize,
    /// Probability that the attached pass reads the soft mask of a detached first pass at the
    /// same state (S1 Algorithm 1, p_sm, App. C.3); otherwise it reads no soft input.
    #[config(default = 0.8)]pub soft_mask_probability:f64,
}
#[derive(Config,Debug)]
pub struct RelationExtractorConfig {
    pub text:TextConfig,pub ontology:OntologyConfig,pub encoder:EncoderConfig,pub denoiser:TripletDenoiserConfig,pub train:TrainConfig,
    #[config(default = "dre_relations::span_prior::SpanPriorConfig::new(28)")]
    pub span_prior:dre_relations::span_prior::SpanPriorConfig,
    #[config(default = "GuidanceConfig::new()")]pub guidance:GuidanceConfig,
    #[config(default = "TRIPLET_MODEL.to_string()")]pub model:String,
    #[config(default = "LEARNED_OUTPUT_POLICY.to_string()")]pub learned_output_policy:String,
    #[config(default = "STATE_POLICY.to_string()")]pub state_policy:String,
    #[config(default = "FORWARD_POLICY.to_string()")]pub forward_policy:String,
    #[config(default = "REVERSE_POLICY.to_string()")]pub reverse_policy:String,
    #[config(default = "COMPLETION_POLICY.to_string()")]pub completion_policy:String,
    #[config(default = "CANDIDATE_SELECTION_POLICY.to_string()")]pub candidate_selection_policy:String,
    #[config(default = "REPORT_POLICY.to_string()")]pub report_policy:String,
    #[config(default = "MIXER_POLICY.to_string()")]pub mixer_policy:String,
    #[config(default = "dre_attention::LOCAL_ATTENTION_RADIUS")]pub local_attention_radius:usize,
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
        let (schemas,default_schema)=crate::schema_domain::schemas_for_ontology(&ontology).expect("ontology has declared source schemas");
        let encoder=EncoderConfig::new().with_backbone(Backbone15Config::a5())
            .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(text.vocab_size));
        Self::new(text,ontology,encoder,TripletDenoiserConfig::new(),TrainConfig::new())
            .with_output_schemas(schemas).with_default_output_schema(default_schema)
    }
    pub fn no_relation_label(&self)->usize {self.ontology.no_relation_index().expect("validated NO_RELATION")}
    pub fn ontology(&self)->Result<Ontology,OntologyError>{self.ontology.ontology()}
    pub fn from_bundle_json(text:&str)->Result<Self,String> {
        let value:serde_json::Value=serde_json::from_str(text).map_err(|e|e.to_string())?;
        Self::from_bundle_value(value)
    }
    pub(crate) fn from_bundle_value(value:serde_json::Value)->Result<Self,String> {
        if value.get("model").and_then(serde_json::Value::as_str)!=Some(TRIPLET_MODEL)
            ||value.get("learned_output_policy").and_then(serde_json::Value::as_str)!=Some(LEARNED_OUTPUT_POLICY) {
            return Err("native loading requires the current soft-masked diffusion model; old bundles require explicit migration".into());
        }
        if value.get("local_attention_radius").and_then(serde_json::Value::as_u64)!=Some(dre_attention::LOCAL_ATTENTION_RADIUS as u64) {
            return Err("native loading requires the explicit fixed radius24 identity".into());
        }
        let config:Self=serde::Deserialize::deserialize(&value).map_err(|e:serde_json::Error|e.to_string())?;
        let mut serialized=serde_json::to_value(&config).map_err(|e|e.to_string())?;
        if value.pointer("/train/optimizer/schedule_continuation").is_none()
            && let Some(optimizer)=serialized["train"]["optimizer"].as_object_mut() {
            optimizer.remove("schedule_continuation");
        }
        if serialized!=value{return Err("bundle config contains omitted or undeclared fields".into());}
        config.validate().map_err(|e|e.to_string())?;Ok(config)
    }
    pub fn posterior_policy_sha256(&self)->String {
        dre_text::source::sha256_hex(&dre_text::source::sha256(&serde_json::to_vec(&(
            self,CANDIDATE_SELECTION_POLICY,LOCAL_ATTENTION_POLICY,SELECTION_POLICY,
        )).expect("current posterior policy serializes")))
    }
    pub fn validate(&self)->Result<(),ConfigError> {
        let optimizer=&self.train.optimizer;
        if let Some([at,former_end])=optimizer.schedule_continuation
            && (at<optimizer.schedule_start.saturating_add(optimizer.warmup_steps)
                || at>=former_end) {
            return Err(ConfigError::Train("schedule continuation must start after warm-up and before the former end".into()));
        }
        self.encoder.validate().map_err(|e|ConfigError::Encoder(e.to_string()))?;
        self.ontology.ontology().map_err(|e|ConfigError::Ontology(e.to_string()))?;
        self.ontology.validate_definitions().map_err(ConfigError::Ontology)?;
        if self.encoder.embedding.d_model!=640{return Err(ConfigError::Mismatch{what:"encoder width",expected:640,found:self.encoder.embedding.d_model});}
        if self.denoiser.hidden!=512{return Err(ConfigError::Mismatch{what:"denoiser width",expected:512,found:self.denoiser.hidden});}
        if self.encoder.backbone.schedule.len()!=20{return Err(ConfigError::Mismatch{what:"encoder blocks",expected:20,found:self.encoder.backbone.schedule.len()});}
        if self.span_prior.source_hidden!=self.denoiser.hidden{return Err(ConfigError::Mismatch{what:"span prior width",expected:self.denoiser.hidden,found:self.span_prior.source_hidden});}
        if self.text.vocab_size!=self.encoder.embedding.vocab_size{return Err(ConfigError::Mismatch{what:"tokenizer vocabulary",expected:self.text.vocab_size,found:self.encoder.embedding.vocab_size});}
        if self.model!=TRIPLET_MODEL||self.learned_output_policy!=LEARNED_OUTPUT_POLICY||self.mixer_policy!=MIXER_POLICY{return Err(ConfigError::Train("unsupported model identity".into()));}
        if self.local_attention_radius!=dre_attention::LOCAL_ATTENTION_RADIUS{return Err(ConfigError::Train("all local attention requires the fixed radius24 policy".into()));}
        if self.train.joint_weighting_policy!=JOINT_WEIGHTING_POLICY||self.train.proposal_rng_policy!=PROPOSAL_RNG_POLICY{return Err(ConfigError::Train("unsupported triplet objective or random identity".into()));}
        if self.train.circuit_optimizer_policy!=CIRCUIT_OPTIMIZER_POLICY{return Err(ConfigError::Train("unsupported intrinsic-circuit optimizer identity".into()));}
        if self.state_policy!=STATE_POLICY || self.forward_policy!=FORWARD_POLICY
            || self.reverse_policy!=REVERSE_POLICY
            || self.completion_policy!=COMPLETION_POLICY || self.candidate_selection_policy!=CANDIDATE_SELECTION_POLICY
            || self.report_policy!=REPORT_POLICY {
            return Err(ConfigError::Train("unsupported soft-masked diffusion mechanism identity".into()));
        }
        if !(0.0..=1.0).contains(&self.train.soft_mask_probability) {
            return Err(ConfigError::Train("soft mask probability must be in [0,1]".into()));
        }
        if !self.train.optimizer.soft_mask_learning_rate.is_finite() || self.train.optimizer.soft_mask_learning_rate <= 0.0 {
            return Err(ConfigError::Train("soft mask learning rate must be finite and positive".into()));
        }
        if self.denoiser.slot_chunk==0||self.denoiser.circuit_states==0{return Err(ConfigError::Train("positive head execution widths required".into()));}
        let optimizer = &self.train.optimizer;
        for (name,beta) in [("beta_1",optimizer.beta_1),("beta_2",optimizer.beta_2)] {
            if !beta.is_finite() || !(0.0..1.0).contains(&beta) || !(0.0..1.0).contains(&(beta as f32)) {
                return Err(ConfigError::Train(format!("Adam {name} must be in [0,1) in both config and FP32")));
            }
        }
        if !optimizer.epsilon.is_finite() || optimizer.epsilon <= 0.0
            || !(optimizer.epsilon as f32).is_finite() || optimizer.epsilon as f32 <= 0.0 {
            return Err(ConfigError::Train("Adam epsilon must be finite and positive in both config and FP32".into()));
        }
        if !optimizer.weight_decay.is_finite() || optimizer.weight_decay < 0.0 || !(optimizer.weight_decay as f32).is_finite() {
            return Err(ConfigError::Train("Adam weight decay must be finite and nonnegative in both config and FP32".into()));
        }
        if !optimizer.gradient_clip_norm.is_finite() || optimizer.gradient_clip_norm <= 0.0 {
            return Err(ConfigError::Train("gradient clip norm must be finite and positive".into()));
        }
        if !optimizer.learning_rate.is_finite() || optimizer.learning_rate <= 0.0 {
            return Err(ConfigError::Train("learning rate must be finite and positive".into()));
        }
        if !optimizer.final_learning_rate_fraction.is_finite() || !(0.0..=1.0).contains(&optimizer.final_learning_rate_fraction) {
            return Err(ConfigError::Train("final learning rate fraction must be finite and in [0,1]".into()));
        }
        if self.guidance.readout_trajectories==0{return Err(ConfigError::Train("the readout needs at least one trajectory".into()));}
        crate::schema_domain::validate_schemas(self).map_err(ConfigError::Ontology)?;
        Ok(())
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    fn config() -> RelationExtractorConfig {
        RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(), "0".repeat(64), 32),
            OntologyConfig::synthetic(),
        )
    }

    #[test]
    fn native_configuration_requires_every_current_mechanism_identity() {
        let original=serde_json::to_value(config()).unwrap();
        RelationExtractorConfig::from_bundle_value(original.clone()).unwrap();
        for key in ["state_policy","forward_policy","reverse_policy","completion_policy",
            "candidate_selection_policy","report_policy"] {
            let mut missing=original.clone();missing.as_object_mut().unwrap().remove(key);
            assert!(RelationExtractorConfig::from_bundle_value(missing).is_err(),"{key}");
            let mut old=original.clone();old[key]=serde_json::json!("superseded");
            assert!(RelationExtractorConfig::from_bundle_value(old).is_err(),"{key}");
        }
        let mut old=original.clone();old["model"]=serde_json::json!("multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12");
        assert!(RelationExtractorConfig::from_bundle_value(old).is_err());
        for (key,value) in [("decoding_temperature",0.1),("dependence_threshold",0.05)] {
            let mut retired=original.clone();
            retired["guidance"][key]=serde_json::json!(value);
            assert!(RelationExtractorConfig::from_bundle_value(retired).unwrap_err().contains("undeclared fields"),"{key}");
        }
        let mut old=original;old["time_policy"]=serde_json::json!("five_semantic_fields_j_a_sigma_silu15_64_2h_v1");
        assert!(RelationExtractorConfig::from_bundle_value(old).unwrap_err().contains("undeclared fields"));
    }

    #[test]
    fn soft_mask_training_settings_have_the_paper_defaults_and_domains() {
        let mut config=config();
        assert_eq!((config.train.soft_mask_probability,config.train.optimizer.soft_mask_learning_rate),(0.8,1e-2));
        for probability in [-f64::EPSILON,1.0+f64::EPSILON,f64::NAN] {
            config.train.soft_mask_probability=probability;assert!(config.validate().is_err(),"{probability}");
        }
        config.train.soft_mask_probability=0.8;
        for rate in [0.0,-1.0,f64::NAN,f64::INFINITY] {
            config.train.optimizer.soft_mask_learning_rate=rate;assert!(config.validate().is_err(),"{rate}");
        }
    }

    #[test]
    fn unused_loss_weights_are_rejected_in_native_configuration() {
        for key in ["pointer_loss_weight","empty_loss_weight"] {
            let mut value=serde_json::to_value(config()).unwrap();
            value["train"][key]=serde_json::json!(1.0);
            assert!(RelationExtractorConfig::from_bundle_value(value).unwrap_err().contains("undeclared fields"));
        }
    }

    #[test]
    fn adam_numerics_reject_singular_effective_fp32_values() {
        let mut config = config();
        config.validate().unwrap(); // Deployed .9, .999, 1e-8.
        config.train.optimizer.beta_1 = 0.0;
        config.train.optimizer.beta_2 = 0.0;
        config.validate().unwrap();
        for beta in [-f64::EPSILON, 1.0, 1.0 + f64::EPSILON, f64::NAN, f64::INFINITY, 1.0 - f64::EPSILON] {
            for field in [0,1] {
                config.train.optimizer = OptimizerConfig::new();
                if field == 0 { config.train.optimizer.beta_1 = beta; }
                else { config.train.optimizer.beta_2 = beta; }
                assert!(config.validate().unwrap_err().to_string().contains("Adam beta_"));
            }
        }
        for epsilon in [0.0, -f64::EPSILON, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE, f64::MAX] {
            config.train.optimizer = OptimizerConfig::new();
            config.train.optimizer.epsilon = epsilon;
            assert!(config.validate().unwrap_err().to_string().contains("Adam epsilon"));
        }
    }

    #[test]
    fn adam_decay_clipping_and_schedule_reject_invalid_domains() {
        let mut config = config();
        for field in 0..4 {
            for invalid in [-f64::EPSILON, f64::NAN, f64::INFINITY] {
                config.train.optimizer = OptimizerConfig::new();
                match field {
                    0 => config.train.optimizer.weight_decay = invalid,
                    1 => config.train.optimizer.gradient_clip_norm = invalid,
                    2 => config.train.optimizer.learning_rate = invalid,
                    _ => config.train.optimizer.final_learning_rate_fraction = invalid,
                }
                assert!(config.validate().is_err(), "field {field}: {invalid}");
            }
        }
        for field in 0..2 {
            config.train.optimizer = OptimizerConfig::new();
            if field == 0 { config.train.optimizer.gradient_clip_norm = 0.0; }
            else { config.train.optimizer.learning_rate = 0.0; }
            assert!(config.validate().is_err());
        }
        config.train.optimizer = OptimizerConfig::new().with_weight_decay(f64::MAX);
        assert!(config.validate().is_err());
        config.train.optimizer = OptimizerConfig::new().with_final_learning_rate_fraction(1.0 + f64::EPSILON);
        assert!(config.validate().is_err());
        for fraction in [0.0, 0.1, 1.0] {
            config.train.optimizer = OptimizerConfig::new().with_weight_decay(0.0)
                .with_warmup_steps(0).with_final_learning_rate_fraction(fraction);
            config.validate().unwrap();
            for step in 0..=11 {
                let rate = config.train.optimizer.learning_rate_at(step,10);
                assert!(rate.is_finite() && rate >= 0.0 && rate <= config.train.optimizer.learning_rate);
            }
        }
    }

    #[test]
    fn fresh_schedule_counts_from_its_start_and_circuit_step_follows_the_paper_rows() {
        let optimizer=OptimizerConfig::new().with_warmup_steps(10).with_schedule_start(7992);
        assert_eq!(optimizer.learning_rate_at(7992,9992),optimizer.learning_rate/10.0);
        assert_eq!(optimizer.constant_rate_at(1e-2,7992,9992),1e-3);
        assert_eq!(optimizer.constant_rate_at(1e-2,8100,9992),1e-2);
        for (phase,[first,last]) in [(TrainingPhase::CircuitFirst,CIRCUIT_STEP[0]),(TrainingPhase::Joint,CIRCUIT_STEP[1])] {
            assert_eq!(optimizer.circuit_step_at(phase,7992,9992),first);
            assert_eq!(optimizer.circuit_step_at(phase,7992+199,9992),first);
            assert!((optimizer.circuit_step_at(phase,9992,9992)-last).abs()<1e-12);
        }
    }

    #[test]
    fn extending_cosine_keeps_both_rates_at_the_checkpoint_and_reaches_the_same_floors() {
        let mut optimizer=OptimizerConfig::new().with_schedule_start(10537).with_warmup_steps(212);
        let (at,former_end,end)=(12080,12545,16537);
        let rates=|optimizer:&OptimizerConfig,step,end| [
            optimizer.learning_rate_at(step,end),
            optimizer.circuit_step_at(TrainingPhase::Joint,step,end),
        ];
        let previous=rates(&optimizer,at-1,former_end);
        let initial=rates(&optimizer,at,former_end);
        let floor=rates(&optimizer,former_end,former_end);
        optimizer.schedule_continuation=Some([at,former_end]);
        assert_eq!(rates(&optimizer,at-1,end),previous);
        assert_eq!(rates(&optimizer,at,end),initial);
        assert_eq!(rates(&optimizer,end,end),floor);
        let next=rates(&optimizer,at+1,end);
        for ((first,next),floor) in initial.into_iter().zip(next).zip(floor) {
            assert!(next<first && next>floor);
        }
    }

    #[test]
    fn native_resume_rejects_superseded_weighting_placement_and_random_policies() {
        let mut value=serde_json::to_value(config()).unwrap();
        for (key,old) in [("joint_weighting_policy","eq7_inverse_t_all_hidden_targets_subsequence_absence_own_reveals_two_pass_v11"),
            ("joint_weighting_policy","eq7_document_clean_joint_trusted_preopening_count_inverse_t_two_pass_own_trajectory_v12"),
            ("proposal_rng_policy","document_occurrence_logical_slot_semantic_field_noise_purpose_v4")] {
            let current=value["train"][key].clone();
            value["train"][key]=serde_json::json!(old);
            assert!(RelationExtractorConfig::from_bundle_value(value.clone()).is_err());
            value["train"][key]=current;
        }
        // Placement by cost matching and its report (before H120) are conversion sources, never loadable identities.
        for (key,old) in [("completion_policy","slot_born_one_to_one_alias_matching_after_opening_v1"),
            ("report_policy","slot_born_first_settled_terminal_readouts_fixed_and_rematched_gold_log_p_v1")] {
            let current=value[key].clone();
            value[key]=serde_json::json!(old);
            assert!(RelationExtractorConfig::from_bundle_value(value.clone()).is_err());
            value[key]=current;
        }
    }
}
