//! One configuration tree for the whole extractor, mirroring spec §13 (`text`, `backbone`, `denoiser`, `train`)
//! plus the ontology. It is saved as `config.json` in every checkpoint bundle, so a bundle alone rebuilds the
//! model, the label order, the refinement schedule and the training settings that produced it (spec §8.3).

use std::fmt;

use burn::prelude::*;
use dre_encoder::{EncoderConfig, FactorizedEmbeddingConfig};
use dre_relations::{
    AnnotationDenoiserConfig, BaselineHeadConfig, DenoiseSchedule, DenoiserTrainingConfig, PairEncoderConfig,
};
use dre_relations::energy_guidance::EnergyGuidanceConfig;
use dre_text::{Ontology, OverlayError};

/// Relation labels of the synthetic task, `NO_RELATION` first (label index 0).
pub const SYNTHETIC_LABELS: [&str; 5] = ["NO_RELATION", "FOUNDED", "BORN_IN", "WORKS_FOR", "LOCATED_IN"];
pub const NO_RELATION: &str = "NO_RELATION";
/// One integrated schema, refinement, mention and output-selection release.
pub const LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v10";
pub const A5_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004_a5_kron_hola_v10";
pub const MIXER_POLICY: &str = "kron_hola_bidirectional_clean_source_v1";
pub const V9_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v9";
pub const JOINT_WEIGHTING_POLICY: &str = "a5_uniform_round_joint_nll_v1";
pub const COMMITMENT_POLICY: &str = "learned_refinement_actions_detached_policy_sum_document_baseline_mean_v3";
pub const CIRCUIT_POLICY: &str = "shared_hmm_group_width2_unrestricted_leaf_odds_v2";
pub const BANK_TRAINING_MIX_POLICY: &str = "gold_predicted_document_1_to_1_source_identity_v1";
pub const PROPOSAL_RNG_POLICY: &str = "codpula_joint_sample_logical_pair_round_field_v2";
pub const PROPOSAL_SEED_POLICY: &str = "document_schema_span_or_logical_pair_global_call_field_episode_v2";
pub const DIAGNOSTIC_MODEL: &str = "multilingual_diffusion_relation_extractor_kron_hola_diagnostic_v10";

/// Recorded mention capacity and training inventory for the learned selection policy.
#[derive(Config, Debug)]
pub struct MentionFirstConfig {
    /// A5 keeps this many linked predicted entities per document; provided and gold banks are unchanged.
    #[config(default = "None")]
    pub max_predicted_entities: Option<usize>,
    #[config(default = 0)]
    pub continuation_start_tokens: u64,
    /// Training-only width/density measurements and exact data/tokenizer identities.
    #[config(default = "None")]
    pub inventory: Option<serde_json::Value>,
}
/// Stable proposal indexing is independent of packed rows, chunking and retry order.
pub const INFERENCE_PROPOSAL_SEED_POLICY: &str = "sampling_seed_source_schema_span_or_logical_pair_call_field_v2";

/// spec §13 `text`.
#[derive(Config, Debug)]
pub struct TextConfig {
    /// File name of the SentencePiece model inside the bundle.
    pub tokenizer_model_file: String,
    /// sha256 of the exact `.model` bytes.
    pub tokenizer_model_sha256: String,
    /// Tokenizer vocabulary size `V`; the encoder's token table has exactly this many rows.
    pub vocab_size: usize,
    #[config(default = "\"sentencepiece_unigram_byte_fallback\".to_string()")]
    pub tokenizer: String,
    #[config(default = "\"NFC_with_raw_utf8_offset_map\".to_string()")]
    pub normalize: String,
    /// Version of the normalization/alignment code (the `dre-text` crate that implements it; it shares the
    /// workspace version).
    #[config(default = "format!(\"dre-text {}\", env!(\"CARGO_PKG_VERSION\"))")]
    pub alignment_code_version: String,
}

/// Fixed label set with its version; the order is the label index order of every relation head.
#[derive(Config, Debug)]
pub struct OntologyConfig {
    pub labels: Vec<String>,
    pub no_relation: String,
    #[config(default = "\"synthetic-v1\".to_string()")]
    pub version: String,
}

impl OntologyConfig {
    pub fn synthetic() -> Self {
        Self::new(SYNTHETIC_LABELS.iter().map(|label| label.to_string()).collect(), NO_RELATION.to_string())
    }

    pub fn ontology(&self) -> Result<Ontology, OverlayError> {
        Ontology::new(self.labels.clone(), Some(&self.no_relation))
    }

    pub fn no_relation_index(&self) -> Option<usize> {
        self.labels.iter().position(|label| *label == self.no_relation)
    }
}

/// AdamW (one parameter group by default) with linear warmup and cosine decay and global-norm clipping
/// (spec §8.3).
#[derive(Config, Debug)]
pub struct OptimizerConfig {
    /// Peak learning rate (spec §8.3 scratch default).
    #[config(default = 2e-4)]
    pub learning_rate: f64,
    /// Linear warmup from 0 to the peak over this many steps; cosine decay afterwards.
    #[config(default = 100)]
    pub warmup_steps: usize,
    /// Learning rate at the end of the cosine, as a fraction of the peak.
    #[config(default = 0.1)]
    pub final_learning_rate_fraction: f64,
    #[config(default = 0.05)]
    pub weight_decay: f64,
    #[config(default = 0.9)]
    pub beta_1: f64,
    #[config(default = 0.999)]
    pub beta_2: f64,
    #[config(default = 1e-8)]
    pub epsilon: f64,
    /// Every gradient is scaled by `min(1, clip / ‖g‖₂)` with `‖g‖₂` over all trained parameters together.
    #[config(default = 1.0)]
    pub gradient_clip_norm: f64,
    /// Lngram memory tables use the authors' separate learning-rate/decay rule.
    /// Other parameters retain the task-specific optimizer settings above.
    #[config(default = true)]
    pub lngram_tables_reference_rule: bool,
}

/// `table_lr_multiplier` of the official Lngram optimizer groups.
pub const LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER: f64 = 5.0;
/// `table_weight_decay` of the official Lngram optimizer groups.
pub const LNGRAM_TABLE_WEIGHT_DECAY: f64 = 0.0;

impl OptimizerConfig {
    /// Learning rate of optimizer step `step` (0-based) in a run of `total_steps`.
    pub fn learning_rate_at(&self, step: usize, total_steps: usize) -> f64 {
        let warmup = self.warmup_steps.min(total_steps);
        if step < warmup {
            return self.learning_rate * (step + 1) as f64 / warmup as f64;
        }
        let decay_steps = total_steps.saturating_sub(warmup).max(1);
        let progress = ((step - warmup) as f64 / decay_steps as f64).min(1.0);
        let floor = self.final_learning_rate_fraction;
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.learning_rate * (floor + (1.0 - floor) * cosine)
    }
}

/// Temperature-balanced language sampling and length/candidate bucketing (spec §8.3).
#[derive(Config, Debug)]
pub struct SamplingConfig {
    /// Language `l` is drawn with probability `∝ p_l^(1/temperature)`, `p_l` its share of the training corpus.
    #[config(default = 2.0)]
    pub language_temperature: f64,
    /// Width of a token-length bucket; batches are padded to a multiple of it.
    #[config(default = 32)]
    pub length_bucket: usize,
    /// Upper limits of the candidate-pair-count buckets (the last bucket takes every larger count).
    #[config(default = "vec![6, 12, 20]")]
    pub candidate_buckets: Vec<usize>,
    /// The bucketing pool holds this many batches' worth of drawn documents.
    #[config(default = 16)]
    pub pool_batches: usize,
}

/// Inference graph guidance; ontology definitions travel with the checkpoint.
#[derive(Config, Debug)]
pub struct GuidanceConfig {
    #[config(default = true)]
    pub energy_enabled: bool,
    #[config(default = false)]
    pub energy_step_guidance: bool,
    #[config(default = 0.1)]
    pub energy_lambda: f64,
    #[config(default = "crate::guidance::builtin_constraint_specs()")]
    pub constraint_specs: Vec<dre_relations::factor_constraints::OntologyConstraints>,
    #[config(default = 10)]
    pub max_component_slots: usize,
    #[config(default = 65_536)]
    pub max_assignments: usize,
    /// Absent only in older checkpoints, whose exact resume retains the unbounded document budget.
    #[config(default = "Some(65_536)")]
    pub max_total_assignments: Option<usize>,
}

/// spec §13 `train` plus the run settings saved with each bundle.
#[derive(Config, Debug)]
pub struct TrainConfig {
    #[config(default = "OptimizerConfig::new()")]
    pub optimizer: OptimizerConfig,
    #[config(default = "SamplingConfig::new()")]
    pub sampling: SamplingConfig,
    /// Evidence boundary loss weight and `NO_RELATION` weighting for the refinement objective.
    #[config(default = "DenoiserTrainingConfig::new()")]
    pub denoiser: DenoiserTrainingConfig,
    #[config(default = 1.0)]
    pub pointer_loss_weight: f64,
    /// Re-DocRED-only auxiliary loss over every annotated mention boundary.
    #[config(default = 1.0)]
    pub mention_boundary_loss_weight: f64,
    /// Query-independent mention BCE and conditional-byte loss, computed once per document.
    #[config(default = 0.2)]
    pub mention_head_loss_weight: f64,
    #[config(default = 0.1)]
    pub energy_rank_weight: f64,
    #[config(default = 1.0)]
    pub energy_rank_margin: f64,
    /// Seed of parameter initialization.
    #[config(default = 17)]
    pub model_seed: u64,
    /// Seed of the synthetic training corpus.
    #[config(default = 1)]
    pub data_seed: u64,
    /// Seed of the held-out synthetic split.
    #[config(default = 2)]
    pub heldout_seed: u64,
    /// Seed of batch sampling and the training refinement horizon.
    #[config(default = 3)]
    pub sampling_seed: u64,
    /// Equal-round conditional joint likelihood; the joint coefficient is always one.
    #[config(default = "JOINT_WEIGHTING_POLICY.to_string()")]
    pub joint_weighting_policy: String,
    #[config(default = "COMMITMENT_POLICY.to_string()")]
    pub commitment_policy: String,
    /// Declared training cost weight, never an inference acceptance threshold.
    #[config(default = 0.01)]
    pub refinement_compute_weight: f64,
    /// Fixed coefficient on the complete eligible policy trajectory score sum, divided by logical documents.
    /// Never normalize policy scores by the realized decision count; stopping is learned.
    #[config(default = 1.0)]
    pub refinement_action_loss_weight: f64,
    /// Baseline MSE alone averages eligible non-cap decisions per document before logical-document scaling.
    #[config(default = 0.5)]
    pub refinement_baseline_loss_weight: f64,
    #[config(default = "PROPOSAL_RNG_POLICY.to_string()")]
    pub proposal_rng_policy: String,
    #[config(default = "PROPOSAL_SEED_POLICY.to_string()")]
    pub proposal_seed_policy: String,
    #[config(default = "INFERENCE_PROPOSAL_SEED_POLICY.to_string()")]
    pub inference_proposal_seed_policy: String,
    #[config(default = 4000)]
    pub train_documents: usize,
    #[config(default = 96)]
    pub heldout_documents: usize,
    /// Maximum training-document tokens; production skips longer records with an explicit count.
    #[config(default = 128)]
    pub max_document_tokens: usize,
    /// Slots per chunk in the relation reads.
    #[config(default = 64)]
    pub slot_chunk: usize,
    /// Pack several documents into one row (documents stay separate through the batch layout; spec §8.3
    /// "pack only with strict document-separation masks and recurrent-state resets"). The documents of one
    /// optimizer step are the same either way; packing only removes padding rows.
    #[config(default = true)]
    pub pack_documents: bool,
    /// Capacity of a packed row in tokens (at least `max_document_tokens`, at most the encoder's `max_tokens`).
    #[config(default = 256)]
    pub packed_row_tokens: usize,
    /// Recorded execution precision. Vulkan remains FP32; production CUDA can select mixed BF16 after checks.
    #[config(default = "\"fp32 (PLAN D1 / EXP-001 default)\".to_string()")]
    pub precision: String,
}

/// The whole extractor.
#[derive(Config, Debug)]
pub struct RelationExtractorConfig {
    pub text: TextConfig,
    pub ontology: OntologyConfig,
    /// spec §13 `backbone` (with the embedding and `text.max_tokens`).
    pub encoder: EncoderConfig,
    /// Mention/entity pooling and pair features (spec §5).
    pub pairs: PairEncoderConfig,
    /// Phase-1 single-pass relation head (spec §8.2).
    pub baseline: BaselineHeadConfig,
    /// spec §13 `denoiser`.
    pub denoiser: AnnotationDenoiserConfig,
    pub train: TrainConfig,
    #[config(default = "EnergyGuidanceConfig::new(512, 5)")]
    pub energy: EnergyGuidanceConfig,
    #[config(default = "GuidanceConfig::new()")]
    pub guidance: GuidanceConfig,
    #[config(default = "DIAGNOSTIC_MODEL.to_string()")]
    pub model: String,
    #[config(default = "LEARNED_OUTPUT_POLICY.to_string()")]
    pub learned_output_policy: String,
    #[config(default = "MIXER_POLICY.to_string()")]
    pub mixer_policy: String,
    #[config(default = "None")]
    pub mention_head: Option<dre_relations::mention_head::MentionHeadConfig>,
    #[config(default = "MentionFirstConfig::new()")]
    pub mentions_first: MentionFirstConfig,
    #[config(default = "crate::schema_domain::SCHEMA_POLICY.to_string()")]
    pub schema_policy: String,
    #[config(default = "Vec::new()")]
    pub output_schemas: Vec<crate::schema_domain::OutputSchemaConfig>,
    #[config(default = "None")]
    pub default_output_schema: Option<String>,
}

/// An inconsistent configuration.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigError {
    Encoder(String),
    Mismatch { what: &'static str, expected: usize, found: usize },
    Ontology(String),
    Train(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encoder(message) => write!(f, "encoder configuration: {message}"),
            Self::Mismatch { what, expected, found } => write!(f, "{what}: expected {expected}, found {found}"),
            Self::Ontology(message) => write!(f, "ontology: {message}"),
            Self::Train(message) => write!(f, "train: {message}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Convert only the declared native-v9 architecture fields; tensor migration is separate.
/// Retained training/data settings, including the saved optimizer profile, stay exact.
pub fn convert_v9_config(source:&str)->Result<RelationExtractorConfig,String> {
    use serde_json::Value;
    let mut value:Value=serde_json::from_str(source).map_err(|error|error.to_string())?;
    if value.get("model").and_then(Value::as_str)!=Some(V9_MODEL)
        ||value.get("learned_output_policy").and_then(Value::as_str)!=Some("learned_output_heads_v9") {
        return Err("replacement import requires an immutable native A5 v9 bundle".into());
    }
    if value.pointer("/train/commitment_policy").and_then(Value::as_str)!=Some(COMMITMENT_POLICY) {
        return Err("replacement import requires the live full-policy-sum v9 objective, not measured-cost or horizon scaling".into());
    }
    if value.pointer("/train/optimizer/lngram_tables_reference_rule").and_then(Value::as_bool).is_none() {
        return Err("v9 must record its retained optimizer profile explicitly".into());
    }
    if value.pointer("/denoiser/circuit_states").and_then(Value::as_u64)!=Some(64)
        ||value.pointer("/denoiser/circuit_leaf_bound").and_then(Value::as_f64)!=Some(8.0) {
        return Err("replacement import requires the declared K64/c8 v9 circuit source schema".into());
    }
    let depth=value.pointer("/encoder/backbone/schedule").and_then(Value::as_array)
        .ok_or("v9 encoder schedule is missing")?.len();
    if depth!=20 {return Err("replacement import requires the twenty-block A5 source".into());}
    fn replacement(old:&Value,depth:usize)->Result<Value,String> {
        for (key,expected) in [("d_model",512),("heads",4),("key_dim",32),("value_dim",64)] {
            if old.get(key).and_then(Value::as_u64)!=Some(expected) {
                return Err(format!("unsupported v9 mixer {key}"));
            }
        }
        let mut config=dre_kron_hola::BidirKronHolaConfig::new().with_encoder_depth(depth);
        config.precision=serde_json::from_value(old.get("precision").cloned().ok_or("v9 mixer precision is missing")?)
            .map_err(|error|error.to_string())?;
        serde_json::to_value(config).map_err(|error|error.to_string())
    }
    let backbone=value.pointer_mut("/encoder/backbone").and_then(Value::as_object_mut)
        .ok_or("v9 backbone configuration is missing")?;
    if backbone.contains_key("kron_hola") {return Err("v9 source already contains a foreign mixer schema".into());}
    let old=backbone.remove("gdn2").ok_or("v9 shared mixer configuration is missing")?;
    backbone.insert("kron_hola".into(),replacement(&old,depth)?);
    let schedule=backbone.get_mut("schedule").and_then(Value::as_array_mut).ok_or("v9 schedule is missing")?;
    let mut replaced=Vec::new();
    for (index,kind) in schedule.iter_mut().enumerate() {
        if kind.as_str()==Some("Gdn2") {*kind="KronHola".into();replaced.push(index);}
    }
    if replaced!=[3,8,10,15,17] {return Err("v9 mixer positions differ from its declared A5 schedule".into());}
    let blocks=backbone.get_mut("block_configs").and_then(Value::as_array_mut)
        .ok_or("v9 must record its explicit grown block configurations")?;
    if blocks.len()!=depth {return Err("v9 block configurations do not match its schedule".into());}
    for (index,block) in blocks.iter_mut().enumerate() {
        let block=block.as_object_mut().ok_or("invalid v9 block configuration")?;
        if replaced.contains(&index) {
            if block.len()!=1 {return Err("v9 mixer block has undeclared configuration fields".into());}
            let old=block.remove("Gdn2").ok_or("v9 mixer block does not match its schedule")?;
            block.insert("KronHolaBidir".into(),replacement(&old,depth)?);
        }else if block.contains_key("Gdn2") {
            return Err("unscheduled v9 mixer block".into());
        }
    }
    value["model"]=A5_MODEL.into();value["learned_output_policy"]=LEARNED_OUTPUT_POLICY.into();
    value["mixer_policy"]=MIXER_POLICY.into();
    value.get_mut("denoiser").and_then(Value::as_object_mut).ok_or("missing v9 denoiser")?.remove("circuit_leaf_bound");
    value.get_mut("guidance").and_then(Value::as_object_mut).ok_or("missing v9 guidance")?.remove("energy_rerank_candidates");
    let config=RelationExtractorConfig::from_bundle_json(&value.to_string())?;
    if serde_json::to_value(&config).map_err(|error|error.to_string())?!=value {
        return Err("v9 configuration contains undeclared or omitted fields; refusing implicit default conversion".into());
    }
    Ok(config)
}

impl RelationExtractorConfig {
    pub fn is_a5(&self)->bool {
        self.model==A5_MODEL
    }

    /// Source/target names for explicit migration; every target mixer is fresh.
    pub fn mixer_replacement_prefixes(&self)->Vec<(String,String)> {
        self.encoder.backbone.schedule.0.iter().enumerate().filter_map(|(index,kind)|
            (*kind==dre_encoder::OperatorKind::KronHola).then(||(
                format!("encoder.backbone.stages.{index}.operator.Gdn2."),
                format!("encoder.backbone.stages.{index}.operator.KronHolaBidir.")))).collect()
    }

    /// Historical semantics are import-only, never silently initialized at native load.
    pub fn from_bundle_json(text:&str)->Result<Self,String> {
        let value:serde_json::Value=serde_json::from_str(text).map_err(|error|error.to_string())?;
        if value.get("learned_output_policy").and_then(serde_json::Value::as_str)!=Some(LEARNED_OUTPUT_POLICY) {
            return Err("native loading requires learned_output_heads_v10; use explicit --import-v9 from an immutable live-policy v9 bundle into a new directory".into());
        }
        if value.get("mixer_policy").and_then(serde_json::Value::as_str)!=Some(MIXER_POLICY) {
            return Err("native configuration requires the bidirectional source Kron-HOLA mixer policy".into());
        }
        for field in ["schema_policy", "output_schemas", "default_output_schema"] {
            if value.get(field).is_none() { return Err(format!("native configuration requires {field}")); }
        }
        for (section,retired) in [("denoiser","circuit_leaf_bound"),("guidance","energy_rerank_candidates")] {
            if value.get(section).and_then(|value|value.get(retired)).is_some() {
                return Err(format!("retired native {section} field {retired}"));
            }
        }
        if let Some(mentions)=value.get("mentions_first") {
            for retired in ["prior_on","schedule_on","entity_bank_on"] {
                if mentions.get(retired).is_some() {return Err(format!("retired native mention field {retired}"));}
            }
        }
        if let Some(train)=value.get("train") {
            for retired in ["coupling_loss_weight","refinement_exploration_probability","refinement_exploration_seed",
                "refinement_exploration_seed_contract", "commitment_threshold"] {
                if train.get(retired).is_some() {return Err(format!("retired native training field {retired}"));}
            }
            for field in ["refinement_compute_weight", "refinement_action_loss_weight", "refinement_baseline_loss_weight"] {
                if train.get(field).is_none() { return Err(format!("native training configuration requires {field}")); }
            }
        }
        let config:Self=serde_json::from_value(value).map_err(|error|error.to_string())?;
        config.validate().map_err(|error|error.to_string())?;
        Ok(config)
    }

    /// Explicit configuration growth; the caller supplies measured training-only mention capacity.
    pub fn grow_a4(&self,mention:dre_relations::mention_head::MentionHeadConfig,continuation_start_tokens:u64)->Result<Self,ConfigError> {
        self.validate()?;
        if self.is_a5() {return Err(ConfigError::Train("A5 growth requires an A4 configuration".into()));}
        let mut next=self.clone();
        next.encoder=self.encoder.grow_a4().map_err(|error|ConfigError::Encoder(error.to_string()))?;
        next.denoiser.refinement_steps=10;
        next.denoiser.max_refinement_steps=10;
        next.model=A5_MODEL.into();
        next.learned_output_policy=LEARNED_OUTPUT_POLICY.into();
        next.mention_head=Some(mention);
        next.mentions_first=MentionFirstConfig::new().with_max_predicted_entities(Some(32))
            .with_continuation_start_tokens(continuation_start_tokens);
        next.validate()?;
        Ok(next)
    }

    /// Spec §13 dimensions with the vocabulary size of the given tokenizer and the given ontology.
    pub fn for_tokenizer(text: TextConfig, ontology: OntologyConfig) -> Self {
        let labels = ontology.labels.len();
        let no_relation = ontology.no_relation_index().unwrap_or(0);
        let (output_schemas, default_output_schema) = crate::schema_domain::schemas_for_ontology(&ontology)
            .expect("ontology labels define explicit output schemas");
        let encoder = EncoderConfig::new()
            .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(text.vocab_size));
        let train = TrainConfig::new().with_denoiser(
            DenoiserTrainingConfig::new().with_no_relation_label(no_relation),
        );
        Self::new(
            text,
            ontology,
            encoder,
            PairEncoderConfig::new(),
            BaselineHeadConfig::new().with_labels(labels),
            AnnotationDenoiserConfig::new().with_labels(labels).with_refinement_steps(8),
            train,
        ).with_energy(EnergyGuidanceConfig::new(512, labels))
            .with_output_schemas(output_schemas).with_default_output_schema(default_output_schema)
    }

    /// Checks that every section agrees on widths, vocabulary and label count.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let a5=self.is_a5();
        if !a5&&self.model != DIAGNOSTIC_MODEL {
            return Err(ConfigError::Train("legacy architecture requires the explicit EXP-004 import operation".into()));
        }
        if self.learned_output_policy != LEARNED_OUTPUT_POLICY {
            return Err(ConfigError::Train("native architecture requires learned_output_heads_v10; v9 requires explicit --import-v9".into()));
        }
        if self.mixer_policy != MIXER_POLICY {
            return Err(ConfigError::Train("unsupported recurrent mixer policy".into()));
        }
        if a5!=self.mention_head.is_some() {
            return Err(ConfigError::Train("A5 requires a mention head; the nongrown diagnostic must not contain one".into()));
        }
        if self.mentions_first.max_predicted_entities != if a5 {Some(32)} else {None} {
            return Err(ConfigError::Train("A5 requires max_predicted_entities = 32; the nongrown diagnostic requires None".into()));
        }
        let grown=self.encoder.backbone.block_configs.as_ref().is_some_and(|blocks|blocks.len()==20);
        if a5!=grown {
            return Err(ConfigError::Encoder("the diagnostic/A5 identifier must match the recorded fifteen/twenty-block layout".into()));
        }
        if self.train.joint_weighting_policy != JOINT_WEIGHTING_POLICY
            || self.train.commitment_policy != COMMITMENT_POLICY
            || self.train.proposal_rng_policy != PROPOSAL_RNG_POLICY
            || self.train.proposal_seed_policy != PROPOSAL_SEED_POLICY
            || self.train.inference_proposal_seed_policy != INFERENCE_PROPOSAL_SEED_POLICY {
            return Err(ConfigError::Train("unsupported joint weighting, commitment or proposal RNG policy".into()));
        }
        if self.denoiser.circuit_states != 64 {
            return Err(ConfigError::Train("native circuit requires 64 states".into()));
        }
        if self.denoiser.temperature!=1.0 {
            return Err(ConfigError::Train("native neural-potential decode temperature must be 1".into()));
        }
        self.encoder.validate().map_err(|error| ConfigError::Encoder(error.to_string()))?;
        if self.encoder.max_tokens > dre_attention::ROTARY_MAX_TOKENS {
            return Err(ConfigError::Encoder(format!(
                "max_tokens {} exceeds the attention rotary table length {}",
                self.encoder.max_tokens, dre_attention::ROTARY_MAX_TOKENS
            )));
        }
        let check = |what, expected: usize, found: usize| {
            if expected == found { Ok(()) } else { Err(ConfigError::Mismatch { what, expected, found }) }
        };
        check("encoder vocabulary vs tokenizer", self.text.vocab_size, self.encoder.embedding.vocab_size)?;
        let rounds=if a5 {10}else{8};
        check("refinement rounds",rounds,self.denoiser.refinement_steps)?;
        check("maximum refinement rounds",rounds,self.denoiser.max_refinement_steps)?;
        let d = self.encoder.backbone.d_model;
        check("pair encoder width", d, self.pairs.hidden)?;
        check("baseline head width", d, self.baseline.hidden)?;
        check("denoiser width", d, self.denoiser.hidden)?;
        check("energy width", d, self.energy.hidden)?;
        if let Some(head)=&self.mention_head {
            check("mention source width",d,head.source_hidden)?;
            if head.max_width==0||head.span_chunk==0||head.byte_alternatives==0||head.scorer_width==0||head.width_embedding==0
                ||head.source_hidden!=head.heads*head.head_dim||!head.rho.is_finite()||head.rho<0.0||!head.score_threshold.is_finite() {
                return Err(ConfigError::Train("invalid mention head dimensions, density, threshold or measured maximum width".into()));
            }
        }
        let labels = self.ontology.labels.len();
        check("baseline head labels", labels, self.baseline.labels)?;
        check("denoiser labels", labels, self.denoiser.labels)?;
        check("energy labels", labels, self.energy.labels)?;
        self.ontology.ontology().map_err(|error| ConfigError::Ontology(error.to_string()))?;
        crate::schema_domain::validate_schemas(self).map_err(ConfigError::Ontology)?;
        let no_relation = self.ontology.no_relation_index().expect("checked by Ontology::new");
        check("NO_RELATION label index", no_relation, self.train.denoiser.no_relation_label)?;
        if self.denoiser.source_queries.minimum == 0 || self.denoiser.source_queries.density_numerator == 0
            || self.denoiser.source_queries.density_denominator == 0 {
            return Err(ConfigError::Train("source query minimum and density numerator/denominator must be positive".into()));
        }
        if self.train.pack_documents {
            let row = self.train.packed_row_tokens;
            if row < self.train.max_document_tokens || row > self.encoder.max_tokens {
                return Err(ConfigError::Train(format!(
                    "train.packed_row_tokens {row} must lie in [max_document_tokens {}, encoder.max_tokens {}]",
                    self.train.max_document_tokens, self.encoder.max_tokens
                )));
            }
        }
        if self.guidance.max_component_slots == 0 || self.guidance.max_assignments == 0
            || self.guidance.max_total_assignments == Some(0)
            || !self.guidance.energy_lambda.is_finite() || self.guidance.energy_lambda < 0.0 {
            return Err(ConfigError::Train("invalid guidance solver limits or energy scale".into()));
        }
        for (name, weight) in [("pointer", self.train.pointer_loss_weight), ("mention boundary", self.train.mention_boundary_loss_weight),
            ("mention head",self.train.mention_head_loss_weight),
            ("energy", self.train.energy_rank_weight), ("energy margin", self.train.energy_rank_margin),
            ("refinement compute", self.train.refinement_compute_weight),
            ("refinement action", self.train.refinement_action_loss_weight),
            ("refinement baseline", self.train.refinement_baseline_loss_weight)] {
            if !weight.is_finite() || weight < 0.0 { return Err(ConfigError::Train(format!("invalid {name} weight {weight}"))); }
        }
        for spec in &self.guidance.constraint_specs {
            spec.compile(&self.ontology.labels, no_relation).map_err(ConfigError::Ontology)?;
        }
        Ok(())
    }

    /// Inference and training refinement schedule (`K_diff`, `η`, `τ`, slot chunk).
    pub fn schedule(&self) -> DenoiseSchedule {
        DenoiseSchedule { slot_chunk: self.train.slot_chunk, ..self.denoiser.schedule() }
    }


    pub fn no_relation_label(&self) -> usize {
        self.train.denoiser.no_relation_label
    }

    /// Longest padded batch row of training and evaluation batches.
    pub fn row_tokens(&self) -> usize {
        if self.train.pack_documents { self.train.packed_row_tokens } else { self.train.max_document_tokens }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_documents_longer_than_attention_rotary_tables() {
        let mut config = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(), "0".repeat(64), 131072),
            OntologyConfig::synthetic(),
        );
        config.encoder.max_tokens = dre_attention::ROTARY_MAX_TOKENS;
        config.validate().unwrap();
        config.encoder.max_tokens += 1;
        assert!(matches!(config.validate(), Err(ConfigError::Encoder(_))));
    }

    #[test]
    fn historical_a4_configuration_is_import_only() {
        let text=include_str!("../tests/fixtures/exp004_a4_bundle_config.json");
        assert!(RelationExtractorConfig::from_bundle_json(text).unwrap_err().contains("--import-v6"));
        assert!(serde_json::from_str::<RelationExtractorConfig>(text).map_or(true,|config|config.validate().is_err()));
    }

    #[test]
    fn production_feature_config_round_trip_and_invariants() {
        let mut config = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.denoiser.refinement_steps,8);
        assert_eq!(config.denoiser.max_refinement_steps,8);
        let json = serde_json::to_string(&config).unwrap();
        let restored: RelationExtractorConfig = serde_json::from_str(&json).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.schedule().steps,8);
        for (rounds,maximum,what) in [(4,8,"refinement rounds"),(8,4,"maximum refinement rounds")] {
            let mut invalid=config.clone();
            invalid.denoiser.refinement_steps=rounds;
            invalid.denoiser.max_refinement_steps=maximum;
            assert!(matches!(invalid.validate(),Err(ConfigError::Mismatch {what:found,..}) if found==what));
        }
        config.energy.labels += 1;
        assert!(matches!(config.validate(),Err(ConfigError::Mismatch {what:"energy labels",..})));
    }

    #[test]
    fn exp004_source_query_configuration_round_trip_and_positive_inputs() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        config.denoiser.source_queries.minimum=64;
        config.denoiser.source_queries.density_numerator=1;
        config.denoiser.source_queries.density_denominator=16;
        let restored:RelationExtractorConfig=serde_json::from_str(&serde_json::to_string(&config).unwrap()).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.denoiser.source_queries.count(1025),65);
        config.denoiser.source_queries.density_denominator=0;
        assert!(matches!(config.validate(),Err(ConfigError::Train(_))));
    }

    #[test]
    fn exp004_normal_loading_rejects_legacy_architecture() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        config.validate().unwrap();
        config.model="legacy".into();
        assert!(matches!(config.validate(),Err(ConfigError::Train(message)) if message.contains("explicit EXP-004 import")));
    }

    #[test]
    fn exp004_learned_output_policy_is_required_and_exact_on_native_configs() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.learned_output_policy,LEARNED_OUTPUT_POLICY);
        let mut value=serde_json::to_value(&config).unwrap();
        value.as_object_mut().unwrap().remove("learned_output_policy");
        assert!(RelationExtractorConfig::from_bundle_json(&value.to_string()).is_err(),"old native architecture must not initialize new heads silently");
        config.learned_output_policy="learned_output_heads_v2".into();
        assert!(matches!(config.validate(),Err(ConfigError::Train(_))),"v2 checkpoints require explicit verified import");
        config.learned_output_policy="learned_output_heads_v3".into();
        assert!(matches!(config.validate(),Err(ConfigError::Train(_))),"v3 checkpoints require explicit verified import");
        config.learned_output_policy="pre_learned_outputs".into();
        assert!(matches!(config.validate(),Err(ConfigError::Train(_))));
        config.learned_output_policy=LEARNED_OUTPUT_POLICY.into();
        config.validate().unwrap();
    }

    #[test]
    fn commitment_and_proposal_policies_are_persisted_and_validated() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.train.refinement_compute_weight,0.01);
        assert_eq!(config.train.joint_weighting_policy,JOINT_WEIGHTING_POLICY);
        assert_eq!(config.train.proposal_rng_policy,PROPOSAL_RNG_POLICY);
        let restored:RelationExtractorConfig=serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
        restored.validate().unwrap();
        for weight in [-0.01,f64::NAN,f64::INFINITY] {
            config.train.refinement_compute_weight=weight;
            assert!(config.validate().is_err());
        }
        config.train.refinement_compute_weight=0.01;
        config.train.proposal_seed_policy="different".into();
        assert!(config.validate().is_err());
    }

    #[test]
    fn exp004_guidance_has_no_optional_hard_constraint_switch() {
        let expected=serde_json::to_value(GuidanceConfig::new()).unwrap();
        assert!(expected.get("constraints_enabled").is_none());
        for obsolete_value in [false,true] {
            let mut legacy=expected.clone();
            legacy["constraints_enabled"]=serde_json::Value::Bool(obsolete_value);
            let config:GuidanceConfig=serde_json::from_value(legacy).unwrap();
            assert_eq!(serde_json::to_value(config).unwrap(),expected);
        }
    }

    #[test]
    fn exp004_training_config_contains_only_active_refinement_controls() {
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),
            OntologyConfig::synthetic(),
        );
        config.validate().unwrap();
        let serialized=serde_json::to_value(&config).unwrap();
        for field in ["corruption","self_condition_temperature","self_condition_from_prior",
            "unroll_refinement","randomize_chain_length","refinement_chain_steps"] {
            assert!(serialized["train"]["denoiser"].get(field).is_none(),"retired field {field}");
        }
        assert!(serialized["train"].get("self_conditioning").is_none());
        assert!(serialized["train"].get("adaptive_refinement").is_none());
        let restored:RelationExtractorConfig=serde_json::from_value(serialized).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.schedule().steps,8);
        assert_eq!(restored.train.denoiser.detach_between_steps,config.train.denoiser.detach_between_steps);
        assert_eq!(restored.train.denoiser.no_relation_label,config.train.denoiser.no_relation_label);
    }

    #[test]
    fn circuit_configuration_rejects_other_state_counts() {
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        for states in [0,2,32,128] {
            let mut invalid=config.clone();invalid.denoiser.circuit_states=states;
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn native_bundle_rejects_retired_circuit_and_reranking_settings() {
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        for (section,field,value) in [("denoiser","circuit_leaf_bound",serde_json::json!(8.0)),
            ("guidance","energy_rerank_candidates",serde_json::json!(4))] {
            let mut historical=serde_json::to_value(&config).unwrap();
            historical[section][field]=value;
            let error=RelationExtractorConfig::from_bundle_json(&historical.to_string()).unwrap_err();
            assert!(error.contains(field),"{error}");
        }
    }

}


#[cfg(test)]
mod mentions_first_tests {
    use super::*;
    #[test]
    fn a5_config_round_trip_keeps_ten_round_metadata_and_a4_rollback_strict() {
        let a4=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture.model".into(),"a".repeat(64),32),OntologyConfig::synthetic());
        a4.validate().unwrap();assert_eq!(a4.schedule().steps,8);assert!(a4.mention_head.is_none());
        let mut a5=a4.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(7).with_rho(0.4),112_200_000).unwrap();
        a5.mentions_first.inventory=Some(serde_json::json!({"split":"train","tokenizer_sha256":"fixture","records":3}));
        let restored:RelationExtractorConfig=serde_json::from_str(&serde_json::to_string(&a5).unwrap()).unwrap();
        restored.validate().unwrap();assert_eq!(restored.schedule().steps,10);assert_eq!(restored.denoiser.max_refinement_steps,10);
        assert_eq!(restored.mentions_first.max_predicted_entities,Some(32));
        assert_eq!(restored.mentions_first.continuation_start_tokens,112_200_000);
        assert_eq!(restored.mentions_first.inventory,a5.mentions_first.inventory);
        assert_eq!(restored.mention_head.as_ref().unwrap().max_width,7);
        a5.learned_output_policy="learned_output_heads_v5".into();assert!(a5.validate().is_err());
        let mut incompatible=a4.clone();incompatible.encoder=a4.encoder.grow_a4().unwrap();
        assert!(incompatible.validate().is_err(),"a depth-grown encoder cannot silently load as native A4");
        assert_eq!(a4.learned_output_policy,LEARNED_OUTPUT_POLICY);assert_eq!(a4.schedule().steps,8);
        assert!(a4.encoder.backbone.block_configs.is_none());
        let mut invalid=a4.clone();invalid.mentions_first.max_predicted_entities=Some(32);
        assert!(invalid.validate().is_err());
        let mut invalid=restored;invalid.mentions_first.max_predicted_entities=Some(31);
        assert!(invalid.validate().is_err());
    }
}

#[cfg(test)]
mod schema_release_tests {
    use super::*;

    #[test]
    fn native_release_requires_schema_and_action_training_identities() {
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("unused.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
        let value=serde_json::to_value(&config).unwrap();
        RelationExtractorConfig::from_bundle_json(&value.to_string()).unwrap();
        for key in ["schema_policy","output_schemas","default_output_schema"] {
            let mut missing=value.clone();missing.as_object_mut().unwrap().remove(key);
            assert!(RelationExtractorConfig::from_bundle_json(&missing.to_string()).is_err(),"missing {key}");
        }
        for key in ["refinement_compute_weight","refinement_action_loss_weight","refinement_baseline_loss_weight"] {
            let mut missing=value.clone();missing["train"].as_object_mut().unwrap().remove(key);
            assert!(RelationExtractorConfig::from_bundle_json(&missing.to_string()).is_err(),"missing {key}");
        }
        for key in ["prior_on","schedule_on","entity_bank_on"] {
            assert!(value["mentions_first"].get(key).is_none(),"retired selector {key}");
            let mut retired=value.clone();retired["mentions_first"][key]=true.into();
            assert!(RelationExtractorConfig::from_bundle_json(&retired.to_string()).unwrap_err().contains("retired"));
        }
        let mut retired=value.clone();retired["train"]["commitment_threshold"]=0.05.into();
        assert!(RelationExtractorConfig::from_bundle_json(&retired.to_string()).unwrap_err().contains("retired"));
        for policy in ["learned_output_heads_v6","learned_output_heads_v7","learned_output_heads_v8"] {
            let mut historical=value.clone();historical["learned_output_policy"]=policy.into();
            let error=RelationExtractorConfig::from_bundle_json(&historical.to_string()).unwrap_err();
            assert!(error.contains("--import-v6"),"{error}");
        }
    }

    #[test]
    fn native_config_rejects_v8_model_and_action_objective() {
        let diagnostic=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("unused.model".into(),"0".repeat(64),32),OntologyConfig::synthetic());
        let a5=diagnostic.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(7),103_324_130).unwrap();
        for config in [diagnostic,a5] {
            let value=serde_json::to_value(&config).unwrap();
            let mut old_model=value.clone();
            old_model["model"]=config.model.replace("_v9","_v8").into();
            assert!(RelationExtractorConfig::from_bundle_json(&old_model.to_string()).is_err());
            let mut old_objective=value;
            old_objective["train"]["commitment_policy"]="learned_refinement_actions_detached_document_mean_v2".into();
            assert!(RelationExtractorConfig::from_bundle_json(&old_objective.to_string()).unwrap_err().contains("commitment"));
        }
    }

    #[test]
    fn native_schema_rejects_foreign_members_even_when_the_suffix_matches() {
        let mut config=RelationExtractorConfig::for_tokenizer(TextConfig::new("unused.model".into(),"0".repeat(64),32),
            OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:country".into(),"sredfm:country".into()],"NO_RELATION".into()));
        let foreign=config.output_schemas.iter().find(|schema|schema.id=="sredfm").unwrap().labels[1].clone();
        config.output_schemas.iter_mut().find(|schema|schema.id=="redfm").unwrap().labels.push(foreign);
        assert!(config.validate().unwrap_err().to_string().contains("foreign label"));
    }
}
