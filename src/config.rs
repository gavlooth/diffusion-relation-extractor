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
/// Native bundles contain the joint annotation circuit, retained-answer refinement and learned output heads.
pub const LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v4";
pub const A5_LEARNED_OUTPUT_POLICY: &str = "learned_output_heads_v5";
pub const A5_MODEL: &str = "multilingual_diffusion_relation_extractor_exp004_a5";

/// Recorded mentions-first computation. Legacy A4 bundles have all three flags off.
#[derive(Config, Debug)]
pub struct MentionFirstConfig {
    #[config(default = false)]
    pub prior_on: bool,
    #[config(default = false)]
    pub schedule_on: bool,
    #[config(default = false)]
    pub entity_bank_on: bool,
    /// A5 keeps this many linked predicted entities per document; provided and gold banks are unchanged.
    #[config(default = "None")]
    pub max_predicted_entities: Option<usize>,
    #[config(default = 0)]
    pub continuation_start_tokens: u64,
    /// Training-only width/density measurements and exact data/tokenizer identities.
    #[config(default = "None")]
    pub inventory: Option<serde_json::Value>,
}
/// Exact indexing contract for the independent, replayable refinement exploration stream.
pub const REFINEMENT_EXPLORATION_SEED_CONTRACT: &str = "update_example_document_slot_round_field_v1";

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
    /// Official Lngram code rule (`build_lngram_optimizer_param_groups` in zyaaa-ux/Lngram @ `50a5d57`): the n-gram
    /// tables train at [`LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER`] × the learning rate with weight decay
    /// [`LNGRAM_TABLE_WEIGHT_DECAY`] in a second parameter group. Off by default: the spec §8.3 single group
    /// (decay 0.05 on every parameter) applies.
    #[config(default = false)]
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
    #[config(default = 4)]
    pub energy_rerank_candidates: usize,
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
    /// Joint annotation likelihood correction, averaged over refinement calls and documents.
    #[config(default = 1.0)]
    pub coupling_loss_weight: f64,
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
    /// Independent policy-action flip probability; zero enables deterministic greedy training.
    #[config(default = 0.05)]
    pub refinement_exploration_probability: f64,
    /// Seed of the independent outcome-training action stream.
    #[config(default = 4)]
    pub refinement_exploration_seed: u64,
    #[config(default = "REFINEMENT_EXPLORATION_SEED_CONTRACT.to_string()")]
    pub refinement_exploration_seed_contract: String,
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
    #[config(default = "\"multilingual_diffusion_relation_extractor_exp004\".to_string()")]
    pub model: String,
    #[config(default = "LEARNED_OUTPUT_POLICY.to_string()")]
    pub learned_output_policy: String,
    #[config(default = "None")]
    pub mention_head: Option<dre_relations::mention_head::MentionHeadConfig>,
    #[config(default = "MentionFirstConfig::new()")]
    pub mentions_first: MentionFirstConfig,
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

impl RelationExtractorConfig {
    pub fn is_a5(&self)->bool {
        self.model==A5_MODEL
    }

    /// Parses a bundle `config.json`. A4 bundles saved before A5 have no `mentions_first` section and no
    /// `train.mention_head_loss_weight`; A4 has no mention head or mentions-first chain, so only those two absent
    /// fields receive their switched-off and unused values. Every other field, and every A5 field, stays required.
    pub fn from_bundle_json(text:&str)->Result<Self,String> {
        let mut value:serde_json::Value=serde_json::from_str(text).map_err(|error|error.to_string())?;
        let object=value.as_object_mut().ok_or("bundle config is not a JSON object")?;
        if object.get("learned_output_policy").and_then(serde_json::Value::as_str)==Some(LEARNED_OUTPUT_POLICY) {
            object.entry("mentions_first").or_insert_with(||serde_json::to_value(MentionFirstConfig::new()).expect("config serializes"));
            if let Some(train)=object.get_mut("train").and_then(serde_json::Value::as_object_mut) {
                train.entry("mention_head_loss_weight").or_insert(TrainConfig::new().mention_head_loss_weight.into());
            }
        }
        serde_json::from_value(value).map_err(|error|error.to_string())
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
        next.learned_output_policy=A5_LEARNED_OUTPUT_POLICY.into();
        next.mention_head=Some(mention);
        next.mentions_first=MentionFirstConfig::new().with_prior_on(true).with_schedule_on(true)
            .with_entity_bank_on(true).with_max_predicted_entities(Some(32)).with_continuation_start_tokens(continuation_start_tokens);
        next.validate()?;
        Ok(next)
    }

    /// Spec §13 dimensions with the vocabulary size of the given tokenizer and the given ontology.
    pub fn for_tokenizer(text: TextConfig, ontology: OntologyConfig) -> Self {
        let labels = ontology.labels.len();
        let no_relation = ontology.no_relation_index().unwrap_or(0);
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
    }

    /// Checks that every section agrees on widths, vocabulary and label count.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let a5=self.is_a5();
        if !a5&&self.model != "multilingual_diffusion_relation_extractor_exp004" {
            return Err(ConfigError::Train("legacy architecture requires the explicit EXP-004 import operation".into()));
        }
        let expected_policy=if a5 {A5_LEARNED_OUTPUT_POLICY}else{LEARNED_OUTPUT_POLICY};
        if self.learned_output_policy != expected_policy {
            return Err(ConfigError::Train("checkpoint policy does not match its declared architecture".into()));
        }
        if a5!=self.mention_head.is_some() {
            return Err(ConfigError::Train("A5 requires a mention head; A4 must not contain one".into()));
        }
        if !a5&&(self.mentions_first.prior_on||self.mentions_first.schedule_on||self.mentions_first.entity_bank_on) {
            return Err(ConfigError::Train("mentions-first flags require an explicit A5 import".into()));
        }
        if a5 && !(self.mentions_first.prior_on && self.mentions_first.schedule_on && self.mentions_first.entity_bank_on) {
            return Err(ConfigError::Train("A5 requires the mention prior, span-first schedule and predicted entity bank".into()));
        }
        if self.mentions_first.max_predicted_entities != if a5 {Some(32)} else {None} {
            return Err(ConfigError::Train("A5 requires max_predicted_entities = 32; A4 requires None".into()));
        }
        let grown=self.encoder.backbone.block_configs.as_ref().is_some_and(|blocks|blocks.len()==20);
        if a5!=grown {
            return Err(ConfigError::Encoder("the A4/A5 identifier must match the recorded fifteen/twenty-block layout".into()));
        }
        let probability=self.train.refinement_exploration_probability;
        if !probability.is_finite() || !(0.0..=0.5).contains(&probability) {
            return Err(ConfigError::Train("refinement exploration probability must be finite and in [0, 0.5]".into()));
        }
        if self.train.refinement_exploration_seed_contract != REFINEMENT_EXPLORATION_SEED_CONTRACT {
            return Err(ConfigError::Train("unsupported refinement exploration seed contract".into()));
        }
        if self.denoiser.circuit_states == 0 || !self.denoiser.circuit_leaf_bound.is_finite()
            || self.denoiser.circuit_leaf_bound <= 0.0 || self.denoiser.circuit_leaf_bound > 8.0 {
            return Err(ConfigError::Train("circuit states must be positive and the leaf bound in (0, 8] for FP32 normalizers".into()));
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
        if !(2..=8).contains(&self.guidance.energy_rerank_candidates)
            || self.guidance.max_component_slots == 0 || self.guidance.max_assignments == 0
            || self.guidance.max_total_assignments == Some(0)
            || !self.guidance.energy_lambda.is_finite() || self.guidance.energy_lambda < 0.0 {
            return Err(ConfigError::Train("invalid guidance candidates, solver limits or energy scale".into()));
        }
        for (name, weight) in [("pointer", self.train.pointer_loss_weight), ("mention boundary", self.train.mention_boundary_loss_weight),
            ("mention head",self.train.mention_head_loss_weight),
            ("coupling", self.train.coupling_loss_weight),
            ("energy", self.train.energy_rank_weight), ("energy margin", self.train.energy_rank_margin)] {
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
    fn a4_bundle_config_saved_before_a5_loads_as_a4_and_a5_fields_stay_required() {
        // Production A4 config.json with its ontology-constraint rule lists shortened.
        let text=include_str!("../tests/fixtures/exp004_a4_bundle_config.json");
        let config=RelationExtractorConfig::from_bundle_json(text).unwrap();
        config.validate().unwrap();
        assert!(!config.is_a5());
        assert!(config.mention_head.is_none());
        assert!(!(config.mentions_first.prior_on||config.mentions_first.schedule_on||config.mentions_first.entity_bank_on));
        assert_eq!(config.schedule().steps,8);
        let mention=dre_relations::mention_head::MentionHeadConfig::new(8);
        let grown=config.grow_a4(mention,97_268_124).unwrap();
        let restored=RelationExtractorConfig::from_bundle_json(&serde_json::to_string(&grown).unwrap()).unwrap();
        restored.validate().unwrap();
        assert!(restored.is_a5());
        let mut missing:serde_json::Value=serde_json::to_value(&grown).unwrap();
        missing.as_object_mut().unwrap().remove("mentions_first");
        assert!(RelationExtractorConfig::from_bundle_json(&missing.to_string()).is_err(),"A5 must record its chain");
        let mut missing:serde_json::Value=serde_json::to_value(&grown).unwrap();
        missing["train"].as_object_mut().unwrap().remove("mention_head_loss_weight");
        assert!(RelationExtractorConfig::from_bundle_json(&missing.to_string()).is_err(),"A5 must record its mention loss weight");
        let mut missing:serde_json::Value=serde_json::to_value(&grown).unwrap();
        missing["mentions_first"].as_object_mut().unwrap().remove("max_predicted_entities");
        assert!(RelationExtractorConfig::from_bundle_json(&missing.to_string()).unwrap().validate().is_err(),
            "A5 without the recorded predicted-entity cap must be rejected");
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
        assert!(serde_json::from_value::<RelationExtractorConfig>(value).is_err(),"old native architecture must not initialize new heads silently");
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
    fn refinement_exploration_is_persisted_and_validated() {
        let mut config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.train.refinement_exploration_probability,0.05);
        assert_eq!(config.train.refinement_exploration_seed_contract,REFINEMENT_EXPLORATION_SEED_CONTRACT);
        config.train.refinement_exploration_seed=123456;
        for probability in [0.0,0.05,0.5] {
            config.train.refinement_exploration_probability=probability;
            let restored:RelationExtractorConfig=serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
            restored.validate().unwrap();
            assert_eq!(restored.train.refinement_exploration_probability,probability);
            assert_eq!(restored.train.refinement_exploration_seed,123456);
            assert_eq!(restored.train.refinement_exploration_seed_contract,REFINEMENT_EXPLORATION_SEED_CONTRACT);
        }
        for probability in [-0.01,0.50001,f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
            config.train.refinement_exploration_probability=probability;
            assert!(matches!(config.validate(),Err(ConfigError::Train(_))));
        }
        config.train.refinement_exploration_probability=0.05;
        config.train.refinement_exploration_seed_contract="different".into();
        assert!(matches!(config.validate(),Err(ConfigError::Train(_))));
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
    fn circuit_configuration_defaults_round_trip_and_rejects_invalid_values() {
        let config=RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.denoiser.circuit_states,32);
        assert_eq!(config.denoiser.circuit_leaf_bound,8.0);
        assert_eq!(config.train.coupling_loss_weight,1.0);
        let restored:RelationExtractorConfig=serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.denoiser.circuit_states,32);
        assert_eq!(restored.denoiser.circuit_leaf_bound,8.0);
        assert_eq!(restored.train.coupling_loss_weight,1.0);
        let mut invalid=config.clone();invalid.denoiser.circuit_states=0;
        assert!(invalid.validate().is_err());
        for value in [0.0,-1.0,f64::NAN,f64::INFINITY] {
            let mut invalid=config.clone();invalid.denoiser.circuit_leaf_bound=value;
            assert!(invalid.validate().is_err());
        }
        for value in [-1.0,f64::NAN,f64::INFINITY] {
            let mut invalid=config.clone();invalid.train.coupling_loss_weight=value;
            assert!(invalid.validate().is_err());
        }
        let mut disabled=config;disabled.train.coupling_loss_weight=0.0;
        disabled.validate().unwrap();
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
        assert!(restored.mentions_first.prior_on&&restored.mentions_first.schedule_on&&restored.mentions_first.entity_bank_on);
        assert_eq!(restored.mentions_first.max_predicted_entities,Some(32));
        assert_eq!(restored.mentions_first.continuation_start_tokens,112_200_000);
        assert_eq!(restored.mentions_first.inventory,a5.mentions_first.inventory);
        assert_eq!(restored.mention_head.as_ref().unwrap().max_width,7);
        a5.learned_output_policy=LEARNED_OUTPUT_POLICY.into();assert!(a5.validate().is_err());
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
