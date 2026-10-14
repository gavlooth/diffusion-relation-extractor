//! One configuration tree for the whole extractor, mirroring spec §13 (`text`, `backbone`, `denoiser`, `train`)
//! plus the ontology. It is saved as `config.json` in every checkpoint bundle, so a bundle alone rebuilds the
//! model, the label order, the corruption schedule and the training settings that produced it (spec §8.3).

use std::fmt;

use burn::prelude::*;
use dre_encoder::{EncoderConfig, FactorizedEmbeddingConfig};
use dre_relations::{
    AnnotationDenoiserConfig, BaselineHeadConfig, DenoiseSchedule, DenoiserTrainingConfig, PairEncoderConfig,
    SelfConditioningConfig, SpanProposerConfig, RefinementPolicy, AdaptiveConfig,
};
use dre_relations::energy_guidance::EnergyGuidanceConfig;
use dre_text::{Ontology, OverlayError};

/// Relation labels of the synthetic task, `NO_RELATION` first (label index 0).
pub const SYNTHETIC_LABELS: [&str; 5] = ["NO_RELATION", "FOUNDED", "BORN_IN", "WORKS_FOR", "LOCATED_IN"];
pub const NO_RELATION: &str = "NO_RELATION";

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
    #[config(default = true)]
    pub constraints_enabled: bool,
    #[config(default = "crate::guidance::builtin_constraint_specs()")]
    pub constraint_specs: Vec<dre_relations::factor_constraints::OntologyConstraints>,
    #[config(default = 10)]
    pub max_component_slots: usize,
    #[config(default = 1_000_000)]
    pub max_assignments: usize,
}

/// spec §13 `train` plus the run settings saved with each bundle.
#[derive(Config, Debug)]
pub struct TrainConfig {
    #[config(default = "OptimizerConfig::new()")]
    pub optimizer: OptimizerConfig,
    #[config(default = "SamplingConfig::new()")]
    pub sampling: SamplingConfig,
    /// Corruption of annotation fields, evidence loss weight, `NO_RELATION` weight (spec §8.1).
    #[config(default = "DenoiserTrainingConfig::new(dre_relations::CorruptionConfig::new())")]
    pub denoiser: DenoiserTrainingConfig,
    /// Train categorical subject/object pointers in addition to relation/evidence fields.
    #[config(default = true)]
    pub masked_pointer_training: bool,
    #[config(default = 1.0)]
    pub pointer_loss_weight: f64,
    #[config(default = 1.0)]
    pub span_loss_weight: f64,
    #[config(default = 0.1)]
    pub energy_rank_weight: f64,
    #[config(default = 1.0)]
    pub energy_rank_margin: f64,
    /// Fixed remains selected until the native held-out adaptive stopping gate passes.
    #[config(default = false)]
    pub adaptive_refinement: bool,
    /// Self-conditioned fraction: 0 until the loss plateaus, then a linear ramp (spec §8.1).
    #[config(
        default = "SelfConditioningConfig::new().with_final_fraction(0.5).with_window(25).with_ramp_steps(100)"
    )]
    pub self_conditioning: SelfConditioningConfig,
    /// Seed of parameter initialization.
    #[config(default = 17)]
    pub model_seed: u64,
    /// Seed of the synthetic training corpus.
    #[config(default = 1)]
    pub data_seed: u64,
    /// Seed of the held-out synthetic split.
    #[config(default = 2)]
    pub heldout_seed: u64,
    /// Seed of batch sampling, annotation corruption and self-conditioning draws.
    #[config(default = 3)]
    pub sampling_seed: u64,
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
    #[config(default = "SpanProposerConfig::new()")]
    pub span_proposer: SpanProposerConfig,
    #[config(default = "EnergyGuidanceConfig::new(512, 5)")]
    pub energy: EnergyGuidanceConfig,
    #[config(default = "GuidanceConfig::new()")]
    pub guidance: GuidanceConfig,
    #[config(default = "\"multilingual_diffusion_relation_extractor_v1_1_agent_locked\".to_string()")]
    pub model: String,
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
    /// Spec §13 dimensions with the vocabulary size of the given tokenizer and the given ontology.
    pub fn for_tokenizer(text: TextConfig, ontology: OntologyConfig) -> Self {
        let labels = ontology.labels.len();
        let no_relation = ontology.no_relation_index().unwrap_or(0);
        let encoder = EncoderConfig::new()
            .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(text.vocab_size));
        let train = TrainConfig::new().with_denoiser(
            DenoiserTrainingConfig::new(dre_relations::CorruptionConfig::new()).with_no_relation_label(no_relation),
        );
        Self::new(
            text,
            ontology,
            encoder,
            PairEncoderConfig::new(),
            BaselineHeadConfig::new().with_labels(labels),
            AnnotationDenoiserConfig::new().with_labels(labels),
            train,
        ).with_energy(EnergyGuidanceConfig::new(512, labels))
    }

    /// Checks that every section agrees on widths, vocabulary and label count.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.encoder.validate().map_err(|error| ConfigError::Encoder(error.to_string()))?;
        let check = |what, expected: usize, found: usize| {
            if expected == found { Ok(()) } else { Err(ConfigError::Mismatch { what, expected, found }) }
        };
        check("encoder vocabulary vs tokenizer", self.text.vocab_size, self.encoder.embedding.vocab_size)?;
        let d = self.encoder.backbone.d_model;
        check("pair encoder width", d, self.pairs.hidden)?;
        check("baseline head width", d, self.baseline.hidden)?;
        check("denoiser width", d, self.denoiser.hidden)?;
        check("span proposer width", d, self.span_proposer.hidden)?;
        check("energy width", d, self.energy.hidden)?;
        if self.span_proposer.entity_types > 0 {
            check("proposer vs pair entity types", self.pairs.entity_types, self.span_proposer.entity_types)?;
        }
        let labels = self.ontology.labels.len();
        check("baseline head labels", labels, self.baseline.labels)?;
        check("denoiser labels", labels, self.denoiser.labels)?;
        check("energy labels", labels, self.energy.labels)?;
        self.ontology.ontology().map_err(|error| ConfigError::Ontology(error.to_string()))?;
        let no_relation = self.ontology.no_relation_index().expect("checked by Ontology::new");
        check("NO_RELATION label index", no_relation, self.train.denoiser.no_relation_label)?;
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
            || !self.guidance.energy_lambda.is_finite() || self.guidance.energy_lambda < 0.0 {
            return Err(ConfigError::Train("invalid guidance candidates, solver limits or energy scale".into()));
        }
        for (name, weight) in [("pointer", self.train.pointer_loss_weight), ("span", self.train.span_loss_weight),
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

    pub fn refinement_policy(&self) -> RefinementPolicy {
        if self.train.adaptive_refinement { RefinementPolicy::Adaptive(AdaptiveConfig::default()) }
        else { RefinementPolicy::Fixed }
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
    fn production_feature_config_round_trip_and_invariants() {
        let mut config = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("tokenizer.model".into(),"0".repeat(64),131072),OntologyConfig::synthetic());
        assert_eq!(config.refinement_policy(),RefinementPolicy::Fixed);
        config.train.adaptive_refinement = true;
        let json = serde_json::to_string(&config).unwrap();
        let restored: RelationExtractorConfig = serde_json::from_str(&json).unwrap();
        restored.validate().unwrap();
        assert!(matches!(restored.refinement_policy(),RefinementPolicy::Adaptive(_)));
        config.span_proposer.entity_types = config.pairs.entity_types + 1;
        assert!(matches!(config.validate(),Err(ConfigError::Mismatch {what:"proposer vs pair entity types",..})));
        config.span_proposer.entity_types = 0;
        config.energy.labels += 1;
        assert!(matches!(config.validate(),Err(ConfigError::Mismatch {what:"energy labels",..})));
    }
}
