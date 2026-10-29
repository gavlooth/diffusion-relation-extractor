//! Multilingual diffusion relation extractor: model assembly, real and synthetic training data, training loops,
//! checkpoint bundles and source-anchored inference (spec §6, §8, §9, §13; PLAN M5, M8, M9, M12).
//!
//! * [`config`]: one configuration tree mirroring spec §13, saved with every checkpoint.
//! * [`model`]: encoder, fixed pair/baseline heads, source boundary denoiser and learned output heads.
//! * [`train`]: streaming production shards and synthetic regression documents, multilingual sampling/bucketing,
//!   document-separated packing, resumable phase-1/phase-2 training, and atomic latest/best checkpoint bundles.
//! * [`eval`]: strict native metrics, paired document-bootstrap comparisons, proposed per-round curves,
//!   retained-answer acceptance and action-outcome statistics, and separate relation-temperature tools.
//! * [`extract`]: immutable source bytes with observed or learned mention boundaries → spec §9 JSON.
//! * [`guidance`]: shared graph-energy ranking, optional gradient correction and exact ontology constraints.

pub mod config;
pub mod data;
pub mod eval;
pub mod extract;
pub mod guidance;
pub mod learned_output;
pub mod memory;
pub mod mentions_first;
pub mod mention_selection;
pub mod output_selection;
mod proposal_identity;
pub mod schema_domain;
pub mod model;
pub mod text;
pub mod train;

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod fusion_drop_tests;

pub use config::{GuidanceConfig, OntologyConfig, OptimizerConfig, RelationExtractorConfig, SamplingConfig, TextConfig, TrainConfig};
pub use extract::{EntityMentions, EntityMentionsFile, ExtractError, Extraction, ExtractionMode, Extractor, SpanInput, StepCheck};
pub use model::RelationExtractor;
pub use train::checkpoint_bundle::{Bundle, BundleManifest, TokenizerFiles, load_bundle, save_bundle};
pub use train::training_loop::{Phase, TrainOptions, TrainReport, fixture_tokenizer_config, train};
pub use train::production_import::{KronImportReport, import_v9_bundle};
