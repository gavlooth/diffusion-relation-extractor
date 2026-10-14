//! Multilingual diffusion relation extractor: model assembly, real and synthetic training data, training loops,
//! checkpoint bundles and source-anchored inference (spec §6, §8, §9, §13; PLAN M5, M8, M9, M12).
//!
//! * [`config`]: one configuration tree mirroring spec §13, saved with every checkpoint.
//! * [`model`]: encoder, pair/baseline heads, source-span proposer, pointer denoiser and graph energy.
//! * [`train`]: streaming production shards and synthetic regression documents, multilingual sampling/bucketing,
//!   document-separated packing, resumable phase-1/phase-2 training, and atomic latest/best checkpoint bundles.
//! * [`eval`]: native relation F1, paired fixed/adaptive refinement reports and post-hoc confidence calibration.
//! * [`extract`]: immutable raw bytes with provided/proposed entities or masked span pointers → spec §9 JSON.
//! * [`guidance`]: shared graph-energy ranking, optional gradient correction and exact ontology constraints.

pub mod config;
pub mod data;
pub mod eval;
pub mod extract;
pub mod guidance;
pub mod memory;
pub mod model;
pub mod text;
pub mod train;

pub use config::{GuidanceConfig, OntologyConfig, OptimizerConfig, RelationExtractorConfig, SamplingConfig, TextConfig, TrainConfig};
pub use extract::{EntityMentions, EntityMentionsFile, ExtractError, Extraction, ExtractionMode, Extractor, SpanInput, StepCheck};
pub use model::RelationExtractor;
pub use train::checkpoint_bundle::{Bundle, BundleManifest, TokenizerFiles, load_bundle, save_bundle};
pub use train::training_loop::{Phase, TrainOptions, TrainReport, fixture_tokenizer_config, train};
