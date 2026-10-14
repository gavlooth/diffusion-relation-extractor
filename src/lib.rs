//! Multilingual diffusion relation extractor: model assembly, synthetic training data, the training loop,
//! checkpoint bundles and source-anchored inference (spec §6, §8, §9, §13; PLAN M5, M8, M9, M12).
//!
//! * [`config`]: one configuration tree mirroring spec §13, saved with every checkpoint.
//! * [`model`]: [`RelationExtractor`] = encoder + pair encoder + baseline head + annotation denoiser.
//! * [`train`]: synthetic multilingual documents, temperature-balanced sampling with bucketing, batches, the
//!   phase-1/phase-2 training loop and the checkpoint bundle.
//! * [`eval`]: relation F1 excluding `NO_RELATION`, per language.
//! * [`extract`]: raw bytes + entity mentions → spec §9 JSON, with source/id checks after every denoising step.

pub mod config;
pub mod eval;
pub mod extract;
pub mod memory;
pub mod model;
pub mod text;
pub mod train;

pub use config::{OntologyConfig, OptimizerConfig, RelationExtractorConfig, SamplingConfig, TextConfig, TrainConfig};
pub use extract::{EntityMentions, EntityMentionsFile, ExtractError, Extraction, Extractor, SpanInput, StepCheck};
pub use model::RelationExtractor;
pub use train::checkpoint_bundle::{Bundle, BundleManifest, TokenizerFiles, load_bundle, save_bundle};
pub use train::training_loop::{Phase, TrainOptions, TrainReport, fixture_tokenizer_config, train};
