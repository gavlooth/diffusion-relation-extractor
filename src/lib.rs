//! Source-anchored extraction with one whole-triplet diffusion model.
pub mod config;
pub mod data;
pub mod eval;
pub mod extract;
pub mod guidance;
pub mod memory;
pub mod ontology;
pub mod schema_domain;
pub mod model;
pub mod text;
pub mod train;
pub mod settings;

#[cfg(test)]mod test_support;
#[cfg(test)]mod fusion_drop_tests;
pub use config::{GuidanceConfig,OntologyConfig,OptimizerConfig,RelationExtractorConfig,TextConfig,TrainConfig};
pub use ontology::RelationDefinition;
pub use extract::{EntityMentions,EntityMentionsFile,ExtractError,Extraction,ExtractionMode,Extractor,SpanInput,StepCheck};
pub use model::RelationExtractor;
pub use train::checkpoint_bundle::{Bundle,BundleManifest,TokenizerFiles,load_bundle,save_bundle};
#[cfg(test)]pub use train::production_gradient::fixture_tokenizer_config;
