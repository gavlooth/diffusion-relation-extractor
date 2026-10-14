//! Checkpoint bundle (spec §8.3, PLAN M5): everything needed to rebuild the model and reproduce its inputs.
//!
//! ```text
//! <dir>/config.json      RelationExtractorConfig: dimensions, ontology + label order + version, corruption
//!                        schedule, self-conditioning schedule, optimizer, sampling, seeds, precision
//! <dir>/model.bpk        Burnpack weights
//! <dir>/<name>.model     exact SentencePiece model copy
//! <dir>/tokenizer.json   TokenizerConfig: model file, vocab size, model + vocab sha256, specials, spm flags
//! <dir>/manifest.json    phase, optimizer steps, relation prior, ablation switches, sha256 of every file above
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use burn::config::Config;
use burn::module::Module;
use burn::prelude::Device;
use burn::store::{BurnpackStore, ModuleSnapshot};
use dre_text::source::sha256_hex;
use dre_text::{SentencePieceTokenizer, TokenizerConfig, TokenizerError};
use serde::{Deserialize, Serialize};

use crate::config::RelationExtractorConfig;
use crate::model::RelationExtractor;

pub const BUNDLE_FORMAT: &str = "dre-checkpoint-bundle-1";
pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "model.bpk";
pub const TOKENIZER_CONFIG_FILE: &str = "tokenizer.json";
pub const MANIFEST_FILE: &str = "manifest.json";

#[derive(Debug)]
pub enum BundleError {
    Io(PathBuf, String),
    Json(PathBuf, String),
    Config(String),
    Tokenizer(TokenizerError),
    Checksum { file: String, expected: String, actual: String },
    Weights(String),
    Format(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Json(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Config(error) => write!(f, "config: {error}"),
            Self::Tokenizer(error) => write!(f, "tokenizer: {error:?}"),
            Self::Checksum { file, expected, actual } => {
                write!(f, "{file}: sha256 {actual} differs from the manifest's {expected}")
            }
            Self::Weights(error) => write!(f, "weights: {error}"),
            Self::Format(error) => write!(f, "bundle format: {error}"),
        }
    }
}

impl std::error::Error for BundleError {}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> BundleError + '_ {
    move |error| BundleError::Io(path.to_owned(), error.to_string())
}

/// The tokenizer model bytes and their config, as copied into a bundle.
#[derive(Debug, Clone)]
pub struct TokenizerFiles {
    pub config: TokenizerConfig,
    pub model_bytes: Vec<u8>,
}

impl TokenizerFiles {
    /// Reads a tokenizer config and its model; the model must match the config's checksums.
    pub fn read(config_path: &Path) -> Result<(Self, SentencePieceTokenizer), BundleError> {
        let (tokenizer, config) = SentencePieceTokenizer::load(config_path).map_err(BundleError::Tokenizer)?;
        let model_path = config_path.parent().unwrap_or(Path::new(".")).join(&config.model_file);
        let model_bytes = std::fs::read(&model_path).map_err(io(&model_path))?;
        Ok((Self { config, model_bytes }, tokenizer))
    }

    /// File name of the model inside a bundle.
    pub fn model_file_name(&self) -> String {
        Path::new(&self.config.model_file)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "tokenizer.model".to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChecksum {
    pub file: String,
    pub sha256: String,
}

/// Bundle facts that are not configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub format: String,
    /// 0 = initialized, not trained; 1 = encoder + baseline head trained; 2 = denoiser trained on top.
    pub phase: u8,
    /// Optimizer steps of the run that wrote the bundle.
    pub optimizer_steps: usize,
    /// Optimizer step at which the self-conditioning convergence criterion held (phase 2), if it did.
    pub self_conditioning_converged_at: Option<usize>,
    /// Initial relation distribution of masked predicate fields at inference.
    pub relation_prior: String,
    pub ablation_switches: BTreeMap<String, String>,
    pub files: Vec<FileChecksum>,
}

/// Training state written into the manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleState {
    pub phase: u8,
    pub optimizer_steps: usize,
    pub self_conditioning_converged_at: Option<usize>,
}

fn ablation_switches(config: &RelationExtractorConfig) -> BTreeMap<String, String> {
    let packing = if config.train.pack_documents {
        format!("packed rows of {} tokens", config.train.packed_row_tokens)
    } else {
        "one document per row".to_string()
    };
    [
        ("entity_mode", "provided/proposed/masked_pointer"),
        ("masked_pointer_fields", if config.train.masked_pointer_training { "trained" } else { "disabled" }),
        ("energy_guidance", if config.guidance.energy_enabled { "trained_rank_and_inference" } else { "disabled" }),
        ("exact_constraints", if config.guidance.constraints_enabled { "embedded_ontology_definitions" } else { "disabled" }),
        ("graph_neighbor_limit", "none (PLAN M9: waits for a coverage measurement)"),
        ("confidence_adaptive_updates", if config.train.adaptive_refinement { "adaptive_rates_full_chain_training_inference_stopping" } else { "fixed" }),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .chain([("packing".to_string(), packing)])
    .collect()
}

pub(crate) fn checksum(path: &Path) -> Result<String, BundleError> {
    use std::io::Read;
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path).map_err(io(path))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(io(path))?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Ok(sha256_hex(&hash.finalize().into()))
}

/// Writes a bundle into `dir` (created if needed; existing bundle files are replaced).
pub fn save_bundle(
    dir: &Path,
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    tokenizer: &TokenizerFiles,
    state: BundleState,
) -> Result<BundleManifest, BundleError> {
    std::fs::create_dir_all(dir).map_err(io(dir))?;
    // A calibration belongs to exact weight bytes, never to a reused directory name.
    for name in ["calibration.json", "calibration_report.json"] {
        let path = dir.join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => {},
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(io(&path)(error)),
        }
    }
    let config_path = dir.join(CONFIG_FILE);
    config.save(&config_path).map_err(io(&config_path))?;

    let weights_path = dir.join(WEIGHTS_FILE);
    let mut store = BurnpackStore::from_file(&weights_path).overwrite(true);
    model.valid().save_into(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;

    let model_name = tokenizer.model_file_name();
    let model_path = dir.join(&model_name);
    std::fs::write(&model_path, &tokenizer.model_bytes).map_err(io(&model_path))?;
    let tokenizer_config = TokenizerConfig { model_file: model_name.clone(), ..tokenizer.config.clone() };
    let tokenizer_path = dir.join(TOKENIZER_CONFIG_FILE);
    std::fs::write(&tokenizer_path, tokenizer_config.to_json()).map_err(io(&tokenizer_path))?;

    let files = [CONFIG_FILE, WEIGHTS_FILE, model_name.as_str(), TOKENIZER_CONFIG_FILE]
        .into_iter()
        .map(|file| Ok(FileChecksum { file: file.to_string(), sha256: checksum(&dir.join(file))? }))
        .collect::<Result<Vec<_>, BundleError>>()?;
    let manifest = BundleManifest {
        format: BUNDLE_FORMAT.to_string(),
        phase: state.phase,
        optimizer_steps: state.optimizer_steps,
        self_conditioning_converged_at: state.self_conditioning_converged_at,
        relation_prior: "uniform".to_string(),
        ablation_switches: ablation_switches(config),
        files,
    };
    let manifest_path = dir.join(MANIFEST_FILE);
    let json = serde_json::to_string_pretty(&manifest).expect("manifest serializes");
    std::fs::write(&manifest_path, json).map_err(io(&manifest_path))?;
    Ok(manifest)
}

/// A loaded bundle.
#[derive(Debug)]
pub struct Bundle {
    pub dir: PathBuf,
    pub config: RelationExtractorConfig,
    pub model: RelationExtractor,
    pub tokenizer: SentencePieceTokenizer,
    pub tokenizer_files: TokenizerFiles,
    pub manifest: BundleManifest,
}

/// Loads and verifies a bundle: file checksums, tokenizer contract and checksums, config consistency, and that
/// the weights fill every parameter of the configured model exactly.
pub fn load_bundle(dir: &Path, device: &Device) -> Result<Bundle, BundleError> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest_json = std::fs::read_to_string(&manifest_path).map_err(io(&manifest_path))?;
    let manifest: BundleManifest = serde_json::from_str(&manifest_json)
        .map_err(|error| BundleError::Json(manifest_path.clone(), error.to_string()))?;
    if manifest.format != BUNDLE_FORMAT {
        return Err(BundleError::Format(format!("{} is not {BUNDLE_FORMAT}", manifest.format)));
    }
    for entry in &manifest.files {
        let actual = checksum(&dir.join(&entry.file))?;
        if actual != entry.sha256 {
            return Err(BundleError::Checksum { file: entry.file.clone(), expected: entry.sha256.clone(), actual });
        }
    }

    let config_path = dir.join(CONFIG_FILE);
    let config = RelationExtractorConfig::load(&config_path)
        .map_err(|error| BundleError::Json(config_path.clone(), format!("{error:?}")))?;
    config.validate().map_err(|error| BundleError::Config(error.to_string()))?;

    let (tokenizer_files, tokenizer) = TokenizerFiles::read(&dir.join(TOKENIZER_CONFIG_FILE))?;
    if tokenizer.model_sha256_hex() != config.text.tokenizer_model_sha256 {
        return Err(BundleError::Checksum {
            file: tokenizer_files.config.model_file.clone(),
            expected: config.text.tokenizer_model_sha256.clone(),
            actual: tokenizer.model_sha256_hex(),
        });
    }
    if tokenizer.vocab_size() != config.text.vocab_size {
        return Err(BundleError::Config(format!(
            "tokenizer has {} pieces, config.text.vocab_size is {}",
            tokenizer.vocab_size(),
            config.text.vocab_size
        )));
    }

    let mut model = config.init(device).map_err(|error| BundleError::Config(error.to_string()))?;
    let weights_path = dir.join(WEIGHTS_FILE);
    let mut store = BurnpackStore::from_file(&weights_path);
    let result = model.load_from(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;
    if !result.is_success() || !result.missing.is_empty() || !result.unused.is_empty() {
        return Err(BundleError::Weights(format!("{result}")));
    }
    Ok(Bundle { dir: dir.to_owned(), config, model, tokenizer, tokenizer_files, manifest })
}
