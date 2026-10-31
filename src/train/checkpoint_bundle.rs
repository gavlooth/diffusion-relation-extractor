//! Checkpoint bundle (spec §8.3, PLAN M5): everything needed to rebuild the model and reproduce its inputs.
//!
//! ```text
//! <dir>/config.json      RelationExtractorConfig: dimensions, ontology + label order + version,
//!                        triplet policy, replayable proposal stream, optimizer, sampling, seeds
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

pub const BUNDLE_FORMAT: &str = "dre-triplet-checkpoint-bundle-1";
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
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    pub format: String,
    /// 0 = initialized, not trained; 2 = current triplet extraction model.
    pub phase: u8,
    /// Optimizer steps of the run that wrote the bundle.
    pub optimizer_steps: usize,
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
}

pub(crate) fn ablation_switches(config: &RelationExtractorConfig) -> BTreeMap<String, String> {
    let mut switches: BTreeMap<String, String> = [
        ("model".to_string(), config.model.clone()),
        ("learned_output_policy".to_string(), config.learned_output_policy.clone()),
        ("circuit_policy".to_string(), crate::config::CIRCUIT_POLICY.to_string()),
        ("local_attention_policy".into(), crate::config::LOCAL_ATTENTION_POLICY.into()),
        ("local_attention_radius".into(), dre_attention::LOCAL_ATTENTION_RADIUS.to_string()),
        ("triplet_denoiser".to_string(), serde_json::to_string(&config.denoiser)
            .expect("triplet denoiser configuration serializes")),
        ("query_policy".into(), "max_256_ceil_tokens_over_2_next_power_of_two_v1".into()),
        ("refinement_rounds".into(), "10".into()),
        ("feedback_policy".into(), "continuous_joint_raw_event_evidence_v1".into()),
        ("joint_samples".into(), "16".into()),
        ("document_states".into(), "16".into()),
    ].into_iter().collect();
    let value = serde_json::to_value(config).expect("current configuration serializes");
    for key in ["schema_policy", "output_schemas", "default_output_schema"] {
        switches.insert(key.into(), value[key].to_string());
    }
    for key in ["sampling_seed", "joint_weighting_policy", "proposal_rng_policy"] {
        switches.insert(key.into(), value["train"][key].to_string());
    }
    switches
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

/// Verify recorded files before any configuration or model is loaded.
pub fn verified_bundle_manifest(dir: &Path) -> Result<BundleManifest, BundleError> {
    verified_bundle_manifest_for_format(dir, BUNDLE_FORMAT)
}

/// Explicit imports alone may verify the historical envelope. Native loading never accepts it.
pub(crate) fn verified_bundle_manifest_for_format(
    dir: &Path, expected_format: &str,
) -> Result<BundleManifest, BundleError> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest_json = std::fs::read_to_string(&manifest_path).map_err(io(&manifest_path))?;
    let manifest:BundleManifest=serde_json::from_str(&manifest_json)
        .map_err(|error| BundleError::Json(manifest_path.clone(), error.to_string()))?;
    if manifest.format != expected_format {
        return Err(BundleError::Format(format!(
            "{} is not {expected_format}; old-format bundles cannot resume the triplet model; use the explicit v10 import into a new run",
            manifest.format
        )));
    }
    let mut members = std::collections::BTreeSet::new();
    for entry in &manifest.files {
        if entry.file.is_empty() || !Path::new(&entry.file).components().all(|part| matches!(part,std::path::Component::Normal(_)))
            || !members.insert(entry.file.as_str()) {
            return Err(BundleError::Format(format!("invalid or duplicate bundle member {}",entry.file)));
        }
        if entry.sha256.len()!=64 || !entry.sha256.bytes().all(|byte|byte.is_ascii_digit()||(b'a'..=b'f').contains(&byte)) {
            return Err(BundleError::Format(format!("malformed sha256 for {}",entry.file)));
        }
        let actual = checksum(&dir.join(&entry.file))?;
        if actual != entry.sha256 {
            return Err(BundleError::Checksum { file: entry.file.clone(), expected: entry.sha256.clone(), actual });
        }
    }

    for required in [CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE] {
        if !members.contains(required) {
            return Err(BundleError::Format(format!("bundle is missing checksum for {required}")));
        }
    }
    Ok(manifest)
}

pub(crate) fn load_bundle_tokenizer(dir: &Path, config: &RelationExtractorConfig, manifest: &BundleManifest)
    -> Result<(TokenizerFiles,SentencePieceTokenizer),BundleError> {
    let path = dir.join(TOKENIZER_CONFIG_FILE);
    let json = std::fs::read_to_string(&path).map_err(io(&path))?;
    let tokenizer_config: TokenizerConfig = serde_json::from_str(&json)
        .map_err(|error|BundleError::Json(path,error.to_string()))?;
    if !manifest.files.iter().any(|entry|entry.file == tokenizer_config.model_file) {
        return Err(BundleError::Format("bundle is missing tokenizer model checksum".into()));
    }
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
    Ok((tokenizer_files,tokenizer))
}

/// Load native weights, adding only the zero-initialized public-evidence output
/// to triplet snapshots predating its separation from recurrent feedback.
fn load_native_weights<M: Module>(model: &mut M, path: &Path) -> Result<(), BundleError> {
    let mut store = BurnpackStore::from_file(path).allow_partial(true);
    let result = model.load_from(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;
    let evidence_missing = result.missing.len() == 2 && [
        "denoiser.evidence_output.weight", "denoiser.evidence_output.bias",
    ].iter().all(|expected| result.missing.iter().any(|(name, _)| name == expected));
    if !result.errors.is_empty() || !result.skipped.is_empty() || !result.unused.is_empty()
        || (!result.missing.is_empty() && !evidence_missing) {
        return Err(BundleError::Weights(format!("{result}")));
    }
    Ok(())
}

/// Load the current architecture, upgrading only the missing public-evidence output pair.
pub fn load_bundle(dir: &Path, device: &Device) -> Result<Bundle, BundleError> {
    let manifest = verified_bundle_manifest(dir)?;
    let policy=manifest.ablation_switches.get("learned_output_policy").map(String::as_str);
    if policy!=Some(crate::config::LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Format("native triplet checkpoint identity differs; old-format bundles require the explicit v10 import into a new run".into()));
    }
    let config_path = dir.join(CONFIG_FILE);
    let config_text=std::fs::read_to_string(&config_path).map_err(io(&config_path))?;
    let config=RelationExtractorConfig::from_bundle_json(&config_text)
        .map_err(|error| BundleError::Json(config_path.clone(),error))?;
    config.validate().map_err(|error|BundleError::Config(error.to_string()))?;
    if policy!=Some(config.learned_output_policy.as_str()) {
        return Err(BundleError::Format("manifest learned output policy differs from its configuration".into()));
    }
    for (key,expected) in ablation_switches(&config) {
        if manifest.ablation_switches.get(&key) != Some(&expected) {
            return Err(BundleError::Format(format!("native checkpoint policy differs: {key}")));
        }
    }
    let (tokenizer_files,tokenizer) = load_bundle_tokenizer(dir,&config,&manifest)?;

    let mut model = config.init(device).map_err(|error| BundleError::Config(error.to_string()))?;
    let weights_path = dir.join(WEIGHTS_FILE);
    load_native_weights(&mut model, &weights_path)?;
    Ok(Bundle { dir: dir.to_owned(), config, model, tokenizer, tokenizer_files, manifest })
}

#[cfg(test)]
mod triplet_identity_tests {
    use super::*;

    #[test]
    fn native_metadata_records_continuous_feedback_without_retired_switches() {
        let config = RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(), "0".repeat(64), 32),
            crate::config::OntologyConfig::synthetic(),
        );
        let switches = ablation_switches(&config);
        assert_eq!(switches["feedback_policy"], "continuous_joint_raw_event_evidence_v1");
        for retired in ["feedback_candidates", "noise_schedule", "precision", "pack_documents",
            "packed_row_tokens", "proposal_seed_policy", "inference_proposal_seed_policy"] {
            assert!(!switches.contains_key(retired), "retired manifest switch: {retired}");
        }
        for key in ["sampling_seed", "joint_weighting_policy", "proposal_rng_policy"] {
            assert_ne!(switches[key], "null", "live manifest switch must name an existing field");
        }
    }

    #[test]
    fn native_weights_upgrade_only_missing_public_evidence_and_preserve_adam_cpu() {
        use burn::module::Param;
        use burn::nn::{Initializer, Linear, LinearConfig};
        use burn::optim::GradientsParams;
        use burn::prelude::*;
        use burn::store::burn_pack::{Reader, Writer};
        use super::super::production_checkpoint::production_optimizer;
        #[derive(Module, Debug)]
        struct PreviousHead { tuple_output: Linear }
        #[derive(Module, Debug)]
        struct Previous { denoiser: PreviousHead }
        #[derive(Module, Debug)]
        struct CurrentHead { tuple_output: Linear, evidence_output: Linear }
        #[derive(Module, Debug)]
        struct Current { denoiser: CurrentHead }
        let device = Device::ndarray().autodiff();
        let layer = |value| LinearConfig::new(2,2).with_initializer(Initializer::Constant {value}).init(&device);
        let config = crate::config::OptimizerConfig::new();
        let mut optimizer = production_optimizer(&config);
        let mut previous = Previous {denoiser: PreviousHead {tuple_output: layer(0.3)}};
        let loss = previous.denoiser.tuple_output.weight.val().square().sum();
        let gradients = GradientsParams::from_grads(loss.backward(), &previous);
        previous = optimizer.step(0.01, previous, gradients);
        let root = std::env::temp_dir().join(format!("dre-evidence-resume-{}",Param::<Tensor<1>>::from_tensor(Tensor::zeros([1],&device)).id.val()));
        std::fs::create_dir(&root).unwrap();
        let weights = root.join(WEIGHTS_FILE);let moments = root.join("optimizer.bpk");
        previous.save_into(&mut BurnpackStore::from_file(&weights)).unwrap();
        optimizer.save(&moments).unwrap();
        let mut current = Current {denoiser: CurrentHead {tuple_output: layer(0.9), evidence_output: layer(0.0)}};
        let fresh_id = current.denoiser.evidence_output.weight.id;
        load_native_weights(&mut current, &weights).unwrap();
        assert_eq!(current.denoiser.tuple_output.weight.id, previous.denoiser.tuple_output.weight.id);
        assert_eq!(current.denoiser.tuple_output.weight.val().to_data(), previous.denoiser.tuple_output.weight.val().to_data());
        assert_eq!(current.denoiser.evidence_output.weight.id, fresh_id);
        assert!(current.denoiser.evidence_output.weight.val().to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
        assert!(current.denoiser.evidence_output.bias.as_ref().unwrap().val().to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
        let mut resumed = production_optimizer(&config).load(&moments).unwrap();
        let before = Reader::from_file_exact(&moments).unwrap();
        assert!(!before.metadata().contains_key(&fresh_id.val().to_string()));
        let gradients = GradientsParams::from_grads(previous.denoiser.tuple_output.weight.val().square().sum().backward(), &previous);
        previous = optimizer.step(0.01, previous, gradients);
        let gradients = GradientsParams::from_grads(current.denoiser.tuple_output.weight.val().square().sum().backward(), &current);
        current = resumed.step(0.01, current, gradients);
        assert_eq!(current.denoiser.tuple_output.weight.val().to_data(), previous.denoiser.tuple_output.weight.val().to_data());
        let expected = Reader::from_bytes(optimizer.into_bytes().unwrap()).unwrap();
        let actual = Reader::from_bytes(resumed.into_bytes().unwrap()).unwrap();
        assert_eq!(actual.metadata(), expected.metadata());assert_eq!(actual.scalars(), expected.scalars());
        let actual = actual.into_tensors().unwrap();let expected = expected.into_tensors().unwrap();
        assert_eq!(actual.len(),expected.len());
        for (actual,expected) in actual.iter().zip(&expected){
            assert_eq!(actual.to_bytes().unwrap(),expected.to_bytes().unwrap());
        }
        // Current snapshots load both learned evidence tensors, not their initial values.
        current.denoiser.evidence_output = layer(0.7);
        let current_weights=root.join("current.bpk");
        current.save_into(&mut BurnpackStore::from_file(&current_weights)).unwrap();
        let mut restored = Current {denoiser: CurrentHead {tuple_output: layer(0.0), evidence_output: layer(0.0)}};
        load_native_weights(&mut restored, &current_weights).unwrap();
        assert_eq!(restored.denoiser.evidence_output.weight.val().to_data(), current.denoiser.evidence_output.weight.val().to_data());
        // Neither a half-present output nor an unrelated missing/extra tensor can upgrade.
        let tensors = current.collect(None,None,false);
        for (index,removed) in ["denoiser.evidence_output.bias", "denoiser.tuple_output.weight"].iter().enumerate(){
            let invalid=root.join(format!("missing-{index}.bpk"));
            Writer::new(tensors.iter().filter(|tensor|tensor.name!=*removed).cloned().collect()).write_to_file(&invalid).unwrap();
            assert!(load_native_weights(&mut restored,&invalid).is_err());
        }
        let mut extra=tensors[0].clone();extra.name="unexpected.weight".into();
        let mut extra_tensors=tensors.clone();extra_tensors.push(extra);
        let invalid=root.join("extra.bpk");
        Writer::new(extra_tensors).write_to_file(&invalid).unwrap();
        assert!(load_native_weights(&mut restored,&invalid).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn old_envelope_cannot_resume_even_with_a_forged_new_policy() {
        let root = std::env::temp_dir().join(format!("dre-triplet-identity-{}",
            burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let manifest = BundleManifest {
            format: "dre-checkpoint-bundle-1".into(), phase: 2, optimizer_steps: 9450,
            relation_prior: "uniform".into(),
            ablation_switches: BTreeMap::from([("learned_output_policy".into(),
                crate::config::LEARNED_OUTPUT_POLICY.into())]),
            files: Vec::new(),
        };
        std::fs::write(root.join(MANIFEST_FILE), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let error = verified_bundle_manifest(&root).unwrap_err().to_string();
        assert!(error.contains("old-format bundles cannot resume"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_manifest_rejects_retired_state() {
        let manifest = BundleManifest {
            format: BUNDLE_FORMAT.into(), phase: 2, optimizer_steps: 0,
            relation_prior: "uniform".into(), ablation_switches: BTreeMap::new(), files: Vec::new(),
        };
        let mut value = serde_json::to_value(manifest).unwrap();
        value["self_conditioning_converged_at"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<BundleManifest>(value).is_err());
    }
}
