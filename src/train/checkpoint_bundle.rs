//! Checkpoint bundle (spec §8.3, PLAN M5): everything needed to rebuild the model and reproduce its inputs.
//!
//! ```text
//! <dir>/config.json      RelationExtractorConfig: dimensions, ontology + label order + version,
//!                        commitment policy, replayable proposal stream, optimizer, sampling, seeds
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
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    pub format: String,
    /// 0 = initialized, not trained; 1 = encoder + baseline head trained; 2 = denoiser trained on top.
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
    let packing = if config.train.pack_documents {
        format!("packed rows of {} tokens", config.train.packed_row_tokens)
    } else {
        "one document per row".to_string()
    };
    [
        ("entity_mode", if config.is_a5() {"provided_entities/mentions_first_predicted_bank"}else{"codpula_diagnostic_only"}),
        ("pointer_candidates", if config.is_a5() {"head_top_k_union_complete_committed_exact_offsets_then_all_ordered_linked_entity_pairs"}
            else {"any_source_byte_boundary"}),
        ("energy_guidance", if config.guidance.energy_enabled { "trained_rank_and_inference" } else { "disabled" }),
        ("exact_constraints", "embedded_ontology_definitions"),
        ("graph_neighbor_limit", "none (PLAN M9: waits for a coverage measurement)"),
        ("refinement_updates", "ten_call_budget_learned_document_layout_and_query_commitment"),
        ("learned_output_policy", config.learned_output_policy.as_str()),
        ("bank_training_mix_policy",if config.is_a5(){crate::config::BANK_TRAINING_MIX_POLICY}else{"diagnostic_source_query_episodes"}),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .chain([
        ("packing".to_string(), packing),
        ("joint_weighting_policy".to_string(),config.train.joint_weighting_policy.clone()),
        ("commitment_policy".to_string(),config.train.commitment_policy.clone()),
        ("proposal_rng_policy".to_string(),config.train.proposal_rng_policy.clone()),
        ("proposal_seed_policy".to_string(),config.train.proposal_seed_policy.clone()),
        ("inference_proposal_seed_policy".to_string(),config.train.inference_proposal_seed_policy.clone()),
        ("schema_policy".to_string(),config.schema_policy.clone()),
        ("output_schemas".to_string(),serde_json::to_string(&config.output_schemas).expect("schema configuration serializes")),
        ("default_output_schema".to_string(),serde_json::to_string(&config.default_output_schema).expect("schema configuration serializes")),
        ("proposal_seed".to_string(),config.train.sampling_seed.to_string()),
        ("circuit_states".to_string(),config.denoiser.circuit_states.to_string()),
        ("circuit_policy".to_string(),crate::config::CIRCUIT_POLICY.to_string()),
        ("posterior_policy_sha256".to_string(),crate::eval::calibration::posterior_policy_sha256(config)),
    ])
    .chain(config.denoiser.state_circuit_states.map(|_|
        ("state_circuit_schedule_policy".to_string(),crate::config::STATE_CIRCUIT_SCHEDULE_POLICY.to_string())))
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
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest_json = std::fs::read_to_string(&manifest_path).map_err(io(&manifest_path))?;
    let manifest:BundleManifest=serde_json::from_str(&manifest_json)
        .map_err(|error| BundleError::Json(manifest_path.clone(), error.to_string()))?;
    if manifest.format != BUNDLE_FORMAT {
        return Err(BundleError::Format(format!("{} is not {BUNDLE_FORMAT}", manifest.format)));
    }
    let mut members = std::collections::BTreeSet::new();
    for entry in &manifest.files {
        if entry.file.is_empty() || !Path::new(&entry.file).components().all(|part| matches!(part,std::path::Component::Normal(_)))
            || !members.insert(entry.file.as_str()) {
            return Err(BundleError::Format(format!("invalid or duplicate bundle member {}",entry.file)));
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

/// Load the current architecture with every parameter present and no extra weights.
pub fn load_bundle(dir: &Path, device: &Device) -> Result<Bundle, BundleError> {
    let manifest = verified_bundle_manifest(dir)?;
    let policy=manifest.ablation_switches.get("learned_output_policy").map(String::as_str);
    if policy!=Some(crate::config::LEARNED_OUTPUT_POLICY)&&policy!=Some(crate::config::STATE_CIRCUIT_POLICY) {
        return Err(BundleError::Format("native checkpoint requires current learned output heads; use prod_train --import-v6 IMMUTABLE_V6_BUNDLE NEW_OUTPUT for explicit migration".into()));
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
    let mut store = BurnpackStore::from_file(&weights_path);
    let result = model.load_from(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;
    if !result.is_success() || !result.missing.is_empty() || !result.unused.is_empty() {
        return Err(BundleError::Weights(format!("{result}")));
    }
    Ok(Bundle { dir: dir.to_owned(), config, model, tokenizer, tokenizer_files, manifest })
}

#[cfg(test)]
mod learned_output_tests {
    use super::*;

    struct TestDirectory(PathBuf);
    impl Drop for TestDirectory {
        fn drop(&mut self) {let _=std::fs::remove_dir_all(&self.0);}
    }

    #[test]
    fn exp004_native_manifest_has_no_self_conditioning_state() {
        let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:5250,
            relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),files:Vec::new()};
        let mut value=serde_json::to_value(manifest).unwrap();
        assert!(value.get("self_conditioning_converged_at").is_none());
        value["self_conditioning_converged_at"]=serde_json::Value::Null;
        assert!(serde_json::from_value::<BundleManifest>(value).is_err(),
            "retired pre-A4 source state is unsupported by the v6 loader and step-8700 import");
    }

    #[test]
    fn exp004_native_pre_heads_checkpoint_is_rejected_before_model_initialization() {
        let root=std::env::temp_dir().join(format!("dre-native-learned-policy-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=TestDirectory(root.clone());
        let mut files=Vec::new();
        for (name,bytes) in [
            (CONFIG_FILE,br#"{"model":"multilingual_diffusion_relation_extractor_exp004"}"#.as_slice()),
            (WEIGHTS_FILE,b"unread old weight fixture".as_slice()),
            (TOKENIZER_CONFIG_FILE,b"{}".as_slice()),
        ] {
            let path=root.join(name);
            std::fs::write(&path,bytes).unwrap();
            files.push(serde_json::json!({"file":name,"sha256":checksum(&path).unwrap()}));
        }
        for policy in [None,Some("learned_output_heads_v1"),Some("learned_output_heads_v2"),Some("learned_output_heads_v3"),
            Some("learned_output_heads_v4"),Some("learned_output_heads_v5")] {
            let mut switches=serde_json::json!({});
            if let Some(policy)=policy {switches["learned_output_policy"]=serde_json::Value::String(policy.into());}
            let manifest=serde_json::json!({"format":BUNDLE_FORMAT,"phase":2,"optimizer_steps":5251,
                "relation_prior":"uniform","ablation_switches":switches,"files":files});
            std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
            match load_bundle(&root,&Device::ndarray()) {
                Err(BundleError::Format(message))=>assert!(message.contains("learned output heads")),
                other=>panic!("old native policy must fail before model/config fallback: {other:?}"),
            }
        }
        drop(cleanup);
    }

    #[test]
    fn native_config_save_load_preserves_measured_float_policy_identity() {
        let root=std::env::temp_dir().join(format!("dre-native-float-policy-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=TestDirectory(root.clone());
        let base=RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"0".repeat(64),32),crate::OntologyConfig::synthetic());
        // Actual training-inventory values: ordinary JSON parsing previously moved each by one ULP.
        let rho=0.44999999999999996_f64;
        let density=0.11764705882352941_f64;
        let mut config=base.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(28).with_rho(rho),97_268_124).unwrap();
        config.mentions_first.inventory=Some(serde_json::json!({"measurement":{
            "recommended_rho":rho,"strata":[{"distribution":{"density_p999":density}}]}}));
        config.validate().unwrap();
        let expected=ablation_switches(&config);
        let path=root.join(CONFIG_FILE);
        config.save(&path).unwrap();
        let stored=std::fs::read_to_string(&path).unwrap();
        assert!(stored.contains("0.44999999999999996"));
        let restored=RelationExtractorConfig::from_bundle_json(&stored).unwrap();
        assert_eq!(restored.mention_head.as_ref().unwrap().rho.to_bits(),rho.to_bits());
        assert_eq!(restored.mentions_first.inventory,config.mentions_first.inventory);
        assert_eq!(ablation_switches(&restored),expected,"saved config must pass the unchanged native policy comparison");
        let mut changed=restored.clone();
        changed.mention_head.as_mut().unwrap().rho=f64::from_bits(rho.to_bits()+1);
        assert_ne!(ablation_switches(&changed)["posterior_policy_sha256"],expected["posterior_policy_sha256"]);
        changed=restored;
        changed.mentions_first.inventory.as_mut().unwrap()["measurement"]["recommended_rho"]=serde_json::json!(0.45);
        assert_ne!(ablation_switches(&changed)["posterior_policy_sha256"],expected["posterior_policy_sha256"],
            "inventory provenance must remain part of the strict policy identity");
        drop(cleanup);
    }

    #[test]
    fn native_refinement_replay_contract_is_verified_before_weight_loading() {
        let root=std::env::temp_dir().join(format!("dre-native-refinement-replay-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let cleanup=TestDirectory(root.clone());
        let config=RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"0".repeat(64),32),crate::OntologyConfig::synthetic());
        std::fs::write(root.join(CONFIG_FILE),serde_json::to_vec(&config).unwrap()).unwrap();
        std::fs::write(root.join(WEIGHTS_FILE),b"must not load these weights").unwrap();
        std::fs::write(root.join(TOKENIZER_CONFIG_FILE),b"must not load this tokenizer").unwrap();
        let files=[CONFIG_FILE,WEIGHTS_FILE,TOKENIZER_CONFIG_FILE].into_iter()
            .map(|file|FileChecksum {file:file.into(),sha256:checksum(&root.join(file)).unwrap()}).collect::<Vec<_>>();
        for key in ["joint_weighting_policy","commitment_policy","proposal_rng_policy",
            "proposal_seed_policy","inference_proposal_seed_policy","proposal_seed","circuit_states","circuit_policy",
            "schema_policy","output_schemas","default_output_schema","posterior_policy_sha256"] {
            for missing in [false,true] {
                let mut switches=ablation_switches(&config);
                if missing {switches.remove(key);} else {switches.insert(key.into(),"different".into());}
                let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:77,
                    relation_prior:"uniform".into(),ablation_switches:switches,files:files.clone()};
                std::fs::write(root.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
                match load_bundle(&root,&Device::ndarray()) {
                    Err(BundleError::Format(message))=>assert!(message.contains(key)),
                    other=>panic!("replay mismatch must fail before tokenizer/model fallback: {other:?}"),
                }
            }
        }
        drop(cleanup);
    }
}
