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
use std::ffi::{c_int,c_void};
use std::fmt;
use std::mem::MaybeUninit;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

use burn::config::Config;
use burn::cubecl::bytes::{AccessError, AccessPolicy, AllocationController, AllocationProperty};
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
        ("state_policy".into(), config.state_policy.clone()),
        ("forward_policy".into(), config.forward_policy.clone()),
        ("reverse_policy".into(), config.reverse_policy.clone()),
        ("completion_policy".into(), config.completion_policy.clone()),
        ("candidate_selection_policy".into(), config.candidate_selection_policy.clone()),
        ("report_policy".into(), config.report_policy.clone()),
        ("selection_policy".into(), crate::config::SELECTION_POLICY.into()),
        ("intrinsic_circuit_optimizer".into(), crate::config::CIRCUIT_OPTIMIZER_POLICY.into()),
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

pub fn checksum(path: &Path) -> Result<String, BundleError> {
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

/// One read-only mapping of a finished pack, shared by its hash and tensor views.
struct PackMapping {
    address: std::ptr::NonNull<u8>,
    length: usize,
}

unsafe extern "C" {
    fn mmap(address:*mut c_void,length:usize,protection:c_int,flags:c_int,fd:c_int,offset:i64)->*mut c_void;
    fn munmap(address:*mut c_void,length:usize)->c_int;
}

impl Drop for PackMapping {
    fn drop(&mut self) {
        // The mapping is owned by this controller and released after the last tensor view.
        unsafe {munmap(self.address.as_ptr().cast(),self.length);}
    }
}

impl AllocationController for PackMapping {
    fn alloc_align(&self)->usize {1}
    fn property(&self)->AllocationProperty {AllocationProperty::File}
    fn memory(&self,_policy:AccessPolicy)->Result<&[MaybeUninit<u8>],AccessError>{
        // The completed pack is immutable while the mapping is used. Its full range is initialized.
        Ok(unsafe {std::slice::from_raw_parts(self.address.as_ptr().cast(),self.length)})
    }
    unsafe fn memory_mut(&mut self,_policy:AccessPolicy)->Result<&mut [MaybeUninit<u8>],AccessError>{
        Err(AccessError::WouldCopy)
    }
}

/// The returned reader and its tensor views retain the mapping.
///
/// # Safety
///
/// The finished file's inode must stay immutable while the reader or a tensor view lives.
pub(crate) unsafe fn read_written_pack(path:&Path)->Result<(String,burn::store::burn_pack::Reader),BundleError>{
    use sha2::{Digest,Sha256};
    let file=std::fs::File::open(path).map_err(io(path))?;
    let metadata=file.metadata().map_err(io(path))?;
    if !metadata.is_file() {return Err(BundleError::Weights("completed pack must be a regular file".into()));}
    let file_length=metadata.len();
    if file_length>burn::store::burn_pack::MAX_FILE_SIZE {
        return Err(BundleError::Weights("completed pack exceeds the Burnpack file size limit".into()));
    }
    let length=usize::try_from(file_length)
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    if length==0||length>isize::MAX as usize {
        return Err(BundleError::Weights("invalid completed pack size".into()));
    }
    const PROT_READ:c_int=1;
    const MAP_PRIVATE:c_int=2;
    // The writer has closed the complete pack and the temporary directory owns its inode.
    let address=unsafe {mmap(std::ptr::null_mut(),length,PROT_READ,MAP_PRIVATE,file.as_raw_fd(),0)};
    if address as isize == -1 {return Err(io(path)(std::io::Error::last_os_error()));}
    let Some(address)=std::ptr::NonNull::new(address.cast()) else {
        unsafe {munmap(address,length);}
        return Err(BundleError::Weights("pack mapped at the null address".into()));
    };
    // The mapping covers exactly `length` bytes of the just-written pack.
    let bytes=unsafe {burn::tensor::Bytes::from_controller(Box::new(PackMapping{address,length}),length)};
    let digest=sha256_hex(&Sha256::digest(&*bytes).into());
    let reader=burn::store::burn_pack::Reader::from_bytes(bytes).map_err(|error|BundleError::Weights(error.to_string()))?;
    Ok((digest,reader))
}

/// Writes a bundle into `dir` (created if needed; existing bundle files are replaced).
pub fn save_bundle(
    dir: &Path,
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    tokenizer: &TokenizerFiles,
    state: BundleState,
) -> Result<BundleManifest, BundleError> {
    save_bundle_with_inventory(dir,model,config,tokenizer,state).map(|(manifest,_)|manifest)
}

/// Retain the just-written pack's tensor handles for the production inventory.
pub(crate) fn save_bundle_with_inventory(
    dir: &Path,
    model: &RelationExtractor,
    config: &RelationExtractorConfig,
    tokenizer: &TokenizerFiles,
    state: BundleState,
) -> Result<(BundleManifest,Vec<burn::store::burn_pack::Tensor>),BundleError> {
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
    // The writer publishes a new inode and later saves replace the path atomically.
    let (weights_hash,reader)=unsafe {read_written_pack(&weights_path)}?;
    let tensors=reader.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    validate_intrinsic_weights(&tensors)?;

    let model_name = tokenizer.model_file_name();
    let model_path = dir.join(&model_name);
    std::fs::write(&model_path, &tokenizer.model_bytes).map_err(io(&model_path))?;
    let tokenizer_config = TokenizerConfig { model_file: model_name.clone(), ..tokenizer.config.clone() };
    let tokenizer_path = dir.join(TOKENIZER_CONFIG_FILE);
    std::fs::write(&tokenizer_path, tokenizer_config.to_json()).map_err(io(&tokenizer_path))?;

    let files = [CONFIG_FILE, WEIGHTS_FILE, model_name.as_str(), TOKENIZER_CONFIG_FILE]
        .into_iter()
        .map(|file| Ok(FileChecksum { file: file.to_string(),
            sha256:if file==WEIGHTS_FILE {weights_hash.clone()}else{checksum(&dir.join(file))?} }))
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
    Ok((manifest,tensors))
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
    pub(crate) validated_resume: Option<super::production_checkpoint::ResumeState>,
}

/// Verify recorded files before any configuration or model is loaded.
pub fn verified_bundle_manifest(dir: &Path) -> Result<BundleManifest, BundleError> {
    let expected_format=BUNDLE_FORMAT;
    let manifest_path = dir.join(MANIFEST_FILE);
    let manifest_json = std::fs::read_to_string(&manifest_path).map_err(io(&manifest_path))?;
    let manifest:BundleManifest=serde_json::from_str(&manifest_json)
        .map_err(|error| BundleError::Json(manifest_path.clone(), error.to_string()))?;
    if manifest.format != expected_format {
        return Err(BundleError::Format(format!(
            "{} is not {expected_format}; this reader accepts only native triplet checkpoint envelopes",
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

/// Validate one serialized Adam inventory before Burn can silently discard partial state.
/// Entirely absent parameters are valid: they may never have received a gradient.
pub(crate) fn validate_optimizer_inventory(
    model: &[burn::store::burn_pack::Tensor],
    moments: &[burn::store::burn_pack::Tensor],
    paths: &BTreeMap<String,String>,
    scalars: &BTreeMap<String,burn::store::burn_pack::Scalar>,
) -> Result<(),BundleError> {
    use std::collections::BTreeSet;
    let invalid = |message: String| BundleError::Format(format!("optimizer: {message}"));
    let mut parameters = BTreeMap::new();
    let mut names = BTreeSet::new();
    for tensor in model {
        if !names.insert(tensor.name.as_str()) {
            return Err(invalid(format!("duplicate model tensor {}",tensor.name)));
        }
        if let Some(id) = tensor.param_id {
            if parameters.insert(id,tensor).is_some() {
                return Err(invalid(format!("duplicate model parameter {id}")));
            }
        }
    }
    let mut states = BTreeMap::<u64,BTreeSet<&str>>::new();
    for tensor in moments {
        let id = tensor.param_id.ok_or_else(||invalid(format!("moment {} lacks parameter ID",tensor.name)))?;
        let parameter = parameters.get(&id).ok_or_else(||invalid(format!("unknown moment parameter {id}")))?;
        let prefix = format!("{id}.");
        let field = tensor.name.strip_prefix(&prefix).ok_or_else(||invalid(format!("moment name/ID mismatch {}",tensor.name)))?;
        if !matches!(field,"momentum.moment_1"|"momentum.moment_2"|"momentum.max_moment_2")
            || tensor.dtype != parameter.dtype || tensor.shape != parameter.shape
            || !states.entry(id).or_default().insert(field) {
            return Err(invalid(format!("incompatible or duplicate moment {}",tensor.name)));
        }
    }
    for (key,value) in scalars {
        let (id,field) = key.split_once('.').ok_or_else(||invalid(format!("invalid scalar {key}")))?;
        let id = id.parse::<u64>().map_err(|_|invalid(format!("invalid scalar ID {key}")))?;
        let parameter = parameters.get(&id).ok_or_else(||invalid(format!("unknown scalar parameter {id}")))?;
        match field {
            "__rank" if usize::try_from(*value).ok() == Some(parameter.shape.len()) => {},
            "momentum.time" if usize::try_from(*value).is_ok() => {},
            _ => return Err(invalid(format!("invalid rank or clock {key}"))),
        }
        states.entry(id).or_default();
    }
    for (key,path) in paths {
        let id = key.parse::<u64>().map_err(|_|invalid(format!("invalid path ID {key}")))?;
        if parameters.get(&id).map(|parameter|parameter.name.as_str()) != Some(path.as_str()) {
            return Err(invalid(format!("parameter path differs for {id}: {path}")));
        }
        states.entry(id).or_default();
    }
    for (id,fields) in states {
        if !fields.contains("momentum.moment_1") || !fields.contains("momentum.moment_2")
            || !scalars.contains_key(&format!("{id}.__rank"))
            || !scalars.contains_key(&format!("{id}.momentum.time"))
            || paths.get(&id.to_string()).map(String::as_str) != Some(parameters[&id].name.as_str()) {
            return Err(invalid(format!("incomplete state for parameter {id}")));
        }
    }
    Ok(())
}

/// The native circuit has only ρ and W intrinsic coordinates. EMPTY is an ordinary leaf value.
pub(crate) const INTRINSIC_PARAMETERS:[&str;2]=["denoiser.chain_circuit.initial","denoiser.chain_circuit.transition"];
pub(crate) const RETIRED_TRANSITION_RESIDUAL:&str="denoiser.chain_circuit.transition_log_delta";
pub(crate) fn is_intrinsic_parameter(name:&str)->bool {INTRINSIC_PARAMETERS.contains(&name)}

/// Native coordinates are finite f32 log ρ `[S]` and log W `[5,S,S]`,
/// normalized over the destination axis of each row.
fn validate_intrinsic_weights(model:&[burn::store::burn_pack::Tensor])->Result<(),BundleError> {
    use dre_relations::chain_circuit::CHAIN_FIELDS;
    if model.iter().any(|tensor|matches!(tensor.name.as_str(),"denoiser.chain_circuit.stop"|"denoiser.chain_circuit.stop_initial")
        ||tensor.name.starts_with("denoiser.gate_head.stop.")) {
        return Err(BundleError::Format("native inventory contains retired stop parameters".into()));
    }
    if model.iter().any(|tensor|tensor.name==RETIRED_TRANSITION_RESIDUAL) {
        return Err(BundleError::Format("native inventory contains a retired transition residual".into()));
    }
    let find=|name:&str|model.iter().find(|tensor|tensor.name==name)
        .ok_or_else(||BundleError::Format(format!("native model lacks intrinsic {name}")));
    let [initial,transition]=INTRINSIC_PARAMETERS.map(find);
    let (initial,transition)=(initial?,transition?);
    let states=initial.shape.first().copied().unwrap_or(0);
    if states==0 || !initial.shape.iter().copied().eq([states]) || !transition.shape.iter().copied().eq([CHAIN_FIELDS,states,states]) {
        return Err(BundleError::Format("native intrinsic chain inventory differs".into()));
    }
    validate_intrinsic_rows(initial,states)?;
    validate_intrinsic_rows(transition,states)
}

/// Check log probabilities along the last axis after checking the inventory shape.
pub(crate) fn validate_intrinsic_rows(tensor:&burn::store::burn_pack::Tensor,states:usize)->Result<(),BundleError> {
    use burn::store::bridge;
    if states==0 || tensor.param_id.is_none() || tensor.dtype!=burn::tensor::DType::F32 {
        return Err(BundleError::Format(format!("invalid intrinsic parameter {}",tensor.name)));
    }
    let data=bridge::to_data(tensor).map_err(|error|BundleError::Weights(error.to_string()))?;
    let mut row_sum=0.0;
    for (index,value) in data.iter::<f64>().enumerate() {
        if !value.is_finite() {return Err(BundleError::Format(format!("intrinsic parameter is not finite: {}",tensor.name)));}
        row_sum+=value.exp();
        if (index+1)%states==0 {
            if (row_sum-1.0).abs()>2e-5 {
                return Err(BundleError::Format(format!("intrinsic probability row is not normalized: {}",tensor.name)));
            }
            row_sum=0.0;
        }
    }
    Ok(())
}

/// Absent neural Adam entries are allowed only as the live optimizer's explicitly
/// recorded unused parameters; the checksummed native receipt prevents truncation.
pub(crate) fn validate_native_optimizer_inventory(
    model:&[burn::store::burn_pack::Tensor],
    moments:&[burn::store::burn_pack::Tensor],
    paths:&BTreeMap<String,String>,
    scalars:&BTreeMap<String,burn::store::burn_pack::Scalar>,
)->Result<(),BundleError> {
    validate_optimizer_inventory(model,moments,paths,scalars)?;
    validate_intrinsic_weights(model)?;
    for parameter in model.iter().filter(|tensor|is_intrinsic_parameter(&tensor.name)) {
        let id=parameter.param_id.expect("validated intrinsic parameter");
        let prefix=format!("{id}.");
        if paths.contains_key(&id.to_string()) || scalars.keys().any(|key|key.starts_with(&prefix))
            || moments.iter().any(|tensor|tensor.param_id==Some(id)) {
            return Err(BundleError::Format(format!("intrinsic PC parameter {} must have no Adam state",parameter.name)));
        }
    }
    let maximum_ids=moments.iter().filter(|tensor|tensor.name.ends_with(".momentum.max_moment_2"))
        .map(|tensor|tensor.param_id.expect("validated moment ID").to_string()).collect::<std::collections::BTreeSet<_>>();
    if !maximum_ids.is_empty() {
        for id in paths.keys() {
            if !maximum_ids.contains(id) {
                return Err(BundleError::Format(format!("incomplete maximum Adam moment for parameter {id}")));
            }
        }
    }
    Ok(())
}

pub(crate) const CIRCUIT_FLOW_PREFIXES:[&str;6]=["positive","negative","reach","pending.positive","pending.negative","pending.reach"];

/// Twelve flow buffers and two counters. Transition flows retain a separate matrix
/// per edge, while transition reach retains only the source states of each edge.
pub(crate) fn validate_native_circuit_momentum(tensors:&[burn::store::burn_pack::Tensor],states:usize)->Result<(),BundleError> {
    use std::collections::BTreeSet;
    use burn::store::bridge;
    use burn::tensor::DType;
    use dre_relations::chain_circuit::CHAIN_FIELDS;
    if states==0||tensors.len()!=2*CIRCUIT_FLOW_PREFIXES.len()+2 {
        return Err(BundleError::Format("native circuit momentum register inventory differs".into()));
    }
    let mut names=BTreeSet::new();let mut ids=BTreeSet::new();
    for tensor in tensors {
        let counter=match tensor.name.as_str() {
            "steps" if tensor.shape.iter().copied().eq([1])=>true,
            "pending.counts" if tensor.shape.iter().copied().eq([2])=>true,
            _=>{
                let Some((prefix,field))=tensor.name.rsplit_once('.') else {
                    return Err(BundleError::Format(format!("unknown native circuit momentum register {}",tensor.name)));
                };
                let shape=match field {
                    "initial"=>tensor.shape.iter().copied().eq([states]),
                    "transition" if matches!(prefix,"reach"|"pending.reach") =>
                        tensor.shape.iter().copied().eq([CHAIN_FIELDS,states]),
                    "transition"=>tensor.shape.iter().copied().eq([CHAIN_FIELDS,states,states]),
                    _=>false,
                };
                if !CIRCUIT_FLOW_PREFIXES.contains(&prefix)||!shape {
                    return Err(BundleError::Format(format!("unknown or inconsistent native circuit momentum register {}",tensor.name)));
                }
                false
            }
        };
        if !names.insert(tensor.name.as_str())||tensor.dtype!=DType::F32
            ||!tensor.param_id.is_some_and(|id|ids.insert(id)) {
            return Err(BundleError::Format(format!("invalid native circuit momentum parameter {}",tensor.name)));
        }
        let data=bridge::to_data(tensor).map_err(|error|BundleError::Weights(error.to_string()))?;
        if data.iter::<f64>().any(|value|!value.is_finite()||value<0.0||counter&&value.fract()!=0.0) {
            return Err(BundleError::Format(format!("invalid native circuit momentum values {}",tensor.name)));
        }
    }
    Ok(())
}

/// Training alone requires checked optimizer/resume files and a matching global cursor.
pub(crate) fn verified_training_resume(dir:&Path,manifest:&BundleManifest)
    -> Result<super::production_checkpoint::ResumeState,BundleError> {
    use burn::store::burn_pack::Reader;
    use super::production_checkpoint::{OPTIMIZER_FILE,RESUME_FILE,OPTIMIZER_INVENTORY_FILE,read_resume};
    for required in [OPTIMIZER_FILE,RESUME_FILE] {
        if !manifest.files.iter().any(|entry|entry.file == required) {
            return Err(BundleError::Format(format!("training bundle is missing checksum for {required}")));
        }
    }
    let resume = read_resume(dir)?;
    if resume.next_step != manifest.optimizer_steps {
        return Err(BundleError::Format(format!("resume cursor {} differs from manifest {}",resume.next_step,manifest.optimizer_steps)));
    }
    let model = Reader::from_file_exact(dir.join(WEIGHTS_FILE))
        .and_then(Reader::into_tensors).map_err(|error|BundleError::Weights(error.to_string()))?;
    let optimizer = Reader::from_file_exact(dir.join(OPTIMIZER_FILE))
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let paths = optimizer.metadata().clone();
    let scalars = optimizer.scalars().clone();
    let moments = optimizer.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    let model_identity=manifest.ablation_switches.get("model").map(String::as_str);
    match model_identity {
        Some(identity) if identity==crate::config::TRIPLET_MODEL => {
            if manifest.ablation_switches.get("intrinsic_circuit_optimizer").map(String::as_str)
                !=Some(crate::config::CIRCUIT_OPTIMIZER_POLICY) {
                return Err(BundleError::Format("native intrinsic optimizer identity differs".into()));
            }
            if resume.selection_score_identity.as_deref()!=Some(crate::config::SELECTION_POLICY) {
                return Err(BundleError::Format("native selection score identity differs".into()));
            }
            validate_native_optimizer_inventory(&model,&moments,&paths,&scalars)?;
            if !manifest.files.iter().any(|entry|entry.file==OPTIMIZER_INVENTORY_FILE) {
                return Err(BundleError::Format("native training bundle lacks checksummed optimizer inventory".into()));
            }
            let receipt_path=dir.join(OPTIMIZER_INVENTORY_FILE);
            let receipt:serde_json::Value=serde_json::from_slice(&std::fs::read(&receipt_path).map_err(io(&receipt_path))?)
                .map_err(|error|BundleError::Json(receipt_path,error.to_string()))?;
            let optimizer_sha256=&manifest.files.iter().find(|entry|entry.file==OPTIMIZER_FILE)
                .expect("validated optimizer member").sha256;
            if receipt!=super::production_checkpoint::optimizer_inventory_receipt(&model,&paths,&scalars,optimizer_sha256)? {
                return Err(BundleError::Format("native mixed optimizer inventory differs from its checksummed receipt".into()));
            }
            let momentum_file=super::production_circuit_optimizer::CIRCUIT_MOMENTUM_FILE;
            if !manifest.files.iter().any(|entry|entry.file==momentum_file) {
                return Err(BundleError::Format("native training bundle lacks checksummed circuit momentum".into()));
            }
            let momentum=Reader::from_file_exact(dir.join(momentum_file))
                .and_then(Reader::into_tensors).map_err(|error|BundleError::Weights(error.to_string()))?;
            let states=model.iter().find(|tensor|tensor.name==INTRINSIC_PARAMETERS[0]).expect("validated native initial").shape[0];
            validate_native_circuit_momentum(&momentum,states)?;
        },
        _ => return Err(BundleError::Format("training resumes only from the current model identity".into())),
    }
    Ok(resume)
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

/// Native loads are strict. Architecture changes require an explicit preserved-copy migration.
fn load_native_weights<M: Module>(model: &mut M, path: &Path) -> Result<(), BundleError> {
    let mut store = BurnpackStore::from_file(path);
    let result = model.load_from(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;
    if !result.errors.is_empty() || !result.skipped.is_empty() || !result.unused.is_empty()
        || !result.missing.is_empty() {
        return Err(BundleError::Weights(format!("{result}")));
    }
    Ok(())
}

/// Load only the current architecture and explicit policy identity.
pub fn load_bundle(dir: &Path, device: &Device) -> Result<Bundle, BundleError> {
    let manifest = verified_bundle_manifest(dir)?;
    let config = bundle_config_value(dir)?;
    read_native(dir, device, manifest, config)
}

fn bundle_config_value(dir: &Path) -> Result<serde_json::Value, BundleError> {
    let path = dir.join(CONFIG_FILE);
    let text = std::fs::read_to_string(&path).map_err(io(&path))?;
    serde_json::from_str(&text).map_err(|error| BundleError::Json(path, error.to_string()))
}

fn read_native(dir: &Path, device: &Device, manifest: BundleManifest, config: serde_json::Value) -> Result<Bundle, BundleError> {
    let model_identity=manifest.ablation_switches.get("model").map(String::as_str);
    let policy=manifest.ablation_switches.get("learned_output_policy").map(String::as_str);
    if model_identity!=Some(crate::config::TRIPLET_MODEL) || policy!=Some(crate::config::LEARNED_OUTPUT_POLICY) {
        return Err(BundleError::Format("native checkpoint requires the current soft-masked diffusion identity".into()));
    }
    let config=RelationExtractorConfig::from_bundle_value(config)
        .map_err(|error| BundleError::Json(dir.join(CONFIG_FILE),error))?;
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
    let validated_resume=if manifest.files.iter().any(|entry|matches!(entry.file.as_str(),
        super::production_checkpoint::OPTIMIZER_FILE|super::production_checkpoint::RESUME_FILE)) {
        Some(verified_training_resume(dir,&manifest)?)
    } else {
        let tensors=burn::store::burn_pack::Reader::from_file_exact(dir.join(WEIGHTS_FILE))
            .and_then(burn::store::burn_pack::Reader::into_tensors).map_err(|error|BundleError::Weights(error.to_string()))?;
        validate_intrinsic_weights(&tensors)?;
        None
    };

    let mut model = config.init(device).map_err(|error| BundleError::Config(error.to_string()))?;
    let weights_path = dir.join(WEIGHTS_FILE);
    load_native_weights(&mut model, &weights_path)?;
    model.same_entity_linker.set_precision(config.denoiser.precision);
    Ok(Bundle { dir: dir.to_owned(), config, model, tokenizer, tokenizer_files, manifest, validated_resume })
}

/// A copy at `target` (which must not exist) of the bundle at `source` with `model`'s weights
/// (H091 count fit): every other member is copied byte for byte and checked, and the weights keep
/// the source's parameter names, IDs, shapes and dtypes, so the optimizer inventory still holds and
/// training resumes from the copy as from the source.
pub fn write_weights_copy(source: &Path, target: &Path, model: &RelationExtractor) -> Result<(), BundleError> {
    if target.exists() { return Err(BundleError::Format(format!("{} exists; a weights copy needs a fresh directory", target.display()))); }
    let mut manifest = verified_bundle_manifest(source)?;
    std::fs::create_dir_all(target).map_err(io(target))?;
    for file in manifest.files.iter().filter(|file| file.file != WEIGHTS_FILE) {
        let to = target.join(&file.file);
        std::fs::copy(source.join(&file.file), &to).map_err(io(&to))?;
        if checksum(&to)? != file.sha256 { return Err(BundleError::Format(format!("{} changed while copied", file.file))); }
    }
    let weights = target.join(WEIGHTS_FILE);
    write_same_inventory(model, &source.join(WEIGHTS_FILE), &weights)?;
    let sha256 = checksum(&weights)?;
    manifest.files.iter_mut().find(|file| file.file == WEIGHTS_FILE).ok_or_else(|| BundleError::Format("source manifest lists no weights".into()))?.sha256 = sha256;
    let path = target.join(MANIFEST_FILE);
    std::fs::write(&path, serde_json::to_string_pretty(&manifest).expect("manifest serializes")).map_err(io(&path))
}

/// Writes `model`'s weights to `weights`, checked to keep the parameter names, IDs, shapes and dtypes
/// of the pack at `source`, so an optimizer inventory of the source still holds.
pub(crate) fn write_same_inventory(model: &RelationExtractor, source: &Path, weights: &Path) -> Result<(), BundleError> {
    use burn::store::burn_pack::Reader;
    let mut store = BurnpackStore::from_file(weights).overwrite(true);
    model.valid().save_into(&mut store).map_err(|error| BundleError::Weights(format!("{error:?}")))?;
    let identity = |path: &Path| -> Result<Vec<(String, Option<u64>, String, String)>, BundleError> {
        let tensors = Reader::from_file_exact(path).and_then(Reader::into_tensors).map_err(|error| BundleError::Weights(error.to_string()))?;
        validate_intrinsic_weights(&tensors)?;
        let mut identity = tensors.iter().map(|tensor| (tensor.name.clone(), tensor.param_id, format!("{:?}", tensor.shape), format!("{:?}", tensor.dtype))).collect::<Vec<_>>();
        identity.sort();
        Ok(identity)
    };
    if identity(source)? != identity(weights)? {
        return Err(BundleError::Format("the copy's parameter names, IDs, shapes or dtypes differ from the source".into()));
    }
    Ok(())
}

#[cfg(test)]
mod triplet_identity_tests {
    use super::*;

    #[test]
    fn wave5b_written_pack_inventory_and_hash_share_the_open_file_cpu() {
        use burn::nn::{Linear,LinearConfig};
        let device=Device::cpu();
        let layer:Linear=LinearConfig::new(4,3).init(&device);
        let root=std::env::temp_dir().join(format!("dre-written-pack-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let path=root.join(WEIGHTS_FILE);
        layer.save_into(&mut BurnpackStore::from_file(&path)).unwrap();
        let expected=checksum(&path).unwrap();
        // The fixture only unlinks the completed inode and keeps its mapped content intact.
        let (actual,reader)=unsafe {read_written_pack(&path)}.unwrap();
        assert_eq!(actual,expected);
        std::fs::remove_file(&path).unwrap();
        let tensors=reader.into_tensors().unwrap();
        let weight=tensors.iter().find(|tensor|tensor.name=="weight").unwrap();
        assert_eq!(weight.param_id,Some(layer.weight.id.val()));
        assert_eq!(weight.shape.iter().copied().collect::<Vec<_>>(),[4,3]);
        let saved=burn::store::bridge::to_data(weight).unwrap();
        let original=layer.weight.val().into_data();
        assert_eq!(saved,original);
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn native_metadata_records_soft_masked_process_and_output_allocation() {
        let config = RelationExtractorConfig::for_tokenizer(
            crate::config::TextConfig::new("fixture.model".into(), "0".repeat(64), 32),
            crate::config::OntologyConfig::synthetic(),
        );
        let switches = ablation_switches(&config);
        assert_eq!(switches["state_policy"], crate::config::STATE_POLICY);
        assert_eq!(switches["forward_policy"], crate::config::FORWARD_POLICY);
        assert_eq!(switches["reverse_policy"], crate::config::REVERSE_POLICY);
        assert_eq!(switches["completion_policy"], crate::config::COMPLETION_POLICY);
        for retired in ["feedback_policy", "refinement_steps", "joint_samples", "feedback_candidates", "noise_schedule", "precision", "pack_documents",
            "query_policy", "reverse_transitions",
            "packed_row_tokens", "proposal_seed_policy", "inference_proposal_seed_policy",
            "time_policy", "gaussian_noise", "grid_family", "grid_solver", "grid_solver_hash", "relation_grid_hash",
            "output_total_draws", "output_draws_per_call", "matching_proposal_draws", "document_states"] {
            assert!(!switches.contains_key(retired), "retired manifest switch: {retired}");
        }
        for key in ["sampling_seed", "joint_weighting_policy", "proposal_rng_policy"] {
            assert_ne!(switches[key], "null", "live manifest switch must name an existing field");
        }
    }

    #[test]
    fn native_weights_reject_missing_relation_definition_projection_without_silent_initialization_cpu() {
        use burn::nn::{Linear, LinearConfig};
        #[derive(Module, Debug)]
        struct Previous { encoder: Linear }
        #[derive(Module, Debug)]
        struct Current { encoder: Linear, relation_definition_projection: Linear }
        let device = Device::ndarray();
        let previous = Previous { encoder: LinearConfig::new(3,4).init(&device) };
        let root = std::env::temp_dir().join(format!("dre-strict-load-{}",burn::module::ParamId::new().val()));
        std::fs::create_dir(&root).unwrap();
        let weights = root.join(WEIGHTS_FILE);
        previous.save_into(&mut BurnpackStore::from_file(&weights)).unwrap();
        let mut current = Current { encoder: LinearConfig::new(3,4).init(&device),
            relation_definition_projection: Linear {
                weight: burn::module::Param::from_tensor(burn::prelude::Tensor::eye(4,&device)), bias: None,
            } };
        assert!(load_native_weights(&mut current,&weights).is_err());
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
        assert!(verified_bundle_manifest(&root).is_err());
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

#[cfg(test)]
#[path = "checkpoint_optimizer_tests.rs"]
mod optimizer_tests;
