//! Native triplet training bundles and atomic latest/best replacement.
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::LazyLock;
use burn::module::ParamGroup;
use burn::optim::{AdamW, AdamWConfig, ModuleOptimizer, Optimizer};
use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};
use crate::{RelationExtractor, RelationExtractorConfig};
use super::checkpoint_bundle::{BundleError, BundleState, FileChecksum, TokenizerFiles, MANIFEST_FILE, checksum, save_bundle_with_inventory};
use super::production_circuit_optimizer::{CIRCUIT_MOMENTUM_FILE, CircuitMomentum};

pub const RESUME_FILE: &str = "resume.json";
pub const OPTIMIZER_FILE: &str = "optimizer.bpk";
pub const TRANSFER_FILE: &str = "tensor_transfer.json";
pub const OPTIMIZER_INVENTORY_FILE: &str = "optimizer_inventory.json";
pub const NONFINITE_GRADIENT_RETRY_EXHAUSTED: &str = "nonfinite gradient retry exhausted:";
pub const INVALID_PROBABILITY_OUTPUT: &str = "invalid probability output:";

#[derive(Clone)]
struct LngramTableAdamW(AdamW);
impl Optimizer for LngramTableAdamW {
    type State<const D: usize> = <AdamW as Optimizer>::State<D>;
    fn step<const D: usize>(&self, lr: f64, tensor: Tensor<D>, grad: Tensor<D>,
        state: Option<Self::State<D>>) -> (Tensor<D>, Option<Self::State<D>>) {
        self.0.step(lr * crate::config::LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER, tensor, grad, state)
    }
    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> { AdamW::to_device(state, device) }
}
/// The soft-mask path's scalars, S1's six Eq.(3) scalars and the soft-evidence strengths κ
/// (S1 App. B.1): the paper's constant rate, not the backbone's schedule, no weight decay. They
/// joined the run late in its cosine decay (step 7992 of 10000), where the shared schedule left
/// them ≈ 2.6 logits of travel in total; κ has the same O(1) range (2026-11-20).
#[derive(Clone)]
struct SoftMaskAdamW(AdamW, f64);
impl Optimizer for SoftMaskAdamW {
    type State<const D: usize> = <AdamW as Optimizer>::State<D>;
    fn step<const D: usize>(&self, _scheduled: f64, tensor: Tensor<D>, grad: Tensor<D>,
        state: Option<Self::State<D>>) -> (Tensor<D>, Option<Self::State<D>>) {
        self.0.step(self.1, tensor, grad, state)
    }
    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> { AdamW::to_device(state, device) }
}
/// The soft-mask parameters of the denoiser (S1 Eq.(3) scalars per family and κ).
static SOFT_MASK: LazyLock<ParamGroup> = LazyLock::new(|| ParamGroup::from_regex(
    r"^denoiser\.(soft_mask_relation\.[0-2]|soft_mask_endpoint\.[0-2]|soft_evidence)$"
).expect("soft-mask parameter paths"));
/// Install parameter groups before loading moments, so a native resume preserves every clock.
pub fn production_optimizer(config: &crate::config::OptimizerConfig) -> ModuleOptimizer {
    let adam = AdamWConfig::new().with_beta_1(config.beta_1 as f32).with_beta_2(config.beta_2 as f32)
        .with_epsilon(config.epsilon as f32).with_weight_decay(config.weight_decay as f32);
    let optimizer = adam.init();
    let optimizer = optimizer.with_group((*SOFT_MASK).clone(), SoftMaskAdamW(adam.clone().with_weight_decay(0.0).build(),
        config.soft_mask_learning_rate), None);
    if !config.lngram_tables_reference_rule { return optimizer; }
    static TABLES: LazyLock<ParamGroup> = LazyLock::new(|| ParamGroup::from_regex(
        r"^encoder\.backbone\.stages\.[0-9]+\.operator\.Lngram\.tables\.[0-9]+\.weight$"
    ).expect("Lngram parameter paths"));
    optimizer.with_group((*TABLES).clone(),
        LngramTableAdamW(adam.with_weight_decay(crate::config::LNGRAM_TABLE_WEIGHT_DECAY as f32).build()), None)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResumeState {
    pub version: u32,
    pub next_step: usize,
    pub total_steps: usize,
    pub elapsed_seconds: f64,
    pub consumed_tokens: u64,
    pub rng_seed: u64,
    pub accumulation: usize,
    pub batch_documents: usize,
    pub batch_tokens: usize,
    pub packing: super::production_packing::MicrobatchLimits,
    pub packing_policy: String,
    /// Best and latest selection-score F1 over REDFM and ReDocRED, not pooled validation F1.
    pub best_f1: Option<f64>,
    pub latest_f1: Option<f64>,
    /// Missing in earlier version-1 states; production resume resets their pooled-F1 selection.
    #[serde(default)]
    pub selection_score_identity: Option<String>,
    pub loader: serde_json::Value,
    pub validation_identity: String,
    pub validation_per_shard: usize,
    pub recorded_options: serde_json::Value,
    /// Immutable one-time migration provenance, also stored as a checksummed sidecar.
    pub tensor_transfer: Option<serde_json::Value>,
    pub nonfinite_gradient_retries: u64,
    pub nonfinite_gradient_failures: u64,
    pub failed_batch: Option<String>,
}
impl ResumeState {
    pub fn learning_rate(&self, optimizer: &crate::config::OptimizerConfig, step: usize) -> f64 {
        optimizer.learning_rate_at(step, self.total_steps)
    }
    pub fn record_selection(&mut self, selection_score: f64) -> bool {
        self.latest_f1 = Some(selection_score);
        if !selection_score.is_finite() || self.best_f1.is_some_and(|best| selection_score <= best) { return false; }
        self.best_f1 = Some(selection_score); true
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 || self.accumulation == 0 || self.batch_documents == 0
            || self.packing_policy != super::production_packing::PACKING_POLICY
            || !self.elapsed_seconds.is_finite() || self.elapsed_seconds < 0.0 {
            return Err("invalid native triplet resume state".into());
        }
        Ok(())
    }
}
fn error(path: &Path, error: impl std::fmt::Display) -> BundleError { BundleError::Io(path.to_owned(), error.to_string()) }

pub fn cleanup_incomplete_bundles(root: &Path) -> Result<(), BundleError> {
    for name in [".latest.tmp", ".best.tmp"] {
        let path = root.join(name);
        if path.exists() { std::fs::remove_dir_all(&path).map_err(|e| error(&path, e))?; }
    }
    Ok(())
}
pub fn read_resume(dir: &Path) -> Result<ResumeState, BundleError> {
    let path = dir.join(RESUME_FILE);
    let state: ResumeState = serde_json::from_slice(&std::fs::read(&path).map_err(|e| error(&path, e))?)
        .map_err(|e| BundleError::Json(path, e.to_string()))?;
    state.validate().map_err(BundleError::Format)?;
    Ok(state)
}
/// Exchange two durable bundle directories without removing either generation.
pub(crate) fn exchange_bundle_directories(left:&Path,right:&Path)->Result<(),BundleError> {
    let old=CString::new(left.as_os_str().as_bytes()).map_err(|e|error(left,e))?;
    let new=CString::new(right.as_os_str().as_bytes()).map_err(|e|error(right,e))?;
    unsafe extern "C" {
        fn renameat2(old_dir:i32,old_path:*const std::ffi::c_char,new_dir:i32,new_path:*const std::ffi::c_char,flags:u32)->i32;
    }
    if unsafe {renameat2(-100,old.as_ptr(),-100,new.as_ptr(),2)}!=0 {
        return Err(error(right,std::io::Error::last_os_error()));
    }
    for path in [left,right] {
        let parent=path.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
        File::open(parent).and_then(|file|file.sync_all()).map_err(|e|error(parent,e))?;
    }
    Ok(())
}
pub(crate) fn commit(temp: &Path, target: &Path) -> Result<(), BundleError> {
    if target.exists() {
        exchange_bundle_directories(temp,target)?;
        std::fs::remove_dir_all(temp).map_err(|e| error(temp, e))?;
    } else { std::fs::rename(temp, target).map_err(|e| error(target, e))?; }
    File::open(target.parent().expect("bundle parent")).and_then(|file| file.sync_all()).map_err(|e| error(target, e))
}

/// Publish a new bundle without ever replacing an existing path, including a racing creator.
pub(crate) fn publish_new_bundle(temp: &Path, target: &Path) -> Result<(), BundleError> {
    let old=CString::new(temp.as_os_str().as_bytes()).map_err(|e|error(temp,e))?;
    let new=CString::new(target.as_os_str().as_bytes()).map_err(|e|error(target,e))?;
    unsafe extern "C" {
        fn renameat2(old_dir:i32,old_path:*const std::ffi::c_char,new_dir:i32,new_path:*const std::ffi::c_char,flags:u32)->i32;
    }
    // RENAME_NOREPLACE is required: ordinary rename can overwrite an empty target directory.
    if unsafe {renameat2(-100,old.as_ptr(),-100,new.as_ptr(),1)}!=0 {
        return Err(error(target,std::io::Error::last_os_error()));
    }
    let parent=target.parent().filter(|path|!path.as_os_str().is_empty()).unwrap_or(Path::new("."));
    File::open(parent).and_then(|file|file.sync_all()).map_err(|e|error(parent,e))
}

pub fn save_production_bundle(root: &Path, name: &str, model: &RelationExtractor,
    config: &RelationExtractorConfig, tokenizer: &TokenizerFiles, optimizer: &ModuleOptimizer,
    momentum: &CircuitMomentum, resume: &ResumeState) -> Result<(), BundleError> {
    if !matches!(name, "latest" | "best") { return Err(BundleError::Format("invalid production bundle destination".into())); }
    resume.validate().map_err(BundleError::Format)?;
    if resume.selection_score_identity.as_deref()!=Some(crate::config::SELECTION_POLICY) {
        return Err(BundleError::Format("training bundles require the current selection identity; previous best/latest values are provenance only".into()));
    }
    if name == "best" && resume.best_f1.is_none() {
        return Err(BundleError::Format("best requires triplet extraction validation selection".into()));
    }
    std::fs::create_dir_all(root).map_err(|e| error(root, e))?;
    let temp = root.join(format!(".{name}.tmp"));
    if temp.exists() { std::fs::remove_dir_all(&temp).map_err(|e| error(&temp, e))?; }
    let (mut manifest,weights) = save_bundle_with_inventory(&temp, model, config, tokenizer,
        BundleState { phase: 2, optimizer_steps: resume.next_step })?;
    manifest.files.extend(write_training_state(&temp, optimizer, momentum, resume)?);
    let optimizer_sha256=&manifest.files.iter().find(|entry|entry.file==OPTIMIZER_FILE)
        .expect("saved optimizer checksum").sha256;
    let inventory=write_optimizer_inventory_with_weights(&temp,&weights,optimizer_sha256)?;
    manifest.files.push(inventory);
    manifest.ablation_switches.insert("source_query_formula".into(), "next_power_of_two(max(256,ceil(tokens/2)))".into());
    manifest.ablation_switches.insert("selection_metric".into(), crate::config::SELECTION_POLICY.into());
    manifest.ablation_switches.insert("candidate_selection_policy".into(), crate::config::CANDIDATE_SELECTION_POLICY.into());
    manifest.ablation_switches.insert("selection_local_attention_policy".into(), crate::config::LOCAL_ATTENTION_POLICY.into());
    let path = temp.join(MANIFEST_FILE);
    std::fs::write(&path, serde_json::to_vec_pretty(&manifest).map_err(|e| BundleError::Json(path.clone(), e.to_string()))?)
        .map_err(|e| error(&path, e))?;
    for entry in std::fs::read_dir(&temp).map_err(|e| error(&temp, e))? {
        let path = entry.map_err(|e| error(&temp, e))?.path();
        OpenOptions::new().read(true).open(&path).and_then(|file| file.sync_all()).map_err(|e| error(&path, e))?;
    }
    File::open(&temp).and_then(|file| file.sync_all()).map_err(|e| error(&temp, e))?;
    commit(&temp, &root.join(name))
}

fn write_training_state(temp: &Path, optimizer: &ModuleOptimizer, momentum: &CircuitMomentum, resume: &ResumeState) -> Result<Vec<FileChecksum>, BundleError> {
    resume.validate().map_err(BundleError::Format)?;
    optimizer.save(temp.join(OPTIMIZER_FILE)).map_err(|e| BundleError::Weights(format!("optimizer: {e:?}")))?;
    let path = temp.join(RESUME_FILE);
    std::fs::write(&path, serde_json::to_vec_pretty(resume).map_err(|e| BundleError::Json(path.clone(), e.to_string()))?)
        .map_err(|e| error(&path, e))?;
    momentum.save(temp).map_err(BundleError::Format)?;
    let mut files = Vec::new();
    for name in [OPTIMIZER_FILE, RESUME_FILE, CIRCUIT_MOMENTUM_FILE] {
        files.push(FileChecksum { file: name.into(), sha256: checksum(&temp.join(name))? });
    }
    if let Some(transfer) = &resume.tensor_transfer {
        let path = temp.join(TRANSFER_FILE);
        std::fs::write(&path, serde_json::to_vec_pretty(transfer).map_err(|e| BundleError::Json(path.clone(), e.to_string()))?)
            .map_err(|e| error(&path, e))?;
        files.push(FileChecksum { file: TRANSFER_FILE.into(), sha256: checksum(&path)? });
    }
    Ok(files)
}

/// The mean fact count C of the exhaustive training documents and their number: per document
/// the distinct positive (subject entity, object entity, label) judgements with a label its
/// schema targets, over every training record of an exhaustive source that fits the encoder (the
/// documents training reads). The chain's stop weights start at the hazard 1/(1 + mean C), the
/// maximum-likelihood constant hazard of a geometric count (plan §B4), for fresh and converted
/// models alike.
pub fn mean_exhaustive_facts(config:&RelationExtractorConfig,prepared_root:&Path,tokenizer:&dre_text::SentencePieceTokenizer)
    ->Result<(f64,usize),String> {
    use std::io::BufRead;
    let labels=crate::schema_domain::native_label_indices(&config.ontology)?;
    let no_relation=config.no_relation_label();
    let (mut documents,mut facts)=(0usize,0usize);
    for (path,source,_) in super::production_data::prepared_paths(prepared_root,"train")? {
        if !super::production_triplet::exhaustive_source(&source) {continue;}
        let file=File::open(&path).map_err(|e|format!("{}: {e}",path.display()))?;
        for line in std::io::BufReader::new(file).lines() {
            let line=line.map_err(|e|format!("{}: {e}",path.display()))?;
            if line.trim().is_empty() {continue;}
            let record:crate::data::Record=serde_json::from_str(&line).map_err(|e|format!("{}: {e}",path.display()))?;
            let Some(example)=super::production_data::prepare_example(record,tokenizer,&labels,config.encoder.max_tokens)? else {continue};
            let mut distinct=std::collections::BTreeSet::new();
            for gold in &example.gold {
                if gold.label!=no_relation&&crate::schema_domain::relation_target(config,&example.output_schema,gold.label)? {
                    distinct.insert((gold.subject,gold.object,gold.label));
                }
            }
            documents+=1;facts+=distinct.len();
        }
    }
    if documents==0 {return Err(format!("no exhaustive training documents under {}",prepared_root.display()));}
    Ok((facts as f64/documents as f64,documents))
}

/// An inventory receipt records the actual live Adam pack, including intentionally
/// unused neural parameters. It does not synthesize missing historical state.
pub(crate) fn optimizer_inventory_receipt(
    weights:&[burn::store::burn_pack::Tensor],
    paths:&std::collections::BTreeMap<String,String>,
    scalars:&std::collections::BTreeMap<String,burn::store::burn_pack::Scalar>,
    optimizer_sha256:&str,
)->Result<serde_json::Value,BundleError> {
    use super::checkpoint_bundle::is_intrinsic_parameter;
    let parameters=weights.iter().filter_map(|parameter|parameter.param_id.map(|id|serde_json::json!({
        "parameter_id":id,"path":parameter.name,"shape":parameter.shape,"dtype":format!("{:?}",parameter.dtype),
        "optimizer":if is_intrinsic_parameter(&parameter.name) {"intrinsic_eq9_no_state"}
            else if paths.contains_key(&id.to_string()) {"serialized_neural_adam"} else {"unused_neural_no_adam"}
    }))).collect::<Vec<_>>();
    let scalars=scalars.iter().map(|(key,value)|usize::try_from(*value)
        .map(|value|(key,value)).map_err(|error|BundleError::Format(error.to_string())))
        .collect::<Result<std::collections::BTreeMap<_,_>,_>>()?;
    Ok(serde_json::json!({"format":"dre-native-mixed-optimizer-inventory-1",
        "intrinsic_circuit_optimizer":crate::config::CIRCUIT_OPTIMIZER_POLICY,
        "optimizer_sha256":optimizer_sha256,
        "parameters":parameters,"adam_paths":paths,"adam_scalars":scalars}))
}

pub(crate) fn write_optimizer_inventory(dir:&Path)->Result<FileChecksum,BundleError> {
    use burn::store::burn_pack::Reader;
    use super::checkpoint_bundle::WEIGHTS_FILE;
    let weights=Reader::from_file_exact(dir.join(WEIGHTS_FILE))
        .and_then(Reader::into_tensors).map_err(|error|BundleError::Weights(error.to_string()))?;
    write_optimizer_inventory_with_weights(dir,&weights,&checksum(&dir.join(OPTIMIZER_FILE))?)
}

fn write_optimizer_inventory_with_weights(
    dir:&Path,weights:&[burn::store::burn_pack::Tensor],optimizer_sha256:&str,
)->Result<FileChecksum,BundleError> {
    use burn::store::burn_pack::Reader;
    use super::checkpoint_bundle::validate_native_optimizer_inventory;
    let optimizer=Reader::from_file_exact(dir.join(OPTIMIZER_FILE))
        .map_err(|error|BundleError::Weights(error.to_string()))?;
    let paths=optimizer.metadata().clone();
    let scalars=optimizer.scalars().clone();
    let moments=optimizer.into_tensors().map_err(|error|BundleError::Weights(error.to_string()))?;
    validate_native_optimizer_inventory(weights,&moments,&paths,&scalars)?;
    let receipt=optimizer_inventory_receipt(weights,&paths,&scalars,optimizer_sha256)?;
    let path=dir.join(OPTIMIZER_INVENTORY_FILE);
    std::fs::write(&path,serde_json::to_vec_pretty(&receipt)
        .map_err(|error|BundleError::Json(path.clone(),error.to_string()))?).map_err(|e|error(&path,e))?;
    Ok(FileChecksum {file:OPTIMIZER_INVENTORY_FILE.into(),sha256:checksum(&path)?})
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The soft-mask group holds exactly the denoiser's six λ scalars and two-entry κ.
    #[test]
    fn soft_mask_group_holds_exactly_the_soft_mask_parameters_cpu() {
        use burn::module::{Module, ModuleVisitor, Param};
        struct Paths {path: Vec<String>, matched: Vec<String>, total: usize}
        impl ModuleVisitor for Paths {
            fn enter_module(&mut self, name: &str, _: &str) { self.path.push(name.to_string()); }
            fn exit_module(&mut self, _: &str, _: &str) { self.path.pop(); }
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.total += 1;
                let path = self.path.join(".");
                if SOFT_MASK.matches(&param.id, Some(&path)) { self.matched.push(path); }
            }
        }
        let device = Device::ndarray();
        let denoiser = dre_relations::triplet_head::TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
            .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(&device);
        let mut paths = Paths {path: vec!["denoiser".into()], matched: Vec::new(), total: 0};
        denoiser.visit(&mut paths);
        paths.matched.sort();
        assert_eq!(paths.matched, ["denoiser.soft_evidence", "denoiser.soft_mask_endpoint.0", "denoiser.soft_mask_endpoint.1",
            "denoiser.soft_mask_endpoint.2", "denoiser.soft_mask_relation.0", "denoiser.soft_mask_relation.1",
            "denoiser.soft_mask_relation.2"]);
        assert!(paths.total > 7);
    }
    use burn::nn::LinearConfig;
    use burn::optim::GradientsParams;
    use serde_json::json;
    #[test]
    fn native_training_state_roundtrip_retains_transfer_checksums_and_adam_clocks_cpu() {
        let device = Device::ndarray().autodiff();
        let mut model = LinearConfig::new(1,1).with_bias(false).init(&device);
        let config = crate::config::OptimizerConfig::new();
        let mut optimizer = production_optimizer(&config);
        for _ in 0..3 {
            let gradients = GradientsParams::from_grads(model.forward(Tensor::<2>::ones([1,1],&device)).sum().backward(),&model);
            model = optimizer.step(0.01,model,gradients);
        }
        let root = std::env::temp_dir().join(format!("dre-triplet-resume-{}-{}",std::process::id(),model.weight.id.val()));
        std::fs::create_dir(&root).unwrap();
        let transfer = json!({"format":"dre-v10-to-triplet-tensor-transfer-1","source_optimizer_steps":9646,"copied":["encoder.weight"],"new":["denoiser.step_bias"]});
        let state = ResumeState {version:1,next_step:3,total_steps:10,elapsed_seconds:1.5,consumed_tokens:42,
            rng_seed:71,accumulation:1,batch_documents:1,batch_tokens:0,
            packing:super::super::production_packing::MicrobatchLimits {row_tokens:256,row_slots:256,max_padded_tokens:256,
                max_padded_slots:256,length_bucket:32,max_document_tokens:512},
            packing_policy:super::super::production_packing::PACKING_POLICY.into(),best_f1:None,latest_f1:None,
            selection_score_identity:Some(crate::eval::production_validation::SELECTION_SCORE_IDENTITY.into()),
            loader:json!({"next_sequence":9}),validation_identity:"fixed".into(),validation_per_shard:1,
            recorded_options:json!({"steps":10}),tensor_transfer:Some(transfer.clone()),nonfinite_gradient_retries:0,
            nonfinite_gradient_failures:0,failed_batch:None};
        let momentum = CircuitMomentum::zeros(4,&device);
        let files = write_training_state(&root,&optimizer,&momentum,&state).unwrap();
        for file in &files {assert_eq!(file.sha256,checksum(&root.join(&file.file)).unwrap());}
        assert_eq!(files.len(),4);
        assert!(CircuitMomentum::load(&root,&device).is_ok());
        let restored = read_resume(&root).unwrap();
        assert_eq!(serde_json::to_value(&restored).unwrap(),serde_json::to_value(&state).unwrap());
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&std::fs::read(root.join(TRANSFER_FILE)).unwrap()).unwrap(),transfer);
        let mut resumed = production_optimizer(&config).load(root.join(OPTIMIZER_FILE)).unwrap();
        let replay = model.clone();
        let gradients = |value:&burn::nn::Linear| GradientsParams::from_grads(value.forward(Tensor::<2>::ones([1,1],&device)).sum().backward(),value);
        let left = gradients(&model);let right = gradients(&replay);
        model = optimizer.step(0.01,model,left);
        let replay = resumed.step(0.01,replay,right);
        assert_eq!(model.weight.val().to_data(),replay.weight.val().to_data());
        let left = burn::store::burn_pack::Reader::from_bytes(optimizer.into_bytes().unwrap()).unwrap();
        let right = burn::store::burn_pack::Reader::from_bytes(resumed.into_bytes().unwrap()).unwrap();
        assert_eq!(left.scalars(),right.scalars());
        assert_eq!(left.metadata(),right.metadata());
        std::fs::remove_dir_all(root).unwrap();
    }
}
