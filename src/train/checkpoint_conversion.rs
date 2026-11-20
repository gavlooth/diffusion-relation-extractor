//! Offline, immutable-source checkpoint conversion and fresh-optimizer weight averaging.
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};
use burn::{module::ParamId, store::{ModuleSnapshot, bridge, burn_pack::{Reader, Scalar, Tensor, Writer}}, tensor::{DType, TensorData}};
use serde_json::{Value, json};
use crate::config::RelationExtractorConfig;
use super::checkpoint_bundle::{BundleError, BundleManifest, FileChecksum, CONFIG_FILE, MANIFEST_FILE, WEIGHTS_FILE, ablation_switches, checksum};
use super::dataset_label_conversion::{TemporaryBundle, closed_bundle, invalid, io, read_json, write_json};
use super::production_checkpoint::{OPTIMIZER_FILE, production_optimizer, publish_new_bundle, read_resume};
mod capacity;
pub use capacity::CAPACITY_FILE;

pub const AVERAGE_FILE: &str = "weight_average.json";
/// Model id of the Gaussian form (the diffusion-basis runs) that `convert_to_current` reads.
pub(crate) const GAUSSIAN_MODEL: &str = "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12";
/// Model id of the pre-count form (H043 start-7992) that `convert_to_current` reads.
pub(crate) const PRE_COUNT_MODEL: &str = "multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11";
/// Validation score identity of both stored forms.
pub(crate) const STORED_SELECTION_SCORE: &str = "gaussian_diffusion_native_validation_micro_f1_v2";
/// Count network format of the Gaussian form (summary columns read the Gaussian count field).
pub(crate) const STORED_COUNT_NETWORK_FORMAT: &str = "dre-count-network-2";
/// Learned evidence strength and confidence gate of the pre-count form.
pub(crate) const PRE_COUNT_FAMILIES: [&str;4] = ["denoiser.soft_fields.strength","denoiser.soft_fields.scale",
    "denoiser.soft_fields.slope","denoiser.soft_fields.threshold"];
/// Noise-level input of both stored forms (the masked posterior does not depend on time, design §A4).
pub(crate) const TIME_FAMILIES: [&str;4] = ["denoiser.time_input.weight","denoiser.time_input.bias",
    "denoiser.time_output.weight","denoiser.time_output.bias"];
/// Self-conditioning projections of the Gaussian form (the soft mask is the one input path, design §B1).
pub(crate) const SELF_CONDITIONING: [&str;3] = ["denoiser.previous_relation.weight",
    "denoiser.previous_subject.weight","denoiser.previous_object.weight"];
/// Parameter families the converter initialises from the current model: the soft-mask scalars
/// (ω_s, ω_a, ω_b per family, design §B1).
pub(crate) const NEW_FAMILIES: [&str;1] = ["denoiser.soft_mask_"];
/// Config keys and manifest identities only the stored forms have.
const STORED_CONFIG_KEYS: [&str;1] = ["time_policy"];
const STORED_SWITCHES: [&str;6] = ["time_policy","gaussian_noise","grid_family","grid_solver","grid_solver_hash","relation_grid_hash"];
const AVERAGE_FORMAT: &str = "dre-weight-average-1";
fn weights_error(e: impl ToString) -> BundleError { BundleError::Weights(e.to_string()) }
fn new_output(source: &Path, target: &Path) -> Result<TemporaryBundle, BundleError> {
    if target.symlink_metadata().is_ok() { return Err(invalid("output must be a new directory")); }
    let parent = target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if std::fs::canonicalize(parent).map_err(|e| io(parent,e))?.starts_with(std::fs::canonicalize(source).map_err(|e| io(source,e))?) {
        return Err(invalid("output must be outside the preserved source bundle"));
    }
    TemporaryBundle::new(parent)
}
fn unchanged(source: &Path, manifest: &BundleManifest, hash: &str) -> Result<(), BundleError> {
    if closed_bundle(source)? != *manifest || checksum(&source.join(MANIFEST_FILE))? != hash {
        return Err(invalid("source changed during checkpoint conversion"));
    }
    Ok(())
}
fn copy_members(source: &Path, target: &Path, manifest: &BundleManifest, skip: &[&str]) -> Result<(), BundleError> {
    for file in &manifest.files {
        if skip.contains(&file.file.as_str()) { continue; }
        let to = target.join(&file.file);
        std::fs::copy(source.join(&file.file), &to).map_err(|e| io(&to,e))?;
        if checksum(&to)? != file.sha256 { return Err(invalid("source changed during copy")); }
    }
    Ok(())
}
fn update_files(dir: &Path, manifest: &mut BundleManifest, names: &[&str]) -> Result<(), BundleError> {
    for name in names {
        let hash = checksum(&dir.join(name))?;
        if let Some(file) = manifest.files.iter_mut().find(|f| f.file == *name) { file.sha256 = hash; }
        else { manifest.files.push(FileChecksum {file: (*name).into(), sha256: hash}); }
    }
    Ok(())
}
fn write_pack(path: &Path, tensors: Vec<Tensor>, metadata: BTreeMap<String,String>, scalars: BTreeMap<String,Scalar>) -> Result<(), BundleError> {
    let mut writer = Writer::new(tensors);
    for (key,value) in metadata { writer = writer.with_metadata(&key,&value); }
    for (key,value) in scalars { writer = writer.with_scalar(&key,value); }
    writer.write_to_file(path).map_err(weights_error)
}
fn shape_is(tensor: &Tensor, shape: &[usize]) -> bool { tensor.shape.iter().copied().eq(shape.iter().copied()) }
fn float_dtype(dtype: DType) -> bool { matches!(dtype, DType::F32 | DType::F16 | DType::BF16) }
fn parameter_map(tensors: &[Tensor]) -> Result<BTreeMap<u64, &Tensor>, BundleError> {
    let mut names = BTreeSet::new();
    let mut ids = BTreeMap::new();
    for tensor in tensors {
        if !names.insert(&tensor.name) { return Err(invalid("duplicate model tensor name")); }
        if let Some(id) = tensor.param_id {
            if !float_dtype(tensor.dtype) || ids.insert(id,tensor).is_some() { return Err(invalid("unsupported parameter dtype or duplicate parameter ID")); }
        }
    }
    if !tensors.iter().any(|t| t.name.starts_with("encoder.") && t.param_id.is_some()) { return Err(invalid("model lacks encoder parameters")); }
    Ok(ids)
}

fn tensor_inventory(tensors:&[Tensor]) -> Result<Vec<Value>,BundleError> {
    tensors.iter().map(|tensor| {
        let bytes=tensor.to_bytes().map_err(weights_error)?;
        Ok(json!({"name":tensor.name,"parameter_id":tensor.param_id,"dtype":format!("{:?}",tensor.dtype),
            "shape":tensor.shape,"payload_sha256":dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes))}))
    }).collect()
}

/// Average native weights without attaching any source checkpoint's stale Adam state.
/// The newest cursor/schedule is retained explicitly as a warm initialization policy.
pub fn average_weights(output: &Path, inputs: &[PathBuf]) -> Result<Value, BundleError> {
    if inputs.len()<2 { return Err(invalid("at least two inputs required")); }
    let manifests = inputs.iter().map(|p| closed_bundle(p)).collect::<Result<Vec<_>,_>>()?;
    let hashes = inputs.iter().map(|p| checksum(&p.join(MANIFEST_FILE))).collect::<Result<Vec<_>,_>>()?;
    let newest = (0..inputs.len()).max_by_key(|&i| manifests[i].optimizer_steps).unwrap();
    let configs = inputs.iter().map(|p| RelationExtractorConfig::from_bundle_value(read_json(&p.join(CONFIG_FILE))?).map_err(BundleError::Config)).collect::<Result<Vec<_>,_>>()?;
    for ((config,manifest),path) in configs.iter().zip(&manifests).zip(inputs) {
        let resume=super::checkpoint_bundle::verified_training_resume(path,manifest)?;
        serde_json::from_value::<super::production_loop::ProductionOptions>(resume.recorded_options.clone())
            .map_err(|e| invalid(format!("native average recorded runtime options: {e}")))?;
        if resume.next_step!=manifest.optimizer_steps || resume.recorded_options["freeze_encoder"].as_bool()!=Some(config.train.freeze_encoder) {
            return Err(invalid("average input resume/manifest clock or freeze state differs"));
        }
        if serde_json::to_value(config).map_err(invalid)? != serde_json::to_value(&configs[newest]).map_err(invalid)? { return Err(invalid("checkpoint configurations differ")); }
        for (key,value) in ablation_switches(config) {
            if manifest.ablation_switches.get(&key) != Some(&value) { return Err(invalid(format!("native checkpoint policy differs: {key}"))); }
        }
    }
    let mut tables = Vec::new();
    let mut metadata = BTreeMap::new();
    let mut scalars = BTreeMap::new();
    for (i,path) in inputs.iter().enumerate() {
        let reader = Reader::from_file_exact(path.join(WEIGHTS_FILE)).map_err(weights_error)?;
        if i==newest { metadata=reader.metadata().clone(); scalars=reader.scalars().clone(); }
        let table=reader.into_tensors().map_err(weights_error)?;
        parameter_map(&table)?;
        tables.push(table);
    }
    let reference=&tables[newest];
    for table in &tables {
        if table.len()!=reference.len() { return Err(invalid("tensor counts differ")); }
        for (a,b) in table.iter().zip(reference) {
            if a.name!=b.name || a.dtype!=b.dtype || a.shape!=b.shape || a.param_id.is_some()!=b.param_id.is_some() { return Err(invalid(format!("tensor metadata differs for {}",b.name))); }
        }
    }
    let mut tensors=Vec::with_capacity(reference.len());
    let mut float_parameters=0;
    let mut float_elements=0;
    for (index,tensor) in reference.iter().enumerate() {
        if tensor.param_id.is_none() { tensors.push(tensor.clone()); continue; }
        float_parameters+=1;
        float_elements+=tensor.shape.iter().product::<usize>();
        let sources:Vec<_>=tables.iter().map(|t| t[index].clone()).collect();
        let dtype=tensor.dtype;
        let shape=tensor.shape.clone();
        let intrinsic=super::checkpoint_bundle::is_intrinsic_parameter(&tensor.name);
        tensors.push(Tensor::deferred(tensor.name.clone(),dtype,shape.clone(),tensor.param_id,tensor.byte_len(),move || {
            let mut values=bridge::to_data(&sources[0])?.iter::<f64>().collect::<Vec<_>>();
            for source in &sources[1..] {
                for (sum,value) in values.iter_mut().zip(bridge::to_data(source)?.iter::<f64>()) {
                    if intrinsic {
                        let maximum=(*sum).max(value);
                        *sum=maximum+((*sum-maximum).exp()+(value-maximum).exp()).ln();
                    } else { *sum+=value; }
                }
            }
            let divisor=if intrinsic {(sources.len() as f64).ln()}else{sources.len() as f64};
            for value in &mut values {
                if intrinsic { *value-=divisor; } else { *value/=divisor; }
                if !value.is_finite() { return Err(burn::store::burn_pack::Error::ValidationError("nonfinite mean".into())); }
            }
            if intrinsic {
                let width=*shape.last().expect("validated intrinsic probability rows");
                for row in values.chunks_mut(width) {
                    let maximum=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                    let normalizer=row.iter().map(|value|(*value-maximum).exp()).sum::<f64>().ln();
                    for value in row { *value=(*value-maximum)-normalizer; }
                }
            }
            Ok(TensorData::new(values,shape.clone()).convert_dtype(dtype).into_bytes())
        }));
    }
    let parent=output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let parent=std::fs::canonicalize(parent).map_err(|e| io(parent,e))?;
    for input in inputs {
        if parent.starts_with(std::fs::canonicalize(input).map_err(|e| io(input,e))?) {
            return Err(invalid("average output must be outside every source bundle"));
        }
    }
    let temporary=new_output(&inputs[newest],output)?;
    // Do not inherit any previous average's provenance under the new average's name.
    copy_members(&inputs[newest],&temporary.0,&manifests[newest],&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE,
        super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    production_optimizer(&configs[newest].train.optimizer).save(temporary.0.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":AVERAGE_FORMAT,"inputs":inputs,"source_manifest_sha256":hashes,
        "source_files":manifests.iter().map(|m| &m.files).collect::<Vec<_>>(),
        "output":output,"newest":inputs[newest],"steps":manifests.iter().map(|m| m.optimizer_steps).collect::<Vec<_>>(),
        "tensors":reference.len(),"float_parameters":float_parameters,"float_elements":float_elements,
        "accumulation":"f64; neural coordinate mean, intrinsic probability mean stored as normalized log weights; rounded to source dtype",
        "intrinsic_circuit_optimizer":crate::config::CIRCUIT_OPTIMIZER_POLICY,"optimizer_treatment":"fresh_optimizer_initialization",
        "cursor_rng_schedule":"copied unchanged from newest as initialization policy, not exact Adam resume","resume_changed_fields":[]});
    write_json(&temporary.0.join(AVERAGE_FILE),&report)?;
    let mut manifest=manifests[newest].clone();
    manifest.ablation_switches.insert("weight_average".into(),AVERAGE_FORMAT.into());
    manifest.ablation_switches.insert("optimizer_treatment".into(),"fresh_optimizer_initialization".into());
    update_files(&temporary.0,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE,AVERAGE_FILE,
        super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    for ((path,original),hash) in inputs.iter().zip(&manifests).zip(&hashes) { unchanged(path,original,hash)?; }
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,output)?;
    Ok(report)
}

pub const SOFT_MASKED_CONVERSION_FILE: &str = "soft_masked_conversion.json";
const SOFT_MASKED_CONVERSION_FORMAT: &str = "dre-soft-masked-conversion-1";

/// Write `target` as `source`'s identity in `section`, recording a change.
fn set_identity(config:&mut Value,section:Option<&str>,key:&str,target:&str,changes:&mut BTreeMap<String,Value>)->Result<(),BundleError> {
    let object=match section {Some(section)=>&mut config[section],None=>config};
    let object=object.as_object_mut().ok_or_else(||invalid("source config section is not an object"))?;
    let source=object.insert(key.into(),json!(target)).ok_or_else(||invalid(format!("source config has no {key}")))?;
    if source!=json!(target) { changes.insert(key.into(),json!({"source":source,"target":target})); }
    Ok(())
}

/// Copy a stopped native bundle to a new directory in the current soft-masked model (design §D4).
/// Two stored forms are read through one path:
/// - the Gaussian form (model v12, the diffusion-basis runs): the noise-level input and the
///   self-conditioning projections are deleted with their Adam state; the count network keeps
///   every weight with its three summary input columns and their moments set to zero (their
///   meaning changes from the Gaussian count field to the count limits of revealed fields);
/// - the pre-count form (model v11, H043 start-7992): the pre-count step first (the learned
///   evidence strength and confidence gate are deleted with their Adam state, the count network
///   is added at H047's feature-free count law, the objective and readout identities are set
///   with the readout's trajectory count), then the step above (it has no projections).
///
/// Both add the soft-mask scalars at the design's initialisation (taken from the current model's
/// initialisation) with zero Adam moments and a zero local clock, write the current mechanism
/// identities, drop the Gaussian config keys and manifest identities, and clear the best and
/// latest validation F1 under the new validation score identity. Every other weight, moment,
/// local clock, resume value (data cursor, consumed tokens, learning-rate schedule) and member is
/// copied byte-for-byte; the source is unchanged; the output must load strictly.
pub fn convert_to_current(source:&Path,target:&Path)->Result<Value,BundleError> {
    use super::count_network::{COUNT_NETWORK_FILE,CountNetwork,SUMMARY,feature_width};
    use super::production_checkpoint::{OPTIMIZER_INVENTORY_FILE,RESUME_FILE};
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    let source_model=value["model"].as_str().unwrap_or_default().to_owned();
    let pre_count=match source_model.as_str() {
        PRE_COUNT_MODEL=>true,GAUSSIAN_MODEL=>false,
        crate::config::TRIPLET_MODEL=>return without_soft_evidence(source,target,&original,&source_hash),
        other=>return Err(invalid(format!("source model {other} is not a stored form ({GAUSSIAN_MODEL}, {PRE_COUNT_MODEL} or the current model with κ)"))),
    };
    if original.ablation_switches.get("model")!=Some(&source_model) { return Err(invalid("source manifest/config model differs")); }
    let has_count=original.files.iter().any(|file|file.file==COUNT_NETWORK_FILE);
    if has_count==pre_count { return Err(invalid(format!("source count network member does not match the {source_model} form"))); }
    // Config: current identities, Gaussian keys out, keys the stored form lacks at their defaults.
    let mut identities=BTreeMap::new();
    for (key,target) in [("model",crate::config::TRIPLET_MODEL),("state_policy",crate::config::STATE_POLICY),
        ("forward_policy",crate::config::FORWARD_POLICY),("reverse_policy",crate::config::REVERSE_POLICY),
        ("completion_policy",crate::config::COMPLETION_POLICY),("report_policy",crate::config::REPORT_POLICY),
        ("candidate_selection_policy",crate::config::CANDIDATE_SELECTION_POLICY)] {
        set_identity(&mut value,None,key,target,&mut identities)?;
    }
    set_identity(&mut value,Some("train"),"joint_weighting_policy",crate::config::JOINT_WEIGHTING_POLICY,&mut identities)?;
    let mut removed_keys=BTreeMap::new();
    for key in STORED_CONFIG_KEYS {
        let old=value.as_object_mut().and_then(|object|object.remove(key)).ok_or_else(||invalid(format!("source config has no {key}")))?;
        removed_keys.insert(key.to_string(),old);
    }
    if pre_count {
        if let Some(offset)=value["guidance"].as_object_mut().and_then(|guidance|guidance.remove("emit_log_odds_offset")) {
            removed_keys.insert("guidance.emit_log_odds_offset".into(),offset);
        }
    }
    let mut added_keys=BTreeMap::new();
    for (section,defaults) in [(&["train"][..],serde_json::to_value(crate::config::TrainConfig::new()).map_err(invalid)?),
        (&["train","optimizer"][..],serde_json::to_value(crate::config::OptimizerConfig::new()).map_err(invalid)?),
        (&["guidance"][..],serde_json::to_value(crate::config::GuidanceConfig::new()).map_err(invalid)?),
        (&["denoiser"][..],serde_json::to_value(dre_relations::triplet_head::TripletDenoiserConfig::new()).map_err(invalid)?)] {
        let name=section.join(".");
        let object=section.iter().fold(&mut value,|value,key|&mut value[*key]).as_object_mut()
            .ok_or_else(||invalid(format!("source config has no {name} section")))?;
        for (key,default) in defaults.as_object().expect("config sections serialize as objects") {
            if !object.contains_key(key) { object.insert(key.clone(),default.clone());added_keys.insert(format!("{name}.{key}"),default.clone()); }
        }
    }
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    let denoiser_changed=added_keys.keys().any(|key|key.starts_with("denoiser."));
    for (key,expected) in ablation_switches(&config) {
        let changed=identities.contains_key(&key)||key=="selection_policy"||(key=="triplet_denoiser"&&denoiser_changed);
        if !changed&&original.ablation_switches.get(&key)!=Some(&expected) { return Err(invalid(format!("source manifest/config policy differs: {key}"))); }
    }
    let resume=super::checkpoint_bundle::verified_training_resume(source,&original)?;
    // Weights: stored-only families out, soft-mask scalars in at the current initialisation.
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let old=reader.into_tensors().map_err(weights_error)?;
    let parameters=parameter_map(&old)?;
    let (retired,absent):(Vec<&str>,&[&str])=if pre_count {(PRE_COUNT_FAMILIES.iter().chain(&TIME_FAMILIES).copied().collect(),&SELF_CONDITIONING)}
        else {(TIME_FAMILIES.iter().chain(&SELF_CONDITIONING).copied().collect(),&PRE_COUNT_FAMILIES)};
    if let Some(name)=absent.iter().find(|name|old.iter().any(|tensor|tensor.name==**name)) {
        return Err(invalid(format!("source has {name}, which the {source_model} form does not")));
    }
    let mut removed=BTreeMap::new();
    for name in &retired {
        let tensor=old.iter().find(|tensor|tensor.name==*name).ok_or_else(||invalid(format!("source has no {name}")))?;
        let id=tensor.param_id.ok_or_else(||invalid(format!("{name} is not a parameter")))?;
        removed.insert(id,(*name,tensor.shape.to_vec()));
    }
    let expected=config.init(&burn::prelude::Device::ndarray()).map_err(|error|BundleError::Config(error.to_string()))?
        .collect(None,None,false);
    let mut tensors=old.iter().filter(|tensor|!retired.contains(&tensor.name.as_str())).cloned().collect::<Vec<_>>();
    let retained=tensors.len();
    let mut used:BTreeSet<_>=parameters.keys().copied().collect();
    let mut added=Vec::new();
    for native in expected.iter().filter(|native|!tensors.iter().any(|tensor|tensor.name==native.name)) {
        if !NEW_FAMILIES.iter().any(|prefix|native.name.starts_with(prefix))||native.param_id.is_none() {
            return Err(invalid(format!("current model has {}, which the converter does not initialise",native.name)));
        }
        let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
        added.push(bridge::from_data(bridge::to_data(native).map_err(weights_error)?,native.name.clone(),Some(id)));
    }
    tensors.extend(added.iter().cloned());
    if tensors.len()!=expected.len() { return Err(invalid(format!("converted inventory has {} tensors, the current model {}",tensors.len(),expected.len()))); }
    for native in &expected {
        let tensor=tensors.iter().find(|tensor|tensor.name==native.name).ok_or_else(||invalid(format!("converted inventory lacks {}",native.name)))?;
        if tensor.shape!=native.shape || tensor.dtype!=native.dtype || tensor.param_id.is_some()!=native.param_id.is_some() {
            return Err(invalid(format!("converted inventory differs from the current model for {}",native.name)));
        }
    }
    // Adam: the removed families' state out, zero moments and a zero local clock for the scalars.
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths,moment_scalars)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let moments=optimizer.into_tensors().map_err(weights_error)?;
    super::checkpoint_bundle::validate_optimizer_inventory(&old,&moments,&paths,&moment_scalars)?;
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let gone=|id:u64|removed.contains_key(&id);
    let clocks=removed.keys().map(|id|moment_scalars.get(&format!("{id}.momentum.time")).map(|value|usize::try_from(*value).map_err(invalid)).transpose())
        .collect::<Result<Vec<_>,_>>()?;
    let mut moments=moments.into_iter().filter(|moment|!moment.param_id.is_some_and(gone)).collect::<Vec<_>>();
    let mut paths=paths.into_iter().filter(|(path,_)|!path.parse::<u64>().is_ok_and(gone)).collect::<BTreeMap<_,_>>();
    let mut moment_scalars=moment_scalars.into_iter().filter(|(name,_)|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(gone)))
        .collect::<BTreeMap<_,_>>();
    for parameter in &added {
        let id=parameter.param_id.expect("new parameter ID");
        paths.insert(id.to_string(),parameter.name.clone());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(parameter.shape.len()));
        moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            if field=="momentum.max_moment_2" && !maximum { continue; }
            let shape=parameter.shape.to_vec();
            moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape)
                .convert_dtype(parameter.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors,&moments,&paths,&moment_scalars)?;
    // Count network: kept with zero summary columns, or added at the feature-free law (pre-count).
    let network=if pre_count {
        let mut network=CountNetwork::initial(feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed);
        network.provenance=json!({"initialization":network.provenance,"source_manifest_sha256":source_hash,"source_optimizer_steps":original.optimizer_steps});
        network
    } else {
        let mut stored=read_json(&source.join(COUNT_NETWORK_FILE))?;
        if stored["format"]!=STORED_COUNT_NETWORK_FORMAT { return Err(invalid(format!("source count network format is not {STORED_COUNT_NETWORK_FORMAT}"))); }
        stored["format"]=json!(super::count_network::COUNT_NETWORK_FORMAT);
        let mut network:CountNetwork=serde_json::from_value(stored).map_err(invalid)?;
        network.validate().map_err(invalid)?;
        let width=network.input_width+1+SUMMARY;
        for row in 0..network.hidden {for column in network.input_width+1..width {
            for values in [&mut network.parameters,&mut network.adam_first,&mut network.adam_second] {values[row*width+column]=0.0;}
        }}
        network.provenance=json!({"source":network.provenance,"source_format":STORED_COUNT_NETWORK_FORMAT,
            "conversion":"summary input columns and their Adam moments set to zero (their meaning changes to the count limits of revealed fields); every other value kept"});
        network
    };
    network.validate().map_err(invalid)?;
    // Resume: the validation scores of the Gaussian model are cleared under the new identity.
    let mut resume_value=read_json(&source.join(RESUME_FILE))?;
    let (best,latest)=(resume_value["best_f1"].take(),resume_value["latest_f1"].take());
    resume_value["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,COUNT_NETWORK_FILE])?;
    network.write(&temporary.0).map_err(invalid)?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_json(&temporary.0.join(RESUME_FILE),&resume_value)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,moment_scalars)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":SOFT_MASKED_CONVERSION_FORMAT,"source_form":source_model,"source_manifest_sha256":source_hash,
        "source_files":original.files,"optimizer_steps":original.optimizer_steps,"resume_next_step":resume.next_step,
        "retained_tensors":retained,
        "removed_parameters":removed.iter().zip(&clocks).map(|((id,(name,shape)),clock)|
            json!({"name":name,"parameter_id":id,"shape":shape,"adam_local_time":clock})).collect::<Vec<_>>(),
        "initialized_parameters":tensor_inventory(&added)?,
        "initialized_values":added.iter().map(|tensor|Ok((tensor.name.clone(),bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>())))
            .collect::<Result<BTreeMap<_,_>,BundleError>>()?,
        "initialized_adam":"zero moments, zero local clock",
        "config":{"identities":identities,"removed_keys":removed_keys,"added_keys":added_keys},
        "count_network":{"source":if pre_count {"added at H047's feature-free count law"} else {"kept, summary columns zero"},
            "format":network.format,"input_width":network.input_width,"roots":network.roots,"updates":network.updates},
        "selection_reset":{"previous_best_f1":best,"previous_latest_f1":latest,"selection_score_identity":crate::config::SELECTION_POLICY},
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged",
        "functional_parity":"not asserted: the Gaussian state and its noise-level input are replaced by revealed fields and the soft mask"});
    write_json(&temporary.0.join(SOFT_MASKED_CONVERSION_FILE),&report)?;
    let mut manifest=original.clone();
    for key in STORED_SWITCHES { manifest.ablation_switches.remove(key); }
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("soft_masked_conversion".into(),SOFT_MASKED_CONVERSION_FORMAT.into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,
        COUNT_NETWORK_FILE,SOFT_MASKED_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(report)
}

/// Record of the soft-evidence removal (design §B2 item 3, 2026-11-20).
pub const SOFT_EVIDENCE_REMOVAL_FILE: &str = "soft_evidence_removal.json";
/// The current model as it was until 2026-11-20, with the learned soft-evidence strength κ
/// (WP6): κ and its Adam state out, every other member unchanged. With κ ≠ 0 the circuit of the
/// result differs from the source's by the removed unary.
fn without_soft_evidence(source:&Path,target:&Path,original:&BundleManifest,source_hash:&str)->Result<Value,BundleError> {
    use super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    const KAPPA:&str="denoiser.soft_evidence";
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let old=reader.into_tensors().map_err(weights_error)?;
    let kappa=old.iter().find(|tensor|tensor.name==KAPPA).ok_or_else(||invalid(format!("source has no {KAPPA}")))?;
    let id=kappa.param_id.ok_or_else(||invalid(format!("{KAPPA} is not a parameter")))?;
    let value=bridge::to_data(kappa).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>();
    let tensors=old.iter().filter(|tensor|tensor.name!=KAPPA).cloned().collect::<Vec<_>>();
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths,moment_scalars)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let moments=optimizer.into_tensors().map_err(weights_error)?.into_iter().filter(|moment|moment.param_id!=Some(id)).collect::<Vec<_>>();
    let paths=paths.into_iter().filter(|(path,_)|path.parse::<u64>().ok()!=Some(id)).collect::<BTreeMap<_,_>>();
    let moment_scalars=moment_scalars.into_iter().filter(|(name,_)|name.split_once('.').is_none_or(|(prefix,_)|prefix.parse::<u64>().ok()!=Some(id)))
        .collect::<BTreeMap<_,_>>();
    super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors,&moments,&paths,&moment_scalars)?;
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,original,&[WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE])?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,moment_scalars)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"source_manifest_sha256":source_hash,"optimizer_steps":original.optimizer_steps,
        "removed_parameter":{"name":KAPPA,"parameter_id":id,"value":value},
        "reason":"soft_masked_diffusion_design.md B2 item 3: redundant, drifting free temperature, pushes re-masked values away",
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged"});
    write_json(&temporary.0.join(SOFT_EVIDENCE_REMOVAL_FILE),&report)?;
    let mut manifest=original.clone();
    update_files(&temporary.0,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,SOFT_EVIDENCE_REMOVAL_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,original,source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(report)
}

#[cfg(test)]
#[path = "checkpoint_conversion_tests.rs"]
pub(crate) mod tests;
