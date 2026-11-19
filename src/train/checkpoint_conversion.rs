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
/// Parameters the current model no longer has: the learned evidence strength (replaced by the
/// exact Gaussian factor) and the learned confidence gate (replaced by the known noise level).
pub(crate) const RETIRED: [&str;4] = ["denoiser.soft_fields.strength","denoiser.soft_fields.scale",
    "denoiser.soft_fields.slope","denoiser.soft_fields.threshold"];
/// Self-conditioning projections the current model adds, zero-initialised (design §7).
pub(crate) const SELF_CONDITIONING: [&str;3] = ["denoiser.previous_relation.weight",
    "denoiser.previous_subject.weight","denoiser.previous_object.weight"];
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

pub const EXACT_SELF_CONDITIONING_FILE: &str = "exact_self_conditioning_conversion.json";
const EXACT_SELF_CONDITIONING_FORMAT: &str = "dre-exact-evidence-known-gate-self-conditioning-1";

/// Copy a stopped native bundle to a new directory in the current model. Two stored forms are
/// read. A current-model bundle written before the expected-F1 decision (selection identity
/// `PREVIOUS_CANDIDATE_SELECTION_POLICY` with `guidance.inclusion_threshold`) has the threshold
/// dropped and the current selection identity written (`convert_selection`). A bundle in its stored
/// pre-count form (as H043 start-7992: no count network, learned evidence strength and confidence
/// gate, the half direct/own objective and the slot log-odds selection) is converted in full: add the
/// count network at H047's feature-free count law (design §23; hidden weights keyed by the resume
/// RNG seed), drop the learned evidence strength and the learned confidence gate with their Adam
/// state (the exact Gaussian observation factor and the known noise level replace them, §7), add
/// the zero-initialised self-conditioning projections with zero Adam state and a zero local clock,
/// and set the objective and readout identities with the readout's trajectory count (§24.3).
/// Every other weight, moment, local clock, resume value and member is copied byte-for-byte; the
/// source is unchanged. The output must load strictly.
pub fn convert_to_current(source:&Path,target:&Path)->Result<Value,BundleError> {
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]==crate::config::TRIPLET_MODEL { return convert_selection(source,target,&original,&source_hash,value); }
    for member in [EXACT_SELF_CONDITIONING_FILE,super::count_network::COUNT_NETWORK_FILE,"completion_prior.json"] {
        if original.files.iter().any(|file|file.file==member) { return Err(invalid(format!("source is not in the stored pre-count form: it has {member}"))); }
    }
    if value["model"]!=crate::config::PREVIOUS_TRIPLET_MODEL { return Err(invalid(format!("source model is not {}",crate::config::PREVIOUS_TRIPLET_MODEL))); }
    let source_objective=value["train"]["joint_weighting_policy"].clone();
    let source_selection=value["candidate_selection_policy"].as_str().map(str::to_owned);
    value["model"]=json!(crate::config::TRIPLET_MODEL);
    value["train"]["joint_weighting_policy"]=json!(crate::config::JOINT_WEIGHTING_POLICY);
    value["candidate_selection_policy"]=json!(crate::config::CANDIDATE_SELECTION_POLICY);
    let readout=crate::config::GuidanceConfig::new();
    let guidance=value["guidance"].as_object_mut().ok_or_else(||invalid("source config has no guidance section"))?;
    let removed_offset=guidance.remove("emit_log_odds_offset");
    if guidance.contains_key("readout_trajectories") { return Err(invalid("source config already declares guidance.readout_trajectories")); }
    guidance.insert("readout_trajectories".into(),json!(readout.readout_trajectories));
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key,expected) in ablation_switches(&config) {
        let expected=match key.as_str() {
            "model"=>crate::config::PREVIOUS_TRIPLET_MODEL.into(),
            "joint_weighting_policy"=>source_objective.to_string(),
            "candidate_selection_policy"=>source_selection.clone().ok_or_else(||invalid("source config has no candidate selection policy"))?,
            _=>expected,
        };
        if original.ablation_switches.get(&key)!=Some(&expected) { return Err(invalid(format!("source manifest/config policy differs: {key}"))); }
    }
    let resume=super::checkpoint_bundle::verified_training_resume(source,&original)?;
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let old=reader.into_tensors().map_err(weights_error)?;
    let parameters=parameter_map(&old)?;
    let mut removed=BTreeMap::new();
    for name in RETIRED {
        let tensor=old.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("source has no {name}")))?;
        let id=tensor.param_id.filter(|_|shape_is(tensor,&[2])).ok_or_else(||invalid(format!("invalid family {name}")))?;
        removed.insert(id,(name,bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().collect::<Vec<_>>()));
    }
    let expected=config.init(&burn::prelude::Device::ndarray()).map_err(|error|BundleError::Config(error.to_string()))?
        .collect(None,None,false);
    let mut tensors=old.iter().filter(|tensor|!RETIRED.contains(&tensor.name.as_str())).cloned().collect::<Vec<_>>();
    if tensors.iter().any(|tensor|SELF_CONDITIONING.contains(&tensor.name.as_str())) { return Err(invalid("source already has self-conditioning projections")); }
    let mut used:BTreeSet<_>=parameters.keys().copied().collect();
    let mut added=Vec::with_capacity(SELF_CONDITIONING.len());
    for name in SELF_CONDITIONING {
        let native=expected.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("current model lacks {name}")))?;
        let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
        let zero=TensorData::new(vec![0.0_f32;native.shape.iter().product()],native.shape.to_vec()).convert_dtype(native.dtype);
        added.push(bridge::from_data(zero,name.into(),Some(id)));
    }
    tensors.extend(added.iter().cloned());
    if tensors.len()!=expected.len() { return Err(invalid(format!("converted inventory has {} tensors, the current model {}",tensors.len(),expected.len()))); }
    for native in &expected {
        let tensor=tensors.iter().find(|tensor|tensor.name==native.name).ok_or_else(||invalid(format!("converted inventory lacks {}",native.name)))?;
        if tensor.shape!=native.shape || tensor.dtype!=native.dtype || tensor.param_id.is_some()!=native.param_id.is_some() {
            return Err(invalid(format!("converted inventory differs from the current model for {}",native.name)));
        }
    }
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths,moment_scalars)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let moments=optimizer.into_tensors().map_err(weights_error)?;
    super::checkpoint_bundle::validate_optimizer_inventory(&old,&moments,&paths,&moment_scalars)?;
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let retired=|id:u64|removed.contains_key(&id);
    let clocks=removed.keys().map(|id|moment_scalars.get(&format!("{id}.momentum.time")).map(|value|usize::try_from(*value).map_err(invalid)).transpose())
        .collect::<Result<Vec<_>,_>>()?;
    let mut moments=moments.into_iter().filter(|moment|!moment.param_id.is_some_and(retired)).collect::<Vec<_>>();
    let mut paths=paths.into_iter().filter(|(path,_)|!path.parse::<u64>().is_ok_and(retired)).collect::<BTreeMap<_,_>>();
    let mut moment_scalars=moment_scalars.into_iter().filter(|(name,_)|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(retired)))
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
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::production_checkpoint::OPTIMIZER_INVENTORY_FILE])?;
    let mut network=super::count_network::CountNetwork::initial(super::count_network::feature_width(&config),
        dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed);
    network.provenance=json!({"initialization":network.provenance,"source_manifest_sha256":source_hash,"source_optimizer_steps":original.optimizer_steps});
    network.validate().map_err(invalid)?;network.write(&temporary.0).map_err(invalid)?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,moment_scalars)?;
    super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":EXACT_SELF_CONDITIONING_FORMAT,"source_manifest_sha256":source_hash,"source_files":original.files,
        "optimizer_steps":original.optimizer_steps,"resume_next_step":resume.next_step,
        "removed_parameters":removed.iter().zip(&clocks).map(|((id,(name,raw)),clock)|
            json!({"name":name,"parameter_id":id,"raw_relation_endpoint":raw,"adam_local_time":clock})).collect::<Vec<_>>(),
        "added_parameters":tensor_inventory(&added)?,"added_adam":"zero moments, zero local clock",
        "count_network":{"initialization":network.provenance,"input_width":network.input_width,"roots":network.roots},
        "objective":{"source":source_objective,"target":crate::config::JOINT_WEIGHTING_POLICY},
        "candidate_selection":{"source":source_selection,"target":crate::config::CANDIDATE_SELECTION_POLICY,"removed_emit_log_odds_offset":removed_offset,
            "readout_trajectories":readout.readout_trajectories,
            "readout_values_source":"current config default (design §24.3): 4 trajectories chosen from cost, not a measured optimum; the output size is the expected-F1 decision, no configured threshold"},
        "replacement":"state evidence: exact Gaussian factor, relation log Z_R - max log Z_R, positive-branch endpoints log Z_f(v) - log Z_f(inactive); query gate: (K-j)/K; previous call's marginals through zero-initialised projections; readout: inclusion probability averaged over reverse trajectories",
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged",
        "functional_parity":"not asserted: the circuit evidence changes from a learned tilt of a few tenths of a nat to the exact likelihood and the query gate from a learned confidence gate to the noise level"});
    write_json(&temporary.0.join(EXACT_SELF_CONDITIONING_FILE),&report)?;
    let mut manifest=original.clone();
    manifest.ablation_switches.extend(ablation_switches(&config));
    manifest.ablation_switches.insert("exact_self_conditioning_conversion".into(),EXACT_SELF_CONDITIONING_FORMAT.into());
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::production_checkpoint::OPTIMIZER_INVENTORY_FILE,
        super::count_network::COUNT_NETWORK_FILE,EXACT_SELF_CONDITIONING_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(report)
}

/// A current-model bundle written before the expected-F1 decision: drop
/// `guidance.inclusion_threshold`, write the current selection identity to the config and the
/// manifest, and clear the resume state's best and latest validation F1, which were measured under
/// the threshold rule (training clears them on every selection identity change; it reads the
/// previous identity from the manifest, which now holds the current one). Every other member is
/// copied byte-for-byte (weights, optimizer, count network, every other resume value).
fn convert_selection(source:&Path,target:&Path,original:&BundleManifest,source_hash:&str,mut value:Value)->Result<Value,BundleError> {
    use super::production_checkpoint::RESUME_FILE;
    let source_selection=value["candidate_selection_policy"].clone();
    if source_selection!=crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY {
        return Err(invalid(format!("source selection identity is not {}",crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY)));
    }
    value["candidate_selection_policy"]=json!(crate::config::CANDIDATE_SELECTION_POLICY);
    let guidance=value["guidance"].as_object_mut().ok_or_else(||invalid("source config has no guidance section"))?;
    let removed=guidance.remove("inclusion_threshold").ok_or_else(||invalid("source config has no guidance.inclusion_threshold"))?;
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    for (key,expected) in ablation_switches(&config) {
        let expected=if key=="candidate_selection_policy" {crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY.into()} else {expected};
        if original.ablation_switches.get(&key)!=Some(&expected) { return Err(invalid(format!("source manifest/config policy differs: {key}"))); }
    }
    let mut resume=read_json(&source.join(RESUME_FILE))?;
    let (best,latest)=(resume["best_f1"].take(),resume["latest_f1"].take());
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,original,&[CONFIG_FILE,RESUME_FILE])?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_json(&temporary.0.join(RESUME_FILE),&resume)?;
    let mut manifest=original.clone();
    manifest.ablation_switches.extend(ablation_switches(&config));
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,RESUME_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,original,source_hash)?;
    closed_bundle(&temporary.0)?;
    super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(json!({"source_manifest_sha256":source_hash,"optimizer_steps":original.optimizer_steps,
        "candidate_selection":{"source":source_selection,"target":crate::config::CANDIDATE_SELECTION_POLICY,"removed_inclusion_threshold":removed,
            "selection_reset":{"previous_best_f1":best,"previous_latest_f1":latest}},
        "replacement":"output: the top k of the candidates by inclusion probability with the k of largest expected F1 under the count law (design §24.3), not the fixed inclusion threshold",
        "preservation":"every other config and resume value and every other bundle member copied unchanged; source unchanged"}))
}

#[cfg(test)]
#[path = "checkpoint_conversion_tests.rs"]
pub(crate) mod tests;
