//! The one checkpoint conversion of the faithful head (plan §B4): a stored soft-mask-b bundle
//! (model v13: 64 states, 16 document roots, count node and count network) into the chain head.
use super::*;
use super::state_copy::{COPY_NOISE_STD,split_initial,split_projection,split_transition};

pub const FAITHFUL_CONVERSION_FILE: &str = "faithful_conversion.json";
const FAITHFUL_CONVERSION_FORMAT: &str = "dre-faithful-conversion-1";

/// Parameter IDs drawn from the conversion's seed: the zero momentum's saved IDs are the same for
/// the same seed.
struct SeededParamIds<'a>(&'a mut rand::rngs::StdRng);
impl burn::module::ModuleMapper for SeededParamIds<'_> {
    fn map_float<const D:usize>(&mut self,param:burn::module::Param<burn::prelude::Tensor<D>>)->burn::module::Param<burn::prelude::Tensor<D>> {
        burn::module::Param::initialized(ParamId::from(rand::Rng::random::<u64>(self.0)),param.val()).set_require_grad(false)
    }
}

/// Write `target` as `source`'s identity in `section`, recording a change.
fn set_identity(config:&mut Value,section:Option<&str>,key:&str,target:&str,changes:&mut BTreeMap<String,Value>)->Result<(),BundleError> {
    let object=match section {Some(section)=>&mut config[section],None=>config};
    let object=object.as_object_mut().ok_or_else(||invalid("source config section is not an object"))?;
    let source=object.insert(key.into(),json!(target)).ok_or_else(||invalid(format!("source config has no {key}")))?;
    if source!=json!(target) { changes.insert(key.into(),json!({"source":source,"target":target})); }
    Ok(())
}

/// The stored config in the current form: current identities, keys of the four sections synced
/// with the current defaults, the current state count, and a fresh schedule starting at the
/// stored step (warm-up again for the rebuilt model). Changes are recorded.
fn converted_config(source:&Path,original:&BundleManifest)->Result<(RelationExtractorConfig,Value),BundleError> {
    let mut value=read_json(&source.join(CONFIG_FILE))?;
    if value["model"]!=json!(STORED_MODEL)||original.ablation_switches.get("model").map(String::as_str)!=Some(STORED_MODEL) {
        return Err(invalid(format!("source is not the stored form {STORED_MODEL}")));
    }
    if !original.files.iter().any(|file|file.file==STORED_COUNT_NETWORK_FILE) {
        return Err(invalid("source lacks the stored form's count network member"));
    }
    let mut identities=BTreeMap::new();
    for (key,target) in [("model",crate::config::TRIPLET_MODEL),("state_policy",crate::config::STATE_POLICY),
        ("forward_policy",crate::config::FORWARD_POLICY),("reverse_policy",crate::config::REVERSE_POLICY),
        ("completion_policy",crate::config::COMPLETION_POLICY),("report_policy",crate::config::REPORT_POLICY),
        ("candidate_selection_policy",crate::config::CANDIDATE_SELECTION_POLICY)] {
        set_identity(&mut value,None,key,target,&mut identities)?;
    }
    for (key,target) in [("joint_weighting_policy",crate::config::JOINT_WEIGHTING_POLICY),
        ("circuit_optimizer_policy",crate::config::CIRCUIT_OPTIMIZER_POLICY)] {
        set_identity(&mut value,Some("train"),key,target,&mut identities)?;
    }
    let defaults=[serde_json::to_value(crate::config::TrainConfig::new()),serde_json::to_value(crate::config::OptimizerConfig::new()),
        serde_json::to_value(crate::config::GuidanceConfig::new()),
        serde_json::to_value(dre_relations::triplet_head::TripletDenoiserConfig::new())];
    let (mut removed_keys,mut added_keys)=(BTreeMap::new(),BTreeMap::new());
    for (name,defaults) in CONFIG_SECTIONS.iter().zip(defaults) {
        let defaults=defaults.map_err(invalid)?;
        let defaults=defaults.as_object().ok_or_else(||invalid("config sections serialize as objects"))?;
        let object=name.split('.').fold(&mut value,|value,key|&mut value[key]).as_object_mut()
            .ok_or_else(||invalid(format!("source config has no {name} section")))?;
        let stale=object.keys().filter(|key|!defaults.contains_key(*key)).cloned().collect::<Vec<_>>();
        for key in stale {removed_keys.insert(format!("{name}.{key}"),object.remove(&key).expect("present key"));}
        for (key,default) in defaults {
            if !object.contains_key(key) {object.insert(key.clone(),default.clone());added_keys.insert(format!("{name}.{key}"),default.clone());}
        }
    }
    let states=serde_json::to_value(dre_relations::triplet_head::TripletDenoiserConfig::new()).map_err(invalid)?["circuit_states"].clone();
    let stored_states=std::mem::replace(&mut value["denoiser"]["circuit_states"],states.clone());
    value["train"]["optimizer"]["schedule_start"]=json!(original.optimizer_steps);
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    Ok((config,json!({"identities":identities,"removed_keys":removed_keys,"added_keys":added_keys,
        "circuit_states":{"source":stored_states,"target":states},"schedule_start":original.optimizer_steps})))
}

/// The mean fact count of the exhaustive training documents (plan §B4), with its provenance.
#[derive(Debug,Clone,PartialEq)]
pub struct MeanFacts {pub mean:f64,pub documents:usize,pub source:String}

/// Copy a stored soft-mask-b bundle (model v13) into the faithful chain head in a new directory,
/// measuring the mean fact count of the exhaustive training documents under `prepared_root` for
/// the fresh stop weights. `seed` fixes every draw (fresh initialisation, copy noise, new
/// parameter IDs), so the same source and seed give the same bundle byte for byte.
pub fn convert_to_faithful(source:&Path,target:&Path,prepared_root:&Path,seed:u64)->Result<Value,BundleError> {
    let original=closed_bundle(source)?;
    let (config,_)=converted_config(source,&original)?;
    let (_,tokenizer)=super::super::checkpoint_bundle::load_bundle_tokenizer(source,&config,&original)?;
    let (mean,documents)=super::super::production_checkpoint::mean_exhaustive_facts(&config,prepared_root,&tokenizer).map_err(invalid)?;
    convert_with_mean_facts(source,target,&MeanFacts{mean,documents,source:prepared_root.display().to_string()},seed)
}

/// The conversion with a given mean fact count:
/// - dropped with their Adam state: `DROPPED_FAMILIES`, the count network member;
/// - moved with ID and Adam state: the gate grid (`MOVED_PARAMETERS`);
/// - state-copied to the current state count with new IDs and zero Adam state: ρ, W and the leaf
///   projections (`SPLIT_PARAMETERS`; each copy's projection column gets its own Normal(0,
///   `COPY_NOISE_STD`) draw);
/// - from the current initialisation with new IDs and zero Adam state: `FRESH_PARAMETERS`
///   (stop weights at the hazard 1/(1 + mean C));
/// - zero Eq.(9) momentum; best/latest validation F1 cleared; the schedule restarts at the
///   stored step.
/// Every other weight, moment, local clock, resume value and member is copied byte for byte;
/// the source is unchanged; the output loads strictly.
pub(crate) fn convert_with_mean_facts(source:&Path,target:&Path,facts:&MeanFacts,seed:u64)->Result<Value,BundleError> {
    use super::super::production_checkpoint::{OPTIMIZER_INVENTORY_FILE,RESUME_FILE};
    use super::super::production_circuit_optimizer::{CIRCUIT_MOMENTUM_FILE,CircuitMomentum};
    if !facts.mean.is_finite()||facts.mean<0.0||facts.documents==0 {return Err(invalid("mean fact count must be finite, nonnegative and measured"));}
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let (mut config,config_changes)=converted_config(source,&original)?;
    config.denoiser.mean_facts=facts.mean;
    let resume=super::super::checkpoint_bundle::verified_training_resume(source,&original)?;
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let old=reader.into_tensors().map_err(weights_error)?;
    let parameters=parameter_map(&old)?;
    let device=burn::prelude::Device::ndarray();
    // The CPU backend's one random stream: the fresh initialisation and the copy noise draw from it.
    device.seed(seed);
    let expected=config.init(&device).map_err(|error|BundleError::Config(error.to_string()))?.collect(None,None,false);
    let native=|name:&str|expected.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("current model has no {name}")));
    let values=|tensor:&Tensor|->Result<Vec<f64>,BundleError> {Ok(bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().collect())};
    let stored=|name:&str|old.iter().find(|tensor|tensor.name==name).ok_or_else(||invalid(format!("source has no {name}")));
    let stored_states=stored(SPLIT_PARAMETERS[0].0)?.shape[0];
    let states=native(SPLIT_PARAMETERS[0].1)?.shape[0];
    if stored_states==0||states%stored_states!=0 {return Err(invalid(format!("{states} states are no copy of {stored_states}")));}
    let copies=states/stored_states;
    // The grid keeps its meaning only when the new groups hold the copies of the stored groups.
    let grid=stored(MOVED_PARAMETERS[0].0)?;
    if grid.shape.last().copied()!=Some((stored_states/STORED_GATE_GROUP_WIDTH).pow(2))||native(MOVED_PARAMETERS[0].1)?.shape!=grid.shape {
        return Err(invalid("the stored gate grid does not map onto the current gate groups"));
    }
    let mut used:BTreeSet<_>=parameters.keys().copied().collect();
    let mut ids=<rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed);
    let mut fresh_id=||loop {let id=rand::Rng::random::<u64>(&mut ids);if used.insert(id) {break id;}};
    let (mut tensors,mut removed,mut gone)=(Vec::with_capacity(expected.len()),Vec::new(),BTreeSet::new());
    let (mut moved,mut split,mut added,mut retained)=(Vec::new(),Vec::new(),Vec::new(),0usize);
    for tensor in &old {
        let name=tensor.name.as_str();
        if DROPPED_FAMILIES.iter().any(|prefix|name.starts_with(prefix))||FRESH_PARAMETERS.contains(&name) {
            if let Some(id)=tensor.param_id {gone.insert(id);removed.push((name.to_owned(),id,tensor.shape.to_vec()));}
            continue;
        }
        if let Some(&(_,to))=MOVED_PARAMETERS.iter().find(|(from,_)|*from==name) {
            let bytes=burn::tensor::Bytes::from_bytes_vec(tensor.to_bytes().map_err(weights_error)?.to_vec());
            tensors.push(Tensor::new(to.into(),tensor.dtype,tensor.shape.to_vec(),tensor.param_id,bytes));
            moved.push(json!({"from":name,"to":to,"parameter_id":tensor.param_id}));
            continue;
        }
        if let Some(&(_,to,kind))=SPLIT_PARAMETERS.iter().find(|(from,_,_)|*from==name) {
            let current=native(to)?;
            let stored_values=values(tensor)?;
            let copied=match kind {
                Split::Initial=>split_initial(&stored_values,copies),
                Split::Transition=>split_transition(&stored_values,stored_states,copies),
                Split::Projection=>split_projection(&stored_values,stored_states,copies,&burn::prelude::Tensor::<2>::random([current.shape[0],current.shape[1]],
                    burn::tensor::Distribution::Normal(0.0,COPY_NOISE_STD),&device).into_data().iter::<f64>().collect::<Vec<_>>()),
            };
            if copied.len()!=current.shape.iter().product::<usize>() {return Err(invalid(format!("{name} does not copy onto {to}")));}
            let id=fresh_id();
            if let Some(old_id)=tensor.param_id {gone.insert(old_id);}
            tensors.push(bridge::from_data(TensorData::new(copied.into_iter().map(|value|value as f32).collect::<Vec<_>>(),current.shape.to_vec())
                .convert_dtype(current.dtype),to.into(),Some(id)));
            split.push(json!({"from":name,"from_parameter_id":tensor.param_id,"from_shape":tensor.shape,"to":to,"parameter_id":id,
                "shape":current.shape,"copy":format!("{kind:?}")}));
            continue;
        }
        tensors.push(tensor.clone());retained+=1;
    }
    for name in FRESH_PARAMETERS {
        let current=native(name)?;
        let id=fresh_id();
        let tensor=bridge::from_data(bridge::to_data(current).map_err(weights_error)?,name.into(),Some(id));
        added.push(tensor.clone());tensors.push(tensor);
    }
    if tensors.len()!=expected.len() {return Err(invalid(format!("converted inventory has {} tensors, the current model {}",tensors.len(),expected.len())));}
    for current in &expected {
        let tensor=tensors.iter().find(|tensor|tensor.name==current.name).ok_or_else(||invalid(format!("converted inventory lacks {}",current.name)))?;
        if tensor.shape!=current.shape||tensor.dtype!=current.dtype||tensor.param_id.is_some()!=current.param_id.is_some() {
            return Err(invalid(format!("converted inventory differs from the current model for {}",current.name)));
        }
    }
    // Adam: removed and copied parameters' state out, moved paths renamed, zero state for the new
    // neural parameters (the chain's intrinsic ω has none).
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (paths,moment_scalars)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let moments=optimizer.into_tensors().map_err(weights_error)?;
    super::super::checkpoint_bundle::validate_optimizer_inventory(&old,&moments,&paths,&moment_scalars)?;
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let clock=|id:u64|moment_scalars.get(&format!("{id}.momentum.time")).map(|value|usize::try_from(*value).map_err(invalid)).transpose();
    let removed=removed.into_iter().map(|(name,id,shape)|Ok(json!({"name":name,"parameter_id":id,"shape":shape,"adam_local_time":clock(id)?})))
        .collect::<Result<Vec<_>,BundleError>>()?;
    let gone=|id:u64|gone.contains(&id);
    let mut moments=moments.into_iter().filter(|moment|!moment.param_id.is_some_and(gone)).collect::<Vec<_>>();
    let mut paths=paths.into_iter().filter(|(path,_)|!path.parse::<u64>().is_ok_and(gone)).collect::<BTreeMap<_,_>>();
    let mut moment_scalars=moment_scalars.into_iter().filter(|(name,_)|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(gone)))
        .collect::<BTreeMap<_,_>>();
    for tensor in &tensors {
        let Some(id)=tensor.param_id else {continue};
        if let Some(path)=paths.get_mut(&id.to_string()) {*path=tensor.name.clone();continue;}
        if parameters.contains_key(&id)||super::super::checkpoint_bundle::is_intrinsic_parameter(&tensor.name) {continue;}
        paths.insert(id.to_string(),tensor.name.clone());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(tensor.shape.len()));
        moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            if field=="momentum.max_moment_2" && !maximum { continue; }
            let shape=tensor.shape.to_vec();
            moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape)
                .convert_dtype(tensor.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    super::super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors,&moments,&paths,&moment_scalars)?;
    // Resume: the stored validation scores are cleared under the current identity.
    let mut resume_value=read_json(&source.join(RESUME_FILE))?;
    let (best,latest)=(resume_value["best_f1"].take(),resume_value["latest_f1"].take());
    resume_value["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,&original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,STORED_COUNT_NETWORK_FILE])?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;
    write_json(&temporary.0.join(RESUME_FILE),&resume_value)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,moment_scalars)?;
    super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    burn::module::Module::map(CircuitMomentum::zeros(states,&device),&mut SeededParamIds(&mut ids)).save(&temporary.0).map_err(invalid)?;
    let report=json!({"format":FAITHFUL_CONVERSION_FORMAT,"seed":seed,"source_form":STORED_MODEL,"source_manifest_sha256":source_hash,
        "source_files":original.files,"optimizer_steps":original.optimizer_steps,"resume_next_step":resume.next_step,
        "retained_tensors":retained,"removed_parameters":removed,"removed_members":[STORED_COUNT_NETWORK_FILE],
        "moved_parameters":moved,"copied_parameters":split,
        "state_copies":{"stored_states":stored_states,"states":states,"copies":copies,
            "law":"rho/f and W/f per copy: the stored law exactly; leaf projection columns copied, plus Normal(0, copy_noise_std) per copy",
            "copy_noise_std":COPY_NOISE_STD,"copy_noise_rule":"largest measured std whose slot-law change stays below the spread of -log P(gold) per fact across documents"},
        "initialized_parameters":tensor_inventory(&added)?,"initialized_adam":"zero moments, zero local clock",
        "mean_facts":{"value":facts.mean,"documents":facts.documents,"source":facts.source,"stop_hazard":1.0/(1.0+facts.mean)},
        "circuit_momentum":"zero momentum buffers, zero Eq.(9) steps, empty pending flows, reach and counts","config":config_changes,
        "selection_reset":{"previous_best_f1":best,"previous_latest_f1":latest,"selection_score_identity":crate::config::SELECTION_POLICY},
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged"});
    write_json(&temporary.0.join(FAITHFUL_CONVERSION_FILE),&report)?;
    let mut manifest=original.clone();
    manifest.files.retain(|file|file.file!=STORED_COUNT_NETWORK_FILE);
    manifest.ablation_switches=ablation_switches(&config);
    for (key,value) in [("source_query_formula","next_power_of_two(max(256,ceil(tokens/2)))"),("selection_metric",crate::config::SELECTION_POLICY),
        ("selection_local_attention_policy",crate::config::LOCAL_ATTENTION_POLICY),("faithful_conversion",FAITHFUL_CONVERSION_FORMAT)] {
        manifest.ablation_switches.insert(key.into(),value.into());
    }
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,
        CIRCUIT_MOMENTUM_FILE,FAITHFUL_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;
    unchanged(source,&original,&source_hash)?;
    closed_bundle(&temporary.0)?;
    super::super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    temporary.sync()?;
    publish_new_bundle(&temporary.0,target)?;
    Ok(report)
}
