//! The one checkpoint conversion of the faithful head (plan §B4): a stored soft-mask-b bundle
//! (model v13: 64 states, 16 document roots, count node and count network) into the chain head.
use super::*;
use super::state_copy::{COPY_NOISE_STD,split_initial,split_projection,split_transition};

pub const FAITHFUL_CONVERSION_FILE: &str = "faithful_conversion.json";
const FAITHFUL_CONVERSION_FORMAT: &str = "dre-faithful-conversion-1";
pub(super) const STORED_CHAIN_MODEL:&str="multilingual_semantic_relation_soft_masked_chain_diffusion_s1024_v14";
const NEW_COUNT_PARAMETERS:[&str;11]=["denoiser.count_document.weight","denoiser.count_document.bias",
    "denoiser.count_slot.weight","denoiser.count_slot.bias","denoiser.count_first.weight","denoiser.count_first.bias",
    "denoiser.count_second.weight","denoiser.count_second.bias","denoiser.count_output.weight","denoiser.count_output.bias",
    "denoiser.count_gates"];
const DROPPED_CHAIN_PARAMETERS:[&str;4]=["denoiser.chain_circuit.stop","denoiser.chain_circuit.stop_initial",
    "denoiser.gate_head.stop.weight","denoiser.gate_head.stop.bias"];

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
    let source_model=value["model"].as_str().ok_or_else(||invalid("source model identity is absent"))?.to_owned();
    let native=source_model==STORED_CHAIN_MODEL;
    if !native&&source_model!=STORED_MODEL || original.ablation_switches.get("model")!=Some(&source_model) {
        return Err(invalid("unsupported conversion source schema"));
    }
    if !native&&!original.files.iter().any(|file|file.file==STORED_COUNT_NETWORK_FILE) {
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
        ("proposal_rng_policy",crate::config::PROPOSAL_RNG_POLICY),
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
        for key in stale {
            let path=format!("{name}.{key}");
            if native&&!["denoiser.mean_facts","guidance.block_steps"].contains(&path.as_str()) {
                return Err(invalid(format!("unknown native source config key {path}")));
            }
            removed_keys.insert(path,object.remove(&key).expect("present key"));
        }
        for (key,default) in defaults {
            if !object.contains_key(key) {object.insert(key.clone(),default.clone());added_keys.insert(format!("{name}.{key}"),default.clone());}
        }
    }
    let states=serde_json::to_value(dre_relations::triplet_head::TripletDenoiserConfig::new()).map_err(invalid)?["circuit_states"].clone();
    let stored_states=value["denoiser"]["circuit_states"].clone();
    if !native {
        value["denoiser"]["circuit_states"]=states.clone();
        value["train"]["optimizer"]["schedule_start"]=json!(original.optimizer_steps);
    }
    let config=RelationExtractorConfig::from_bundle_value(value).map_err(BundleError::Config)?;
    let changes=json!({"identities":identities,"removed_keys":removed_keys,"added_keys":added_keys,
        "circuit_states":{"source":stored_states,"target":config.denoiser.circuit_states},
        "schedule_start":config.train.optimizer.schedule_start});
    Ok((config,changes))
}

/// Convert an explicitly pinned immutable source, preserving every retained weight and moment.
/// v13 state-copying and native-chain H070 migration share one entry point and output contract.
pub fn convert_to_faithful(source:&Path,target:&Path,options:&super::super::production_loop::ProductionOptions,
    seed:u64,expected_manifest_sha256:&str)->Result<Value,BundleError> {
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    if source_hash!=expected_manifest_sha256 {return Err(invalid("source manifest differs from the pinned conversion input"));}
    options.validate().map_err(invalid)?;
    let original=closed_bundle(source)?;
    if original.ablation_switches.get("model").map(String::as_str)==Some(STORED_CHAIN_MODEL) {
        return convert_chain(source,target,options,seed,&original,&source_hash);
    }
    convert_stored(source,target,seed)
}

fn convert_stored(source:&Path,target:&Path,seed:u64)->Result<Value,BundleError> {
    use super::super::production_checkpoint::{OPTIMIZER_INVENTORY_FILE,RESUME_FILE};
    use super::super::production_circuit_optimizer::{CIRCUIT_MOMENTUM_FILE,CircuitMomentum};
    let original=closed_bundle(source)?;
    let source_hash=checksum(&source.join(MANIFEST_FILE))?;
    let (config,config_changes)=converted_config(source,&original)?;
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
    for current in &expected {
        if tensors.iter().any(|tensor|tensor.name==current.name) {continue;}
        let name=current.name.as_str();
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
        "circuit_momentum":"zero momentum buffers, zero Eq.(9) steps, empty pending flows, reach and counts","config":config_changes,
        "selection_reset":{"previous_best_f1":best,"previous_latest_f1":latest,"selection_score_identity":crate::config::SELECTION_POLICY},
        "preservation":"every other weight, Adam moment, local clock, resume value and bundle member copied unchanged; source unchanged"});
    write_json(&temporary.0.join(FAITHFUL_CONVERSION_FILE),&report)?;
    let mut manifest=original.clone();
    manifest.files.retain(|file|file.file!=STORED_COUNT_NETWORK_FILE);
    manifest.ablation_switches=ablation_switches(&config);
    for (key,value) in [("source_query_formula",crate::config::SOURCE_QUERY_FORMULA),("selection_metric",crate::config::SELECTION_POLICY),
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

/// Burn Linear weights are [input, output]: discard the final output COLUMN, not a row.
fn trim_initial_output(tensor:&Tensor,shape:&[usize])->Result<Tensor,BundleError> {
    if tensor.shape.len()!=shape.len() || shape.is_empty()
        || tensor.shape[..shape.len()-1]!=shape[..shape.len()-1]
        || tensor.shape[shape.len()-1]!=shape[shape.len()-1]+1 {
        return Err(invalid(format!("inconsistent initial-gate output shape for {}",tensor.name)));
    }
    let bytes=tensor.to_bytes().map_err(weights_error)?;
    let count=tensor.shape.iter().product::<usize>();
    if count==0||bytes.len()%count!=0 {return Err(invalid("invalid initial-gate tensor payload"));}
    let element=bytes.len()/count;let old_width=*tensor.shape.last().expect("nonempty shape");
    let width=*shape.last().expect("nonempty shape");
    let mut output=Vec::with_capacity(shape.iter().product::<usize>()*element);
    for row in bytes.chunks_exact(old_width*element) {output.extend_from_slice(&row[..width*element]);}
    Ok(Tensor::new(tensor.name.clone(),tensor.dtype,shape.to_vec(),tensor.param_id,burn::tensor::Bytes::from_bytes_vec(output)))
}

fn migration_resume(source:&Path,options:&super::super::production_loop::ProductionOptions)->Result<Value,BundleError> {
    use super::super::production_checkpoint::RESUME_FILE;
    let mut resume=read_json(&source.join(RESUME_FILE))?;
    let saved:super::super::production_loop::ProductionOptions=serde_json::from_value(resume["recorded_options"].clone()).map_err(invalid)?;
    let mut before=serde_json::to_value(saved).map_err(invalid)?;
    let mut after=serde_json::to_value(options).map_err(invalid)?;
    // Only new operational inputs and the destination artifact location may differ. The own-trajectory
    // exposure schedule is new with the slot-born trainer: its source runs had none.
    for value in [&mut before,&mut after] {
        let object=value.as_object_mut().ok_or_else(||invalid("conversion options are not an object"))?;
        for key in ["output","max_slots","max_calls","trusted_inventory","trusted_inventory_sha256",
            "exposure_own_probability","exposure_warmup_start_step","exposure_warmup_updates"] {object.remove(key);}
    }
    if before!=after {return Err(invalid("destination changes an unrelated source experiment option"));}
    let previous_output=resume["recorded_options"]["output"].clone();
    resume["recorded_options"]=serde_json::to_value(options).map_err(invalid)?;
    // Ordinary resume relocation needs the prior location to preserve the recovery sidecar.
    resume["recorded_options"]["output"]=previous_output;
    if !resume["loader"].is_null() {
        let mut loader:super::super::production_data::LoaderState=serde_json::from_value(resume["loader"].clone()).map_err(invalid)?;
        if loader.version!=3 {return Err(invalid("unsupported native source loader schema"));}
        loader.version=4;
        loader.config.trusted_inventory=options.trusted_inventory.clone();
        loader.config.trusted_inventory_sha256=options.trusted_inventory_sha256.clone();
        loader.trusted_inventory_sha256=options.trusted_inventory_sha256.clone();
        resume["loader"]=serde_json::to_value(loader).map_err(invalid)?;
    }
    Ok(resume)
}

fn convert_chain(source:&Path,target:&Path,options:&super::super::production_loop::ProductionOptions,
    seed:u64,original:&BundleManifest,source_hash:&str)->Result<Value,BundleError> {
    use super::super::production_checkpoint::{OPTIMIZER_INVENTORY_FILE,RESUME_FILE};
    use super::super::production_circuit_optimizer::{CIRCUIT_MOMENTUM_FILE,CircuitMomentum};
    for name in [CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,OPTIMIZER_INVENTORY_FILE,CIRCUIT_MOMENTUM_FILE] {
        if !original.files.iter().any(|entry|entry.file==name) {return Err(invalid(format!("stopped source lacks checksum for {name}")));}
    }
    let (config,config_changes)=converted_config(source,original)?;
    let old_config=read_json(&source.join(CONFIG_FILE))?;
    if old_config["train"]["joint_weighting_policy"]!=json!("eq7_inverse_t_all_hidden_targets_subsequence_absence_own_reveals_two_pass_v11")
        || old_config["train"]["proposal_rng_policy"]!=json!("document_occurrence_logical_slot_semantic_field_noise_purpose_v4") {
        return Err(invalid("unsupported native source objective/random schema"));
    }
    let source_optimizer_policy="codpula_eq27_model_reach_table5_accumulation_anemone_momentum09_step_schedule_gates_1e3_soft_mask_1e2_v3";
    if old_config["train"]["circuit_optimizer_policy"]!=json!(source_optimizer_policy)
        ||original.ablation_switches.get("intrinsic_circuit_optimizer").map(String::as_str)!=Some(source_optimizer_policy) {
        return Err(invalid("unsupported stopped-source intrinsic optimizer policy"));
    }
    for (key,identity) in [("state_policy","canonical_raw_boundary_none_revealed_or_s1_top3_soft_mask_v3"),
        ("forward_policy","independent_field_masking_continuous_t_v3"),
        ("reverse_policy","chain_joint_draw_fixed_completed_blocks_active_block_confidence_and_held_row_leave_one_out_ranking_schedule_width_delta_below_threshold_commits_v4"),
        ("completion_policy","exact_subsequence_posterior_alignment_and_alternatives_v3"),
        ("report_policy","first_call_draws_beside_final_documents_gold_subsequence_nll_v3")] {
        if old_config[key]!=json!(identity) {return Err(invalid(format!("unsupported native source {key}")));}
    }
    let resume=read_resume(source)?;
    if resume.next_step!=original.optimizer_steps {return Err(invalid("native source optimizer step and resume cursor differ"));}
    let resume_value=migration_resume(source,options)?;
    let model_reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).map_err(weights_error)?;
    let (metadata,scalars)=(model_reader.metadata().clone(),model_reader.scalars().clone());
    let old=model_reader.into_tensors().map_err(weights_error)?;let parameters=parameter_map(&old)?;
    let device=burn::prelude::Device::ndarray();device.seed(seed);
    let expected=config.init(&device).map_err(|error|invalid(error.to_string()))?.collect(None,None,false);
    let states=config.denoiser.circuit_states;let groups=config.denoiser.gate_groups;let hidden=config.denoiser.hidden;
    for (name,shape) in DROPPED_CHAIN_PARAMETERS.iter().zip([vec![states],vec![1],vec![hidden,groups],vec![groups]]) {
        let tensor=old.iter().find(|tensor|tensor.name==*name).ok_or_else(||invalid(format!("native source lacks {name}")))?;
        if tensor.shape.as_ref()!=shape.as_slice() {return Err(invalid(format!("inconsistent retired source shape {name}")));}
        if tensor.param_id.is_none()||tensor.dtype!=DType::F32 {
            return Err(invalid(format!("invalid retired source parameter {name}")));
        }
        if name.starts_with("denoiser.chain_circuit.")&&bridge::to_data(tensor).map_err(weights_error)?.iter::<f64>().any(|value|!value.is_finite()) {
            return Err(invalid(format!("non-finite retired source intrinsic {name}")));
        }
    }
    if old.iter().any(|tensor|NEW_COUNT_PARAMETERS.contains(&tensor.name.as_str())) {return Err(invalid("native source already contains H070 count parameters"));}
    let mut gone=BTreeSet::new();let mut trimmed=BTreeMap::new();let mut tensors=Vec::with_capacity(expected.len());
    for tensor in &old {
        if DROPPED_CHAIN_PARAMETERS.contains(&tensor.name.as_str()) {
            if let Some(id)=tensor.param_id {gone.insert(id);}continue;
        }
        let current=expected.iter().find(|current|current.name==tensor.name).ok_or_else(||invalid(format!("unknown source tensor {}",tensor.name)))?;
        if tensor.dtype!=current.dtype || tensor.param_id.is_some()!=current.param_id.is_some() {return Err(invalid("native tensor dtype/parameter layout differs"));}
        if ["denoiser.gate_head.initial.weight","denoiser.gate_head.initial.bias"].contains(&tensor.name.as_str()) {
            let mapped=trim_initial_output(tensor,&current.shape)?;
            trimmed.insert(tensor.param_id.ok_or_else(||invalid("initial gate lacks parameter ID"))?,current.shape.to_vec());
            tensors.push(mapped);
        } else {
            if tensor.shape!=current.shape {return Err(invalid(format!("retained tensor shape differs: {}",tensor.name)));}
            tensors.push(tensor.clone());
        }
    }
    let mut ids=<rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(seed);
    let mut used=parameters.keys().copied().collect::<BTreeSet<_>>();let mut added=Vec::new();
    for current in &expected {
        if tensors.iter().any(|tensor|tensor.name==current.name) {continue;}
        if !NEW_COUNT_PARAMETERS.contains(&current.name.as_str()) {return Err(invalid(format!("source lacks retained tensor {}",current.name)));}
        let id=loop {let id=rand::Rng::random::<u64>(&mut ids);if used.insert(id) {break id;}};
        let tensor=bridge::from_data(bridge::to_data(current).map_err(weights_error)?,current.name.clone(),Some(id));
        added.push(tensor.clone());tensors.push(tensor);
    }
    if added.len()!=NEW_COUNT_PARAMETERS.len() {return Err(invalid("incomplete new H070 parameter inventory"));}
    let optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).map_err(weights_error)?;
    let (mut paths,mut clocks)=(optimizer.metadata().clone(),optimizer.scalars().clone());
    let old_moments=optimizer.into_tensors().map_err(weights_error)?;
    super::super::checkpoint_bundle::validate_optimizer_inventory(&old,&old_moments,&paths,&clocks)?;
    // The four-coordinate stopped source ABI remains strict and separate from native v15.
    for parameter in old.iter().filter(|tensor|matches!(tensor.name.as_str(),
        "denoiser.chain_circuit.initial"|"denoiser.chain_circuit.transition"|"denoiser.chain_circuit.stop"|"denoiser.chain_circuit.stop_initial")) {
        let id=parameter.param_id.ok_or_else(||invalid("source intrinsic lacks parameter ID"))?;
        let prefix=format!("{id}.");
        if paths.contains_key(&id.to_string())||clocks.keys().any(|key|key.starts_with(&prefix))
            ||old_moments.iter().any(|moment|moment.param_id==Some(id)) {
            return Err(invalid(format!("stopped source intrinsic {} must have no Adam state",parameter.name)));
        }
    }
    let optimizer_sha256=&original.files.iter().find(|entry|entry.file==OPTIMIZER_FILE)
        .ok_or_else(||invalid("source optimizer lacks a checksum"))?.sha256;
    let mut source_receipt=super::super::production_checkpoint::optimizer_inventory_receipt(&old,&paths,&clocks,optimizer_sha256)?;
    source_receipt["intrinsic_circuit_optimizer"]=old_config["train"]["circuit_optimizer_policy"].clone();
    for parameter in source_receipt["parameters"].as_array_mut().ok_or_else(||invalid("invalid source optimizer receipt"))? {
        if matches!(parameter["path"].as_str(),Some("denoiser.chain_circuit.stop"|"denoiser.chain_circuit.stop_initial")) {
            parameter["optimizer"]=json!("intrinsic_eq9_no_state");
        }
    }
    if read_json(&source.join(OPTIMIZER_INVENTORY_FILE))?!=source_receipt {
        return Err(invalid("stopped source optimizer differs from its checksummed receipt"));
    }
    let mut moments=Vec::with_capacity(old_moments.len());
    for moment in old_moments {
        let id=moment.param_id.ok_or_else(||invalid("optimizer moment lacks ID"))?;
        if gone.contains(&id) {continue;}
        moments.push(if let Some(shape)=trimmed.get(&id) {trim_initial_output(&moment,shape)?} else {moment});
    }
    paths.retain(|key,_|!key.parse::<u64>().is_ok_and(|id|gone.contains(&id)));
    clocks.retain(|key,_|!key.split_once('.').is_some_and(|(id,_)|id.parse::<u64>().is_ok_and(|id|gone.contains(&id))));
    // Missing Adam state means a genuinely unvisited parameter; do not fabricate trained clocks.
    super::super::checkpoint_bundle::validate_native_optimizer_inventory(&tensors,&moments,&paths,&clocks)?;
    let momentum_reader=Reader::from_file_exact(source.join(CIRCUIT_MOMENTUM_FILE)).map_err(weights_error)?;
    let (momentum_meta,momentum_scalars)=(momentum_reader.metadata().clone(),momentum_reader.scalars().clone());
    let momentum=momentum_reader.into_tensors().map_err(weights_error)?;
    use super::super::checkpoint_bundle::{CIRCUIT_FLOW_PREFIXES,validate_native_circuit_momentum};
    let mut kept_momentum=Vec::with_capacity(12);let mut removed_momentum=Vec::with_capacity(15);
    let mut seen=BTreeSet::new();let mut momentum_ids=BTreeSet::new();
    for tensor in momentum {
        if !seen.insert(tensor.name.clone())||!tensor.param_id.is_some_and(|id|momentum_ids.insert(id)) {
            return Err(invalid("duplicate stopped-source circuit momentum name or parameter ID"));
        }
        let retired=tensor.name.rsplit_once('.').is_some_and(|(prefix,field)|
            CIRCUIT_FLOW_PREFIXES.contains(&prefix)&&matches!(field,"stop"|"cont"|"stop_initial"));
        if retired {
            let width=if tensor.name.ends_with(".stop_initial"){2}else{states};
            if !tensor.shape.iter().copied().eq([width])||tensor.dtype!=DType::F32
                ||bridge::to_data(&tensor).map_err(weights_error)?.iter::<f64>().any(|value|!value.is_finite()||value<0.0) {
                return Err(invalid(format!("invalid stopped-source circuit momentum {}",tensor.name)));
            }
            removed_momentum.push(tensor.name);
        } else {kept_momentum.push(tensor);}
    }
    if removed_momentum.len()!=3*CIRCUIT_FLOW_PREFIXES.len() {
        return Err(invalid("stopped source lacks its full retired circuit momentum register inventory"));
    }
    validate_native_circuit_momentum(&kept_momentum,states)?;
    objective::clear_pending(&mut kept_momentum);
    let temporary=new_output(source,target)?;
    copy_members(source,&temporary.0,original,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,CIRCUIT_MOMENTUM_FILE])?;
    write_json(&temporary.0.join(CONFIG_FILE),&config)?;write_json(&temporary.0.join(RESUME_FILE),&resume_value)?;
    write_pack(&temporary.0.join(WEIGHTS_FILE),tensors,metadata,scalars)?;
    write_pack(&temporary.0.join(OPTIMIZER_FILE),moments,paths,clocks)?;
    write_pack(&temporary.0.join(CIRCUIT_MOMENTUM_FILE),kept_momentum,momentum_meta,momentum_scalars)?;
    super::super::production_checkpoint::write_optimizer_inventory(&temporary.0)?;
    let report=json!({"format":"dre-h070-native-chain-conversion-1","source_form":STORED_CHAIN_MODEL,
        "source_manifest_sha256":source_hash,"source_files":original.files,"optimizer_steps":original.optimizer_steps,
        "new_parameter_seed":seed,"initialized_parameters":tensor_inventory(&added)?,"trimmed_parameter_ids":trimmed,
        "removed_parameters":DROPPED_CHAIN_PARAMETERS,"removed_circuit_momentum":removed_momentum,"config":config_changes,
        "trusted_inventory_sha256":options.trusted_inventory_sha256,"max_slots":options.max_slots,"max_calls":options.max_calls,
        "preservation":"retained tensor bytes, IDs, Adam moments/local clocks, completed circuit momentum, cursor, RNG and schedule unchanged; initial-gate last output and matching moments sliced; pending circuit flows restart under the new objective"});
    write_json(&temporary.0.join(FAITHFUL_CONVERSION_FILE),&report)?;
    let mut manifest=original.clone();manifest.ablation_switches=ablation_switches(&config);
    manifest.ablation_switches.insert("faithful_conversion".into(),"dre-h070-native-chain-conversion-1".into());
    manifest.ablation_switches.insert("source_query_formula".into(),crate::config::SOURCE_QUERY_FORMULA.into());
    for (key,limit) in [("max_slots",options.slot_limit()),("max_calls",options.call_limit())] {
        manifest.ablation_switches.insert(key.into(),limit.map_err(invalid)?.to_string());
    }
    update_files(&temporary.0,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,CIRCUIT_MOMENTUM_FILE,FAITHFUL_CONVERSION_FILE])?;
    write_json(&temporary.0.join(MANIFEST_FILE),&manifest)?;unchanged(source,original,source_hash)?;
    closed_bundle(&temporary.0)?;super::super::checkpoint_bundle::verified_training_resume(&temporary.0,&manifest)?;
    CircuitMomentum::load(&temporary.0,states,&device).map_err(invalid)?;
    temporary.sync()?;publish_new_bundle(&temporary.0,target)?;Ok(report)
}
