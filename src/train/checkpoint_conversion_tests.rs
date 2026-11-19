use super::*;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::store::ModuleSnapshot;
use burn::tensor::{Bytes, Device};
use super::super::checkpoint_bundle::TokenizerFiles;
use super::super::production_checkpoint::RESUME_FILE;

const INITIAL_LOG_WEIGHTS:&str="denoiser.joint_circuit.initial_log_weights";
const STEP_BIAS:&str="denoiser.step_bias";

struct Root(PathBuf);
impl Root {
    fn new() -> Self {
        let path=std::env::temp_dir().join(format!("dre-gaussian-migration-{}",ParamId::new().val()));
        std::fs::create_dir(&path).unwrap();Self(path)
    }
}
impl Drop for Root { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
fn tensor(name:&str,id:u64,shape:Vec<usize>,offset:f32)->Tensor {
    let count=shape.iter().product();
    bridge::from_data(TensorData::new((0..count).map(|i|offset+i as f32*0.125).collect::<Vec<_>>(),shape),name.into(),Some(id))
}
fn table(path:&Path)->BTreeMap<String,Tensor> {
    Reader::from_file_exact(path).unwrap().into_tensors().unwrap().into_iter().map(|tensor|(tensor.name.clone(),tensor)).collect()
}
fn same_tensor(left:&Tensor,right:&Tensor) {
    assert_eq!(left.name,right.name);assert_eq!(left.param_id,right.param_id);
    assert_eq!(left.dtype,right.dtype);assert_eq!(left.shape,right.shape);
    assert_eq!(&left.to_bytes().unwrap()[..],&right.to_bytes().unwrap()[..]);
}
fn owned_tensor(tensor:Tensor)->Tensor {
    Tensor::new(tensor.name.clone(),tensor.dtype,tensor.shape.to_vec(),tensor.param_id,
        Bytes::from_bytes_vec(tensor.to_bytes().unwrap().to_vec()))
}
fn source_resume(step:usize)->Value {
    json!({"version":1,"next_step":step,"total_steps":200000,"elapsed_seconds":12345.25,
        "consumed_tokens":9007199254740993u64,"rng_seed":18446744073709551557u64,
        "accumulation":2,"batch_documents":1,"batch_tokens":8192,
        "packing":{"row_tokens":512,"row_slots":256,"max_padded_tokens":2048,
            "max_padded_slots":1024,"length_bucket":32,"max_document_tokens":4096},
        "packing_policy":super::super::production_packing::PACKING_POLICY,
        "best_f1":0.3,"latest_f1":0.2,"selection_score_identity":"native_validation_redfm_redocred_micro_f1_v1",
        "loader":{"next_sequence":9007199254740993u64,"seed":18446744073709551557u64,
            "cursor":{"epoch":11,"offset":18446744073709551553u64},"recovery":{"pending":[3,7]}},
        "validation_identity":"unchanged","validation_per_shard":2,
        "recorded_options":{"freeze_encoder":true,"train_indefinitely":true,"steps":200000,
            "seed":18446744073709551557u64,"learning_rate":0.0002,"warmup_steps":500},
        "tensor_transfer":{"format":"retained_old_transfer","source_steps":9646},
        "nonfinite_gradient_retries":4,"nonfinite_gradient_failures":1,"failed_batch":null})
}
/// A resume state in the current selection identity with no loader cursor or transfer.
fn native_resume(step:usize)->Value {
    let mut state=source_resume(step);
    state["best_f1"]=Value::Null;state["latest_f1"]=Value::Null;
    state["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    state["consumed_tokens"]=json!(0);state["elapsed_seconds"]=json!(0.0);
    state["loader"]=Value::Null;state["tensor_transfer"]=Value::Null;
    state
}
fn fixture_config()->(TokenizerFiles,RelationExtractorConfig) {
    let (tokenizer,loaded)=TokenizerFiles::read(&super::super::production_gradient::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(
        tokenizer.model_file_name(),loaded.model_sha256_hex(),loaded.vocab_size()),crate::config::OntologyConfig::synthetic());
    (tokenizer,config)
}
/// A native bundle saved after `step` AdamW updates of the step bias: `dir/latest`.
fn native_bundle(dir:&Path,step:usize)->PathBuf {
    let (tokenizer,config)=fixture_config();
    let device=Device::ndarray().autodiff();let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..step {
        let gradients=GradientsParams::from_grads(model.denoiser.step_bias.val().square().sum().backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    super::super::production_checkpoint::save_production_bundle(dir,"latest",&model,&config,&tokenizer,&optimizer,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1),
        &serde_json::from_value(native_resume(step)).unwrap()).unwrap();
    dir.join("latest")
}

#[derive(Module,Debug)]
struct Tiny {encoder:Linear,denoiser:dre_relations::triplet_head::TripletDenoiser}
fn tiny(device:&Device)->Tiny {
    Tiny {encoder:LinearConfig::new(2,3).init(device),denoiser:dre_relations::triplet_head::TripletDenoiserConfig::new()
        .with_hidden(8).with_heads(1).with_head_dim(8).with_graph_hidden(16).with_circuit_states(2).with_slot_chunk(2).init(device)}
}

#[cfg(unix)]
#[test]
fn read_only_native_averages_keep_fresh_optimizer() {
    use std::os::unix::fs::PermissionsExt;
    struct Restore(Vec<(PathBuf,std::fs::Permissions)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (path,permissions) in &self.0 { std::fs::set_permissions(path,permissions.clone()).unwrap(); }
        }
    }
    let root=Root::new();
    let natives=[native_bundle(&root.0.join("first"),2),native_bundle(&root.0.join("last"),3)];
    let mut restore=Restore(Vec::new());
    for native in &natives {
        for entry in std::fs::read_dir(native).unwrap() {
            let path=entry.unwrap().path();restore.0.push((path.clone(),std::fs::metadata(&path).unwrap().permissions()));
            std::fs::set_permissions(path,std::fs::Permissions::from_mode(0o444)).unwrap();
        }
        restore.0.push((native.clone(),std::fs::metadata(native).unwrap().permissions()));
        std::fs::set_permissions(native,std::fs::Permissions::from_mode(0o555)).unwrap();
    }
    let snapshots:Vec<_>=natives.iter().map(|path|closed_bundle(path).unwrap()).collect();
    let output=root.0.join("mean");average_weights(&output,&natives).unwrap();
    let manifest=closed_bundle(&output).unwrap();assert_eq!(manifest.optimizer_steps,3);
    assert_eq!(manifest.ablation_switches["optimizer_treatment"],"fresh_optimizer_initialization");
    assert!(Reader::from_file_exact(output.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap().is_empty());
    assert_eq!(std::fs::read(output.join(RESUME_FILE)).unwrap(),std::fs::read(natives[1].join(RESUME_FILE)).unwrap());
    let weights=table(&output.join(WEIGHTS_FILE));
    let left=table(&natives[0].join(WEIGHTS_FILE));let right=table(&natives[1].join(WEIGHTS_FILE));
    let expected=bridge::to_data(&left[STEP_BIAS]).unwrap().iter::<f64>()
        .zip(bridge::to_data(&right[STEP_BIAS]).unwrap().iter::<f64>()).map(|(a,b)|((a+b)/2.0) as f32).collect::<Vec<_>>();
    assert_eq!(bridge::to_data(&weights[STEP_BIAS]).unwrap().iter::<f32>().collect::<Vec<_>>(),expected);
    for (source,original) in natives.iter().zip(snapshots) { assert_eq!(closed_bundle(source).unwrap(),original); }
    assert!(average_weights(&natives[0].join("illegal"),&natives).is_err());
    assert!(average_weights(&output,&natives).is_err());
}

#[test]
fn native_mixed_inventory_rejects_entire_neural_deletion_partial_state_and_pc_adam() {
    use super::super::checkpoint_bundle::{verified_bundle_manifest,verified_training_resume};
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let root=Root::new();let target=native_bundle(&root.0,3);
    let original=closed_bundle(&target).unwrap();
    let original_bytes=std::fs::read(target.join(OPTIMIZER_FILE)).unwrap();
    let weights=table(&target.join(WEIGHTS_FILE));
    let neural=weights[STEP_BIAS].param_id.unwrap();
    let pc=weights[INITIAL_LOG_WEIGHTS].param_id.unwrap();
    let pc_shape=weights[INITIAL_LOG_WEIGHTS].shape.to_vec();
    let reader=Reader::from_bytes(Bytes::from_bytes_vec(original_bytes.clone())).unwrap();
    let paths=reader.metadata().clone();let scalars=reader.scalars().clone();
    let moments=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let publish=|manifest:&mut BundleManifest| {
        update_files(&target,manifest,&[OPTIMIZER_FILE]).unwrap();
        write_json(&target.join(MANIFEST_FILE),manifest).unwrap();
        verified_bundle_manifest(&target).unwrap()
    };
    let mut manifest=original.clone();
    let neural_key=neural.to_string();let neural_prefix=format!("{neural}.");
    let absent_paths=paths.iter().filter(|(id,_)|*id!=&neural_key)
        .map(|(id,path)|(id.clone(),path.clone())).collect();
    let absent_scalars=scalars.iter().filter(|(key,_)|!key.starts_with(&neural_prefix))
        .map(|(key,value)|(key.clone(),*value)).collect();
    let absent_moments=moments.iter().filter(|tensor|tensor.param_id!=Some(neural)).cloned().collect();
    write_pack(&target.join(OPTIMIZER_FILE),absent_moments,absent_paths,absent_scalars).unwrap();
    let error=verified_training_resume(&target,&publish(&mut manifest)).unwrap_err().to_string();
    assert!(error.contains("checksummed receipt"),"{error}");
    assert!(super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).is_err());

    let missing_moment=format!("{neural}.momentum.moment_2");
    let partial=moments.iter().filter(|tensor|tensor.name!=missing_moment).cloned().collect();
    write_pack(&target.join(OPTIMIZER_FILE),partial,paths.clone(),scalars.clone()).unwrap();
    assert!(verified_training_resume(&target,&publish(&mut manifest)).unwrap_err().to_string().contains("incomplete state"));

    let mut pc_paths=paths.clone();let mut pc_scalars=scalars.clone();let mut pc_moments=moments;
    pc_paths.insert(pc.to_string(),INITIAL_LOG_WEIGHTS.into());
    pc_scalars.insert(format!("{pc}.__rank"),Scalar::from(pc_shape.len()));
    pc_scalars.insert(format!("{pc}.momentum.time"),Scalar::from(0usize));
    for field in ["momentum.moment_1","momentum.moment_2"] {
        pc_moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;pc_shape.iter().product()],pc_shape.clone()),format!("{pc}.{field}"),Some(pc)));
    }
    write_pack(&target.join(OPTIMIZER_FILE),pc_moments,pc_paths,pc_scalars).unwrap();
    assert!(verified_training_resume(&target,&publish(&mut manifest)).unwrap_err().to_string().contains("must have no Adam state"));

    std::fs::write(target.join(OPTIMIZER_FILE),original_bytes).unwrap();
    manifest=original.clone();
    manifest.ablation_switches.insert("intrinsic_circuit_optimizer".into(),"old_adam".into());
    assert!(verified_training_resume(&target,&publish(&mut manifest)).unwrap_err().to_string().contains("optimizer identity"));
    manifest=original;
    manifest.files.retain(|entry|entry.file!=OPTIMIZER_INVENTORY_FILE);
    assert!(verified_training_resume(&target,&publish(&mut manifest)).unwrap_err().to_string().contains("checksummed optimizer inventory"));
}

#[test]
fn native_intrinsic_inventory_requires_normalized_log_rows() {
    let model=tiny(&Device::ndarray());
    let mut tensors=model.collect(None,None,false);
    super::super::checkpoint_bundle::validate_native_optimizer_inventory(
        &tensors,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap();
    let initial=tensors.iter_mut().find(|tensor|tensor.name==INITIAL_LOG_WEIGHTS).unwrap();
    *initial=bridge::from_data(TensorData::new(vec![0.0_f32;2],[2]),initial.name.clone(),initial.param_id);
    let error=super::super::checkpoint_bundle::validate_native_optimizer_inventory(
        &tensors,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap_err().to_string();
    assert!(error.contains("not normalized"),"{error}");
}

#[test]
fn fresh_native_save_records_unused_neural_adam_without_fabricating_state() {
    let root=Root::new();
    let (tokenizer,config)=fixture_config();
    let model=config.init(&Device::ndarray().autodiff()).unwrap();
    let optimizer=production_optimizer(&config.train.optimizer);
    let resume=serde_json::from_value(native_resume(0)).unwrap();
    super::super::production_checkpoint::save_production_bundle(
        &root.0,"latest",&model,&config,&tokenizer,&optimizer,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1),&resume).unwrap();
    let target=root.0.join("latest");
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap().next_step,0);
    let reader=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
    assert!(reader.metadata().is_empty());assert!(reader.scalars().is_empty());
    assert!(reader.into_tensors().unwrap().is_empty());
    let receipt=read_json(&target.join(super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE)).unwrap();
    assert!(receipt["parameters"].as_array().unwrap().iter().all(|parameter|
        parameter["optimizer"]=="unused_neural_no_adam"||parameter["optimizer"]=="intrinsic_eq9_no_state"));
}

/// A native bundle in its stored pre-count form (as H043 start-7992: no count network, learned
/// evidence strength and confidence gate with trained Adam state, no self-conditioning projections,
/// the half direct/own objective, the slot log-odds selection and no readout settings) converts in
/// one path into a new bundle that loads strictly: the count network is at the feature-free count
/// law, the four families and their Adam state are gone, the projections are zero with zero
/// moments and a zero local clock, both identities are current with the readout's trajectory
/// count and no threshold, every other weight, moment, clock and member is unchanged, the source is
/// unchanged, and a second conversion is refused.
#[test]
fn current_conversion_keeps_every_other_state_and_loads_strictly() {
    const SOURCE_OBJECTIVE_V6:&str="document_proper_clean_ce_k_completion_entropy_half_direct_own_v6";
    const SOURCE_SELECTION_V6:&str="gpu_final_canonical_event_empty_log_odds_total160_v6";
    let root=Root::new();
    let (_,config)=fixture_config();
    let source=native_bundle(&root.0,3);
    // The pre-change inventory: the same bundle without the projections, plus the four families
    // with trained Adam state, under the old objective identity.
    let mut manifest=closed_bundle(&source).unwrap();
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());let mut weights=reader.into_tensors().unwrap();
    let projection_ids:BTreeSet<_>=weights.iter().filter(|tensor|SELF_CONDITIONING.contains(&tensor.name.as_str()))
        .map(|tensor|tensor.param_id.unwrap()).collect();
    assert_eq!(projection_ids.len(),3);
    weights.retain(|tensor|!SELF_CONDITIONING.contains(&tensor.name.as_str()));
    let mut used:BTreeSet<_>=weights.iter().filter_map(|tensor|tensor.param_id).collect();
    let ids=RETIRED.map(|_|loop {let id=ParamId::new().val();if used.insert(id) {break id;}});
    for ((name,id),offset) in RETIRED.iter().zip(ids).zip([-0.5,2.0,1.0,0.25]) {weights.push(tensor(name,id,vec![2],offset));}
    write_pack(&source.join(WEIGHTS_FILE),weights,metadata,scalars).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let (mut paths,mut moment_scalars)=(reader.metadata().clone(),reader.scalars().clone());let mut moments=reader.into_tensors().unwrap();
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let projection=|id:u64|projection_ids.contains(&id);
    moments.retain(|moment|!moment.param_id.is_some_and(projection));
    paths.retain(|path,_|!path.parse::<u64>().is_ok_and(projection));
    moment_scalars.retain(|name,_|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(projection)));
    for (name,id) in RETIRED.iter().zip(ids) {
        paths.insert(id.to_string(),(*name).into());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(1usize));moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(3usize));
        for (field,offset) in [("momentum.moment_1",0.25),("momentum.moment_2",0.5),("momentum.max_moment_2",0.5)] {
            if field=="momentum.max_moment_2"&&!maximum {continue;}
            moments.push(tensor(&format!("{id}.{field}"),id,vec![2],offset));
        }
    }
    write_pack(&source.join(OPTIMIZER_FILE),moments,paths,moment_scalars).unwrap();
    super::super::production_checkpoint::write_optimizer_inventory(&source).unwrap();
    // The stored pre-count config: old identities and no readout settings (the field set before
    // §24.3), and no count network member.
    let mut config_value=read_json(&source.join(CONFIG_FILE)).unwrap();
    config_value["train"]["joint_weighting_policy"]=json!(SOURCE_OBJECTIVE_V6);
    config_value["candidate_selection_policy"]=json!(SOURCE_SELECTION_V6);
    config_value["model"]=json!(crate::config::PREVIOUS_TRIPLET_MODEL);
    let guidance=config_value["guidance"].as_object_mut().unwrap();
    assert!(guidance.remove("readout_trajectories").is_some()&&!guidance.contains_key("inclusion_threshold"));
    write_json(&source.join(CONFIG_FILE),&config_value).unwrap();
    manifest.ablation_switches.insert("joint_weighting_policy".into(),json!(SOURCE_OBJECTIVE_V6).to_string());
    manifest.ablation_switches.insert("candidate_selection_policy".into(),SOURCE_SELECTION_V6.into());
    manifest.ablation_switches.insert("model".into(),crate::config::PREVIOUS_TRIPLET_MODEL.into());
    let count_file=crate::train::count_network::COUNT_NETWORK_FILE;
    std::fs::remove_file(source.join(count_file)).unwrap();manifest.files.retain(|file|file.file!=count_file);
    update_files(&source,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err(),"the pre-change bundle does not load into the current model");
    let source_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let target=root.0.join("converted");
    let report=convert_to_current(&source,&target).unwrap();
    let removed=report["removed_parameters"].as_array().unwrap();
    assert_eq!(removed.len(),4);assert!(removed.iter().all(|parameter|parameter["adam_local_time"]==json!(3)));
    assert_eq!(report["added_parameters"].as_array().unwrap().len(),3);
    assert_eq!(report["objective"]["source"],json!(SOURCE_OBJECTIVE_V6));
    assert_eq!(report["candidate_selection"]["source"],json!(SOURCE_SELECTION_V6));
    assert_eq!(&report["candidate_selection"]["readout_trajectories"],&json!(4));
    assert!(report["candidate_selection"].get("inclusion_threshold").is_none());
    let resume=super::super::checkpoint_bundle::verified_training_resume(&source,&manifest).unwrap();
    let counts=crate::train::count_network::CountNetwork::load(&target).unwrap();
    let initial=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),
        dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed);
    assert_eq!((&counts.parameters,&counts.adam_first,&counts.adam_second,counts.updates),(&initial.parameters,&initial.adam_first,&initial.adam_second,0));
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_hash);
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(native.config.train.joint_weighting_policy,crate::config::JOINT_WEIGHTING_POLICY);
    assert_eq!(native.manifest.ablation_switches["joint_weighting_policy"],json!(crate::config::JOINT_WEIGHTING_POLICY).to_string());
    assert_eq!(native.config.candidate_selection_policy,crate::config::CANDIDATE_SELECTION_POLICY);
    assert_eq!(native.manifest.ablation_switches["candidate_selection_policy"],crate::config::CANDIDATE_SELECTION_POLICY);
    assert_eq!(native.config.guidance.readout_trajectories,4);
    assert_eq!(super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap().next_step,3);
    let (old,new)=(table(&source.join(WEIGHTS_FILE)),table(&target.join(WEIGHTS_FILE)));
    assert_eq!(new.len()+1,old.len(),"four families out, three projections in");
    let old_ids:BTreeSet<_>=old.values().filter_map(|tensor|tensor.param_id).collect();
    for (name,tensor) in &new {
        if SELF_CONDITIONING.contains(&name.as_str()) {
            assert!(!old.contains_key(name)&&!old_ids.contains(&tensor.param_id.unwrap()));
            assert!(bridge::to_data(tensor).unwrap().iter::<f32>().all(|value|value==0.0),"{name} starts at zero");
        } else {same_tensor(&old[name],tensor);}
    }
    assert!(RETIRED.iter().all(|name|!new.contains_key(*name)));
    let (old_state,new_state)=(Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap(),Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap());
    for id in ids {
        assert!(!new_state.metadata().contains_key(&id.to_string()));
        assert!(!new_state.scalars().keys().any(|key|key.starts_with(&format!("{id}."))));
    }
    for (name,value) in old_state.scalars() {
        if !ids.iter().any(|id|name.starts_with(&format!("{id}."))) {assert_eq!(new_state.scalars()[name],*value);}
    }
    let (old_adam,new_adam)=(table(&source.join(OPTIMIZER_FILE)),table(&target.join(OPTIMIZER_FILE)));
    for (name,moment) in &old_adam {
        if ids.contains(&moment.param_id.unwrap()) {assert!(!new_adam.contains_key(name));} else {same_tensor(moment,&new_adam[name]);}
    }
    for name in SELF_CONDITIONING {
        let id=new[name].param_id.unwrap();
        assert_eq!(new_state.metadata()[&id.to_string()],name);
        assert_eq!(usize::try_from(new_state.scalars()[&format!("{id}.momentum.time")]).unwrap(),0);
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            let key=format!("{id}.{field}");
            if field=="momentum.max_moment_2"&&!maximum {assert!(!new_adam.contains_key(&key));continue;}
            assert!(bridge::to_data(&new_adam[&key]).unwrap().iter::<f32>().all(|value|value==0.0));
        }
    }
    for file in &manifest.files {
        if ![CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE,count_file].contains(&file.file.as_str()) {
            assert_eq!(checksum(&target.join(&file.file)).unwrap(),file.sha256,"{} copied unchanged",file.file);
        }
    }
    assert!(convert_to_current(&target,&root.0.join("again")).is_err());
}

/// A current-model bundle written before the expected-F1 decision (selection identity v7 with
/// `guidance.inclusion_threshold`) does not load; the converter drops the threshold, writes the
/// current selection identity to config and manifest, clears the best and latest validation F1
/// measured under the threshold, copies every other member unchanged, and refuses a second conversion.
#[test]
fn selection_conversion_drops_the_inclusion_threshold_and_keeps_every_other_member() {
    let root=Root::new();
    let source=native_bundle(&root.0,3);
    let mut manifest=closed_bundle(&source).unwrap();
    let mut config_value=read_json(&source.join(CONFIG_FILE)).unwrap();
    let current=config_value.clone();
    config_value["candidate_selection_policy"]=json!(crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY);
    config_value["guidance"].as_object_mut().unwrap().insert("inclusion_threshold".into(),json!(0.5));
    write_json(&source.join(CONFIG_FILE),&config_value).unwrap();
    manifest.ablation_switches.insert("candidate_selection_policy".into(),crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY.into());
    let mut resume=read_json(&source.join(RESUME_FILE)).unwrap();
    (resume["best_f1"],resume["latest_f1"])=(json!(0.3),json!(0.2));
    write_json(&source.join(RESUME_FILE),&resume).unwrap();
    update_files(&source,&mut manifest,&[CONFIG_FILE,RESUME_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err(),"the threshold bundle does not load into the current model");
    let source_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let target=root.0.join("converted");
    let report=convert_to_current(&source,&target).unwrap();
    assert_eq!(report["candidate_selection"]["removed_inclusion_threshold"],json!(0.5));
    assert_eq!(report["candidate_selection"]["source"],json!(crate::config::PREVIOUS_CANDIDATE_SELECTION_POLICY));
    assert_eq!(report["candidate_selection"]["selection_reset"],json!({"previous_best_f1":0.3,"previous_latest_f1":0.2}));
    (resume["best_f1"],resume["latest_f1"])=(Value::Null,Value::Null);
    assert_eq!(read_json(&target.join(RESUME_FILE)).unwrap(),resume,"only the selection scores of the threshold rule are cleared");
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_hash,"the source is unchanged");
    assert_eq!(read_json(&target.join(CONFIG_FILE)).unwrap(),current,"the config is the current one: no threshold, the current identity");
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(native.config.candidate_selection_policy,crate::config::CANDIDATE_SELECTION_POLICY);
    assert_eq!(native.manifest.ablation_switches["candidate_selection_policy"],crate::config::CANDIDATE_SELECTION_POLICY);
    for file in manifest.files.iter().filter(|file|file.file!=CONFIG_FILE&&file.file!=RESUME_FILE) {
        assert_eq!(checksum(&target.join(&file.file)).unwrap(),file.sha256,"{} copied unchanged",file.file);
    }
    assert!(convert_to_current(&target,&root.0.join("again")).is_err());
}
