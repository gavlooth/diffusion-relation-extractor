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

const GAUSSIAN_IDENTITIES:[(&str,&str);5]=[("state_policy","canonical_raw_boundary_none_inactive_centered_y_log_simplex_v1"),
    ("forward_policy","support_calibrated_gaussian_markov_terminal_erasure_v1"),("reverse_policy","whole_document_clean_joint_gaussian_bridge_mixture_v1"),
    ("completion_policy","frozen_hidden_canonical_joint_completion_with_entropy_v1"),("report_policy","actual_noise_calls_fixed_document_targets_first_last_v1")];
const GAUSSIAN_TIME:&str="five_semantic_fields_j_a_sigma_silu15_64_2h_v1";
const GAUSSIAN_OBJECTIVE:&str="document_k_complete_or_observed_ce_completion_entropy_one_lag_self_conditioning_v7";
const PRE_COUNT_OBJECTIVE:&str="document_proper_clean_ce_k_completion_entropy_half_direct_own_v6";
const PRE_COUNT_SELECTION:&str="gpu_final_canonical_event_empty_log_odds_total160_v6";

/// Replace the parameters `remove` names (with their Adam state) by `add`, each with trained Adam
/// state at local clock 3, and rewrite the optimizer receipt. Returns the new parameter IDs.
fn swap_families(source:&Path,remove:&dyn Fn(&str)->bool,add:&[(&str,Vec<usize>)])->Vec<u64> {
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut weights=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let gone:BTreeSet<_>=weights.iter().filter(|tensor|remove(&tensor.name)).filter_map(|tensor|tensor.param_id).collect();
    weights.retain(|tensor|!remove(&tensor.name));
    let mut used:BTreeSet<_>=weights.iter().filter_map(|tensor|tensor.param_id).chain(gone.iter().copied()).collect();
    let ids=add.iter().map(|_|loop {let id=ParamId::new().val();if used.insert(id) {break id;}}).collect::<Vec<_>>();
    for (((name,shape),id),offset) in add.iter().zip(&ids).zip(0..) {weights.push(tensor(name,*id,shape.clone(),offset as f32*0.5-1.0));}
    write_pack(&source.join(WEIGHTS_FILE),weights,metadata,scalars).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let (mut paths,mut moment_scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut moments=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let removed=|id:u64|gone.contains(&id);
    moments.retain(|moment|!moment.param_id.is_some_and(removed));
    paths.retain(|path,_|!path.parse::<u64>().is_ok_and(removed));
    moment_scalars.retain(|name,_|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(removed)));
    for ((name,shape),&id) in add.iter().zip(&ids) {
        paths.insert(id.to_string(),(*name).into());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(shape.len()));moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(3usize));
        for (field,offset) in [("momentum.moment_1",0.25),("momentum.moment_2",0.5),("momentum.max_moment_2",0.5)] {
            if field=="momentum.max_moment_2"&&!maximum {continue;}
            moments.push(tensor(&format!("{id}.{field}"),id,shape.clone(),offset));
        }
    }
    write_pack(&source.join(OPTIMIZER_FILE),moments,paths,moment_scalars).unwrap();
    super::super::production_checkpoint::write_optimizer_inventory(source).unwrap();
    ids
}

/// A native bundle in the stored Gaussian form (the diffusion-basis runs): the noise-level input
/// and the self-conditioning projections with trained Adam state instead of the soft-mask scalars,
/// the Gaussian identities and config keys, the Gaussian validation score identity with best and
/// latest F1, and a trained count network in the previous format. Returns the bundle and the IDs
/// of the Gaussian-only parameters.
fn stored_gaussian(root:&Path)->(PathBuf,Vec<u64>) {
    use super::super::count_network::{COUNT_NETWORK_FILE,CountNetwork};
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let (_,config)=fixture_config();let h=config.denoiser.hidden;
    let source=native_bundle(root,3);
    let mut manifest=closed_bundle(&source).unwrap();
    let families=[(TIME_FAMILIES[0],vec![15,64]),(TIME_FAMILIES[1],vec![64]),(TIME_FAMILIES[2],vec![64,2*h]),(TIME_FAMILIES[3],vec![2*h])]
        .into_iter().chain(SELF_CONDITIONING.iter().map(|name|(*name,vec![h,h]))).collect::<Vec<_>>();
    let ids=swap_families(&source,&|name|NEW_FAMILIES.iter().any(|prefix|name.starts_with(prefix)),&families);
    let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
    value["model"]=json!(GAUSSIAN_MODEL);manifest.ablation_switches.insert("model".into(),GAUSSIAN_MODEL.into());
    for (key,identity) in GAUSSIAN_IDENTITIES {value[key]=json!(identity);manifest.ablation_switches.insert(key.into(),identity.into());}
    value["time_policy"]=json!(GAUSSIAN_TIME);
    value["train"]["joint_weighting_policy"]=json!(GAUSSIAN_OBJECTIVE);
    assert!(value["train"].as_object_mut().unwrap().remove("soft_mask_probability").is_some()
        &&value["train"]["optimizer"].as_object_mut().unwrap().remove("soft_mask_learning_rate").is_some());
    write_json(&source.join(CONFIG_FILE),&value).unwrap();
    manifest.ablation_switches.insert("joint_weighting_policy".into(),json!(GAUSSIAN_OBJECTIVE).to_string());
    manifest.ablation_switches.insert("selection_policy".into(),STORED_SELECTION_SCORE.into());
    for key in STORED_SWITCHES {manifest.ablation_switches.insert(key.into(),if key=="time_policy" {GAUSSIAN_TIME.into()} else {format!("stored {key}")});}
    let mut resume=read_json(&source.join(RESUME_FILE)).unwrap();
    (resume["best_f1"],resume["latest_f1"],resume["selection_score_identity"])=(json!(0.3),json!(0.2),json!(STORED_SELECTION_SCORE));
    resume["consumed_tokens"]=json!(123456789u64);
    write_json(&source.join(RESUME_FILE),&resume).unwrap();
    let mut network=CountNetwork::load(&source).unwrap();
    for (index,((parameter,first),second)) in network.parameters.iter_mut().zip(&mut network.adam_first).zip(&mut network.adam_second).enumerate() {
        *parameter+=0.001*(index%13) as f64+0.002;*first=0.01*(index%5) as f64+0.01;*second=0.02*(index%3) as f64+0.02;
    }
    (network.adam_steps,network.updates,network.format)=(7,7,STORED_COUNT_NETWORK_FORMAT.into());
    write_json(&source.join(COUNT_NETWORK_FILE),&serde_json::to_value(&network).unwrap()).unwrap();
    update_files(&source,&mut manifest,&[CONFIG_FILE,RESUME_FILE,COUNT_NETWORK_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err(),"the stored form does not load into the current model");
    (source,ids)
}

/// T9 on any stored form: identities current, Gaussian keys and switches gone, removed parameters
/// and their Adam state gone, the new families at the current initialisation with zero Adam state
/// and a zero local clock, every other tensor, moment, clock, resume value and member unchanged,
/// the source unchanged, a strict load, and a second conversion refused.
fn check_conversion(root:&Path,source:&Path,removed:&[u64])->(PathBuf,Value) {
    use super::super::count_network::COUNT_NETWORK_FILE;
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let manifest=closed_bundle(source).unwrap();
    let source_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let target=root.join("converted");
    let report=convert_to_current(source,&target).unwrap();
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_hash,"the source is unchanged");
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(native.config.model,crate::config::TRIPLET_MODEL);
    assert_eq!(native.config.train.joint_weighting_policy,crate::config::JOINT_WEIGHTING_POLICY);
    assert!(STORED_SWITCHES.iter().all(|key|!native.manifest.ablation_switches.contains_key(*key)));
    assert!(!read_json(&target.join(CONFIG_FILE)).unwrap().as_object().unwrap().contains_key("time_policy"));
    assert_eq!(super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap().next_step,3);
    let (mut old_resume,mut new_resume)=(read_json(&source.join(RESUME_FILE)).unwrap(),read_json(&target.join(RESUME_FILE)).unwrap());
    assert_eq!((&new_resume["best_f1"],&new_resume["latest_f1"]),(&Value::Null,&Value::Null));
    assert_eq!(new_resume["selection_score_identity"],json!(crate::config::SELECTION_POLICY));
    assert_eq!(report["selection_reset"]["previous_best_f1"],json!(0.3));
    for key in ["best_f1","latest_f1","selection_score_identity"] {old_resume[key]=Value::Null;new_resume[key]=Value::Null;}
    assert_eq!(old_resume,new_resume,"cursor, consumed tokens and schedule are kept");
    let (old,new)=(table(&source.join(WEIGHTS_FILE)),table(&target.join(WEIGHTS_FILE)));
    let old_ids:BTreeSet<_>=old.values().filter_map(|tensor|tensor.param_id).collect();
    let (_,config)=fixture_config();
    let initial=config.init(&Device::ndarray()).unwrap().collect(None,None,false).into_iter().map(|tensor|(tensor.name.clone(),tensor))
        .collect::<BTreeMap<_,_>>();
    let mut added=Vec::new();
    for (name,tensor) in &new {
        if NEW_FAMILIES.iter().any(|prefix|name.starts_with(prefix)) {
            assert!(!old.contains_key(name)&&!old_ids.contains(&tensor.param_id.unwrap()));
            assert_eq!(&tensor.to_bytes().unwrap()[..],&initial[name].to_bytes().unwrap()[..],"{name} at its initialisation");
            added.push(tensor.param_id.unwrap());
        } else {same_tensor(&old[name],tensor);}
    }
    assert!(!added.is_empty(),"the soft-mask scalars are added");
    assert_eq!(report["initialized_parameters"].as_array().unwrap().len(),added.len());
    assert_eq!(new.len()+removed.len(),old.len()+added.len());
    let removed_report=report["removed_parameters"].as_array().unwrap();
    assert_eq!(removed_report.iter().map(|parameter|parameter["parameter_id"].as_u64().unwrap()).collect::<BTreeSet<_>>(),
        removed.iter().copied().collect::<BTreeSet<_>>());
    assert!(removed_report.iter().all(|parameter|parameter["adam_local_time"]==json!(3)));
    let (old_state,new_state)=(Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap(),Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap());
    for id in removed {
        assert!(!new_state.metadata().contains_key(&id.to_string()));
        assert!(!new_state.scalars().keys().any(|key|key.starts_with(&format!("{id}."))));
    }
    for (name,value) in old_state.scalars() {
        if !removed.iter().any(|id|name.starts_with(&format!("{id}."))) {assert_eq!(new_state.scalars()[name],*value);}
    }
    let (old_adam,new_adam)=(table(&source.join(OPTIMIZER_FILE)),table(&target.join(OPTIMIZER_FILE)));
    for (name,moment) in &old_adam {
        if removed.contains(&moment.param_id.unwrap()) {assert!(!new_adam.contains_key(name));} else {same_tensor(moment,&new_adam[name]);}
    }
    for id in &added {
        assert_eq!(usize::try_from(new_state.scalars()[&format!("{id}.momentum.time")]).unwrap(),0);
        for (name,moment) in new_adam.iter().filter(|(_,moment)|moment.param_id==Some(*id)) {
            assert!(bridge::to_data(moment).unwrap().iter::<f32>().all(|value|value==0.0),"{name} starts at zero");
        }
    }
    for file in &manifest.files {
        if ![CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,COUNT_NETWORK_FILE].contains(&file.file.as_str()) {
            assert_eq!(checksum(&target.join(&file.file)).unwrap(),file.sha256,"{} copied unchanged",file.file);
        }
    }
    assert!(convert_to_current(&target,&root.join("again")).is_err(),"a converted bundle is not a stored form");
    (target,report)
}

/// T9, Gaussian form: the count network keeps every value except its summary columns and their
/// moments, which are zero; the config loses `time_policy` and gains the soft-mask settings.
#[test]
fn gaussian_conversion_keeps_every_other_state_and_loads_strictly() {
    use super::super::count_network::{COUNT_NETWORK_FILE,COUNT_NETWORK_FORMAT,CountNetwork,SUMMARY};
    let root=Root::new();
    let (source,removed)=stored_gaussian(&root.0);
    let (target,report)=check_conversion(&root.0,&source,&removed);
    assert_eq!(report["config"]["removed_keys"],json!({"time_policy":GAUSSIAN_TIME}));
    let added=report["config"]["added_keys"].as_object().unwrap();
    assert!(added.contains_key("train.soft_mask_probability")&&added.contains_key("train.optimizer.soft_mask_learning_rate"));
    let mut old:CountNetwork={let mut value=read_json(&source.join(COUNT_NETWORK_FILE)).unwrap();value["format"]=json!(COUNT_NETWORK_FORMAT);
        serde_json::from_value(value).unwrap()};
    let new=CountNetwork::load(&target).unwrap();
    let width=new.input_width+1+SUMMARY;
    for values in [&mut old.parameters,&mut old.adam_first,&mut old.adam_second] {
        for row in 0..new.hidden {for column in new.input_width+1..width {assert_ne!(values[row*width+column],0.0);values[row*width+column]=0.0;}}
    }
    assert_eq!((&new.parameters,&new.adam_first,&new.adam_second,new.adam_steps,new.updates),
        (&old.parameters,&old.adam_first,&old.adam_second,7,7),"only the summary columns change");
}

/// T9, pre-count form (as H043 start-7992): the pre-count step (learned evidence strength and
/// confidence gate out, count network at the feature-free law, objective and readout identities
/// with the readout's trajectory count, the slot log-odds offset dropped) and the Gaussian step in
/// one path.
#[test]
fn pre_count_conversion_goes_through_one_path_and_loads_strictly() {
    use super::super::count_network::{COUNT_NETWORK_FILE,CountNetwork,feature_width};
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let root=Root::new();
    let (source,gaussian)=stored_gaussian(&root.0);
    let projections:BTreeSet<_>=table(&source.join(WEIGHTS_FILE)).values().filter(|tensor|SELF_CONDITIONING.contains(&tensor.name.as_str()))
        .map(|tensor|tensor.param_id.unwrap()).collect();
    let pre_count=swap_families(&source,&|name|SELF_CONDITIONING.contains(&name),&PRE_COUNT_FAMILIES.map(|name|(name,vec![2])));
    let mut manifest=closed_bundle(&source).unwrap();
    let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
    value["model"]=json!(PRE_COUNT_MODEL);value["train"]["joint_weighting_policy"]=json!(PRE_COUNT_OBJECTIVE);
    value["candidate_selection_policy"]=json!(PRE_COUNT_SELECTION);
    let guidance=value["guidance"].as_object_mut().unwrap();
    assert!(guidance.remove("readout_trajectories").is_some());guidance.insert("emit_log_odds_offset".into(),json!(0.0));
    write_json(&source.join(CONFIG_FILE),&value).unwrap();
    manifest.ablation_switches.insert("model".into(),PRE_COUNT_MODEL.into());
    manifest.ablation_switches.insert("joint_weighting_policy".into(),json!(PRE_COUNT_OBJECTIVE).to_string());
    manifest.ablation_switches.insert("candidate_selection_policy".into(),PRE_COUNT_SELECTION.into());
    std::fs::remove_file(source.join(COUNT_NETWORK_FILE)).unwrap();manifest.files.retain(|file|file.file!=COUNT_NETWORK_FILE);
    update_files(&source,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    let removed=gaussian.into_iter().filter(|id|!projections.contains(id)).chain(pre_count).collect::<Vec<_>>();
    assert_eq!(removed.len(),8,"four noise-level and four pre-count families");
    let (target,report)=check_conversion(&root.0,&source,&removed);
    assert_eq!(report["config"]["identities"]["candidate_selection_policy"]["source"],json!(PRE_COUNT_SELECTION));
    assert_eq!(report["config"]["removed_keys"]["guidance.emit_log_odds_offset"],json!(0.0));
    assert_eq!(report["config"]["added_keys"]["guidance.readout_trajectories"],json!(4));
    let (_,config)=fixture_config();
    let resume=super::super::checkpoint_bundle::verified_training_resume(&source,&manifest).unwrap();
    let counts=CountNetwork::load(&target).unwrap();
    let initial=CountNetwork::initial(feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,resume.rng_seed);
    assert_eq!((&counts.parameters,&counts.adam_first,&counts.adam_second,counts.updates),(&initial.parameters,&initial.adam_first,&initial.adam_second,0));
}
