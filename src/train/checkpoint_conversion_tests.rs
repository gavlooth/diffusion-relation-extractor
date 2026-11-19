use super::*;
use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{GradientsParams, ModuleOptimizer};
use burn::store::{BurnpackStore, ModuleSnapshot};
use burn::tensor::{Device, Tensor as DeviceTensor};
use super::super::checkpoint_bundle::TokenizerFiles;
use super::super::production_checkpoint::TRANSFER_FILE;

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
fn same_migrated_parameter(parameter:&Tensor,new:&BTreeMap<String,Tensor>) {
    if let Some((_,name))=INTRINSIC_PATHS.iter().find(|(old,_)|*old==parameter.name) {
        let converted=&new[*name];
        assert_eq!(parameter.param_id,converted.param_id);
        assert_eq!(parameter.shape,converted.shape);
        let width=*parameter.shape.last().unwrap();
        let old=bridge::to_data(parameter).unwrap().iter::<f64>().collect::<Vec<_>>();
        let actual=bridge::to_data(converted).unwrap().iter::<f64>().collect::<Vec<_>>();
        for (source,target) in old.chunks(width).zip(actual.chunks(width)) {
            let maximum=source.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let sum=source.iter().map(|value|(value-maximum).exp()).sum::<f64>();
            assert!((target.iter().map(|value|value.exp()).sum::<f64>()-1.0).abs()<2e-6);
            for (logit,log_weight) in source.iter().zip(target) {
                assert!(((logit-maximum).exp()/sum-log_weight.exp()).abs()<2e-6);
            }
        }
        assert_ne!(&parameter.to_bytes().unwrap()[..],&converted.to_bytes().unwrap()[..]);
    } else {same_tensor(parameter,&new[&parameter.name]);}
}
fn owned_tensor(tensor:Tensor)->Tensor {
    Tensor::new(tensor.name.clone(),tensor.dtype,tensor.shape.to_vec(),tensor.param_id,
        Bytes::from_bytes_vec(tensor.to_bytes().unwrap().to_vec()))
}
pub(crate) fn source_resume(step:usize)->Value {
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
pub(crate) fn old_config(current:&RelationExtractorConfig)->Value {
    let mut value=serde_json::to_value(current).unwrap();
    value["model"]=json!(SOURCE_MODEL);
    value["train"]["joint_weighting_policy"]=json!(SOURCE_OBJECTIVE);
    value["train"]["proposal_rng_policy"]=json!(SOURCE_RNG);
    value["train"].as_object_mut().unwrap().remove("circuit_optimizer_policy");
    for key in ["state_policy","forward_policy","reverse_policy","time_policy","completion_policy",
        "candidate_selection_policy","report_policy"] { value.as_object_mut().unwrap().remove(key); }
    value
}
pub(crate) fn old_switches(value:&Value)->BTreeMap<String,String> {
    let mut result=BTreeMap::from([
        ("model".into(),SOURCE_MODEL.into()),("learned_output_policy".into(),crate::config::LEARNED_OUTPUT_POLICY.into()),
        ("circuit_policy".into(),crate::config::CIRCUIT_POLICY.into()),
        ("local_attention_policy".into(),crate::config::LOCAL_ATTENTION_POLICY.into()),
        ("local_attention_radius".into(),dre_attention::LOCAL_ATTENTION_RADIUS.to_string()),
        ("triplet_denoiser".into(),value["denoiser"].to_string()),
        ("query_policy".into(),"max_256_ceil_tokens_over_2_next_power_of_two_v1".into()),
        ("refinement_steps".into(),"4".into()),("feedback_policy".into(),SOURCE_STATE.into()),
        ("candidate_selection_policy".into(),SOURCE_SELECTION.into()),("joint_samples".into(),"40".into()),
        ("document_states".into(),"16".into())]);
    for key in ["schema_policy","output_schemas","default_output_schema"] { result.insert(key.into(),value[key].to_string()); }
    for key in ["sampling_seed","joint_weighting_policy","proposal_rng_policy"] { result.insert(key.into(),value["train"][key].to_string()); }
    result
}
fn fixture(path:&Path,step:usize,maximum:bool)->BundleManifest {
    let (tokenizer,loaded)=TokenizerFiles::read(&super::super::production_gradient::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(
        tokenizer.model_file_name(),loaded.model_sha256_hex(),loaded.vocab_size()),crate::config::OntologyConfig::synthetic());
    let device=Device::ndarray().autodiff();
    let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..3 {
        let gradients=GradientsParams::from_grads(model.denoiser.step_bias.val().square().sum().backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    let resume=serde_json::from_value(source_resume(step)).unwrap();
    let mut manifest=write_native_v9_fixture(path,&model,&config,&tokenizer,&optimizer,&resume);
    if maximum {
        let reader=Reader::from_file_exact(path.join(OPTIMIZER_FILE)).unwrap();
        let paths=reader.metadata().clone();let scalars=reader.scalars().clone();
        let mut moments=reader.into_tensors().unwrap();
        let maxima=moments.iter().filter(|moment|moment.name.ends_with(".momentum.moment_2")).map(|moment| {
            let mut maximum=moment.clone();maximum.name=moment.name.replace(".momentum.moment_2",".momentum.max_moment_2");maximum
        }).collect::<Vec<_>>();
        moments.extend(maxima);
        write_pack(&path.join(OPTIMIZER_FILE),moments,paths,scalars).unwrap();
        update_files(path,&mut manifest,&[OPTIMIZER_FILE]).unwrap();
    }
    write_json(&path.join("soft_diffusion_migration.json"),&json!({"format":"historical_provenance_kept"})).unwrap();
    update_files(path,&mut manifest,&["soft_diffusion_migration.json"]).unwrap();
    write_json(&path.join(MANIFEST_FILE),&manifest).unwrap();manifest
}

fn conversion_preserves_payloads_case(maximum:bool) {
        let root=Root::new();let source=root.0.join("source");let target=root.0.join("gaussian");
        let original=fixture(&source,6480,maximum);
        let snapshots:Vec<_>=std::fs::read_dir(&source).unwrap().map(|entry| {let path=entry.unwrap().path();let hash=checksum(&path).unwrap();(path,hash)}).collect();
        let manifest=migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).unwrap();
        assert_eq!(manifest.optimizer_steps,6480);assert_eq!(closed_bundle(&source).unwrap(),original);
        for (path,hash) in snapshots { assert_eq!(checksum(&path).unwrap(),hash); }
        let old=table(&source.join(WEIGHTS_FILE));let new=table(&target.join(WEIGHTS_FILE));
        let old_pack=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
        let new_pack=Reader::from_file_exact(target.join(WEIGHTS_FILE)).unwrap();
        assert_eq!(old_pack.metadata(),new_pack.metadata());assert_eq!(old_pack.scalars(),new_pack.scalars());
        assert!(!new.contains_key(EMPTY_DEPTH)&&RETIRED.iter().all(|name|!new.contains_key(*name)));
        let intrinsic_ids:BTreeSet<_>=INTRINSIC_PATHS.iter().map(|(name,_)|old[*name].param_id.unwrap()).collect();
        let dropped:BTreeSet<_>=std::iter::once(EMPTY_DEPTH).chain(RETIRED).map(|name|old[name].param_id.unwrap()).collect();
        for (name,parameter) in &old {
            if name==EMPTY_DEPTH||RETIRED.contains(&name.as_str()) { continue; }
            same_migrated_parameter(parameter,&new);
        }
        let old_adam=table(&source.join(OPTIMIZER_FILE));let new_adam=table(&target.join(OPTIMIZER_FILE));
        for (name,moment) in &old_adam {
            let id=moment.param_id.unwrap();
            if dropped.contains(&id) || intrinsic_ids.contains(&id) { assert!(!new_adam.contains_key(name));continue; }
            same_tensor(moment,&new_adam[name]);
        }
        let old_state=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
        let new_state=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
        let removed_ids=intrinsic_ids.iter().chain(&dropped).copied().collect::<BTreeSet<_>>();
        for (name,value) in old_state.scalars() {
            let id=name.split_once('.').unwrap().0.parse::<u64>().unwrap();
            if !removed_ids.contains(&id) { assert_eq!(new_state.scalars()[name],*value); }
        }
        for id in &removed_ids {
            assert!(!new_state.metadata().contains_key(&id.to_string()));
            assert!(!new_state.scalars().keys().any(|key|key.starts_with(&format!("{id}."))));
        }
        let old_ids:BTreeSet<_>=old.values().filter_map(|tensor|tensor.param_id).collect();
        for (name,shape) in [("time_input.weight",vec![15,64]),("time_input.bias",vec![64]),
            ("time_output.weight",vec![64,1024]),("time_output.bias",vec![1024]),("inactive_endpoint",vec![4,512]),
            ("previous_relation.weight",vec![512,512]),("previous_subject.weight",vec![512,512]),("previous_object.weight",vec![512,512])] {
            let parameter=&new[&format!("denoiser.{name}")];let id=parameter.param_id.unwrap();
            assert_eq!(parameter.shape.to_vec(),shape);assert!(!old_ids.contains(&id));
            if name.starts_with("previous_") { assert!(bridge::to_data(parameter).unwrap().iter::<f32>().all(|value|value==0.0)); }
            assert_eq!(usize::try_from(new_state.scalars()[&format!("{id}.momentum.time")]).unwrap(),0);
            assert_eq!(usize::try_from(new_state.scalars()[&format!("{id}.__rank")]).unwrap(),shape.len());
            for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
                let key=format!("{id}.{field}");
                if field=="momentum.max_moment_2"&&!maximum { assert!(!new_adam.contains_key(&key));continue; }
                assert!(bridge::to_data(&new_adam[&key]).unwrap().iter::<f32>().all(|value|value==0.0));
            }
        }
        let mut expected=source_resume(6480);expected["best_f1"]=Value::Null;expected["latest_f1"]=Value::Null;
        expected["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
        assert_eq!(read_json(&target.join(RESUME_FILE)).unwrap(),expected);
        let report=read_json(&target.join(MIGRATION_FILE)).unwrap();
        assert_eq!(report["caller_attested_source_commit"],SOURCE_COMMIT);assert_eq!(report["previous_selection"]["best_f1"],0.3);
        assert_eq!(report["initialized_parameters"].as_array().unwrap().len(),8);
        assert_eq!(report["intrinsic_optimizer"],crate::config::CIRCUIT_OPTIMIZER_POLICY);
        assert_eq!(report["intrinsic_transform"]["pc_payload_byte_identity"],false);
        assert_eq!(report["intrinsic_transform"]["fresh_momentum_state"],false);
        assert_eq!(manifest.ablation_switches["intrinsic_circuit_optimizer"],crate::config::CIRCUIT_OPTIMIZER_POLICY);
        let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
        assert_eq!(super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap().next_step,6480);
        let original_resume=read_json(&source.join(RESUME_FILE)).unwrap();
        assert_eq!(read_json(&target.join(SOURCE_INVENTORY_FILE)).unwrap()["resume"],original_resume);
        assert_eq!(std::fs::read(target.join("soft_diffusion_migration.json")).unwrap(),std::fs::read(source.join("soft_diffusion_migration.json")).unwrap());
        let value=read_json(&target.join(CONFIG_FILE)).unwrap();
        RelationExtractorConfig::from_bundle_value(value).unwrap();
        assert!(RelationExtractorConfig::from_bundle_value(read_json(&source.join(CONFIG_FILE)).unwrap()).is_err());
        assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err());
        assert!(migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).is_err());
        assert!(migrate_soft_diffusion(&target,&root.0.join("again"),SOURCE_COMMIT).is_err());
        assert!(migrate_soft_diffusion(&source,&source.join("inside"),SOURCE_COMMIT).is_err());
}

#[test]
fn conversion_preserves_payloads_all_adam_moments_local_times_and_full_width_progress() {
    conversion_preserves_payloads_case(false);
}

#[test]
fn conversion_preserves_payloads_maximum_adam_moments_local_times_and_full_width_progress() {
    conversion_preserves_payloads_case(true);
}

#[test]
fn conversion_rejects_wrong_pin_identity_and_partial_optimizer_without_publishing() {
    let root=Root::new();let source=root.0.join("source");let target=root.0.join("target");
    let mut manifest=fixture(&source,3,true);
    assert!(migrate_soft_diffusion(&source,&target,"not_the_source_commit").is_err());assert!(!target.exists());
    manifest.ablation_switches.insert("proposal_rng_policy".into(),"wrong".into());
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).is_err());assert!(!target.exists());
    manifest.ablation_switches=old_switches(&read_json(&source.join(CONFIG_FILE)).unwrap());
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();let paths=reader.metadata().clone();let scalars=reader.scalars().clone();
    // This fixture deliberately rewrites its optimizer file. Retain owned payloads,
    // not lazy file-backed readers whose original file is about to be replaced.
    let moments:Vec<_>=reader.into_tensors().unwrap().into_iter().map(|moment|
        Tensor::new(moment.name.clone(),moment.dtype,moment.shape.to_vec(),moment.param_id,
            Bytes::from_bytes_vec(moment.to_bytes().unwrap().to_vec()))).collect();
    let trained_id=table(&source.join(WEIGHTS_FILE))[BIAS].param_id.unwrap();
    let mut missing_paths=paths.clone();missing_paths.remove(&trained_id.to_string());
    let trained_prefix=format!("{trained_id}.");
    let missing_scalars=scalars.iter().filter(|(name,_)|!name.starts_with(&trained_prefix))
        .map(|(name,value)|(name.clone(),*value)).collect();
    let missing_moments=moments.iter().filter(|moment|moment.param_id!=Some(trained_id)).cloned().collect();
    write_pack(&source.join(OPTIMIZER_FILE),missing_moments,missing_paths,missing_scalars).unwrap();
    update_files(&source,&mut manifest,&[OPTIMIZER_FILE]).unwrap();write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    let error=migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).unwrap_err().to_string();
    assert!(error.contains("requires complete serialized Adam state"),"{error}");assert!(!target.exists());
    let mut partial=moments;partial.remove(0);
    write_pack(&source.join(OPTIMIZER_FILE),partial,paths,scalars).unwrap();
    update_files(&source,&mut manifest,&[OPTIMIZER_FILE]).unwrap();write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).is_err());assert!(!target.exists());
    std::fs::write(source.join(OPTIMIZER_FILE),b"tampered").unwrap();
    assert!(migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).is_err());assert!(!target.exists());
}

#[test]
fn intrinsic_conversion_uses_normalized_log_probability_coordinates_and_retains_ids() {
    let source=bridge::from_data(TensorData::new(vec![1000.0_f32,999.0,-1000.0,-999.0],[2,2]),
        INTRINSIC_PATHS[1].0.into(),Some(41));
    let target=intrinsic_log_weights(&source,INTRINSIC_PATHS[1].1).unwrap();
    assert_eq!(target.param_id,Some(41));
    let values=bridge::to_data(&target).unwrap().iter::<f64>().collect::<Vec<_>>();
    for row in values.chunks(2) {
        assert!((row.iter().map(|value|value.exp()).sum::<f64>()-1.0).abs()<1e-6);
    }
    assert!((values[0]-values[1]-1.0).abs()<1e-6);
    assert!((values[2]-values[3]+1.0).abs()<1e-6);
    let invalid=bridge::from_data(TensorData::new(vec![f32::INFINITY,0.0,0.0,0.0],[2,2]),
        source.name,source.param_id);
    assert!(intrinsic_log_weights(&invalid,INTRINSIC_PATHS[1].1).is_err());
}

#[test]
fn selection_migration_resets_only_an_obsolete_identity_and_preserves_progress() {
    let old=source_resume(9007199254740993usize);
    let migrated=migrate_resume(old.clone()).unwrap();
    for (key,value) in old.as_object().unwrap() {
        if !["best_f1","latest_f1","selection_score_identity"].contains(&key.as_str()) {
            assert_eq!(&migrated[key],value);
        }
    }
    let mut current=old;
    current["selection_score_identity"]=json!(crate::config::SELECTION_POLICY);
    assert_eq!(migrate_resume(current.clone()).unwrap(),current);
}

/// Inject only historical serialization differences into a genuine current module snapshot.
/// This is a test fixture, not a native loader or a historical inference implementation.
pub(crate) fn inject_native_v9_tensors(current:&[Tensor])->Vec<Tensor> {
    let mut output=Vec::new();let mut used:BTreeSet<_>=current.iter().filter_map(|tensor|tensor.param_id).collect();
    for parameter in current {
        // Native v9 had neither the Gaussian time inputs, the inactive endpoint nor self-conditioning.
        if parameter.name.starts_with("denoiser.time_input.")||parameter.name.starts_with("denoiser.time_output.")
            ||parameter.name=="denoiser.inactive_endpoint"||SELF_CONDITIONING.contains(&parameter.name.as_str()) { continue; }
        if let Some((old,_))=INTRINSIC_PATHS.iter().find(|(_,new)|*new==parameter.name) {
            let width=*parameter.shape.last().unwrap();
            let values=bridge::to_data(parameter).unwrap().iter::<f64>().enumerate()
                .map(|(index,value)|value+3.0+(index/width) as f64*0.125).collect::<Vec<_>>();
            output.push(bridge::from_data(TensorData::new(values,parameter.shape.to_vec())
                .convert_dtype(parameter.dtype),(*old).into(),parameter.param_id));
        } else { output.push(parameter.clone()); }
    }
    // Native v9 had the empty-depth bias and three-coordinate evidence strength and gate families.
    for (name,shape,offset) in std::iter::once((EMPTY_DEPTH,4,0.25)).chain(RETIRED.into_iter().zip([0.5,1.0,1.5,-0.25]).map(|(name,offset)|(name,3,offset))) {
        let id=loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
        output.push(tensor(name,id,vec![shape],offset));
    }
    output
}

fn write_native_v9_optimizer(path:&Path,old:&[Tensor],optimizer:&ModuleOptimizer)->Vec<Value> {
    let reader=Reader::from_bytes(optimizer.into_bytes().unwrap()).unwrap();
    let mut paths=reader.metadata().clone();let mut scalars=reader.scalars().clone();let moments=reader.into_tensors().unwrap();
    let parameters:BTreeMap<_,_>=old.iter().filter_map(|tensor|tensor.param_id.map(|id|(id,tensor))).collect();
    paths.retain(|id,_|parameters.contains_key(&id.parse::<u64>().unwrap()));
    for (id,path) in &mut paths {
        if let Some(parameter)=parameters.get(&id.parse::<u64>().unwrap()) {*path=parameter.name.clone();}
    }
    scalars.retain(|key,_|parameters.contains_key(&key.split_once('.').unwrap().0.parse::<u64>().unwrap()));
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    let mut old_moments=Vec::new();
    for moment in moments {
        let Some(parameter)=parameters.get(&moment.param_id.unwrap()) else {continue;};
        assert_eq!(parameter.shape,moment.shape);old_moments.push(moment);
    }
    // This helper receives a live, freshly constructed fixture optimizer, not a
    // serialized historical optimizer. Its absent entries never received a gradient.
    let mut defaults=Vec::new();
    for (&id,parameter) in &parameters {
        if paths.contains_key(&id.to_string()) {continue;}
        paths.insert(id.to_string(),parameter.name.clone());
        scalars.insert(format!("{id}.__rank"),Scalar::from(parameter.shape.len()));
        scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
        defaults.push(json!({"parameter_id":id,"name":parameter.name,"local_time":0,"moments":0,
            "basis":"newly initialized fixture parameter absent from its live optimizer; never received a gradient"}));
        for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
            if field=="momentum.max_moment_2"&&!maximum {continue;}
            let shape=parameter.shape.to_vec();
            old_moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;shape.iter().product()],shape)
                .convert_dtype(parameter.dtype),format!("{id}.{field}"),Some(id)));
        }
    }
    super::super::checkpoint_bundle::validate_optimizer_inventory(old,&old_moments,&paths,&scalars).unwrap();
    write_pack(path,old_moments,paths,scalars).unwrap();defaults
}

/// Package real module weights, tokenizer bytes, and trained optimizer state as the
/// historical serialization fixture; no reduced architecture or loader exception.
pub(crate) fn write_native_v9_fixture(dir:&Path,model:&crate::RelationExtractor,config:&RelationExtractorConfig,
    tokenizer:&TokenizerFiles,optimizer:&ModuleOptimizer,resume:&super::super::production_checkpoint::ResumeState)->BundleManifest {
    let mut manifest=super::super::checkpoint_bundle::save_bundle(dir,model,config,tokenizer,
        super::super::checkpoint_bundle::BundleState {phase:2,optimizer_steps:resume.next_step}).unwrap();
    let reader=Reader::from_file_exact(dir.join(WEIGHTS_FILE)).unwrap();
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let old=inject_native_v9_tensors(&reader.into_tensors().unwrap());
    let zero_defaults=write_native_v9_optimizer(&dir.join(OPTIMIZER_FILE),&old,optimizer);
    write_pack(&dir.join(WEIGHTS_FILE),old,metadata,scalars).unwrap();
    let config_value=old_config(config);write_json(&dir.join(CONFIG_FILE),&config_value).unwrap();
    let mut state=serde_json::to_value(resume).unwrap();
    state["selection_score_identity"]=json!("native_validation_redfm_redocred_micro_f1_v1");
    write_json(&dir.join(RESUME_FILE),&state).unwrap();
    manifest.ablation_switches=old_switches(&config_value);
    update_files(dir,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE]).unwrap();
    if !zero_defaults.is_empty() {
        let name="optimizer_zero_state_amendment.json";
        write_json(&dir.join(name),&json!({"format":"dre-explicit-fixture-adam-zero-amendment-1",
            "weights_sha256":checksum(&dir.join(WEIGHTS_FILE)).unwrap(),"parameters":zero_defaults,
            "scope":"live freshly initialized test fixture only; no historical missing-state inference"})).unwrap();
        update_files(dir,&mut manifest,&[name]).unwrap();
    }
    if let Some(transfer)=&resume.tensor_transfer {
        write_json(&dir.join(TRANSFER_FILE),transfer).unwrap();
        update_files(dir,&mut manifest,&[TRANSFER_FILE]).unwrap();
    }
    write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();manifest
}

#[derive(Module,Debug)]
struct Tiny {encoder:Linear,denoiser:dre_relations::triplet_head::TripletDenoiser}
fn tiny(device:&Device)->Tiny {
    Tiny {encoder:LinearConfig::new(2,3).init(device),denoiser:dre_relations::triplet_head::TripletDenoiserConfig::new()
        .with_hidden(8).with_heads(1).with_head_dim(8).with_graph_hidden(16).with_circuit_states(2).with_slot_chunk(2).init(device)}
}
fn step_all_parameters(model:Tiny,optimizer:&mut ModuleOptimizer)->Tiny {
    struct Loss {terms:Vec<DeviceTensor<1>>,intrinsic:BTreeSet<u64>}
    impl ModuleVisitor for Loss {
        fn visit_float<const D:usize>(&mut self,parameter:&Param<DeviceTensor<D>>) {
            if !self.intrinsic.contains(&parameter.id.val()) {self.terms.push(parameter.val().square().sum());}
        }
    }
    let mut loss=Loss {terms:Vec::new(),intrinsic:BTreeSet::from([
        model.denoiser.joint_circuit.initial_log_weights.id.val(),
        model.denoiser.joint_circuit.transition_log_weights.id.val()])};
    model.visit(&mut loss);
    let gradients=GradientsParams::from_grads(DeviceTensor::cat(loss.terms,0).sum().backward(),&model);
    optimizer.step(0.001,model,gradients)
}

#[test]
fn genuine_tiny_module_snapshot_converts_strictly_loads_and_resumes_nonzero_adam() {
    let root=Root::new();let device=Device::ndarray().autodiff();let mut model=tiny(&device);
    let mut optimizer=production_optimizer(&crate::config::OptimizerConfig::new());
    for _ in 0..3 { model=step_all_parameters(model,&mut optimizer); }
    let current=root.0.join("current.bpk");model.save_into(&mut BurnpackStore::from_file(&current)).unwrap();
    let current_tensors=Reader::from_file_exact(&current).unwrap().into_tensors().unwrap();
    let old=inject_native_v9_tensors(&current_tensors);
    let old_adam=root.0.join("old-adam.bpk");
    // Real optimizer payloads and local clocks are used for all retained parameters.
    write_native_v9_optimizer(&old_adam,&old,&optimizer);
    let converted=migrate_model(&old,8,&current_tensors).unwrap();let target_adam=root.0.join("new-adam.bpk");
    migrate_optimizer(&old_adam,&target_adam,&old,&converted).unwrap();
    let target=root.0.join("new.bpk");write_pack(&target,converted.tensors,BTreeMap::new(),BTreeMap::new()).unwrap();
    let mut loaded=tiny(&device);let result=loaded.load_from(&mut BurnpackStore::from_file(&target)).unwrap();
    assert!(result.errors.is_empty()&&result.skipped.is_empty()&&result.unused.is_empty()&&result.missing.is_empty(),"{result}");
    let mut resumed=production_optimizer(&crate::config::OptimizerConfig::new()).load(&target_adam).unwrap();
    let expected=step_all_parameters(model,&mut optimizer);let actual=step_all_parameters(loaded,&mut resumed);
    assert_eq!(expected.encoder.weight.val().to_data(),actual.encoder.weight.val().to_data());
    assert_eq!(expected.denoiser.step_bias.val().to_data(),actual.denoiser.step_bias.val().to_data());
}

#[cfg(unix)]
#[test]
fn immutable_read_only_sources_convert_and_native_averages_keep_fresh_optimizer() {
    use std::os::unix::fs::PermissionsExt;
    struct Restore(Vec<(PathBuf,std::fs::Permissions)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            for (path,permissions) in &self.0 { std::fs::set_permissions(path,permissions.clone()).unwrap(); }
        }
    }
    let root=Root::new();let sources=[root.0.join("first-source"),root.0.join("last-source")];
    let natives=[root.0.join("first-native"),root.0.join("last-native")];
    let originals=[fixture(&sources[0],2,false),fixture(&sources[1],3,false)];
    let mut restore=Restore(Vec::new());
    for (source,target) in sources.iter().zip(&natives) {
        for entry in std::fs::read_dir(source).unwrap() {
            let path=entry.unwrap().path();restore.0.push((path.clone(),std::fs::metadata(&path).unwrap().permissions()));
            std::fs::set_permissions(path,std::fs::Permissions::from_mode(0o444)).unwrap();
        }
        restore.0.push((source.clone(),std::fs::metadata(source).unwrap().permissions()));
        std::fs::set_permissions(source,std::fs::Permissions::from_mode(0o555)).unwrap();
        migrate_soft_diffusion(source,target,SOURCE_COMMIT).unwrap();
    }
    for (source,original) in sources.iter().zip(&originals) {
        assert_eq!(closed_bundle(source).unwrap(),*original);
        assert!(std::fs::metadata(source).unwrap().permissions().readonly());
    }
    let snapshots:Vec<_>=natives.iter().map(|path|closed_bundle(path).unwrap()).collect();
    let output=root.0.join("mean");average_weights(&output,&natives).unwrap();
    let manifest=closed_bundle(&output).unwrap();assert_eq!(manifest.optimizer_steps,3);
    assert_eq!(manifest.ablation_switches["optimizer_treatment"],"fresh_optimizer_initialization");
    assert!(Reader::from_file_exact(output.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap().is_empty());
    assert_eq!(std::fs::read(output.join(RESUME_FILE)).unwrap(),std::fs::read(natives[1].join(RESUME_FILE)).unwrap());
    let weights=table(&output.join(WEIGHTS_FILE));
    let name="encoder.embedding.projection.weight";
    let left=table(&natives[0].join(WEIGHTS_FILE));let right=table(&natives[1].join(WEIGHTS_FILE));
    let expected=bridge::to_data(&left[name]).unwrap().iter::<f64>()
        .zip(bridge::to_data(&right[name]).unwrap().iter::<f64>()).map(|(a,b)|((a+b)/2.0) as f32).collect::<Vec<_>>();
    assert_eq!(bridge::to_data(&weights[name]).unwrap().iter::<f32>().collect::<Vec<_>>(),expected);
    for (source,original) in natives.iter().zip(snapshots) { assert_eq!(closed_bundle(source).unwrap(),original); }
    assert!(average_weights(&natives[0].join("illegal"),&natives).is_err());
    assert!(average_weights(&output,&natives).is_err());
}

#[test]
fn native_mixed_inventory_rejects_entire_neural_deletion_partial_state_and_pc_adam() {
    use super::super::checkpoint_bundle::{verified_bundle_manifest,verified_training_resume};
    use super::super::production_checkpoint::OPTIMIZER_INVENTORY_FILE;
    let root=Root::new();let source=root.0.join("source");let target=root.0.join("native");
    fixture(&source,3,false);
    let original=migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).unwrap();
    let original_bytes=std::fs::read(target.join(OPTIMIZER_FILE)).unwrap();
    let weights=table(&target.join(WEIGHTS_FILE));
    let neural=weights[BIAS].param_id.unwrap();
    let pc=weights[INTRINSIC_PATHS[0].1].param_id.unwrap();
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
    pc_paths.insert(pc.to_string(),INTRINSIC_PATHS[0].1.into());
    pc_scalars.insert(format!("{pc}.__rank"),Scalar::from(1usize));
    pc_scalars.insert(format!("{pc}.momentum.time"),Scalar::from(0usize));
    for field in ["momentum.moment_1","momentum.moment_2"] {
        pc_moments.push(bridge::from_data(TensorData::new(vec![0.0_f32;64],[64]),format!("{pc}.{field}"),Some(pc)));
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
fn truncated_native_model_inventory_is_rejected_before_publication() {
    let root=Root::new();let source=root.0.join("source");let target=root.0.join("target");
    let mut manifest=fixture(&source,3,false);
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let metadata=reader.metadata().clone();let scalars=reader.scalars().clone();
    let model=reader.into_tensors().unwrap().into_iter().filter(|tensor|
        tensor.name=="encoder.embedding.projection.weight"||tensor.name==BIAS||tensor.name==EMPTY_DEPTH
            ||tensor.name.starts_with("denoiser.soft_fields.")).collect::<Vec<_>>();
    let ids:BTreeSet<_>=model.iter().filter_map(|tensor|tensor.param_id).collect();
    write_pack(&source.join(WEIGHTS_FILE),model,metadata,scalars).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let paths=reader.metadata().iter().filter(|(id,_)|ids.contains(&id.parse::<u64>().unwrap()))
        .map(|(id,path)|(id.clone(),path.clone())).collect();
    let scalars=reader.scalars().iter().filter(|(name,_)|ids.contains(&name.split_once('.').unwrap().0.parse::<u64>().unwrap()))
        .map(|(name,value)|(name.clone(),*value)).collect();
    let moments=reader.into_tensors().unwrap().into_iter().filter(|tensor|ids.contains(&tensor.param_id.unwrap())).collect();
    write_pack(&source.join(OPTIMIZER_FILE),moments,paths,scalars).unwrap();
    update_files(&source,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    let error=migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).unwrap_err().to_string();
    assert!(error.contains("native model inventory"),"{error}");assert!(!target.exists());
}

#[test]
fn native_inventory_rejects_extra_tensors_wrong_shapes_and_wrong_dtypes() {
    let model=tiny(&Device::ndarray());
    let current=model.collect(None,None,false);
    let old=inject_native_v9_tensors(&current);
    let mut extra=old.clone();
    extra.push(bridge::from_data(TensorData::new(vec![1_i32],[1]),"unexpected_buffer".into(),None));
    assert!(migrate_model(&extra,8,&current).is_err());
    let mut wrong_shape=old.clone();
    wrong_shape.iter_mut().find(|tensor|tensor.name=="encoder.weight").unwrap().shape=vec![3,2].into();
    assert!(migrate_model(&wrong_shape,8,&current).is_err());
    let mut wrong_dtype=old;
    let parameter=wrong_dtype.iter_mut().find(|tensor|tensor.name=="encoder.weight").unwrap();
    *parameter=bridge::from_data(bridge::to_data(parameter).unwrap().convert_dtype(DType::BF16),parameter.name.clone(),parameter.param_id);
    assert!(migrate_model(&wrong_dtype,8,&current).is_err());
}

#[test]
#[ignore = "Requires an actual GPU, immutable historical native-v9 bundle and independently matched frozen manifest receipt"]
fn frozen_historical_native_v9_bundle_converts_and_strictly_loads() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let source=PathBuf::from(std::env::var_os("DRE_FROZEN_V9_BUNDLE").expect("explicit immutable historical bundle"));
    let expected=std::env::var("DRE_FROZEN_V9_MANIFEST_SHA256").expect("independently matched frozen receipt manifest hash");
    let before=checksum(&source.join(MANIFEST_FILE)).unwrap();assert_eq!(before,expected);
    let original=closed_bundle(&source).unwrap();
    let root=Root::new();let target=root.0.join("gaussian");
    migrate_soft_diffusion(&source,&target,SOURCE_COMMIT).unwrap();
    let native=super::super::checkpoint_bundle::load_bundle(&target,&device).unwrap();
    assert_eq!(native.config.model,crate::config::TRIPLET_MODEL);
    let resume=super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap();
    assert_eq!(resume.next_step,original.optimizer_steps);
    assert_eq!(resume.selection_score_identity.as_deref(),Some("gaussian_diffusion_native_validation_micro_f1_v2"));
    assert_eq!(resume.best_f1,None);assert_eq!(resume.latest_f1,None);
    let old=table(&source.join(WEIGHTS_FILE));let new=table(&target.join(WEIGHTS_FILE));
    for (name,parameter) in &old {
        if name==EMPTY_DEPTH||RETIRED.contains(&name.as_str()) {continue;}
        same_migrated_parameter(parameter,&new);
    }
    let loaded=native.model.collect(None,None,false);
    assert_eq!(loaded.len(),new.len());
    for parameter in &loaded {same_tensor(parameter,&new[&parameter.name]);}
    assert_eq!(closed_bundle(&source).unwrap(),original);
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),before);
    println!("FROZEN_NATIVE_V9 manifest_sha256={before} optimizer_steps={} strict_native_load=true readback_tensors={} device={device:?}",original.optimizer_steps,loaded.len());
}

#[test]
fn serialized_zero_clock_rejects_nonzero_adam_moments() {
    let root=Root::new();let device=Device::ndarray().autodiff();
    let mut optimizer=production_optimizer(&crate::config::OptimizerConfig::new());
    let model=step_all_parameters(tiny(&device),&mut optimizer);
    let current=model.collect(None,None,false);let old=inject_native_v9_tensors(&current);
    let source=root.0.join("old-adam.bpk");write_native_v9_optimizer(&source,&old,&optimizer);
    let reader=Reader::from_file_exact(&source).unwrap();
    let paths=reader.metadata().clone();let mut scalars=reader.scalars().clone();
    let moments=reader.into_tensors().unwrap();
    let id=old.iter().find(|parameter|parameter.name=="denoiser.graph_interaction").unwrap().param_id.unwrap();
    scalars.insert(format!("{id}.momentum.time"),Scalar::from(0usize));
    write_pack(&source,moments,paths,scalars).unwrap();
    let converted=migrate_model(&old,8,&current).unwrap();
    let target=root.0.join("new-adam.bpk");
    let error=migrate_optimizer(&source,&target,&old,&converted).unwrap_err().to_string();
    assert!(error.contains("zero-clock Adam state has nonzero moments"),"{error}");
    assert!(!target.exists());
}

#[test]
fn native_intrinsic_inventory_requires_normalized_log_rows() {
    let model=tiny(&Device::ndarray());
    let mut tensors=model.collect(None,None,false);
    super::super::checkpoint_bundle::validate_native_optimizer_inventory(
        &tensors,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap();
    let initial=tensors.iter_mut().find(|tensor|tensor.name==INTRINSIC_PATHS[0].1).unwrap();
    *initial=bridge::from_data(TensorData::new(vec![0.0_f32;2],[2]),initial.name.clone(),initial.param_id);
    let error=super::super::checkpoint_bundle::validate_native_optimizer_inventory(
        &tensors,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap_err().to_string();
    assert!(error.contains("not normalized"),"{error}");
}

#[test]
fn fresh_native_save_records_unused_neural_adam_without_fabricating_state() {
    let root=Root::new();
    let (tokenizer,loaded)=TokenizerFiles::read(&super::super::production_gradient::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(
        tokenizer.model_file_name(),loaded.model_sha256_hex(),loaded.vocab_size()),crate::config::OntologyConfig::synthetic());
    let model=config.init(&Device::ndarray().autodiff()).unwrap();
    let optimizer=production_optimizer(&config.train.optimizer);
    let mut state=migrate_resume(source_resume(0)).unwrap();
    state["consumed_tokens"]=json!(0);state["elapsed_seconds"]=json!(0.0);
    state["loader"]=Value::Null;state["tensor_transfer"]=Value::Null;
    let resume=serde_json::from_value(state).unwrap();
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
/// moments and a zero local clock, both identities are current with the readout's threshold and
/// trajectory count, every other weight, moment, clock and member is unchanged, the source is
/// unchanged, and a second conversion is refused.
#[test]
fn current_conversion_keeps_every_other_state_and_loads_strictly() {
    const SOURCE_OBJECTIVE_V6:&str="document_proper_clean_ce_k_completion_entropy_half_direct_own_v6";
    const SOURCE_SELECTION_V6:&str="gpu_final_canonical_event_empty_log_odds_total160_v6";
    let root=Root::new();
    let (tokenizer,loaded)=TokenizerFiles::read(&super::super::production_gradient::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(
        tokenizer.model_file_name(),loaded.model_sha256_hex(),loaded.vocab_size()),crate::config::OntologyConfig::synthetic());
    let device=Device::ndarray().autodiff();let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..3 {
        let gradients=GradientsParams::from_grads(model.denoiser.step_bias.val().square().sum().backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    let mut state=migrate_resume(source_resume(3)).unwrap();
    state["consumed_tokens"]=json!(0);state["elapsed_seconds"]=json!(0.0);
    state["loader"]=Value::Null;state["tensor_transfer"]=Value::Null;
    super::super::production_checkpoint::save_production_bundle(&root.0,"latest",&model,&config,&tokenizer,&optimizer,
        &crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1),
        &serde_json::from_value(state).unwrap()).unwrap();
    // The pre-change inventory: the same bundle without the projections, plus the four families
    // with trained Adam state, under the old objective identity.
    let source=root.0.join("latest");let mut manifest=closed_bundle(&source).unwrap();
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
    assert!(guidance.remove("inclusion_threshold").is_some()&&guidance.remove("readout_trajectories").is_some());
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
    assert_eq!((&report["candidate_selection"]["inclusion_threshold"],&report["candidate_selection"]["readout_trajectories"]),(&json!(0.5),&json!(4)));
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
    assert_eq!((native.config.guidance.inclusion_threshold,native.config.guidance.readout_trajectories),(0.5,4));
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
