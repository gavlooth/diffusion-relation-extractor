use super::*;
use burn::module::{Module, ParamId};
use burn::nn::{Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::store::ModuleSnapshot;
use burn::tensor::{Bytes, Device};
use super::super::checkpoint_bundle::TokenizerFiles;
use super::super::production_checkpoint::{OPTIMIZER_INVENTORY_FILE, RESUME_FILE};
use super::super::production_circuit_optimizer::{CIRCUIT_MOMENTUM_FILE, CircuitMomentum};

const INITIAL:&str="denoiser.chain_circuit.initial";
const STEP_BIAS:&str="denoiser.step_bias";

struct Root(PathBuf);
impl Root {
    fn new() -> Self {
        let path=std::env::temp_dir().join(format!("dre-faithful-conversion-{}",ParamId::new().val()));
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
fn floats(tensor:&Tensor)->Vec<f64> {bridge::to_data(tensor).unwrap().iter::<f64>().collect()}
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
    state["recorded_options"]["max_slots"]=json!(512);state["recorded_options"]["max_calls"]=json!(320);
    state
}
pub(crate) fn fixture_config()->(TokenizerFiles,RelationExtractorConfig) {
    let (tokenizer,loaded)=TokenizerFiles::read(&super::super::production_gradient::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new(
        tokenizer.model_file_name(),loaded.model_sha256_hex(),loaded.vocab_size()),crate::config::OntologyConfig::synthetic());
    (tokenizer,config)
}
/// A native bundle saved after `step` AdamW updates of the step bias: `dir/latest`.
pub(crate) fn native_bundle(dir:&Path,step:usize)->PathBuf {
    let (tokenizer,config)=fixture_config();
    let device=Device::ndarray().autodiff();let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..step {
        let gradients=GradientsParams::from_grads(model.denoiser.step_bias.val().square().sum().backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    super::super::production_checkpoint::save_production_bundle(dir,"latest",&model,&config,&tokenizer,&optimizer,
        &CircuitMomentum::zeros(config.denoiser.circuit_states,&device),&serde_json::from_value(native_resume(step)).unwrap()).unwrap();
    dir.join("latest")
}

/// Generic schema migration (`convert_bundle migrate`): copies matching weights, ParamIds, and
/// Adam moments/clocks byte-for-byte; re-initializes `--reset` and missing parameters with fresh
/// non-colliding ParamIds and omitted Adam state; drops obsolete source parameters and their Adam
/// state; clears unfinished `pending.*` circuit flows while keeping completed momentum; leaves the
/// source untouched; refuses a mismatched manifest pin; and validates strictly via `load_bundle`.
#[test]
fn convert_migrate_copies_matching_resets_drops_and_clears_pending_cpu() {
    let root=Root::new();
    let source=native_bundle(&root.0,2);
    let mut manifest=closed_bundle(&source).unwrap();
    // Mutate source bundle to simulate a prior schema:
    // (1) set non-default denoiser.soft_evidence (which we will --reset),
    // (2) append an obsolete extra tensor + Adam state (which migrate must drop),
    // (3) populate pending.* circuit flows (which --clear-pending must zero).
    let weights_path=source.join(WEIGHTS_FILE);
    let w_reader=Reader::from_file_exact(&weights_path).unwrap();
    let (w_meta,w_scalars)=(w_reader.metadata().clone(),w_reader.scalars().clone());
    let mut w_data=w_reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let mut soft_id=None;
    let max_id=w_data.iter().filter_map(|t|t.param_id).max().unwrap_or(0);
    let obsolete_id=max_id+100;
    for t in &mut w_data {
        if t.name=="denoiser.soft_evidence" {
            soft_id=t.param_id;
            *t=bridge::from_data(TensorData::new(vec![-2.6f32,-1.8f32],t.shape.to_vec()),t.name.clone(),t.param_id);
        }
    }
    let soft_id=soft_id.expect("soft_evidence param_id");
    w_data.push(tensor("denoiser.retired_obsolete_param",obsolete_id,vec![3],1.5));
    write_pack(&weights_path,w_data,w_meta,w_scalars).unwrap();

    let opt_path=source.join(OPTIMIZER_FILE);
    let opt_reader=Reader::from_file_exact(&opt_path).unwrap();
    let (mut opt_paths,mut opt_scalars)=(opt_reader.metadata().clone(),opt_reader.scalars().clone());
    let mut opt_moments=opt_reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    opt_paths.insert(obsolete_id.to_string(),"denoiser.retired_obsolete_param".into());
    opt_scalars.insert(format!("{obsolete_id}.__rank"),Scalar::from(1usize));
    opt_scalars.insert(format!("{obsolete_id}.momentum.time"),Scalar::from(2usize));
    opt_moments.push(tensor(&format!("{obsolete_id}.momentum.moment_1"),obsolete_id,vec![3],0.25));
    opt_moments.push(tensor(&format!("{obsolete_id}.momentum.moment_2"),obsolete_id,vec![3],0.5));
    write_pack(&opt_path,opt_moments,opt_paths,opt_scalars).unwrap();
    super::super::production_checkpoint::write_optimizer_inventory(&source).unwrap();

    let mom_path=source.join(CIRCUIT_MOMENTUM_FILE);
    let mom_reader=Reader::from_file_exact(&mom_path).unwrap();
    let (m_meta,m_scalars)=(mom_reader.metadata().clone(),mom_reader.scalars().clone());
    let mut m_data=mom_reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    for t in &mut m_data {
        *t=bridge::from_data(TensorData::new(vec![1f32;t.shape.iter().product()],t.shape.to_vec()),t.name.clone(),t.param_id);
    }
    write_pack(&mom_path,m_data,m_meta,m_scalars).unwrap();
    update_files(&source,&mut manifest,&[WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,CIRCUIT_MOMENTUM_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();

    let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let target=root.0.join("migrated");
    let options=MigrateOptions {
        reset:vec!["denoiser.soft_evidence".into()],
        clear_pending:true,
        ..Default::default()
    };
    // Wrong manifest pin writes nothing.
    assert!(convert_migrate(&source,&target,&"0".repeat(64),&options).is_err());
    assert!(!target.exists());
    // Unknown reset parameter fails cleanly.
    let bad=MigrateOptions {reset:vec!["denoiser.does_not_exist".into()],..Default::default()};
    assert!(convert_migrate(&source,&target,&pin,&bad).is_err());
    assert!(!target.exists());

    let report=convert_migrate(&source,&target,&pin,&options).unwrap();
    assert_eq!(report["reset_tensors"],json!(["denoiser.soft_evidence"]));
    assert_eq!(report["dropped_tensors"],json!(["denoiser.retired_obsolete_param"]));
    assert_eq!(report["pending_circuit_cleared"],json!(true));
    assert_eq!(closed_bundle(&source).unwrap(),manifest,"source bundle must stay untouched");

    let before_weights=table(&weights_path);
    let after_weights=table(&target.join(WEIGHTS_FILE));
    assert!(!after_weights.contains_key("denoiser.retired_obsolete_param"));
    for (name,t) in &after_weights {
        if name=="denoiser.soft_evidence" {
            assert_eq!(floats(t),vec![f64::from(1.0f64.exp_m1().ln() as f32);2],"reset tensor re-initialized fresh (unit soft-evidence strength)");
            assert_ne!(t.param_id,Some(soft_id),"reset tensor receives a fresh ParamId");
        } else {
            same_tensor(&before_weights[name],t);
        }
    }
    let after_opt=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
    assert!(!after_opt.metadata().contains_key(&soft_id.to_string()));
    assert!(!after_opt.metadata().contains_key(&obsolete_id.to_string()));
    for (name,t) in table(&opt_path) {
        if t.param_id==Some(soft_id) || t.param_id==Some(obsolete_id) {
            assert!(!table(&target.join(OPTIMIZER_FILE)).contains_key(&name));
        } else {
            same_tensor(&t,&table(&target.join(OPTIMIZER_FILE))[&name]);
        }
    }
    let after_mom=table(&target.join(CIRCUIT_MOMENTUM_FILE));
    for (name,t) in table(&mom_path) {
        if name.starts_with("pending.") { assert!(floats(&after_mom[&name]).iter().all(|&x| x==0.0)); }
        else { same_tensor(&t,&after_mom[&name]); }
    }
    assert_eq!(checksum(&source.join(RESUME_FILE)).unwrap(),checksum(&target.join(RESUME_FILE)).unwrap());
    let loaded=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert!(loaded.validated_resume.is_some());
}

#[derive(Module,Debug)]
struct Tiny {encoder:Linear,denoiser:dre_relations::triplet_head::TripletDenoiser}
fn tiny(device:&Device)->Tiny {
    Tiny {encoder:LinearConfig::new(2,3).init(device),denoiser:dre_relations::triplet_head::TripletDenoiserConfig::new()
        .with_hidden(8).with_heads(1).with_head_dim(8).with_graph_hidden(16).with_circuit_states(2).with_gate_groups(1)
        .with_slot_chunk(2).init(device)}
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
    let root=Root::new();let target=native_bundle(&root.0,3);
    let original=closed_bundle(&target).unwrap();
    let original_bytes=std::fs::read(target.join(OPTIMIZER_FILE)).unwrap();
    let weights=table(&target.join(WEIGHTS_FILE));
    let neural=weights[STEP_BIAS].param_id.unwrap();
    let pc=weights[INITIAL].param_id.unwrap();
    let pc_shape=weights[INITIAL].shape.to_vec();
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
    pc_paths.insert(pc.to_string(),INITIAL.into());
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
    for (name,shape) in [("denoiser.chain_circuit.stop",vec![2]),("denoiser.chain_circuit.stop_initial",vec![1]),
        ("denoiser.gate_head.stop.weight",vec![8,1])] {
        let mut stopped=tensors.clone();
        stopped.push(tensor(name,ParamId::new().val(),shape,0.0));
        let error=super::super::checkpoint_bundle::validate_native_optimizer_inventory(
            &stopped,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap_err().to_string();
        assert!(error.contains("retired stop"),"{error}");
        assert!(!super::super::checkpoint_bundle::is_intrinsic_parameter(name));
    }
    let initial=tensors.iter_mut().find(|tensor|tensor.name==INITIAL).unwrap();
    *initial=bridge::from_data(TensorData::new(vec![0.0_f32;2],[2]),initial.name.clone(),initial.param_id);
    let error=super::super::checkpoint_bundle::validate_native_optimizer_inventory(
        &tensors,&[],&BTreeMap::new(),&BTreeMap::new()).unwrap_err().to_string();
    assert!(error.contains("not normalized"),"{error}");
}

#[test]
fn fresh_native_save_records_unused_neural_adam_without_fabricating_state() {
    let root=Root::new();
    let (tokenizer,config)=fixture_config();
    let device=Device::ndarray().autodiff();
    let model=config.init(&device).unwrap();
    let optimizer=production_optimizer(&config.train.optimizer);
    let resume=serde_json::from_value(native_resume(0)).unwrap();
    super::super::production_checkpoint::save_production_bundle(&root.0,"latest",&model,&config,&tokenizer,&optimizer,
        &CircuitMomentum::zeros(config.denoiser.circuit_states,&device),&resume).unwrap();
    let target=root.0.join("latest");
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(super::super::checkpoint_bundle::verified_training_resume(&target,&native.manifest).unwrap().next_step,0);
    let reader=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
    assert!(reader.metadata().is_empty());assert!(reader.scalars().is_empty());
    assert!(reader.into_tensors().unwrap().is_empty());
    let receipt=read_json(&target.join(OPTIMIZER_INVENTORY_FILE)).unwrap();
    assert!(receipt["parameters"].as_array().unwrap().iter().all(|parameter|
        parameter["optimizer"]=="unused_neural_no_adam"||parameter["optimizer"]=="intrinsic_eq9_no_state"));
    let intrinsic=receipt["parameters"].as_array().unwrap().iter()
        .filter(|parameter|parameter["optimizer"]=="intrinsic_eq9_no_state")
        .map(|parameter|parameter["path"].as_str().unwrap()).collect::<BTreeSet<_>>();
    assert_eq!(intrinsic,BTreeSet::from(["denoiser.chain_circuit.initial","denoiser.chain_circuit.transition"]));
    let mut missing=native.manifest.clone();missing.files.retain(|entry|entry.file!=CIRCUIT_MOMENTUM_FILE);
    let error=super::super::checkpoint_bundle::verified_training_resume(&target,&missing).unwrap_err().to_string();
    assert!(error.contains("checksummed circuit momentum"),"{error}");
    let reader=Reader::from_file_exact(target.join(CIRCUIT_MOMENTUM_FILE)).unwrap();
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut momentum=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    momentum.push(tensor("positive.stop",ParamId::new().val(),vec![config.denoiser.circuit_states],0.0));
    write_pack(&target.join(CIRCUIT_MOMENTUM_FILE),momentum,metadata,scalars).unwrap();
    let mut legacy=native.manifest.clone();update_files(&target,&mut legacy,&[CIRCUIT_MOMENTUM_FILE]).unwrap();
    write_json(&target.join(MANIFEST_FILE),&legacy).unwrap();
    let error=super::super::checkpoint_bundle::verified_training_resume(&target,&legacy).unwrap_err().to_string();
    assert!(error.contains("circuit momentum register inventory"),"{error}");
}
