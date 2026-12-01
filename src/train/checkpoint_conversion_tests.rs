use super::*;
use burn::module::Module;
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

/// The D9 report policy a bundle carried while cost matching was training's placement.
const EARLIER_REPORT_POLICY:&str="slot_born_first_settled_terminal_readouts_fixed_and_rematched_gold_log_p_v1";
const H120_REPORT_POLICY:&str="slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2";
/// Rewrite a fresh bundle's objective/reverse identity as an earlier one: placement by cost
/// matching, held-competition reverse rule, and cost-matched report under `weighting`.
fn earlier_objective(config:&mut Value, manifest:&mut BundleManifest, weighting:&str) {
    config["train"]["joint_weighting_policy"]=json!(weighting);
    config["reverse_policy"]=json!(HELD_COMPETITION_REVERSE_POLICY);
    config["completion_policy"]=json!(MATCHED_PLACEMENT_POLICY);
    config["report_policy"]=json!(EARLIER_REPORT_POLICY);
    manifest.ablation_switches.insert("joint_weighting_policy".into(),json!(weighting).to_string());
    manifest.ablation_switches.insert("reverse_policy".into(),HELD_COMPETITION_REVERSE_POLICY.into());
    manifest.ablation_switches.insert("completion_policy".into(),MATCHED_PLACEMENT_POLICY.into());
    manifest.ablation_switches.insert("report_policy".into(),EARLIER_REPORT_POLICY.into());
}

/// H123 (from pre-H120 cost matching and H120 random-lifetime bundles): a v18 bundle under either
/// superseded policy is refused by `load_bundle` with the conversion named. Converted, it loads
/// and resumes under the current identities: denoiser.soft_evidence is reset to [0, 0] with its
/// Adam moments and clock zeroed, every other model tensor, Adam moment/clock, and resume file is
/// byte-identical, completed circuit momentum is kept, and only the unfinished circuit accumulation
/// is cleared. The source is unchanged and a wrong pin writes nothing.
#[test]
fn placement_by_cost_matching_converts_with_weights_and_optimizer_unchanged_cpu() {
    let cases = [
        (objective::WHOLE_ROW_POLICY, MATCHED_PLACEMENT_POLICY, EARLIER_REPORT_POLICY),
        (crate::config::JOINT_WEIGHTING_POLICY, MATCHED_PLACEMENT_POLICY, EARLIER_REPORT_POLICY),
        (crate::config::JOINT_WEIGHTING_POLICY, H120_PLACEMENT_POLICY, H120_REPORT_POLICY),
    ];
    for (weighting, completion, report_policy) in cases {
        let root=Root::new();
        let source=native_bundle(&root.0,2);
        let mut manifest=closed_bundle(&source).unwrap();
        let mut config=read_json(&source.join(CONFIG_FILE)).unwrap();
        config["train"]["joint_weighting_policy"]=json!(weighting);
        config["reverse_policy"]=json!(HELD_COMPETITION_REVERSE_POLICY);
        config["completion_policy"]=json!(completion);
        config["report_policy"]=json!(report_policy);
        manifest.ablation_switches.insert("joint_weighting_policy".into(),json!(weighting).to_string());
        manifest.ablation_switches.insert("reverse_policy".into(),HELD_COMPETITION_REVERSE_POLICY.into());
        manifest.ablation_switches.insert("completion_policy".into(),completion.into());
        manifest.ablation_switches.insert("report_policy".into(),report_policy.into());
        write_json(&source.join(CONFIG_FILE),&config).unwrap();
        // Set negative soft_evidence in source model.bpk to verify conversion resets it to [0.0, 0.0].
        let weights_path=source.join(WEIGHTS_FILE);
        let w_reader=Reader::from_file_exact(&weights_path).unwrap();
        let (w_meta,w_scalars)=(w_reader.metadata().clone(),w_reader.scalars().clone());
        let mut w_data=w_reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
        let mut soft_id=None;
        for t in &mut w_data {
            if t.name=="denoiser.soft_evidence" {
                soft_id=t.param_id;
                *t=bridge::from_data(TensorData::new(vec![-2.6f32,-1.8f32],t.shape.to_vec()),t.name.clone(),t.param_id);
            }
        }
        let soft_id=soft_id.expect("soft_evidence param_id");
        write_pack(&weights_path,w_data,w_meta,w_scalars).unwrap();
        let file=source.join(CIRCUIT_MOMENTUM_FILE);
        let reader=Reader::from_file_exact(&file).unwrap();
        let (meta,scalars)=(reader.metadata().clone(),reader.scalars().clone());
        let mut data=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
        for t in &mut data {
            *t=bridge::from_data(TensorData::new(vec![1f32;t.shape.iter().product()],t.shape.to_vec()),t.name.clone(),t.param_id);
        }
        write_pack(&file,data,meta,scalars).unwrap();
        update_files(&source,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,CIRCUIT_MOMENTUM_FILE]).unwrap();
        write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
        let refused=super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).err()
            .expect("a bundle saved under superseded policy does not load").to_string();
        assert!(refused.contains("convert_bundle objective"),"{refused}");
        let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
        let target=root.0.join("new-policy");
        assert!(convert_objective(&source,&target,&"0".repeat(64)).is_err());
        assert!(!target.exists());
        let report=convert_objective(&source,&target,&pin).unwrap();
        assert_eq!(report["source"],json!({"joint_weighting_policy":weighting,"reverse_policy":HELD_COMPETITION_REVERSE_POLICY,
            "completion_policy":completion,"report_policy":report_policy}));
        assert_eq!(report["target"],json!({"joint_weighting_policy":crate::config::JOINT_WEIGHTING_POLICY,
            "reverse_policy":crate::config::REVERSE_POLICY,"completion_policy":crate::config::COMPLETION_POLICY,
            "report_policy":crate::config::REPORT_POLICY}));
        assert_eq!(closed_bundle(&source).unwrap(),manifest);
        let after=table(&target.join(CIRCUIT_MOMENTUM_FILE));
        for (name,t) in table(&file) {
            if name.starts_with("pending.") { assert!(floats(&after[&name]).iter().all(|&x| x==0.0)); }
            else { same_tensor(&t,&after[&name]); }
        }
        let after_weights=table(&target.join(WEIGHTS_FILE));
        for (name,t) in table(&weights_path) {
            if name=="denoiser.soft_evidence" {
                assert_eq!(floats(&after_weights[&name]),vec![0.0f64,0.0f64],"soft_evidence reset to [0, 0]");
                assert_eq!(after_weights[&name].param_id,Some(soft_id));
            } else {
                same_tensor(&t,&after_weights[&name]);
            }
        }
        let after_opt=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
        if let Some(&clock)=after_opt.scalars().get(&format!("{soft_id}.momentum.time")) {
            assert_eq!(usize::try_from(clock).unwrap(),0,"soft_evidence Adam clock zeroed");
        }
        for (name,t) in table(&source.join(OPTIMIZER_FILE)) {
            let after_t=&table(&target.join(OPTIMIZER_FILE))[&name];
            if t.param_id==Some(soft_id) { assert!(floats(after_t).iter().all(|&x| x==0.0),"soft_evidence moment zeroed"); }
            else { same_tensor(&t,after_t); }
        }
        assert_eq!(checksum(&source.join(RESUME_FILE)).unwrap(),checksum(&target.join(RESUME_FILE)).unwrap(),"resume is copied unchanged");
        let converted=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
        assert!(converted.validated_resume.is_some(),"training resumes from the converted bundle");
        assert_eq!((converted.config.reverse_policy.as_str(),converted.config.completion_policy.as_str(),converted.config.report_policy.as_str()),
            (crate::config::REVERSE_POLICY,crate::config::COMPLETION_POLICY,crate::config::REPORT_POLICY));
        let switches=closed_bundle(&target).unwrap().ablation_switches;
        assert_eq!((switches["reverse_policy"].as_str(),switches["completion_policy"].as_str(),switches["report_policy"].as_str()),
            (crate::config::REVERSE_POLICY,crate::config::COMPLETION_POLICY,crate::config::REPORT_POLICY));
        // A converted bundle is not a source again.
        assert!(convert_objective(&target,&root.0.join("again"),&checksum(&target.join(MANIFEST_FILE)).unwrap()).is_err());
    }
    // Killed H123 and H124 reverse policies are explicitly refused by load_bundle and convert_objective.
    let root=Root::new();
    for (tag,policy) in [("killed-h123",KILLED_H123_REVERSE_POLICY),("killed-h124",KILLED_H124_REVERSE_POLICY)] {
        let killed=native_bundle(&root.0.join(tag),5);
        let mut mf=closed_bundle(&killed).unwrap();
        let mut cfg=read_json(&killed.join(CONFIG_FILE)).unwrap();
        cfg["reverse_policy"]=json!(policy);
        write_json(&killed.join(CONFIG_FILE),&cfg).unwrap();
        mf.ablation_switches.insert("reverse_policy".into(),policy.into());
        update_files(&killed,&mut mf,&[CONFIG_FILE]).unwrap();
        write_json(&killed.join(MANIFEST_FILE),&mf).unwrap();
        let load_err=super::super::checkpoint_bundle::load_bundle(&killed,&Device::ndarray()).unwrap_err().to_string();
        assert!(load_err.contains("killed H123/H124"),"unexpected load error for {tag}: {load_err}");
        assert!(convert_objective(&killed,&root.0.join(format!("{tag}-out")),&checksum(&killed.join(MANIFEST_FILE)).unwrap()).is_err());
    }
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


fn convert_fixture(source:&Path,target:&Path,seed:u64)->Result<Value,BundleError> {
    let options=super::super::production_loop::ProductionOptions{max_slots:Some(512),max_calls:Some(320),..Default::default()};
    convert_to_faithful(source,target,&options,seed,&checksum(&source.join(MANIFEST_FILE))?)
}
/// Identities and config keys of the stored form (soft-mask-b, model v13).
const STORED_IDENTITIES:[(&str,&str);6]=[("state_policy","canonical_raw_boundary_none_inactive_revealed_or_s1_soft_mask_full_support_v2"),
    ("forward_policy","independent_field_masking_linear_k12_v2"),("reverse_policy","joint_circuit_draw_bernoulli_reveal_leave_one_out_remask_v2"),
    ("completion_policy","frozen_hidden_alias_completion_labelled_slots_v2"),("report_policy","actual_calls_fixed_document_targets_first_last_two_pass_v2"),
    ("candidate_selection_policy","inclusion_probability_trajectory_mean_union_candidates_expected_f1_top_k_total160_v8")];
const STORED_TRAIN_KEYS:[&str;4]=["evidence_loss_weight","span_coverage_loss_weight","alias_loss_weight","duplicate_loss_weight"];
const STORED_DOCUMENT_ROOTS:usize=16;

/// log-probabilities of `count` values from a fixed pattern, normalised.
fn log_row(count:usize,seed:usize)->Vec<f32> {
    let raw=(0..count).map(|i|((i*7+seed*3)%11) as f64*0.3).collect::<Vec<_>>();
    let total=raw.iter().map(|value|value.exp()).sum::<f64>().ln();
    raw.into_iter().map(|value|(value-total) as f32).collect()
}

/// The stored form built from a current bundle: the chain's tensors and gate head replaced by the
/// stored circuit (S/16 states, per-state initial gate, 2-wide gate grid, document roots), the
/// evidence head, its inputs and the duplicate detector, each with trained Adam state (the stored
/// ρ and W without, as Eq.(9) parameters); a trained κ; stored identities, config keys and states;
/// best and latest F1; and a count network member. Returns the bundle.
fn stored_soft_mask(root:&Path)->PathBuf {
    let (_,config)=fixture_config();let h=config.denoiser.hidden;
    let stored_states=config.denoiser.circuit_states/16;
    let grid=(stored_states/STORED_GATE_GROUP_WIDTH).pow(2);
    let source=native_bundle(root,3);
    let mut manifest=closed_bundle(&source).unwrap();
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut weights=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let current=|name:&str|name.starts_with("denoiser.chain_circuit.")||name.starts_with("denoiser.gate_head.")
        ||name.starts_with("denoiser.count_")||name=="denoiser.soft_evidence";
    let gone:BTreeSet<_>=weights.iter().filter(|tensor|current(&tensor.name)).filter_map(|tensor|tensor.param_id).collect();
    weights.retain(|tensor|!current(&tensor.name));
    let mut used:BTreeSet<_>=weights.iter().filter_map(|tensor|tensor.param_id).chain(gone.iter().copied()).collect();
    let mut id=||loop {let id=ParamId::new().val();if used.insert(id) {break id;}};
    let initial=log_row(stored_states,1);
    let transition=(0..stored_states).flat_map(|row|log_row(stored_states,row+2)).collect::<Vec<_>>();
    let intrinsic=[("denoiser.joint_circuit.initial_log_weights",TensorData::new(initial,[stored_states])),
        ("denoiser.joint_circuit.transition_log_weights",TensorData::new(transition,[stored_states,stored_states]))];
    for (name,data) in intrinsic {weights.push(bridge::from_data(data,name.into(),Some(id())));}
    let mut neural=vec![("denoiser.joint_circuit.relation_projection.weight",vec![h,stored_states]),
        ("denoiser.joint_circuit.gates.0.weight",vec![h,stored_states]),("denoiser.joint_circuit.gates.0.bias",vec![stored_states]),
        ("denoiser.joint_circuit.gates.1.weight",vec![h,grid]),("denoiser.joint_circuit.gates.1.bias",vec![grid]),
        ("denoiser.root_input.weight",vec![2*h+STORED_DOCUMENT_ROOTS,h]),("denoiser.root_input.bias",vec![h]),
        ("denoiser.root_output.weight",vec![h,stored_states]),("denoiser.root_output.bias",vec![stored_states]),
        ("denoiser.root_prior.weight",vec![h,STORED_DOCUMENT_ROOTS]),("denoiser.root_prior.bias",vec![STORED_DOCUMENT_ROOTS]),
        // Dropped families need only their names; small shapes keep the fixture light.
        ("denoiser.evidence_source.weight",vec![h,4]),("denoiser.span_input.weight",vec![8,h]),
        ("denoiser.tuple_input.weight",vec![8,8]),("denoiser.tuple_hidden.weight",vec![8,8]),
        ("denoiser.pair_context_input.weight",vec![8,8]),("duplicate_fact_detector.output.weight",vec![128,1]),
        ("denoiser.soft_evidence",vec![2])];
    neural.extend((0..4).map(|k|(["denoiser.joint_circuit.endpoints.0.weight","denoiser.joint_circuit.endpoints.1.weight",
        "denoiser.joint_circuit.endpoints.2.weight","denoiser.joint_circuit.endpoints.3.weight"][k],vec![h,stored_states])));
    let ids=neural.iter().map(|_|id()).collect::<Vec<_>>();
    for (((name,shape),&id),offset) in neural.iter().zip(&ids).zip(0..) {weights.push(tensor(name,id,shape.clone(),offset as f32*0.01-0.1));}
    write_pack(&source.join(WEIGHTS_FILE),weights,metadata,scalars).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let (mut paths,mut moment_scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut moments=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    moments.retain(|moment|!moment.param_id.is_some_and(|id|gone.contains(&id)));
    paths.retain(|path,_|!path.parse::<u64>().is_ok_and(|id|gone.contains(&id)));
    moment_scalars.retain(|name,_|!name.split_once('.').is_some_and(|(prefix,_)|prefix.parse::<u64>().is_ok_and(|id|gone.contains(&id))));
    for ((name,shape),&id) in neural.iter().zip(&ids) {
        paths.insert(id.to_string(),(*name).into());
        moment_scalars.insert(format!("{id}.__rank"),Scalar::from(shape.len()));moment_scalars.insert(format!("{id}.momentum.time"),Scalar::from(3usize));
        for (field,offset) in [("momentum.moment_1",0.25),("momentum.moment_2",0.5),("momentum.max_moment_2",0.5)] {
            if field=="momentum.max_moment_2"&&!maximum {continue;}
            moments.push(tensor(&format!("{id}.{field}"),id,shape.clone(),offset));
        }
    }
    write_pack(&source.join(OPTIMIZER_FILE),moments,paths,moment_scalars).unwrap();
    // The stored form's receipt: its own pack, not validated as the current native inventory.
    let stored_weights=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let stored_optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    write_json(&source.join(OPTIMIZER_INVENTORY_FILE),&super::super::production_checkpoint::optimizer_inventory_receipt(&stored_weights,
        stored_optimizer.metadata(),stored_optimizer.scalars(),&checksum(&source.join(OPTIMIZER_FILE)).unwrap()).unwrap()).unwrap();
    let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
    value["model"]=json!(STORED_MODEL);manifest.ablation_switches.insert("model".into(),STORED_MODEL.into());
    for (key,identity) in STORED_IDENTITIES {value[key]=json!(identity);manifest.ablation_switches.insert(key.into(),identity.into());}
    for key in STORED_TRAIN_KEYS {value["train"][key]=json!(0.1);}
    value["denoiser"]["circuit_states"]=json!(stored_states);
    for key in ["gate_groups","mean_facts"] {value["denoiser"].as_object_mut().unwrap().remove(key);}
    value["train"].as_object_mut().unwrap().remove("phase");
    value["train"]["optimizer"].as_object_mut().unwrap().remove("schedule_start");
    for key in ["decoding_temperature","block_steps","dependence_threshold"] {value["guidance"].as_object_mut().unwrap().remove(key);}
    write_json(&source.join(CONFIG_FILE),&value).unwrap();
    for key in ["output_total_draws","document_states","matching_proposal_draws"] {manifest.ablation_switches.insert(key.into(),"stored".into());}
    let mut resume=read_json(&source.join(RESUME_FILE)).unwrap();
    (resume["best_f1"],resume["latest_f1"])=(json!(0.3),json!(0.2));
    resume["consumed_tokens"]=json!(123456789u64);
    write_json(&source.join(RESUME_FILE),&resume).unwrap();
    std::fs::remove_file(source.join(CIRCUIT_MOMENTUM_FILE)).unwrap();manifest.files.retain(|file|file.file!=CIRCUIT_MOMENTUM_FILE);
    write_json(&source.join(STORED_COUNT_NETWORK_FILE),&json!({"format":"dre-count-network-3","roots":STORED_DOCUMENT_ROOTS})).unwrap();
    update_files(&source,&mut manifest,&[CONFIG_FILE,RESUME_FILE,STORED_COUNT_NETWORK_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err(),"the stored form does not load into the current model");
    source
}

/// T18: the stored form converts to a bundle that loads strictly; retained tensors and their Adam
/// state byte for byte; the moved grid with its ID and Adam state; the copied ρ and W equal the
/// state copy of the stored ones, the projections the stored columns plus Normal(0, COPY_NOISE_STD);
/// fresh parameters and the zero-output H070 count residual with zero Adam state;
/// state; removed parameters and members listed in the report and gone; identities current; best
/// and latest F1 cleared, every other resume value kept; the schedule restarts at the stored step;
/// the source unchanged (hash); a converted bundle is not a stored form.
#[test]
fn stored_soft_mask_bundle_converts_by_state_copying_and_loads_strictly() {
    let root=Root::new();
    let source=stored_soft_mask(&root.0);
    let original=closed_bundle(&source).unwrap();
    let source_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let target=root.0.join("converted");
    let report=convert_fixture(&source,&target,20261121).unwrap();
    assert_eq!(report["seed"],json!(20261121));
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_hash,"the source is unchanged");
    assert_eq!(closed_bundle(&source).unwrap(),original);
    let native=super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).unwrap();
    assert_eq!(native.config.model,crate::config::TRIPLET_MODEL);
    assert_eq!(native.config.reverse_policy,crate::config::REVERSE_POLICY);
    assert_eq!(native.config.train.optimizer.schedule_start,3);
    assert_eq!((native.config.guidance.decoding_temperature,native.config.guidance.dependence_threshold),(0.1,0.05));
    assert_eq!(report["config"]["added_keys"]["guidance.dependence_threshold"],json!(0.05));
    assert!(["output_total_draws","document_states","matching_proposal_draws"].iter().all(|key|!native.manifest.ablation_switches.contains_key(*key)));
    let config=read_json(&target.join(CONFIG_FILE)).unwrap();
    assert!(STORED_TRAIN_KEYS.iter().all(|key|!config["train"].as_object().unwrap().contains_key(*key)));
    assert_eq!(report["config"]["removed_keys"]["train.duplicate_loss_weight"],json!(0.1));
    assert!(target.join(CIRCUIT_MOMENTUM_FILE).is_file()&&!target.join(STORED_COUNT_NETWORK_FILE).exists());
    assert!(CircuitMomentum::load(&target,native.config.denoiser.circuit_states,&Device::ndarray()).is_ok());
    // Resume: scores cleared, everything else kept.
    let (mut old_resume,mut new_resume)=(read_json(&source.join(RESUME_FILE)).unwrap(),read_json(&target.join(RESUME_FILE)).unwrap());
    assert_eq!((&new_resume["best_f1"],&new_resume["latest_f1"]),(&Value::Null,&Value::Null));
    assert_eq!(report["selection_reset"]["previous_best_f1"],json!(0.3));
    for key in ["best_f1","latest_f1","selection_score_identity"] {old_resume[key]=Value::Null;new_resume[key]=Value::Null;}
    assert_eq!(old_resume,new_resume,"cursor, consumed tokens and step are kept");
    // Weights.
    let (old,new)=(table(&source.join(WEIGHTS_FILE)),table(&target.join(WEIGHTS_FILE)));
    let old_ids:BTreeSet<_>=old.values().filter_map(|tensor|tensor.param_id).collect();
    let stored_states=old["denoiser.joint_circuit.initial_log_weights"].shape[0];
    let states=new[INITIAL].shape[0];let copies=states/stored_states;
    assert_eq!(copies,16);
    let close=|a:&[f64],b:&[f64]|a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|(x-y).abs()<1e-6);
    assert!(close(&floats(&new[INITIAL]),&super::state_copy::split_initial(&floats(&old["denoiser.joint_circuit.initial_log_weights"]),copies)));
    assert!(close(&floats(&new["denoiser.chain_circuit.transition"]),
        &super::state_copy::split_transition(&floats(&old["denoiser.joint_circuit.transition_log_weights"]),stored_states,copies)));
    let scale=super::state_copy::COPY_NOISE_STD;
    let stored_projection=floats(&old["denoiser.joint_circuit.relation_projection.weight"]);
    let copied=floats(&new["denoiser.chain_circuit.relation_projection.weight"]);
    let noise=super::state_copy::split_projection(&stored_projection,stored_states,copies,&vec![0.0;copied.len()]).iter().zip(&copied)
        .map(|(column,value)|value-column).collect::<Vec<_>>();
    assert!(noise.iter().all(|value|value.abs()<8.0*scale),"copies differ from the stored column by the copy noise");
    let spread=(noise.iter().map(|value|value*value).sum::<f64>()/noise.len() as f64).sqrt();
    assert!((spread/scale-1.0).abs()<0.2,"copy noise std {spread} against {scale}");
    assert!(!new.contains_key("denoiser.chain_circuit.stop")&&!new.contains_key("denoiser.chain_circuit.stop_initial"));
    // ω_s = σ(raw) starts at S1's 10⁻⁶ in both families (App. B.2).
    for (name,family) in [("denoiser.soft_mask_relation.0",0),("denoiser.soft_mask_endpoint.0",1)] {
        let scale=dre_relations::triplet_head::SOFT_MASK_INITIAL[family][0];
        assert!(floats(&new[name]).iter().all(|raw|(1.0/(1.0+(-raw).exp())/scale-1.0).abs()<1e-4),"{name}");
    }
    for (from,to) in MOVED_PARAMETERS {same_tensor(&Tensor::new(to.into(),old[from].dtype,old[from].shape.to_vec(),old[from].param_id,
        Bytes::from_bytes_vec(old[from].to_bytes().unwrap().to_vec())),&new[to]);}
    let mut changed=BTreeSet::new();
    for (_,to,_) in SPLIT_PARAMETERS {changed.insert(to);assert!(!old_ids.contains(&new[to].param_id.unwrap()));}
    for name in FRESH_PARAMETERS {changed.insert(name);assert!(!old_ids.contains(&new[name].param_id.unwrap()));}
    for name in ["denoiser.count_document.weight","denoiser.count_document.bias","denoiser.count_slot.weight","denoiser.count_slot.bias",
        "denoiser.count_first.weight","denoiser.count_first.bias","denoiser.count_second.weight",
        "denoiser.count_second.bias","denoiser.count_output.weight","denoiser.count_output.bias","denoiser.count_gates"] {changed.insert(name);}
    for (_,to) in MOVED_PARAMETERS {changed.insert(to);}
    for (name,tensor) in &new {if !changed.contains(name.as_str()) {same_tensor(&old[name],tensor);}}
    // Report: removed and initialised lists.
    let removed=report["removed_parameters"].as_array().unwrap().iter().map(|parameter|parameter["name"].as_str().unwrap().to_owned()).collect::<BTreeSet<_>>();
    for name in old.keys() {
        let dropped=DROPPED_FAMILIES.iter().any(|prefix|name.starts_with(prefix))||FRESH_PARAMETERS.contains(&name.as_str());
        assert_eq!(removed.contains(name),dropped,"{name}");
        // The stored κ and ω_s go and return at their initialisation under a new ID (decision 3).
        if dropped {assert!(!new.contains_key(name)||FRESH_PARAMETERS.contains(&name.as_str())&&!old_ids.contains(&new[name].param_id.unwrap()));}
    }
    assert_eq!(report["initialized_parameters"].as_array().unwrap().len(),
        FRESH_PARAMETERS.len()+new.keys().filter(|name|name.starts_with("denoiser.count_")).count());
    assert_eq!(report["removed_members"],json!([STORED_COUNT_NETWORK_FILE]));
    // Adam: retained moments byte for byte, moved ones under their ID, new ones at zero.
    let (old_state,new_state)=(Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap(),Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap());
    let kept:BTreeSet<_>=new.values().filter_map(|tensor|tensor.param_id).filter(|id|old_ids.contains(id)).collect();
    let (old_adam,new_adam)=(table(&source.join(OPTIMIZER_FILE)),table(&target.join(OPTIMIZER_FILE)));
    for (name,moment) in &old_adam {
        if kept.contains(&moment.param_id.unwrap()) {same_tensor(moment,&new_adam[name]);} else {assert!(!new_adam.contains_key(name));}
    }
    for (name,value) in old_state.scalars() {
        let id=name.split_once('.').and_then(|(prefix,_)|prefix.parse::<u64>().ok()).unwrap();
        if kept.contains(&id) {assert_eq!(new_state.scalars()[name],*value);}
    }
    for (_,moment) in new_adam.iter().filter(|(_,moment)|!kept.contains(&moment.param_id.unwrap())) {
        assert!(floats(moment).iter().all(|value|*value==0.0));
    }
    assert_count_network_reset(&target);
    for file in &original.files {
        if ![CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,STORED_COUNT_NETWORK_FILE].contains(&file.file.as_str()) {
            assert_eq!(checksum(&target.join(&file.file)).unwrap(),file.sha256,"{} copied unchanged",file.file);
        }
    }
    assert!(convert_fixture(&target,&root.0.join("again"),20261121).is_err(),"a converted bundle is not a stored form");
}

/// The same source and seed give the same bundle byte for byte. The CPU backend's random stream is
/// one per process, so run this test on its own (by name) for the comparison to hold.
#[test]
fn the_same_seed_converts_to_the_same_bytes() {
    let root=Root::new();
    let source=stored_soft_mask(&root.0);
    let (first,second)=(root.0.join("first"),root.0.join("second"));
    convert_fixture(&source,&first,7).unwrap();
    convert_fixture(&source,&second,7).unwrap();
    let files=|dir:&Path|{let mut names=std::fs::read_dir(dir).unwrap().map(|entry|entry.unwrap().file_name()).collect::<Vec<_>>();names.sort();names};
    assert_eq!(files(&first),files(&second));
    for name in files(&first) {
        assert!(std::fs::read(first.join(&name)).unwrap()==std::fs::read(second.join(&name)).unwrap(),"{name:?} differs");
    }
}

/// Measurement on a real stored bundle (DRE_SOURCE_WEIGHTS = its model file): the stored query
/// adds a constant evidence-mask term (no input) to every slot's query before the query norm; the
/// conversion drops it. Prints its size beside the step bias and the stored query vector.
#[test]
#[ignore="reads a real stored bundle"]
fn dropped_evidence_query_constant_size() {
    let path=std::env::var_os("DRE_SOURCE_WEIGHTS").expect("stored model file");
    let tensors=Reader::from_file_exact(PathBuf::from(path)).unwrap().into_tensors().unwrap();
    let get=|name:&str|->(Vec<usize>,Vec<f64>) {
        let tensor=tensors.iter().find(|tensor|tensor.name==name).unwrap_or_else(||panic!("no {name}"));
        (tensor.shape.to_vec(),bridge::to_data(tensor).unwrap().iter::<f64>().collect())
    };
    for tensor in tensors.iter().filter(|tensor|tensor.name.contains("evidence_")&&tensor.name.contains("field")||tensor.name.contains("mask")) {
        eprintln!("{} {:?}",tensor.name,tensor.shape);
    }
    // y = x W + b with W [in, out] (Linear row layout).
    let linear=|prefix:&str,input:&[f64]|->Vec<f64> {
        let (shape,weight)=get(&format!("{prefix}.weight"));
        let bias=tensors.iter().any(|tensor|tensor.name==format!("{prefix}.bias")).then(||get(&format!("{prefix}.bias")).1);
        (0..shape[1]).map(|j|(0..shape[0]).map(|i|input[i]*weight[i*shape[1]+j]).sum::<f64>()+bias.as_ref().map_or(0.0,|bias|bias[j])).collect()
    };
    let rms=|values:&[f64]|(values.iter().map(|value|value*value).sum::<f64>()/values.len() as f64).sqrt();
    let start=linear("denoiser.evidence_start_field",&get("denoiser.evidence_start_mask").1);
    let end=linear("denoiser.evidence_end_field",&get("denoiser.evidence_end_mask").1);
    let constant=start.iter().zip(&end).map(|(a,b)|a+b).collect::<Vec<_>>();
    eprintln!("DROPPED_QUERY_CONSTANT {}",json!({"constant_rms":rms(&constant),"step_bias_rms":rms(&get("denoiser.step_bias").1),
        "source_query_rms":rms(&get("denoiser.source_query").1)}));
}

/// Reconstruct the exact stopped native schema from a current fixture, not a v13 reset path.
fn stopped_chain_fixture(root:&Path)->(PathBuf,super::super::production_loop::ProductionOptions) {
    let source=native_bundle(root,3);let (_,config)=fixture_config();
    let source_options=super::super::production_loop::ProductionOptions::default();
    let mut manifest=closed_bundle(&source).unwrap();
    let reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let (meta,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut weights=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    let count_ids=weights.iter().filter(|weight|weight.name.starts_with("denoiser.count_")).filter_map(|weight|weight.param_id).collect::<BTreeSet<_>>();
    weights.retain(|weight|!weight.name.starts_with("denoiser.count_"));
    let mut initial_shapes=BTreeMap::new();
    for weight in &mut weights {
        if ["denoiser.gate_head.initial.weight","denoiser.gate_head.initial.bias"].contains(&weight.name.as_str()) {
            let mut shape=weight.shape.to_vec();*shape.last_mut().unwrap()+=1;
            *weight=tensor(&weight.name,weight.param_id.unwrap(),shape.clone(),0.25);
            initial_shapes.insert(weight.param_id.unwrap(),(weight.name.clone(),shape));
        }
    }
    for (name,shape) in [("denoiser.chain_circuit.stop",vec![config.denoiser.circuit_states]),
        ("denoiser.chain_circuit.stop_initial",vec![1]),("denoiser.gate_head.stop.weight",vec![config.denoiser.hidden,config.denoiser.gate_groups]),
        ("denoiser.gate_head.stop.bias",vec![config.denoiser.gate_groups])] {
        weights.push(tensor(name,ParamId::new().val(),shape,0.5));
    }
    write_pack(&source.join(WEIGHTS_FILE),weights,meta,scalars).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let (mut paths,mut clocks)=(reader.metadata().clone(),reader.scalars().clone());
    let mut moments=reader.into_tensors().unwrap().into_iter().filter(|moment|!count_ids.contains(&moment.param_id.unwrap())).map(owned_tensor).collect::<Vec<_>>();
    paths.retain(|key,_|!key.parse::<u64>().is_ok_and(|id|count_ids.contains(&id)));
    clocks.retain(|key,_|!key.split_once('.').is_some_and(|(id,_)|id.parse::<u64>().is_ok_and(|id|count_ids.contains(&id))));
    let maximum=moments.iter().any(|moment|moment.name.ends_with(".momentum.max_moment_2"));
    for (&id,(name,shape)) in &initial_shapes {
        moments.retain(|moment|moment.param_id!=Some(id));
        paths.insert(id.to_string(),name.clone());
        clocks.insert(format!("{id}.__rank"),Scalar::from(shape.len()));
        clocks.insert(format!("{id}.momentum.time"),Scalar::from(7usize));
        for (field,offset) in [("momentum.moment_1",0.125),("momentum.moment_2",0.25),("momentum.max_moment_2",0.5)] {
            if field.ends_with("max_moment_2")&&!maximum {continue;}
            moments.push(tensor(&format!("{id}.{field}"),id,shape.clone(),offset));
        }
    }
    write_pack(&source.join(OPTIMIZER_FILE),moments,paths,clocks).unwrap();
    let reader=Reader::from_file_exact(source.join(CIRCUIT_MOMENTUM_FILE)).unwrap();
    let (meta,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let mut momentum=reader.into_tensors().unwrap().into_iter().map(owned_tensor).collect::<Vec<_>>();
    for prefix in ["positive","negative","pending.positive","pending.negative","pending.reach"] {
        for (field,shape) in [("stop",vec![config.denoiser.circuit_states]),("cont",vec![config.denoiser.circuit_states]),("stop_initial",vec![2])] {
            momentum.push(tensor(&format!("{prefix}.{field}"),ParamId::new().val(),shape,0.0));
        }
    }
    write_pack(&source.join(CIRCUIT_MOMENTUM_FILE),momentum,meta,scalars).unwrap();
    let mut value=read_json(&source.join(CONFIG_FILE)).unwrap();
    value["model"]=json!(super::faithful::STORED_CHAIN_MODEL);
    value["train"]["joint_weighting_policy"]=json!("eq7_inverse_t_all_hidden_targets_subsequence_absence_own_reveals_two_pass_v11");
    value["train"]["circuit_optimizer_policy"]=json!("codpula_eq27_model_reach_table5_accumulation_anemone_momentum09_step_schedule_gates_1e3_soft_mask_1e2_v3");
    value["train"]["proposal_rng_policy"]=json!("document_occurrence_logical_slot_semantic_field_noise_purpose_v4");
    value["denoiser"]["mean_facts"]=json!(28.0);
    for (key,identity) in [("state_policy","canonical_raw_boundary_none_revealed_or_s1_top3_soft_mask_v3"),
        ("forward_policy","independent_field_masking_continuous_t_v3"),
        ("reverse_policy","chain_joint_draw_fixed_completed_blocks_active_block_confidence_and_held_row_leave_one_out_ranking_schedule_width_delta_below_threshold_commits_v4"),
        ("completion_policy","exact_subsequence_posterior_alignment_and_alternatives_v3"),
        ("report_policy","first_call_draws_beside_final_documents_gold_subsequence_nll_v3")] {value[key]=json!(identity);}
    write_json(&source.join(CONFIG_FILE),&value).unwrap();
    manifest.ablation_switches.insert("model".into(),super::faithful::STORED_CHAIN_MODEL.into());
    manifest.ablation_switches.insert("intrinsic_circuit_optimizer".into(),
        "codpula_eq27_model_reach_table5_accumulation_anemone_momentum09_step_schedule_gates_1e3_soft_mask_1e2_v3".into());
    let mut resume=read_json(&source.join(RESUME_FILE)).unwrap();
    resume["recorded_options"]=serde_json::to_value(&source_options).unwrap();
    write_json(&source.join(RESUME_FILE),&resume).unwrap();
    // This is a historical four-intrinsic receipt, not a native-v15 optimizer save.
    let old_weights=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let old_optimizer=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let mut receipt=super::super::production_checkpoint::optimizer_inventory_receipt(&old_weights,
        old_optimizer.metadata(),old_optimizer.scalars(),&checksum(&source.join(OPTIMIZER_FILE)).unwrap()).unwrap();
    receipt["intrinsic_circuit_optimizer"]=json!("codpula_eq27_model_reach_table5_accumulation_anemone_momentum09_step_schedule_gates_1e3_soft_mask_1e2_v3");
    for parameter in receipt["parameters"].as_array_mut().unwrap() {
        if matches!(parameter["path"].as_str(),Some("denoiser.chain_circuit.stop"|"denoiser.chain_circuit.stop_initial")) {
            parameter["optimizer"]=json!("intrinsic_eq9_no_state");
        }
    }
    write_json(&source.join(OPTIMIZER_INVENTORY_FILE),&receipt).unwrap();
    update_files(&source,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE,RESUME_FILE,CIRCUIT_MOMENTUM_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    (source,super::super::production_loop::ProductionOptions{max_slots:Some(17),max_calls:Some(320),..source_options})
}

#[test]
fn h070_native_conversion_preserves_weights_moments_clock_cursor_and_column_orientation() {
    let root=Root::new();let (source,options)=stopped_chain_fixture(&root.0);let target=root.0.join("h070");
    let source_hash=checksum(&source.join(MANIFEST_FILE)).unwrap();let original=closed_bundle(&source).unwrap();
    let old=table(&source.join(WEIGHTS_FILE));let old_adam=table(&source.join(OPTIMIZER_FILE));
    let old_clock=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap().scalars().clone();
    convert_to_faithful(&source,&target,&options,7,&source_hash).unwrap();
    let new=table(&target.join(WEIGHTS_FILE));let new_adam=table(&target.join(OPTIMIZER_FILE));
    for (name,weight) in &old {
        if ["denoiser.chain_circuit.stop","denoiser.chain_circuit.stop_initial","denoiser.gate_head.stop.weight","denoiser.gate_head.stop.bias"].contains(&name.as_str()) {
            assert!(!new.contains_key(name));continue;
        }
        if name.starts_with("denoiser.gate_head.initial.") {
            let width=*weight.shape.last().unwrap();let values=floats(weight);
            let expected=values.chunks_exact(width).flat_map(|row|row[..width-1].iter().copied()).collect::<Vec<_>>();
            assert_eq!(floats(&new[name]),expected);assert_eq!(new[name].param_id,weight.param_id);
            for field in ["momentum.moment_1","momentum.moment_2","momentum.max_moment_2"] {
                let key=format!("{}.{field}",weight.param_id.unwrap());
                if let Some(moment)=old_adam.get(&key) {
                    let expected=floats(moment).chunks_exact(width).flat_map(|row|row[..width-1].iter().copied()).collect::<Vec<_>>();
                    assert_eq!(floats(&new_adam[&key]),expected);
                }
            }
        } else {same_tensor(weight,&new[name]);}
    }
    for (name,moment) in &old_adam {
        let parameter=old.values().find(|weight|weight.param_id==moment.param_id).unwrap();
        if !parameter.name.starts_with("denoiser.gate_head.initial.") {same_tensor(moment,&new_adam[name]);}
    }
    assert_eq!(Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap().scalars(),&old_clock);
    assert_count_network_reset(&target);
    let old_momentum=table(&source.join(CIRCUIT_MOMENTUM_FILE));let new_momentum=table(&target.join(CIRCUIT_MOMENTUM_FILE));
    for (name,momentum) in &new_momentum {same_tensor(&old_momentum[name],momentum);}
    let before=read_json(&source.join(RESUME_FILE)).unwrap();let after=read_json(&target.join(RESUME_FILE)).unwrap();
    for key in ["next_step","rng_seed","consumed_tokens","loader","elapsed_seconds","nonfinite_gradient_retries"] {assert_eq!(before[key],after[key]);}
    assert_eq!(read_json(&source.join(CONFIG_FILE)).unwrap()["train"]["optimizer"],read_json(&target.join(CONFIG_FILE)).unwrap()["train"]["optimizer"]);
    assert_eq!(closed_bundle(&source).unwrap(),original);assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_hash);
    assert!(super::super::checkpoint_bundle::load_bundle(&source,&Device::ndarray()).is_err(),"historical schema is conversion-only");
    assert!(super::super::checkpoint_bundle::load_bundle(&target,&Device::ndarray()).is_ok());
    let mut unrelated=options.clone();unrelated.learning_rate*=2.0;
    assert!(convert_to_faithful(&source,&root.0.join("wrong-options"),&unrelated,7,&source_hash).is_err());
    assert!(convert_to_faithful(&source,&root.0.join("wrong-pin"),&options,7,&"0".repeat(64)).is_err());
    let mut unpinned=original.clone();unpinned.files.retain(|entry|entry.file!=CIRCUIT_MOMENTUM_FILE);
    write_json(&source.join(MANIFEST_FILE),&unpinned).unwrap();
    let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let error=convert_to_faithful(&source,&root.0.join("unpinned-source-momentum"),&options,7,&pin).unwrap_err().to_string();
    assert!(error.contains("checksum"),"{error}");
    write_json(&source.join(MANIFEST_FILE),&original).unwrap();
    let original_momentum=std::fs::read(source.join(CIRCUIT_MOMENTUM_FILE)).unwrap();
    let reader=Reader::from_file_exact(source.join(CIRCUIT_MOMENTUM_FILE)).unwrap();
    let (metadata,scalars)=(reader.metadata().clone(),reader.scalars().clone());
    let partial=reader.into_tensors().unwrap().into_iter()
        .filter(|tensor|tensor.name!="pending.reach.stop_initial").map(owned_tensor).collect();
    write_pack(&source.join(CIRCUIT_MOMENTUM_FILE),partial,metadata,scalars).unwrap();
    let mut missing_retired=original.clone();update_files(&source,&mut missing_retired,&[CIRCUIT_MOMENTUM_FILE]).unwrap();
    write_json(&source.join(MANIFEST_FILE),&missing_retired).unwrap();
    let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let error=convert_to_faithful(&source,&root.0.join("partial-source-momentum"),&options,7,&pin).unwrap_err().to_string();
    assert!(error.contains("retired circuit momentum register inventory"),"{error}");
    std::fs::write(source.join(CIRCUIT_MOMENTUM_FILE),original_momentum).unwrap();
    write_json(&source.join(MANIFEST_FILE),&original).unwrap();
    let mut weights=table(&source.join(WEIGHTS_FILE)).into_values().collect::<Vec<_>>();
    let initial=weights.iter_mut().find(|weight|weight.name=="denoiser.gate_head.initial.weight").unwrap();
    *initial=tensor(&initial.name,initial.param_id.unwrap(),vec![initial.shape[0],initial.shape[1]+1],0.0);
    write_pack(&source.join(WEIGHTS_FILE),weights,BTreeMap::new(),BTreeMap::new()).unwrap();
    let mut manifest=original;
    update_files(&source,&mut manifest,&[WEIGHTS_FILE]).unwrap();write_json(&source.join(MANIFEST_FILE),&manifest).unwrap();
    let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
    assert!(convert_to_faithful(&source,&root.0.join("wrong-shape"),&options,7,&pin).is_err());
}

/// A v15 bundle (H095's source form) made from a native fixture whose count network has Adam state:
/// the projections and gates go, count_first is a [2h + 2, 512] v15 tensor without Adam state, the
/// other count layers keep their moments, identities say v15.
fn v15_bundle(root:&Path)->PathBuf {
    let (tokenizer,config)=fixture_config();
    let device=Device::ndarray().autodiff();let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..2 {
        let loss=model.denoiser.step_bias.val().square().sum()+model.denoiser.count_second.weight.val().sin().sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    super::super::production_checkpoint::save_production_bundle(&root.join("v15"),"latest",&model,&config,&tokenizer,&optimizer,
        &CircuitMomentum::zeros(config.denoiser.circuit_states,&device),&serde_json::from_value(native_resume(2)).unwrap()).unwrap();
    let dir=root.join("v15").join("latest");
    let current=table(&dir.join(WEIGHTS_FILE));
    let dropped=current.iter().filter(|(name,_)|name.starts_with("denoiser.count_document")||name.starts_with("denoiser.count_slot")
        ||name.as_str()=="denoiser.count_gates"||name.as_str()=="denoiser.count_first.weight").map(|(_,tensor)|tensor.param_id.unwrap()).collect::<BTreeSet<_>>();
    let first_id=current["denoiser.count_first.weight"].param_id.unwrap();
    let weights=Reader::from_file_exact(dir.join(WEIGHTS_FILE)).unwrap();
    let (metadata,scalars)=(weights.metadata().clone(),weights.scalars().clone());
    let mut tensors=weights.into_tensors().unwrap().into_iter().filter(|tensor|!dropped.contains(&tensor.param_id.unwrap_or(0))).map(owned_tensor).collect::<Vec<_>>();
    tensors.push(tensor("denoiser.count_first.weight",first_id,vec![2*config.denoiser.hidden+2,512],-0.01));
    write_pack(&dir.join(WEIGHTS_FILE),tensors,metadata,scalars).unwrap();
    let moments=Reader::from_file_exact(dir.join(OPTIMIZER_FILE)).unwrap();
    let (mut paths,mut clocks)=(moments.metadata().clone(),moments.scalars().clone());
    let moments=moments.into_tensors().unwrap().into_iter().filter(|moment|!dropped.contains(&moment.param_id.unwrap_or(0))).map(owned_tensor).collect::<Vec<_>>();
    paths.retain(|key,_|!key.parse::<u64>().is_ok_and(|id|dropped.contains(&id)));
    clocks.retain(|key,_|!key.split_once('.').is_some_and(|(id,_)|id.parse::<u64>().is_ok_and(|id|dropped.contains(&id))));
    let second_id=current["denoiser.count_second.weight"].param_id;
    assert!(moments.iter().any(|moment|moment.param_id==second_id),"the fixture's count_second has Adam state");
    write_pack(&dir.join(OPTIMIZER_FILE),moments,paths,clocks).unwrap();
    super::super::production_checkpoint::write_optimizer_inventory(&dir).unwrap();
    let mut config_value=read_json(&dir.join(CONFIG_FILE)).unwrap();
    config_value["model"]=json!(COUNT_INPUTS_SOURCE_MODEL);
    let mut manifest:BundleManifest=serde_json::from_value(read_json(&dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest.ablation_switches.insert("model".into(),COUNT_INPUTS_SOURCE_MODEL.into());
    earlier_objective(&mut config_value,&mut manifest,objective::WHOLE_ROW_POLICY);
    write_json(&dir.join(CONFIG_FILE),&config_value).unwrap();
    update_files(&dir,&mut manifest,&[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE]).unwrap();
    write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();
    dir
}

/// H095: a v15 bundle is refused by `load_bundle` with the conversion named; converted, it loads
/// strictly, keeps every tensor, ID and moment outside the count network, replaces the v15 count
/// tensors (and their Adam state) by the current count network at its initial values with fresh IDs
/// and no Adam state, so the converted law is the prior, and training resumes from it.
#[test]
fn v15_bundle_converts_to_the_count_inputs_form_and_resumes() {
    let root=Root::new();
    let source=v15_bundle(&root.0);
    let device=Device::ndarray().autodiff();
    let refused=super::super::checkpoint_bundle::load_bundle(&source,&device).err().expect("a v15 bundle does not load").to_string();
    assert!(refused.contains("convert_bundle count-inputs"),"{refused}");
    let pin=checksum(&source.join(MANIFEST_FILE)).unwrap();
    assert!(convert_count_inputs(&source,&root.0.join("wrong-pin"),&"0".repeat(64),5).is_err());
    let target=root.0.join("converted");
    let report=convert_count_inputs(&source,&target,&pin,5).unwrap();
    assert_eq!(report["model"],json!(crate::config::TRIPLET_MODEL));
    let bundle=super::super::checkpoint_bundle::load_bundle(&target,&device).unwrap();
    let (old,new)=(table(&source.join(WEIGHTS_FILE)),table(&target.join(WEIGHTS_FILE)));
    let count=|name:&String|name.starts_with("denoiser.count_");
    assert_eq!(new.keys().filter(|name|count(name)).count(),11);
    let old_ids=old.values().filter_map(|tensor|tensor.param_id).collect::<BTreeSet<_>>();
    for (name,tensor) in &new {
        if count(name) {assert!(!old_ids.contains(&tensor.param_id.unwrap()),"{name}: a fresh ID");}
        else {same_tensor(&old[name],tensor);}
    }
    assert!(old.keys().filter(|name|!count(name)).all(|name|new.contains_key(name)));
    let gone=old.iter().filter(|(name,_)|count(name)).map(|(_,tensor)|tensor.param_id).collect::<BTreeSet<_>>();
    let fresh=new.iter().filter(|(name,_)|count(name)).map(|(_,tensor)|tensor.param_id).collect::<BTreeSet<_>>();
    let (old_moments,new_moments)=(Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap(),
        Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap());
    let kept=old_moments.iter().filter(|moment|!gone.contains(&moment.param_id)).collect::<Vec<_>>();
    assert!(kept.len()<old_moments.len(),"the v15 count layers' Adam state goes");
    assert_eq!(kept.len(),new_moments.len());
    for (before,after) in kept.iter().zip(&new_moments) {same_tensor(before,after);}
    assert!(!new_moments.iter().any(|moment|fresh.contains(&moment.param_id)),"the new count network has no Adam state");
    assert_count_network_reset(&target);
    for file in [RESUME_FILE,CIRCUIT_MOMENTUM_FILE] {
        assert_eq!(std::fs::read(source.join(file)).unwrap(),std::fs::read(target.join(file)).unwrap(),"{file} is copied unchanged");
    }
    assert_law_is_prior(&bundle,&device);
    // Training resumes: the optimizer state loads and steps the converted model.
    let mut optimizer=production_optimizer(&bundle.config.train.optimizer).load(target.join(OPTIMIZER_FILE)).unwrap();
    let model=bundle.model;
    let loss=model.denoiser.step_bias.val().square().sum()+model.denoiser.count_first.weight.val().sin().sum()+model.denoiser.count_gates.val().sum();
    let stepped=optimizer.step(0.001,model.clone(),GradientsParams::from_grads(loss.backward(),&model));
    assert!(stepped.denoiser.count_first.weight.val().into_data().iter::<f32>().all(f32::is_finite));
}

/// A bundle under the current identity has its count network at the reset values: the pooled
/// projections, output layer and gates zero (the residual is zero), and the count network's Adam
/// state absent or zero with a zero local clock.
fn assert_count_network_reset(dir:&Path) {
    let weights=table(&dir.join(WEIGHTS_FILE));
    let count=weights.values().filter(|tensor|tensor.name.starts_with("denoiser.count_")).collect::<Vec<_>>();
    assert_eq!(count.len(),11);
    for tensor in &count {
        if ["denoiser.count_document.","denoiser.count_slot.","denoiser.count_output.","denoiser.count_gates"].iter().any(|prefix|tensor.name.starts_with(prefix)) {
            assert!(floats(tensor).iter().all(|value|*value==0.0),"{} is zero",tensor.name);
        }
    }
    let ids=count.iter().filter_map(|tensor|tensor.param_id).collect::<BTreeSet<_>>();
    let optimizer=Reader::from_file_exact(dir.join(OPTIMIZER_FILE)).unwrap();
    for (name,clock) in optimizer.scalars() {
        let id=name.split_once('.').and_then(|(id,_)|id.parse::<u64>().ok());
        if name.ends_with(".momentum.time")&&id.is_some_and(|id|ids.contains(&id)) {assert_eq!(usize::try_from(*clock).unwrap(),0,"{name}");}
    }
    for moment in optimizer.into_tensors().unwrap() {
        if moment.param_id.is_some_and(|id|ids.contains(&id)) {assert!(floats(&moment).iter().all(|value|*value==0.0),"{} is zero",moment.name);}
    }
}

/// A zero residual: the count law is the prior, whatever the inputs.
fn assert_law_is_prior(bundle:&super::super::checkpoint_bundle::Bundle,device:&Device) {
    let prior=(0..6).map(|m|-(m as f64)).collect::<Vec<_>>();
    let input=dre_relations::triplet_head::CountLawInput{row:0,document:0,n_hat:2,empty_mass:1.0,filled:2.0,max_slots:12,slots:3,
        slot_empty:Vec::new(),measures:Default::default(),change:Default::default(),scalars:vec![1.5;dre_relations::count_features::COUNT_SCALARS],
        pooled:burn::prelude::Tensor::<2>::ones([1,2*bundle.config.denoiser.hidden],device),prior_log_masses:prior.clone()};
    let law=bundle.model.denoiser.count_log_probabilities(&[input],device).into_data().to_vec::<f32>().unwrap();
    let total=prior.iter().map(|mass|mass.exp()).sum::<f64>().ln();
    for (a,b) in law.iter().zip(&prior) {assert!((f64::from(*a)-(b-total)).abs()<1e-5);}
}

/// A v17 bundle (H112's source form): a native fixture whose count network was fitted (its output
/// layer, gates and document projection moved off zero, with Adam moments and clocks), identities v17.
fn v17_bundle(root:&Path)->PathBuf {
    let (tokenizer,config)=fixture_config();
    let device=Device::ndarray().autodiff();let mut model=config.init(&device).unwrap();
    let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..2 {
        let denoiser=&model.denoiser;
        let loss=denoiser.step_bias.val().square().sum()+denoiser.count_output.weight.val().sin().sum()
            +denoiser.count_document.weight.val().sin().sum()+denoiser.count_gates.val().sin().sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    super::super::production_checkpoint::save_production_bundle(&root.join("v17"),"latest",&model,&config,&tokenizer,&optimizer,
        &CircuitMomentum::zeros(config.denoiser.circuit_states,&device),&serde_json::from_value(native_resume(2)).unwrap()).unwrap();
    let dir=root.join("v17").join("latest");
    let mut config_value=read_json(&dir.join(CONFIG_FILE)).unwrap();
    config_value["model"]=json!(COUNT_BASELINE_SOURCE_MODEL);
    let mut manifest:BundleManifest=serde_json::from_value(read_json(&dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest.ablation_switches.insert("model".into(),COUNT_BASELINE_SOURCE_MODEL.into());
    earlier_objective(&mut config_value,&mut manifest,objective::WHOLE_ROW_POLICY);
    write_json(&dir.join(CONFIG_FILE),&config_value).unwrap();
    update_files(&dir,&mut manifest,&[CONFIG_FILE]).unwrap();
    write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();
    dir
}

/// H112: a v17 bundle is refused by `load_bundle` (training resumes through it) and by the resume
/// check, with `count_fit reset` named; `count_fit reset` converts it: every tensor outside the count
/// network byte-identical with its ID, the count network at its reset values under its IDs, its Adam
/// moments and clocks zero, every other moment, clock and member unchanged, config and manifest
/// under the current identity and nothing else changed; the copy loads, its law is the prior, and
/// training resumes from it.
#[test]
fn v17_bundle_is_refused_and_count_fit_reset_converts_it_cpu() {
    let root=Root::new();
    let source=v17_bundle(&root.0);
    let device=Device::ndarray().autodiff();
    let refused=super::super::checkpoint_bundle::load_bundle(&source,&device).err().expect("a v17 bundle does not load").to_string();
    assert!(refused.contains("count_fit reset"),"{refused}");
    let original=closed_bundle(&source).unwrap();
    assert!(super::super::checkpoint_bundle::verified_training_resume(&source,&original).is_err(),"no training resume from v17");
    let target=root.0.join("converted");
    let reset=|target:&Path|super::super::count_fit::command(&["reset","--bundle",source.to_str().unwrap(),"--out",target.to_str().unwrap(),
        "--seed","20261015"].map(String::from));
    let done=reset(&target).unwrap();
    assert_eq!(done["kind"],json!("reset_complete"));
    assert_eq!(done["conversion"]["model"],json!(crate::config::TRIPLET_MODEL));
    assert!(reset(&target).is_err(),"the conversion needs a fresh directory");
    assert!(super::super::count_fit::command(&["reset","--bundle",target.to_str().unwrap(),"--out",root.0.join("again").to_str().unwrap(),
        "--seed","1"].map(String::from)).is_err(),"a converted bundle is not a v17 form");
    assert_eq!(closed_bundle(&source).unwrap(),original,"the source is unchanged");
    let bundle=super::super::checkpoint_bundle::load_bundle(&target,&device).unwrap();
    assert_eq!(bundle.config.model,crate::config::TRIPLET_MODEL);
    assert!(bundle.validated_resume.is_some(),"the copy carries the training state");
    // Weights: only the count network changes, every ID kept.
    let (old,new)=(table(&source.join(WEIGHTS_FILE)),table(&target.join(WEIGHTS_FILE)));
    assert_eq!(old.keys().collect::<Vec<_>>(),new.keys().collect::<Vec<_>>());
    let count=|name:&str|name.starts_with("denoiser.count_");
    for (name,tensor) in &new {
        if count(name) {assert_eq!(tensor.param_id,old[name].param_id,"{name}");} else {same_tensor(&old[name],tensor);}
    }
    for name in ["denoiser.count_output.weight","denoiser.count_document.weight","denoiser.count_gates"] {
        assert!(floats(&old[name]).iter().any(|value|*value!=0.0),"the source's {name} is fitted");
    }
    assert_count_network_reset(&target);
    // Adam: the count network's moments and clocks zeroed, every other one unchanged.
    let ids=new.iter().filter(|(name,_)|count(name)).filter_map(|(_,tensor)|tensor.param_id).collect::<BTreeSet<_>>();
    let of_count=|name:&str|name.split_once('.').and_then(|(id,_)|id.parse::<u64>().ok()).is_some_and(|id|ids.contains(&id));
    let (old_state,new_state)=(Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap(),Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap());
    assert_eq!(old_state.metadata(),new_state.metadata());
    assert_eq!(old_state.scalars().keys().collect::<Vec<_>>(),new_state.scalars().keys().collect::<Vec<_>>());
    let mut clocks=0;
    for (name,value) in old_state.scalars() {
        if of_count(name)&&name.ends_with(".momentum.time") {assert_ne!(usize::try_from(*value).unwrap(),0);clocks+=1;}
        else {assert_eq!(new_state.scalars()[name],*value,"{name}");}
    }
    let (old_adam,new_adam)=(table(&source.join(OPTIMIZER_FILE)),table(&target.join(OPTIMIZER_FILE)));
    assert_eq!(old_adam.keys().collect::<Vec<_>>(),new_adam.keys().collect::<Vec<_>>());
    let mut zeroed=0;
    for (name,moment) in &old_adam {
        if of_count(name) {zeroed+=1;assert!(floats(moment).iter().any(|value|*value!=0.0),"the source's {name} is not zero");}
        else {same_tensor(moment,&new_adam[name]);}
    }
    assert!(clocks>0&&zeroed>0,"the fixture's count network has Adam state");
    assert_eq!(done["conversion"]["zeroed_adam_moments"].as_array().unwrap().len(),zeroed);
    assert_eq!(done["conversion"]["zeroed_adam_clocks"].as_object().unwrap().len(),clocks);
    // Members: config changes only its identity, the manifest its identity, the conversion switch and
    // the rewritten files' hashes; every other member byte for byte.
    let (mut before,after)=(read_json(&source.join(CONFIG_FILE)).unwrap(),read_json(&target.join(CONFIG_FILE)).unwrap());
    before["model"]=json!(crate::config::TRIPLET_MODEL);
    before["train"]["joint_weighting_policy"]=json!(crate::config::JOINT_WEIGHTING_POLICY);
    before["reverse_policy"]=json!(crate::config::REVERSE_POLICY);
    before["completion_policy"]=json!(crate::config::COMPLETION_POLICY);
    before["report_policy"]=json!(crate::config::REPORT_POLICY);
    assert_eq!(before,after,"the config changes only its identity");
    let converted=closed_bundle(&target).unwrap();
    let mut switches=original.ablation_switches.clone();
    switches.insert("model".into(),crate::config::TRIPLET_MODEL.into());
    switches.insert("joint_weighting_policy".into(),json!(crate::config::JOINT_WEIGHTING_POLICY).to_string());
    switches.insert("reverse_policy".into(),crate::config::REVERSE_POLICY.into());
    switches.insert("completion_policy".into(),crate::config::COMPLETION_POLICY.into());
    switches.insert("report_policy".into(),crate::config::REPORT_POLICY.into());
    switches.insert("count_baseline_conversion".into(),converted.ablation_switches["count_baseline_conversion"].clone());
    assert_eq!(converted.ablation_switches,switches);
    for file in &original.files {
        if ![CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,OPTIMIZER_INVENTORY_FILE].contains(&file.file.as_str()) {
            assert_eq!(checksum(&target.join(&file.file)).unwrap(),file.sha256,"{} copied unchanged",file.file);
        }
    }
    assert_eq!(converted.files.len(),original.files.len()+1,"one member added: {COUNT_BASELINE_CONVERSION_FILE}");
    assert_law_is_prior(&bundle,&device);
    // Training resumes: the optimizer state loads and steps the converted count network.
    let mut optimizer=production_optimizer(&bundle.config.train.optimizer).load(target.join(OPTIMIZER_FILE)).unwrap();
    let model=bundle.model;
    let loss=model.denoiser.step_bias.val().square().sum()+model.denoiser.count_output.weight.val().sin().sum();
    let stepped=optimizer.step(0.001,model.clone(),GradientsParams::from_grads(loss.backward(),&model));
    assert!(stepped.denoiser.count_output.weight.val().into_data().iter::<f32>().all(f32::is_finite));
}

/// The v15 and v17 conversions read only the whole-row weighting their sources were saved under: a
/// source recording the current weighting is refused and nothing is written, as before H120. Only
/// the v18 objective conversion reads either weighting (H120 change.migration).
#[test]
fn count_conversions_refuse_a_source_under_the_current_weighting_cpu() {
    let root=Root::new();
    let current=|dir:&Path|{
        let mut config_value=read_json(&dir.join(CONFIG_FILE)).unwrap();
        let mut manifest:BundleManifest=serde_json::from_value(read_json(&dir.join(MANIFEST_FILE)).unwrap()).unwrap();
        earlier_objective(&mut config_value,&mut manifest,crate::config::JOINT_WEIGHTING_POLICY);
        write_json(&dir.join(CONFIG_FILE),&config_value).unwrap();
        update_files(dir,&mut manifest,&[CONFIG_FILE]).unwrap();
        write_json(&dir.join(MANIFEST_FILE),&manifest).unwrap();
    };
    let v15=v15_bundle(&root.0);
    current(&v15);
    let target=root.0.join("v15-converted");
    let refused=convert_count_inputs(&v15,&target,&checksum(&v15.join(MANIFEST_FILE)).unwrap(),5).err()
        .expect("a v15 source under the current weighting is refused").to_string();
    assert!(refused.contains("whole-row joint weighting"),"{refused}");
    assert!(!target.exists());
    let v17=v17_bundle(&root.0);
    current(&v17);
    let target=root.0.join("v17-converted");
    let refused=super::super::count_fit::command(&["reset","--bundle",v17.to_str().unwrap(),"--out",target.to_str().unwrap(),
        "--seed","20261015"].map(String::from)).err().expect("a v17 source under the current weighting is refused");
    assert!(refused.contains("whole-row joint weighting"),"{refused}");
    assert!(!target.exists());
}
