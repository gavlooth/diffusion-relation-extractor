//! Compatible parameters keep Adam history; new decision outputs start their own history.
use super::*;
use burn::prelude::*;
use burn::nn::{Linear,LinearConfig,Initializer};
use burn::optim::GradientsParams;

#[test]
fn immutable_v9_import_rejects_other_identities_and_measured_cost_policy() {
    let mut value=serde_json::json!({"model":V9_MODEL,"learned_output_policy":V9_POLICY,"train":{
        "commitment_policy":LIVE_ACTION_POLICY,"joint_weighting_policy":"joint",
        "proposal_rng_policy":"rng","proposal_seed_policy":"seed","inference_proposal_seed_policy":"inference"}});
    let mut switches=BTreeMap::from([("learned_output_policy".into(),V9_POLICY.into()),
        ("commitment_policy".into(),LIVE_ACTION_POLICY.into())]);
    for (key,expected) in [("joint_weighting_policy","joint"),("proposal_rng_policy","rng"),
        ("proposal_seed_policy","seed"),("inference_proposal_seed_policy","inference")] {
        switches.insert(key.into(),expected.into());
    }
    let manifest=super::super::checkpoint_bundle::BundleManifest {
        format:super::super::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:9450,
        relation_prior:"uniform".into(),ablation_switches:switches,files:Vec::new()};
    verify_v9_source_identity(&value,&manifest).unwrap();
    for identity in ["multilingual_diffusion_relation_extractor_exp004_a5_codpula",
        "multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v8",crate::config::A5_MODEL] {
        value["model"]=identity.into();assert!(verify_v9_source_identity(&value,&manifest).is_err());
    }
    value["model"]=V9_MODEL.into();
    value["train"]["commitment_policy"]="learned_refinement_actions_detached_fixed_scale_measured_cost_v3".into();
    assert!(verify_v9_source_identity(&value,&manifest).is_err(),"horizon*993/measured-cost source must reject");
    value["train"]["commitment_policy"]=LIVE_ACTION_POLICY.into();
    let mut changed=manifest;changed.ablation_switches.insert("commitment_policy".into(),"measured_cost".into());
    assert!(verify_v9_source_identity(&value,&changed).is_err());
    changed.ablation_switches.insert("commitment_policy".into(),LIVE_ACTION_POLICY.into());
    changed.ablation_switches.remove("proposal_seed_policy");
    assert!(verify_v9_source_identity(&value,&changed).is_err());
}

#[derive(Module,Debug)]
struct Original {retained:Linear}
#[derive(Module,Debug)]
struct Replacement {retained:Linear,added:Linear}

#[test]
fn selection_import_preserves_retained_adam_and_initializes_new_output_on_first_gradient_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(selection_import_preserves_retained_adam_and_initializes_new_output_on_first_gradient_cpu))) {return;}
    let device=Device::ndarray().autodiff();
    let linear=||LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value:0.4}).init(&device);
    let mut original=Original {retained:linear()};
    let input=Tensor::<2>::ones([1,1],&device);
    let config=OptimizerConfig::new().with_weight_decay(0.0);
    let mut old_optimizer=adamw(&config);
    let gradients=GradientsParams::from_grads(original.retained.forward(input.clone()).sum().backward(),&original);
    original=old_optimizer.step(0.01,original,gradients);
    let id=original.retained.weight.id;
    let root=std::env::temp_dir().join(format!("dre-selection-import-{}-{}",std::process::id(),id.val()));
    std::fs::create_dir(&root).unwrap();let cleanup=ImportScratch(root.clone());
    let source=root.join("optimizer.bpk");old_optimizer.to_record().save(&source).unwrap();
    let before=Reader::from_file_exact(&source).unwrap();
    let before_moment=before.tensor_data(&format!("{}.momentum.moment_1",id.val())).unwrap();
    let mut replacement=Replacement {retained:linear(),added:linear()};
    let applied=replacement.apply(original.collect(None,None,false),None,None,false);
    assert!(applied.errors.is_empty()&&applied.unused.is_empty());
    assert_eq!(replacement.retained.weight.id,id);
    let added_id=replacement.added.weight.id;
    let missing_path=root.join("missing-path.bpk");
    let original_record=Reader::from_file_exact(&source).unwrap();
    let metadata=original_record.metadata().clone();let scalars=original_record.scalars().clone();
    let mut writer=Writer::new(original_record.into_tensors().unwrap());
    for key in metadata.keys(){writer=writer.with_metadata(key,"");}
    for (key,&value) in &scalars{writer=writer.with_scalar(key,value);}
    writer.write_to_file(&missing_path).unwrap();
    assert!(load_optimizer_in(&missing_path,&replacement,&config,&root).is_err(),
        "missing paths must not bypass parameter-specific optimizer rules");
    let (mut optimizer,event)=load_optimizer_in(&source,&replacement,&config,&root).unwrap();
    assert_eq!(event.retained_param_ids,vec![id.val()]);assert!(event.removed_param_ids.is_empty());
    let imported=root.join("imported.bpk");optimizer.to_record().save(&imported).unwrap();
    let imported=Reader::from_file_exact(&imported).unwrap();
    assert_eq!(imported.tensor_data(&format!("{}.momentum.moment_1",id.val())).unwrap(),before_moment);
    assert!(!imported.metadata().contains_key(&added_id.val().to_string()));
    let loss=(replacement.retained.forward(input.clone())+replacement.added.forward(input)).sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&replacement);
    replacement=optimizer.step(0.01,replacement,gradients);
    let updated=root.join("updated.bpk");optimizer.to_record().save(&updated).unwrap();
    let updated=Reader::from_file_exact(&updated).unwrap();
    assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",id.val())]).unwrap(),2);
    assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",added_id.val())]).unwrap(),1);
    assert!(replacement.added.weight.val().to_data().try_to_vec_as::<f32>().unwrap()[0]<0.4);
    drop(cleanup);
}

#[derive(Module,Debug)]
struct MixerSource {retained:Linear,lazy:Linear,gdn:Linear}
#[derive(Module,Debug)]
struct MixerTarget {retained:Linear,lazy:Linear,kron:Linear,hola:Linear}

fn mixer_linear(device:&Device,value:f64)->Linear {
    LinearConfig::new(1,1).with_bias(false).with_initializer(Initializer::Constant {value}).init(device)
}
fn mixer_values<const D:usize>(tensor:Tensor<D>)->Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap()
}
fn mixer_resume()->super::super::production_checkpoint::ResumeState {
    use super::super::production_checkpoint::ResumeState;
    ResumeState {version:5,next_step:9450,total_steps:10000,phase1_steps:3,phase1_finished_at:Some(3),
        elapsed_seconds:12.0,consumed_tokens:103_324_130,rng_seed:17,accumulation:1,batch_documents:2,
        packing:super::super::production_packing::MicrobatchLimits {row_tokens:128,row_slots:128,max_padded_tokens:512,
            max_padded_slots:512,length_bucket:32,max_document_tokens:4096},
        packing_policy:super::super::production_packing::PACKING_POLICY.into(),
        best_f1:Some(0.1),baseline_best_f1:Some(0.2),selection_phase:Some(2),
        selection_mode:crate::ExtractionMode::ProposedEntities,latest_f1:Some(0.1),
        loader:serde_json::json!({"next_document":123}),validation_identity:"fixed".into(),validation_per_shard:1,
        token_budget_schedule:true,batch_tokens:8192,schedule_changes:Vec::new(),
        recorded_options:serde_json::json!({"source":"v9"}),nonfinite_gradient_retries:2,nonfinite_gradient_failures:3,
        nonfinite_gradient_batch:None,excluded_nonfinite_batches:Vec::new(),
        nonfinite_gradient_recovery_changes:Vec::new(),indefinite_continuation:None}
}

#[test]
fn architecture_import_retains_next_adam_update_and_fresh_mixer_starts_at_one_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(architecture_import_retains_next_adam_update_and_fresh_mixer_starts_at_one_cpu))) {return;}
    let device=Device::ndarray().autodiff();
    let mut source=MixerSource {retained:mixer_linear(&device,0.4),lazy:mixer_linear(&device,0.6),gdn:mixer_linear(&device,0.8)};
    let config=OptimizerConfig::new().with_weight_decay(0.01);
    let mut original_optimizer=adamw(&config);
    for scale in [1.0,-0.5,2.0] {
        let input=Tensor::<2>::ones([1,1],&device)*scale;
        let loss=(source.retained.forward(input.clone())+source.gdn.forward(input)).sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&source);
        source=original_optimizer.step(0.01,source,gradients);
    }
    let retained_id=source.retained.weight.id.val();let removed_id=source.gdn.weight.id.val();
    let lazy_id=source.lazy.weight.id.val();
    let root=std::env::temp_dir().join(format!("dre-mixer-adam-{}-{retained_id}",std::process::id()));
    std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
    let optimizer_path=root.join("source.bpk");original_optimizer.to_record().save(&optimizer_path).unwrap();
    let immutable_source=std::fs::read(&optimizer_path).unwrap();
    let mut target=MixerTarget {retained:mixer_linear(&device,-1.0),lazy:mixer_linear(&device,-2.0),
        kron:mixer_linear(&device,0.2),hola:mixer_linear(&device,-0.3)};
    let kron_id=target.kron.weight.id.val();let hola_id=target.hola.weight.id.val();
    let source_tensors=source.collect(None,None,false);let destination=target.collect(None,None,false);
    let resume=mixer_resume();let resume_before=serde_json::to_value(&resume).unwrap();
    let seed_before=super::super::production_loop::seed(resume.rng_seed,resume.next_step,7);
    device.seed(479);
    let expected_rng=mixer_values(Tensor::<1>::random([8],burn::tensor::Distribution::Uniform(0.0,1.0),&device));
    device.seed(479);
    let plan=plan_architecture_import(source_tensors,&destination,&["gdn."],&["kron.","hola."],&ArchitectureParameterChanges::default()).unwrap();
    let import=plan.apply(&mut target).unwrap();
    let (mut optimizer,event)=load_architecture_optimizer(&optimizer_path,&target,&config,&root,&import).unwrap();
    assert_eq!(mixer_values(Tensor::<1>::random([8],burn::tensor::Distribution::Uniform(0.0,1.0),&device)),expected_rng,
        "replacement mechanics must not seed or consume runtime RNG");
    assert_eq!(serde_json::to_value(&resume).unwrap(),resume_before,"all source resume clocks/loader/RNG are untouched");
    assert_eq!(super::super::production_loop::seed(resume.rng_seed,resume.next_step,7),seed_before);
    assert_eq!(import.fresh_optimizer_state_policy,"native_lazy_no_state_until_first_gradient_time_1_zero_moments");
    assert_eq!(import.retained_parameters.len(),2);assert_eq!(import.removed_parameters.len(),1);
    assert_eq!(import.initialized_parameters.len(),2);
    assert_eq!(event.retained_param_ids,vec![retained_id]);assert_eq!(event.removed_param_ids,vec![removed_id]);
    assert_eq!(event.newly_initialized_states,0);
    assert_eq!(target.retained.weight.id,source.retained.weight.id);assert_eq!(target.lazy.weight.id,source.lazy.weight.id);
    assert_eq!(mixer_values(target.lazy.weight.val()),mixer_values(source.lazy.weight.val()));
    let imported_path=root.join("imported.bpk");optimizer.to_record().save(&imported_path).unwrap();
    let before=Reader::from_file_exact(&optimizer_path).unwrap();
    let after=Reader::from_file_exact(&imported_path).unwrap();
    for field in ["moment_1","moment_2"] {
        let name=format!("{retained_id}.momentum.{field}");
        assert_eq!(before.tensor_data(&name).unwrap(),after.tensor_data(&name).unwrap());
    }
    for name in [retained_id.to_string()] {assert_eq!(before.metadata()[&name],after.metadata()[&name]);}
    for suffix in ["__rank","momentum.time"] {
        let name=format!("{retained_id}.{suffix}");assert_eq!(before.scalars()[&name],after.scalars()[&name]);
    }
    for id in [removed_id,kron_id,hola_id,lazy_id] {
        assert!(!after.metadata().contains_key(&id.to_string()));
        assert!(!after.scalars().keys().any(|name|record_id(name).unwrap()==id));
        assert!(!after.tensor_names().iter().any(|name|record_id(name).unwrap()==id));
    }
    // Compare the next retained update with the continuing source, using identical real gradients.
    let input=Tensor::<2>::ones([1,1],&device)*-0.75;
    let source_grad=GradientsParams::from_grads(source.retained.forward(input.clone()).sum().backward(),&source);
    let target_loss=(target.retained.forward(input.clone())+target.kron.forward(input.clone()*2.0)
        +target.hola.forward(input.clone()*-3.0)).sum();
    let target_grad=GradientsParams::from_grads(target_loss.backward(),&target);
    assert_eq!(mixer_values(source_grad.get::<2>(source.retained.weight.id).unwrap()),
        mixer_values(target_grad.get::<2>(target.retained.weight.id).unwrap()));
    // A genuinely empty native Adam is the independent zero-moment/time-zero oracle for fresh mixers.
    let mut fresh_oracle=target.clone();let mut fresh_optimizer=adamw(&config);
    let fresh_loss=(fresh_oracle.kron.forward(input.clone()*2.0)+fresh_oracle.hola.forward(input*-3.0)).sum();
    let fresh_grad=GradientsParams::from_grads(fresh_loss.backward(),&fresh_oracle);
    fresh_oracle=fresh_optimizer.step(0.01,fresh_oracle,fresh_grad);
    source=original_optimizer.step(0.01,source,source_grad);
    target=optimizer.step(0.01,target,target_grad);
    assert_eq!(mixer_values(target.retained.weight.val()),mixer_values(source.retained.weight.val()));
    assert_eq!(mixer_values(target.kron.weight.val()),mixer_values(fresh_oracle.kron.weight.val()));
    assert_eq!(mixer_values(target.hola.weight.val()),mixer_values(fresh_oracle.hola.weight.val()));
    let updated_path=root.join("updated.bpk");optimizer.to_record().save(&updated_path).unwrap();
    let oracle_path=root.join("oracle.bpk");fresh_optimizer.to_record().save(&oracle_path).unwrap();
    let updated=Reader::from_file_exact(&updated_path).unwrap();let oracle=Reader::from_file_exact(&oracle_path).unwrap();
    assert_eq!(usize::try_from(updated.scalars()[&format!("{retained_id}.momentum.time")]).unwrap(),4);
    for id in [kron_id,hola_id] {
        assert_eq!(usize::try_from(updated.scalars()[&format!("{id}.momentum.time")]).unwrap(),1);
        for field in ["moment_1","moment_2"] {
            let name=format!("{id}.momentum.{field}");
            assert_eq!(updated.tensor_data(&name).unwrap(),oracle.tensor_data(&name).unwrap());
        }
    }
    assert!(!updated.metadata().contains_key(&removed_id.to_string()));
    assert!(!updated.metadata().contains_key(&lazy_id.to_string()));
    assert_eq!(std::fs::read(&optimizer_path).unwrap(),immutable_source);
}

#[test]
fn architecture_import_discards_even_same_name_shape_mixer_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(architecture_import_discards_even_same_name_shape_mixer_cpu))) {return;}
    let device=Device::ndarray().autodiff();
    let source=MixerSource {retained:mixer_linear(&device,0.4),lazy:mixer_linear(&device,0.6),gdn:mixer_linear(&device,0.8)};
    let mut target=MixerSource {retained:mixer_linear(&device,-1.0),lazy:mixer_linear(&device,-2.0),gdn:mixer_linear(&device,-3.0)};
    let new_id=target.gdn.weight.id;let new_values=mixer_values(target.gdn.weight.val());
    let plan=plan_architecture_import(source.collect(None,None,false),&target.collect(None,None,false),&["gdn."],&["gdn."],&ArchitectureParameterChanges::default()).unwrap();
    let import=plan.apply(&mut target).unwrap();
    assert_eq!(import.removed_parameters[0].param_id,Some(source.gdn.weight.id.val()));
    assert_eq!(target.gdn.weight.id,new_id);assert_ne!(target.gdn.weight.id,source.gdn.weight.id);
    assert_eq!(mixer_values(target.gdn.weight.val()),new_values);
    assert_eq!(mixer_values(target.retained.weight.val()),mixer_values(source.retained.weight.val()));
}

fn architecture_packed(name:&str,id:Option<u64>,dtype:DType,shape:[usize;2])->PackedTensor {
    let bytes=vec![0u8;shape.iter().product::<usize>()*dtype.size()];
    PackedTensor::new(name.into(),dtype,Shape::from(shape),id,Bytes::from_bytes_vec(bytes))
}

#[test]
fn architecture_import_rejects_scope_type_shape_and_identity_errors() {
    let source=vec![architecture_packed("retained.weight",Some(1),DType::F32,[1,1]),
        architecture_packed("gdn.weight",Some(2),DType::F32,[1,1])];
    let target=vec![architecture_packed("retained.weight",Some(3),DType::F32,[1,1]),
        architecture_packed("kron.weight",Some(4),DType::F32,[1,1])];
    let changes=ArchitectureParameterChanges::default();
    assert!(plan_architecture_import(source.clone(),&target,&["gdn."],&["kron."],&changes).is_ok());
    for (old,new) in [(vec![],vec!["kron."]),(vec!["gdn"],vec!["kron."]),
        (vec!["gd."],vec!["kron."]),(vec!["gdn.","gdn."],vec!["kron."]),
        (vec!["."],vec!["kron."]),(vec!["gdn."],vec!["kron"]),
        (vec!["gdn."],vec!["kron.","kron."]),(vec!["gdn."],vec!["absent."])] {
        assert!(plan_architecture_import(source.clone(),&target,&old,&new,&changes).is_err());
    }
    let mut extra=source.clone();extra.push(architecture_packed("undeclared.weight",Some(5),DType::F32,[1,1]));
    assert!(plan_architecture_import(extra,&target,&["gdn."],&["kron."],&changes).is_err());
    let mut extra=target.clone();extra.push(architecture_packed("missing.weight",Some(5),DType::F32,[1,1]));
    assert!(plan_architecture_import(source.clone(),&extra,&["gdn."],&["kron."],&changes).is_err());
    let mut missing=target.clone();missing.remove(0);
    assert!(plan_architecture_import(source.clone(),&missing,&["gdn."],&["kron."],&changes).is_err());
    for bad in [
        architecture_packed("retained.weight",Some(1),DType::F64,[1,1]),
        architecture_packed("retained.weight",Some(1),DType::I32,[1,1]),
        architecture_packed("retained.weight",Some(1),DType::F32,[2,1]),
        architecture_packed("retained.weight",None,DType::F32,[1,1]),
        architecture_packed("retained.weight",Some(2),DType::F32,[1,1]),
    ] {
        let mut invalid=source.clone();invalid[0]=bad;
        assert!(plan_architecture_import(invalid,&target,&["gdn."],&["kron."],&changes).is_err());
    }
    let mut duplicate_name=source.clone();duplicate_name.push(architecture_packed("retained.weight",Some(5),DType::F32,[1,1]));
    assert!(plan_architecture_import(duplicate_name,&target,&["gdn."],&["kron."],&changes).is_err());
    for bad_id in [None,Some(3),Some(1),Some(2)] {
        let mut invalid=target.clone();invalid[1].param_id=bad_id;
        assert!(plan_architecture_import(source.clone(),&invalid,&["gdn."],&["kron."],&changes).is_err(),
            "target missing/duplicate IDs and fresh reuse of ANY source ID must reject");
    }
    let mut renamed=target.clone();renamed[1].name="retained.weight".into();
    assert!(plan_architecture_import(source.clone(),&renamed,&["gdn."],&["retained."],&changes).is_err());
    assert!(plan_architecture_import(source,&target,&["gdn."],&["retained.","kron."],&changes).is_err(),
        "declaring a retained source tensor fresh must not silently discard it");
}

#[test]
fn architecture_import_rejects_corrupt_discarded_adam_before_filtering_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(architecture_import_rejects_corrupt_discarded_adam_before_filtering_cpu))) {return;}
    let device=Device::ndarray().autodiff();
    let mut source=MixerSource {retained:mixer_linear(&device,0.4),lazy:mixer_linear(&device,0.6),gdn:mixer_linear(&device,0.8)};
    let config=OptimizerConfig::new();let mut optimizer=adamw(&config);
    let input=Tensor::<2>::ones([1,1],&device);
    let gradients=GradientsParams::from_grads((source.retained.forward(input.clone())+source.gdn.forward(input)).sum().backward(),&source);
    source=optimizer.step(0.01,source,gradients);
    let id=source.gdn.weight.id.val();
    let root=std::env::temp_dir().join(format!("dre-mixer-invalid-adam-{}-{id}",std::process::id()));
    std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
    let path=root.join("source.bpk");optimizer.to_record().save(&path).unwrap();
    let mut target=MixerTarget {retained:mixer_linear(&device,0.0),lazy:mixer_linear(&device,0.0),
        kron:mixer_linear(&device,0.2),hola:mixer_linear(&device,0.3)};
    let plan=plan_architecture_import(source.collect(None,None,false),&target.collect(None,None,false),&["gdn."],&["kron.","hola."],&ArchitectureParameterChanges::default()).unwrap();
    let import=plan.apply(&mut target).unwrap();
    for case in ["name","rank","time","shape","dtype","id","orphan","extra_scalar","missing_moment"] {
        let reader=Reader::from_file_exact(&path).unwrap();
        let mut metadata=reader.metadata().clone();let mut scalars=reader.scalars().clone();
        let mut moments=reader.into_tensors().unwrap();
        let moment=moments.iter().position(|tensor|tensor.name==format!("{id}.momentum.moment_1")).unwrap();
        match case {
            "name"=>{metadata.insert(id.to_string(),"wrong_scope.weight".into());},
            "rank"=>{scalars.insert(format!("{id}.__rank"),1usize.into());},
            "time"=>{scalars.insert(format!("{id}.momentum.time"),0usize.into());},
            "shape"=>{moments[moment]=architecture_packed(&moments[moment].name,Some(id),DType::F32,[2,1]);},
            "dtype"=>{moments[moment]=architecture_packed(&moments[moment].name,Some(id),DType::F64,[1,1]);},
            "id"=>{moments[moment].param_id=Some(source.retained.weight.id.val());},
            "orphan"=>{metadata.insert(u64::MAX.to_string(),String::new());},
            "extra_scalar"=>{scalars.insert(format!("{id}.undeclared"),1usize.into());},
            "missing_moment"=>{moments.remove(moment);},
            _=>unreachable!(),
        }
        let invalid=root.join(format!("{case}.bpk"));let mut writer=Writer::new(moments);
        for (key,value) in metadata {writer=writer.with_metadata(&key,&value);}
        for (key,value) in scalars {writer=writer.with_scalar(&key,value);}
        writer.write_to_file(&invalid).unwrap();
        assert!(load_architecture_optimizer(&invalid,&target,&config,&root,&import).is_err(),
            "must validate discarded source GDN Adam before filtering: {case}");
    }
    target.kron.weight.id=source.gdn.weight.id;
    assert!(load_architecture_optimizer(&path,&target,&config,&root,&import).is_err(),"changed target ID must reject");
}

#[derive(Module,Debug)]
struct CoordinateSource {
    energy:burn::module::Param<Tensor<1>>,fact:Linear,
    transition:burn::module::Param<Tensor<3>>,shared_gate:Linear,unused:Linear,gdn:Linear,
}
#[derive(Module,Debug)]
struct CoordinateTarget {
    energy:burn::module::Param<Tensor<1>>,fact:Linear,
    transition:burn::module::Param<Tensor<2>>,shared_gate:Linear,kron:Linear,
}

#[test]
fn architecture_row_subsets_preserve_trained_fact_tail_energy_adam_and_next_update_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(architecture_row_subsets_preserve_trained_fact_tail_energy_adam_and_next_update_cpu))) {return;}
    use burn::module::Param;
    // Real v9 feature-coordinate formula, kept independent of the future profile's module names.
    let hidden=2;let labels=3;let old_width=hidden+3*labels+28;let dropped_row=hidden+2*labels+20;
    let kept_fact:Vec<_>=(0..old_width).filter(|&row|row!=dropped_row).collect();
    let device=Device::ndarray().autodiff();
    let fact=LinearConfig::new(old_width,512).with_bias(false).with_initializer(Initializer::Constant {value:0.5}).init(&device);
    let mut source=CoordinateSource {
        energy:Param::from_tensor(Tensor::<1>::from_data([10.0,20.0,30.0,40.0],&device)),fact,
        transition:Param::from_tensor(Tensor::<3>::full([4,2,2],0.9,&device)),
        shared_gate:LinearConfig::new(hidden,2).with_initializer(Initializer::Constant {value:0.7}).init(&device),
        unused:mixer_linear(&device,0.8),gdn:mixer_linear(&device,0.6),
    };
    let config=OptimizerConfig::new().with_weight_decay(0.01);let mut original_optimizer=adamw(&config);
    for scale in [1.0,-0.25,2.0] {
        let fact_input=Tensor::<2>::from_data(burn::tensor::TensorData::new(
            (0..old_width).map(|row|(row+1) as f32).collect::<Vec<_>>(),[1,old_width]),&device)*scale;
        let energy_gradient=Tensor::<1>::from_data([1.0,-2.0,3.0,-4.0],&device)*scale;
        let loss=(source.energy.val()*energy_gradient).sum()+source.fact.forward(fact_input).sum()
            +source.transition.val().sum()+source.shared_gate.forward(Tensor::<2>::ones([1,hidden],&device)).sum()
            +source.unused.forward(Tensor::<2>::ones([1,1],&device)).sum()
            +source.gdn.forward(Tensor::<2>::ones([1,1],&device)).sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&source);
        source=original_optimizer.step(0.01,source,gradients);
    }
    let energy_id=source.energy.id.val();let fact_id=source.fact.weight.id.val();
    let old_transition_id=source.transition.id.val();
    let root=std::env::temp_dir().join(format!("dre-coordinate-import-{}-{energy_id}",std::process::id()));
    std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
    let path=root.join("source.bpk");original_optimizer.to_record().save(&path).unwrap();
    let immutable_source=std::fs::read(&path).unwrap();let source_weights=source.collect(None,None,false);
    let mut target=CoordinateTarget {
        energy:Param::from_tensor(Tensor::<1>::zeros([3],&device)),
        fact:LinearConfig::new(old_width-1,512).with_bias(false).with_initializer(Initializer::Constant {value:0.0}).init(&device),
        transition:Param::from_tensor(Tensor::<2>::full([2,2],-0.4,&device)),
        shared_gate:LinearConfig::new(hidden,1024).with_initializer(Initializer::Constant {value:-0.5}).init(&device),
        kron:mixer_linear(&device,-0.6),
    };
    let fresh_transition_id=target.transition.id.val();let fresh_transition=mixer_values(target.transition.val());
    let changes=ArchitectureParameterChanges {
        removed_source_names:vec!["transition".into(),"shared_gate.weight".into(),"shared_gate.bias".into(),"unused.weight".into()],
        fresh_target_names:vec!["transition".into(),"shared_gate.weight".into(),"shared_gate.bias".into()],
        retained_rows:vec![
            ArchitectureRetainedRows {name:"energy".into(),source_shape:vec![4],target_shape:vec![3],kept_rows:vec![1,2,3]},
            ArchitectureRetainedRows {name:"fact.weight".into(),source_shape:vec![old_width,512],
                target_shape:vec![old_width-1,512],kept_rows:kept_fact.clone()},
        ],
    };
    let plan=plan_architecture_import(source_weights,&target.collect(None,None,false),&["gdn."],&["kron."],&changes).unwrap();
    let import=plan.apply(&mut target).unwrap();
    assert!(import.retained_parameters.is_empty());assert_eq!(import.row_subset_parameters.len(),2);
    assert_eq!(target.energy.id.val(),energy_id);assert_eq!(target.fact.weight.id.val(),fact_id);
    assert_eq!(mixer_values(target.energy.val()),mixer_values(source.energy.val())[1..]);
    assert_eq!(mixer_values(target.transition.val()),fresh_transition);
    assert_ne!(fresh_transition_id,old_transition_id);
    let old_fact=mixer_values(source.fact.weight.val());let new_fact=mixer_values(target.fact.weight.val());
    for (new_row,&old_row) in kept_fact.iter().enumerate() {
        assert_eq!(&new_fact[new_row*512..(new_row+1)*512],&old_fact[old_row*512..(old_row+1)*512]);
    }
    assert!(new_fact[(dropped_row*512)..].iter().all(|&value|value!=0.0),
        "the trained selected-label/posterior tail must be shifted intact, never v6-zero-expanded");
    let (mut optimizer,event)=load_architecture_optimizer(&path,&target,&config,&root,&import).unwrap();
    let mut retained_ids=vec![energy_id,fact_id];retained_ids.sort_unstable();
    assert_eq!(event.retained_param_ids,retained_ids);assert_eq!(event.removed_param_ids.len(),5);
    let imported_path=root.join("imported.bpk");optimizer.to_record().save(&imported_path).unwrap();
    let before=Reader::from_file_exact(&path).unwrap();let after=Reader::from_file_exact(&imported_path).unwrap();
    for (id,rows,row_bytes) in [(energy_id,vec![1,2,3],4),(fact_id,kept_fact.clone(),512*4)] {
        for suffix in ["__rank","momentum.time"] {
            let name=format!("{id}.{suffix}");assert_eq!(before.scalars()[&name],after.scalars()[&name]);
        }
        for field in ["moment_1","moment_2"] {
            let name=format!("{id}.momentum.{field}");
            let old=before.tensor_data(&name).unwrap();let new=after.tensor_data(&name).unwrap();
            assert_eq!(new.len(),rows.len()*row_bytes);
            for (new_row,&old_row) in rows.iter().enumerate() {
                assert_eq!(&new[new_row*row_bytes..(new_row+1)*row_bytes],&old[old_row*row_bytes..(old_row+1)*row_bytes]);
            }
        }
    }
    for parameter in &import.initialized_parameters {
        let id=parameter.param_id.unwrap();
        assert!(!after.metadata().contains_key(&id.to_string()),"fresh same-name circuit/gates must have no inherited state");
    }
    for parameter in &import.removed_parameters {
        assert!(!after.metadata().contains_key(&parameter.param_id.unwrap().to_string()));
    }
    // Identical retained-coordinate gradients: the dropped source coordinate gets its own
    // zero gradient, and cannot affect any surviving coordinate's elementwise Adam update.
    let source_input:Vec<_>=(0..old_width).map(|row|if row==dropped_row {0.0} else {(row+1) as f32*-0.75}).collect();
    let target_input:Vec<_>=kept_fact.iter().map(|&row|source_input[row]).collect();
    let source_loss=(source.energy.val()*Tensor::<1>::from_data([0.0,2.0,-3.0,4.0],&device)).sum()
        +source.fact.forward(Tensor::<2>::from_data(burn::tensor::TensorData::new(source_input,[1,old_width]),&device)).sum();
    let source_grad=GradientsParams::from_grads(source_loss.backward(),&source);
    let target_loss=(target.energy.val()*Tensor::<1>::from_data([2.0,-3.0,4.0],&device)).sum()
        +target.fact.forward(Tensor::<2>::from_data(burn::tensor::TensorData::new(target_input,[1,old_width-1]),&device)).sum()
        +target.transition.val().sum();
    let target_grad=GradientsParams::from_grads(target_loss.backward(),&target);
    source=original_optimizer.step(0.01,source,source_grad);
    target=optimizer.step(0.01,target,target_grad);
    assert_eq!(mixer_values(target.energy.val()),mixer_values(source.energy.val())[1..]);
    let old_fact=mixer_values(source.fact.weight.val());let new_fact=mixer_values(target.fact.weight.val());
    for (new_row,&old_row) in kept_fact.iter().enumerate() {
        assert_eq!(&new_fact[new_row*512..(new_row+1)*512],&old_fact[old_row*512..(old_row+1)*512]);
    }
    let updated_path=root.join("updated.bpk");optimizer.to_record().save(&updated_path).unwrap();
    let updated=Reader::from_file_exact(&updated_path).unwrap();
    assert_eq!(usize::try_from(updated.scalars()[&format!("{fresh_transition_id}.momentum.time")]).unwrap(),1);
    assert_eq!(usize::try_from(updated.scalars()[&format!("{energy_id}.momentum.time")]).unwrap(),4);
    assert_eq!(usize::try_from(updated.scalars()[&format!("{fact_id}.momentum.time")]).unwrap(),4);
    assert!(!updated.metadata().contains_key(&old_transition_id.to_string()));
    assert_eq!(std::fs::read(&path).unwrap(),immutable_source);
}

#[test]
fn architecture_import_rejects_nonexclusive_unused_or_invalid_row_declarations() {
    let source=vec![architecture_packed("energy.weight",Some(1),DType::F32,[4,1]),
        architecture_packed("gdn.weight",Some(2),DType::F32,[1,1]),
        architecture_packed("circuit.weight",Some(3),DType::F32,[1,1])];
    let target=vec![architecture_packed("energy.weight",Some(11),DType::F32,[3,1]),
        architecture_packed("kron.weight",Some(12),DType::F32,[1,1]),
        architecture_packed("circuit.weight",Some(13),DType::F32,[1,1])];
    let rows=ArchitectureRetainedRows {name:"energy.weight".into(),source_shape:vec![4,1],target_shape:vec![3,1],kept_rows:vec![1,2,3]};
    let changes=||ArchitectureParameterChanges {removed_source_names:vec!["circuit.weight".into()],
        fresh_target_names:vec!["circuit.weight".into()],retained_rows:vec![rows.clone()]};
    assert!(plan_architecture_import(source.clone(),&target,&["gdn."],&["kron."],&changes()).is_ok());
    for kept in [vec![3,2,1],vec![1,1,2],vec![1,2,4],vec![],vec![0,1,2,3]] {
        let mut invalid=changes();invalid.retained_rows[0].kept_rows=kept;
        assert!(plan_architecture_import(source.clone(),&target,&["gdn."],&["kron."],&invalid).is_err());
    }
    for case in ["source_shape","target_shape","rank","duplicate_rows","row_drop","row_fresh",
        "old_prefix_overlap","new_prefix_overlap","unused_drop","unused_fresh","unused_row",
        "duplicate_drop","duplicate_fresh","missing_drop","missing_fresh"] {
        let mut invalid=changes();
        match case {
            "source_shape"=>{invalid.retained_rows[0].source_shape=vec![5,1];},
            "target_shape"=>{invalid.retained_rows[0].target_shape=vec![3,2];},
            "rank"=>{invalid.retained_rows[0].target_shape=vec![3];},
            "duplicate_rows"=>{invalid.retained_rows.push(rows.clone());},
            "row_drop"=>{invalid.removed_source_names.push(rows.name.clone());},
            "row_fresh"=>{invalid.fresh_target_names.push(rows.name.clone());},
            "old_prefix_overlap"=>{invalid.removed_source_names.push("gdn.weight".into());},
            "new_prefix_overlap"=>{invalid.fresh_target_names.push("kron.weight".into());},
            "unused_drop"=>{invalid.removed_source_names.push("absent.weight".into());},
            "unused_fresh"=>{invalid.fresh_target_names.push("absent.weight".into());},
            "unused_row"=>{invalid.retained_rows[0].name="absent.weight".into();},
            "duplicate_drop"=>{invalid.removed_source_names.push("circuit.weight".into());},
            "duplicate_fresh"=>{invalid.fresh_target_names.push("circuit.weight".into());},
            "missing_drop"=>{invalid.removed_source_names.clear();},
            "missing_fresh"=>{invalid.fresh_target_names.clear();},
            _=>unreachable!(),
        }
        assert!(plan_architecture_import(source.clone(),&target,&["gdn."],&["kron."],&invalid).is_err(),"{case}");
    }
    let mut reused=target.clone();reused[2].param_id=Some(3);
    assert!(plan_architecture_import(source.clone(),&reused,&["gdn."],&["kron."],&changes()).is_err());
    for dtype in [DType::F64,DType::I32] {
        let mut wrong_source=source.clone();wrong_source[0]=architecture_packed("energy.weight",Some(1),dtype,[4,1]);
        let mut wrong_target=target.clone();wrong_target[0]=architecture_packed("energy.weight",Some(11),dtype,[3,1]);
        assert!(plan_architecture_import(wrong_source,&wrong_target,&["gdn."],&["kron."],&changes()).is_err());
    }
}
