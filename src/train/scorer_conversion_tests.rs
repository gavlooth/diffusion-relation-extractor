use super::*;
use burn::prelude::*;
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::Writer;
use super::super::checkpoint_bundle::{TokenizerFiles, load_bundle};
use super::super::production_checkpoint::{ResumeState, RESUME_FILE, production_optimizer, save_production_bundle};
use super::super::production_packing::{MicrobatchLimits, PACKING_POLICY};
struct Root(std::path::PathBuf);
impl Root {fn new()->Self {let path=std::env::temp_dir().join(format!("dre-scorer-migration-{}",ParamId::new().val()));std::fs::create_dir(&path).unwrap();Self(path)}}
impl Drop for Root {fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}
fn historical_config(config:&RelationExtractorConfig)->Value {
    let mut value=serde_json::to_value(config).unwrap();value["learned_output_policy"]=SOURCE_OUTPUT_POLICY.into();
    let train=value["train"].as_object_mut().unwrap();
    train.insert("joint_weighting_policy".into(),SOURCE_OBJECTIVE_POLICY.into());
    let weight=train.remove("candidate_score_loss_weight").unwrap();train.insert("tuple_ranking_loss_weight".into(),weight);value
}
fn write_manifest(dir:&Path,manifest:&BundleManifest){std::fs::write(dir.join(MANIFEST_FILE),serde_json::to_vec_pretty(manifest).unwrap()).unwrap();}
fn fixture(root:&Path)->std::path::PathBuf {
    let (tokenizer,_)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new(tokenizer.model_file_name(),tokenizer.config.model_sha256.clone(),tokenizer.config.vocab_size),crate::OntologyConfig::synthetic());
    config.encoder.embedding.embedding_dim=4;
    config.encoder.backbone.lngram=config.encoder.backbone.lngram.clone().with_routes(1).with_bits_per_route(1).with_memory_dim(1).with_orders(vec![2]);
    config.encoder.backbone.swiglu.d_ff=8;config.denoiser.graph_hidden=8;config.denoiser.circuit_states=2;
    config.span_prior.scorer_width=8;config.span_prior.width_embedding=2;config.span_prior.feedforward_hidden=8;
    config.train.freeze_encoder=false;config.train.candidate_score_loss_weight=0.375;
    let device=Device::ndarray().autodiff();device.seed(17);
    let mut model=config.init(&device).unwrap();let mut optimizer=production_optimizer(&config.train.optimizer);
    for _ in 0..3 {let mut gradients=burn::optim::GradientsParams::new();gradients.register(model.denoiser.field_gates.id,Tensor::<1>::ones([9],&device));model=optimizer.step(0.01,model,gradients);}
    let state=ResumeState {version:1,next_step:579,total_steps:10000,elapsed_seconds:1234.1234567890124,
        consumed_tokens:9_007_199_254_740_997,rng_seed:u64::MAX-123,accumulation:1,batch_documents:1,batch_tokens:0,
        packing:MicrobatchLimits{row_tokens:256,row_slots:256,max_padded_tokens:256,max_padded_slots:256,length_bucket:32,max_document_tokens:512},
        packing_policy:PACKING_POLICY.into(),best_f1:Some(0.25),latest_f1:Some(0.125),loader:json!({"rng":u64::MAX-41,"next_sequence":9007199254740997u64}),
        validation_identity:"fixed-native-54".into(),validation_per_shard:2,recorded_options:json!({"seed":u64::MAX-123,"freeze_encoder":false}),
        tensor_transfer:Some(json!({"source_param_id":u64::MAX-1})),nonfinite_gradient_retries:1,nonfinite_gradient_failures:0,failed_batch:None};
    save_production_bundle(root,"latest",&model,&config,&tokenizer,&optimizer,&state).unwrap();
    let source=root.join("latest");let mut manifest=verified_closed_bundle(&source).unwrap();
    let tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let mut tensors:Vec<_>=tensors.into_iter().filter(|tensor|!SCORE_NAMES.contains(&tensor.name.as_str())).map(|tensor|{
        let hidden=config.denoiser.hidden;let bytes=tensor.to_bytes().unwrap();
        if tensor.name=="denoiser.tuple_input.weight" {
            return PackedTensor::new(tensor.name.clone(),tensor.dtype,burn::tensor::Shape::new([5*hidden+8,hidden]),tensor.param_id,
                burn::tensor::Bytes::from_elems(bytes[..bytes.len()-4*hidden].to_vec()));
        }
        if tensor.name=="denoiser.feedback_context_output.weight" || tensor.name=="denoiser.feedback_context_output.bias" {
            let mut expanded=Vec::new();
            for row in bytes.chunks_exact(36) {expanded.extend_from_slice(row);expanded.extend_from_slice(&[0;4]);}
            let shape=if tensor.name.ends_with(".weight") {vec![32,10]}else{vec![10]};
            return PackedTensor::new(tensor.name.clone(),tensor.dtype,burn::tensor::Shape::from(shape),tensor.param_id,
                burn::tensor::Bytes::from_elems(expanded));
        }
        tensor
    }).collect();
    for (name,shape) in [
        ("denoiser.tuple_output.weight",vec![config.denoiser.hidden,config.denoiser.hidden]),
        ("denoiser.tuple_output.bias",vec![config.denoiser.hidden]),
        ("denoiser.chosen_gate",vec![1]),
    ] {tensors.push(PackedTensor::new(name.into(),burn::tensor::DType::F32,burn::tensor::Shape::from(shape.clone()),Some(ParamId::new().val()),
        burn::tensor::Bytes::from_elems(vec![0.0f32;shape.iter().product()])));}
    Writer::new(tensors).write_to_file(source.join(WEIGHTS_FILE)).unwrap();
    std::fs::write(source.join(CONFIG_FILE),serde_json::to_vec_pretty(&historical_config(&config)).unwrap()).unwrap();
    manifest.ablation_switches.insert("learned_output_policy".into(),SOURCE_OUTPUT_POLICY.into());
    manifest.ablation_switches.insert("feedback_policy".into(),SOURCE_FEEDBACK_POLICY.into());
    manifest.ablation_switches.insert("joint_weighting_policy".into(),serde_json::to_string(SOURCE_OBJECTIVE_POLICY).unwrap());
    manifest.ablation_switches.remove("candidate_selection_policy");manifest.ablation_switches.insert("terminal_decision_policy".into(),SOURCE_SELECTION_POLICY.into());
    for entry in &mut manifest.files {entry.sha256=checksum(&source.join(&entry.file)).unwrap();}write_manifest(&source,&manifest);source
}
#[test]
fn scorer_migration_preserves_every_old_identity_optimizer_rng_and_unfrozen_encoder_cpu(){
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("shared");
    let original=verified_closed_bundle(&source).unwrap();let original_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
    assert!(load_bundle(&source,&Device::ndarray()).is_err(),"old checkpoints never silently initialize score outputs");
    let migrated=migrate_triplet_scorer(&source,&target).unwrap();
    assert_eq!(std::fs::read(source.join(MANIFEST_FILE)).unwrap(),original_manifest);
    for entry in &original.files {if !matches!(entry.file.as_str(),CONFIG_FILE|WEIGHTS_FILE|OPTIMIZER_FILE){assert_eq!(std::fs::read(source.join(&entry.file)).unwrap(),std::fs::read(target.join(&entry.file)).unwrap(),"{} must remain byte-identical",entry.file);}}
    assert!(!migrated.ablation_switches.contains_key("terminal_decision_policy"));
    assert!(!migrated.ablation_switches.contains_key("candidate_selection_policy"),"resume resets historical selection scores");
    let device=Device::ndarray().autodiff();let mut loaded=load_bundle(&target,&device).unwrap();assert!(!loaded.config.train.freeze_encoder);
    assert_eq!(loaded.config.train.candidate_score_loss_weight,0.375);
    let before=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let after=loaded.model.collect(None,None,false);assert_eq!(after.len()+1,before.len());
    let old_ids:BTreeSet<_>=before.iter().map(|tensor|tensor.param_id.unwrap()).collect();
    for old in &before {
        if matches!(old.name.as_str(),"denoiser.tuple_output.weight"|"denoiser.tuple_output.bias"|"denoiser.chosen_gate") {
            assert!(!after.iter().any(|tensor|tensor.name==old.name));continue;
        }
        let new=after.iter().find(|tensor|tensor.name==old.name).unwrap();assert_eq!(old.param_id,new.param_id);assert_eq!(old.dtype,new.dtype);
        if old.name=="denoiser.tuple_input.weight" {
            assert_eq!(new.shape[0],old.shape[0]+1);assert_eq!(new.shape[1],old.shape[1]);
            let old_bytes=old.to_bytes().unwrap();let new_bytes=new.to_bytes().unwrap();
            assert_eq!(old_bytes[..],new_bytes[..old_bytes.len()]);assert!(new_bytes[old_bytes.len()..].iter().all(|&byte|byte==0));
        } else if old.name.starts_with("denoiser.feedback_context_output.") {
            let old_bytes=old.to_bytes().unwrap();let new_bytes=new.to_bytes().unwrap();
            let expected:Vec<_>=old_bytes.chunks_exact(40).flat_map(|row|row[..36].iter().copied()).collect();
            assert_eq!(new_bytes[..],expected[..]);assert_eq!(*new.shape.last().unwrap(),9);
        } else {assert_eq!(old.shape,new.shape);assert_eq!(old.to_bytes().unwrap(),new.to_bytes().unwrap());}
    }
    let moments=Reader::from_file_exact(target.join(OPTIMIZER_FILE)).unwrap();
    for name in SCORE_NAMES {let score=after.iter().find(|tensor|tensor.name==name).unwrap();assert!(!old_ids.contains(&score.param_id.unwrap()));assert!(!moments.metadata().contains_key(&score.param_id.unwrap().to_string()));assert!(score.to_bytes().unwrap().iter().all(|&byte|byte==0));}
    let resumed=read_resume(&target).unwrap();assert_eq!(resumed.rng_seed,u64::MAX-123);assert_eq!(resumed.consumed_tokens,9_007_199_254_740_997);
    assert_eq!(resumed.loader["rng"].as_u64(),Some(u64::MAX-41));assert_eq!(resumed.next_step,579);
    assert_eq!(std::fs::read(source.join(RESUME_FILE)).unwrap(),std::fs::read(target.join(RESUME_FILE)).unwrap());
    assert!(migrate_triplet_scorer(&source,&target).is_err());assert!(migrate_triplet_scorer(&target,&root.0.join("again")).is_err());
    let old_id=loaded.model.denoiser.field_gates.id;
    let fresh_id=loaded.model.denoiser.scoring_output.weight.id;
    let mut optimizer=production_optimizer(&loaded.config.train.optimizer).load(target.join(OPTIMIZER_FILE)).unwrap();
    let mut gradients=burn::optim::GradientsParams::new();
    gradients.register(old_id,Tensor::<1>::ones([9],&device));
    gradients.register(fresh_id,Tensor::<2>::ones([loaded.config.denoiser.hidden,1],&device));
    loaded.model=optimizer.step(loaded.config.train.optimizer.learning_rate,loaded.model,gradients);
    let after_step=Reader::from_bytes(optimizer.into_bytes().unwrap()).unwrap();
    let time=|id|usize::try_from(*after_step.scalars().get(&format!("{id}.momentum.time")).unwrap()).unwrap();
    assert_eq!(time(old_id.val()),4,"retained Adam local time continues");
    assert_eq!(time(fresh_id.val()),1,"new scorer starts lazy Adam at its first gradient");
    assert!(loaded.model.denoiser.scoring_output.weight.val().into_data().try_to_vec_as::<f32>().unwrap().iter().any(|&value|value!=0.0));
}
#[test]
fn scorer_config_migration_rejects_wrong_identity_partial_and_undeclared_configs(){
    let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("fixture.model".into(),"0".repeat(64),32),crate::OntologyConfig::synthetic());
    let value=historical_config(&config);assert!(converted_config(value.clone()).is_ok());
    for (pointer,replacement) in [("/model",json!("other")),("/learned_output_policy",json!(LEARNED_OUTPUT_POLICY)),("/train/tuple_ranking_loss_weight",json!(-1.0)),("/local_attention_radius",json!(128))] {let mut bad=value.clone();*bad.pointer_mut(pointer).unwrap()=replacement;assert!(converted_config(bad).is_err());}
    let mut bad=value.clone();bad["train"]["candidate_score_loss_weight"]=json!(0.1);assert!(converted_config(bad).is_err());
    let mut bad=value;bad["undeclared_runtime_mode"]=json!(true);assert!(converted_config(bad).is_err());
}
#[test]
fn scorer_inventory_rejects_partial_scorer_missing_old_tensor_shape_and_duplicate_ids_cpu(){
    use burn::nn::{Initializer,Linear,LinearConfig};
    #[derive(Module,Debug)]struct Head {tuple_output:Linear,scoring_output:Linear}
    #[derive(Module,Debug)]struct Model {denoiser:Head}
    let device=Device::ndarray();let model=Model{denoiser:Head{tuple_output:LinearConfig::new(2,2).init(&device),scoring_output:LinearConfig::new(2,1).with_initializer(Initializer::Zeros).init(&device)}};
    let tensors=model.collect(None,None,false);let target=dre_encoder::parameter_shapes(&model);
    let source:Vec<_>=tensors.iter().filter(|tensor|!SCORE_NAMES.contains(&tensor.name.as_str())).cloned().collect();
    assert!(extend_tensors(source.clone(),target.clone()).is_ok());
    let mut partial=source.clone();partial.push(tensors.iter().find(|tensor|tensor.name==SCORE_NAMES[0]).unwrap().clone());assert!(extend_tensors(partial,target.clone()).is_err());
    assert!(extend_tensors(source[..1].to_vec(),target.clone()).is_err());
    let mut duplicate=source.clone();duplicate[1].param_id=duplicate[0].param_id;assert!(extend_tensors(duplicate,target.clone()).is_err());
    let mut bad_shape=source.clone();bad_shape[0].shape=burn::tensor::Shape::new([1,4]);assert!(extend_tensors(bad_shape,target.clone()).is_err());
    let mut wrong=source;wrong[0].name="other.weight".into();assert!(extend_tensors(wrong,target).is_err());
}
#[test]
fn scorer_migration_rejects_nonregular_untracked_and_changed_source_without_output_cpu(){
    let root=Root::new();let source=fixture(&root.0);let target=root.0.join("rejected");
    std::fs::write(source.join("untracked"),b"x").unwrap();assert!(migrate_triplet_scorer(&source,&target).is_err());assert!(!target.exists());std::fs::remove_file(source.join("untracked")).unwrap();
    std::os::unix::fs::symlink(source.join(CONFIG_FILE),source.join("link")).unwrap();assert!(migrate_triplet_scorer(&source,&target).is_err());assert!(!target.exists());std::fs::remove_file(source.join("link")).unwrap();
    std::fs::write(source.join(OPTIMIZER_FILE),b"corrupted").unwrap();assert!(migrate_triplet_scorer(&source,&target).is_err());assert!(!target.exists());
}
