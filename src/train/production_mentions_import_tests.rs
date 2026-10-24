//! A4 step-8700 import checks compare original bytes, parameter identities and Adam records.
use super::*;
use burn::module::{Param,ParamId};
use burn::nn::{Embedding,EmbeddingConfig,Linear,LinearConfig};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::store::burn_pack::Scalar;
use super::super::checkpoint_bundle::{BundleManifest,FileChecksum,TokenizerFiles,TOKENIZER_CONFIG_FILE,checksum,load_bundle};

#[test]
fn a5_embedding_extension_copies_last_weight_row_and_zeros_only_new_moments() {
    let bytes:Vec<_>=(0..24u32).flat_map(|index|(0x80000000u32+index).to_le_bytes()).collect();
    let tensor=PackedTensor::new("embedding".into(),DType::F32,vec![8,3],Some(73),Bytes::from_bytes_vec(bytes.clone()));
    let extension=ExtendedEmbedding {name:"embedding".into(),param_id:73,source_shape:vec![8,3],shape:vec![10,3],copied_row:7};
    let weights=extend_embedding_tensor(tensor.clone(),&extension,true).unwrap().to_bytes().unwrap();
    assert_eq!(&weights[..bytes.len()],bytes.as_slice());
    assert_eq!(&weights[bytes.len()..bytes.len()+12],&bytes[bytes.len()-12..]);
    assert_eq!(&weights[bytes.len()+12..],&bytes[bytes.len()-12..]);
    let moments=extend_embedding_tensor(tensor.clone(),&extension,false).unwrap().to_bytes().unwrap();
    assert_eq!(&moments[..bytes.len()],bytes.as_slice());assert!(moments[bytes.len()..].iter().all(|&byte|byte==0));
    let mut invalid=extension;invalid.source_shape=vec![7,3];assert!(extend_embedding_tensor(tensor,&invalid,true).is_err());
}

#[derive(Module,Debug)]
struct EmbeddingProbe {encoder:Vec<Linear>,step_embedding:Embedding}

#[test]
fn a5_optimizer_remaps_names_and_extends_one_embedding_without_changing_time() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(a5_optimizer_remaps_names_and_extends_one_embedding_without_changing_time))) {return;}
    let device=Device::ndarray().autodiff();let config=OptimizerConfig::new();
    let mut model=EmbeddingProbe {encoder:vec![LinearConfig::new(2,2).init(&device)],step_embedding:EmbeddingConfig::new(8,3).init(&device)};
    let mut optimizer=adamw(&config);
    for _ in 0..2 {
        let loss=model.encoder[0].weight.val().sum()+model.step_embedding.weight.val().square().sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&model);model=optimizer.step(0.001,model,gradients);
    }
    let root=std::env::temp_dir().join(format!("dre-codpula-adam-{}-{}",std::process::id(),ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
    let source=root.join("source.bpk");optimizer.to_record().save(&source).unwrap();
    let extensions=vec![ExtendedEmbedding {name:"step_embedding.weight".into(),param_id:model.step_embedding.weight.id.val(),
        source_shape:vec![8,3],shape:vec![10,3],copied_row:7}];
    let old=model.step_embedding.weight.val();let row=old.clone().slice([7..8,0..3]);
    model.step_embedding.weight=Param::initialized(model.step_embedding.weight.id,Tensor::cat(vec![old,row.clone(),row],0).detach()).set_require_grad(true);
    let moved_id=model.encoder[0].weight.id.val();model.encoder.insert(0,LinearConfig::new(2,2).init(&device));
    let renamed=BTreeMap::from([(moved_id,("encoder.0.weight".into(),"encoder.1.weight".into()))]);
    let (mut imported,event)=load_optimizer_with_changes(&source,&model,&config,&root,&extensions,&renamed).unwrap();
    assert!(event.removed_param_ids.is_empty());assert_eq!(event.newly_initialized_states,0);
    let destination=root.join("destination.bpk");imported.to_record().save(&destination).unwrap();
    let old=Reader::from_file_exact(&source).unwrap();let new=Reader::from_file_exact(&destination).unwrap();
    assert_eq!(old.scalars(),new.scalars());
    for name in old.tensor_names() {
        let before=old.tensor_data(name).unwrap();let after=new.tensor_data(name).unwrap();
        assert_eq!(&after[..before.len()],before.as_slice());
        if record_id(name).unwrap()==extensions[0].param_id {assert!(after[before.len()..].iter().all(|&byte|byte==0));}
        else {assert_eq!(after,before);}
    }
    let gradients=GradientsParams::from_grads(model.step_embedding.weight.val().sum().backward(),&model);
    let _model=imported.step(0.001,model,gradients);
    let updated=root.join("updated.bpk");imported.to_record().save(&updated).unwrap();
    assert_eq!(usize::try_from(Reader::from_file_exact(updated).unwrap().scalars()[&format!("{}.momentum.time",extensions[0].param_id)]).unwrap(),3);
}

fn training_shard(root:&Path)->super::super::production_data::Shard {
    let path=root.join("prepared/redocred/en/train.jsonl");std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let record=serde_json::json!({"id":"a5-training-fixture","text":"Alice met Bob in Paris.",
        "entities":[{"id":0,"mentions":[{"start":0,"end":5,"text":"Alice"}],"entity_type":"person","source_id":null},
            {"id":1,"mentions":[{"start":10,"end":13,"text":"Bob"}],"entity_type":"person","source_id":null}],
        "relations":[],"language":"en","source":"redocred","split":"train","licence":"fixture",
        "annotation_quality":"human","text_origin":"fixture","source_id":null,"source_title":null,"converter_version":"fixture"});
    std::fs::write(&path,format!("{record}\n")).unwrap();
    super::super::production_data::Shard {source:"redocred".into(),language:"en".into(),records:1,
        bytes:std::fs::metadata(&path).unwrap().len(),sha256:checksum(&path).unwrap(),path}
}

fn refresh_member(dir:&Path,name:&str) {
    let path=dir.join(MANIFEST_FILE);let mut manifest:BundleManifest=serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest.files.iter_mut().find(|member|member.file==name).unwrap().sha256=checksum(&dir.join(name)).unwrap();
    std::fs::write(path,serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
}

/// Materialize the exact historical source inventory as data, never as a runnable retired model.
fn write_a4_source(root:&Path,config:&RelationExtractorConfig,model:&crate::RelationExtractor,files:&TokenizerFiles,
    optimizer:&ModuleOptimizer,state:&ResumeState)->PathBuf {
    let source=root.join("source-step8700");std::fs::create_dir(&source).unwrap();
    let headers=a4_source_headers(model,config.denoiser.hidden,config.denoiser.labels);
    let mut tensors:Vec<_>=model.collect(None,None,false).into_iter().filter(|tensor|!reinitialized_a4_parameter(&tensor.name)).collect();
    for (name,(shape,dtype)) in &headers {
        if removed_a4_parameter(name)||reinitialized_a4_parameter(name) {
            let elements=shape.iter().product::<usize>();
            let bytes=(0..elements).flat_map(|index|((index%13) as f32*0.001).to_le_bytes()).collect();
            tensors.push(PackedTensor::new(name.clone(),*dtype,shape.clone(),Some(ParamId::new().val()),Bytes::from_bytes_vec(bytes)));
        }
    }
    let source_ids:BTreeMap<_,_>=tensors.iter().map(|tensor|(tensor.param_id.unwrap(),tensor.name.clone())).collect();
    let retired:Vec<_>=["refinement_decider.round_embedding.weight","denoiser.retained_markers","denoiser.joint_circuit.relation_table"]
        .into_iter().map(|name|tensors.iter().find(|tensor|tensor.name==name).unwrap().clone()).collect();
    Writer::new(tensors).write_to_file(source.join(WEIGHTS_FILE)).unwrap();
    let original=root.join("native-adam.bpk");optimizer.to_record().save(&original).unwrap();
    let reader=Reader::from_file_exact(original).unwrap();let mut metadata=reader.metadata().clone();let mut scalars=reader.scalars().clone();
    let mut moments=reader.into_tensors().unwrap();
    for (id,name) in &mut metadata {if !name.is_empty() {*name=source_ids[&id.parse::<u64>().unwrap()].clone();}}
    for tensor in retired {
        let id=tensor.param_id.unwrap();metadata.insert(id.to_string(),tensor.name);
        scalars.insert(format!("{id}.__rank"),Scalar::UInt(tensor.shape.len() as u64));
        scalars.insert(format!("{id}.momentum.time"),Scalar::UInt(7));
        for field in ["moment_1","moment_2"] {
            moments.push(PackedTensor::new(format!("{id}.momentum.{field}"),DType::F32,tensor.shape.clone(),Some(id),
                Bytes::from_bytes_vec(vec![0;4*tensor.shape.iter().product::<usize>()])));
        }
    }
    let mut writer=Writer::new(moments);
    for (name,value) in metadata {writer=writer.with_metadata(&name,&value);}
    for (name,value) in scalars {writer=writer.with_scalar(&name,value);}
    writer.write_to_file(source.join(OPTIMIZER_FILE)).unwrap();
    std::fs::write(source.join(CONFIG_FILE),serde_json::to_vec_pretty(&super::refinement_import_tests::source_config(config)).unwrap()).unwrap();
    std::fs::write(source.join(RESUME_FILE),serde_json::to_vec_pretty(state).unwrap()).unwrap();
    std::fs::write(source.join(files.model_file_name()),&files.model_bytes).unwrap();
    let tokenizer_config=dre_text::TokenizerConfig {model_file:files.model_file_name(),..files.config.clone()};
    std::fs::write(source.join(TOKENIZER_CONFIG_FILE),tokenizer_config.to_json()).unwrap();
    std::fs::write(source.join("calibration.json"),b"historical calibration checksummed but never reused").unwrap();
    let mut manifest=super::refinement_import_tests::source_manifest(&super::refinement_import_tests::source_config(config));
    manifest.optimizer_steps=state.next_step;
    let tokenizer_name=files.model_file_name();
    manifest.files=[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,TOKENIZER_CONFIG_FILE,
        tokenizer_name.as_str(),"calibration.json"].into_iter().map(|name|FileChecksum {file:name.into(),sha256:checksum(&source.join(name)).unwrap()}).collect();
    std::fs::write(source.join(MANIFEST_FILE),serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();source
}

#[test]
fn fresh_step8700_import_preserves_compatible_bytes_and_discards_old_circuit_and_controller_states() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(fresh_step8700_import_preserves_compatible_bytes_and_discards_old_circuit_and_controller_states))) {return;}
    let device=Device::ndarray().autodiff();device.seed(511);
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=super::refinement_import_tests::fixture_config(&files,&tokenizer);
    let mut model=config.init(&device).unwrap();let mut optimizer=adamw(&config.train.optimizer);
    let loss=model.encoder.embedding.projection.weight.val().sum()+model.denoiser.step_embedding.weight.val().square().sum()
        +model.denoiser.pointer_head.subject_start_byte_query.weight.val().sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&model);model=optimizer.step(0.001,model,gradients);
    let root=std::env::temp_dir().join(format!("dre-codpula-import-{}-{}",std::process::id(),ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();let _cleanup=ImportScratch(root.clone());
    let mut state=super::refinement_import_tests::resume_state();state.loader["shards"]=serde_json::to_value([training_shard(&root)]).unwrap();
    let source=write_a4_source(&root,&config,&model,&files,&optimizer,&state);
    let original:BTreeMap<_,_>=std::fs::read_dir(&source).unwrap().map(|entry|{let path=entry.unwrap().path();(path.clone(),checksum(&path).unwrap())}).collect();
    let output=root.join("new-a5");let report=import_v4_bundle(&source,&output,&device).unwrap();
    assert_eq!(report.next_step,8700);assert_eq!(report.consumed_tokens,state.consumed_tokens);
    assert_eq!(report.source_manifest_sha256,original[&source.join(MANIFEST_FILE)]);
    assert_eq!(report.model.model,crate::config::A5_MODEL);assert_eq!(report.model.learned_output_policy,crate::config::LEARNED_OUTPUT_POLICY);
    assert_eq!((report.source_circuit_states,report.circuit_states),(32,64));
    assert_eq!(report.joint_weighting_policy,crate::config::JOINT_WEIGHTING_POLICY);
    assert_eq!(report.extended_embeddings.len(),1);assert_eq!(report.extended_embeddings[0].name,"denoiser.step_embedding.weight");
    assert!(report.removed_parameters.iter().any(|tensor|tensor.name.starts_with("refinement_decider.")));
    assert!(report.removed_parameters.iter().any(|tensor|tensor.name=="denoiser.retained_markers"));
    assert!(!report.reinitialized_circuit_parameters.is_empty());assert!(!report.model.calibration_reused);
    let loaded=load_bundle(&output.join("latest"),&device).unwrap();assert!(loaded.config.is_a5());
    assert_eq!(loaded.config.denoiser.circuit_states,64);assert_eq!(loaded.config.schedule().steps,10);
    assert!(!output.join("latest/calibration.json").exists());assert!(report.loader_preserved&&report.resume_preserved&&report.schedule_preserved);
    let mut resumed=read_resume(&output.join("latest")).unwrap();resumed.validate_a5_learning_rate(&loaded.config).unwrap();
    let appended=resumed.schedule_changes.pop().unwrap();assert_eq!(appended.token_learning_rate.unwrap().start_consumed_tokens,state.consumed_tokens);
    assert_eq!(serde_json::to_value(resumed).unwrap(),serde_json::to_value(&state).unwrap());
    let destination: BTreeMap<_,_>=Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap()
        .into_iter().map(|tensor|(tensor.name.clone(),tensor)).collect();
    let source_tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    let source_ids:BTreeSet<_>=source_tensors.iter().filter_map(|tensor|tensor.param_id).collect();
    let renamed:BTreeMap<_,_>=report.remapped_parameters.iter().map(|parameter|(parameter.source_name.as_str(),parameter.name.as_str())).collect();
    for tensor in source_tensors {
        if removed_a4_parameter(&tensor.name)||reinitialized_a4_parameter(&tensor.name) {
            assert!(destination.values().all(|new|new.param_id!=tensor.param_id));continue;
        }
        let name=renamed.get(tensor.name.as_str()).copied().unwrap_or(&tensor.name).to_owned();let new=&destination[&name];
        assert_eq!(new.param_id,tensor.param_id);assert_eq!(new.dtype,tensor.dtype);
        let expected=if tensor.name=="denoiser.step_embedding.weight" {extend_embedding_tensor(tensor,&report.extended_embeddings[0],true).unwrap()}
            else {tensor};
        assert_eq!(new.shape,expected.shape);assert_eq!(new.to_bytes().unwrap(),expected.to_bytes().unwrap(),"{name}");
    }
    let new_adam=Reader::from_file_exact(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    let old_adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let removed_ids:BTreeSet<_>=report.model.source_unused_tensors.iter().filter_map(|tensor|tensor.param_id).collect();
    assert_eq!(report.optimizer.removed_param_ids.len(),3);
    for id in &report.optimizer.removed_param_ids {assert!(removed_ids.contains(id));assert!(!new_adam.metadata().contains_key(&id.to_string()));}
    for (key,value) in old_adam.scalars() {if !removed_ids.contains(&record_id(key).unwrap()) {assert_eq!(new_adam.scalars().get(key),Some(value));}}
    for tensor in old_adam.into_tensors().unwrap() {
        if removed_ids.contains(&record_id(&tensor.name).unwrap()) {continue;}
        let expected=if record_id(&tensor.name).unwrap()==report.extended_embeddings[0].param_id {
            extend_embedding_tensor(tensor.clone(),&report.extended_embeddings[0],false).unwrap().to_bytes().unwrap()
        } else {tensor.to_bytes().unwrap()};
        assert_eq!(new_adam.tensor_data(&tensor.name).unwrap().as_slice(),&expected[..]);
    }
    for parameter in &report.initialized_parameters {
        let id=parameter.tensor.param_id.unwrap();assert!(!source_ids.contains(&id));assert!(!new_adam.metadata().contains_key(&id.to_string()));
    }
    let names=loaded.model.collect(None,None,false);assert!(names.iter().all(|tensor|!removed_a4_parameter(&tensor.name)));
    assert_eq!(loaded.model.parameter_inventory().joint_circuit,64*(5+9*512+4*64+10));
    for (path,hash) in original {assert_eq!(checksum(&path).unwrap(),hash,"immutable source {}",path.display());}
    assert!(import_v4_bundle(&source,&output,&device).is_err());
    let mut wrong=state.clone();wrong.next_step=8701;std::fs::write(source.join(RESUME_FILE),serde_json::to_vec(&wrong).unwrap()).unwrap();
    refresh_member(&source,RESUME_FILE);
    let rejected=root.join("wrong-step");assert!(import_v4_bundle(&source,&rejected,&device).unwrap_err().to_string().contains("8700"));assert!(!rejected.exists());
    std::fs::write(source.join(RESUME_FILE),serde_json::to_vec(&state).unwrap()).unwrap();refresh_member(&source,RESUME_FILE);
    let mut pending=state.clone();pending.nonfinite_gradient_batch=Some(super::super::production_checkpoint::NonfiniteGradientBatch {
        step:8700,batch_hash:"pending".into(),failed_attempts:1,plan_identity:None,quantity:super::super::production_checkpoint::NonfiniteQuantity::Gradient});
    std::fs::write(source.join(RESUME_FILE),serde_json::to_vec(&pending).unwrap()).unwrap();refresh_member(&source,RESUME_FILE);
    let rejected=root.join("pending-nonfinite");assert!(import_v4_bundle(&source,&rejected,&device).unwrap_err().to_string().contains("pending"));assert!(!rejected.exists());
    std::fs::write(source.join(RESUME_FILE),serde_json::to_vec(&state).unwrap()).unwrap();refresh_member(&source,RESUME_FILE);
    std::fs::write(source.join("calibration.json"),b"corrupted calibration").unwrap();
    let rejected=root.join("bad-calibration");assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Checksum {..})));assert!(!rejected.exists());
}
