// A4-to-A5 import checks preserve raw records, not only numerical weight equality.
use super::*;
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::prelude::*;

#[test]
fn a5_embedding_extension_copies_last_weight_row_and_zeros_only_new_moments() {
    let bytes:Vec<_>=(0..24u32).flat_map(|index| (0x80000000u32+index).to_le_bytes()).collect();
    let tensor=PackedTensor::new("embedding".into(),DType::F32,vec![8,3],Some(73),Bytes::from_bytes_vec(bytes.clone()));
    let extension=ExtendedEmbedding {name:"embedding".into(),param_id:73,
        source_shape:vec![8,3],shape:vec![10,3],copied_row:7};
    let weights=extend_embedding_tensor(tensor.clone(),&extension,true).unwrap();
    let weights=weights.to_bytes().unwrap();
    assert_eq!(&weights[..bytes.len()],bytes.as_slice(),"including negative-zero bits");
    assert_eq!(&weights[bytes.len()..bytes.len()+12],&bytes[bytes.len()-12..]);
    assert_eq!(&weights[bytes.len()+12..],&bytes[bytes.len()-12..]);
    let moments=extend_embedding_tensor(tensor.clone(),&extension,false).unwrap();
    let moments=moments.to_bytes().unwrap();
    assert_eq!(&moments[..bytes.len()],bytes.as_slice());
    assert!(moments[bytes.len()..].iter().all(|&byte|byte==0));
    let mut invalid=extension;invalid.source_shape=vec![7,3];
    assert!(extend_embedding_tensor(tensor,&invalid,true).is_err());
}

#[derive(Module,Debug)]
struct EmbeddingProbe {encoder:Vec<Linear>,step_embedding:Embedding,round_embedding:Embedding}

#[test]
fn a5_optimizer_remaps_names_and_extends_both_moments_without_changing_time() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(a5_optimizer_remaps_names_and_extends_both_moments_without_changing_time))) {return;}
    assert_eq!(Device::default(),Device::ndarray());
    let device=Device::ndarray().autodiff();
    let mut model=EmbeddingProbe {encoder:vec![LinearConfig::new(2,2).init(&device)],
        step_embedding:EmbeddingConfig::new(8,3).init(&device),round_embedding:EmbeddingConfig::new(8,3).init(&device)};
    let config=OptimizerConfig::new();
    let mut optimizer=adamw(&config);
    for _ in 0..2 {
        let loss=model.encoder[0].weight.val().sum()+model.step_embedding.weight.val().square().sum()
            +model.round_embedding.weight.val().square().sum();
        let gradients=GradientsParams::from_grads(loss.backward(),&model);
        model=optimizer.step(0.001,model,gradients);
    }
    let root=std::env::temp_dir().join(format!("dre-a5-adam-{}-{}",std::process::id(),model.step_embedding.weight.id.val()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup=ImportScratch(root.clone());
    let original=root.join("original.bpk");optimizer.to_record().save(&original).unwrap();
    let source_names:BTreeMap<_,_>=model.collect(None,None,false).into_iter()
        .map(|tensor|(tensor.param_id.unwrap(),tensor.name)).collect();
    // Exercise nonempty optimizer names: Burn's native record may otherwise leave these blank.
    let reader=Reader::from_file_exact(&original).unwrap();
    let scalars=reader.scalars().clone();
    let mut writer=Writer::new(reader.into_tensors().unwrap());
    for (id,name) in &source_names {
        if scalars.contains_key(&format!("{id}.momentum.time")) {writer=writer.with_metadata(&id.to_string(),name);}
    }
    for (name,value) in scalars {writer=writer.with_scalar(&name,value);}
    let source=root.join("source.bpk");writer.write_to_file(&source).unwrap();
    let extensions=vec![
        ExtendedEmbedding {name:"step_embedding.weight".into(),param_id:model.step_embedding.weight.id.val(),source_shape:vec![8,3],shape:vec![10,3],copied_row:7},
        ExtendedEmbedding {name:"round_embedding.weight".into(),param_id:model.round_embedding.weight.id.val(),source_shape:vec![8,3],shape:vec![10,3],copied_row:7},
    ];
    for embedding in [&mut model.step_embedding,&mut model.round_embedding] {
        let old=embedding.weight.val();let row=old.clone().slice([7..8,0..3]);
        embedding.weight=Param::initialized(embedding.weight.id,Tensor::cat(vec![old,row.clone(),row],0).detach()).set_require_grad(true);
    }
    let moved_id=model.encoder[0].weight.id.val();
    model.encoder.insert(0,LinearConfig::new(2,2).init(&device));
    let renamed=BTreeMap::from([(moved_id,("encoder.0.weight".into(),"encoder.1.weight".into()))]);
    let (mut imported,event)=load_optimizer_with_changes(&source,&model,&config,&root,None,&extensions,&renamed).unwrap();
    assert!(event.removed_param_ids.is_empty());
    assert_eq!(event.newly_initialized_states,0);
    let destination=root.join("destination.bpk");imported.to_record().save(&destination).unwrap();
    let source_reader=Reader::from_file_exact(&source).unwrap();
    let destination_reader=Reader::from_file_exact(&destination).unwrap();
    assert_eq!(source_reader.scalars(),destination_reader.scalars());
    assert_eq!(destination_reader.metadata()[&moved_id.to_string()],"encoder.1.weight");
    assert!(!destination_reader.metadata().contains_key(&model.encoder[0].weight.id.val().to_string()));
    for name in source_reader.tensor_names() {
        let old=source_reader.tensor_data(name).unwrap();let new=destination_reader.tensor_data(name).unwrap();
        if extensions.iter().any(|extension|record_id(name).unwrap()==extension.param_id) {
            assert_eq!(&new[..old.len()],old.as_slice());
            assert!(new[old.len()..].iter().all(|&byte|byte==0));
        } else {assert_eq!(old,new);}
    }
    let loss=model.step_embedding.weight.val().sum()+model.round_embedding.weight.val().sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    let _model=imported.step(0.001,model,gradients);
    let updated=root.join("updated.bpk");imported.to_record().save(&updated).unwrap();
    let updated=Reader::from_file_exact(&updated).unwrap();
    for extension in &extensions {
        assert_eq!(usize::try_from(updated.scalars()[&format!("{}.momentum.time",extension.param_id)]).unwrap(),3);
    }
}

fn training_shard(root:&Path)->super::super::production_data::Shard {
    let path=root.join("prepared/redocred/en/train.jsonl");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let record=serde_json::json!({
        "id":"a5-training-fixture","text":"Alice met Bob in Paris.",
        "entities":[
            {"id":0,"mentions":[{"start":0,"end":5,"text":"Alice"},{"start":0,"end":5,"text":"Alice"}],"entity_type":"person","source_id":null},
            {"id":1,"mentions":[{"start":10,"end":13,"text":"Bob"}],"entity_type":"person","source_id":null}],
        "relations":[],"language":"en","source":"redocred","split":"train","licence":"fixture",
        "annotation_quality":"human","text_origin":"fixture","source_id":null,"source_title":null,"converter_version":"fixture"
    });
    std::fs::write(&path,format!("{record}\n")).unwrap();
    super::super::production_data::Shard {source:"redocred".into(),language:"en".into(),records:1,
        bytes:std::fs::metadata(&path).unwrap().len(),sha256:super::super::checkpoint_bundle::checksum(&path).unwrap(),path}
}

fn refresh_member(dir:&Path,name:&str) {
    use super::super::checkpoint_bundle::{BundleManifest,checksum};
    let path=dir.join(MANIFEST_FILE);
    let mut manifest:BundleManifest=serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest.files.iter_mut().find(|member|member.file==name).unwrap().sha256=checksum(&dir.join(name)).unwrap();
    std::fs::write(path,serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
}

#[test]
fn explicit_v4_import_preserves_remapped_weights_adam_resume_and_strict_round_trip() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(explicit_v4_import_preserves_remapped_weights_adam_resume_and_strict_round_trip))) {return;}
    use super::super::checkpoint_bundle::{TokenizerFiles,checksum,load_bundle};
    use super::super::production_checkpoint::{ScheduleChange,TokenLearningRateSchedule};
    assert_eq!(Device::default(),Device::ndarray());
    let device=Device::ndarray().autodiff();
    device.seed(511);
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=super::refinement_import_tests::fixture_config(&files,&tokenizer);
    config.encoder.backbone.swiglu.d_ff=1024;
    let mut model=config.init(&device).unwrap();
    let mut optimizer=adamw(&config.train.optimizer);
    let loss=model.encoder.embedding.projection.weight.val().sum()
        +model.encoder.backbone.stages[10].ohc.write_scale.val().sum()
        +model.denoiser.step_embedding.weight.val().square().sum()
        +model.refinement_decider.round_embedding.weight.val().square().sum()
        +model.denoiser.joint_circuit.relation_table.val().sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    model=optimizer.step(module_learning_rate(0.0002,0.00002,0.0002),model,gradients);
    let root=std::env::temp_dir().join(format!("dre-a5-full-import-{}-{}",std::process::id(),model.denoiser.step_embedding.weight.id.val()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup=ImportScratch(root.clone());
    let shard=training_shard(&root);
    let mut state=super::refinement_import_tests::resume_state();
    state.loader["shards"]=serde_json::to_value([&shard]).unwrap();
    state.schedule_changes.push(ScheduleChange {step:50,phase1_finished_at:3,
        reason:"source token schedule".into(),checkpoint:"historical-A4".into(),
        old_options:serde_json::json!({"historical":"unchanged"}),new_options:state.recorded_options.clone(),
        remaining_tokens:900000,phase2_steps:110,initial_learning_rate:0.0001,
        token_learning_rate:Some(TokenLearningRateSchedule {start_consumed_tokens:10000,peak_learning_rate:0.0002,warmup_tokens:5000,a5_parameter_groups:None}),
        continue_learning_rate:false});
    save_production_bundle(&root,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    let source=root.join("latest");
    std::fs::write(source.join("calibration.json"),b"A4 calibration must be checked but never transferred").unwrap();
    let manifest_path=source.join(MANIFEST_FILE);
    let mut manifest:super::super::checkpoint_bundle::BundleManifest=
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    manifest.files.push(super::super::checkpoint_bundle::FileChecksum {file:"calibration.json".into(),
        sha256:checksum(&source.join("calibration.json")).unwrap()});
    std::fs::write(&manifest_path,serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    let source_manifest=checksum(&source.join(MANIFEST_FILE)).unwrap();
    let output=root.join("imported");
    let report=import_v4_bundle(&source,&output,&device).unwrap();
    assert_eq!(report.source_manifest_sha256,source_manifest);
    assert_eq!(report.model.model,crate::config::A5_MODEL);
    assert_eq!(report.model.learned_output_policy,crate::config::A5_LEARNED_OUTPUT_POLICY);
    assert!(report.model.unused_names.is_empty());
    assert!(report.optimizer.removed_param_ids.is_empty());
    assert_eq!(report.optimizer.newly_initialized_states,0);
    assert!(report.loader_preserved&&report.schedule_preserved&&report.resume_preserved);
    assert_eq!(report.next_step,state.next_step);
    assert_eq!(report.consumed_tokens,state.consumed_tokens);
    assert_eq!(report.learning_rate,0.0,"the imported continuation starts at the beginning of its warmup");
    assert!(output.join("mentions_first_import.json").is_file());
    let imported=load_bundle(&output.join("latest"),&device).unwrap();
    assert_eq!(imported.config.model,crate::config::A5_MODEL);
    assert_eq!(imported.config.learned_output_policy,crate::config::A5_LEARNED_OUTPUT_POLICY);
    assert_eq!(imported.config.denoiser.refinement_steps,10);
    assert_eq!(imported.config.denoiser.max_refinement_steps,10);
    assert_eq!(imported.model.denoiser.max_refinement_steps(),10);
    assert_eq!(imported.config.mentions_first.continuation_start_tokens,state.consumed_tokens);
    assert_eq!(imported.config.mentions_first.inventory.as_ref(),Some(&report.mention_inventory));
    assert_eq!(report.mention_inventory["measurement"]["pooled"]["unique_mentions"],2);
    assert_eq!(report.mention_inventory["measurement"]["pooled"]["documents"],1);
    assert_eq!(imported.config.mention_head.as_ref().unwrap().max_width,
        report.mention_inventory["measurement"]["recommended_max_width"].as_u64().unwrap() as usize);
    let mut resumed=read_resume(&output.join("latest")).unwrap();
    resumed.validate_a5_learning_rate(&imported.config).unwrap();
    let appended=resumed.schedule_changes.pop().unwrap();
    assert_eq!(serde_json::to_value(&appended).unwrap(),serde_json::to_value(&report.appended_learning_rate_schedule).unwrap());
    assert_eq!(serde_json::to_value(&resumed).unwrap(),serde_json::to_value(&state).unwrap(),
        "the A5 import appends one schedule segment and changes no original resume field or history entry");
    assert_eq!(appended.token_learning_rate.as_ref().unwrap().start_consumed_tokens,state.consumed_tokens);
    assert_eq!(appended.token_learning_rate.as_ref().unwrap().warmup_tokens,500_000);
    assert_eq!(appended.remaining_tokens,20_000_000);
    resumed.schedule_changes.push(appended);resumed.consumed_tokens+=500_000;
    let imported_rate=resumed.learning_rate(&imported.config.train.optimizer,resumed.next_step);
    assert_eq!(imported_rate,1e-5);
    let rates=resumed.a5_module_learning_rate(imported_rate);
    let id=burn::module::ParamId::new();
    for name in report.model.retained_param_ids.keys() {assert_eq!(rates.lr_from_param(id,Some(name)),1e-5,"retained tensor {name}");}
    for name in report.model.initialized_param_ids.keys() {assert_eq!(rates.lr_from_param(id,Some(name)),1e-4,"new tensor {name}");}
    assert!(!output.join("latest/calibration.json").exists());
    let source_reader=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap();
    let destination_reader=Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap();
    let destination:BTreeMap<_,_>=Reader::from_file_exact(output.join("latest").join(WEIGHTS_FILE)).unwrap()
        .into_tensors().unwrap().into_iter().map(|tensor|(tensor.name.clone(),tensor)).collect();
    let remapped:BTreeMap<_,_>=report.remapped_parameters.iter().map(|parameter|(&parameter.source_name,&parameter.name)).collect();
    let source_tensors=Reader::from_file_exact(source.join(WEIGHTS_FILE)).unwrap().into_tensors().unwrap();
    assert_eq!(report.model.retained_names.len(),source_tensors.len());
    let source_ids:BTreeSet<_>=source_tensors.iter().map(|tensor|tensor.param_id.unwrap()).collect();
    for tensor in source_tensors {
        let name=remapped.get(&tensor.name).copied().unwrap_or(&tensor.name);
        let new=&destination[name];
        assert_eq!((new.param_id,new.dtype),(tensor.param_id,tensor.dtype),"old ID/dtype {name}");
        let old=source_reader.tensor_data(&tensor.name).unwrap();
        let bytes=destination_reader.tensor_data(name).unwrap();
        if let Some(extension)=report.extended_embeddings.iter().find(|extension|extension.param_id==tensor.param_id.unwrap()) {
            let expected=extend_embedding_tensor(tensor.clone(),extension,true).unwrap().to_bytes().unwrap();
            assert_eq!(bytes.as_slice(),&expected[..],"weight rows {name}");
        } else {
            assert_eq!(new.shape,tensor.shape,"old shape {name}");
            assert_eq!(old,bytes,"every old weight under the encoder remap {name}");
        }
    }
    assert!(report.remapped_parameters.iter().any(|parameter|parameter.source_name.starts_with("encoder.backbone.stages.10.")
        &&parameter.name.starts_with("encoder.backbone.stages.12.")));
    let source_adam=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let destination_adam=Reader::from_file_exact(output.join("latest").join(OPTIMIZER_FILE)).unwrap();
    assert_eq!(source_adam.scalars(),destination_adam.scalars(),"all Adam times/ranks preserved");
    assert_eq!(source_adam.tensor_names(),destination_adam.tensor_names());
    for (id,name) in source_adam.metadata() {
        let expected=if name.is_empty() {name} else {remapped.get(name).copied().unwrap_or(name)};
        assert_eq!(destination_adam.metadata().get(id),Some(expected),"Adam names follow encoder remapping");
    }
    for tensor in Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap().into_tensors().unwrap() {
        let old=source_adam.tensor_data(&tensor.name).unwrap();
        let new=destination_adam.tensor_data(&tensor.name).unwrap();
        if let Some(extension)=report.extended_embeddings.iter().find(|extension|extension.param_id==record_id(&tensor.name).unwrap()) {
            let expected=extend_embedding_tensor(tensor,extension,false).unwrap().to_bytes().unwrap();
            assert_eq!(new.as_slice(),&expected[..],"old moments and zero new rows");
        } else {assert_eq!(old,new,"every unchanged Adam moment");}
    }
    assert!(!report.initialized_parameters.is_empty());
    for parameter in &report.initialized_parameters {
        let id=parameter.tensor.param_id.unwrap();
        assert!(!source_ids.contains(&id),"fresh new parameter {}",parameter.tensor.name);
        assert_eq!(destination[&parameter.tensor.name].param_id,Some(id));
        assert!(!destination_adam.metadata().contains_key(&id.to_string()),"new moments/counters start zero lazily");
        if parameter.copied_from.len()==1 {
            assert_eq!(source_reader.tensor_data(&parameter.copied_from[0]).unwrap(),
                destination_reader.tensor_data(&parameter.tensor.name).unwrap(),"copied encoder operator values");
        }
    }
    let head=imported.model.mention_head.as_ref().unwrap();
    let start=(model.denoiser.pointer_head.subject_start_byte_query.weight.val()
        +model.denoiser.pointer_head.object_start_byte_query.weight.val())/2.0;
    assert_eq!(head.start_byte_query.weight.val().to_data().try_to_vec_as::<f32>().unwrap(),
        start.to_data().try_to_vec_as::<f32>().unwrap());
    let end=(model.denoiser.pointer_head.subject_end_byte_query.weight.val()
        +model.denoiser.pointer_head.object_end_byte_query.weight.val())/2.0;
    assert_eq!(head.end_byte_query.weight.val().to_data().try_to_vec_as::<f32>().unwrap(),
        end.to_data().try_to_vec_as::<f32>().unwrap());
    let rollback=load_bundle(&source,&device).unwrap();
    assert_eq!(rollback.config.model,EXP004_MODEL);
    assert_eq!(rollback.config.learned_output_policy,crate::config::LEARNED_OUTPUT_POLICY);
    assert!(rollback.model.mention_head.is_none());
    assert_eq!(rollback.config.denoiser.refinement_steps,8);
    assert_eq!(checksum(&source.join(MANIFEST_FILE)).unwrap(),source_manifest);
    assert!(import_v4_bundle(&source,&output,&device).is_err());
    assert!(import_v4_bundle(&source,&source.join("child"),&device).is_err());
    let rejected=root.join("already-a5");
    assert!(matches!(import_v4_bundle(&output.join("latest"),&rejected,&device),Err(BundleError::Format(message)) if message.contains("A4 source")));
    assert!(!rejected.exists());
    drop(imported);
    drop(rollback);

    // Neither an estimated phase boundary nor a still-active phase 1 is a continuation source.
    let original_resume=std::fs::read(source.join(RESUME_FILE)).unwrap();
    let original_manifest=std::fs::read(source.join(MANIFEST_FILE)).unwrap();
    for (name,token_budget_schedule,finished) in [
        ("active-phase1",true,None),
        ("estimated-phase2",false,None),
        ("phase1-boundary",true,Some(state.next_step)),
    ] {
        let mut unfinished=state.clone();
        unfinished.token_budget_schedule=token_budget_schedule;
        unfinished.phase1_finished_at=finished;
        std::fs::write(source.join(RESUME_FILE),serde_json::to_vec_pretty(&unfinished).unwrap()).unwrap();
        refresh_member(&source,RESUME_FILE);
        let mut manifest:super::super::checkpoint_bundle::BundleManifest=
            serde_json::from_slice(&std::fs::read(source.join(MANIFEST_FILE)).unwrap()).unwrap();
        manifest.phase=unfinished.phase();
        std::fs::write(source.join(MANIFEST_FILE),serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        let rejected=root.join(name);
        assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Format(message))
            if message.contains("recorded actual phase-1 finish")),"unfinished source {name}");
        assert!(!rejected.exists());
    }
    std::fs::write(source.join(RESUME_FILE),original_resume).unwrap();
    std::fs::write(source.join(MANIFEST_FILE),original_manifest).unwrap();

    let original_calibration=std::fs::read(source.join("calibration.json")).unwrap();
    std::fs::write(source.join("calibration.json"),b"corrupt old calibration").unwrap();
    let rejected=root.join("bad-calibration");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Checksum {file,..}) if file=="calibration.json"));
    assert!(!rejected.exists());
    std::fs::write(source.join("calibration.json"),original_calibration).unwrap();

    let backup=root.join("original-A4-model.bpk");
    std::fs::rename(source.join(WEIGHTS_FILE),&backup).unwrap();
    let mut malformed=Reader::from_file_exact(&backup).unwrap().into_tensors().unwrap();
    malformed.iter_mut().find(|tensor|tensor.name=="denoiser.step_embedding.weight").unwrap().shape=Shape::new([4,1024]);
    Writer::new(malformed).write_to_file(source.join(WEIGHTS_FILE)).unwrap();refresh_member(&source,WEIGHTS_FILE);
    let rejected=root.join("incompatible-shape");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Weights(_))));
    assert!(!rejected.exists());
    std::fs::rename(&backup,source.join(WEIGHTS_FILE)).unwrap();refresh_member(&source,WEIGHTS_FILE);

    // A malformed Adam record fails after destination creation, which must remove the entire output.
    let original_adam=std::fs::read(source.join(OPTIMIZER_FILE)).unwrap();
    let reader=Reader::from_file_exact(source.join(OPTIMIZER_FILE)).unwrap();
    let metadata=reader.metadata().clone();let mut scalars=reader.scalars().clone();
    scalars.remove(&format!("{}.momentum.time",model.denoiser.step_embedding.weight.id.val()));
    let mut writer=Writer::new(reader.into_tensors().unwrap());
    for (key,value) in metadata {writer=writer.with_metadata(&key,&value);}
    for (key,value) in scalars {writer=writer.with_scalar(&key,value);}
    let malformed=root.join("malformed-adam.bpk");writer.write_to_file(&malformed).unwrap();
    std::fs::rename(malformed,source.join(OPTIMIZER_FILE)).unwrap();refresh_member(&source,OPTIMIZER_FILE);
    let rejected=root.join("bad-adam");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Weights(message)) if message.contains("Adam time")));
    assert!(!rejected.exists(),"post-creation errors must remove output and scratch files");
    std::fs::write(source.join(OPTIMIZER_FILE),original_adam).unwrap();refresh_member(&source,OPTIMIZER_FILE);

    // Required training inventory has no substitute defaults and does not read held-out splits.
    let original_training=std::fs::read(&shard.path).unwrap();
    std::fs::write(&shard.path,b"changed training bytes").unwrap();
    let rejected=root.join("bad-training");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Checksum {..})));
    assert!(!rejected.exists());
    std::fs::write(&shard.path,original_training).unwrap();
    std::fs::write(source.join("unlisted.bin"),b"not checksummed").unwrap();
    let rejected=root.join("unlisted-source");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Format(message)) if message.contains("checksummed regular file")));
    assert!(!rejected.exists());
    std::fs::remove_file(source.join("unlisted.bin")).unwrap();
    std::fs::write(source.join(CONFIG_FILE),b"corrupt source config").unwrap();
    let rejected=root.join("bad-checksum");
    assert!(matches!(import_v4_bundle(&source,&rejected,&device),Err(BundleError::Checksum {file,..}) if file==CONFIG_FILE));
    assert!(!rejected.exists());
}

#[test]
fn a5_training_inventory_rejects_missing_data_and_held_out_records_without_defaults() {
    use super::super::checkpoint_bundle::TokenizerFiles;
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let config=super::refinement_import_tests::fixture_config(&files,&tokenizer);
    let mut state=super::refinement_import_tests::resume_state();
    assert!(matches!(a5_mention_inventory(&state,&tokenizer,&config),Err(BundleError::Format(message)) if message.contains("training shards")));
    let root=std::env::temp_dir().join(format!("dre-a5-inventory-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup=ImportScratch(root.clone());
    let mut shard=training_shard(&root);
    let mut record:Value=serde_json::from_str(&std::fs::read_to_string(&shard.path).unwrap()).unwrap();
    record["split"]=Value::String("validation".into());
    std::fs::write(&shard.path,format!("{record}\n")).unwrap();
    shard.bytes=std::fs::metadata(&shard.path).unwrap().len();
    shard.sha256=super::super::checkpoint_bundle::checksum(&shard.path).unwrap();
    state.loader["shards"]=serde_json::to_value([&shard]).unwrap();
    assert!(matches!(a5_mention_inventory(&state,&tokenizer,&config),Err(BundleError::Format(message)) if message.contains("split differs")));
    std::fs::remove_file(&shard.path).unwrap();
    assert!(matches!(a5_mention_inventory(&state,&tokenizer,&config),Err(BundleError::Io(..))));
}

#[test]
fn a5_training_inventory_matches_phase2_loader_eligibility_and_records_skips() {
    use super::super::checkpoint_bundle::{TokenizerFiles,checksum};
    use super::super::production_recovery::{RecoveryJournal,document_identity};
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=super::refinement_import_tests::fixture_config(&files,&tokenizer);
    let root=std::env::temp_dir().join(format!("dre-a5-eligible-inventory-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup=ImportScratch(root.clone());
    let fixture=training_shard(&root);
    let template:crate::data::Record=serde_json::from_str(&std::fs::read_to_string(&fixture.path).unwrap()).unwrap();
    config.encoder.max_tokens=crate::text::TokenizedSource::new(&tokenizer,dre_text::SourceText::new(&template.text)).unwrap().len();
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let mut mention_only=template.clone();
    mention_only.id="redocred-without-candidate-pairs".into();
    mention_only.entities.truncate(1);
    assert!(super::super::production_data::prepare_example(mention_only.clone(),&tokenizer,&labels,config.encoder.max_tokens)
        .unwrap().unwrap().candidate_pairs.is_empty());
    let mut annotated=template.clone();
    annotated.id="partial-with-annotated-pair".into();
    annotated.source="redfm".into();
    annotated.relations.push(crate::data::Relation {subject:0,object:1,label:"NO_RELATION".into(),
        evidence:Vec::new(),evidence_granularity:None,metadata:Value::Null});
    let write_shard=|source:&str,records:&[crate::data::Record]| {
        let path=root.join(format!("{source}-train.jsonl"));
        let mut file=std::fs::File::create(&path).unwrap();
        for record in records {
            use std::io::Write;
            serde_json::to_writer(&mut file,record).unwrap();
            file.write_all(b"\n").unwrap();
        }
        super::super::production_data::Shard {source:source.into(),language:"en".into(),records:records.len() as u64,
            bytes:std::fs::metadata(&path).unwrap().len(),sha256:checksum(&path).unwrap(),path}
    };
    let mut state=super::refinement_import_tests::resume_state();
    state.loader["shards"]=serde_json::to_value([
        write_shard("redocred",&[mention_only.clone()]),write_shard("redfm",&[annotated.clone()])]).unwrap();
    let (expected_config,expected)=a5_mention_inventory(&state,&tokenizer,&config).unwrap();
    assert_eq!(expected["measurement"]["pooled"]["documents"],2,"phase 2 keeps Re-DocRED mention-only records");
    assert_eq!(expected["measurement"]["pooled"]["unique_mentions"],3);

    let mut excluded=mention_only.clone();
    excluded.id="saved-allocator-exclusion".into();
    excluded.entities[0].mentions=vec![crate::data::Span {start:0,end:excluded.text.len(),text:excluded.text.clone(),
        annotation_surfaceform:None}];
    let prepared=super::super::production_data::prepare_example(excluded.clone(),&tokenizer,&labels,config.encoder.max_tokens)
        .unwrap().unwrap();
    let mut recovery=RecoveryJournal::default();
    recovery.skipped_documents.insert(document_identity(&prepared),"saved single-document allocation refusal".into());
    state.loader["allocation_recovery"]=serde_json::to_value(recovery).unwrap();
    let mut overlong=excluded.clone();
    overlong.id="over-encoder-capacity".into();
    overlong.text=template.text.repeat(config.encoder.max_tokens+1);
    overlong.entities[0].mentions[0].end=overlong.text.len();
    overlong.entities[0].mentions[0].text=overlong.text.clone();
    assert!(super::super::production_data::prepare_example(overlong.clone(),&tokenizer,&labels,config.encoder.max_tokens)
        .unwrap().is_none());
    let mut unknown=excluded.clone();
    unknown.id="partial-without-annotated-pairs".into();
    unknown.source="redfm".into();
    state.loader["shards"]=serde_json::to_value([
        write_shard("redocred",&[mention_only,overlong,excluded]),
        write_shard("redfm",&[annotated,unknown])]).unwrap();
    let (actual_config,actual)=a5_mention_inventory(&state,&tokenizer,&config).unwrap();
    assert_eq!(actual_config.max_width,expected_config.max_width);
    assert_eq!(actual_config.rho,expected_config.rho);
    for key in ["pooled","strata","recommended_max_width","recommended_rho"] {
        assert_eq!(actual["measurement"][key],expected["measurement"][key],"skipped documents do not set {key}");
    }
    assert_eq!(actual["eligibility"]["phase"],2);
    assert_eq!(actual["eligibility"]["encoder_max_tokens"],config.encoder.max_tokens);
    assert_eq!(actual["skipped"],serde_json::json!({
        "over_encoder_max_tokens":1,"no_annotated_candidates_unknown_not_negative":1,"allocator_refusal_single_document":1}));
}

#[test]
fn a5_import_verifies_every_source_member_before_parsing_any_record() {
    use super::super::checkpoint_bundle::{BundleManifest,FileChecksum,BUNDLE_FORMAT,TOKENIZER_CONFIG_FILE,checksum};
    let root=std::env::temp_dir().join(format!("dre-a5-checksums-{}-{}",std::process::id(),burn::module::ParamId::new().val()));
    std::fs::create_dir(&root).unwrap();
    let _cleanup=ImportScratch(root.clone());
    let source=root.join("source");std::fs::create_dir(&source).unwrap();
    let names=[CONFIG_FILE,WEIGHTS_FILE,OPTIMIZER_FILE,RESUME_FILE,TOKENIZER_CONFIG_FILE,"tokenizer.model","calibration.json","calibration_report.json"];
    for name in names {std::fs::write(source.join(name),b"verified before parsing").unwrap();}
    let manifest=BundleManifest {format:BUNDLE_FORMAT.into(),phase:2,optimizer_steps:77,relation_prior:"uniform".into(),
        ablation_switches:BTreeMap::from([("learned_output_policy".into(),crate::config::LEARNED_OUTPUT_POLICY.into())]),
        files:names.into_iter().map(|name|FileChecksum {file:name.into(),sha256:checksum(&source.join(name)).unwrap()}).collect()};
    std::fs::write(source.join(MANIFEST_FILE),serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    let device=Device::ndarray();
    for name in names {
        std::fs::write(source.join(name),b"changed source member").unwrap();
        let output=root.join("must-not-exist");
        assert!(matches!(import_v4_bundle(&source,&output,&device),Err(BundleError::Checksum {file,..}) if file==name),
            "every member is verified, including discarded calibration: {name}");
        assert!(!output.exists());
        std::fs::write(source.join(name),b"verified before parsing").unwrap();
    }
}
