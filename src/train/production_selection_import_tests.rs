//! Compatible parameters keep Adam history; new decision outputs start their own history.
use super::*;
use burn::prelude::*;
use burn::nn::{Linear,LinearConfig,Initializer};
use burn::optim::GradientsParams;

#[test]
fn immutable_v6_import_rejects_native_v8_source_identity() {
    let diagnostic=RelationExtractorConfig::for_tokenizer(
        crate::TextConfig::new("fixture.model".into(),"a".repeat(64),32),crate::OntologyConfig::synthetic());
    let current=diagnostic.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(7).with_rho(0.4),103_324_130).unwrap();
    let mut source=serde_json::to_value(&current).unwrap();
    source["model"]=V6_MODEL.into();source["learned_output_policy"]=V6_POLICY.into();
    for key in ["schema_policy","output_schemas","default_output_schema"] {source.as_object_mut().unwrap().remove(key);}
    for key in ["prior_on","schedule_on","entity_bank_on"] {source["mentions_first"][key]=true.into();}
    let mut switches=BTreeMap::from([("learned_output_policy".into(),V6_POLICY.into())]);
    for (key,value) in [
        ("commitment_policy","codpula_absolute_dependence_commit_v1"),
        ("proposal_rng_policy","codpula_joint_sample_document_query_round_field_v1"),
        ("proposal_seed_policy","document_query_global_round_field_resume_rng_update_occurrence_v1"),
        ("inference_proposal_seed_policy","sampling_seed_source_document_query_global_round_field_v1")] {
        source["train"][key]=value.into();switches.insert(key.into(),value.into());
    }
    source["train"]["commitment_threshold"]=0.05.into();
    for key in ["refinement_compute_weight","refinement_action_loss_weight","refinement_baseline_loss_weight"] {
        source["train"].as_object_mut().unwrap().remove(key);
    }
    let manifest=super::super::checkpoint_bundle::BundleManifest {
        format:super::super::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:9450,
        relation_prior:"uniform".into(),ablation_switches:switches,files:Vec::new()};
    let mut v8=source.clone();
    v8["model"]="multilingual_diffusion_relation_extractor_exp004_a5_learned_selection_v8".into();
    v8["learned_output_policy"]="learned_output_heads_v8".into();
    assert!(matches!(v6_import_config(v8,&manifest),Err(BundleError::Config(_))),
        "v8 is neither a native resume nor an immutable-v6 import source");
    let mut v8_manifest=manifest;
    v8_manifest.ablation_switches.insert("learned_output_policy".into(),"learned_output_heads_v8".into());
    assert!(matches!(v6_import_config(source,&v8_manifest),Err(BundleError::Config(_))));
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
    assert!(load_optimizer_in(&missing_path,&replacement,&config,&root,None).is_err(),
        "missing paths must not bypass parameter-specific optimizer rules");
    let (mut optimizer,event)=load_optimizer_in(&source,&replacement,&config,&root,None).unwrap();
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
