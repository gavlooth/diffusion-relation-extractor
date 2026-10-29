//! Adding the state circuit keeps every v9 value, ID and Adam moment and loads only under its own policy.
use super::*;
use burn::prelude::*;
use burn::optim::GradientsParams;
use crate::config::{LEARNED_OUTPUT_POLICY,STATE_CIRCUIT_POLICY};
use super::super::checkpoint_bundle::{TokenizerFiles,checksum,load_bundle};

fn values(model:&crate::model::RelationExtractor)->BTreeMap<String,(Option<u64>,Vec<u8>)> {
    model.collect(None,None,false).into_iter()
        .map(|tensor|(tensor.name.clone(),(tensor.param_id,tensor.to_bytes().unwrap().to_vec()))).collect()
}

#[test]
fn state_circuit_import_keeps_v9_and_initializes_only_the_state_circuit_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(state_circuit_import_keeps_v9_and_initializes_only_the_state_circuit_cpu))) {return;}
    let device=Device::ndarray().autodiff();device.seed(20261029);
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let (mut state,_)=super::super::production_checkpoint::a5_learning_rate_tests::fixture();
    let a4=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),
        tokenizer.vocab_size()),crate::OntologyConfig::synthetic());
    let config=a4.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(2),state.consumed_tokens).unwrap();
    state.start_a5_learning_rate(&config,Path::new("A4/latest")).unwrap();
    let mut model=config.init(&device).unwrap();
    let trained=model.denoiser.refinement_actions.span.weight.id;
    let mut optimizer=adamw(&config.train.optimizer);
    let gradients=GradientsParams::from_grads(model.denoiser.refinement_actions.span.weight.val().sum().backward(),&model);
    model=optimizer.step(1e-3,model,gradients);
    let root=std::env::temp_dir().join(format!("dre-state-import-{}-{}",std::process::id(),trained.val()));
    std::fs::create_dir(&root).unwrap();let cleanup=ImportScratch(root.clone());
    save_production_bundle(&root,"latest",&model,&config,&files,&optimizer,&state,None).unwrap();
    let source=root.join("latest");
    let before=verified_bundle_manifest(&source).unwrap();
    let report=import_state_circuit(&source,&root.join("imported"),&device).unwrap();
    assert_eq!((report.source_policy,report.policy),(LEARNED_OUTPUT_POLICY,STATE_CIRCUIT_POLICY));
    assert!(!report.initialized_parameters.is_empty());
    assert!(report.initialized_parameters.iter().all(|tensor|tensor.name.starts_with("denoiser.state_circuit.")));
    assert!(report.initialized_parameters.iter().any(|tensor|tensor.name.starts_with("denoiser.state_circuit.tuple_attention.")));
    assert!(report.optimizer.removed_param_ids.is_empty());
    assert_eq!(report.optimizer.retained_param_ids,vec![trained.val()]);
    for member in &before.files {assert_eq!(checksum(&source.join(&member.file)).unwrap(),member.sha256,"the source stays immutable");}
    let imported=load_bundle(&root.join("imported/latest"),&Device::ndarray()).unwrap();
    assert_eq!(imported.config.learned_output_policy,STATE_CIRCUIT_POLICY);
    assert_eq!((imported.config.denoiser.state_circuit_states,imported.config.denoiser.state_circuit_tuples),(Some(32),Some(3)));
    let state_circuit=imported.model.denoiser.state_circuit.as_ref().unwrap();
    for gate in [state_circuit.input_gate.val(),state_circuit.tuple_attention.gate.val()] {
        assert!(gate.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0),"imported state inputs start closed");
    }
    assert!(imported.manifest.ablation_switches.contains_key("state_circuit_schedule_policy"));
    let (old,new)=(values(&model),values(&imported.model));
    for (name,value) in &old {assert_eq!(new.get(name),Some(value),"v9 value or ID changed: {name}");}
    assert_eq!(new.len()-old.len(),report.initialized_parameters.len());
    let moment=|path:&Path|Reader::from_file_exact(path.join(OPTIMIZER_FILE)).unwrap()
        .tensor_data(&format!("{}.momentum.moment_1",trained.val())).unwrap();
    assert_eq!(moment(&source),moment(&root.join("imported/latest")));
    let resume=read_resume(&root.join("imported/latest")).unwrap();
    assert!(resume.best_f1.is_none()&&resume.latest_f1.is_none()&&resume.baseline_best_f1.is_none());
    assert_eq!((resume.next_step,resume.consumed_tokens),(state.next_step,state.consumed_tokens));
    load_bundle(&source,&Device::ndarray()).unwrap();
    assert!(import_state_circuit(&source,&root.join("imported"),&device).is_err(),"never replaces an output");
    assert!(import_state_circuit(&root.join("imported/latest"),&root.join("again"),&device).is_err(),"only v9 sources");
    assert!(!root.join("again").exists());
    drop(cleanup);
}
