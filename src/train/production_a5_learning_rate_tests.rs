//! Recorded A5 rates preserve A4 history and apply the fast rate only to newly initialized tensors.
use super::*;
use burn::prelude::*;
use burn::module::{Module,Param};
use burn::nn::{Linear,LinearConfig};
use burn::optim::{AdamWConfig,GradientsParams};
use serde_json::{Value,json};

fn fixture()->(ResumeState,RelationExtractorConfig) {
    let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("fixture.model".into(),"0".repeat(64),32),crate::OntologyConfig::synthetic());
    let mut state=ResumeState {version:5,next_step:120,total_steps:130,phase1_steps:3,phase1_finished_at:Some(3),
        elapsed_seconds:12.0,consumed_tokens:112_200_000,rng_seed:17,accumulation:1,batch_documents:2,
        packing:super::super::production_packing::MicrobatchLimits {row_tokens:128,row_slots:128,max_padded_tokens:512,
            max_padded_slots:512,length_bucket:32,max_document_tokens:4096},packing_policy:super::super::production_packing::PACKING_POLICY.into(),
        best_f1:Some(0.1),baseline_best_f1:Some(0.2),selection_phase:Some(2),selection_mode:crate::ExtractionMode::ProposedEntities,
        latest_f1:Some(0.1),loader:json!({"next_document":123}),validation_identity:"fixed".into(),validation_per_shard:1,
        token_budget_schedule:true,batch_tokens:8192,schedule_changes:Vec::new(),recorded_options:json!({"source":"A4"}),
        nonfinite_gradient_retries:2,nonfinite_gradient_failures:3,nonfinite_gradient_batch:None,excluded_nonfinite_batches:Vec::new(),
        nonfinite_gradient_recovery_changes:Vec::new(),indefinite_continuation:None};
    state.schedule_changes.push(ScheduleChange {step:100,phase1_finished_at:3,reason:"original A4 token curve".into(),checkpoint:"A4/latest".into(),
        old_options:Value::Null,new_options:state.recorded_options.clone(),remaining_tokens:1_000_000,phase2_steps:123,
        initial_learning_rate:2e-5,continue_learning_rate:false,token_learning_rate:Some(TokenLearningRateSchedule {
            start_consumed_tokens:111_200_000,peak_learning_rate:2e-4,warmup_tokens:50_000,a5_parameter_groups:None})});
    let config=config.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(2),state.consumed_tokens).unwrap();
    (state,config)
}

#[test]
fn a5_rate_schedule_appends_history_warms_and_replays_from_source_tokens_cpu() {
    let (mut state,config)=fixture();let original=serde_json::to_value(&state).unwrap();
    assert!(original["schedule_changes"][0]["token_learning_rate"].get("a5_parameter_groups").is_none(),"A4 serialization stays unchanged");
    state.start_a5_learning_rate(&config,Path::new("final-A4/latest")).unwrap();
    assert_eq!(state.schedule_changes.len(),2);
    assert_eq!(serde_json::to_value(&state.schedule_changes[..1]).unwrap(),original["schedule_changes"]);
    assert_eq!(state.loader,original["loader"]);assert_eq!(state.consumed_tokens,112_200_000);assert_eq!(state.next_step,120);
    assert!(state.start_a5_learning_rate(&config,Path::new("other")).is_err(),"an ordinary resume must not append or restart the segment");
    let first=state.update_learning_rate(&config.train.optimizer,state.next_step,8192);
    assert!(first>0.0);assert!((first-1e-5*8192.0/500_000.0).abs()<1e-18);
    let origin=state.consumed_tokens;
    for (tokens,expected) in [(0,0.0),(250_000,5e-6),(500_000,1e-5),(20_000_000,1e-6),(21_000_000,1e-6)] {
        state.consumed_tokens=origin+tokens;
        assert!((state.learning_rate(&config.train.optimizer,usize::MAX)-expected).abs()<1e-18,"token position {tokens}");
        let resumed:ResumeState=serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        resumed.validate_a5_learning_rate(&config).unwrap();
        assert_eq!(state.update_learning_rate(&config.train.optimizer,121,8192),resumed.update_learning_rate(&config.train.optimizer,121,8192));
    }
    let mut missing=state.clone();missing.schedule_changes.pop();assert!(missing.validate_a5_learning_rate(&config).is_err());
    let mut changed=state;changed.schedule_changes.last_mut().unwrap().token_learning_rate.as_mut().unwrap().warmup_tokens+=1;
    assert!(changed.validate_a5_learning_rate(&config).is_err());
}

#[test]
fn a5_rate_schedule_requires_actual_phase1_finish_without_changing_rejected_state() {
    let (state,config)=fixture();
    for (token_budget_schedule,finished) in [(true,None),(false,None),(true,Some(state.next_step)),(true,Some(state.next_step+1))] {
        let mut unfinished=state.clone();
        unfinished.token_budget_schedule=token_budget_schedule;
        unfinished.phase1_finished_at=finished;
        let original=serde_json::to_value(&unfinished).unwrap();
        assert!(unfinished.start_a5_learning_rate(&config,Path::new("unfinished-A4/latest"))
            .unwrap_err().contains("recorded actual phase-1 finish"));
        assert_eq!(serde_json::to_value(&unfinished).unwrap(),original,"rejection never fabricates a boundary or appends history");
    }
    let mut finished=state;
    finished.phase1_steps=finished.next_step+1;
    finished.start_a5_learning_rate(&config,Path::new("finished-A4/latest")).unwrap();
    assert_eq!(finished.schedule_changes.last().unwrap().phase1_finished_at,finished.phase1_finished_at.unwrap(),
        "the actual finish is recorded even when the estimate differs");
}

#[derive(Module,Debug)]
struct TinyBackbone {stages:Vec<Linear>}
#[derive(Module,Debug)]
struct TinyEncoder {backbone:TinyBackbone}
#[derive(Module,Debug)]
struct TinyModel {encoder:TinyEncoder,mention_head:Linear,denoiser:Linear}

fn weight(device:&Device)->Linear {
    let mut linear=LinearConfig::new(1,1).with_bias(false).init(device);
    linear.weight=Param::from_tensor(Tensor::zeros([1,1],device));linear
}
fn value(linear:&Linear)->f32 {linear.weight.val().to_data().try_to_vec::<f32>().unwrap()[0]}

#[test]
fn a5_parameter_groups_update_only_new_blocks_and_mention_head_at_fast_rate_cpu() {
    let (mut state,config)=fixture();state.start_a5_learning_rate(&config,Path::new("final-A4/latest")).unwrap();
    state.consumed_tokens+=500_000;
    let device=Device::ndarray().autodiff();
    let model=TinyModel {encoder:TinyEncoder {backbone:TinyBackbone {stages:(0..20).map(|_|weight(&device)).collect()}},
        mention_head:weight(&device),denoiser:weight(&device)};
    let loss=model.encoder.backbone.stages.iter().fold(Tensor::zeros([1],&device),|loss,linear|loss+linear.weight.val().sum())
        +model.mention_head.weight.val().sum()+model.denoiser.weight.val().sum();
    let gradients=GradientsParams::from_grads(loss.backward(),&model);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_beta_1(0.0).with_beta_2(0.0).with_weight_decay(0.0).init();
    let imported=state.learning_rate(&config.train.optimizer,state.next_step);
    let rates=state.a5_module_learning_rate(imported);
    for path in ["denoiser.step_embedding.weight","denoiser.joint_circuit.relation_table"] {
        assert_eq!(rates.lr_from_param(model.denoiser.weight.id,Some(path)),imported,"new embedding rows share their imported tensor group");
    }
    for path in ["mention_header.weight","encoder.backbone.stages.100.weight","encoder.backbone.stages.110.weight",
        "encoder.backbone.stages.170.weight","encoder.backbone.stages.180.weight","encoder.backbone.stages.190.weight"] {
        assert_eq!(rates.lr_from_param(model.denoiser.weight.id,Some(path)),imported,"similar paths stay at the imported rate");
    }
    let model=optimizer.step(rates,model,gradients);
    for (index,linear) in model.encoder.backbone.stages.iter().enumerate() {
        let expected=if dre_encoder::A5_NEW_BLOCKS.contains(&index) {-1e-4}else{-1e-5};
        assert!((value(linear)-expected).abs()<1e-8,"block {} receives its declared rate",index+1);
    }
    assert!((value(&model.mention_head)+1e-4).abs()<1e-8);
    assert!((value(&model.denoiser)+1e-5).abs()<1e-8);
}

#[test]
fn indefinite_a5_rate_is_captured_once_and_survives_old_endpoint_and_resume_cpu() {
    let (mut state,config)=fixture();
    state.start_a5_learning_rate(&config,Path::new("final-A4/latest")).unwrap();
    state.consumed_tokens+=2_000_000;
    let imported=state.learning_rate(&config.train.optimizer,state.next_step);
    let history=serde_json::to_value(&state.schedule_changes).unwrap();
    state.capture_indefinite_learning_rate(&config,"current-v7/latest".into(),
        "continue until manually stopped".into(),json!({"train_indefinitely":true})).unwrap();
    assert_eq!(state.indefinite_continuation.as_ref().unwrap().a5_initialized_rate_ratio,Some(10.0));
    assert_eq!(serde_json::to_value(&state.schedule_changes).unwrap(),history,"finite A5 schedule stays untouched");
    for tokens in [20_000_000,100_000_000,1_000_000_000] {
        state.consumed_tokens=config.mentions_first.continuation_start_tokens+tokens;
        state.next_step+=1000;
        assert_eq!(state.update_learning_rate(&config.train.optimizer,state.next_step,8192),imported);
        let resumed:ResumeState=serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
        resumed.validate_indefinite_learning_rate(&config).unwrap();
        assert_eq!(resumed.update_learning_rate(&config.train.optimizer,resumed.next_step,32768),imported);
        assert_eq!(resumed.indefinite_continuation.as_ref().unwrap().a5_initialized_rate_ratio,Some(10.0));
    }
    assert!(state.capture_indefinite_learning_rate(&config,"other".into(),"recapture".into(),json!({})).is_err());
}
