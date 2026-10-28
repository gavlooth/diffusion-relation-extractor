//! Recorded A5 rates preserve A4 history and apply the fast rate only to newly initialized tensors.
use super::*;
use burn::prelude::*;
use burn::module::{Module,Param};
use burn::nn::{Linear,LinearConfig};
use burn::optim::{AdamWConfig,GradientsParams};
use burn::store::ModuleSnapshot;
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
    let mut config=config;
    config.mention_head=Some(dre_relations::mention_head::MentionHeadConfig::new(2));
    config.mentions_first.continuation_start_tokens=state.consumed_tokens;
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

#[derive(Module,Debug)]
struct TableStage {operator:dre_encoder::StageOperator}
#[derive(Module,Debug)]
struct TableBackbone {stages:Vec<TableStage>}
#[derive(Module,Debug)]
struct TableEncoder {backbone:TableBackbone}
#[derive(Module,Debug)]
struct TableModel {encoder:TableEncoder,mention_head:Linear,denoiser:Linear}

fn table_model(config:&RelationExtractorConfig,device:&Device)->TableModel {
    let stages=(0..20).map(|index| {
        let operator=if [2,7,14].contains(&index) {
            let mut module=config.encoder.backbone.lngram.clone().with_d_model(2).with_routes(1)
                .with_bits_per_route(1).with_memory_dim(1).with_smoothing(false).init(device);
            for table in &mut module.tables {
                table.weight=table.weight.clone().map(|value|Tensor::ones(value.dims(),&value.device())).set_require_grad(true);
            }
            module.key.weight=module.key.weight.map(|value|Tensor::ones(value.dims(),&value.device())).set_require_grad(true);
            dre_encoder::StageOperator::Lngram(module)
        } else {
            dre_encoder::StageOperator::SwiGlu(config.encoder.backbone.swiglu.clone().with_d_model(2).with_d_ff(4).init(device))
        };
        TableStage {operator}
    }).collect();
    let ones=|| {
        let mut linear=weight(device);
        linear.weight=linear.weight.map(|value|Tensor::ones(value.dims(),&value.device())).set_require_grad(true);linear
    };
    TableModel {encoder:TableEncoder {backbone:TableBackbone {stages}},mention_head:ones(),denoiser:ones()}
}

/// Real Lngram tables and readout weights under the same module paths used by production.
fn table_parameters(model:&TableModel)->Vec<(String,Param<Tensor<2>>,bool)> {
    let mut parameters=Vec::new();
    for (index,stage) in model.encoder.backbone.stages.iter().enumerate() {
        if let dre_encoder::StageOperator::Lngram(module)=&stage.operator {
            let prefix=format!("encoder.backbone.stages.{index}.operator.Lngram");
            for (order,table) in module.tables.iter().enumerate() {
                parameters.push((format!("{prefix}.tables.{order}.weight"),table.weight.clone(),true));
            }
            parameters.push((format!("{prefix}.key.weight"),module.key.weight.clone(),false));
        }
    }
    parameters.push(("mention_head.weight".into(),model.mention_head.weight.clone(),false));
    parameters.push(("denoiser.weight".into(),model.denoiser.weight.clone(),false));
    parameters
}

fn table_gradients(model:&TableModel,row:usize,gain:f64,device:&Device)->GradientsParams {
    let loss=table_parameters(model).into_iter().fold(Tensor::zeros([1],device),|loss,(_,parameter,is_table)| {
        let selected=if is_table {parameter.val().narrow(0,row,1)}else{parameter.val()};
        loss+selected.sum()*gain
    });
    GradientsParams::from_grads(loss.backward(),model)
}

fn assert_same_adam_state(left:&ModuleOptimizer,right:&ModuleOptimizer) {
    use burn::store::burn_pack::Reader;
    let left=Reader::from_bytes(left.into_bytes().unwrap()).unwrap();
    let right=Reader::from_bytes(right.into_bytes().unwrap()).unwrap();
    assert_eq!(left.metadata(),right.metadata(),"parameter IDs and canonical paths survive restart/conversion");
    assert_eq!(left.scalars(),right.scalars(),"rank and per-parameter time survive restart/conversion");
    let mut left_names=left.tensor_names();left_names.sort();
    let mut right_names=right.tensor_names();right_names.sort();assert_eq!(left_names,right_names);
    for name in left_names {
        assert_eq!(left.tensor_data(name).unwrap(),right.tensor_data(name).unwrap(),"Adam moment {name}");
    }
}

fn production_lngram_table_profile_restart(device:Device) {
    let device=device.autodiff();
    // The third case is an explicit legacy-common -> reference-group import, not an ordinary resume.
    for (before_rule,after_rule) in [(false,false),(true,true),(false,true)] {
        let (mut state,mut config)=fixture();state.start_a5_learning_rate(&config,Path::new("final-A4/latest")).unwrap();
        config.train.optimizer.beta_1=0.5;config.train.optimizer.beta_2=0.75;
        config.train.optimizer.epsilon=1e-8;config.train.optimizer.weight_decay=0.2;
        config.train.optimizer.lngram_tables_reference_rule=before_rule;
        let mut model=table_model(&config,&device);
        let mut optimizer=production_optimizer(&config.train.optimizer);
        let parameters=table_parameters(&model);
        let ids=parameters.iter().map(|(path,p,_)|(path.clone(),p.id)).collect::<Vec<_>>();
        let mut expected=parameters.iter().map(|(_,p,_)| {
            let elements=p.val().dims().iter().product();
            (vec![1.0f64;elements],vec![0.0f64;elements],vec![0.0f64;elements])
        }).collect::<Vec<_>>();
        let root=std::env::temp_dir().join(format!("dre-lngram-group-{}-{before_rule}-{after_rule}",std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path=root.join(OPTIMIZER_FILE);
        for (step,(row,gain,lr)) in [(0,1.0,0.01),(1,2.0,0.006),(1,-0.5,0.002)].into_iter().enumerate() {
            let rates=state.a5_module_learning_rate(lr);
            let parameters=table_parameters(&model);
            let previous_first=parameters.iter().map(|(_,p,_)|p.val().to_data().try_to_vec::<f32>().unwrap()[0]).collect::<Vec<_>>();
            for (index,(name,parameter,is_table)) in parameters.iter().enumerate() {
                let module_lr=lr*if name.starts_with("mention_head.") {10.0}else{1.0};
                assert_eq!(rates.lr_from_param(parameter.id,Some(name)),module_lr);
                let reference_table=*is_table&&config.train.optimizer.lngram_tables_reference_rule;
                let effective_lr=module_lr*if reference_table {crate::config::LNGRAM_TABLE_LEARNING_RATE_MULTIPLIER}else{1.0};
                let decay=if reference_table {0.0}else{config.train.optimizer.weight_decay as f32 as f64};
                let columns=parameter.val().dims()[1];
                let (values,moment_1,moment_2)=&mut expected[index];
                for element in 0..values.len() {
                    let gradient=if !*is_table||element/columns==row {gain}else{0.0};
                    moment_1[element]=0.5*moment_1[element]+0.5*gradient;
                    moment_2[element]=0.75*moment_2[element]+0.25*gradient*gradient;
                    let first=moment_1[element]/(1.0-0.5f64.powi((step+1) as i32));
                    let second=moment_2[element]/(1.0-0.75f64.powi((step+1) as i32));
                    values[element]=values[element]*(1.0-effective_lr*decay)
                        -effective_lr*first/(second.sqrt()+config.train.optimizer.epsilon as f32 as f64);
                }
            }
            let gradients=table_gradients(&model,row,gain,&device);
            let mut restarted=production_optimizer(&config.train.optimizer);
            if step>0 {
                restarted=restarted.load(&path).unwrap();
                assert_same_adam_state(&optimizer,&restarted);
            }
            let replay=if step>0 {
                let replay=model.clone();let gradients=table_gradients(&replay,row,gain,&device);
                Some(restarted.step(rates.clone(),replay,gradients))
            } else {None};
            model=optimizer.step(rates,model,gradients);
            for (index,(name,parameter,is_table)) in table_parameters(&model).iter().enumerate() {
                assert_eq!(parameter.id,ids[index].1,"{name}: parameter ID must not change");
                let values=parameter.val().to_data().try_to_vec::<f32>().unwrap();
                for (got,reference) in values.iter().zip(&expected[index].0) {
                    assert!((*got as f64-reference).abs()<2e-6,"{name} step {step}: {got} != {reference}");
                }
                if *is_table {
                    if before_rule&&config.train.optimizer.lngram_tables_reference_rule {
                        assert_eq!(values[2],1.0,"never-hit nonzero table rows do not decay");
                    }
                    if step>0 {assert!(values[0]<previous_first[index],"previously hit row still receives its retained momentum update");}
                }
                if let Some(replay)=&replay {
                    let replay_parameters=table_parameters(replay);
                    assert_eq!(parameter.val().to_data(),replay_parameters[index].1.val().to_data(),"restart replays {name} exactly");
                }
            }
            if step>0 {assert_same_adam_state(&optimizer,&restarted);}
            optimizer.save(&path).unwrap();
            if step==0 {
                config.train.optimizer.lngram_tables_reference_rule=after_rule;
                let converted=production_optimizer(&config.train.optimizer).load(&path).unwrap();
                assert_same_adam_state(&optimizer,&converted);
                optimizer=converted;
                let saved=serde_json::to_vec(&state).unwrap();state=serde_json::from_slice(&saved).unwrap();
            }
        }
        drop(optimizer);std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn production_lngram_table_profile_lr_decay_momentum_and_restart_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::",
        stringify!(production_lngram_table_profile_lr_decay_momentum_and_restart_cpu))) {return;}
    production_lngram_table_profile_restart(Device::ndarray());
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn production_lngram_table_profile_lr_decay_momentum_and_restart_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    production_lngram_table_profile_restart(dre_core::gpu_device());
}

#[derive(Module,Debug)]
struct ReplacementRateCircuit {transition_logits:Param<Tensor<2>>,gates:Vec<Linear>,relation_table:Linear}
#[derive(Module,Debug)]
struct ReplacementRateDenoiser {joint_circuit:ReplacementRateCircuit}
#[derive(Module,Debug)]
struct ReplacementRateModel {encoder:TableEncoder,denoiser:ReplacementRateDenoiser}

#[test]
fn v10_fresh_mixers_and_shared_circuit_use_recorded_initialized_rate_cpu() {
    use burn::module::ModuleVisitor;
    let (mut state,config)=fixture();
    state.start_a5_learning_rate(&config,Path::new("final-A4/latest")).unwrap();
    state.consumed_tokens+=500_000;
    let device=Device::ndarray().autodiff();
    let mut encoder=table_model(&config,&device).encoder;
    encoder.backbone.stages[3].operator=dre_encoder::StageOperator::KronHolaBidir(
        dre_kron_hola::BidirKronHolaConfig::new().with_d_model(2).with_heads(1).init(&device));
    let model=ReplacementRateModel {encoder,denoiser:ReplacementRateDenoiser {joint_circuit:ReplacementRateCircuit {
        transition_logits:Param::from_tensor(Tensor::zeros([2,2],&device)),
        gates:vec![weight(&device),weight(&device)],relation_table:weight(&device)}}};
    struct Sum {loss:Tensor<1>}
    impl ModuleVisitor for Sum {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            self.loss=self.loss.clone()+param.val().sum();
        }
    }
    let mut objective=Sum {loss:Tensor::zeros([1],&device)};
    model.visit(&mut objective);
    let gradients=GradientsParams::from_grads(objective.loss.backward(),&model);
    let imported=state.learning_rate(&config.train.optimizer,state.next_step);
    let old=model.collect(None,None,false);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_beta_1(0.0).with_beta_2(0.0).with_weight_decay(0.0).init();
    let model=optimizer.step(state.a5_module_learning_rate(imported),model,gradients);
    let new=model.collect(None,None,false);
    for (old,new) in old.iter().zip(&new) {
        assert_eq!(old.name,new.name);
        let original_new_block=dre_encoder::A5_NEW_BLOCKS.iter()
            .any(|index|old.name.starts_with(&format!("encoder.backbone.stages.{index}.")));
        let fresh=old.name.contains(".operator.KronHolaBidir.")
            ||old.name=="denoiser.joint_circuit.transition_logits"
            ||old.name.starts_with("denoiser.joint_circuit.gates.1.");
        let expected=imported*if fresh||original_new_block {10.0}else{1.0};
        let before=old.to_bytes().unwrap();
        let after=new.to_bytes().unwrap();
        for (before,after) in before.chunks_exact(4).zip(after.chunks_exact(4)) {
            let before=f32::from_le_bytes(before.try_into().unwrap());
            let after=f32::from_le_bytes(after.try_into().unwrap());
            assert!(((before-after) as f64-expected).abs()<1e-6,"{}: update {} != {expected}",old.name,before-after);
        }
    }
}
