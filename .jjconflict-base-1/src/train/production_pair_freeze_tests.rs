//! CPU regressions for phase-2 pair parameter freezing without cutting encoder gradients.
use super::*;
use burn::nn::{Linear,LinearConfig};
use dre_relations::{PairEncoder,PairEncoderConfig,PairFeatures,SlotTensors,TokenSpan};

#[derive(Module,Debug)]
struct Fixture {encoder:Linear,pairs:PairEncoder,denoiser:Linear,energy:Linear}

fn fixture(device:&Device)->Fixture {
    Fixture {encoder:LinearConfig::new(4,4).init(device),
        pairs:PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(device),
        denoiser:LinearConfig::new(4,2).init(device),energy:LinearConfig::new(4,1).init(device)}
}

fn slots(device:&Device)->SlotTensors {
    let layout=DocumentLayout::one_document_per_row(&[6],6);
    SlotPlan::new(&layout,&[vec![DocumentEntities {entities:vec![
        Entity::provided(vec![TokenSpan::new(0,2)]),Entity::provided(vec![TokenSpan::new(3,6)])]}]],
        &Candidates::AllOrderedPairs).unwrap().tensors(device)
}

fn input(device:&Device)->Tensor<3> {
    Tensor::from_data(TensorData::new((0..24).map(|index|(index as f32+1.0)/19.0).collect::<Vec<_>>(),[1,6,4]),device).require_grad()
}

fn objective(model:&Fixture,input:Tensor<3>,slots:&SlotTensors)->Tensor<1> {
    let encoded=model.encoder.forward(input);
    let PairFeatures {entities,pairs}=model.pairs.forward(encoded,slots);
    model.denoiser.forward(pairs.clone()).powf_scalar(2.0).sum()
        +model.energy.forward(pairs).powf_scalar(2.0).sum()*0.3+entities.powf_scalar(2.0).sum()*0.01
}

fn snapshot(module:&impl Module)->BTreeMap<u64,Vec<f32>> {
    struct Values(BTreeMap<u64,Vec<f32>>);
    impl ModuleVisitor for Values {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            self.0.insert(param.id.val(),host(param.val()));
        }
    }
    let mut values=Values(BTreeMap::new());module.visit(&mut values);values.0
}

fn assert_pair_gradients_absent(pairs:&PairEncoder,gradients:&GradientsParams) {
    struct Check<'a>(&'a GradientsParams);
    impl ModuleVisitor for Check<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            assert!(!param.is_require_grad(),"pair parameter remains trainable: {}",param.id.val());
            assert!(self.0.get::<D>(param.id).is_none(),"frozen pair gradient must be absent, not a zero tensor");
        }
    }
    pairs.visit(&mut Check(gradients));
}

fn adam(decay:f32)->ModuleOptimizer {
    AdamWConfig::new().with_beta_1(0.0).with_beta_2(0.0).with_epsilon(1e-8).with_weight_decay(decay).init()
}

fn step(mut model:Fixture,mut optimizer:ModuleOptimizer,slots:&SlotTensors,device:&Device)->(Fixture,ModuleOptimizer) {
    let gradients=GradientsParams::from_grads(objective(&model,input(device),slots).backward(),&model);
    assert_pair_gradients_absent(&model.pairs,&gradients);
    model=optimizer.step(super::super::production_import::module_learning_rate(0.02,0.01,0.1),model,gradients);
    (model,optimizer)
}

#[test]
fn exp004_phase2_pair_parameters_freeze_but_encoder_inputs_and_heads_receive_gradients_cpu() {
    let device=Device::ndarray().autodiff();device.seed(719);
    let mut model=fixture(&device);let slots=slots(&device);
    let before_pairs=snapshot(&model.pairs);
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    assert_eq!(snapshot(&model.pairs),before_pairs,"freezing must retain parameter IDs and values");
    let input=input(&device);let loss=objective(&model,input.clone(),&slots);let gradients=loss.backward();
    let input_gradient=host(input.grad(&gradients).expect("pair ops must preserve the input gradient"));
    assert!(input_gradient.iter().any(|value|value.abs()>1e-7));
    let gradients=GradientsParams::from_grads(gradients,&model);
    assert_pair_gradients_absent(&model.pairs,&gradients);
    let checks=[(model.encoder.weight.id,host(model.encoder.weight.val()),0.002f32),
        (model.denoiser.weight.id,host(model.denoiser.weight.val()),0.02),
        (model.energy.weight.id,host(model.energy.weight.val()),0.02)];
    let expected=checks.into_iter().map(|(id,values,rate)| {
        let gradient=host(gradients.get::<2>(id).expect("encoder/head gradient required"));
        assert!(gradient.iter().any(|value|value.abs()>1e-7));
        (id.val(),values.into_iter().zip(gradient).map(|(value,gradient)|value-rate*gradient/(gradient.abs()+1e-8)).collect::<Vec<_>>())
    }).collect::<BTreeMap<_,_>>();
    let mut optimizer=adam(0.0);
    model=optimizer.step(super::super::production_import::module_learning_rate(0.02,0.01,0.1),model,gradients);
    assert_eq!(snapshot(&model.pairs),before_pairs);
    let actual=snapshot(&model);
    for (id,values) in expected {for (&actual,expected) in actual[&id].iter().zip(values) {
        assert!((actual-expected).abs()<2e-6,"native family LR: actual {actual}, expected {expected}");
    }}
}

#[test]
fn exp004_phase1_pair_training_then_phase2_resume_keeps_pairs_fixed_and_replays_update_cpu() {
    if crate::test_support::run_with_cpu_default(concat!(module_path!(), "::",
        stringify!(exp004_phase1_pair_training_then_phase2_resume_keeps_pairs_fixed_and_replays_update_cpu))) { return; }
    assert_eq!(Device::default(),Device::ndarray());
    let device=Device::ndarray().autodiff();device.seed(720);
    let mut model=fixture(&device);let slots=slots(&device);let mut optimizer=adam(0.05);
    model.pairs=pair_parameters_for_phase(model.pairs,1);
    let initial_pairs=snapshot(&model.pairs);
    let gradients=GradientsParams::from_grads(objective(&model,input(&device),&slots).backward(),&model);
    assert!(model.pairs.pair_projection.weight.is_require_grad());
    assert!(gradients.get::<2>(model.pairs.pair_projection.weight.id).is_some());
    model=optimizer.step(0.02,model,gradients);
    let trained_pairs=snapshot(&model.pairs);
    assert!(trained_pairs.iter().any(|(id,value)|initial_pairs[id]!=*value),"phase 1 must still train pair parameters");
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    (model,optimizer)=step(model,optimizer,&slots,&device);
    assert_eq!(snapshot(&model.pairs),trained_pairs,"Adam state and decay must not move frozen pairs");
    let root=std::env::temp_dir().join(format!("dre-exp004-pair-freeze-cpu-{}-{}",std::process::id(),model.encoder.weight.id.val()));
    std::fs::create_dir_all(&root).unwrap();
    let weights=root.join("model.bpk");let moments=root.join("optimizer.bpk");
    model.clone().valid().save_file(&weights).unwrap();optimizer.to_record().save(&moments).unwrap();
    let mut resumed=fixture(&device).load_file(&weights);
    assert!(resumed.pairs.pair_projection.weight.is_require_grad(),"loading restores destination runtime flags, so phase policy must be reapplied");
    resumed.pairs=pair_parameters_for_phase(resumed.pairs,2);
    let resumed_optimizer=adam(0.05).load(&moments).unwrap();
    let (uninterrupted,_)=step(model,optimizer,&slots,&device);
    let (resumed,_)=step(resumed,resumed_optimizer,&slots,&device);
    assert_eq!(snapshot(&resumed.pairs),trained_pairs);
    assert_eq!(snapshot(&resumed),snapshot(&uninterrupted),"normal resume must replay the next update with pair freeze reapplied");
    std::fs::remove_dir_all(root).unwrap();
}
