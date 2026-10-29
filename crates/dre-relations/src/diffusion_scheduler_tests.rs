//! CPU integration checks for exact proposals, absorbing fields, and the fixed-endpoint optimization.
use super::*;
use burn::module::{Module,ModuleVisitor,Param};
use crate::denoiser::AnnotationDenoiserConfig;
use crate::pointer::{PointerEndpoint,SourcePointerDocument};
use crate::joint_circuit::JointGoldEvents;
use crate::training::{DenoiserTrainingConfig,query_chain::QueryForwardInputs};
use dre_core::{BatchLayout,DocumentLayout};

struct Fixture {model:AnnotationDenoiser,plan:SlotPlan,slots:SlotTensors,pairs:PairFeatures,
    cache:DocumentCache,context:SourcePointerContext,schedule:DenoiseSchedule}
fn fixture(device:&Device)->Fixture {fixture_with_state(device,None)}
fn fixture_with_state(device:&Device,state_circuit_states:Option<usize>)->Fixture {
    let layout=DocumentLayout::packed(vec![vec![2,2],vec![1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![0]]).unwrap();let slots=plan.tensors(device);
    let mut model=AnnotationDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(2).with_refinement_steps(10).with_max_refinement_steps(10).with_slot_chunk(1)
        .with_state_circuit_states(state_circuit_states).init(device);
    defer_fixture_actions(&mut model,device);
    let source=Tensor::from_data(TensorData::new((0..16).map(|index|(index as f32*0.37).sin()).collect::<Vec<_>>(),[2,4,2]),device);
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument {row:0,document:1,first_token:2,text:"éx",token_offsets:&[(0,2),(2,3)]},
        SourcePointerDocument {row:1,document:0,first_token:0,text:"Z",token_offsets:&[(0,1)]},
    ],model.pointer_head.none.val()).unwrap();
    let cache=model.prepare(source.clone(),source,&BatchLayout::new(layout,device));let pairs=model.source_pairs(&plan);
    Fixture {model,plan,slots,pairs,cache,context,schedule:DenoiseSchedule {steps:10,eta:0.5,temperature:1.0,slot_chunk:1}}
}
fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32>{tensor.to_data().try_to_vec_as::<f32>().unwrap()}
fn ints<const D:usize>(tensor:&Tensor<D,Int>)->Vec<i64>{tensor.to_data().try_to_vec_as::<i64>().unwrap()}
fn close(actual:&[f32],expected:&[f32],tolerance:f32) {
    assert_eq!(actual.len(),expected.len());
    for (index,(&a,&e)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite()&&e.is_finite(){assert!((a-e).abs()<=tolerance*(1.0+e.abs()),"{index}: {a} != {e}");}
        else{assert_eq!(a,e,"{index}");}
    }
}
fn uniforms(device:&Device,n:usize)->Vec<Tensor<3>> {
    (0..n).map(|round|Tensor::from_data(TensorData::new((0..20).map(|field|
        ((round*13+field*7)%97) as f32/97.0).collect::<Vec<_>>(),[2,2,5]),device)).collect()
}
fn action_uniforms(device:&Device,n:usize)->Vec<Tensor<3>> {
    (0..n).map(|_|Tensor::full([2,2,2],0.5,device)).collect()
}
fn defer_fixture_actions(model:&mut AnnotationDenoiser,device:&Device) {
    for head in [&mut model.refinement_actions.span,&mut model.refinement_actions.relation] {
        head.weight=Param::from_tensor(Tensor::zeros([32,2],device));
        head.bias=Some(Param::from_tensor(Tensor::from_floats([100.0f32,0.0],device)));
    }
}
fn observations()->Vec<[Option<PointerEndpoint>;4]> {
    let point=|token,byte_offset|Some(PointerEndpoint {token,byte_offset});
    vec![[point(0,0),point(1,1),point(4,0),point(4,0)],
        [point(2,0),point(2,2),point(3,0),point(3,1)],[None;4],[None;4]]
}


#[test]
fn independently_committed_endpoints_are_exact_and_deferred_proposals_do_not_leak_cpu() {
    let device=Device::ndarray();let f=fixture(&device);
    let state=SoftState::initial(&f.plan,&f.slots,3,None,&device);let pointers=PointerState::masked(&f.context);
    let supplied=pointers.circuit_evidence(&f.slots.slot_valid);let mut commit=CommitState::empty(2,2,&device);
    let proposed=Tensor::from_data(TensorData::new(vec![0i32,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[2,2,5]),&device);
    let selected=Tensor::from_data(TensorData::new((0..20).map(|i|i==1).collect::<Vec<_>>(),[2,2,5]),&device);
    let bytes=Tensor::<3,Int>::zeros([2,2,4],&device).slice_assign([0..1,0..1,0..1],Tensor::ones([1,1,1],&device));
    commit.write(&proposed,&bytes,&Tensor::zeros([2,2,28],&device),&selected,0);
    let output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&state,&pointers,&f.context,&commit,1);
    let (next,pointers)=advance_committed_state(&state,&pointers,&output,&commit,&supplied,&f.schedule,&f.slots.slot_valid,&f.slots.slot_valid,true);
    assert_eq!(&host(&pointers.visibility)[..4],&[1.0,0.0,0.0,0.0]);
    assert_eq!(&host(&pointers.token[0])[..5],&[0.0,1.0,0.0,0.0,0.0]);
    let original=f.model.queries_pointer_committed(&f.pairs,&f.cache,&f.slots,&next,&pointers,&f.context,&commit);
    let mut dirty=pointers.clone();for field in 1..4 {dirty.token[field]=Tensor::full(dirty.token[field].dims(),f32::NAN,&device);}
    let hidden=f.model.queries_pointer_committed(&f.pairs,&f.cache,&f.slots,&next,&dirty,&f.context,&commit);
    close(&host(&original),&host(&hidden),0.0);
    let old=ints(&commit.values);commit.write(&Tensor::zeros([2,2,5],&device),&Tensor::zeros([2,2,4],&device),
        &Tensor::zeros([2,2,28],&device),&selected,2);assert_eq!(ints(&commit.values),old);
    assert_eq!(ints(&commit.bytes),ints(&bytes));
    assert_eq!(ints(&commit.rounds)[1],1,"later calls preserve the actual endpoint writing call");
}

struct ObservedEndpointRun {values:Vec<Vec<f32>>,decisions:Vec<Vec<i64>>,gradients:Vec<Vec<f32>>,next_random:Vec<f32>}
struct Gradients<'a>{gradients:&'a burn::tensor::Gradients,values:Vec<Vec<f32>>}
impl ModuleVisitor for Gradients<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        let value=param.val();self.values.push(value.grad(self.gradients).map(|gradient|host(&gradient))
            .unwrap_or_else(||vec![0.0;value.dims().iter().product()]));
    }
}
fn observed_endpoint_run(device:&Device,optimized:bool,zero_mass:bool,detach:bool)->ObservedEndpointRun {
    device.seed(20261028);let mut f=fixture(device);
    let source=f.context.h_final.clone().require_grad();let [b,_,h]=source.dims();
    f.context.values=Tensor::cat(vec![source.clone(),f.model.pointer_head.none.val().reshape([1,1,h]).expand([b,1,h])],1);
    f.context.offset_features=f.context.offset_features.clone().require_grad();
    struct Initialize;impl ModuleVisitor for Initialize {fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){let _=param.val();}}
    f.model.visit(&mut Initialize);device.seed(8172);
    let mut pointers=PointerState::initial(&f.context,&observations()).unwrap();
    assert!(pointers.all_endpoints_observed());if !optimized {pointers.fixed_fields=None;}
    let mut annotations=SoftState::initial(&f.plan,&f.slots,3,None,device);annotations.step=annotations.step.add_scalar(3);
    let supplied=pointers.circuit_evidence(&f.slots.slot_valid);let tables=f.model.joint_circuit.endpoint_tables(&f.context);
    let mut commit=CommitState::empty(2,2,device);let draws=uniforms(device,7);
    let domains=RelationDomains::all(&f.plan,3,0,device);let action_draws=action_uniforms(device,7);
    let window=RefinementWindow {first_round:3,end_round:10,spans_only:false};
    let events=JointGoldEvents::from_host(vec![1],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
    let mut loss=Tensor::zeros([1],device);let mut values=Vec::new();let mut decisions=Vec::new();
    let mut observed_potentials=Vec::new();
    for round in 3..10 {
        let fields=f.model.pointer_head.fields(&pointers,&f.context);
        loss=loss+(fields.0.clone().square().sum()+fields.1.clone().square().sum())*(round+1) as f64;
        values.extend([host(&fields.0),host(&fields.1)]);
        let mut output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&annotations,&pointers,&f.context,&commit,1);
        let token=Tensor::zeros(output.pointers.token[0].dims(),device).require_grad();
        output.pointers.token[0]=output.pointers.token[0].clone()+token.clone();
        if zero_mass {output.pointers.token[0]=output.pointers.token[0].clone().slice_assign([0..1,0..1,0..1],Tensor::full([1,1,1],f32::NEG_INFINITY,device));}
        let readout=refinement_transition_window(&annotations,&pointers,output,&mut commit,&f.context,&domains,&f.model,&tables,&supplied,
            &f.schedule,0,&f.slots.slot_valid,round,&draws[round-3],&action_draws[round-3],detach,window);
        loss=loss+readout.circuit.joint_event_nll(&events,&supplied).sum()/7.0;
        if zero_mass {
            let invalid=JointGoldEvents::from_host(vec![0],vec![1,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
            assert!(!host(&readout.circuit.joint_event_nll(&invalid,&supplied))[0].is_finite());
            assert_eq!(readout.committed.clone().slice([0..1,0..1]).int().sum().into_scalar::<i64>(),0);
        }
        for tensor in [&readout.output.hidden,&readout.output.annotations.relation,&readout.annotations.relation,
            &readout.annotations.evidence_start,&readout.annotations.evidence_end,&readout.pointers.visibility,readout.conditional_relation()] {
            values.push(host(tensor));
        }
        for field in 0..4 {values.push(host(&readout.conditional_tokens()[field]));values.push(host(&readout.pointers.token[field]));}
        decisions.extend([ints(&readout.proposals),ints(&readout.commit.values),ints(&readout.commit.rounds),
            ints(&readout.committed.clone().int()),ints(&readout.candidates.clone().int())]);
        observed_potentials.push(token);
        annotations=readout.annotations;pointers=readout.pointers;
    }
    values.push(host(&loss));let next_random=host(&Tensor::<3>::random([1,1,8],burn::tensor::Distribution::Uniform(0.0,1.0),device));
    let gradients=loss.backward();let mut visitor=Gradients {gradients:&gradients,values:vec![host(&source.grad(&gradients).unwrap())]};
    for potential in observed_potentials {
        if let Some(gradient)=potential.grad(&gradients){assert!(host(&gradient).iter().all(|&value|value==0.0));}
    }
    f.model.visit(&mut visitor);
    ObservedEndpointRun {values,decisions,gradients:visitor.values,next_random}
}
fn observed_endpoint_chain_case(device:&Device) {
    for detach in [false,true] {for zero_mass in [false,true] {
        let expected=observed_endpoint_run(device,false,zero_mass,detach);let actual=observed_endpoint_run(device,true,zero_mass,detach);
        assert_eq!(actual.decisions,expected.decisions);assert_eq!(actual.next_random,expected.next_random);
        for (a,e) in actual.values.iter().zip(&expected.values){close(a,e,4e-5);}
        assert_eq!(actual.gradients.len(),expected.gradients.len());
        for (a,e) in actual.gradients.iter().zip(&expected.gradients){assert!(a.iter().chain(e).all(|value|value.is_finite()));close(a,e,1e-4);}
    }}
}
#[test]
fn learned_observed_endpoint_values_decisions_rng_and_gradients_cpu(){observed_endpoint_chain_case(&Device::ndarray().autodiff());}
#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA; requires DRE_TEST_GPU=1"]
fn learned_observed_endpoint_values_decisions_rng_and_gradients_cuda(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));observed_endpoint_chain_case(&dre_core::gpu_device().autodiff());
}

#[test]
fn neural_temperature_is_applied_before_circuit_normalization_only_cpu() {
    let device=Device::ndarray();let f=fixture(&device);let pointers=PointerState::initial(&f.context,&observations()).unwrap();
    let state=SoftState::initial(&f.plan,&f.slots,3,None,&device);let supplied=pointers.circuit_evidence(&f.slots.slot_valid);
    let tables=f.model.joint_circuit.endpoint_tables(&f.context);let output=f.model.step_pointer(&f.pairs,&f.cache,&f.slots,&state,&pointers,&f.context,1);
    let schedule=DenoiseSchedule {temperature:2.0,..f.schedule};let draw=&uniforms(&device,1)[0];
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let call=f.model.joint_circuit.call(output.hidden.clone(),output.annotations.relation.clone()/2.0,
        &output.pointers.token.each_ref().map(|field|field.clone()/2.0),&tables,&f.slots.slot_valid,&supplied);
    let expected=call.prepared_decisions(&supplied).sample_observed_endpoints(draw);
    let actual=refinement_transition_window(&state,&pointers,output,&mut CommitState::empty(2,2,&device),&f.context,&domains,&f.model,&tables,
        &supplied,&schedule,0,&f.slots.slot_valid,0,draw,&action_uniforms(&device,1)[0],false,RefinementWindow::full(10));
    assert_eq!(ints(&actual.proposals),ints(&expected.values));
}

struct CachedRun {
    values:Vec<Vec<f32>>,decisions:Vec<Vec<i64>>,gradients:Vec<Vec<f32>>,next_random:Vec<f32>,
    forward_steps:u64,loss_steps:u64,
}
fn cached_rollout_run(device:&Device,optimized:bool,spans_only:bool)->CachedRun {
    device.seed(20261024);let mut f=fixture(device);
    let source=f.context.h_final.clone().require_grad();let [b,_,h]=source.dims();
    f.context.values=Tensor::cat(vec![source.clone(),f.model.pointer_head.none.val().reshape([1,1,h]).expand([b,1,h])],1);
    struct Initialize;impl ModuleVisitor for Initialize {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {let _=param.val();}
    }
    f.model.visit(&mut Initialize);device.seed(8271);
    let observed=if spans_only {vec![[None;4];4]}else{observations()};
    let window=if spans_only {RefinementWindow {first_round:0,end_round:3,spans_only:true}}
        else{RefinementWindow {first_round:3,end_round:10,spans_only:false}};
    let draws=uniforms(device,window.len());
    let action_draws=action_uniforms(device,window.len());let domains=RelationDomains::all(&f.plan,3,0,device);
    let before=burn::backend::autodiff::profile::registration_counts().0;
    let rounds=if optimized {
        let inputs=QueryForwardInputs {plan:&f.plan,slots:&f.slots,pairs:&f.pairs,cache:&f.cache,
            context:&f.context,relation_domains:&domains,observed:&observed,proposal_uniforms:&draws,action_uniforms:&action_draws,state_schedule:None};
        let config=DenoiserTrainingConfig::new().with_detach_between_steps(true);
        if spans_only {f.model.joint_query_forward_window(inputs,&f.schedule,&config,0,window,None).unwrap().rounds}
        else{f.model.joint_query_forward_supplied_window(inputs,&f.schedule,&config,0,window,None,None).unwrap().rounds}
    }else{
        let mut pointers=PointerState::initial(&f.context,&observed).unwrap();
        let supplied=pointers.circuit_evidence(&f.slots.slot_valid);
        let tables=f.model.joint_circuit.endpoint_tables(&f.context);
        let mut annotations=SoftState::initial(&f.plan,&f.slots,3,None,device);
        annotations.step=annotations.step.add_scalar(window.first_round as i64);
        let mut commit=CommitState::empty(2,2,device);let mut rounds=Vec::new();
        for round in window.first_round..window.end_round {
            let output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&annotations,&pointers,&f.context,&commit,1);
            // The original circuit rebuilt its relation transform on every call.
            let tables=tables.clone();
            let next=refinement_transition_window(&annotations,&pointers,output,&mut commit,&f.context,&domains,&f.model,&tables,
                &supplied,&f.schedule,0,&f.slots.slot_valid,round,&draws[round-window.first_round],&action_draws[round-window.first_round],true,window);
            annotations=next.annotations.clone();pointers=next.pointers.clone();rounds.push(next);
        }
        rounds
    };
    let after_forward=burn::backend::autodiff::profile::registration_counts().0;
    let known=if spans_only {[false,true,true,true,true]}else{[true,false,false,false,false]};
    let events=JointGoldEvents::from_host(vec![0,0,1],
        vec![1,0,1,0,1,2,1,1,0,1,2,2,2,3,3],vec![0,0,1],known.repeat(2),2,device);
    let coverage=JointGoldEvents::from_host(vec![0,1],vec![0,0,1,0,0,0,2,2,0,0],
        vec![0,1],[false,true,true,false,false].repeat(2),2,device);
    let prepared=optimized.then(||rounds[0].circuit.prepare_events(&events,&rounds[0].supplied));
    let coverage_prepared=(optimized&&spans_only).then(||rounds[0].circuit.prepare_events(&coverage,&rounds[0].supplied));
    let mut loss=Tensor::zeros([1],device);let mut values=Vec::new();let mut decisions=Vec::new();
    for round in &rounds {
        for tensor in [&round.output.hidden,&round.output.annotations.relation,&round.output.annotations.evidence_start,
            &round.output.annotations.evidence_end,&round.annotations.relation,&round.annotations.visibility,&round.pointers.visibility] {
            values.push(host(tensor));
        }
        for field in 0..4 {
            for tensor in [&round.output.pointers.token[field],&round.output.pointers.byte[field],
                &round.output.pointers.byte_queries[field],&round.pointers.token[field]] {values.push(host(tensor));}
        }
        if optimized&&!spans_only {assert!(round.conditional_relation.is_none()&&round.conditional_tokens.is_none());}
        decisions.extend([ints(&round.proposals),ints(&round.committed.clone().int()),ints(&round.candidates.clone().int()),
            ints(&round.commit.values),ints(&round.commit.bytes),ints(&round.commit.rounds)]);
        let nll=if let Some(events)=&prepared {round.joint_event_nll(events)}
            else{round.circuit.joint_event_nll(&events,&round.supplied)};
        loss=loss+nll.sum()/window.len() as f64;
        if spans_only {
            let nll=if let Some(events)=&coverage_prepared {round.joint_event_nll(events)}
                else{round.circuit.joint_event_nll(&coverage,&round.supplied)};
            loss=loss+nll.sum()/window.len() as f64;
        }
    }
    let after_loss=burn::backend::autodiff::profile::registration_counts().0;
    let pointers=&rounds[0].pointers;
    assert_eq!(pointers.host_observations(),Some(observed.as_slice()));
    let second=pointers.slot_view(0,0..2).slot_view(0,1..2);
    assert_eq!(second.host_observations(),Some(&observed[1..2]));
    let reordered=PointerState::cat_rows(&[second,pointers.slot_view(0,0..1)]);
    assert_eq!(reordered.host_observations(),Some([observed[1],observed[0]].as_slice()));
    values.push(host(&loss));
    let next_random=host(&Tensor::<1>::random([8],burn::tensor::Distribution::Uniform(0.0,1.0),device));
    let gradients=loss.backward();
    let mut visitor=Gradients {gradients:&gradients,values:vec![host(&source.grad(&gradients).unwrap())]};
    f.model.visit(&mut visitor);
    CachedRun {values,decisions,gradients:visitor.values,next_random,
        forward_steps:after_forward-before,loss_steps:after_loss-after_forward}
}

#[test]
fn cached_a5_rounds_preserve_values_gradients_rng_and_commitments_cpu() {
    let device=Device::ndarray().autodiff();
    for spans_only in [true,false] {
        let expected=cached_rollout_run(&device,false,spans_only);
        let actual=cached_rollout_run(&device,true,spans_only);
        assert_eq!(actual.decisions,expected.decisions);assert_eq!(actual.next_random,expected.next_random);
        assert_eq!(actual.values.len(),expected.values.len());
        for (actual,expected) in actual.values.iter().zip(&expected.values) {
            assert_eq!(actual.len(),expected.len());
            for (actual,expected) in actual.iter().zip(expected) {assert_eq!(actual.to_bits(),expected.to_bits());}
        }
        assert_eq!(actual.gradients.len(),expected.gradients.len());
        for (actual,expected) in actual.gradients.iter().zip(&expected.gradients) {close(actual,expected,1e-4);}
        eprintln!("A5 {} fixture tape steps: forward {} -> {}; joint losses {} -> {}",
            if spans_only {"source (3 rounds)"}else{"supplied pair (7 rounds)"},
            expected.forward_steps,actual.forward_steps,expected.loss_steps,actual.loss_steps);
        if expected.forward_steps>0 {assert!(actual.forward_steps<expected.forward_steps);}
        if spans_only&&expected.loss_steps>0 {assert!(actual.loss_steps<expected.loss_steps);}
    }
}

fn shared_endpoint_tables_run(device:&Device,shared:bool)->(Vec<f32>,Vec<Vec<f32>>) {
    device.seed(20261029);let mut f=fixture(device);
    let source=f.context.h_final.clone().require_grad();let [b,_,h]=source.dims();
    f.context.values=Tensor::cat(vec![source.clone(),f.model.pointer_head.none.val().reshape([1,1,h]).expand([b,1,h])],1);
    let hidden=Tensor::from_data(TensorData::new(vec![0.1f32;8],[2,2,2]),device);
    let relation=Tensor::from_data(TensorData::new((0..12).map(|i|i as f32/17.0).collect::<Vec<_>>(),[2,2,3]),device);
    let token=std::array::from_fn(|field|Tensor::from_data(TensorData::new(
        (0..20).map(|i|((i+field)%7) as f32/11.0).collect::<Vec<_>>(),[2,2,5]),device));
    let tables=f.model.joint_circuit.endpoint_tables(&f.context);
    let empty=CircuitEvidence::empty(2,2,device);
    let call=f.model.joint_circuit.call(hidden.clone(),relation.clone(),&token,&tables,&f.slots.slot_valid,&empty);
    let gold=JointGoldEvents::from_host(vec![0,1],vec![1,0,1,0,1,2,2,2,3,3],vec![0,1],vec![true;10],2,device);
    let source_loss=call.joint_nll_from_call(&gold,&empty).0;
    let layout=DocumentLayout::packed(vec![vec![1],vec![2,2]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1],vec![1,1]]).unwrap();let slots=plan.tensors(device);
    let context=f.context.for_rows_plan(&[1,0],&plan).unwrap();
    let selected=if shared {call.endpoint_tables(&f.context).for_rows(&[1,0],&context)}
        else{f.model.joint_circuit.endpoint_tables(&context)};
    let call=f.model.joint_circuit.call(hidden,relation,&token,&selected,&slots.slot_valid,&empty);
    let gold=JointGoldEvents::from_host(vec![0,2,3],
        vec![1,0,0,0,0,1,0,1,0,1,2,2,2,3,3],vec![0,1,2],vec![true;15],3,device);
    let pair_loss=call.joint_nll_from_call(&gold,&empty).0;
    let values=host(&(source_loss.clone()+pair_loss.clone()));let gradients=(source_loss+pair_loss).backward();
    let mut visitor=Gradients {gradients:&gradients,values:vec![host(&source.grad(&gradients).unwrap())]};
    f.model.visit(&mut visitor);(values,visitor.values)
}

#[test]
fn shared_endpoint_tables_preserve_multi_document_reordered_row_gradients_cpu() {
    let device=Device::ndarray().autodiff();
    let (expected,expected_gradients)=shared_endpoint_tables_run(&device,false);
    let (actual,actual_gradients)=shared_endpoint_tables_run(&device,true);
    assert_eq!(actual.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|value|value.to_bits()).collect::<Vec<_>>());
    assert_eq!(actual_gradients.len(),expected_gradients.len());
    for (actual,expected) in actual_gradients.iter().zip(&expected_gradients) {close(actual,expected,1e-4);}
}

#[path="refinement_action_tests.rs"]
mod learned_actions;

/// Unresolved endpoints add the state-circuit expectation to MASK; committed ones stay exact.
#[test]
fn state_circuit_soft_inputs_extend_mask_only_for_unresolved_fields_cpu() {
    let device=Device::ndarray();let f=fixture_with_state(&device,Some(2));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let pointers=PointerState::masked(&f.context);let supplied=pointers.circuit_evidence(&f.slots.slot_valid);
    let mut commit=CommitState::empty(2,2,&device);
    // Row 0, query 0 commits SS = token 0.
    commit.known=Tensor::from_data(TensorData::new((0..20).map(|index|index==1).collect::<Vec<_>>(),[2,2,5]),&device);
    let potentials=f.model.state_circuit.as_ref().unwrap().potentials(f.pairs.pairs.clone(),&f.context,&domains,&f.slots.slot_valid);
    let readout=crate::state_circuit::StateCircuit::read(&potentials,&std::array::from_fn(|_|None),
        &commit.evidence(&supplied,&f.slots.slot_valid),Tensor::ones([5],&device));
    let (hard_subject,hard_object)=f.model.pointer_head.fields_committed(&pointers,&f.context,&commit);
    let (soft_subject,soft_object)=f.model.pointer_head.fields_committed_soft(&pointers,&f.context,&commit,Some(&readout));
    let expected=readout.tokens.each_ref().map(|log|host(&log.clone().exp().matmul(f.context.values.clone())));
    let (hard,soft)=([host(&hard_subject),host(&hard_object)],[host(&soft_subject),host(&soft_object)]);
    for role in 0..2 {for query in 0..4 {for channel in 0..2 {
        let index=query*2+channel;
        let added=(0..2).map(|end|{
            let field=role*2+end;
            if query>=2||(field==0&&query==0) {0.0}else{expected[field][index]*0.5}
        }).sum::<f32>();
        close(&[soft[role][index]],&[hard[role][index]+added],1e-5);
    }}}
    assert!(host(&readout.tokens[0])[0].abs()<1e-6,"committed SS reads as its value");
}

/// A closed (initial) gate makes the state circuit invisible: every call's outputs equal the
/// model without it, so an imported v9 model keeps its function until the gate opens.
#[test]
fn state_circuit_closed_gate_reproduces_the_model_without_it_cpu() {
    let device=Device::ndarray();let with=fixture_with_state(&device,Some(2));
    let mut without=with.model.clone();without.state_circuit=None;
    assert!(host(&with.model.state_circuit.as_ref().unwrap().input_gate.val()).iter().all(|&gate|gate==0.0));
    let domains=RelationDomains::all(&with.plan,3,0,&device);
    let run=|model:&AnnotationDenoiser|model.run_pointer_window_with_hooks(&with.plan,&with.pairs,&with.cache,&with.slots,&with.context,
        &domains,None,&with.schedule,0,RefinementWindow::full(10),&uniforms(&device,10),&action_uniforms(&device,10),None,|_|{});
    let (gated,plain)=(run(&with.model),run(&without));
    assert_eq!(gated.rounds.len(),plain.rounds.len());
    assert!(gated.rounds[0].state.is_some()&&plain.rounds[0].state.is_none());
    for (gated,plain) in gated.rounds.iter().zip(&plain.rounds) {
        assert_eq!(ints(&gated.proposals),ints(&plain.proposals));
        for (left,right) in [(&gated.output.annotations.relation,&plain.output.annotations.relation),
            (&gated.output.pointers.token[0],&plain.output.pointers.token[0]),(&gated.output.pointers.token[3],&plain.output.pointers.token[3])] {
            assert_eq!(host(left),host(right),"a closed gate changes no denoiser output");
        }
    }
}

/// The rollout reads the state each call, and denoiser outputs train the state circuit end to end.
#[test]
fn state_circuit_rollout_trains_the_state_circuit_through_denoiser_outputs_cpu() {
    let device=Device::ndarray().autodiff();let mut f=fixture_with_state(&device,Some(2));
    // Open the gate: at its zero initialization only the gate itself receives denoiser gradient.
    f.model.state_circuit.as_mut().unwrap().input_gate=Param::from_tensor(Tensor::ones([5],&device));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let window=RefinementWindow {first_round:0,end_round:3,spans_only:false};
    let episode=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,&f.schedule,0,
        window,&uniforms(&device,3),&action_uniforms(&device,3),None,|_|{});
    let last=episode.output.last.as_ref().expect("executed rounds");
    let objective=last.annotations.relation.clone().slice([0..1,0..2,0..3]).sum()
        +last.pointers.token[2].clone().slice([0..1,0..1,0..2]).sum()+last.pointers.token[2].clone().slice([0..1,1..2,2..4]).sum();
    assert!(host(&objective).iter().all(|value|value.is_finite()));
    let gradients=objective.backward();
    let state=f.model.state_circuit.as_ref().unwrap();
    let nonzero=|values:Vec<f32>|values.iter().all(|value|value.is_finite())&&values.iter().any(|value|value.abs()>1e-9);
    assert!(nonzero(host(&state.relation_prior.weight.val().grad(&gradients).unwrap())));
    assert!(nonzero(host(&state.endpoint_queries[0].weight.val().grad(&gradients).unwrap())));
    assert!(nonzero(host(&state.circuit.transition_logits.val().grad(&gradients).unwrap())));
    assert!(nonzero(host(&state.input_gate.val().grad(&gradients).unwrap())));
}

fn log_at(log:&Tensor<3>,query:usize,value:i64)->f32 {let width=log.dims()[2];host(log)[query*width+value as usize]}

/// Inference: call 0 is fully masked; each later call narrows S around the previous exact draw,
/// reaching a singleton at the last call, so the state there is that draw's value.
#[test]
fn state_circuit_inference_narrows_s_around_the_previous_draw_cpu() {
    let device=Device::ndarray();let f=fixture_with_state(&device,Some(2));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let episode=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,&f.schedule,0,
        RefinementWindow::full(10),&uniforms(&device,10),&action_uniforms(&device,10),None,|_|{});
    assert_eq!(episode.rounds.len(),10,"deferred actions keep every query refining");
    let first=episode.rounds[0].state.as_ref().unwrap();
    assert!(host(&first.relation)[0..3].iter().all(|value|value.is_finite()),"call 0 keeps every legal relation");
    let (previous,last)=(&episode.rounds[8],&episode.rounds[9]);
    let state=last.state.as_ref().unwrap();
    let proposals=ints(&previous.proposals);
    let centered=host(&previous.proposal_valid.clone().float());
    let candidates=previous.candidates.to_data().try_to_vec_as::<bool>().unwrap();
    for query in 0..2 {
        if centered[query]<0.5 {continue;}
        for field in 0..5 {
            if !candidates[query*5+field] {continue;}
            let log=if field==0 {&state.relation}else{&state.tokens[field-1]};
            assert!(log_at(log,query,proposals[query*5+field]).abs()<1e-5,"query {query}, field {field} is a singleton at its draw");
        }
    }
}

/// Training gold mode: gold-centered queries read S around gold, not around their own draws.
#[test]
fn state_circuit_gold_mode_centers_s_on_gold_cpu() {
    let device=Device::ndarray();let f=fixture_with_state(&device,Some(2));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let gold=CircuitEvidence::from_host(vec![2,0,0,0,0, 1,0,0,0,0, 0,0,0,0,0, 0,0,0,0,0],
        (0..20).map(|index|index%5==0&&index<10).collect(),2,2,&device);
    let mode=Tensor::<2,Bool>::from_data(TensorData::new(vec![true,false,false,false],[2,2]),&device);
    // Argmax actions start as shrink: call 0 is fully masked and the last call is a singleton.
    let schedule=crate::state_circuit::StateSchedule {action_uniforms:None,gold:Some((gold,mode)),full_probability:0.25};
    let episode=f.model.refinement_rollout_window(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,PointerState::masked(&f.context),
        &f.schedule,None,0,&uniforms(&device,10),&action_uniforms(&device,10),false,RefinementWindow::full(10),None,None,true,
        Some(&schedule),|_,output,_|output,|_|{});
    assert!(host(&episode.rounds[0].state.as_ref().unwrap().relation)[0..6].iter().all(|value|value.is_finite()),"call 0 is fully masked");
    let last=episode.rounds[9].state.as_ref().unwrap();
    assert!(log_at(&last.relation,0,2).abs()<1e-5,"gold-mode query 0 narrows around its gold relation");
    let draw=ints(&episode.rounds[8].proposals)[5];
    assert!(log_at(&last.relation,1,draw).abs()<1e-5,"sample-mode query 1 narrows around its own previous draw");
}

/// Sampled actions follow their replayable variates: u≈1 picks remask, which keeps every
/// level fully masked; each non-final call records a differentiable controller decision.
#[test]
fn state_controller_remask_resets_levels_and_records_trainable_decisions_cpu() {
    let device=Device::ndarray().autodiff();let f=fixture_with_state(&device,Some(2));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let schedule=crate::state_circuit::StateSchedule {action_uniforms:Some((0..4).map(|_|Tensor::full([2,2,5],0.999,&device)).collect()),
        gold:None,full_probability:0.25};
    let window=RefinementWindow {first_round:0,end_round:4,spans_only:false};
    let episode=f.model.refinement_rollout_window(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,PointerState::masked(&f.context),
        &f.schedule,None,0,&uniforms(&device,4),&action_uniforms(&device,4),false,window,None,None,true,Some(&schedule),
        |_,output,_|output,|_|{});
    for round in &episode.rounds {
        assert!(host(&round.state.as_ref().unwrap().relation)[0..6].iter().all(|value|value.is_finite()),"remask keeps S full");
    }
    assert!(episode.rounds[3].state_actions.is_none(),"the window's last call has no next level");
    let records=episode.rounds[..3].iter().map(|round|round.state_actions.clone().expect("controller decision")).collect::<Vec<_>>();
    assert!(records.iter().all(|record|record.eligible.iter().filter(|&&live|live).count()==2));
    let objective=records.iter().map(|record|record.log_probability.clone().sum()).reduce(|left,right|left+right).unwrap();
    assert!(host(&objective)[0].is_finite());
    let gradients=objective.backward();
    let actions=&f.model.state_circuit.as_ref().unwrap().actions;
    assert!(host(&actions.actions.bias.as_ref().unwrap().val().grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-6));
    assert!(f.model.state_circuit.as_ref().unwrap().relation_prior.weight.val().grad(&gradients).is_none(),
        "controller features are detached from the state circuit");
}
