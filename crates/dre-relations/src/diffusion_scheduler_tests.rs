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
fn fixture(device:&Device)->Fixture {
    let layout=DocumentLayout::packed(vec![vec![2,2],vec![1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![0]]).unwrap();let slots=plan.tensors(device);
    let model=AnnotationDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(2).with_refinement_steps(10).with_max_refinement_steps(10).with_slot_chunk(1).init(device);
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
fn observations()->Vec<[Option<PointerEndpoint>;4]> {
    let point=|token,byte_offset|Some(PointerEndpoint {token,byte_offset});
    vec![[point(0,0),point(1,1),point(4,0),point(4,0)],
        [point(2,0),point(2,2),point(3,0),point(3,1)],[None;4],[None;4]]
}

#[test]
fn span_cap_three_keeps_relation_latent_and_binary_endpoint_visibility_cpu() {
    let device=Device::ndarray();device.seed(2471);let f=fixture(&device);
    let draws=uniforms(&device,3);let observed=vec![[None;4];4];
    let window=RefinementWindow {first_round:0,end_round:3,spans_only:true};
    let inference=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,None,
        &f.schedule,0,window,&draws,None,|_|{});
    let training=f.model.joint_query_forward_window(QueryForwardInputs {plan:&f.plan,slots:&f.slots,pairs:&f.pairs,
        cache:&f.cache,context:&f.context,observed:&observed,proposal_uniforms:&draws},&f.schedule,
        &DenoiserTrainingConfig::new(),0,window,None).unwrap();
    assert_eq!(inference.output.steps,3);assert_eq!(inference.slot_steps,vec![3,3,0,0]);
    for (round,(a,b)) in inference.rounds.iter().zip(&training.rounds).enumerate() {
        assert_eq!(ints(&a.proposals),ints(&b.proposals));assert_eq!(a.committed.to_data(),b.committed.to_data());
        assert_eq!(ints(&a.commit.values),ints(&b.commit.values));
        assert!(host(&a.pointers.visibility).iter().all(|&value|value==0.0||value==1.0));
        assert_eq!(ints(&a.annotations.step),vec![(round+1) as i64,(round+1) as i64,0,0]);
        assert_eq!(host(&a.annotations.visibility.clone().slice([0..2,0..2,RELATION..RELATION+1])),vec![0.0;4]);
        assert_eq!(a.candidates.clone().slice([0..2,0..2,0..1]).int().sum().into_scalar::<i64>(),0);
        assert_eq!(a.commit.known.clone().slice([0..2,0..2,0..1]).int().sum().into_scalar::<i64>(),0);
        assert_eq!(a.commit.known.clone().slice([1..2]).int().sum().into_scalar::<i64>(),0,"padding never commits");
        for field in 0..4 {close(&host(&a.output.pointers.token[field]),&host(&b.output.pointers.token[field]),0.0);}
    }
    let known=inference.commit.known.int().to_data().try_to_vec_as::<i32>().unwrap();
    assert_eq!(&known[..10],&[0,1,1,1,1,0,1,1,1,1]);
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
    let (next,pointers)=advance_committed_state(&state,&pointers,&output,&commit,&supplied,&f.schedule,&f.slots.slot_valid,true);
    assert_eq!(&host(&pointers.visibility)[..4],&[1.0,0.0,0.0,0.0]);
    assert_eq!(&host(&pointers.token()[0])[..5],&[0.0,1.0,0.0,0.0,0.0]);
    let original=f.model.queries_pointer_committed(&f.pairs,&f.cache,&f.slots,&next,&pointers,&f.context,&commit);
    let mut dirty=pointers.clone();for field in 1..4 {dirty.set_token(field,Tensor::full(dirty.token()[field].dims(),f32::NAN,&device));}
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
    let window=RefinementWindow {first_round:3,end_round:10,spans_only:false};
    let events=JointGoldEvents::from_host(vec![1],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
    let mut loss=Tensor::zeros([1],device);let mut values=Vec::new();let mut decisions=Vec::new();let mut first_label=None;
    let mut observed_potentials=Vec::new();
    for round in 3..10 {
        let fields=f.model.pointer_head.fields(&pointers,&f.context);
        loss=loss+(fields.0.clone().square().sum()+fields.1.clone().square().sum())*(round+1) as f64;
        values.extend([host(&fields.0),host(&fields.1)]);
        let mut output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&annotations,&pointers,&f.context,&commit,1);
        let token=Tensor::zeros(output.pointers.token[0].dims(),device).require_grad();
        output.pointers.token[0]=output.pointers.token[0].clone()+token.clone();
        if zero_mass {output.pointers.token[0]=output.pointers.token[0].clone().slice_assign([0..1,0..1,0..1],Tensor::full([1,1,1],f32::NEG_INFINITY,device));}
        let readout=refinement_transition_window(&annotations,&pointers,output,&mut commit,&f.context,&f.model,&tables,&supplied,
            &f.schedule,0,&f.slots.slot_valid,round,&draws[round-3],detach,window);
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
        for field in 0..4 {values.push(host(&readout.conditional_tokens()[field]));values.push(host(&readout.pointers.token()[field]));}
        decisions.extend([ints(&readout.proposals),ints(&readout.commit.values),ints(&readout.commit.rounds),
            ints(&readout.committed.clone().int()),ints(&readout.candidates.clone().int())]);
        let labels=ints(&readout.commit.values);let known=ints(&readout.commit.known.clone().int());
        if let Some(first)=&first_label {assert_eq!(&labels,first,"R cannot revise after the first pair call");}
        else {first_label=Some(labels);assert_eq!(known[5],1);}
        if round>3 {assert_eq!(readout.candidates.clone().slice([0..1,1..2]).int().sum().into_scalar::<i64>(),0);}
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
fn a5_observed_endpoints_seven_pair_round_values_decisions_rng_and_gradients_cpu(){
    if crate::isolated_rng_test(concat!(module_path!(),"::a5_observed_endpoints_seven_pair_round_values_decisions_rng_and_gradients_cpu")) {return;}
    observed_endpoint_chain_case(&Device::ndarray().autodiff());
}
#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA; requires DRE_TEST_GPU=1"]
fn a5_observed_endpoints_seven_pair_round_values_decisions_rng_and_gradients_cuda(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));observed_endpoint_chain_case(&dre_core::gpu_device().autodiff());
}

#[test]
fn neural_temperature_is_applied_before_circuit_normalization_only_cpu() {
    let device=Device::ndarray();let f=fixture(&device);let pointers=PointerState::initial(&f.context,&observations()).unwrap();
    let state=SoftState::initial(&f.plan,&f.slots,3,None,&device);let supplied=pointers.circuit_evidence(&f.slots.slot_valid);
    let tables=f.model.joint_circuit.endpoint_tables(&f.context);let output=f.model.step_pointer(&f.pairs,&f.cache,&f.slots,&state,&pointers,&f.context,1);
    let schedule=DenoiseSchedule {temperature:2.0,..f.schedule};let draw=&uniforms(&device,1)[0];
    let call=f.model.joint_circuit.call(output.hidden.clone(),output.annotations.relation.clone()/2.0,
        &output.pointers.token.each_ref().map(|field|field.clone()/2.0),&tables,&f.slots.slot_valid,&supplied);
    let expected=call.prepared_decisions(&supplied).sample_observed_endpoints(draw);
    let actual=refinement_transition_window(&state,&pointers,output,&mut CommitState::empty(2,2,&device),&f.context,&f.model,&tables,
        &supplied,&schedule,0,&f.slots.slot_valid,0,draw,false,RefinementWindow::full(10));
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
    let before=burn::backend::autodiff::profile::registration_counts().0;
    let rounds=if optimized {
        let inputs=QueryForwardInputs {plan:&f.plan,slots:&f.slots,pairs:&f.pairs,cache:&f.cache,
            context:&f.context,observed:&observed,proposal_uniforms:&draws};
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
            let next=refinement_transition_window(&annotations,&pointers,output,&mut commit,&f.context,&f.model,&tables,
                &supplied,&f.schedule,0,&f.slots.slot_valid,round,&draws[round-window.first_round],true,window);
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
                &round.output.pointers.byte_queries[field],&round.pointers.token()[field]] {values.push(host(tensor));}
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
    if crate::isolated_rng_test(concat!(module_path!(),"::cached_a5_rounds_preserve_values_gradients_rng_and_commitments_cpu")) {return;}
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
    if crate::isolated_rng_test(concat!(module_path!(),"::shared_endpoint_tables_preserve_multi_document_reordered_row_gradients_cpu")) {return;}
    let device=Device::ndarray().autodiff();
    let (expected,expected_gradients)=shared_endpoint_tables_run(&device,false);
    let (actual,actual_gradients)=shared_endpoint_tables_run(&device,true);
    assert_eq!(actual.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|value|value.to_bits()).collect::<Vec<_>>());
    assert_eq!(actual_gradients.len(),expected_gradients.len());
    for (actual,expected) in actual_gradients.iter().zip(&expected_gradients) {close(actual,expected,1e-4);}
}

fn mutated_pointer_evidence_and_decisions(f:&Fixture,pointers:&PointerState,
    observations:&[[Option<PointerEndpoint>;4]],window:RefinementWindow) {
    assert!(pointers.host_observations().is_none(),"setters invalidate constructor observations");
    assert!(!pointers.all_endpoints_observed(),"setters invalidate fixed endpoint embeddings");
    let expected=PointerState::initial(&f.context,observations).unwrap();
    let cached=expected.host_circuit_evidence(&f.context).expect("constructor observations");
    let downloaded=expected.circuit_evidence(&f.slots.slot_valid);
    let actual=pointers.host_circuit_evidence(&f.context)
        .unwrap_or_else(||pointers.circuit_evidence(&f.slots.slot_valid));
    assert_eq!(ints(&actual.values),ints(&cached.values));
    assert_eq!(actual.known.to_data(),cached.known.to_data());
    assert_eq!(ints(&downloaded.values),ints(&cached.values));
    assert_eq!(downloaded.known.to_data(),cached.known.to_data());
    let draws=uniforms(&f.context.values.device(),window.len());
    let run=|initial:&PointerState|f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,
        &f.context,Some(initial),&f.schedule,0,window,&draws,None,|_|{});
    let expected=run(&expected);let actual=run(pointers);
    assert_eq!(actual.rounds.len(),expected.rounds.len());
    for (actual,expected) in actual.rounds.iter().zip(&expected.rounds) {
        assert_eq!(ints(&actual.supplied.values),ints(&expected.supplied.values));
        assert_eq!(actual.supplied.known.to_data(),expected.supplied.known.to_data());
        assert_eq!(ints(&actual.proposals),ints(&expected.proposals));
        assert_eq!(actual.candidates.to_data(),expected.candidates.to_data());
        assert_eq!(actual.committed.to_data(),expected.committed.to_data());
        assert_eq!(actual.commit.known.to_data(),expected.commit.known.to_data());
        assert_eq!(ints(&actual.commit.values),ints(&expected.commit.values));
        assert_eq!(ints(&actual.commit.bytes),ints(&expected.commit.bytes));
        assert_eq!(ints(&actual.commit.rounds),ints(&expected.commit.rounds));
    }
}

#[test]
fn masked_pointer_setters_refresh_supplied_evidence_and_span_decisions_cpu() {
    let device=Device::ndarray();device.seed(28713);let f=fixture(&device);
    let mut pointers=PointerState::masked(&f.context);
    let mut observed=vec![[None;4];4];observed[0][0]=Some(PointerEndpoint {token:0,byte_offset:0});
    assert!(pointers.host_observations().is_some());
    pointers.set_observed(pointers.observed().clone().slice_assign([0..1,0..1,0..1],Tensor::ones([1,1,1],&device)));
    pointers.visibility=pointers.observed().clone();
    mutated_pointer_evidence_and_decisions(&f,&pointers,&observed,RefinementWindow {first_round:0,end_round:3,spans_only:true});
}

#[test]
fn observed_pointer_setters_refresh_changed_endpoint_evidence_and_pair_decisions_cpu() {
    let device=Device::ndarray();device.seed(28717);let f=fixture(&device);
    let original=PointerState::initial(&f.context,&observations()).unwrap();
    assert!(original.host_observations().is_some()&&original.all_endpoints_observed());
    let window=RefinementWindow {first_round:3,end_round:10,spans_only:false};
    let mut observed=observations();let mut pointers=original.clone();
    observed[0][0]=Some(PointerEndpoint {token:1,byte_offset:0});
    pointers.set_token(0,pointers.token()[0].clone().slice_assign([0..1,0..1,0..5],
        Tensor::from_data([[[0.0f32,1.0,0.0,0.0,0.0]]],&device)));
    mutated_pointer_evidence_and_decisions(&f,&pointers,&observed,window);
    let mut observed=observations();let mut pointers=original;
    observed[0][0]=Some(PointerEndpoint {token:0,byte_offset:1});
    pointers.set_observed_offsets(pointers.observed_offsets().clone().slice_assign([0..1,0..1,0..1],
        Tensor::<3,Int>::ones([1,1,1],&device)));
    mutated_pointer_evidence_and_decisions(&f,&pointers,&observed,window);
}

fn localize_hoisted_cache_lazy_history_case(device:&Device) {
    let evaluate=|optimized:bool| {
        device.seed(20261028);let mut f=fixture(device);
        struct Initialize;
        impl ModuleVisitor for Initialize {fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){let _=param.val();}}
        f.model.visit(&mut Initialize);
        let source=f.context.h_final.clone().inner().autodiff().require_grad();let [b,_,h]=source.dims();
        f.context.h_final=source.clone();
        f.context.values=Tensor::cat(vec![source.clone(),f.model.pointer_head.none.val().reshape([1,1,h]).expand([b,1,h])],1);
        f.cache=f.model.prepare(source.clone(),source.clone(),&BatchLayout::new(
            DocumentLayout::packed(vec![vec![2,2],vec![1]],4),device));
        let mut pointers=PointerState::initial(&f.context,&observations()).unwrap();
        let supplied=if optimized {pointers.host_circuit_evidence(&f.context).unwrap()}
            else {pointers.circuit_evidence(&f.slots.slot_valid)};
        let tables=f.model.joint_circuit.endpoint_tables(&f.context);
        let prepared=f.model.prepare_refinement(&f.pairs,&f.slots,&pointers,1);
        let events=JointGoldEvents::from_host(vec![1],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
        let second=JointGoldEvents::from_host(vec![0],vec![1,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
        let mut first_prepared=None;let mut second_prepared=None;
        let mut state=SoftState::initial(&f.plan,&f.slots,3,None,device);state.step=state.step.add_scalar(3);
        let mut commit=CommitState::empty(2,2,device);let draws=uniforms(device,7);
        let window=RefinementWindow {first_round:3,end_round:10,spans_only:false};
        let mut loss=Tensor::zeros([1],device);let mut snapshots=Vec::new();let mut decisions=Vec::new();
        for round in 3..10 {
            let output=if optimized {
                f.model.step_pointer_features(&f.pairs,&f.cache,&f.slots,&state,&pointers,&f.context,&commit,1,&prepared)
            }else {
                let output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&state,&pointers,&f.context,&commit,1);
                PointerStepFeatures {annotations:output.annotations,hidden:output.hidden,
                    pointers:PointerFeatures {token:output.pointers.token,byte_queries:output.pointers.byte_queries}}
            };
            let readout=refinement_transition_features(&state,&pointers,output,&mut commit,&f.context,&f.model,&tables,&supplied,
                &f.schedule,0,&f.slots.slot_valid,round,&draws[round-3],true,window,false);
            if optimized {
                let first=first_prepared.get_or_insert_with(||readout.circuit.prepare_events(&events,&supplied));
                let second=second_prepared.get_or_insert_with(||readout.circuit.prepare_events(&second,&supplied));
                loss=loss+(readout.joint_event_nll(first)+readout.joint_event_nll(second)*0.37).sum()/7.0;
            }else {
                loss=loss+(readout.circuit.joint_event_nll(&events,&supplied)
                    +readout.circuit.joint_event_nll(&second,&supplied)*0.37).sum()/7.0;
            }
            snapshots.push(readout.output.hidden.clone().reshape([8]));
            snapshots.push(readout.output.annotations.relation.clone().reshape([12]));
            decisions.push(readout.proposals.clone().reshape([20]));
            state=readout.annotations;pointers=readout.pointers;
        }
        // This is intentionally one late drain: existing per-round oracles download many
        // intermediate values and never exercise seven lazily queued cache consumers.
        let gradients=loss.clone().backward();
        let mut visitor=Gradients {gradients:&gradients,values:vec![host(&source.grad(&gradients).unwrap())]};
        f.model.visit(&mut visitor);
        (host(&loss),host(&Tensor::cat(snapshots,0)),ints(&Tensor::cat(decisions,0)),visitor.values)
    };
    for _repeat in 0..2 {
        let new=evaluate(true);let old=evaluate(false);
        assert_eq!(new.2,old.2,"seven-round proposals");
        close(&new.0,&old.0,1e-4);close(&new.1,&old.1,1e-4);
        assert_eq!(new.3.len(),old.3.len());
        for (index,(new,old)) in new.3.iter().zip(&old.3).enumerate() {
            assert!(new.iter().chain(old).all(|value|value.is_finite()),"cache parameter/input gradient {index}");
            close(new,old,2e-4);
        }
    }
}

#[test]
fn localize_hoisted_cache_lazy_history_cpu() {
    if crate::isolated_rng_test(concat!(module_path!(),"::localize_hoisted_cache_lazy_history_cpu")) {return;}
    localize_hoisted_cache_lazy_history_case(&Device::ndarray().autodiff());
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
fn localize_hoisted_cache_lazy_history_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    localize_hoisted_cache_lazy_history_case(&dre_core::gpu_device().autodiff());
}
