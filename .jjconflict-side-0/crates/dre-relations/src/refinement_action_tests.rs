//! Consumer tests on the real recurrent denoiser, exact posterior and sampled actions.
use super::*;

struct NoParameterGradients<'a>(&'a burn::tensor::Gradients);
impl ModuleVisitor for NoParameterGradients<'_> {
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>) {
        assert!(parameter.val().grad(self.0).is_none(),"no optimizer entry for an unsupervised action parameter");
    }
}

fn linear_action_feature(model:&mut AnnotationDenoiser,spans:bool,feature:usize,scale:f32,offset:f32,decision_bias:f32,device:&Device) {
    let input=model.refinement_actions.projection.weight.dims()[0];
    let mut weights=vec![0.0;input*32];weights[feature*32]=scale;
    model.refinement_actions.projection.weight=Param::from_tensor(Tensor::from_data(TensorData::new(weights,[input,32]),device));
    let mut bias=vec![0.0;32];bias[0]=offset;
    model.refinement_actions.projection.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(bias,[32]),device)));
    let head=if spans {&mut model.refinement_actions.span}else{&mut model.refinement_actions.relation};
    let mut weights=vec![0.0;64];weights[1]=10.0;
    head.weight=Param::from_tensor(Tensor::from_data(TensorData::new(weights,[32,2]),device));
    head.bias=Some(Param::from_tensor(Tensor::from_floats([decision_bias,0.0],device)));
}

fn posterior_change_draw(first:&[f32],later:&[f32])->(f32,usize) {
    let mut boundaries=vec![0.0f32,1.0];
    for distribution in [first,later] {let mut cdf=0.0;for &probability in distribution {cdf+=probability;boundaries.push(cdf.min(1.0));}}
    boundaries.sort_by(f32::total_cmp);boundaries.dedup();
    let label=|distribution:&[f32],uniform:f32| {let mut cdf=0.0;for (label,&probability) in distribution.iter().enumerate() {
        cdf+=probability;if uniform<cdf {return label;}
    }distribution.len()-1};
    for pair in boundaries.windows(2) {
        let uniform=(pair[0]+pair[1])*0.5;let old=label(first,uniform);let new=label(later,uniform);
        if old!=new&&later[new]>first[new] {return (uniform,new);}
    }
    panic!("the real recurrent calls must expose an improving sampled relation alternative")
}

fn deferred_relation_episode(device:&Device)->(Fixture,ScheduledPointerOutput,usize) {
    device.seed(88371);let mut f=fixture(device);
    // The configured learned output reads the existing global-call feature. No
    // readiness branch or dependence cutoff is added to the execution path.
    linear_action_feature(&mut f.model,false,2+8,1.0,0.0,1.5,device);
    let domains=RelationDomains::all(&f.plan,3,0,device);
    let initial=PointerState::initial(&f.context,&observations()).unwrap();
    let state=SoftState::initial(&f.plan,&f.slots,3,None,device);
    let supplied=initial.circuit_evidence(&f.slots.slot_valid);let tables=f.model.joint_circuit.endpoint_tables(&f.context);
    let draws=uniforms(device,10);let action_draws=action_uniforms(device,10);
    let mut commit=CommitState::empty(2,2,device);
    let first=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&state,&initial,&f.context,&commit,1);
    let first=refinement_transition_window(&state,&initial,first,&mut commit,&f.context,&domains,&f.model,&tables,&supplied,
        &f.schedule,0,&f.slots.slot_valid,0,&draws[0],&action_draws[0],false,RefinementWindow::full(10));
    assert_eq!(first.committed.clone().int().sum().into_scalar::<i64>(),0);
    let later=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&first.annotations,&first.pointers,&f.context,&commit,1);
    let later=refinement_transition_window(&first.annotations,&first.pointers,later,&mut commit,&f.context,&domains,&f.model,&tables,&supplied,
        &f.schedule,0,&f.slots.slot_valid,1,&draws[1],&action_draws[1],false,RefinementWindow::full(10));
    let first_probability=host(&first.policy_relation);let later_probability=host(&later.policy_relation);
    let (uniform,label)=posterior_change_draw(&first_probability[3..6],&later_probability[3..6]);
    let draws=(0..10).map(|_|Tensor::full([2,2,5],uniform,device)).collect::<Vec<_>>();
    let source_before=host(&f.context.h_final);let offsets_before=f.context.token_offsets.clone();
    let episode=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,Some(&initial),
        &f.schedule,0,RefinementWindow::full(10),&draws,&action_draws,None,|_|{});
    assert_eq!(host(&f.context.h_final),source_before);assert_eq!(f.context.token_offsets,offsets_before);
    assert_eq!(episode.output.pointers.host_observations(),initial.host_observations());
    (f,episode,label)
}

#[test]
fn learned_action_defers_zero_dependence_and_commits_improved_real_proposal_cpu() {
    let (f,episode,label)=deferred_relation_episode(&Device::ndarray());
    assert_eq!(episode.rounds.len(),2);assert_eq!(episode.slot_steps,vec![2,2,0,0]);
    let first=&episode.rounds[0];let later=&episode.rounds[1];
    assert_eq!(host(&first.dependence)[5],0.0,"singleton dependence cannot force readiness");
    assert!(!first.commit.known.clone().to_data().try_to_vec_as::<bool>().unwrap()[5]);
    assert_ne!(ints(&first.proposals)[5] as usize,label);
    assert_eq!(ints(&episode.commit.values)[5] as usize,label);
    assert_eq!(ints(&episode.commit.rounds)[5],2);
    assert_eq!(later.forced.clone().int().sum().into_scalar::<i64>(),0);
    assert!(episode.output.steps<=f.schedule.steps);
}

#[test]
fn actual_sampled_action_objective_has_gradients_and_unknown_documents_are_masked_cpu() {
    let device=Device::ndarray().autodiff();
    let (f,episode,label)=deferred_relation_episode(&device);
    let mut supervision=vec![crate::training::query::QuerySupervision::default();4];
    supervision[1]=crate::training::query::QuerySupervision {labels:vec![label],relation_weight:1.0,..Default::default()};
    let targets=crate::training::RelationTargets::from_queries(&f.plan,&supervision,3,0);
    let records=episode.rounds.iter().map(|round|round.actions.clone()).collect::<Vec<_>>();
    let loss=crate::refinement_action::trajectory_loss(&records,&f.plan,&targets,&episode.commit,0.01,0.5);
    assert_eq!(loss.known_documents,1);assert!(loss.compute>0.0);
    let gradients=(loss.policy+loss.baseline).backward();
    let gradient=f.model.refinement_actions.relation.weight.val().grad(&gradients).unwrap();
    assert!(host(&gradient).iter().any(|value|value.abs()>1e-7));
    let baseline=f.model.refinement_actions.relation_baseline.weight.val().grad(&gradients).unwrap();
    assert!(host(&baseline).iter().any(|value|value.abs()>1e-7));
    let (f,episode,_)=deferred_relation_episode(&device);
    let targets=crate::training::RelationTargets::from_queries(&f.plan,&vec![Default::default();4],3,0);
    let records=episode.rounds.iter().map(|round|round.actions.clone()).collect::<Vec<_>>();
    let loss=crate::refinement_action::trajectory_loss(&records,&f.plan,&targets,&episode.commit,0.01,0.5);
    assert_eq!(loss.known_documents,0);assert_eq!(host(&(loss.policy.clone()+loss.baseline.clone())),vec![0.0]);
    assert!(!loss.policy.is_require_grad()&&!loss.baseline.is_require_grad());
    let supervised_anchor=Tensor::<1>::ones([1],&device).require_grad();
    let gradients=(loss.policy+loss.baseline+supervised_anchor).backward();
    f.model.refinement_actions.visit(&mut NoParameterGradients(&gradients));
}

#[test]
fn learned_document_actions_are_independent_of_other_document_waiting_cpu() {
    let device=Device::ndarray();device.seed(99157);let mut f=fixture(&device);
    let initial=PointerState::masked(&f.context);let state=SoftState::initial(&f.plan,&f.slots,3,None,&device);
    let output=f.model.step_pointer_committed(&f.pairs,&f.cache,&f.slots,&state,&initial,&f.context,&CommitState::empty(2,2,&device),1);
    let hidden=host(&output.hidden);
    let feature=(0..2).max_by(|&a,&b|(hidden[a]-hidden[2+a]).abs().total_cmp(&(hidden[b]-hidden[2+b]).abs())).unwrap();
    let sign=if hidden[2+feature]>hidden[feature] {1.0}else{-1.0};
    let left=hidden[feature]*sign;let right=hidden[2+feature]*sign;assert!(right>left);
    let offset=1.0-left.min(right).min(0.0);let midpoint=(left+right)*0.5+offset;
    linear_action_feature(&mut f.model,true,feature,sign,offset,10.0*midpoint,&device);
    let domains=RelationDomains::all(&f.plan,3,0,&device);let draws=uniforms(&device,9);let action_draws=action_uniforms(&device,9);
    let window=RefinementWindow {first_round:0,end_round:9,spans_only:true};
    let packed=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,&f.schedule,0,window,
        &draws,&action_draws,None,|_|{});
    assert_eq!(packed.rounds[0].actions.selected,vec![false,true]);
    assert_eq!(packed.slot_steps[1],1);assert!(packed.slot_steps[0]>1&&packed.slot_steps[0]<=9);
    let visible=host(&packed.rounds[0].pointers.visibility)[4..8].to_vec();
    for frame in packed.rounds.iter().skip(1) {
        assert_eq!(host(&frame.active)[1],0.0);
        assert_eq!(&host(&frame.pointers.visibility)[4..8],visible.as_slice(),"stopping cannot hide committed endpoints");
    }
    let layout=DocumentLayout::packed(vec![vec![2,2],vec![1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![1,0],vec![0]]).unwrap().with_slot_padding(2);
    let slots=plan.tensors(&device);let context=f.context.for_plan(&plan).unwrap();let pairs=f.model.source_pairs(&plan);
    let domains=RelationDomains::all(&plan,3,0,&device);
    let alone=f.model.run_pointer_window_with_hooks(&plan,&pairs,&f.cache,&slots,&context,&domains,None,&f.schedule,0,window,
        &draws,&action_draws,None,|_|{});
    assert_eq!(packed.slot_steps[0],alone.slot_steps[0]);
    assert_eq!(ints(&packed.commit.slot_view(0,0..1).values),ints(&alone.commit.slot_view(0,0..1).values));
}

#[test]
fn ten_call_resource_limit_reserves_pair_evaluation_and_reports_forced_actions_cpu() {
    let device=Device::ndarray();let f=fixture(&device);let domains=RelationDomains::all(&f.plan,3,0,&device);
    let spans=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,&f.schedule,0,
        RefinementWindow {first_round:0,end_round:9,spans_only:true},&uniforms(&device,9),&action_uniforms(&device,9),None,|_|{});
    assert_eq!(spans.output.steps,9);assert_eq!(spans.rounds.last().unwrap().actions.forced,vec![true,true]);
    let initial=PointerState::initial(&f.context,&observations()).unwrap();
    let relations=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,Some(&initial),&f.schedule,0,
        RefinementWindow {first_round:9,end_round:10,spans_only:false},&uniforms(&device,1),&action_uniforms(&device,1),None,|_|{});
    assert_eq!(spans.output.steps+relations.output.steps,10);
    assert!(relations.rounds[0].actions.forced.iter().all(|&forced|forced));
    assert_eq!(ints(&relations.commit.rounds)[5],10);
    assert!(relations.rounds[0].forced.clone().int().sum().into_scalar::<i64>()>0);
}

#[test]
fn dimension_weighted_compute_counts_padded_source_tokens_on_actual_decisions_cpu() {
    let device=Device::ndarray();let f=fixture(&device);
    let window=RefinementWindow {first_round:0,end_round:1,spans_only:true};
    let draws=uniforms(&device,1);let actions=action_uniforms(&device,1);
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let original=f.model.run_pointer_window_with_hooks(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,
        &f.schedule,0,window,&draws,&actions,None,|_|{});
    let layout=DocumentLayout::packed(vec![vec![2,2],vec![1]],8);
    let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![0]]).unwrap();let slots=plan.tensors(&device);
    assert_eq!((f.plan.batch(),f.plan.slots_per_row()),(plan.batch(),plan.slots_per_row()));
    let source=Tensor::cat(vec![f.context.h_final.clone(),Tensor::zeros([2,4,2],&device)],1);
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument {row:0,document:1,first_token:2,text:"éx",token_offsets:&[(0,2),(2,3)]},
        SourcePointerDocument {row:1,document:0,first_token:0,text:"Z",token_offsets:&[(0,1)]},
    ],f.model.pointer_head.none.val()).unwrap();
    let cache=f.model.prepare(source.clone(),source,&BatchLayout::new(layout,&device));
    let pairs=f.model.source_pairs(&plan);let domains=RelationDomains::all(&plan,3,0,&device);
    let padded=f.model.run_pointer_window_with_hooks(&plan,&pairs,&cache,&slots,&context,&domains,None,
        &f.schedule,0,window,&draws,&actions,None,|_|{});
    let original=&original.rounds[0].actions;let padded=&padded.rounds[0].actions;
    assert_eq!(original.owners,padded.owners);assert_eq!(original.eligible,padded.eligible);
    assert_eq!(original.selected,padded.selected);assert_eq!(original.forced,padded.forced);
    assert_eq!(original.executed_rows,padded.executed_rows);assert_eq!(original.padded_rows,padded.padded_rows);
    assert!(padded.costs.iter().sum::<f32>()>original.costs.iter().sum::<f32>(),
        "larger physical token axes cost more even with identical document and query counts");
}

#[test]
fn terminal_fact_inputs_stay_at_last_active_call_when_another_query_continues_cpu() {
    let device=Device::ndarray().autodiff();device.seed(771942);let mut f=fixture(&device);
    f.model.refinement_actions.relation.weight=Param::from_tensor(Tensor::zeros([32,2],&device));
    f.model.refinement_actions.relation.bias=Some(Param::from_tensor(Tensor::zeros([2],&device)));
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let initial=PointerState::initial(&f.context,&observations()).unwrap();
    let proposals=(0..10).map(|_|Tensor::full([2,2,5],0.37,&device)).collect::<Vec<_>>();
    let run=|neighbor_call:usize,change_stopped_logits:bool| {
        // Equiprobable trained actions with explicit independent categorical
        // draws choose different lengths without changing the maximum budget.
        let actions=(0..10).map(|round| {
            let mut draws=vec![0.5f32;8];draws[0]=0.75;
            draws[2]=if round+1>=neighbor_call {0.75}else{0.25};
            Tensor::from_data(TensorData::new(draws,[2,2,2]),&device)
        }).collect::<Vec<_>>();
        let mut call=0;
        f.model.refinement_rollout_window(&f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,initial.clone(),
            &f.schedule,None,0,&proposals,&actions,false,RefinementWindow::full(10),None,None,true,
            |_,mut output,_| {
                if change_stopped_logits&&call>0 {
                    output.relation=output.relation.slice_assign([0..1,0..1,0..3],
                        Tensor::from_data([[[-40.0f32,40.0,-40.0]]],&device));
                    output.evidence_start=output.evidence_start.slice_assign([0..1,0..1,0..4],Tensor::full([1,1,4],30.0,&device));
                    output.evidence_end=output.evidence_end.slice_assign([0..1,0..1,0..4],Tensor::full([1,1,4],-30.0,&device));
                }
                call+=1;output
            },|_|{})
    };
    let shorter=run(2,false);let longer=run(4,true);
    assert!(longer.output.steps>shorter.output.steps);
    assert_eq!(ints(&shorter.commit.rounds)[0],1);assert_eq!(ints(&longer.commit.rounds)[0],1);
    assert!(ints(&longer.commit.rounds)[5]>ints(&shorter.commit.rounds)[5]);
    let first=&longer.rounds[0].output;
    let slot=|tensor:&Tensor<3>|host(&tensor.clone().slice([0..1,0..1]));
    let first_round=&longer.rounds[0];
    let first_fact=slot(&first_round.circuit.conditional_log_marginals(&first_round.supplied,true).0);
    assert!(first_fact.iter().all(|value|value.is_finite()));
    assert!(first_fact.iter().filter(|value|value.exp()>0.0).count()>1,
        "Fact confidence must not be the retained relation's one-hot observation");
    for episode in [&shorter,&longer] {
        let terminal=episode.output.last.as_ref().unwrap();
        assert_eq!(slot(&terminal.hidden),slot(&first.hidden),"Fact hidden features must come from the active call");
        assert_eq!(slot(&terminal.annotations.relation),slot(&first.annotations.relation));
        assert_eq!(slot(&terminal.annotations.evidence_start),slot(&first.annotations.evidence_start));
        assert_eq!(slot(&terminal.annotations.evidence_end),slot(&first.annotations.evidence_end));
        for field in 0..4 {
            assert_eq!(slot(&terminal.pointers.token[field]),slot(&first.pointers.token[field]));
            assert_eq!(slot(&terminal.pointers.byte_queries[field]),slot(&first.pointers.byte_queries[field]));
        }
        let terminal_round=episode.rounds.last().unwrap();
        let terminal_fact=slot(&terminal_round.circuit.conditional_log_marginals(&terminal_round.supplied,true).0);
        assert!(terminal_fact.iter().all(|value|value.is_finite()));
        assert_eq!(terminal_fact,first_fact,
            "Fact's supplied-only exact posterior excludes the retained relation and ignores later neural rewrites");
    }
    let loss=longer.output.last.as_ref().unwrap().annotations.relation.clone().slice([0..1,0..1,0..1]).sum();
    let gradients=loss.backward();
    assert!(f.model.relation_head.weight.val().grad(&gradients).is_some_and(|gradient|
        host(&gradient).iter().any(|value|value.abs()>1e-7)),"preserving a completed query must retain its active-call graph");
}

fn action_weighting_snapshot(bank:usize,calls:usize,add_masked:bool,original:bool,policy:bool)->(f32,Vec<Vec<f32>>) {
    use crate::refinement_action::{ActionRecord,RefinementActions,diagnostic_action_graph,loss_with_returns};
    let device=Device::ndarray().autodiff();device.seed(20261028);
    let mut model=RefinementActions::new(2,&device);
    model.projection.bias=Some(Param::from_tensor(Tensor::ones([32],&device)));
    struct Initialize;
    impl ModuleVisitor for Initialize {fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){let _=param.val();}}
    model.visit(&mut Initialize);
    let ((loss,records),_)=diagnostic_action_graph(original,|| {
        let mut records=Vec::new();
        for call in 0..calls {
            // Owner 0 has the variable bank/call multiplicity. Owner 1 has one
            // decision total, so a single global row mean would fail this test.
            let mut owners=vec![(0,0);bank];
            if call==0 {owners.push((0,1));}
            if add_masked {owners.extend([(0,2),(0,0)]);}
            let n=owners.len();let (logits,baseline)=model.forward(Tensor::full([n,2+crate::refinement_action::SUMMARY_WIDTH],0.3,&device),false);
            let (log_probability,selected)=crate::refinement_action::choose(logits,&vec![0.6;n],true);
            let mut eligible=vec![true;n];if add_masked {eligible[n-1]=false;}
            records.push(ActionRecord {log_probability,baseline,owners,queries:vec![Some(0);n],
                selected,forced:vec![false;n],eligible,executed_rows:n,padded_rows:0,costs:vec![0.125;n],at_cap:false});
        }
        let returns=std::collections::BTreeMap::from([((0,0),0.75),((0,1),0.3)]);
        // Isolate weighting from the deliberately unchanged compute-return formula.
        let loss=loss_with_returns(&records,&returns,0.0,0.5,&device);
        assert_eq!(loss.return_components[0].eligible_decision_count,bank*calls);
        assert_eq!(loss.return_components[1].eligible_decision_count,1);
        (loss,records)
    });
    drop(records);
    let term=if policy {loss.policy}else{loss.baseline};
    let value=host(&term)[0];let gradients=term.backward();
    let mut visitor=Gradients {gradients:&gradients,values:Vec::new()};model.visit(&mut visitor);
    assert!(visitor.values.iter().flatten().any(|value|value.abs()>1e-7));
    (value,visitor.values)
}

#[test]
fn action_baseline_per_owner_means_are_bank_and_call_count_invariant_cpu() {
    let expected=action_weighting_snapshot(2,2,false,false,false);
    for (bank,calls,masked) in [(4,2,false),(2,4,false),(4,4,true)] {
        let actual=action_weighting_snapshot(bank,calls,masked,false,false);
        close(&[actual.0],&[expected.0],2e-6);
        assert_eq!(actual.1.len(),expected.1.len());
        for (actual,expected) in actual.1.iter().zip(&expected.1) {close(actual,expected,3e-6);}
    }
    let original=action_weighting_snapshot(2,2,false,true,false);
    assert!((original.0-expected.0).abs()>1e-4,
        "the historical summed baseline must be distinguishable from owner means");
}

#[test]
fn action_policy_scores_sum_across_banks_and_calls_without_count_normalization_cpu() {
    // Owner 1 contributes one fixed score; owner 0 contributes one per decision.
    // Therefore P(n)=n*A+B, for both loss values and every parameter gradient.
    let one=action_weighting_snapshot(1,1,false,false,true);
    let two=action_weighting_snapshot(2,1,false,false,true);
    let four=action_weighting_snapshot(2,2,false,false,true);
    close(&[four.0],&[3.0*two.0-2.0*one.0],3e-6);
    assert!((four.0-two.0).abs()>1e-4,"additional eligible scores must not be averaged away");
    assert_eq!(one.1.len(),two.1.len());assert_eq!(two.1.len(),four.1.len());
    for ((one,two),four) in one.1.iter().zip(&two.1).zip(&four.1) {
        let expected=one.iter().zip(two).map(|(one,two)|3.0*two-2.0*one).collect::<Vec<_>>();
        close(four,&expected,4e-6);
    }
    for (bank,calls,masked,original) in [(4,1,false,false),(1,4,true,false),(2,2,false,true)] {
        let actual=action_weighting_snapshot(bank,calls,masked,original,true);
        close(&[actual.0],&[four.0],3e-6);
        assert_eq!(actual.1.len(),four.1.len());
        for (actual,expected) in actual.1.iter().zip(&four.1) {close(actual,expected,4e-6);}
    }
}

#[test]
fn action_baseline_mean_uses_each_owners_noncap_decisions_across_calls_cpu() {
    use crate::refinement_action::{ActionRecord,loss_with_returns};
    let device=Device::ndarray().autodiff();
    let first=Tensor::from_floats([0.2,0.1],&device).require_grad();
    let second=Tensor::from_floats([0.6],&device).require_grad();
    let record=|baseline:Tensor<1>,owners:Vec<(usize,usize)>| {
        let n=owners.len();
        ActionRecord {log_probability:Tensor::zeros([n],&device),baseline,owners,queries:vec![Some(0);n],
            selected:vec![true;n],forced:vec![false;n],eligible:vec![true;n],
            executed_rows:n,padded_rows:0,costs:vec![0.0;n],at_cap:false}
    };
    let records=[record(first.clone(),vec![(0,0),(0,1)]),record(second.clone(),vec![(0,0)])];
    let loss=loss_with_returns(&records,&std::collections::BTreeMap::from([((0,0),0.8),((0,1),0.3)]),0.0,0.5,&device);
    // .5 * (((.2-.8)^2+(.6-.8)^2)/2 + (.1-.3)^2) = .12.
    close(&host(&loss.baseline),&[0.12],1e-7);
    let gradients=loss.baseline.backward();
    close(&host(&first.grad(&gradients).unwrap()),&[-0.3,-0.2],1e-7);
    close(&host(&second.grad(&gradients).unwrap()),&[-0.1],1e-7);
}

fn exact_finite_trajectory_policy_gradient(returns:[f32;3],baselines:[f32;2],original:bool)->Vec<f32> {
    use crate::refinement_action::{ActionRecord,choose,diagnostic_action_graph,loss_with_returns};
    let device=Device::ndarray().autodiff();
    // A Bernoulli root continues with p=sigmoid(theta)=1/2. Only continuing
    // trajectories visit a second state, with q=sigmoid(eta)=1/4.
    let parameters=Tensor::<1>::from_floats([0.0,(1.0f32/3.0).ln()],&device).require_grad();
    let state_baselines=Tensor::from_floats(baselines,&device).require_grad();
    let paths:[&[bool];3]=[&[false],&[true,false],&[true,true]];
    let (objective,_)=diagnostic_action_graph(original,|| {
        let mut objective=Tensor::zeros([1],&device);
        for ((path,quality),probability) in paths.into_iter().zip(returns).zip([0.5,0.375,0.125]) {
            let mut records=Vec::new();
            for (state,&action) in path.iter().enumerate() {
                let logits=Tensor::cat(vec![Tensor::zeros([1],&device),
                    parameters.clone().slice([state..state+1])],0).reshape([1,2]);
                let (log_probability,selected)=choose(logits,&[if action {0.99}else{0.0}],true);
                assert_eq!(selected,vec![action]);
                records.push(ActionRecord {log_probability,baseline:state_baselines.clone().slice([state..state+1]),
                    owners:vec![(0,0)],queries:vec![Some(0)],selected,forced:vec![false],eligible:vec![true],
                    executed_rows:1,padded_rows:0,costs:vec![0.0],at_cap:false});
            }
            let loss=loss_with_returns(&records,&std::collections::BTreeMap::from([((0,0),f64::from(quality))]),0.0,0.5,&device);
            assert_eq!(loss.return_components[0].eligible_decision_count,path.len());
            // Exact enumeration, not Monte Carlo: leaf probabilities are constant
            // path weights. The existing action weight / logical documents
            // is fixed at 1/4, independent of which length was sampled.
            objective=objective+loss.policy*(probability/4.0);
        }
        objective
    });
    let gradients=objective.backward();
    assert!(state_baselines.grad(&gradients).is_none_or(|gradient|host(&gradient).iter().all(|&value|value==0.0)),
        "policy gradients must never train the baseline through the advantage");
    host(&parameters.grad(&gradients).unwrap())
}

#[test]
fn action_full_trajectory_score_matches_expected_terminal_return_derivative_cpu() {
    // E[R]=(1-p)*.6+p*((1-q)*.8+q*1)=.725.
    // dE/d(theta,eta)=(p(1-p)*(.85-.6),p*q(1-q)*(1-.8))
    //                  =(.0625,.01875).
    // Minimizing -E[R]/4 therefore requires (-.015625,-.0046875).
    // Realized-length averaging would reverse the root reward gradient:
    // d_actor E[R]/dtheta = -.15+.10625 = -.04375 before the outer scale.
    let expected=[-0.015625,-0.0046875];
    for baseline in [[0.0,0.0],[0.2,0.9]] {
        close(&exact_finite_trajectory_policy_gradient([0.6,0.8,1.0],baseline,false),&expected,2e-7);
    }
    close(&exact_finite_trajectory_policy_gradient([0.6,0.8,1.0],[0.2,0.9],true),&expected,2e-7);
}

#[test]
fn action_equal_terminal_returns_cancel_arbitrary_state_baselines_with_variable_lengths_cpu() {
    // E[R]=.75 regardless of both logits. At the root, the short and long
    // branches must cancel despite having one versus two executed decisions.
    for baseline in [[0.0,0.0],[0.2,0.9],[-0.4,1.3]] {
        close(&exact_finite_trajectory_policy_gradient([0.75;3],baseline,false),&[0.0,0.0],2e-7);
    }
}

#[test]
fn action_terminal_cap_outcomes_have_no_policy_or_baseline_gradient_cpu() {
    use crate::refinement_action::{ActionRecord,RefinementActions,loss_with_returns};
    let device=Device::ndarray().autodiff();
    for selected in [false,true] {
        let model=RefinementActions::new(2,&device);
        let (logits,baseline)=model.forward(Tensor::ones([1,2+crate::refinement_action::SUMMARY_WIDTH],&device),false);
        let (log_probability,_)=crate::refinement_action::choose(logits,&[0.5],true);
        let record=ActionRecord {log_probability,baseline,owners:vec![(0,0)],queries:vec![Some(0)],
            selected:vec![selected],forced:vec![!selected],eligible:vec![true],
            executed_rows:1,padded_rows:0,costs:vec![0.25],at_cap:true};
        let loss=loss_with_returns(&[record],&std::collections::BTreeMap::from([((0,0),0.8)]),0.01,0.5,&device);
        assert_eq!(host(&loss.policy),vec![0.0]);assert_eq!(host(&loss.baseline),vec![0.0]);
        let component=&loss.return_components[0];
        assert_eq!(component.eligible_decision_count,0);assert_eq!(component.cost,0.25);
        assert_eq!(component.penalty,0.0025);assert_eq!(component.net,0.8-0.0025);
        assert!(!loss.policy.is_require_grad()&&!loss.baseline.is_require_grad());
        let supervised_anchor=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(loss.policy+loss.baseline+supervised_anchor).backward();
        model.visit(&mut NoParameterGradients(&gradients));
    }
}

#[test]
fn action_all_scorer_inputs_detach_and_diagnostic_scope_restores_on_unwind_cpu() {
    use crate::refinement_action::{RefinementActions,decide,diagnostic_action_graph,loss_with_returns};
    let device=Device::ndarray().autodiff();let f=fixture(&device);
    let model=RefinementActions::new(2,&device);
    let hidden=Tensor::full([2,2,2],0.3,&device).require_grad();
    let relation=Tensor::full([2,2,3],-1.2,&device).require_grad();
    let previous=Tensor::full([2,2,3],0.1,&device).require_grad();
    let dependence=Tensor::full([2,2,5],0.2,&device).require_grad();
    let tokens=std::array::from_fn(|_|Tensor::full([2,2,5],-1.8,&device).require_grad());
    let forward=|| {
        let (_,record)=decide(&model,&hidden,&relation,&tokens,&previous,&dependence,
            &Tensor::from_data([[[true;5];2];2],&device),&Tensor::from_data([[[true];2];2],&device),
            &f.context,&Tensor::full([2,2,2],0.5,&device),0,10,false,false);
        loss_with_returns(&[record],&std::collections::BTreeMap::from([((0,0),0.8),((0,1),0.4)]),0.01,0.5,&device)
    };
    // Unwind from the historical reference may not leak its attached graph into
    // the next production forward on this thread.
    let unwind=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        diagnostic_action_graph(true,||panic!("intentional diagnostic unwind"));
    }));
    assert!(unwind.is_err());
    for policy in [true,false] {
        let loss=forward();let gradients=if policy {loss.policy}else{loss.baseline}.backward();
        for value in [&hidden,&relation,&previous,&dependence] {
            assert!(value.grad(&gradients).is_none_or(|gradient|host(&gradient).iter().all(|&value|value==0.0)));
        }
        for value in &tokens {
            assert!(value.grad(&gradients).is_none_or(|gradient|host(&gradient).iter().all(|&value|value==0.0)));
        }
    }
    let (reference,trace)=diagnostic_action_graph(true,forward);assert!(!trace.is_empty());
    let gradients=(reference.policy+reference.baseline).backward();
    assert!([&hidden,&relation,&previous,&dependence].into_iter().chain(tokens.iter())
        .any(|value|value.grad(&gradients).is_some_and(|gradient|host(&gradient).iter().any(|value|value.abs()>1e-7))),
        "the diagnostic reference must exercise the original attached-feature mechanism");
}
