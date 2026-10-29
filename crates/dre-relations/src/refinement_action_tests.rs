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
    let loss=crate::refinement_action::trajectory_loss(&records,&f.plan,&targets,&episode.commit,f.schedule.steps,0.01,0.5);
    assert_eq!(loss.known_documents,1);assert!(loss.compute>0.0);
    let gradients=(loss.policy+loss.baseline).backward();
    let gradient=f.model.refinement_actions.relation.weight.val().grad(&gradients).unwrap();
    assert!(host(&gradient).iter().any(|value|value.abs()>1e-7));
    let baseline=f.model.refinement_actions.relation_baseline.weight.val().grad(&gradients).unwrap();
    assert!(host(&baseline).iter().any(|value|value.abs()>1e-7));
    let (f,episode,_)=deferred_relation_episode(&device);
    let targets=crate::training::RelationTargets::from_queries(&f.plan,&vec![Default::default();4],3,0);
    let records=episode.rounds.iter().map(|round|round.actions.clone()).collect::<Vec<_>>();
    let loss=crate::refinement_action::trajectory_loss(&records,&f.plan,&targets,&episode.commit,f.schedule.steps,0.01,0.5);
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
fn measured_compute_conserves_shared_padded_execution_seconds_and_replays_only_matching_trajectories_cpu() {
    use crate::refinement_action::diagnostic_execution_costs;
    let device=Device::ndarray().autodiff();let f=fixture(&device);
    let window=RefinementWindow {first_round:0,end_round:1,spans_only:true};
    let draws=uniforms(&device,1);let actions=action_uniforms(&device,1);
    let domains=RelationDomains::all(&f.plan,3,0,&device);
    let (original,original_costs)=diagnostic_execution_costs(None,||f.model.run_pointer_window_with_hooks(
        &f.plan,&f.pairs,&f.cache,&f.slots,&f.context,&domains,None,&f.schedule,0,window,&draws,&actions,None,|_|{}));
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
    let forward=||f.model.run_pointer_window_with_hooks(&plan,&pairs,&cache,&slots,&context,&domains,None,
        &f.schedule,0,window,&draws,&actions,None,|_|{});
    let (padded,padded_costs)=diagnostic_execution_costs(None,forward);
    for (episode,trace) in [(&original,&original_costs),(&padded,&padded_costs)] {
        assert_eq!(trace.measured_seconds.len(),2,"one preparation plus one whole padded forward/transition");
        assert!(trace.measured_seconds.iter().all(|seconds|seconds.is_finite()&&*seconds>0.0));
        let measured=trace.measured_seconds.iter().sum::<f64>();
        let record=&episode.rounds[0].actions;
        assert!((record.costs.iter().sum::<f64>()-measured).abs()<1e-10*(1.0+measured));
        assert_eq!(record.costs[0],record.costs[1],"shared padded work is split by live logical document");
        assert_eq!(record.padded_rows,2);
    }
    let (replayed,replay_costs)=diagnostic_execution_costs(Some(&padded_costs),forward);
    assert_eq!(replayed.rounds[0].actions.costs,padded.rounds[0].actions.costs);
    assert_eq!(replay_costs.charged_seconds,padded_costs.measured_seconds);
    assert_eq!(replay_costs.proposals,padded_costs.proposals);
    let mut mismatched=padded_costs.clone();mismatched.proposals[0][0]+=1;
    let rejected=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
        diagnostic_execution_costs(Some(&mismatched),forward)));
    assert!(rejected.is_err(),"measured costs cannot be replayed against different joint proposals");
    let (_,fresh)=diagnostic_execution_costs(None,forward);
    assert_eq!(fresh.charged_seconds,fresh.measured_seconds,"unwinding must restore real measurement");
    let original=&original.rounds[0].actions;let padded=&padded.rounds[0].actions;
    assert_eq!(original.owners,padded.owners);assert_eq!(original.eligible,padded.eligible);
    assert_eq!(original.selected,padded.selected);assert_eq!(original.forced,padded.forced);
    // No assertion that a particular noisy wall-clock sample grows with padding:
    // the measured physical execution, not a fabricated size formula, is charged.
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
            &f.schedule,None,0,&proposals,&actions,false,RefinementWindow::full(10),None,None,true,None,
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

fn scalar_action_record(logit:&Tensor<1>,baseline:&Tensor<1>,uniform:f32,owner:(usize,usize),
    seconds:f64,at_cap:bool)->crate::refinement_action::ActionRecord {
    let device=logit.device();
    let logits=Tensor::cat(vec![Tensor::zeros([1,1],&device),logit.clone().reshape([1,1])],1);
    let (log_probability,selected)=crate::refinement_action::choose(logits,&[uniform],true);
    let forced=vec![at_cap&&!selected[0]];
    crate::refinement_action::ActionRecord {log_probability,baseline:baseline.clone(),owners:vec![owner],queries:vec![Some(0)],
        selected,forced,eligible:vec![true],executed_rows:1,padded_rows:0,costs:vec![seconds],at_cap}
}

/// Enumerate all paths through the actual categorical/log-softmax/loss graph.
/// Stop has one decision; continuation has two and may reach a forced third call.
fn expected_terminal_gradients(stop:f64,continued:f64,b0:f32,b1:f32,compute_weight:f64)->[f32;2] {
    use crate::refinement_action::loss_with_returns;
    let device=Device::ndarray().autodiff();
    let root=Tensor::zeros([1],&device).require_grad();let tail=Tensor::zeros([1],&device).require_grad();
    let baseline0=Tensor::from_floats([b0],&device).require_grad();
    let baseline1=Tensor::from_floats([b1],&device).require_grad();
    let mut expected=Tensor::zeros([1],&device);
    for (stopped,tail_stopped,probability) in [(true,true,0.5),(false,true,0.25),(false,false,0.25)] {
        let mut records=vec![scalar_action_record(&root,&baseline0,if stopped {0.75}else{0.25},(0,0),0.1,false)];
        if !stopped {
            records.push(scalar_action_record(&tail,&baseline1,if tail_stopped {0.75}else{0.25},(0,0),0.2,false));
            if !tail_stopped {records.push(scalar_action_record(&tail,&baseline1,0.25,(0,0),0.3,true));}
        }
        let quality=if stopped {stop}else{continued};
        let loss=loss_with_returns(&records,&std::collections::BTreeMap::from([((0,0),quality)]),
            &std::collections::BTreeMap::new(),3,compute_weight,0.5,&device);
        assert_eq!(loss.return_components[0].eligible_decision_count,if stopped {1}else{2});
        expected=expected+loss.policy*probability;
    }
    let gradients=expected.backward();
    for baseline in [&baseline0,&baseline1] {
        assert!(baseline.grad(&gradients).is_none_or(|gradient|host(&gradient).iter().all(|value|*value==0.0)),
            "score baseline is detached even when its regression graph is trainable");
    }
    [host(&root.grad(&gradients).unwrap())[0],host(&tail.grad(&gradients).unwrap())[0]]
}

#[test]
fn terminal_return_policy_exact_expected_gradient_and_baseline_cancellation_cpu() {
    // Analytic derivative of -[.5 R_stop + .5(.5 R_tail_stop + .5 R_cap)]/(3*993).
    // A random realized-decision mean would give a nonzero constant-return root
    // gradient and reverse the .6/.8 reward ordering with a zero baseline.
    for (stop,continued,compute_weight) in [(1.0,1.0,0.0),(0.6,0.8,0.0),(0.6,0.8,0.4)] {
        let stop_net=stop-compute_weight*0.1;
        let continue_net=continued-compute_weight*0.45;
        let reference=3.0*crate::refinement_action::REFERENCE_DECISIONS_PER_CALL as f64;
        let expected=[(-0.25*(stop_net-continue_net)/reference) as f32,
            (-0.5*0.25*compute_weight*0.3/reference) as f32];
        for (b0,b1) in [(0.0,0.0),(0.7,0.8),(-1.0,2.0)] {
            close(&expected_terminal_gradients(stop,continued,b0,b1,compute_weight),&expected,2e-8);
        }
        if compute_weight==0.0&&stop<continued {assert!(expected[0]>0.0,"descent must reduce the inferior stop logit");}
    }
}

#[test]
fn fixed_preaction_reference_and_logical_document_weight_ignore_unknown_and_masked_rows_cpu() {
    use crate::refinement_action::loss_with_returns;
    let device=Device::ndarray().autodiff();
    let logits=Tensor::zeros([3],&device).require_grad();
    let baselines=Tensor::zeros([3],&device).require_grad();
    let mut records=Vec::new();
    for owner in 0..3 {
        records.push(scalar_action_record(&logits.clone().slice([owner..owner+1]),
            &baselines.clone().slice([owner..owner+1]),0.75,(0,owner),0.125,false));
    }
    let mut masked=scalar_action_record(&logits.clone().slice([0..1]),&baselines.clone().slice([0..1]),0.75,(0,0),0.0,false);
    masked.eligible[0]=false;records.push(masked);
    let returns=std::collections::BTreeMap::from([((0,0),0.8),((0,1),0.4)]);
    let loss=loss_with_returns(&records,&returns,&std::collections::BTreeMap::from([((0,2),0.125)]),2,0.4,0.5,&device);
    assert_eq!(loss.known_documents,2);assert_eq!(loss.compute,0.5);
    // The unknown owner's execution affects known-owner common cost but must not
    // create compute-only policy supervision on the unknown owner's action.
    let gradients=(loss.policy/3.0).backward(); // D includes the unknown third document.
    let reference=2.0*crate::refinement_action::REFERENCE_DECISIONS_PER_CALL as f32;
    close(&host(&logits.grad(&gradients).unwrap()),&[-0.6/(6.0*reference),-0.2/(6.0*reference),0.0],2e-8);
    let baseline_gradients=(loss.baseline/3.0).backward();
    close(&host(&baselines.grad(&baseline_gradients).unwrap()),&[-0.6/3.0,-0.2/3.0,0.0],2e-6);
}

#[test]
fn fixed_reference_does_not_cap_or_renormalize_larger_supplied_banks_cpu() {
    use crate::refinement_action::{ActionRecord,REFERENCE_DECISIONS_PER_CALL,loss_with_returns};
    let device=Device::ndarray().autodiff();let count=40*39; // More than the reference32 ordered pairs.
    let logit=Tensor::<1>::zeros([1],&device).require_grad();
    let logits=Tensor::cat(vec![Tensor::zeros([count,1],&device),logit.clone().reshape([1,1]).expand([count,1])],1);
    let (log_probability,selected)=crate::refinement_action::choose(logits,&vec![0.75;count],true);
    let record=ActionRecord {log_probability,baseline:Tensor::zeros([count],&device),owners:vec![(0,0);count],
        queries:(0..count).map(Some).collect(),selected,forced:vec![false;count],eligible:vec![true;count],
        executed_rows:count,padded_rows:0,costs:vec![0.0;count],at_cap:false};
    let loss=loss_with_returns(&[record],&std::collections::BTreeMap::from([((0,0),0.8)]),
        &std::collections::BTreeMap::new(),1,0.0,0.5,&device);
    assert_eq!(loss.return_components[0].eligible_decision_count,count);
    let gradients=loss.policy.backward();
    close(&host(&logit.grad(&gradients).unwrap()),&[-0.8*0.5*count as f32/REFERENCE_DECISIONS_PER_CALL as f32],2e-6);
}

#[test]
fn common_trajectory_cost_trains_actions_for_other_documents_shared_work_cpu() {
    use crate::refinement_action::loss_with_returns;
    let device=Device::ndarray().autodiff();
    let root=Tensor::zeros([1],&device).require_grad();let baseline=Tensor::zeros([1],&device);
    let mut expected=Tensor::zeros([1],&device);
    for stopped in [false,true] {
        let records=vec![
            scalar_action_record(&root,&baseline,if stopped {0.75}else{0.25},(0,0),0.1,false),
            // The first owner's action changes shared padding paid by a second
            // owner whose own cap choice is forced and has no policy gradient.
            scalar_action_record(&root,&baseline,0.25,(0,1),if stopped {1.0}else{0.3},true),
        ];
        let returns=std::collections::BTreeMap::from([((0,0),1.0),((0,1),0.4)]);
        let loss=loss_with_returns(&records,&returns,&std::collections::BTreeMap::new(),2,0.4,0.5,&device);
        assert_eq!(loss.return_components[0].cost,0.1);
        assert_eq!(loss.return_components[0].policy_cost,loss.return_components[1].policy_cost);
        assert_eq!(loss.return_components[0].penalty,0.4*loss.compute);
        expected=expected+loss.policy*0.5;
    }
    let gradients=expected.backward();
    let analytic=0.25*0.4*0.7/(2.0*crate::refinement_action::REFERENCE_DECISIONS_PER_CALL as f32);
    close(&host(&root.grad(&gradients).unwrap()),&[analytic],2e-8);
}

#[test]
fn baseline_regression_keeps_document_mean_and_overhead_only_documents_keep_measured_cost_cpu() {
    use crate::refinement_action::loss_with_returns;
    let device=Device::ndarray().autodiff();
    let logit=Tensor::zeros([1],&device).require_grad();
    let baseline=Tensor::from_floats([0.2],&device).require_grad();
    let returns=std::collections::BTreeMap::from([((0,0),0.8),((0,1),0.4)]);
    for decisions in [1,4,8] {
        let records=(0..decisions).map(|_|scalar_action_record(&logit,&baseline,0.75,(0,0),0.0,false)).collect::<Vec<_>>();
        let loss=loss_with_returns(&records,&returns,&std::collections::BTreeMap::from([((0,1),0.25)]),8,0.4,0.5,&device);
        assert_eq!(loss.return_components[1].cost,0.25);assert_eq!(loss.compute,0.25);
        assert_eq!(loss.return_components[1].eligible_decision_count,0);
        let gradients=loss.baseline.backward();
        close(&host(&baseline.grad(&gradients).unwrap()),&[-0.5],2e-6);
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
        let loss=loss_with_returns(&[record],&std::collections::BTreeMap::from([((0,0),0.8)]),
            &std::collections::BTreeMap::new(),1,0.01,0.5,&device);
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
        loss_with_returns(&[record],&std::collections::BTreeMap::from([((0,0),0.8),((0,1),0.4)]),
            &std::collections::BTreeMap::new(),10,0.01,0.5,&device)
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
