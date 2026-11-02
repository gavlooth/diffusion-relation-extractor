#![cfg(feature="cuda")]
use super::*;
use crate::gpu_sampling::GpuTupleProposals;
use dre_core::DocumentLayout;

fn values<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.clone().inner().to_data().try_to_vec_as::<f32>().unwrap()}
fn close(actual:&[f32],expected:&[f32],tolerance:f32) {close_named("tensor comparison",actual,expected,tolerance);}
fn close_named(name:&str,actual:&[f32],expected:&[f32],tolerance:f32) {
    assert_eq!(actual.len(),expected.len(),"{name} shape");
    for (index,(&a,&b)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite()&&b.is_finite(){
            assert!((a-b).abs()<=tolerance*(1.0+b.abs()),
                "{name}[{index}]: {a} != {b}; actual={actual:?}, expected={expected:?}");
        }else{assert_eq!(a,b,"{name}[{index}]");}
    }
}
fn set<const D:usize>(parameter:&mut Param<Tensor<D>>,value:Tensor<D>) {
    let device=value.device();
    *parameter=parameter.clone().map(|_|if device.is_autodiff(){value.detach().require_grad()}else{value});
}
fn fixture(device:&Device)->(TripletDenoiser,BatchLayout,SlotPlan,TripletSourceCache,SourcePointerContext,Tensor<3>) {
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],device);
    let features=if device.is_autodiff(){features.require_grad()}else{features};
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features.clone(),&layout);
    (head,layout,plan,cache,context,features)
}
fn pair_proposals(owners:usize,device:&Device)->GpuTupleProposals {
    let coordinates=(0..owners).flat_map(|_|[0,0,0,1,1,1,0,0,1,1]).collect();
    let bytes=(0..owners*2).flat_map(|_|[0,1,0,1]).collect();
    let raw=(0..owners*2).flat_map(|_|[0i64,1,3,4]).collect();
    GpuTupleProposals{coordinates:int(coordinates,[owners,2,5],device),byte_offsets:int(bytes,[owners,2,4],device),
        raw_spans:Tensor::from_data(TensorData::new(raw,[owners,2,4]),(device,burn::tensor::DType::I64)),
        valid:boolean(vec![true;owners*2],[owners,2],device)}
}
fn biased_round(head:&TripletDenoiser,plan:&SlotPlan,cache:&TripletSourceCache,context:&SourcePointerContext,label:usize)->TripletRound {
    let device=context.values.device();let state=head.initial_state(plan,2);let slots=plan.tensors(&device);
    let mut round=head.round(plan,&slots,cache,context,&RelationDomains::all(plan,3,2,&device),&state,None).unwrap();
    let logits=float((0..plan.slots_per_row()).flat_map(|_|(0..3).map(|r|if r==label{8.0}else{-8.0})).collect(),[1,plan.slots_per_row(),3],&device);
    let call=head.joint_circuit.call(round.hidden.clone(),logits,&round.token_logits,&head.joint_circuit.endpoint_tables(context),&slots.slot_valid,&round.supplied);
    round.replace_circuit(call.with_document_root(Tensor::zeros([1,1,DOCUMENT_STATES],&device),Tensor::zeros([1,plan.slots_per_row(),DOCUMENT_STATES,2],&device)));
    round
}
fn complete_mixture_and_current_logp(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    let mut pool=head.initial_state(&plan,2).pool;
    pool.append(pair_proposals(pool.owners(),device));
    let weight=Tensor::zeros([19,2],device);
    set(&mut head.tuple_input.weight,weight);
    set(head.tuple_input.bias.as_mut().unwrap(),float(vec![5.0,0.0],[2],device));
    set(&mut head.scoring_output.weight,float(vec![1.0,0.0],[2,1],device));
    set(head.scoring_output.bias.as_mut().unwrap(),Tensor::zeros([1],device));
    let left=biased_round(&head,&plan,&cache,&context,0);
    let right=biased_round(&head,&plan,&cache,&context,1);
    let closed_left=head.score_candidate_pool(&cache,&context,&left,&pool);
    let closed_right=head.score_candidate_pool(&cache,&context,&right,&pool);
    close(&values(&closed_left.scores),&values(&closed_right.scores),1e-6);
    let open=Tensor::zeros([19,2],device).slice_assign([18..19,0..1],Tensor::full([1,1],0.1,device));
    set(&mut head.tuple_input.weight,open);
    // Parameter snapshots are fixed within a round; cloning keeps the same
    // circuit while invalidating the scorer snapshot for this intervention.
    let left=left.clone();let right=right.clone();
    let a=head.score_candidate_pool(&cache,&context,&left,&pool);
    let b=head.score_candidate_pool(&cache,&context,&right,&pool);
    let av=values(&a.scores);let bv=values(&b.scores);
    assert!(av[1]>av[2],"first current circuit prefers relation zero");
    assert!(bv[2]>bv[1],"same retained alternatives revise rank under a later circuit");
    assert_eq!(pool.capacity(),3,"rescoring must not replace or add a winner");
    let records=pool.materialize().unwrap();
    let gold_scores=head.score_candidates(&cache,&context,&right,&records,2);
    close(&values(&gold_scores),&bv,2e-5);
    // A true weighted sum lies strictly between complete alternatives in this
    // scalar feature intervention; it must not be an argmax feature vector.
    let feature=values(&b.feedback);let scores=burn::tensor::activation::softmax(b.scores.clone(),1);
    let probabilities=values(&scores);
    assert!(probabilities[0]>0.0&&probabilities[1]>0.0&&probabilities[2]>0.0);
    let logp=values(&right.candidate_log_probs(&records));
    let mut expected=0.0;
    for candidate in 0..3 {
        let z=5.0+0.1*logp[candidate];let embedding=z/(1.0+(-z).exp());
        expected+=probabilities[candidate]*embedding;
    }
    assert!((feature[0]-expected).abs()<2e-5);
    // Fix the circuit and all tuple features; change only shared MLP energies.
    // Mask-control confidence must remain circuit-derived while neural tuple
    // feedback is still free to respond to the scorer's weighting.
    set(&mut head.scoring_output.weight,Tensor::zeros([2,1],device));
    let uniform_round=right.clone();
    let uniform=head.score_candidate_pool(&cache,&context,&uniform_round,&pool);
    let uniform_feature=values(&uniform.feedback);
    assert!(feature.iter().zip(&uniform_feature).any(|(&a,&b)|(a-b).abs()>1e-6),
        "MLP energy intervention must change complete-tuple mixture");
    let prepared=right.prepared_own();
    let (relation,_)=prepared.conditional_log_marginals(false);
    let (positive,_)=prepared.conditional_branch_token_log_marginals();
    let span=prepared.supplied_positive_span_log_marginals();
    let bytes=right.positive_byte_marginals(&positive,span.as_ref());
    let mut weighted_state=head.initial_state(&plan,2);weighted_state.pool=pool.clone();
    let mut uniform_state=weighted_state.clone();
    weighted_state.persist_marginals(&right,relation.clone().exp(),positive.clone().map(|log|log.exp()),
        bytes.clone(),prepared.root_log_posterior(),&b);
    uniform_state.persist_marginals(&right,relation.exp(),positive.map(|log|log.exp()),
        bytes,prepared.root_log_posterior(),&uniform);
    close_named("fixed-circuit confidence under MLP intervention",&values(&weighted_state.circuit_confidence),
        &values(&uniform_state.circuit_confidence),1e-7);
    close_named("marginal-certainty metadata summary",&values(&weighted_state.circuit_confidence),
        &values(&weighted_state.field_maximum.clone().mean_dim(2)),1e-7);
    assert!(values(&weighted_state.circuit_confidence).iter().all(|value|value.is_finite()&&*value>0.0),
        "circuit-confidence metadata is populated, not a dead zero slot");
    println!("gpu_pool_mlp_mixture_changes_without_direct_mask_confidence_feedback_ok");
    println!("gpu_pool_current_logp_late_revision_and_complete_mixture_ok");
}
fn retained_history_and_gold_isolation(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    set(head.relation_strength.output.bias.as_mut().unwrap(),Tensor::full([1],2.0,device));
    let domains=RelationDomains::all(&plan,3,2,device);let slots=plan.tensors(device);
    let mut own=head.initial_state(&plan,2);let mut exposed=own.clone();let mut reports=Vec::new();
    let mut final_scores=None;
    for index in 0..TRIPLET_ROUNDS {
        exposed.set_relation_gold(&[Some(0),Some(1)],917).unwrap();
        let a=head.round(&plan,&slots,&cache,&context,&domains,&own,None).unwrap();
        let b=head.round(&plan,&slots,&cache,&context,&domains,&exposed,None).unwrap();
        let (report,sa)=if index+1==TRIPLET_ROUNDS{head.finish(&a,&context,&cache,&mut own,917).unwrap()}
            else{head.advance(&a,&context,&cache,&mut own,917,index).unwrap()};
        let (_,sb)=if index+1==TRIPLET_ROUNDS{head.finish(&b,&context,&cache,&mut exposed,917).unwrap()}
            else{head.advance(&b,&context,&cache,&mut exposed,917,index).unwrap()};
        reports.push(report.invalid_draws);assert_eq!(report.total_draws,2*TRIPLET_DRAWS);
        final_scores=Some((sa,sb));
    }
    assert_eq!(own.pool.capacity(),161);assert_eq!(own.round,10);
    let own_valid=own.pool.valid.to_data().try_to_vec_as::<bool>().unwrap();
    let exposed_valid=exposed.pool.valid.to_data().try_to_vec_as::<bool>().unwrap();
    assert_eq!(own_valid,exposed_valid,"gold exposure changed retained validity/dedup");
    let missing=own.pool.valid.clone().bool_not().reshape([own.pool.owners(),own.pool.capacity(),1]);
    // Rejected/duplicate draw addresses are not part of the inventory. Compare
    // every retained address exactly, not unused masked sampler storage.
    for (name,left,right) in [
        ("token",own.pool.coordinates.clone(),exposed.pool.coordinates.clone()),
        ("raw",own.pool.raw_spans.clone(),exposed.pool.raw_spans.clone()),
        ("byte",own.pool.byte_offsets.clone(),exposed.pool.byte_offsets.clone()),
    ] {
        let left=left.mask_fill(missing.clone(),0).to_data().try_to_vec_as::<i64>().unwrap();
        let right=right.mask_fill(missing.clone(),0).to_data().try_to_vec_as::<i64>().unwrap();
        for (index,(&a,&b)) in left.iter().zip(&right).enumerate() {
            assert_eq!(a,b,"gold exposure changed valid {name} coordinate at flat index {index}");
        }
    }
    let (a,b)=final_scores.unwrap();
    assert_eq!(a.valid.to_data().try_to_vec_as::<bool>().unwrap(),b.valid.to_data().try_to_vec_as::<bool>().unwrap(),
        "gold exposure changed current-event feasibility");
    close_named("gold isolation scores",&values(&a.scores),&values(&b.scores),3e-5);
    close_named("gold isolation complete-tuple feedback",&values(&a.feedback),&values(&b.feedback),3e-5);
    close_named("gold isolation field entropy",&values(&own.field_entropy),&values(&exposed.field_entropy),3e-5);
    close_named("gold isolation field maximum",&values(&own.field_maximum),&values(&exposed.field_maximum),3e-5);
    let records=own.pool.materialize_scored(&a).unwrap();let mut identities=[std::collections::BTreeSet::new(),std::collections::BTreeSet::new()];
    let mut empty=[0usize;2];
    for (owner,candidate,energy) in records {
        assert!(energy.is_finite());assert!(candidate.probability.is_none());
        assert!(identities[owner].insert(candidate.value),"raw identity duplicates remain masked");
        match candidate.value {
            TripletValue::Empty=>empty[owner]+=1,
            TripletValue::Fact{subject,object,..}=>for span in [subject,object] {
                assert!(span.start<span.end);assert!("aéx".get(span.start..span.end).is_some(),"UTF8 must be legal raw source bytes");
            },
        }
    }
    assert_eq!(empty,[1,1]);assert!(identities.iter().all(|pool|pool.len()<=161));
    assert!(own.previous_marginals.is_some());assert!(own.previous_tuple.is_some());
    assert!(values(&own.field_entropy).iter().all(|v|v.is_finite()));
    let invalid=Tensor::cat(reports,0).sum().to_data().try_to_vec_as::<i32>().unwrap()[0];
    assert!((0..=(2*TRIPLET_ROUNDS*TRIPLET_DRAWS) as i32).contains(&invalid));
    // Invalid proposals and repeated raw aliases cannot enlarge the valid set.
    let mut mask_pool=head.initial_state(&plan,2).pool;
    let mut proposals=pair_proposals(mask_pool.owners(),device);
    proposals.valid=boolean(vec![true,false,true,false],[2,2],device);
    let missing=proposals.valid.clone().bool_not().reshape([2,2,1]);
    proposals.coordinates=proposals.coordinates.mask_fill(missing.clone(),-1);
    proposals.byte_offsets=proposals.byte_offsets.mask_fill(missing.clone(),-1);
    proposals.raw_spans=proposals.raw_spans.mask_fill(missing,-1);
    mask_pool.append(proposals.clone());mask_pool.append(proposals);
    let inventory=mask_pool.materialize().unwrap();assert_eq!(inventory.len(),4);
    let round=biased_round(&head,&plan,&cache,&context,0);
    let masked=head.score_candidate_pool(&cache,&context,&round,&mask_pool);
    assert!(values(&masked.feedback).iter().all(|v|v.is_finite()),"rejected addresses cannot poison the mixture");
    assert!(values(&masked.scores.mask_fill(masked.valid.bool_not(),0.0)).iter().all(|v|v.is_finite()));
    println!("gpu_pool_ten_rounds_dedup_utf8_mask_gold_isolation_ok");
}
fn finite_real_gradients(device:&Device) {
    let device=device.clone().autodiff();let (mut head,_layout,plan,cache,context,features)=fixture(&device);
    set(&mut head.scoring_output.weight,Tensor::full([2,1],0.2,&device));
    let mut pool=head.initial_state(&plan,2).pool;
    pool.append(pair_proposals(pool.owners(),&device));
    let round=biased_round(&head,&plan,&cache,&context,0);
    let read_only=round.read_only_own();
    assert!(std::ptr::eq(read_only,round.read_only_own()),"one read-only view is reused per round");
    assert!(!read_only.hidden.device().is_autodiff());
    assert!(!read_only.byte_projection().query.device().is_autodiff());
    assert!(!read_only.byte_projection().source.device().is_autodiff());
    assert!(!read_only.prepared_own().root_log_posterior().device().is_autodiff());
    let feature=round.candidate_log_probs(&[(0,TripletCandidate {
        value:TripletValue::Fact{subject:RawSpan{start:0,end:1},relation:0,object:RawSpan{start:3,end:4}},
        tokens:[0,0,1,1],byte_offsets:[0,1,0,1],probability:None,
    })]);
    assert!(!feature.is_tracked(),"read-only MLP logP feature must not seed a circuit VJP");
    let scores=head.score_candidate_pool(&cache,&context,&round,&pool);
    let gold=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    let objective=scores.scores.clone().mask_fill(scores.valid.bool_not(),0.0).mean()
        +round.raw_event_nll(&gold,&[vec![[0,1,0,1]]]).mean();
    let gradients=objective.backward();
    for (name,gradient) in [
        ("tuple_input",head.tuple_input.weight.val().grad(&gradients)),
        ("shared_scorer",head.scoring_output.weight.val().grad(&gradients)),
    ] {
        let gradient=gradient.unwrap_or_else(||panic!("missing {name} gradient"));let values=values(&gradient);
        assert!(values.iter().all(|v|v.is_finite()));assert!(values.iter().any(|v|v.abs()>1e-12));
    }
    let appended=head.tuple_input.weight.val().grad(&gradients).unwrap().slice([18..19,0..2]);
    assert!(values(&appended).iter().any(|v|v.abs()>1e-12),"new logP input row must receive a real gradient");
    let encoder=features.grad(&gradients).expect("source encoder path remains unfrozen");
    assert!(values(&encoder).iter().all(|v|v.is_finite()));assert!(values(&encoder).iter().any(|v|v.abs()>1e-12));
    println!("gpu_pool_real_finite_gradients_and_logp_row_ok");
}

fn soft_byte_evidence_gradients(device:&Device) {
    let device=device.clone().autodiff();
    // Preserve the original C=3 failure and exercise padded output token rows,
    // query/weight rows, multiple fields/owners, and a missing source address.
    let cases=[
        ("source row stride",1,1,2,
            vec![0.2,-0.3,0.7],
            vec![0.1,0.3,-0.2,-0.4,0.2,0.5],
            vec![-0.2,0.4,0.1],
            vec![false,false,true,false,true,false],vec![false;2]),
        ("odd token and byte strides",2,2,3,
            vec![0.2,-0.3,0.7,0.1,0.4,-0.2,-0.4,0.2,0.5,0.6,-0.1,0.3],
            vec![0.1,0.3,-0.2,-0.4,0.2,0.5,0.3,-0.2,0.4],
            vec![-0.2,0.4,0.1,0.3,-0.1,0.2,-0.4,0.1,0.2,0.3,-0.2,0.4],
            vec![false,false,true,false,true,false,false,false,false],
            vec![false,false,false,false,true,false]),
    ];
    for (case,fields,owners,tokens,q_data,source_data,weight_data,outside_data,missing_data) in cases {
        let q=float(q_data.clone(),[fields,owners,3],&device).require_grad();
        let source=float(source_data.clone(),[1,tokens,3],&device).require_grad();
        let weights=float(weight_data.clone(),[fields,owners,3],&device).require_grad();
        let outside=boolean(outside_data,[1,tokens,3],&device);
        let missing=boolean(missing_data,[owners,tokens],&device);
        let result=gpu_byte_evidence::integrate(q.clone(),source.clone(),weights.clone(),outside.clone().float(),missing.clone().float());
        let actual=values(&result);let gradient=result.sum().backward();
        let actual_gradients=[values(&q.grad(&gradient).unwrap()),values(&source.grad(&gradient).unwrap()),values(&weights.grad(&gradient).unwrap())];
        let q2=float(q_data,[fields,owners,3],&device).require_grad();
        let source2=float(source_data,[1,tokens,3],&device).require_grad();
        let weights2=float(weight_data,[fields,owners,3],&device).require_grad();
        let logits=(q2.clone().unsqueeze_dim::<4>(2)+source2.clone().unsqueeze_dim::<4>(0))
            .mask_fill(outside.unsqueeze_dim::<4>(0),f32::NEG_INFINITY);
        let reference=stable_logsumexp(log_softmax(logits,3)+weights2.clone().unsqueeze_dim::<4>(2),3)
            .reshape([fields,owners,tokens]).mask_fill(missing.reshape([1,owners,tokens]),0.0);
        close_named(case,&actual,&values(&reference),3e-6);let gradient=reference.sum().backward();
        let expected=[values(&q2.grad(&gradient).unwrap()),values(&source2.grad(&gradient).unwrap()),values(&weights2.grad(&gradient).unwrap())];
        for ((name,actual),expected) in ["query","source","weights"].into_iter().zip(actual_gradients.iter()).zip(expected.iter()) {
            assert_eq!(actual.len(),expected.len(),"{case}/{name} gradient shape");
            for (index,(&a,&b)) in actual.iter().zip(expected).enumerate() {
                assert!(a.is_finite(),"{case}/{name} gradient {index} is not finite: {actual:?}");
                assert!((a-b).abs()<=5e-6*(1.0+b.abs()),
                    "{case}/{name} gradient {index}: {a} != {b}; actual={actual:?}, expected={expected:?}");
            }
        }
    }
    println!("gpu_soft_byte_evidence_forward_and_gradients_ok");
}

#[test]
#[ignore="requires the parent-controlled CUDA window and DRE_TEST_GPU=1"]
fn gpu_sampled_pool_cuda_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    complete_mixture_and_current_logp(&device);
    retained_history_and_gold_isolation(&device);
    finite_real_gradients(&device);
    soft_byte_evidence_gradients(&device);
}

#[test]
#[ignore="requires the parent-controlled CUDA window and DRE_TEST_GPU=1"]
fn gpu_soft_byte_evidence_cuda_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    soft_byte_evidence_gradients(&dre_core::gpu_device());
}
