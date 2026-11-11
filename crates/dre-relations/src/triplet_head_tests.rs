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
        .with_circuit_states(2).with_slot_chunk(2).init(device);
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
fn relation_vectors(count:usize,device:&Device)->Tensor<2> {
    let values=float((0..count*2).map(|i|((i*7%13) as f32-6.0)/7.0).collect(),[count,2],device);
    if device.is_autodiff(){values.require_grad()}else{values}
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
    let mut round=head.round(plan,&slots,cache,context,&relation_vectors(3,&device),&RelationDomains::all(plan,3,2,&device),&state,None).unwrap();
    let logits=float((0..plan.slots_per_row()).flat_map(|_|(0..3).map(|r|if r==label{8.0}else{-8.0})).collect(),[1,plan.slots_per_row(),3],&device);
    let call=head.joint_circuit.call(round.hidden.clone(),logits,&round.token_logits,&head.joint_circuit.endpoint_tables(context),
        &round.relations,&RelationDomains::all_source(context,3,2),&slots.slot_valid,&round.supplied);
    round.replace_circuit(call.with_document_root(Tensor::zeros([1,1,DOCUMENT_STATES],&device),Tensor::zeros([1,plan.slots_per_row(),DOCUMENT_STATES,2],&device)));
    round
}
fn final_score_current_logp(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    let mut pool=head.initial_state(&plan,2).pool;
    pool.append(pair_proposals(pool.owners(),device));
    let [input,wide]=head.tuple_input.weight.val().dims();
    let weight=Tensor::zeros([input,wide],device);
    set(&mut head.tuple_input.weight,weight);
    set(head.tuple_input.bias.as_mut().unwrap(),Tensor::zeros([wide],device)
        .slice_assign([0..1],Tensor::full([1],5.0,device)));
    set(&mut head.tuple_hidden.weight,Tensor::zeros([wide,2],device)
        .slice_assign([0..1,0..1],Tensor::ones([1,1],device)));
    set(head.tuple_hidden.bias.as_mut().unwrap(),Tensor::zeros([2],device));
    set(&mut head.scoring_output.weight,float(vec![1.0,0.0],[2,1],device));
    set(head.scoring_output.bias.as_mut().unwrap(),Tensor::zeros([1],device));
    let left=biased_round(&head,&plan,&cache,&context,0);
    let right=biased_round(&head,&plan,&cache,&context,1);
    let closed_left=head.score_candidate_pool(&cache,&context,&left,&pool);
    let closed_right=head.score_candidate_pool(&cache,&context,&right,&pool);
    close(&values(&closed_left.scores),&values(&closed_right.scores),1e-6);
    let open=Tensor::zeros([input,wide],device).slice_assign([input-1..input,0..1],Tensor::full([1,1],0.1,device));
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
    // Final energies compare complete raw tuples to the owner's own EMPTY,
    // with the same current-circuit feature in both retained and gold paths.
    assert!((bv[1]-bv[0]).is_finite()&&(bv[2]-bv[0]).is_finite());
    assert!((av[1]-av[0]-(bv[1]-bv[0])).abs()>1e-4,
        "opening the logP feature must change a complete tuple versus own EMPTY");
    let gold_only=TripletCandidate{
        value:TripletValue::Fact{subject:RawSpan{start:0,end:3},relation:0,object:RawSpan{start:3,end:4}},
        tokens:[0,0,1,1],byte_offsets:[0,3,0,1],probability:None,
    };
    let mut annotations=records.clone();
    annotations.push(records[1]);annotations.push((0,gold_only));
    let union=head.score_record_union(&cache,&context,&right,Some(&pool),&annotations);
    let union_pool=union.pool.unwrap();
    close_named("pool union reuse",&values(&union_pool.scores),&bv,2e-5);
    let supervised=values(&union.supervised);
    close_named("supervised union reuse",&supervised[..records.len()],&bv,2e-5);
    assert_eq!(supervised[records.len()],supervised[1],"duplicate owner/raw rows must share an exact value");
    let reference=head.score_candidates(&cache,&context,&right,&[(0,gold_only)],2);
    close_named("same token cover distinct raw bytes",&supervised[records.len()+1..],&values(&reference),2e-5);
    assert_eq!(pool.materialize().unwrap(),records,"gold-only union rows must not enter inference history");
    println!("gpu_pool_final_current_logp_and_own_empty_sensitivity_ok");
}

fn circuit_recurrence_ignores_scoring_output(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    // Exercise nonzero neural soft masks and signed evidence between -3 and 9.
    set(&mut head.field_gates,Tensor::full([CONTINUOUS_FIELDS],0.3,device));
    set(head.relation_strength.output.bias.as_mut().unwrap(),Tensor::full([1],-1.0,device));
    set(head.token_strength.output.bias.as_mut().unwrap(),Tensor::full([1],2.0,device));
    set(head.byte_strength.output.bias.as_mut().unwrap(),Tensor::full([1],-0.5,device));
    let mut intervened=head.clone();
    set(&mut intervened.scoring_output.weight,float(vec![4.0,-7.0],[2,1],device));
    set(intervened.scoring_output.bias.as_mut().unwrap(),Tensor::full([1],3.0,device));
    let domains=RelationDomains::all(&plan,3,2,device);let slots=plan.tensors(device);
    let mut left=head.initial_state(&plan,2);let mut right=left.clone();
    for index in 0..TRIPLET_ROUNDS {
        let a=head.round(&plan,&slots,&cache,&context,&relation_vectors(3,device),&domains,&left,None).unwrap();
        let b=intervened.round(&plan,&slots,&cache,&context,&relation_vectors(3,device),&domains,&right,None).unwrap();
        close_named("scorer-independent round hidden",&values(&a.hidden),&values(&b.hidden),1e-7);
        close_named("scorer-independent signed strengths",&values(&a.feedback_strengths),&values(&b.feedback_strengths),1e-7);
        close_named("scorer-independent circuit posterior",&values(&a.prepared_own().root_log_posterior()),
            &values(&b.prepared_own().root_log_posterior()),1e-7);
        if index>0 {
            let strengths=values(&a.feedback_strengths);
            assert!(strengths[0]<0.0&&strengths[1]>0.0&&strengths[5]<0.0);
            assert!(strengths.iter().all(|&value|value>-(EVIDENCE_NEGATIVE_CAP as f32)&&value<EVIDENCE_POSITIVE_CAP as f32));
            let wa=a.byte_log_evidence.as_ref().expect("signed byte soft evidence");
            let wb=b.byte_log_evidence.as_ref().expect("signed byte soft evidence");
            close_named("scorer-independent byte evidence",&values(wa),&values(wb),1e-7);
        }
        if index+1==TRIPLET_ROUNDS {
            head.finish(&a,&context,&cache,&mut left,751).unwrap();
            intervened.finish(&b,&context,&cache,&mut right,751).unwrap();
        }else {
            let report_a=head.advance(&a,&context,&mut left,751,index).unwrap();
            let report_b=intervened.advance(&b,&context,&mut right,751,index).unwrap();
            assert_eq!(report_a.total_draws,2*TRIPLET_DRAWS);
            assert_eq!(report_b.total_draws,report_a.total_draws);
            assert!(a.scorer_replay.get().is_none()&&b.scorer_replay.get().is_none(),
                "intermediate recurrence must never initialize the retained-history scorer");
            for (name,x,y) in [
                ("confidence",&left.circuit_confidence,&right.circuit_confidence),
                ("entropy",&left.field_entropy,&right.field_entropy),
                ("maximum",&left.field_maximum,&right.field_maximum),
                ("repeats",&left.repeats,&right.repeats),
                ("root summary",&left.root_summary,&right.root_summary),
            ] {
                close_named(name,&values(x),&values(y),1e-7);
                assert!(values(x).iter().all(|value|value.is_finite()),"{name} must remain finite");
            }
            let (fields,bytes)=left.previous_marginals.as_ref().unwrap();
            let (other_fields,other_bytes)=right.previous_marginals.as_ref().unwrap();
            for (field,other) in fields.iter().zip(other_fields) {
                close_named("scorer-independent marginal",&values(field),&values(other),1e-7);
                assert!(!field.is_tracked(),"circuit recurrence state is detached");
            }
            close_named("scorer-independent byte marginal",&values(bytes),&values(other_bytes),1e-7);
            assert!(!bytes.is_tracked());
        }
        assert_eq!(left.pool.valid.to_data().try_to_vec_as::<bool>().unwrap(),
            right.pool.valid.to_data().try_to_vec_as::<bool>().unwrap(),"scorer intervention changed own draws");
        let missing=left.pool.valid.clone().bool_not().reshape([left.pool.owners(),left.pool.capacity(),1]);
        for (x,y) in [
            (left.pool.coordinates.clone(),right.pool.coordinates.clone()),
            (left.pool.byte_offsets.clone(),right.pool.byte_offsets.clone()),
            (left.pool.raw_spans.clone(),right.pool.raw_spans.clone()),
        ] {
            assert_eq!(x.mask_fill(missing.clone(),0).to_data().try_to_vec_as::<i64>().unwrap(),
                y.mask_fill(missing.clone(),0).to_data().try_to_vec_as::<i64>().unwrap(),
                "scoring_output changed a retained own proposal");
        }
        close_named("marginal certainty metadata",&values(&left.circuit_confidence),
            &values(&left.field_maximum.clone().mean_dim(2)),1e-7);
    }
    assert_eq!(left.pool.capacity(),161);assert_eq!(right.pool.capacity(),161);
    println!("gpu_pool_circuit_only_signed_soft_evidence_scorer_invariance_ok");
}

fn signed_strength_numeric_gradients(device:&Device) {
    let device=device.clone().autodiff();
    for z in [-10.0f32,-1.0,0.0,1.0,3.0,20.0] {
        let mut strength=EvidenceStrength::new(2,&device);
        set(strength.output.bias.as_mut().unwrap(),Tensor::full([1],z,&device));
        let output=strength.forward(Tensor::zeros([1,2,2],&device),Tensor::zeros([2,4,8],&device));
        let shifted=z-1.0;let expected=6.0*shifted/(shifted.abs()+1.0)+3.0;
        close_named("signed shifted-softsign value",&values(&output),&[expected;8],2e-6);
        assert!(values(&output).iter().all(|&value|value>-(EVIDENCE_NEGATIVE_CAP as f32)&&value<EVIDENCE_POSITIVE_CAP as f32));
        let gradients=output.sum().backward();
        let derivative=8.0*6.0/(shifted.abs()+1.0).powi(2);
        close_named("signed shifted-softsign derivative",
            &values(&strength.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap()),&[derivative],3e-6);
    }
    println!("gpu_signed_evidence_strength_values_and_gradients_ok");
}

fn circuit_recurrence_likelihood_gradients(device:&Device) {
    let device=device.clone().autodiff();
    let (mut head,_layout,plan,cache,context,_)=fixture(&device);
    set(&mut head.field_gates,Tensor::full([CONTINUOUS_FIELDS],0.2,&device));
    set(head.relation_strength.output.bias.as_mut().unwrap(),Tensor::full([1],-1.0,&device));
    set(head.token_strength.output.bias.as_mut().unwrap(),Tensor::full([1],2.0,&device));
    set(head.byte_strength.output.bias.as_mut().unwrap(),Tensor::full([1],-0.5,&device));
    let domains=RelationDomains::all(&plan,3,2,&device);let slots=plan.tensors(&device);
    let mut state=head.initial_state(&plan,2);
    let first=head.round(&plan,&slots,&cache,&context,&relation_vectors(3,&device),&domains,&state,None).unwrap();
    head.advance(&first,&context,&mut state,499,0).unwrap();
    assert!(first.scorer_replay.get().is_none());
    let (fields,bytes)=state.previous_marginals.as_ref().unwrap();
    assert!(fields.iter().all(|field|!field.is_tracked())&&!bytes.is_tracked());
    let next=head.round(&plan,&slots,&cache,&context,&relation_vectors(3,&device),&domains,&state,None).unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    let loss=next.raw_event_nll(&gold,&[vec![[0,1,0,1]]]).mean();
    assert!(values(&loss).iter().all(|value|value.is_finite()));
    let gradients=loss.backward();
    for (name,network) in [
        ("relation",&head.relation_strength),("token",&head.token_strength),("byte",&head.byte_strength),
    ] {
        let gradient=network.output.bias.as_ref().unwrap().val().grad(&gradients)
            .unwrap_or_else(||panic!("missing {name} signed evidence gradient"));
        assert!(values(&gradient).iter().all(|value|value.is_finite()));
        assert!(values(&gradient).iter().any(|value|value.abs()>1e-12),
            "{name} signed evidence must learn from circuit likelihood");
    }
    assert!(head.scoring_output.weight.val().grad(&gradients).is_none(),
        "intermediate likelihood must not create a scorer gradient");
    assert!(next.scorer_replay.get().is_none());
    println!("gpu_circuit_only_recurrence_likelihood_gradients_ok");
}
fn retained_history_and_gold_isolation(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    set(head.relation_strength.output.bias.as_mut().unwrap(),Tensor::full([1],2.0,device));
    let domains=RelationDomains::all(&plan,3,2,device);let slots=plan.tensors(device);
    let mut own=head.initial_state(&plan,2);let mut exposed=own.clone();let mut reports=Vec::new();
    let mut final_scores=None;
    for index in 0..TRIPLET_ROUNDS {
        exposed.set_relation_gold(&[Some(0),Some(1)],917).unwrap();
        let a=head.round(&plan,&slots,&cache,&context,&relation_vectors(3,device),&domains,&own,None).unwrap();
        let b=head.round(&plan,&slots,&cache,&context,&relation_vectors(3,device),&domains,&exposed,None).unwrap();
        let report=if index+1==TRIPLET_ROUNDS {
            let (report,sa)=head.finish(&a,&context,&cache,&mut own,917).unwrap();
            let (_,sb)=head.finish(&b,&context,&cache,&mut exposed,917).unwrap();
            final_scores=Some((sa,sb));report
        }else {
            let report=head.advance(&a,&context,&mut own,917,index).unwrap();
            head.advance(&b,&context,&mut exposed,917,index).unwrap();report
        };
        reports.push(report.invalid_draws);assert_eq!(report.total_draws,2*TRIPLET_DRAWS);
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
    assert!(own.previous_marginals.is_some());assert!(own.previous_hidden.is_some());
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
    assert_eq!(masked.records.count,4,"expensive scorer consumes live rows, not invalid history holes");
    assert_eq!(masked.scores.dims(),[4]);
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
    let annotations=pool.materialize().unwrap();
    let union=head.score_record_union(&cache,&context,&round,Some(&pool),&annotations);
    assert!(union.supervised.is_tracked(),"detached matching readout must not replace supervised tape");
    let selected=union.supervised.clone().slice([1..2]);
    let scores=union.pool.unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    let objective=scores.scores.clone().mask_fill(scores.valid.bool_not(),0.0).mean()
        +selected.sum()+round.raw_event_nll(&gold,&[vec![[0,1,0,1]]]).mean();
    let gradients=objective.backward();
    for (name,gradient) in [
        ("tuple_input",head.tuple_input.weight.val().grad(&gradients)),
        ("tuple_hidden",head.tuple_hidden.weight.val().grad(&gradients)),
        ("shared_scorer",head.scoring_output.weight.val().grad(&gradients)),
        ("runtime_relations",round.relations.grad(&gradients)),
        ("relation_projection",head.joint_circuit.relation_projection.weight.val().grad(&gradients)),
    ] {
        let gradient=gradient.unwrap_or_else(||panic!("missing {name} gradient"));let values=values(&gradient);
        assert!(values.iter().all(|v|v.is_finite()));assert!(values.iter().any(|v|v.abs()>1e-12));
    }
    let [input,wide]=head.tuple_input.weight.val().dims();
    let appended=head.tuple_input.weight.val().grad(&gradients).unwrap().slice([input-1..input,0..wide]);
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

fn runtime_relation_inventory(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    let relation_bias=head.relation_head.bias.as_ref().expect("learned relation compatibility bias").val();
    assert_eq!(relation_bias.dims(),[2]);
    assert!(values(&relation_bias).iter().all(|&value|value==0.0),"fresh relation bias is zero");
    set(&mut head.field_gates,Tensor::full([CONTINUOUS_FIELDS],0.3,device));
    set(&mut head.scoring_output.weight,float(vec![0.4,-0.2],[2,1],device));
    let slots=plan.tensors(device);
    // The same parameters accept a larger inventory without any module reload.
    for count in [3,5] {
        let definitions=relation_vectors(count,device);
        let permutation=int((0..count).rev().map(|i|i as i32).collect(),[count],device);
        let permuted=definitions.clone().select(0,permutation.clone());
        let domains=RelationDomains::all(&plan,count,count-1,device);
        let permuted_domains=RelationDomains::all(&plan,count,0,device);
        let mut state=head.initial_state(&plan,count-1);
        let mut other=head.initial_state(&plan,0);
        let a=head.round(&plan,&slots,&cache,&context,&definitions,&domains,&state,None).unwrap();
        let b=head.round(&plan,&slots,&cache,&context,&permuted,&permuted_domains,&other,None).unwrap();
        close_named("runtime relation compatibility permutation",&values(&a.relation_logits.clone().select(2,permutation.clone())),
            &values(&b.relation_logits),3e-6);
        close_named("runtime relation circuit permutation",
            &values(&a.prepared_own().conditional_log_marginals(false).0.select(2,permutation.clone())),
            &values(&b.prepared_own().conditional_log_marginals(false).0),3e-5);
        let fact=|relation|TripletCandidate {
            value:TripletValue::Fact{subject:RawSpan{start:0,end:1},relation,object:RawSpan{start:3,end:4}},
            tokens:[0,0,1,1],byte_offsets:[0,1,0,1],probability:None,
        };
        let empty=TripletCandidate{value:TripletValue::Empty,tokens:[context.none;4],byte_offsets:[0;4],probability:None};
        close_named("runtime relation scorer permutation",
            &values(&head.score_candidates(&cache,&context,&a,&[(0,fact(0)),(0,empty)],count-1)),
            &values(&head.score_candidates(&cache,&context,&b,&[(0,fact(count-1)),(0,empty)],0)),3e-5);
        head.advance(&a,&context,&mut state,731,0).unwrap();
        head.advance(&b,&context,&mut other,731,0).unwrap();
        let a=head.round(&plan,&slots,&cache,&context,&definitions,&domains,&state,None).unwrap();
        let b=head.round(&plan,&slots,&cache,&context,&permuted,&permuted_domains,&other,None).unwrap();
        close_named("runtime relation recurrent expectation permutation",&values(&a.hidden),&values(&b.hidden),3e-5);
        close_named("runtime relation feedback permutation",&values(&a.feedback_strengths),&values(&b.feedback_strengths),3e-5);
    }
    let device=device.clone().autodiff();
    let (mut head,_layout,plan,cache,context,_)=fixture(&device);
    set(&mut head.scoring_output.weight,float(vec![0.4,-0.2],[2,1],&device));
    let definitions=relation_vectors(5,&device);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&definitions,
        &RelationDomains::all(&plan,5,4,&device),&head.initial_state(&plan,4),None).unwrap();
    let candidate=TripletCandidate{value:TripletValue::Fact{subject:RawSpan{start:0,end:1},relation:3,
        object:RawSpan{start:3,end:4}},tokens:[0,0,1,1],byte_offsets:[0,1,0,1],probability:None};
    let gold=JointGoldEvents::from_host(vec![0],vec![3,0,0,1,1],vec![0],vec![true;5],1,&device);
    let loss=round.raw_event_nll(&gold,&[vec![[0,1,0,1]]]).mean()
        +head.score_candidates(&cache,&context,&round,&[(0,candidate)],4).sum();
    let gradients=loss.backward();
    let bias_gradient=values(&head.relation_head.bias.as_ref().unwrap().val().grad(&gradients)
        .expect("relation compatibility bias gradient"));
    assert!(bias_gradient.iter().all(|value|value.is_finite()));
    assert!(bias_gradient.iter().any(|value|value.abs()>1e-12));
    for gradient in [definitions.grad(&gradients),head.relation_head.weight.val().grad(&gradients),
        head.joint_circuit.relation_projection.weight.val().grad(&gradients),head.scoring_output.weight.val().grad(&gradients)] {
        let gradient=values(&gradient.expect("semantic consumer gradient"));
        assert!(gradient.iter().all(|value|value.is_finite()));
        assert!(gradient.iter().any(|value|value.abs()>1e-12));
    }
}

#[test]
#[ignore="requires the parent-controlled CUDA window and DRE_TEST_GPU=1"]
fn gpu_runtime_relation_inventory_permutation_and_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    runtime_relation_inventory(&dre_core::gpu_device());
}

#[test]
#[ignore="requires the parent-controlled CUDA window and DRE_TEST_GPU=1"]
fn gpu_sampled_pool_cuda_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    final_score_current_logp(&device);
    circuit_recurrence_ignores_scoring_output(&device);
    signed_strength_numeric_gradients(&device);
    circuit_recurrence_likelihood_gradients(&device);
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

#[test]
#[ignore="Controlled CUDA public evidence/local-text intervention; requires DRE_TEST_GPU=1"]
fn gpu_public_evidence_consumes_pair_context_without_changing_old_features(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(2).init(&device);
    let [input,wide]=head.tuple_input.weight.val().dims();
    set(&mut head.tuple_input.weight,Tensor::zeros([input,wide],&device));
    set(head.tuple_input.bias.as_mut().unwrap(),Tensor::ones([wide],&device));
    set(&mut head.tuple_hidden.weight,Tensor::zeros([wide,2],&device)
        .slice_assign([0..1,0..1],Tensor::ones([1,1],&device)));
    set(head.tuple_hidden.bias.as_mut().unwrap(),Tensor::zeros([2],&device));
    set(&mut head.scoring_output.weight,float(vec![1.0,0.0],[2,1],&device));
    set(&mut head.evidence_output.weight,Tensor::eye(2,&device));
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[6],6),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=float((0..12).map(|i|(i as f32*0.4).sin()).collect(),[1,6,2],&device).require_grad();
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"abcdef",
            token_offsets:&[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,&layout);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),
        &RelationDomains::all(&plan,3,2,&device),&head.initial_state(&plan,2),None).unwrap();
    let candidate=TripletCandidate{value:TripletValue::Fact{subject:RawSpan{start:1,end:2},relation:0,
        object:RawSpan{start:4,end:5}},tokens:[1,1,4,4],byte_offsets:[0,1,0,1],probability:None};
    let candidates=vec![Some(candidate);2];let records=vec![(0,candidate),(1,candidate)];
    // Intervene only on the attached local source. Existing document values,
    // span features, evidence keys, hidden, relation features and logP stay fixed.
    let changed_source=(cache.source_h_final.clone()+0.8).detach().require_grad();
    let mut changed=cache.clone();changed.source_h_final=changed_source.clone();changed.source_prefix=OnceLock::new();
    let baseline=head.score_candidates(&cache,&context,&round,&records,2);
    let zero_changed=head.score_candidates(&changed,&context,&round.clone(),&records,2);
    close_named("zero new projection preserves score",&values(&baseline),&values(&zero_changed),0.0);
    let (zero_a,zero_b)=head.evidence_for_candidates(&cache,&context,&round,&candidates,2);
    let (zero_c,zero_d)=head.evidence_for_candidates(&changed,&context,&round,&candidates,2);
    close_named("zero projection preserves public start evidence",&values(&zero_a),&values(&zero_c),0.0);
    close_named("zero projection preserves public end evidence",&values(&zero_b),&values(&zero_d),0.0);
    set(&mut head.pair_context_input.weight,Tensor::zeros([6,wide],&device)
        .slice_assign([2..3,0..1],Tensor::full([1,1],0.5,&device)));
    let pair_cache=head.native_pair_projection(&cache,&context,&records,2);
    assert_eq!(pair_cache.unique_count,2,"two owners share one projected pair plus EMPTY");
    let native=head.tuple_embeddings(&cache,&context,&round,&records,2,
        pair_cache.values.select(0,pair_cache.ids));
    let native_score=head.scoring_output.forward(native).reshape([2]);
    let replay_score=head.score_candidates(&cache,&context,&round.clone(),&records,2);
    close_named("public native feature versus replay",&values(&native_score),&values(&replay_score),2e-5);
    let changed_score=head.score_candidates(&changed,&context,&round.clone(),&records,2);
    assert!(values(&changed_score).iter().zip(values(&replay_score)).any(|(a,b)|(a-b).abs()>1e-5));
    let (a,b)=head.evidence_for_candidates(&cache,&context,&round,&candidates,2);
    let (c,d)=head.evidence_for_candidates(&changed,&context,&round,&candidates,2);
    assert!(values(&a).iter().zip(values(&c)).chain(values(&b).iter().zip(values(&d))).any(|(a,b)|(a-b).abs()>1e-6),
        "actual public evidence caller consumes the local supporting text");
    let gradients=(c.sum()+d.sum()).backward();
    for gradient in [changed_source.grad(&gradients).map(|g|values(&g)),head.pair_context_input.weight.val().grad(&gradients).map(|g|values(&g))]{
        let gradient=gradient.expect("public evidence attached pair/source adjoint");
        assert!(gradient.iter().all(|v|v.is_finite())&&gradient.iter().any(|v|v.abs()>1e-8));
    }
}

#[path = "soft_diffusion_probe.rs"]
mod soft_diffusion_probe;

#[test]
#[ignore = "requires the registered H016 CUDA window and DRE_TEST_GPU=1"]
fn gpu_soft_diffusion_synthetic() {
    soft_diffusion_probe::run();
}

#[test]
#[ignore = "requires the parent-controlled CUDA window and DRE_TEST_GPU=1"]
fn gpu_soft_diffusion_exact_support() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    soft_diffusion_probe::exact_support();
}
