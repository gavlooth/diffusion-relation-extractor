use super::*;
use burn::tensor::activation::log_softmax;
use crate::gpu_sampling::GpuTupleProposals;
use dre_core::DocumentLayout;
use crate::field_state::{FieldAssignment,FieldConstraint,FieldReference,MaskedState};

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
    fixture_text(device,"aéx",&[(0,3),(3,4)])
}
fn fixture_text(device:&Device,text:&str,token_offsets:&[(usize,usize)])->(TripletDenoiser,BatchLayout,SlotPlan,TripletSourceCache,SourcePointerContext,Tensor<3>) {
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_circuit_states(2).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],device);
    let features=if device.is_autodiff(){features.require_grad()}else{features};
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets}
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
        valid:boolean(vec![true;owners*2],[owners,2],device),rejection_reasons:Tensor::zeros([owners,2],device)}
}
fn hidden_state(plan:&SlotPlan,context:&SourcePointerContext,labels:usize,no_relation:usize)->(RelationDomains,FieldReference,MaskedState) {
    let domains=RelationDomains::all(plan,labels,no_relation,&context.values.device());
    let reference=FieldReference::new(plan,context).unwrap();
    let state=MaskedState::hidden(plan,&domains,&reference,labels,no_relation).unwrap();
    (domains,reference,state)
}
fn assignment(relation:usize)->FieldAssignment {
    FieldAssignment{relation,endpoints:[
        PointerEndpoint{token:0,byte_offset:0},PointerEndpoint{token:0,byte_offset:3},
        PointerEndpoint{token:1,byte_offset:0},PointerEndpoint{token:1,byte_offset:1}]}
}
fn biased_step(head:&TripletDenoiser,plan:&SlotPlan,cache:&TripletSourceCache,context:&SourcePointerContext,label:usize)->TripletStep {
    let device=context.values.device();let (domains,reference,state)=hidden_state(plan,context,3,2);let slots=plan.tensors(&device);
    let mut step=head.step(plan,&slots,cache,context,&relation_vectors(3,&device),&domains,&state,&reference,None).unwrap();
    let logits=float((0..plan.slots_per_row()).flat_map(|_|(0..3).map(|r|if r==label{8.0}else{-8.0})).collect(),[1,plan.slots_per_row(),3],&device);
    let call=head.joint_circuit.call(step.hidden.clone(),logits,&step.token_logits,&head.joint_circuit.endpoint_tables(context),
        &step.relations,&RelationDomains::all_source(context,3,2),&slots.slot_valid,&step.supplied);
    step.replace_circuit(call.with_document_root(Tensor::zeros([1,1,DOCUMENT_STATES],&device),Tensor::zeros([1,plan.slots_per_row(),DOCUMENT_STATES,2],&device)));
    step
}
fn final_score_current_logp(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let mut pool=GpuCandidatePool::new(&plan,2,device);
    pool.append(pair_proposals(pool.owners(),device));
    let records=pool.materialize().unwrap();
    let early=biased_step(&head,&plan,&cache,&context,0);
    let final_step=biased_step(&head,&plan,&cache,&context,1);
    let first=early.score_candidate_pool(&pool);
    let last=final_step.score_candidate_pool(&pool);
    let a=values(&first.scores);let b=values(&last.scores);
    assert!(a[1]>a[2]&&b[2]>b[1],"the final circuit must revise retained candidate order");
    close_named("pool exact event logP",&b,&values(&final_step.candidate_log_probs(&records)),5e-5);
    assert!(b.iter().all(|v|v.is_finite()&&*v<=5e-5));
    let empty=biased_step(&head,&plan,&cache,&context,2);
    let abstention=values(&empty.score_candidate_pool(&pool).scores);
    assert!(abstention[0]>abstention[1]&&abstention[0]>abstention[2],"the circuit's EMPTY event can defeat every positive proposal");
    let mut published=records.clone();final_step.candidate_probabilities(&mut published).unwrap();
    for ((_,candidate),logp) in published.iter().zip(&b) {
        assert!((candidate.probability.unwrap()-(*logp as f64).exp()).abs()<5e-5);
    }
    pool.append(pair_proposals(pool.owners(),device));
    let repeated=final_step.score_candidate_pool(&pool);
    assert_eq!(pool.materialize().unwrap(),records,"repeated proposals do not add probability mass");
    close_named("duplicate-invariant logP",&values(&repeated.scores),&b,0.0);
    let mut evidence_changed=head.clone();
    set(&mut evidence_changed.tuple_input.weight,Tensor::full(head.tuple_input.weight.val().dims(),4.0,device));
    set(&mut evidence_changed.evidence_output.weight,Tensor::full([2,2],7.0,device));
    let unchanged=biased_step(&evidence_changed,&plan,&cache,&context,1);
    close_named("circuit-only output",&values(&unchanged.score_candidate_pool(&pool).scores),&b,5e-5);
    assert_eq!(pool.materialize().unwrap(),records,"rescoring cannot change proposal identities");
}
/// The reverse loop on the masked state (design §B4 steps 1, 2, 5): each call reads the previous
/// call's soft mask, draws one document agreeing with every revealed field, and reveals more of
/// it; supplied fields stay fixed and exact; a revealed predicted field can be re-masked.
fn shared_state_hidden_revision_and_supplied(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let run=|state:&MaskedState|head.step(&plan,&plan.tensors(device),&cache,&context,&relation_vectors(3,device),&domains,state,&reference,None).unwrap();
    let base=run(&hidden);
    assert!(values(&base.revealed).iter().all(|v|*v==0.0)&&base.soft_mask_strength.is_none());
    let keys=[vec![917]];let ids=[0,1];
    let constraints=[Some(FieldConstraint{values:assignment(0),known:[true;5]}),None];
    let gold=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,device);
    let mut state=hidden.clone().with_supplied(&constraints,&reference,&domains).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,2,device);
    for index in 0..TRIPLET_STEPS {
        let step=run(&state);
        close_named("exact supplied canonical event",&values(&step.raw_event_nll(&gold,&[vec![[0,3,0,1]]])),&[0.0],5e-5);
        assert!(values(&step.revealed)[..5].iter().all(|v|*v==1.0));
        let report=head.propose(&step,&context,&mut pool,&keys,&ids,917,index,index+1==TRIPLET_STEPS).unwrap();
        assert_eq!(report.total_draws,plan.slot_count()*output_draws(index));
        let draw=step.sample_clean_counted(&reference,&[vec![(0,2)]],&keys,&ids,917,23+index).unwrap();
        // The draw agrees with every revealed field; reveal the next field of slot 1 from it.
        let values_one=state.canonical_assignment(1,draw[1].as_ref().unwrap()).unwrap();
        for field in 0..5 {if let Some(value)=state.revealed_indices()[1][field] {assert_eq!(value,values_one[field]);}}
        if index<5 {state.reveal(1,index,values_one[index]).unwrap();}
        assert_eq!(state.canonical_assignment(0,draw[0].as_ref().unwrap()).unwrap()[0],0,"supplied fields stay fixed");
        state=state.clone().with_soft_mask(step.soft_mask());
        assert!(state.remask(0,0).is_err(),"supplied fields are never re-masked");
    }
    let revealed=state.revealed_indices()[1];
    assert!(revealed.iter().all(Option::is_some));
    let mut remasked=state.clone();remasked.remask(1,0).unwrap();
    assert_eq!(remasked.revealed_indices()[1][0],None,"a revealed predicted field can be hidden again");
    for (_,candidate) in pool.materialize().unwrap() {
        if let TripletValue::Fact{subject,object,..}=candidate.value {
            for span in [subject,object] {assert!(span.start<span.end&&"aéx".get(span.start..span.end).is_some());}
        }
    }
}
fn shared_state_exact_legal_support(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let (_,reference,_)=hidden_state(&plan,&context,3,2);
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,2])],3,2,device).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,3,2).unwrap();
    let legal=reference.legal_pairs(0);
    assert!(legal.contains(&PointerEndpoint{token:0,byte_offset:1}));
    assert!(!legal.contains(&PointerEndpoint{token:0,byte_offset:2}),"UTF8 interior is not legal support");
    assert!(MaskedState::revealed(&plan,&domains,&reference,3,2,&[Some(assignment(1)),Some(assignment(0))],&[[true;5];2]).is_err());
    let mut bad_byte=assignment(0);bad_byte.endpoints[0].byte_offset=2;
    assert!(state.clone().with_supplied(&[Some(FieldConstraint{values:bad_byte,known:[false,true,false,false,false]}),None],&reference,&domains).is_err());
    let step=head.step(&plan,&plan.tensors(device),&cache,&context,&relation_vectors(3,device),&domains,&state,&reference,None).unwrap();
    let (relation,tokens)=step.prepared().conditional_log_marginals(false);
    let relation=values(&relation.exp().slice([0..1,0..1,0..3]));
    assert_eq!(relation[1],0.0);assert!(relation[0]>0.0&&relation[2]>0.0);
    assert!(values(&tokens[0].clone().exp()).iter().all(|v|*v>0.0),"positive NONE remains a supported circuit outcome");
    // Relation 0 and the subject end (token 0, byte 1) revealed on both slots: the valid candidate
    // below agrees with them, the invalid one does not.
    let revealed=FieldAssignment{relation:0,endpoints:[PointerEndpoint{token:0,byte_offset:0},PointerEndpoint{token:0,byte_offset:1},
        PointerEndpoint{token:1,byte_offset:0},PointerEndpoint{token:1,byte_offset:1}]};
    let state=MaskedState::revealed(&plan,&domains,&reference,3,2,&[Some(revealed.clone()),Some(revealed)],&[[true,false,true,false,false];2]).unwrap();
    let step=head.step(&plan,&plan.tensors(device),&cache,&context,&relation_vectors(3,device),&domains,&state,&reference,None).unwrap();
    assert_eq!(values(&step.prepared().conditional_log_marginals(false).0.exp())[1],0.0);
    let spans=vec![vec![vec![[0,0,0,1],[1,1,0,1]]]];
    let supplied=head.step(&plan,&plan.tensors(device),&cache,&context,&relation_vectors(3,device),&domains,&state,&reference,Some(&spans)).unwrap();
    let invalid=TripletCandidate{value:TripletValue::Fact{subject:RawSpan{start:0,end:3},relation:0,object:RawSpan{start:3,end:4}},
        tokens:[0,0,1,1],byte_offsets:[0,3,0,1],probability:None};
    assert_eq!(values(&supplied.candidate_log_probs(&[(0,invalid)]))[0],f32::NEG_INFINITY);
    let mut valid=invalid;valid.value=TripletValue::Fact{subject:RawSpan{start:0,end:1},relation:0,object:RawSpan{start:3,end:4}};
    valid.byte_offsets=[0,1,0,1];
    assert!(values(&supplied.candidate_log_probs(&[(0,valid)]))[0].is_finite());
}
fn circuit_likelihood_gradients(device:&Device) {
    let device=device.clone().autodiff();
    let (head,_layout,plan,cache,context,features)=fixture(&device);
    let (domains,reference,_)=hidden_state(&plan,&context,3,2);
    // Slot 1 stays hidden: a revealed positive field excludes EMPTY, and the ⊥ embedding enters a
    // hidden field's input only through the soft mask's P_m(EMPTY).
    let state=MaskedState::revealed(&plan,&domains,&reference,3,2,
        &[Some(assignment(1)),Some(assignment(0))],&[[false,true,false,false,false],[false;5]]).unwrap();
    let definitions=relation_vectors(3,&device);
    // Two-pass soft mask (design §B3): a detached first pass at the same state.
    let first=head.step(&plan,&plan.tensors(&device),&cache,&context,&definitions,&domains,&state,&reference,None).unwrap();
    let state=state.with_soft_mask(first.soft_mask());
    // A strong soft mask (ω_s ≈ 0.88, ω_a = 2, ω_b = −0.5) so every λ scalar and the ⊥ embedding
    // (read through P_m(EMPTY)) carry gradients well above f32 noise; κ ≠ 0 for the soft evidence.
    let mut head=head;set(&mut head.soft_evidence,float(vec![0.3,0.2],[2],&device));
    for (index,value) in [(0,2.0f32),(1,(2.0f32.exp()-1.0).ln()),(2,(0.5f32.exp()-1.0).ln())] {
        set(&mut head.soft_mask_relation[index],float(vec![value],[1],&device));
        set(&mut head.soft_mask_endpoint[index],float(vec![value],[1],&device));
    }
    let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&definitions,&domains,&state,&reference,None).unwrap();
    assert!(values(step.soft_mask_strength.as_ref().unwrap()).iter().all(|v|v.is_finite()&&*v>=0.0));
    let gold=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
    let loss=step.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean();
    assert!(values(&loss).iter().all(|v|v.is_finite()));
    let gradients=loss.backward();
    for (name,gradient) in [
        ("inactive endpoint embedding",head.inactive_endpoint.val().grad(&gradients).map(|g|values(&g))),
        ("runtime relations",definitions.grad(&gradients).map(|g|values(&g))),
        ("circuit relation projection",head.joint_circuit.relation_projection.weight.val().grad(&gradients).map(|g|values(&g))),
        ("soft-mask relation scale",head.soft_mask_relation[0].val().grad(&gradients).map(|g|values(&g))),
        ("soft-mask endpoint steepness",head.soft_mask_endpoint[1].val().grad(&gradients).map(|g|values(&g))),
        ("soft evidence",head.soft_evidence.val().grad(&gradients).map(|g|values(&g))),
        ("source",features.grad(&gradients).map(|g|values(&g))),
    ] {
        let data=gradient.unwrap_or_else(||panic!("missing {name} gradient"));
        assert!(data.iter().all(|v|v.is_finite()),"{name}");
        assert!(data.iter().any(|v|v.abs()>1e-12),"{name} must affect circuit likelihood");
    }
}
/// Design §B2 item 3: the soft evidence is the exact product of per-field unaries m_f^{κλ_f}; the
/// endpoints' ⊥ factors sit on the relation's EMPTY entry; zero mass is neutral; λ = 0 gives none.
#[test]
fn soft_evidence_is_the_product_of_field_unaries_cube_cpu() {
    let device=Device::cpu();
    let token=||float(vec![0.4,0.3,0.0],[1,1,3],&device);
    let mask=SoftMask {relation:float(vec![0.5,0.2,0.3],[1,1,3],&device),token:std::array::from_fn(|_|token()),
        byte:Tensor::zeros([1,1,4,1],&device),entropy:Tensor::zeros([1,1,5],&device),present:Arc::new(vec![true])};
    let (kappa,lambda)=([0.8f64,-0.6],[0.5f64,0.25,0.25,0.25,0.25]);
    let unary=soft_evidence_unary(&mask,float(lambda.map(|v|v as f32).to_vec(),[1,1,5],&device),
        float(kappa.map(|v|v as f32).to_vec(),[2],&device),2);
    let (relation,tokens)=(values(&unary[0]),values(&unary[1]));
    let ln=|p:f64|p.ln();
    // Positive slot (relation 0, tokens 0, 1, 0, 1) against EMPTY, from the per-field product.
    let positive=kappa[0]*lambda[0]*ln(0.5)+kappa[1]*0.25*2.0*(ln(0.4)+ln(0.3));
    let empty=kappa[0]*lambda[0]*ln(0.3)+kappa[1]*0.25*4.0*ln(0.3);
    let circuit=f64::from(relation[0])+f64::from(tokens[0]+tokens[1]+tokens[0]+tokens[1])-f64::from(relation[2]);
    assert!((circuit-(positive-empty)).abs()<1e-5,"{circuit} != {}",positive-empty);
    assert_eq!(tokens[2],0.0,"a value without mass under m gets the neutral factor");
    let closed=soft_evidence_unary(&mask,Tensor::zeros([1,1,5],&device),float(vec![0.8,-0.6],[2],&device),2);
    assert!(closed.iter().all(|term|values(term).iter().all(|v|*v==0.0)),"λ = 0 carries no soft evidence");
}
/// T7 (design §D5): λ is S1 Eq.(3) of the soft mask's entropy, zero on revealed fields and on
/// owners without a soft mask, at the initial scalars of each family; the soft mask covers the
/// full legal support (relation incl. EMPTY, endpoint ⊥ = EMPTY); training's first pass and
/// extraction's previous call are the same function (T4, bitwise); a held field keeps the
/// previous mask's row (design §B4 step 5).
fn soft_mask_input(device:&Device) {
    let (mut head,_layout,plan,cache,context,_)=fixture(device);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let definitions=relation_vectors(3,device);
    let run=|head:&TripletDenoiser,state:&MaskedState|head.step(&plan,&plan.tensors(device),&cache,&context,
        &definitions,&domains,state,&reference,None).unwrap();
    let base=run(&head,&hidden);let mask=base.soft_mask();
    let again=run(&head,&hidden).soft_mask();
    for (a,b) in [(&mask.relation,&again.relation),(&mask.entropy,&again.entropy)] {close_named("same soft-mask function",&values(a),&values(b),0.0);}
    let relation=values(&mask.relation);let empty=[relation[2],relation[5]];
    for owner in 0..2 {
        close(&[relation[owner*3..owner*3+3].iter().sum()],&[1.0],1e-5);
        for field in 0..4 {let width=mask.token[field].dims()[2];
            close(&[values(&mask.token[field])[owner*width..(owner+1)*width].iter().sum::<f32>()+empty[owner]],&[1.0],1e-5);}
    }
    let entropy=values(&mask.entropy);
    let expected=|families:[[f64;3];2]|entropy.iter().enumerate().map(|(index,&h)|{
        let [scale,steepness,centre]=families[usize::from(index%5>0)];
        (scale/(1.0+(-steepness*(-(h as f64)-centre)).exp())) as f32}).collect::<Vec<_>>();
    let soft=hidden.clone().with_soft_mask(mask.clone());
    let read=run(&head,&soft);
    close_named("λ is S1 Eq.(3) at the initialization",&values(read.soft_mask_strength.as_ref().unwrap()),&expected(SOFT_MASK_INITIAL),1e-5);
    for (index,value) in [(0,20.0),(1,(2.0f32.exp()-1.0).ln()),(2,(0.5f32.exp()-1.0).ln())] {
        set(&mut head.soft_mask_relation[index],float(vec![value],[1],device));
        set(&mut head.soft_mask_endpoint[index],float(vec![value],[1],device));
    }
    let strong=run(&head,&soft);
    close_named("λ is S1 Eq.(3)",&values(strong.soft_mask_strength.as_ref().unwrap()),&expected([[1.0/(1.0+(-20.0f64).exp()),2.0,-0.5];2]),1e-5);
    assert!(values(&strong.hidden).iter().zip(values(&run(&head,&hidden).hidden)).any(|(a,b)|(a-b).abs()>1e-6),"the soft mask is read");
    let mut revealed=soft.clone();revealed.reveal(0,0,1).unwrap();
    let lambda=values(run(&head,&revealed).soft_mask_strength.as_ref().unwrap());
    assert_eq!(lambda[0],0.0,"a revealed field reads its value embedding");
    let absent=hidden.clone().with_soft_mask(mask.kept(&[false,true]));
    let lambda=values(run(&head,&absent).soft_mask_strength.as_ref().unwrap());
    assert!(lambda[..5].iter().all(|v|*v==0.0)&&lambda[5..].iter().all(|v|*v>0.0),"no soft mask is pure E_MASK");
    let carried=mask.carried(&[Some(1),None],1,2);
    close(&values(&carried.relation)[..3],&relation[3..6],0.0);assert!(values(&carried.relation)[3..].iter().all(|v|*v==0.0));
    assert_eq!(carried.present.as_slice(),&[true,false]);
    let swapped=mask.carried(&[Some(1),Some(0)],1,2);
    let held=swapped.held(&mask,&[[true,false,false,false,false],[false,true,false,false,false]]);
    close_named("held relation row",&values(&held.relation),&[&relation[..3],&relation[..3]].concat(),0.0);
    let token=values(&mask.token[0]);let width=mask.token[0].dims()[2];
    close_named("held endpoint row",&values(&held.token[0]),&[&token[width..],&token[width..]].concat(),0.0);
    close_named("held entropy",&values(&held.entropy)[..7],&[entropy[0],entropy[6],entropy[7],entropy[8],entropy[9],entropy[0],entropy[6]],0.0);
    let none=swapped.held(&mask.kept(&[false,false]),&[[true;5],[true;5]]);
    close_named("no previous row, no hold",&values(&none.relation),&values(&swapped.relation),0.0);
}
#[test]
fn soft_mask_input_cube_cpu() {soft_mask_input(&Device::cpu());}
#[test]
fn circuit_likelihood_gradients_cube_cpu() {circuit_likelihood_gradients(&Device::cpu());}
/// T5 and T8 (count part): proposal scores are exact conditionals, so each hidden field's scores
/// over its full legal support (relation incl. EMPTY; endpoint incl. ⊥ = EMPTY) sum to one under
/// the circuit and count node; a revealed positive slot 1 makes slot 0's EMPTY impossible
/// (C > 1), a revealed EMPTY slot 0 makes slot 1 EMPTY with probability one; a revealed field's
/// leave-one-out score is a finite log probability.
fn conditional_scores(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let definitions=relation_vectors(3,device);let ids=[0usize,1];
    let kappa=vec![vec![vec![vec![0.2f64.ln(),0.5f64.ln(),0.3f64.ln()];DOCUMENT_STATES]]];
    let run=|state:&MaskedState|head.step(&plan,&plan.tensors(device),&cache,&context,&definitions,&domains,state,&reference,None).unwrap();
    let first=run(&hidden);
    let mut state=hidden.clone().with_soft_mask(first.soft_mask());
    let value=state.canonical_assignment(1,&assignment(0)).unwrap();
    state.reveal(1,1,value[1]).unwrap();
    let step=run(&state);
    let scores=|step:&TripletStep,state:&MaskedState,owner:usize,field:usize,values:std::ops::Range<usize>|values.map(|value|{
        let mut proposals=vec![[None;5];2];proposals[owner][field]=Some(value);
        step.conditional_scores(&reference,&ids,&kappa).unwrap().proposals(state,&proposals).unwrap()[owner][field].unwrap()
    }).collect::<Vec<_>>();
    let total=|scores:&[f64]|scores.iter().map(|score|score.exp()).sum::<f64>();
    let relation=scores(&step,&state,0,0,0..3);
    assert_eq!(relation[2],f64::NEG_INFINITY,"C > 1 makes slot 0 positive");
    assert!((total(&relation)-1.0).abs()<1e-4,"slot 0 relation conditional sums to one: {relation:?}");
    let support=reference.endpoint_support_size(0);
    let endpoint=scores(&step,&state,0,3,0..support);
    assert_eq!(endpoint[support-1],f64::NEG_INFINITY);
    assert!((total(&endpoint)-1.0).abs()<1e-4,"slot 0 object start conditional sums to one: {endpoint:?}");
    let own=scores(&step,&state,1,0,0..3);
    assert_eq!(own[2],f64::NEG_INFINITY);assert!((total(&own)-1.0).abs()<1e-4,"{own:?}");
    let loo=step.conditional_scores(&reference,&ids,&kappa).unwrap().leave_one_out(&state).unwrap();
    assert!(loo[1][1].is_some_and(|score|score.is_finite()&&score<=1e-6));
    assert!(loo.iter().enumerate().all(|(owner,fields)|fields.iter().enumerate().all(|(field,score)|score.is_some()==(owner==1&&field==1))));
    let mut empty=hidden.with_soft_mask(first.soft_mask());
    empty.reveal(0,2,reference.inactive_index(0)).unwrap();
    let step=run(&empty);
    let after=scores(&step,&empty,1,0,0..3);
    assert!(after[2].abs()<1e-6&&after[..2].iter().all(|score|*score==f64::NEG_INFINITY),"C ≤ 0 makes slot 1 EMPTY: {after:?}");
    let unknown=scores(&step,&empty,0,0,0..3);
    assert!(unknown[2].abs()<1e-6&&unknown[..2].iter().all(|score|*score==f64::NEG_INFINITY),"a revealed ⊥ endpoint is EMPTY: {unknown:?}");
}
#[test]
fn conditional_scores_cube_cpu() {conditional_scores(&Device::cpu());}
/// The previous form of the conditional scores: every query rebuilt the circuit without hard
/// evidence and contracted its own partial events (`evidence_masses` before the per-call object).
fn per_query_masses(step:&TripletStep,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],
    kappa:&[Vec<Vec<Vec<f64>>>],changes:&[Change])->(std::collections::BTreeMap<(usize,usize),f64>,Vec<f64>) {
    use crate::count_node::{CountEvent,CountInputs,limit_evidence};
    let owners=state.owners();let no_relation=state.no_relation;
    let base=step.without_hard_evidence(reference).unwrap();
    let documents=base.count_slots(reference,logical_ids).unwrap();
    let condition=|owner:usize,change:Option<&Change>|state.owner_conditioning(owner,
        change.filter(|change|change.0==owner).map(|&(_,field,value)|(field,value)));
    let possible=|&(owner,field,value):&Change|state.possible(owner,Some((field,value)));
    let positive=|values:&[Option<usize>;5]|values[0]!=Some(no_relation)&&values.iter().any(Option::is_some);
    let mut groups=std::collections::BTreeMap::<(usize,[Option<usize>;5]),usize>::new();
    for owner in (0..owners).filter(|&owner|reference.owner_document(owner).is_some()) {
        for change in std::iter::once(None).chain(changes.iter().filter(|change|change.0==owner&&possible(change)).map(Some)) {
            let values=condition(owner,change);
            if positive(&values) {let next=groups.len();groups.entry((owner,values)).or_insert(next);}
        }
    }
    let roots=base.prepared().root_states();
    let factors=if groups.is_empty() {Vec::new()} else {
        let mut events=vec![(0,[None;5]);groups.len()];
        for (&(owner,values),&group) in &groups {events[group]=(owner,values);}
        let (gold,bytes)=base.canonical_events(&events,reference).unwrap();
        values(&base.count_canonical_event_factors(&gold,&bytes,crate::joint_circuit::EVENT_TILE_ROWS))
    };
    let mass=|row:usize,document:usize,change:Option<&Change>|->f64 {
        let slots=&documents[row][document];let kappa=&kappa[row][document];
        let capacity=kappa[0].len()-1;
        let (mut positive_mass,mut empty_mass)=(slots.positive.clone(),slots.empty.clone());
        let (mut lower,mut upper)=(0,None::<usize>);
        for owner in (0..owners).filter(|&owner|reference.owner_document(owner)==Some((row,document))) {
            let values=condition(owner,change);let slot=logical_ids[owner];
            if values[0]==Some(no_relation) {
                upper=Some(upper.map_or(slot,|upper|upper.min(slot)));
                if slot<positive_mass.len() {positive_mass[slot].fill(f64::NEG_INFINITY);}
            } else if positive(&values) {
                lower=lower.max(slot+1);
                while positive_mass.len()<=slot {positive_mass.push(vec![slots.unmaterialised;roots]);empty_mass.push(vec![0.0;roots]);}
                let group=groups[&(owner,values)];
                positive_mass[slot]=factors[group*roots..(group+1)*roots].iter().map(|&value|f64::from(value)).collect();
                empty_mass[slot].fill(f64::NEG_INFINITY);
            }
        }
        CountInputs {root:slots.root.clone(),kappa:kappa.clone(),count_evidence:limit_evidence(capacity,lower,upper),
            positive:positive_mass,empty:empty_mass,unmaterialised:slots.unmaterialised}.posterior(&CountEvent::unconstrained(capacity)).log_mass
    };
    let mut all=std::collections::BTreeMap::new();
    for (row,list) in documents.iter().enumerate() {for document in 0..list.len() {all.insert((row,document),mass(row,document,None));}}
    let changed=changes.iter().map(|change|{let (row,document)=reference.owner_document(change.0).unwrap();
        if possible(change) {mass(row,document,Some(change))} else {f64::NEG_INFINITY}}).collect();
    (all,changed)
}
/// One per-call `ConditionalScores` (one circuit without hard evidence, revealed and proposed
/// fields in one contraction, factors kept for the next state's δ) gives exactly the scores of the
/// per-query form: leave-one-out, proposals over each hidden field's support, and δ's
/// leave-one-out after a reveal.
fn shared_conditional_scores(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let definitions=relation_vectors(3,device);let ids=[0usize,1];
    let kappa=vec![vec![vec![vec![0.2f64.ln(),0.5f64.ln(),0.3f64.ln()];DOCUMENT_STATES]]];
    let run=|state:&MaskedState|head.step(&plan,&plan.tensors(device),&cache,&context,&definitions,&domains,state,&reference,None).unwrap();
    let first=run(&hidden);
    let mut state=hidden.clone().with_soft_mask(first.soft_mask());
    let value=state.canonical_assignment(1,&assignment(0)).unwrap();
    state.reveal(1,1,value[1]).unwrap();state.reveal(1,0,value[0]).unwrap();
    let step=run(&state);
    let support=reference.endpoint_support_size(0);
    let mut changes=vec![(1,1,None),(1,0,None)];
    for (owner,field,values) in [(0,0,3),(0,3,support),(1,2,reference.endpoint_support_size(1)),(1,4,reference.endpoint_support_size(1))] {
        changes.extend((0..values).map(|value|(owner,field,Some(value))));
    }
    let mut shared=step.conditional_scores(&reference,&ids,&kappa).unwrap();
    let scores=shared.scores(&state,&changes).unwrap();
    let revealed=changes.iter().filter(|change|change.2.is_none()).copied().collect::<Vec<_>>();
    let proposed=changes.iter().filter(|change|change.2.is_some()).copied().collect::<Vec<_>>();
    let (all,kept)=per_query_masses(&step,&state,&reference,&ids,&kappa,&revealed);
    let (_,offered)=per_query_masses(&step,&state,&reference,&ids,&kappa,&proposed);
    let expected=kept.iter().map(|mass|all[&(0,0)]-mass).chain(offered.iter().map(|mass|mass-all[&(0,0)])).collect::<Vec<_>>();
    assert_eq!(scores,expected,"one contraction for revealed and proposed fields");
    assert!(scores.iter().any(|score|score.is_finite())&&scores.contains(&f64::NEG_INFINITY));
    let mut next=state.clone();next.reveal(0,3,0).unwrap();
    let newly=[(0,3,None)];
    let (all,joint)=per_query_masses(&step,&next,&reference,&ids,&kappa,&next.revealed_indices().iter().enumerate()
        .flat_map(|(owner,fields)|(0..5).filter(move |&field|fields[field].is_some()).map(move |field|(owner,field,None))).collect::<Vec<_>>());
    let position=next.revealed_indices().iter().enumerate().flat_map(|(owner,fields)|(0..5).filter(move |&field|fields[field].is_some())
        .map(move |field|(owner,field))).position(|change|change==(0,3)).unwrap();
    assert_eq!(shared.scores(&next,&newly).unwrap(),vec![all[&(0,0)]-joint[position]],"δ of the newly revealed field");
}
#[test]
fn shared_conditional_scores_match_the_per_query_form_cube_cpu() {shared_conditional_scores(&Device::cpu());}
fn graph_messages_respect_documents(device:&Device) {
    let mut head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(device);
    for projection in [&mut head.subject_field,&mut head.object_field,&mut head.evidence_start_field,
        &mut head.evidence_end_field,&mut head.source_query_position,
        &mut head.graph.update_out,&mut head.sparse_global_attention_1.output,&mut head.sparse_global_attention_2.output] {
        let shape=projection.weight.val().dims();set(&mut projection.weight,Tensor::zeros(shape,device));
        if let Some(bias)=&mut projection.bias {let shape=bias.val().dims();set(bias,Tensor::zeros(shape,device));}
    }
    for projection in [&mut head.relation_field,&mut head.graph.value,&mut head.graph.output] {
        set(&mut projection.weight,Tensor::eye(4,device));
        if let Some(bias)=&mut projection.bias {let shape=bias.val().dims();set(bias,Tensor::zeros(shape,device));}
    }
    set(&mut head.relation_head.weight,Tensor::eye(4,device)*4.0);
    set(&mut head.relation_mask,float(vec![1.0,0.0,0.0,0.0],[4],device));
    set(&mut head.source_query,float(vec![0.0,0.0,0.0,1.0],[4],device));
    set(&mut head.step_bias,Tensor::zeros([4],device));
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],4),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2,1]]).unwrap().with_slot_padding(5);
    let source=float((0..16).map(|i|(i as f32*0.3).sin()).collect(),[1,4,4],device);
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,&layout);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let changed=hidden.clone().with_supplied(&[
        Some(FieldConstraint{values:assignment(1),known:[true,false,false,false,false]}),
        None,None,None,None],&reference,&domains).unwrap();
    assert_eq!(values(&changed.revealed_mask().float())[..5],[1.0,0.0,0.0,0.0,0.0]);
    assert!(values(&changed.revealed_mask().float())[5..].iter().all(|v|*v==0.0),"other slots stay hidden");
    let slots=plan.tensors(device);let document_slots=reference.slots(&slots);
    assert_eq!(document_slots.graph_offsets.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,2,4,5,6,7]);
    assert_eq!(document_slots.graph_edges.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,1,0,1,2,3,4]);
    let definitions=float(vec![1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0],[3,4],device);
    let run=|head:&TripletDenoiser,state:&MaskedState|head.step(&plan,&slots,&cache,&context,&definitions,&domains,state,&reference,None).unwrap();
    let baseline=run(&head,&hidden);let perturbed=run(&head,&changed);
    let a=values(&baseline.hidden);let b=values(&perturbed.hidden);
    assert!(a[4..8].iter().zip(&b[4..8]).any(|(a,b)|(a-b).abs()>1e-6),"shared step reads another slot's current state");
    close_named("shared step keeps document boundaries",&a[8..],&b[8..],5e-6);
    let target=JointGoldEvents::from_host(vec![1],vec![0,0,0,0,0],vec![0],vec![true,false,false,false,false],1,device);
    let before=values(&baseline.raw_event_nll(&target,&[vec![]]))[0];
    let after=values(&perturbed.raw_event_nll(&target,&[vec![]]))[0];
    assert!(before.is_finite()&&after.is_finite()&&(after-before).abs()>1e-6,
        "the same hidden target's circuit conditional changes through shared-step messages");
    let repeat=run(&head,&changed);
    close_named("cross-slot numerical repeatability",&values(&repeat.hidden),&b,5e-6);
    let permuted=plan.permute_slots(&[vec![0,2,1]]).unwrap();
    let permuted_context=SourcePointerContext::new(&permuted,cache.source_h_final.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let (permuted_domains,permuted_reference,_)=hidden_state(&permuted,&permuted_context,3,2);
    let permuted_state=MaskedState::hidden(&permuted,&permuted_domains,&permuted_reference,3,2).unwrap().with_supplied(&[
        Some(FieldConstraint{values:assignment(1),known:[true,false,false,false,false]}),None,None,None,None],
        &permuted_reference,&permuted_domains).unwrap();
    let reordered=head.step(&permuted,&permuted.tensors(device),&cache,&permuted_context,&definitions,
        &permuted_domains,&permuted_state,&permuted_reference,None).unwrap();
    close_named("interleaved document slots preserve output",&values(&reordered.hidden.select(1,int(vec![0,2,1,3,4],[5],device))),&b,5e-5);
    let response=a[4..8].iter().zip(&b[4..8]).map(|(a,b)|(a-b).abs()).fold(0.0_f32,f32::max);
    eprintln!("default_graph_response hidden_max_abs={response} target_nll_before={before} target_nll_after={after}");
    if device.is_autodiff() {
        let gradients=perturbed.raw_event_nll(&target,&[vec![]]).sum().backward();
        for (name,parameter) in [("query",&head.graph.query.weight),("key",&head.graph.key.weight)] {
            let gradient=values(&parameter.val().grad(&gradients).expect("graph attention parameter gradient"));
            assert!(gradient.iter().all(|v|v.is_finite()),"{name} gradient");
            assert!(gradient.iter().any(|v|v.abs()>1e-12),"default graph {name} must learn");
            eprintln!("default_graph_{name}_gradient max_abs={}",gradient.iter().map(|x|x.abs()).fold(0.0_f32,f32::max));
        }
    }
    set(&mut head.graph_interaction,Tensor::zeros([1],device));
    let self_only=run(&head,&hidden);let changed_self=run(&head,&changed);
    close_named("zero interaction removes other-slot hidden change",&values(&self_only.hidden)[4..],&values(&changed_self.hidden)[4..],5e-6);
}

fn soft_byte_evidence_gradients(device:&Device) {
    let device=device.clone().autodiff();
    // Keep C=3 and odd/padded strides, with canonical aliases shared by
    // multiple token/byte addresses instead of an independent byte marginal.
    let cases=[
        ("source row stride","ab",vec![(0,2)],1,1),
        ("odd token and byte strides","abc",vec![(0,2),(1,3)],2,4),
    ];
    for (case,text,covers,owners,padded) in cases {
        let layout=DocumentLayout::one_document_per_row(&[covers.len()],padded);
        let plan=SlotPlan::queries(&layout,&[vec![owners]]).unwrap();
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,padded,2],&device),
            &[crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&covers}],
            Tensor::zeros([2],&device),3).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let sampling=GpuSamplingSource::new(&context,None).unwrap();
        let (fields,classes,width,support)=(4,3,context.none+1,reference.maximum_support());
        let q_data=(0..fields*owners*classes).map(|i|(i as f32%7.0-3.0)*0.2).collect::<Vec<_>>();
        let source_data=(0..width*classes).map(|i|(i as f32%11.0-5.0)*0.15).collect::<Vec<_>>();
        let weight_data=(0..owners*fields*support).map(|i|(i as f32%13.0-6.0)*0.23).collect::<Vec<_>>();
        let q=float(q_data.clone(),[fields,owners,classes],&device).require_grad();
        let source=float(source_data.clone(),[1,width,classes],&device).require_grad();
        let weights=float(weight_data.clone(),[owners,fields,support],&device).require_grad();
        let evidence=sampling.canonical_byte_evidence(weights.clone());
        let outside=context.byte_outside.clone();let missing=context.outside.clone().reshape([owners,width]);
        let result=gpu_byte_evidence::integrate(q.clone(),source.clone(),weights.clone().permute([1,0,2]),
            evidence.source_aliases,evidence.owner_ranges,outside.clone().float(),missing.clone().float());
        let actual=values(&result);let gradient=result.sum().backward();
        let actual_gradients=[values(&q.grad(&gradient).unwrap()),values(&source.grad(&gradient).unwrap()),values(&weights.grad(&gradient).unwrap())];
        let q2=float(q_data,[fields,owners,classes],&device).require_grad();
        let source2=float(source_data,[1,width,classes],&device).require_grad();
        let weights2=float(weight_data,[owners,fields,support],&device).require_grad();
        let mut indices=Vec::new();
        for field in 0..fields {for owner in 0..owners {for token in 0..width {for byte_offset in 0..classes {
            let canonical=reference.canonical_index(owner,PointerEndpoint{token,byte_offset}).unwrap_or(0);
            indices.push(((owner*fields+field)*support+canonical) as i32);
        }}}}
        let count=indices.len();
        let pair_weights=weights2.clone().reshape([owners*fields*support]).select(0,int(indices,[count],&device))
            .reshape([fields,owners,width,classes]);
        let missing4=missing.clone().reshape([1,owners,width,1]);
        let logits=(q2.clone().unsqueeze_dim::<4>(2)+source2.clone().unsqueeze_dim::<4>(0))
            .mask_fill(outside.unsqueeze_dim::<4>(0),f32::NEG_INFINITY).mask_fill(missing4,0.0);
        let reference=stable_logsumexp(log_softmax(logits,3)+pair_weights,3)
            .reshape([fields,owners,width]).mask_fill(missing.reshape([1,owners,width]),0.0);
        close_named(case,&actual,&values(&reference),3e-6);let gradient=reference.sum().backward();
        let expected=[values(&q2.grad(&gradient).unwrap()),values(&source2.grad(&gradient).unwrap()),values(&weights2.grad(&gradient).unwrap())];
        for ((name,actual),expected) in ["query","source","canonical weights"].into_iter().zip(actual_gradients.iter()).zip(expected.iter()) {
            close_named(&format!("{case}/{name} gradients"),actual,expected,5e-6);
            assert!(actual.iter().all(|value|value.is_finite()),"{case}/{name}");
        }
    }
}

fn runtime_relation_inventory(device:&Device) {
    let (head,_layout,plan,cache,context,_)=fixture(device);
    let slots=plan.tensors(device);let reference=FieldReference::new(&plan,&context).unwrap();
    for count in [3,5] {
        let definitions=relation_vectors(count,device);
        let permutation=int((0..count).rev().map(|i|i as i32).collect(),[count],device);
        let permuted=definitions.clone().select(0,permutation.clone());
        let domains=RelationDomains::all(&plan,count,count-1,device);
        let permuted_domains=RelationDomains::all(&plan,count,0,device);
        // Uniform states and finite endpoint channels with corresponding
        // supplied relations transform with the inventory. Independent clean
        // categorical CDF ordering is not a pathwise permutation coupling.
        for supplied in std::iter::once(None).chain((0..count).map(Some)) {
            let mut state=MaskedState::hidden(&plan,&domains,&reference,count,count-1).unwrap();
            let mut other=MaskedState::hidden(&plan,&permuted_domains,&reference,count,0).unwrap();
            if let Some(label)=supplied {
                let clean=[Some(assignment(label)),Some(assignment(count-1))];
                let mapped=[Some(assignment(count-1-label)),Some(assignment(0))];
                let reveal=[[false,true,false,false,true],[false;5]];
                let reveal=if label==count-1 {[[false;5];2]} else {reveal};
                state=MaskedState::revealed(&plan,&domains,&reference,count,count-1,&clean,&reveal).unwrap()
                    .with_supplied(&[
                        Some(FieldConstraint{values:assignment(label),known:[true,false,false,false,false]}),
                        Some(FieldConstraint{values:assignment(count-1),known:[true,false,false,false,false]})],&reference,&domains).unwrap();
                other=MaskedState::revealed(&plan,&permuted_domains,&reference,count,0,&mapped,&reveal).unwrap()
                    .with_supplied(&[
                        Some(FieldConstraint{values:assignment(count-1-label),known:[true,false,false,false,false]}),
                        Some(FieldConstraint{values:assignment(0),known:[true,false,false,false,false]})],&reference,&permuted_domains).unwrap();
            }
            let a=head.step(&plan,&slots,&cache,&context,&definitions,&domains,&state,&reference,None).unwrap();
            let b=head.step(&plan,&slots,&cache,&context,&permuted,&permuted_domains,&other,&reference,None).unwrap();
            close_named("runtime relation compatibility permutation",&values(&a.relation_logits.clone().select(2,permutation.clone())),&values(&b.relation_logits),3e-5);
            close_named("runtime relation circuit permutation",&values(&a.prepared().conditional_log_marginals(false).0.select(2,permutation.clone())),
                &values(&b.prepared().conditional_log_marginals(false).0),5e-5);
            close_named("runtime relation state input permutation",&values(&a.hidden),&values(&b.hidden),5e-5);
            close_named("runtime relation revealed permutation",&values(&a.revealed),&values(&b.revealed),5e-5);
        }
    }
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_hidden_step_matches_masked_self_graph_reference() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    let (mut head,_layout,plan,cache,context,_)=fixture(&device);
    set(&mut head.graph_interaction,Tensor::zeros([1],&device));
    let (domains,reference,state)=hidden_state(&plan,&context,3,2);
    let slots=plan.tensors(&device);let definitions=relation_vectors(3,&device);
    let shared=head.step(&plan,&slots,&cache,&context,&definitions,&domains,&state,&reference,None).unwrap();
    let h=head.hidden;let masks=head.pointer_head.masks.val();
    let identity=head.source_query_position.forward(reference.positions())+head.source_query.val().reshape([1,1,h]);
    let relation=project(&head.relation_field,head.relation_mask.val().reshape([1,1,h]),head.mixed);
    let subject_mask=(masks.clone().slice([0..1])+masks.clone().slice([1..2]))*0.5;
    let object_mask=(masks.clone().slice([2..3])+masks.slice([3..4]))*0.5;
    let subject=project(&head.subject_field,subject_mask.reshape([1,1,h]),head.mixed);
    let object=project(&head.object_field,object_mask.reshape([1,1,h]),head.mixed);
    let evidence=project(&head.evidence_start_field,head.evidence_start_mask.val().reshape([1,1,h]),head.mixed)
        +project(&head.evidence_end_field,head.evidence_end_mask.val().reshape([1,1,h]),head.mixed);
    let query=head.query_norm.forward(identity+relation+subject+object+evidence+head.step_bias.val().reshape([1,1,h]))
        .mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2),0.0);
    let mut masked=head.from_query(&plan,&slots,&cache,&context,&definitions,&domains,query,2,None,None,None).unwrap();
    masked.replace_circuit(masked.circuit.clone());
    let shared_hidden=values(&shared.hidden);let masked_hidden=values(&masked.hidden);
    let shared_relation=shared.prepared().conditional_log_marginals(false).0.exp();
    let masked_relation=masked.prepared().conditional_log_marginals(false).0.exp();
    let shared_marginals=values(&shared_relation);let masked_marginals=values(&masked_relation);
    let mut pool=GpuCandidatePool::new(&plan,2,&device);pool.append(pair_proposals(pool.owners(),&device));
    let records=pool.materialize().unwrap();
    let shared_logp=shared.candidate_log_probs(&records);let masked_logp=masked.candidate_log_probs(&records);
    let actual_logp=values(&shared_logp);let expected_logp=values(&masked_logp);
    let max_difference=|a:&[f32],b:&[f32]|a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
    eprintln!("masked_self_graph_reference max_abs_hidden={:.9e} max_abs_marginal_probability={:.9e} max_abs_event_logp={:.9e}",
        max_difference(&shared_hidden,&masked_hidden),max_difference(&shared_marginals,&masked_marginals),
        max_difference(&actual_logp,&expected_logp));
    close_named("masked self-graph hidden",&shared_hidden,&masked_hidden,5e-6);
    close_named("masked self-graph relation logits",&values(&shared.relation_logits),&values(&masked.relation_logits),5e-6);
    close_named("masked self-graph normalized marginals",&shared_marginals,&masked_marginals,5e-6);
    close_named("shared relation normalization",&values(&shared_relation.sum_dim(2)),&[1.0,1.0],5e-6);
    close_named("reference relation normalization",&values(&masked_relation.sum_dim(2)),&[1.0,1.0],5e-6);
    assert!(actual_logp.iter().chain(&expected_logp).all(|p|p.is_finite()));
    close_named("masked self-graph raw event logP",&actual_logp,&expected_logp,5e-6);
    let actual=values(&shared_logp.exp());let expected=values(&masked_logp.exp());
    assert!(actual.iter().chain(&expected).all(|p|p.is_finite()&&*p>0.0&&*p<=1.0));
    close_named("masked self-graph normalized raw event probabilities",&actual,&expected,5e-6);
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_padded_shared_step_preserves_valid_outputs_and_finite_leaf_gradients() {
    use burn::{module::{Module,ModuleVisitor},optim::GradientsParams};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(731);
    struct Collect<'a>{gradients:&'a GradientsParams,values:Vec<Option<Vec<f32>>>}
    impl ModuleVisitor for Collect<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
            let data=self.gradients.get::<D>(param.id).map(|g|values(&g));
            if let Some(data)=&data{assert!(data.iter().all(|x|x.is_finite()),"nonfinite leaf {}",param.id.val());}
            self.values.push(data);
        }
    }
    for gamma in [0.0,0.75] {
        let (mut head,layout,base_plan,_,_,_)=fixture(&device);
        set(&mut head.graph_interaction,Tensor::full([1],gamma,&device));
        let mut baseline:Option<(Vec<f32>,Vec<f32>,Vec<f32>,Vec<Option<Vec<f32>>>)>=None;
        for padded in [false,true] {
            let plan=if padded{base_plan.clone().with_slot_padding(5)}else{base_plan.clone()};
            let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device).require_grad();
            let context=SourcePointerContext::new(&plan,features.clone(),&[
                crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}
            ],head.pointer_head.none.val()).unwrap();
            let cache=head.prepare(features.clone(),features.clone(),&layout);
            let (domains,reference,state)=hidden_state(&plan,&context,3,2);
            let definitions=relation_vectors(3,&device);
            let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&definitions,&domains,&state,&reference,None).unwrap();
            let hidden=values(&step.hidden.clone().slice([0..1,0..2]));
            assert!(values(&step.hidden).iter().all(|x|x.is_finite()));
            let gold=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
            let loss=step.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean();
            let loss_values=values(&loss);assert!(loss_values[0].is_finite());
            let gradients=loss.backward();
            let source=values(&features.grad(&gradients).expect("source leaf gradient"));
            assert!(source.iter().all(|x|x.is_finite()));
            let gradients=GradientsParams::from_grads(gradients,&head);
            let gamma_gradient=values(&gradients.get::<1>(head.graph_interaction.id).expect("gamma leaf gradient"));
            assert!(gamma_gradient.iter().all(|x|x.is_finite()));
            let mut collect=Collect{gradients:&gradients,values:Vec::new()};head.visit(&mut collect);
            eprintln!("padded_shared_step gamma={gamma} padded={padded} loss={} gamma_gradient={gamma_gradient:?} all_present_leaf_gradients_finite=true",loss_values[0]);
            if let Some((expected_hidden,expected_loss,expected_source,expected_gradients))=&baseline {
                close_named("padding leaves valid hidden unchanged",&hidden,expected_hidden,5e-5);
                close_named("padding leaves exact event loss unchanged",&loss_values,expected_loss,5e-5);
                close_named("padding leaves source adjoints unchanged",&source,expected_source,5e-5);
                for (actual,expected) in collect.values.iter().zip(expected_gradients) {
                    match (actual,expected) {
                        (Some(actual),Some(expected))=>close_named("padding leaves parameter adjoints unchanged",actual,expected,5e-5),
                        (None,None)=>{},
                        _=>panic!("padding changed parameter gradient presence"),
                    }
                }
            }else{baseline=Some((hidden,loss_values,source,collect.values));}
        }
    }
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_reused_pointer_support_preserves_source_and_none_gradients(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(8219);
    let (head,layout,plan,_,template,old_features)=fixture(&device);
    let features=(template.h_final.clone().detach()+0.2).require_grad();
    let context=template.with_source_values(features.clone(),head.pointer_head.none.val()).unwrap();
    let fresh=SourcePointerContext::new_padded(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}
    ],head.pointer_head.none.val(),template.byte_classes).unwrap();
    close_named("replacement source and NONE values",&values(&context.values),&values(&fresh.values),0.0);
    assert_eq!(context.outside.to_data(),fresh.outside.to_data());
    assert_eq!(context.byte_outside.to_data(),fresh.byte_outside.to_data());
    let cache=head.prepare(features.clone(),features.clone(),&layout);
    let (domains,reference,state)=hidden_state(&plan,&context,3,2);
    let relations=relation_vectors(3,&device);let slots=plan.tensors(&device);
    let reused=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,None).unwrap();
    let rebuilt=head.step(&plan,&slots,&cache,&fresh,&relations,&domains,&state,&reference,None).unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    let loss=reused.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).sum();
    close_named("shared support preserves circuit likelihood",&values(&loss),
        &values(&rebuilt.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).sum()),5e-5);
    let gradients=loss.backward();
    for (name,gradient) in [
        ("source",features.grad(&gradients).map(|g|values(&g))),
        ("NONE",head.pointer_head.none.val().grad(&gradients).map(|g|values(&g))),
    ]{
        let gradient=gradient.unwrap_or_else(||panic!("missing replacement {name} gradient"));
        assert!(gradient.iter().all(|value|value.is_finite()),"{name}");
        assert!(gradient.iter().any(|value|value.abs()>1e-12),"{name}");
    }
    assert!(old_features.grad(&gradients).is_none(),"metadata reuse must not retain the previous source graph");
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_default_graph_cross_slot_response_and_query_key_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(731);
    graph_messages_respect_documents(&device);
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_runtime_relation_inventory_permutation_and_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    runtime_relation_inventory(&device);
    circuit_likelihood_gradients(&device);
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_sampled_pool_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    final_score_current_logp(&device);
    shared_state_hidden_revision_and_supplied(&device);
    shared_state_exact_legal_support(&device);
    circuit_likelihood_gradients(&device);
    graph_messages_respect_documents(&device);
    soft_byte_evidence_gradients(&device);
}

/// GPU form of T4, T5, T7, T8 and the λ/κ gradients (design §D5).
#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_soft_mask_input_conditional_scores_and_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(731);
    soft_mask_input(&device);
    conditional_scores(&device);
    circuit_likelihood_gradients(&device);
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_soft_byte_evidence_smoke() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    soft_byte_evidence_gradients(&dre_core::gpu_device());
}

#[test]
#[ignore="GPU public evidence/local-text intervention; requires DRE_TEST_GPU=1"]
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
    set(&mut head.evidence_output.weight,Tensor::eye(2,&device));
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[6],6),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=float((0..12).map(|i|(i as f32*0.4).sin()).collect(),[1,6,2],&device).require_grad();
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"abcdef",
            token_offsets:&[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,&layout);
    let (domains,reference,state)=hidden_state(&plan,&context,3,2);
    let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),
        &domains,&state,&reference,None).unwrap();
    let candidate=TripletCandidate{value:TripletValue::Fact{subject:RawSpan{start:1,end:2},relation:0,
        object:RawSpan{start:4,end:5}},tokens:[1,1,4,4],byte_offsets:[0,1,0,1],probability:None};
    let candidates=vec![Some(candidate);2];let records=vec![(0,candidate),(1,candidate)];
    // Intervene only on the attached local source. Existing document values,
    // span features, evidence keys, hidden, relation features and logP stay fixed.
    let changed_source=(cache.source_h_final.clone()+0.8).detach().require_grad();
    let mut changed=cache.clone();changed.source_h_final=changed_source.clone();changed.source_prefix=OnceLock::new();
    let baseline=step.candidate_log_probs(&records);
    let (zero_a,zero_b)=head.evidence_for_candidates(&cache,&context,&step,&candidates,2);
    let (zero_c,zero_d)=head.evidence_for_candidates(&changed,&context,&step,&candidates,2);
    close_named("zero projection preserves public start evidence",&values(&zero_a),&values(&zero_c),0.0);
    close_named("zero projection preserves public end evidence",&values(&zero_b),&values(&zero_d),0.0);
    set(&mut head.pair_context_input.weight,Tensor::zeros([6,wide],&device)
        .slice_assign([2..3,0..1],Tensor::full([1,1],0.5,&device)));
    let (a,b)=head.evidence_for_candidates(&cache,&context,&step,&candidates,2);
    let (c,d)=head.evidence_for_candidates(&changed,&context,&step,&candidates,2);
    close_named("public evidence cannot alter circuit event scores",&values(&baseline),&values(&step.candidate_log_probs(&records)),0.0);
    assert!(values(&a).iter().zip(values(&c)).chain(values(&b).iter().zip(values(&d))).any(|(a,b)|(a-b).abs()>1e-6),
        "actual public evidence caller consumes the local supporting text");
    let gradients=(c.sum()+d.sum()).backward();
    for gradient in [changed_source.grad(&gradients).map(|g|values(&g)),head.pair_context_input.weight.val().grad(&gradients).map(|g|values(&g))]{
        let gradient=gradient.expect("public evidence attached pair/source adjoint");
        assert!(gradient.iter().all(|v|v.is_finite())&&gradient.iter().any(|v|v.abs()>1e-8));
    }
}

fn exact_support() {
    let device = dre_core::gpu_device().autodiff();
    let byte_layout=DocumentLayout::one_document_per_row(&[2],2);
    let byte_plan=SlotPlan::queries(&byte_layout,&[vec![1]]).unwrap();
    let byte_context=SourcePointerContext::new_padded(&byte_plan,Tensor::zeros([1,2,2],&device),
        &[crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,0),(0,2)]}],
        Tensor::zeros([2],&device),3).unwrap();
    let sampling=GpuSamplingSource::new(&byte_context,None).unwrap();
    let query=Tensor::zeros([4,1,3],&device).require_grad();let source=Tensor::zeros([1,3,3],&device).require_grad();
    let mut weight_values=vec![0.0;20];weight_values[..5].copy_from_slice(&[f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,0.0]);
    let weights=float(weight_values,[1,4,5],&device).require_grad();
    let canonical=sampling.canonical_byte_evidence(weights.clone());
    let outside=float(vec![0.0,1.0,1.0,1.0,0.0,0.0,0.0,1.0,1.0],[1,3,3],&device);
    let evidence=gpu_byte_evidence::integrate(query.clone(),source.clone(),weights.clone().permute([1,0,2]),
        canonical.source_aliases.clone(),canonical.owner_ranges.clone(),outside.clone(),Tensor::zeros([1,3],&device));
    close_named("hard canonical byte support",&values(&evidence),
        &[f32::NEG_INFINITY,-std::f32::consts::LN_2,f32::NEG_INFINITY,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],5e-5);
    let gradients=evidence.slice([0..1,0..1,1..2]).sum().backward();
    close_named("legal query VJP",&values(&query.grad(&gradients).unwrap()),&[0.0,-0.5,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],5e-5);
    close_named("legal source VJP",&values(&source.grad(&gradients).unwrap()),&[0.0,0.0,0.0,0.0,-0.5,0.5,0.0,0.0,0.0],5e-5);
    let mut expected_gradient=vec![0.0;20];expected_gradient[2]=1.0;
    close_named("canonical weight VJP",&values(&weights.grad(&gradients).unwrap()),&expected_gradient,5e-5);
    let inner=query.clone().inner().device();
    let malformed=weights.clone().inner().slice_assign([0..1,0..1,2..3],Tensor::full([1,1,1],f32::NAN,&inner));
    let bad=gpu_byte_evidence::integrate(query.clone().inner(),source.clone().inner(),malformed.permute([1,0,2]),
        canonical.source_aliases.clone(),canonical.owner_ranges.clone(),outside.clone().inner(),Tensor::zeros([1,3],&inner));
    assert!(values(&bad)[1].is_nan(),"malformed finite-support output must remain visible");
    let mass=float(vec![0.0,1.0,0.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0,1.0/3.0],[4,1,3],&device).inner();
    let bounds=Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,1],[1,2]),(&inner,burn::tensor::DType::I64));
    let marginal=crate::byte_contraction::contract(query.inner(),source.inner(),mass,weights.inner().permute([1,0,2]),
        canonical.source_aliases,canonical.owner_ranges,outside.inner(),bounds).sum_dim(2).reshape([4,3]);
    close_named("zero token mass contraction",&values(&marginal),
        &[0.0,0.0,1.0,2.0/3.0,1.0/6.0,1.0/6.0,2.0/3.0,1.0/6.0,1.0/6.0,2.0/3.0,1.0/6.0,1.0/6.0],5e-5);
    let (head,layout,plan,cache,context,features)=fixture(&device);let domains=RelationDomains::all(&plan,3,2,&device);let reference=FieldReference::new(&plan,&context).unwrap();
    let assignment=FieldAssignment{relation:0,endpoints:[PointerEndpoint{token:0,byte_offset:0},PointerEndpoint{token:0,byte_offset:3},PointerEndpoint{token:1,byte_offset:0},PointerEndpoint{token:1,byte_offset:1}]};
    let empty=FieldAssignment{relation:2,..assignment.clone()};
    let state=MaskedState::revealed(&plan,&domains,&reference,3,2,&[Some(empty),Some(assignment.clone())],
        &[[true,false,false,false,false],[false;5]]).unwrap();
    let forced=MaskedState::hidden(&plan,&domains,&reference,3,2).unwrap()
        .with_supplied(&[Some(FieldConstraint{values:assignment.clone(),known:[true;5]}),None],&reference,&domains).unwrap();
    assert!(state.clone().with_supplied(&[Some(FieldConstraint{values:assignment.clone(),known:[true;5]}),None],&reference,&domains).is_err(),
        "a supplied positive slot contradicts a revealed EMPTY");
    let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&forced,&reference,None).unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
    close_named("forced exact event probability",&values(&step.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).neg().exp()),&[1.0],5.0e-5);
    let (relations,tokens)=step.prepared().conditional_log_marginals(false);
    close_named("forced relation",&values(&relations.exp().slice([0..1,0..1,0..3])),&[1.0,0.0,0.0],5e-5);
    // Byte marginals are detached decision feedback: read them on the step's read-only copy.
    let sampling=step.read_only_own();
    let bytes=sampling.positive_byte_marginals(&sampling.prepared().conditional_log_marginals(false).1,None);
    let end=values(&bytes.slice([0..1,0..1,1..2,0..4]));
    close_named("canonical boundary sums both byte aliases",&[end[0]+end[3],end[1],end[2]],&[1.0,0.0,0.0],5e-5);
    let token_end=values(&tokens[1].clone().exp().slice([0..1,0..1,0..3]));
    assert!(token_end[0]>0.0&&token_end[1]>0.0&&token_end[2]==0.0,"supplied raw boundary permits every token alias");
    for seed in 0..8 {
        let sampled=step.sample_clean_counted(&reference,&[vec![(0,2)]],&[vec![17]],&[0,1],seed,19).unwrap();
        let sampled=sampled[0].as_ref().unwrap();assert_eq!(sampled.relation,assignment.relation);
        for field in 0..4 {assert_eq!(reference.canonical_index(0,sampled.endpoints[field]),reference.canonical_index(0,assignment.endpoints[field]));}
    }
    let impossible=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    assert_eq!(values(&step.raw_event_nll(&impossible,&[vec![[0,3,0,1]]]))[0],f32::INFINITY);
    let endpoints=MaskedState::hidden(&plan,&domains,&reference,3,2).unwrap()
        .with_supplied(&[Some(FieldConstraint{values:assignment,known:[false,true,true,true,true]}),None],&reference,&domains).unwrap();
    let conditional=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&endpoints,&reference,None).unwrap();
    let relation=values(&conditional.prepared().conditional_log_marginals(false).0.exp().slice([0..1,0..1,0..3]));
    assert_eq!(relation[2],0.0,"a supplied active endpoint excludes canonical EMPTY");
    close(&[relation[0]+relation[1]],&[1.0],5e-5);
    let illegal=RelationDomains::new(&plan,&[(0,0,vec![0,2])],3,2,&device).unwrap();
    assert!(MaskedState::hidden(&plan,&illegal,&reference,3,2).unwrap().with_supplied(&[Some(FieldConstraint{values:FieldAssignment{relation:1,endpoints:[PointerEndpoint{token:0,byte_offset:0};4]},known:[true,false,false,false,false]}),None],&reference,&illegal).is_err());
    let wrong_token=JointGoldEvents::from_host(vec![0],vec![0,0,1,1,1],vec![0],vec![true;5],1,&device);
    assert_eq!(values(&step.raw_event_nll(&wrong_token,&[vec![[0,1,0,1]]]))[0],f32::INFINITY,"disjoint weighted byte support is an impossible event, not NaN");
    let mut no_mass=step.clone();
    no_mass.replace_circuit(step.circuit.weighted(&[Some(Tensor::full([1,2,3],f32::NEG_INFINITY,&device)),None,None,None,None],2));
    assert_eq!(values(&no_mass.raw_event_nll(&gold,&[vec![[0,3,0,1]]]))[0],f32::INFINITY,"zero whole-circuit support is not zero loss");
    let hard_gradients=step.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean().backward();
    assert!(values(&features.grad(&hard_gradients).unwrap()).iter().all(|v|v.is_finite()));
    let control_features=features.clone().detach().require_grad();
    let control_context=SourcePointerContext::new(&plan,control_features.clone(),&[crate::pointer::SourcePointerDocument{
        row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}],head.pointer_head.none.val()).unwrap();
    let control_reference=FieldReference::new(&plan,&control_context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&control_reference,3,2).unwrap();
    let control_cache=head.prepare(control_features.clone(),control_features.clone(),&layout);
    let control=head.step(&plan,&plan.tensors(&device),&control_cache,&control_context,&relation_vectors(3,&device),&domains,&hidden,&control_reference,None).unwrap();
    let control_gradients=control.raw_event_nll(&gold,&[vec![[0,3,0,1]]]).mean().backward();
    assert!(values(&control_features.grad(&control_gradients).unwrap()).iter().all(|v|v.is_finite()));
}

#[test]
#[ignore="GPU backend; requires DRE_TEST_GPU=1"]
fn gpu_soft_diffusion_exact_support() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    exact_support();
}


#[test]
#[ignore="GPU regression; requires DRE_TEST_GPU=1"]
fn gpu_supplied_overlapping_spans_reject_reversed_only_inventory() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let (head,_layout,plan,cache,_context,_)=fixture(&device);
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
        &[crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
        head.pointer_head.none.val()).unwrap();
    let (domains,reference,state)=hidden_state(&plan,&context,3,2);
    let relations=relation_vectors(3,&device);let slots=plan.tensors(&device);
    let ordered=vec![vec![vec![[0,0,0,2],[0,1,0,2],[1,1,0,2]]]];
    let step=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&ordered)).unwrap();
    let keys=[vec![17]];let logical_ids=[0,1];
    let before=step.sample_clean_counted(&reference,&[vec![(0,2)]],&keys,&logical_ids,13,7).unwrap();
    let source=GpuSamplingSource::new(&context,Some(&ordered)).unwrap();
    let checked=source.from_endpoints(int(vec![0,0,1,0,1, 0,1,0,1,0, 0,0,1,0,1, 0,1,0,1,0],[2,2,5],&device),
        int(vec![0,2,0,2, 0,2,0,2, 0,2,0,2, 0,2,0,2],[2,2,4],&device),
        boolean(vec![true;4],[2,2],&device),&context);
    assert_eq!(checked.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true,false,true,false]);
    let after=step.sample_clean_counted(&reference,&[vec![(0,2)]],&keys,&logical_ids,13,7).unwrap();
    for (before,after) in before.iter().zip(&after) {
        let (before,after)=(before.as_ref().unwrap(),after.as_ref().unwrap());
        assert_eq!((before.relation,before.endpoints),(after.relation,after.endpoints),"proposal validation leaves the joint draw unchanged");
    }
    for spans in [vec![vec![vec![[1,0,0,2]]]],vec![vec![vec![[0,0,0,2],[1,0,0,2]]]]] {
        let result=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&spans));
        assert_eq!(result.err().as_deref(),Some("supplied span is not coherent legal source evidence"),
            "increasing raw offsets and inventory membership do not permit reversed token roles");
    }
}

#[test]
#[ignore="GPU regression; requires DRE_TEST_GPU=1"]
fn gpu_supplied_raw_events_reject_partial_endpoints_and_preserve_supported_events() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let (head,_layout,plan,cache,context,_)=fixture(&device);
    let (domains,reference,state)=hidden_state(&plan,&context,3,2);
    let relations=relation_vectors(3,&device);let slots=plan.tensors(&device);
    let inventory=vec![vec![vec![[1,1,0,1]]]];
    let supplied=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&inventory)).unwrap();
    let proposed=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,None).unwrap();
    let readouts=|step:&TripletStep,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>]|[
        values(&step.raw_event_nll(gold,bytes)),
        values(&step.document_raw_event_nll(gold,bytes)),
        values(&step.raw_event_root_log_ratios(gold,bytes)),
    ];
    let token_readouts=|step:&TripletStep,gold:&JointGoldEvents,factors:&Tensor<1>|[
        values(&step.prepared().event_nll_with_log_factors(gold,factors)),
        values(&step.prepared().joint_event_nll_with_log_factors(gold,factors)),
        values(&step.prepared().event_root_log_ratios(gold,factors)),
    ];
    let bytes=vec![vec![[0,1,0,1]]];
    // Every nontrivial endpoint mask is unsupported in supplied mode. Mask 1
    // is MATH-002's positive-relation/subject-start witness at token 1.
    for mask in 1..15 {
        let mut known=vec![true];known.extend((0..4).map(|field|mask&(1<<field)!=0));
        let partial=JointGoldEvents::from_host(vec![0],vec![0,1,1,1,1],vec![0],known,1,&device);
        if mask==1 {
            assert_eq!(partial.known_fields(),&[true,true,false,false,false]);
            assert_eq!(partial.coordinates(),&[0,1,0,0,0],"unknown placeholders are not observed token zero");
            let (log_probability,error)=partial_raw_event_f64_reference(&head,&proposed,&context);
            println!("independent partial raw logP={log_probability:.12}, FP32 error bound={error:.12}");
            let expected=[vec![-log_probability],vec![-log_probability],vec![log_probability;DOCUMENT_STATES]];
            for (api,(actual,expected)) in readouts(&proposed,&partial,&bytes).iter().zip(&expected).enumerate() {
                assert_eq!(actual.len(),expected.len());
                for (&actual,&expected) in actual.iter().zip(expected) {
                    assert!((f64::from(actual)-expected).abs()<=error,
                        "ordinary partial raw API {api}: {actual} != independent {expected}, float error bound {error}");
                }
            }
        }
        for api in 0..3 {
            let failure=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||match api {
                0=>drop(supplied.raw_event_nll(&partial,&bytes)),
                1=>drop(supplied.document_raw_event_nll(&partial,&bytes)),
                _=>drop(supplied.raw_event_root_log_ratios(&partial,&bytes)),
            })).expect_err("partial supplied raw events must fail explicitly, not return infinite NLL");
            let message=failure.downcast_ref::<String>().map(String::as_str)
                .or_else(||failure.downcast_ref::<&str>().copied()).unwrap_or("");
            assert!(message.contains("partial raw endpoint events are unsupported with supplied span inventories"),
                "API {api}, endpoint mask {mask}: unexpected rejection: {message}");
        }
    }
    let complete=JointGoldEvents::from_host(vec![0],vec![0,1,1,1,1],vec![0],vec![true;5],1,&device);
    let positive=JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
    let empty=JointGoldEvents::from_host(vec![0],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,&device);
    let positive_readouts=readouts(&supplied,&positive,&[vec![]]);
    assert!(positive_readouts[0][0].is_finite(),"the rejected partial witness has positive circuit support");
    for (actual,expected) in readouts(&supplied,&complete,&bytes).iter().zip(&positive_readouts) {
        close_named("complete singleton-inventory event equals positive relation",actual,expected,5e-5);
    }
    for step in [&supplied,&proposed] {
        for event in [&positive,&empty] {
            let expected=token_readouts(step,event,&Tensor::zeros([1],&device));
            for (actual,expected) in readouts(step,event,&[vec![]]).iter().zip(&expected) {
                close_named("unchanged relation-only event",actual,expected,5e-5);
            }
        }
    }
    // Ordinary complete events still multiply the conditional byte factors;
    // token zero here deliberately has more than one legal byte boundary.
    let ordinary=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
    let factor=proposed.raw_byte_point_log_probs(&[[0,0,0,0],[1,0,0,3],[2,0,1,0],[3,0,1,1]]).sum();
    let expected=token_readouts(&proposed,&ordinary,&factor);
    for (actual,expected) in readouts(&proposed,&ordinary,&[vec![[0,3,0,1]]]).iter().zip(&expected) {
        close_named("unchanged ordinary complete raw event",actual,expected,5e-5);
    }
}

// Enumerate the actual tiny fixture in f64. Read only neural energies, raw projection
// inputs/parameters and the byte kernel's inputs, never an event or byte-conditional output.
fn partial_raw_event_f64_reference(head:&TripletDenoiser,step:&TripletStep,context:&SourcePointerContext)->(f64,f64) {
    let states=2usize;let classes=3usize;let fields=5usize;let queries=2usize;
    assert_eq!(head.states,states);assert_eq!(step.hidden.dims(),[1,queries,2]);
    assert_eq!(context.values.dims(),[1,classes,2]);
    for parameter in [head.joint_circuit.initial_log_weights.val().reshape([states]),
        head.joint_circuit.transition_log_weights.val().reshape([states*states])] {
        assert!(values(&parameter).iter().all(|&x|(f64::from(x)+(states as f64).ln()).abs()<2e-6));
    }
    // Neutral initial/transition gates and root outputs make all 32 hidden paths
    // equiprobable and the 16 document-root branches identical, not independent approximations.
    for layer in head.joint_circuit.gates.iter().chain([&head.root_output,&head.root_prior]) {
        assert!(values(&layer.weight.val()).iter().all(|&x|x==0.0));
        assert!(values(&layer.bias.as_ref().unwrap().val()).iter().all(|&x|x==0.0));
    }
    assert!(values(&step.byte_log_evidence.as_ref().unwrap().log_weights).iter().all(|&x|x==0.0));
    assert!(values(&step.revealed).iter().all(|&x|x==0.0));
    let neural:[Vec<f32>;5]=std::array::from_fn(|field|if field==0 {
        values(&step.relation_logits)
    }else{values(&step.token_logits[field-1])});
    let inputs=[values(&step.relations),values(&context.values)];
    let weights:[Vec<f32>;5]=std::array::from_fn(|field| {
        let layer=if field==0{&head.joint_circuit.relation_projection}else{&head.joint_circuit.endpoints[field-1]};
        assert!(layer.bias.is_none());assert_eq!(layer.weight.val().dims(),[2,states]);
        values(&layer.weight.val())
    });
    let projection=step.byte_projection();
    let byte_query=values(&projection.query);let byte_source=values(&projection.source);
    let byte_classes=context.byte_classes;
    let legal=&context.token_offsets[0][1].as_ref().unwrap().valid_offsets;
    assert_eq!(legal,&[0,1]);
    let byte_scores:Vec<_>=legal.iter().map(|&byte|f64::from(byte_query[byte])+f64::from(byte_source[byte_classes+byte])).collect();
    let byte_max=byte_scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    let byte_total=byte_scores.iter().map(|score|(score-byte_max).exp()).sum::<f64>();
    let byte_probability=(byte_scores[0]-byte_max).exp()/byte_total;
    let mut energy_condition=legal.iter().map(|&byte|f64::from(byte_query[byte]).abs()
        +f64::from(byte_source[byte_classes+byte]).abs()).fold(0.0,f64::max);
    let mut maximum_log_leaf=0.0_f64;
    let mut total=[0.0;2];let mut event=[0.0;2];
    for query in 0..queries {
        let mut leaves=[[[0.0;3];2];5];
        for field in 0..fields {for state in 0..states {
            let scores:[f64;3]=std::array::from_fn(|value| {
                let input=&inputs[usize::from(field!=0)];
                let terms:[f64;2]=std::array::from_fn(|channel|
                    f64::from(input[value*2+channel])*f64::from(weights[field][channel*states+state]));
                let neural=f64::from(neural[field][query*classes+value]);
                energy_condition=energy_condition.max(neural.abs()+terms.iter().map(|x|x.abs()).sum::<f64>());
                neural+terms.iter().sum::<f64>()
            });
            let maximum=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let denominator=scores.iter().map(|score|(score-maximum).exp()).sum::<f64>();
            for value in 0..classes {
                let log_probability=scores[value]-maximum-denominator.ln();
                maximum_log_leaf=maximum_log_leaf.max(log_probability.abs());
                leaves[field][state][value]=log_probability.exp();
            }
        }}
        for tuple in 0..classes.pow(fields as u32) {
            let mut code=tuple;let values:[usize;5]=std::array::from_fn(|_|{let value=code%classes;code/=classes;value});
            for path in 0..states.pow(fields as u32) {
                let mut code=path;let mut mass=1.0/(states as f64).powi(fields as i32);
                for field in 0..fields {let state=code%states;code/=states;mass*=leaves[field][state][values[field]];}
                total[query]+=mass;
                if query!=0 {event[query]+=mass;}
                else if values[0]==0&&values[1]==1 {event[query]+=mass*byte_probability;}
            }
        }
    }
    let mut document_total=0.0;let mut document_event=0.0;
    for _ in 0..DOCUMENT_STATES {
        document_total+=total.iter().product::<f64>()/DOCUMENT_STATES as f64;
        document_event+=event.iter().product::<f64>()/DOCUMENT_STATES as f64;
    }
    let log_probability=(document_event/document_total).ln();
    // Positive sums have condition number one. Propagate gamma_n for projected
    // energies, five-field/two-state contractions, two slot factors and root sums.
    // Retain the reference's two-ulp exp/log allowance: 4u per result.
    let u=f64::from(f32::EPSILON)/2.0;
    let gamma=|n:usize|{let nu=n as f64*u;nu/(1.0-nu)};
    let operations=queries*fields*(2*states+3)+2*DOCUMENT_STATES;
    let scale=1.0+fields as f64*(maximum_log_leaf+(states as f64).ln())+log_probability.abs();
    let elementary_results=2*fields+2*DOCUMENT_STATES+2;
    let float_error=2.0*fields as f64*gamma(2*2+1)*energy_condition
        +(gamma(operations)+4.0*u*elementary_results as f64)*scale;
    let reference_operations=queries*classes.pow(fields as u32)*states.pow(fields as u32)*(2*fields+3);
    let nu=reference_operations as f64*f64::EPSILON/2.0;
    let error=float_error+2.0*nu/(1.0-nu);
    assert!(log_probability.is_finite()&&error.is_finite()&&byte_probability>0.0&&byte_probability<1.0);
    (log_probability,error)
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Spark CUDA canonical task-flow integration; requires DRE_TEST_GPU=1"]
fn intrinsic_dual_flow_raw_alias_supplied_domain_identity_and_neural_cuda() {
    use crate::joint_circuit::LogCircuitFlows;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    device.seed(0xD0A1_F10A);
    let (head,_layout,plan,cache,context,_)=fixture(&device);
    let (domains,reference,hidden)=hidden_state(&plan,&context,3,2);
    let state=hidden.clone().with_supplied(&[Some(FieldConstraint {values:assignment(0),known:[true;5]}),None],&reference,&domains).unwrap();
    let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&state,&reference,None).unwrap();
    let reward=Tensor::zeros([1,1],&device);let penalty=Tensor::full([1,1],f32::NEG_INFINITY,&device);
    let assert_zero=|flows:LogCircuitFlows| {
        assert!(values(&flows.initial_positive).into_iter().chain(values(&flows.initial_negative))
            .chain(values(&flows.transition_positive)).chain(values(&flows.transition_negative)).all(|x|x==f32::NEG_INFINITY));
    };
    // Equivalent byte-boundary spellings at the touching token boundary.
    let identity=JointGoldEvents::from_host(vec![0],vec![0,0,1,0,1],vec![0],vec![true;5],1,&device);
    let (logp,flows)=step.document_raw_event_log_probability_and_flows(&identity,&[vec![[0,0,3,1]]],Some(&reward),Some(&penalty)).unwrap();
    close(&values(&logp),&[0.0],5e-5);assert_zero(flows);
    let raw=Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,3,3,4],[1,4]),(&device,burn::tensor::DType::I64));
    let (_,flows)=step.selected_raw_tuple_log_probability_and_flows(step.sampling_source.as_ref(),&int(vec![0],[1],&device),
        &int(vec![0],[1],&device),&raw,Some(&reward.clone().reshape([1])),Some(&penalty.clone().reshape([1]))).unwrap();assert_zero(flows);
    let query=step.selected_raw_tuple_query(step.sampling_source.as_ref(),&int(vec![1],[1],&device),
        &int(vec![0],[1],&device),&raw).unwrap();
    let reward_flat=reward.clone().reshape([1]);let penalty_flat=penalty.clone().reshape([1]);
    let reference_flows=query.circuit_flows(Some(&reward_flat),Some(&penalty_flat));
    let optimized=query.circuit_flows(Some(&reward_flat),None);
    for (actual,expected) in [
        (values(&optimized.initial_positive),values(&reference_flows.initial_positive)),
        (values(&optimized.initial_negative),values(&reference_flows.initial_negative)),
        (values(&optimized.transition_positive),values(&reference_flows.transition_positive)),
        (values(&optimized.transition_negative),values(&reference_flows.transition_negative))] {
        close(&actual,&expected,2e-4);
    }
    // Removing an entailed group never removes its slot from the shared root.
    let informative=JointGoldEvents::from_host(vec![1],vec![1,0,0,0,0],vec![0],vec![true,false,false,false,false],1,&device);
    let combined=JointGoldEvents::from_host(vec![0,1],vec![0,0,1,0,1,1,0,0,0,0],vec![0,1],
        vec![true,true,true,true,true,true,false,false,false,false],2,&device);
    let (logp,one)=step.document_raw_event_log_probability_and_flows(&informative,&[vec![]],Some(&reward),Some(&penalty)).unwrap();
    let (_,both)=step.document_raw_event_log_probability_and_flows(&combined,&[vec![[0,0,3,1]],vec![]],Some(&reward),Some(&penalty)).unwrap();
    close(&values(&one.initial_positive),&values(&both.initial_positive),2e-4);
    close(&values(&one.initial_negative),&values(&both.initial_negative),2e-4);
    close(&values(&one.transition_positive),&values(&both.transition_positive),2e-4);
    close(&values(&one.transition_negative),&values(&both.transition_negative),2e-4);
    let gradients=logp.neg().sum().backward();
    assert!(head.joint_circuit.gates[0].weight.val().grad(&gradients).is_some());
    assert!(head.joint_circuit.relation_projection.weight.val().grad(&gradients).is_some());
    let empty=JointGoldEvents::from_host(vec![],vec![],vec![],vec![],0,&device);
    assert_zero(step.document_raw_event_log_probability_and_flows(&empty,&[],Some(&reward),Some(&penalty)).unwrap().1);
    // A singleton supplied raw span fixes both endpoint blocks without exact
    // endpoint fields. This must be recognized from support, not rounded NLL.
    let relation_only=hidden.clone().with_supplied(&[Some(FieldConstraint {values:assignment(0),known:[true,false,false,false,false]}),None],&reference,&domains).unwrap();
    let spans=vec![vec![vec![[0,0,0,3]]]];
    let supplied=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&relation_only,&reference,Some(&spans)).unwrap();
    let event=JointGoldEvents::from_host(vec![0],vec![0,0,0,0,0],vec![0],vec![true;5],1,&device);
    assert_zero(supplied.document_raw_event_log_probability_and_flows(&event,&[vec![[0,3,0,3]]],Some(&reward),Some(&penalty)).unwrap().1);
    // Positive NONE is an active field value, never EMPTY's inactive marker.
    let none=FieldAssignment {relation:0,endpoints:[PointerEndpoint {token:context.none,byte_offset:0};4]};
    let none_state=hidden.clone().with_supplied(&[Some(FieldConstraint {values:none,known:[true;5]}),None],&reference,&domains).unwrap();
    let none_step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&domains,&none_state,&reference,None).unwrap();
    let event=JointGoldEvents::from_host(vec![0],vec![0,context.none as i64,context.none as i64,context.none as i64,context.none as i64],
        vec![0],vec![true;5],1,&device);
    assert_zero(none_step.document_raw_event_log_probability_and_flows(&event,&[vec![[0;4]]],Some(&reward),Some(&penalty)).unwrap().1);
    let not_empty=JointGoldEvents::from_host(vec![0],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,&device);
    let (impossible,flows)=none_step.document_raw_event_log_probability_and_flows(&not_empty,&[vec![]],Some(&reward),Some(&penalty)).unwrap();
    assert_eq!(values(&impossible),vec![f32::NEG_INFINITY]);
    assert!(values(&flows.initial_positive).iter().any(|x|x.is_nan()));
    // Domain-only EMPTY entailment is not hard conditioning.
    let only_empty=RelationDomains::new(&plan,&[(0,0,vec![2])],3,2,&device).unwrap();
    let state=MaskedState::hidden(&plan,&only_empty,&reference,3,2).unwrap();
    assert!(state.canonical_conditioning().is_none());
    let step=head.step(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,&device),&only_empty,&state,&reference,None).unwrap();
    let event=JointGoldEvents::from_host(vec![0],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,&device);
    assert_zero(step.document_raw_event_log_probability_and_flows(&event,&[vec![]],Some(&reward),Some(&penalty)).unwrap().1);
}
