use super::*;
use crate::triplet_influence::{evaluate_influence, MINIMUM_INFLUENCE};
use crate::triplet::PROBABILITY_ROUNDOFF_TOLERANCE;
use burn::tensor::{BoolStore,DType};
use dre_core::DocumentLayout;

fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap()
}
fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite() && b.is_finite() { assert!((a - b).abs() <= tolerance * (1.0 + b.abs()), "{index}: {a} != {b}"); }
        else { assert_eq!(a, b, "{index}"); }
    }
}
fn matrix(values: &[f32], rows: usize, columns: usize, device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values.to_vec(), [rows, columns]), device)
}
fn tiny_head(device: &Device) -> TripletDenoiser {
    TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(device)
}
fn layout(device: &Device) -> (BatchLayout, SlotPlan) {
    let host = DocumentLayout::one_document_per_row(&[2], 2);
    let plan = SlotPlan::queries(&host, &[vec![2]]).unwrap();
    (BatchLayout::new(host, device), plan)
}
fn source(head: &TripletDenoiser, layout: &BatchLayout, plan: &SlotPlan, device: &Device)
    -> (TripletSourceCache, SourcePointerContext) {
    let features = float(vec![-1.0, 0.2, 1.0, -0.3], [1, 2, 2], device);
    let context = SourcePointerContext::new(plan, features.clone(), &[
        crate::pointer::SourcePointerDocument { row:0, document:0, first_token:0,
            text:"aéx", token_offsets:&[(0,3),(3,4)] },
    ], head.pointer_head.none.val()).unwrap();
    (head.prepare(features.clone(), features, layout), context)
}
fn draw(which: usize, relation: usize, probability: f64) -> TripletCandidate {
    let (subject, tokens, byte_offsets) = match which {
        0 => (RawSpan {start:0,end:1}, [0,0,1,1], [0,1,0,1]),
        1 => (RawSpan {start:1,end:3}, [0,0,1,1], [1,3,0,1]),
        2 => (RawSpan {start:3,end:4}, [1,1,1,1], [0,1,0,1]),
        _ => unreachable!(),
    };
    TripletCandidate {value:TripletValue::Fact {subject,relation,object:RawSpan {start:3,end:4}}, tokens,byte_offsets,probability:Some(probability)}
}
fn observe(state: &mut TripletEpisode, owner: usize, candidate: TripletCandidate, count: usize) {
    state.chosen[owner] = Some(candidate);
    for _ in 0..count { state.continuous[owner].observe(Some(&candidate), state.no_relation); }
}
fn previous(context: &SourcePointerContext, device: &Device) -> ([Tensor<3>;5],Tensor<4>) {
    assert_eq!(context.byte_classes,4);
    let fields = std::array::from_fn(|field| {
        let values = if field == 0 { vec![0.3,0.5,0.2,0.45,0.35,0.2] }
            else { vec![0.15,0.45,0.2,0.35,0.25,0.2] };
        float(values,[1,2,3],device)
    });
    let bytes = float((0..8).flat_map(|_|[0.1,0.4,0.0,0.3]).collect(),[1,2,4,4],device);
    (fields,bytes) // Endpoint/byte sums are P(positive)=0.8, not conditional-one.
}
fn relation_probability(round: &TripletRound, owner: usize, label: usize) -> f32 {
    let (relation,_) = round.circuit.prepared(&round.supplied).conditional_log_marginals(false);
    host(&relation.exp())[owner*3+label]
}
fn draws_with_label(round: &TripletRound, label: usize) -> usize {
    let device=round.hidden.device();
    let sampled=round.circuit.detach().prepared(&round.supplied).sample_stratified(
        &float(vec![0.37],[1,1],&device),
        &float(vec![0.17,0.29,0.41,0.53,0.67,0.23,0.31,0.47,0.59,0.71],[1,2,5],&device),512);
    sampled.values.to_data().try_to_vec_as::<i32>().unwrap()[..512*5]
        .chunks_exact(5).filter(|values|values[0] as usize==label).count()
}

#[test]
fn initial_closed_neural_paths_ignore_adversarial_finite_history_cpu() {
    let device=Device::ndarray();device.seed(117);
    let head=tiny_head(&device);let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);
    let initial=head.initial_state(&plan,2);
    let base=head.round(&plan,&slots,&cache,&context,&domains,&initial,None).unwrap();
    let mut dirty=initial.clone();
    dirty.chosen=vec![Some(draw(0,0,0.9)),Some(draw(2,1,0.1))];
    dirty.previous_marginals=Some((std::array::from_fn(|_|float(vec![1.0,0.0,0.0,0.0,1.0,0.0],[1,2,3],&device)),
        float((0..8).flat_map(|_|[0.0,1.0,0.0,0.0]).collect(),[1,2,4,4],&device)));
    dirty.previous_hidden=Some(float(vec![500.0,-700.0,-300.0,900.0],[1,2,2],&device));
    dirty.field_maximum=vec![[0.99;9],[0.01;9]];dirty.field_entropy=vec![[7.0;9],[0.0;9]];
    dirty.root_summary=vec![[0.99,0.01],[0.01,0.99]];
    // No predicted center exists at round zero: only the closed neural-input
    // paths are under intervention, not a deliberately enabled circuit factor.
    let actual=head.round(&plan,&slots,&cache,&context,&domains,&dirty,None).unwrap();
    close(&host(&actual.hidden),&host(&base.hidden),1e-6);
    close(&host(&actual.relation_logits),&host(&base.relation_logits),1e-6);
    for field in 0..4 {close(&host(&actual.token_logits[field]),&host(&base.token_logits[field]),1e-6);}
    assert!(host(&head.field_gates.val()).iter().all(|value|*value==0.0));
    assert!(host(&head.tuple_output.weight.val()).iter().all(|value|*value==0.0));
    assert_eq!(host(&head.chosen_gate.val()),vec![1.0]);
}

#[test]
fn initial_openable_paths_receive_projection_and_gate_gradients_cpu() {
    let device=Device::ndarray().autodiff();device.seed(991);
    let head=tiny_head(&device);let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.previous_marginals=Some(previous(&context,&device));
    state.previous_hidden=Some(float(vec![0.4,-0.7,0.9,0.2],[1,2,2],&device));
    state.chosen=vec![Some(draw(0,0,0.4)),Some(draw(2,1,0.3))];
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let gold=JointGoldEvents::from_host(vec![0],vec![1,0,0,1,1],vec![0],vec![true;5],1,&device);
    let gradients=round.raw_event_nll(&gold,&[vec![[1,3,0,1]]]).mean().backward();
    for gradient in [head.field_gates.val().grad(&gradients).map(|value|host(&value)),
        head.tuple_output.weight.val().grad(&gradients).map(|value|host(&value)),
        head.feedback_context_output.weight.val().grad(&gradients).map(|value|host(&value))] {
        let gradient=gradient.expect("zero-init output still has an open derivative");
        assert!(gradient.iter().all(|value|value.is_finite()));
        assert!(gradient.iter().any(|value|value.abs()>1e-12));
    }
}

#[test]
fn signed_strength_zero_init_matches_no_evidence_head_cpu() {
    let device=Device::ndarray();device.seed(301);
    let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let initial=head.initial_state(&plan,2);let mut state=initial.clone();
    observe(&mut state,0,draw(1,1,0.7),5);
    observe(&mut state,1,TripletCandidate{value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.3)},2);
    state.field_maximum.fill([0.9;9]);state.field_entropy.fill([0.3;9]);
    let domains=RelationDomains::all(&plan,3,2,&device);let slots=plan.tensors(&device);
    let base=head.round(&plan,&slots,&cache,&context,&domains,&initial,None).unwrap();
    let weighted=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    assert!(host(&weighted.feedback_strengths).iter().all(|&value|value==0.0));
    for network in [&head.relation_strength,&head.token_strength,&head.byte_strength] {
        assert!(host(&network.output.weight.val()).iter().all(|&value|value==0.0));
        assert!(host(&network.output.bias.as_ref().unwrap().val()).iter().all(|&value|value==0.0));
    }
    // FP32 byte integration can differ from exact identity by one reduction ulp.
    close(&host(&weighted.prepared().log_evidence()),&host(&base.prepared().log_evidence()),2e-6);
    let (a,at)=weighted.prepared().conditional_log_marginals(false);
    let (b,bt)=base.prepared().conditional_log_marginals(false);
    for (a,b) in std::iter::once(a).chain(at).zip(std::iter::once(b).chain(bt)){close(&host(&a),&host(&b),2e-6);}
    let (gold,aliases)=correction_gold(&device);
    close(&host(&weighted.raw_event_nll(&gold,&aliases)),&host(&base.raw_event_nll(&gold,&aliases)),2e-6);
    let du=float(vec![0.37],[1,1],&device);let u=float(vec![0.17,0.29,0.41,0.53,0.67,0.23,0.31,0.47,0.59,0.71],[1,2,5],&device);
    let a=weighted.prepared().sample_stratified(&du,&u,512);let b=base.prepared().sample_stratified(&du,&u,512);
    assert_eq!(a.values.to_data().try_to_vec_as::<i32>().unwrap(),b.values.to_data().try_to_vec_as::<i32>().unwrap());
    assert_eq!(a.valid.to_data().try_to_vec_as::<bool>().unwrap(),b.valid.to_data().try_to_vec_as::<bool>().unwrap());
    // Real head byte sampler uses M16; compare the complete recurrent draw path.
    let mut left=initial.clone();let mut right=initial.clone();
    head.advance(&weighted,&context,&mut left,19,0).unwrap();head.advance(&base,&context,&mut right,19,0).unwrap();
    for (a,b) in left.chosen.iter().zip(&right.chosen){
        let (a,b)=(a.unwrap(),b.unwrap());assert_eq!((a.value,a.tokens,a.byte_offsets),(b.value,b.tokens,b.byte_offsets));
        assert!((a.probability.unwrap()-b.probability.unwrap()).abs()<2e-6);
    }
}

#[test]
fn exact_known_fields_have_zero_predicted_strength_and_no_extra_weight_cpu() {
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);let mut state=head.initial_state(&plan,2);
    observe(&mut state,0,draw(1,1,0.7),3);state.continuous[0].exact_known.fill(true);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    assert!(host(&round.feedback_strengths).iter().all(|value|*value==0.0));
    assert!(round.feedback_weights(&state,3).unwrap().iter().all(Option::is_none));
    for field in 0..4 {assert!(host(&round.byte_log_weights(field,&[(0,0),(0,1)])).iter().all(|value|*value==0.0));}
}

fn set_strength_bias(head:&mut TripletDenoiser,value:f32,device:&Device){
    for network in [&mut head.relation_strength,&mut head.token_strength,&mut head.byte_strength] {
        network.output.bias=Some(Param::from_tensor(Tensor::full([1],value,device)));
    }
}

#[test]
fn signed_strength_zero_and_continuous_derivative_cpu(){
    let device=Device::ndarray().autodiff();let mut network=EvidenceStrength::new(2,&device);
    for z in [-0.0001f64,0.0,0.0001,0.9999,1.0,1.0001]{
        network.output.bias=Some(Param::from_tensor(Tensor::full([1],z,&device)));
        let s=network.forward(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,8],&device));
        let value=host(&s)[0];if z==0.0{assert_eq!(value,0.0);}
        let gradients=s.sum().backward();
        let slope=host(&network.output.bias.as_ref().unwrap().val().grad(&gradients).unwrap())[0];
        let expected=6.0f32/(1.0+(z as f32-1.0).abs()).powi(2);
        assert!((slope-expected).abs()<3e-6);
        if z.abs()<0.001{assert!((slope-1.5).abs()<0.0002);}
        else{assert!((slope-6.0).abs()<0.0013);}
    }
}

#[test]
fn signed_strength_asymmetric_bounds_and_relative_support_cpu(){
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);
    let (layout,plan)=layout(&device);
    let mut state=head.initial_state(&plan,2);observe(&mut state,0,draw(1,1,0.7),3);
    for (z,expected) in [(-10000.0,-3.0),(10000.0,9.0)] {
        set_strength_bias(&mut head,z,&device);
        let (cache,context)=source(&head,&layout,&plan,&device);
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        let s=host(&round.feedback_strengths)[0];
        assert!(s> -3.0&&s<9.0);assert!((s-expected).abs()<0.001);
        for weights in round.feedback_weights(&state,3).unwrap().iter().flatten(){
            assert!(host(weights).iter().all(|value|value.is_finite()&&value.exp()>0.0));
        }
        let weights=host(round.feedback_weights(&state,3).unwrap()[0].as_ref().unwrap());
        assert_eq!(weights[1],0.0);assert!(((weights[1]-weights[0]).exp()-s.exp()).abs()<0.002*s.exp().max(1.0));
        if z<0.0{assert!(((weights[1]-weights[0]).exp()-(-3.0f32).exp()).abs()<4e-5);}
        for field in 0..4{for token in 0..2{
            let values=host(&round.byte_log_distribution(0,field,token));
            for (offset,value) in values.into_iter().enumerate(){
                if context.token_offsets[0][token].as_ref().unwrap().valid_offsets.contains(&offset){assert!(value.is_finite()&&value.exp()>0.0);}
                else{assert_eq!(value,f32::NEG_INFINITY);}
            }
        }}
        let (gold,aliases)=correction_gold(&device);
        let loss=round.raw_event_nll(&gold,&aliases).mean();assert!(host(&loss)[0].is_finite());
        let gradients=loss.backward();
        for network in [&head.relation_strength,&head.token_strength,&head.byte_strength]{
            let derivative=network.output.weight.val().grad(&gradients).unwrap();
            assert!(host(&derivative).iter().all(|value|value.is_finite()));
        }
    }
}

#[test]
fn raw_boundary_centers_cover_all_equivalent_token_encodings_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);let mut a=head.initial_state(&plan,2);
    let first=draw(1,1,0.5);let mut alternate=first;alternate.tokens[1]=1;alternate.byte_offsets[1]=0;
    observe(&mut a,0,first,2);let mut b=head.initial_state(&plan,2);observe(&mut b,0,alternate,2);
    assert_eq!(a.continuous,b.continuous);
    let domains=RelationDomains::all(&plan,3,2,&device);let slots=plan.tensors(&device);
    let left=head.round(&plan,&slots,&cache,&context,&domains,&a,None).unwrap();
    let right=head.round(&plan,&slots,&cache,&context,&domains,&b,None).unwrap();
    close(&host(&left.feedback_strengths),&host(&right.feedback_strengths),1e-6);
    let weights=host(&left.byte_log_weights(1,&[(0,0),(0,1)]));
    assert_eq!(weights[3],0.0);assert_eq!(weights[context.byte_classes],0.0);
    assert!(weights[1]<0.0&&weights[context.byte_classes+1]<0.0);
    let (p,_)=left.circuit.prepared(&left.supplied).conditional_log_marginals(false);
    let (q,_)=right.circuit.prepared(&right.supplied).conditional_log_marginals(false);
    close(&host(&p),&host(&q),1e-5);
}

fn reference_hidden(head:&TripletDenoiser,plan:&SlotPlan,cache:&TripletSourceCache,neural:Tensor<3>)->Tensor<3>{
    let device=neural.device();let (b,q,h)=(plan.batch(),plan.slots_per_row(),2);let slots=plan.tensors(&device);
    let positions=plan.rows().iter().flat_map(|row|row.iter().flat_map(|slot|position_features(slot.logical_id,h))).collect();
    let identity=head.source_query_position.forward(float(positions,[b,q,h],&device))+head.source_query.val().reshape([1,1,h]);
    let masks=head.pointer_head.masks.val();
    let relation=project(&head.relation_field,head.relation_mask.val().reshape([1,1,h]),false);
    let subject=project(&head.subject_field,(masks.clone().slice([0..1])+masks.clone().slice([1..2])).reshape([1,1,h])*0.5,false);
    let object=project(&head.object_field,(masks.clone().slice([2..3])+masks.slice([3..4])).reshape([1,1,h])*0.5,false);
    let evidence=project(&head.evidence_start_field,head.evidence_start_mask.val().reshape([1,1,h]),false)
        +project(&head.evidence_end_field,head.evidence_end_mask.val().reshape([1,1,h]),false);
    let step=head.step_embedding.forward(Tensor::<2,Int>::zeros([b,q],&device));
    let query=head.query_norm.forward(identity+relation+subject+object+evidence+step+neural);
    let first=head.sparse_global_attention_1.forward(query,&cache.early_bank,slots.outside_document(0..q));
    head.head_norm.forward(head.sparse_global_attention_2.forward(head.graph.forward(first,&slots),&cache.final_bank,slots.outside_document(0..q)))
}

#[test]
fn all_nine_neural_gates_use_full_joint_field_and_byte_marginals_cpu(){
    let device=Device::ndarray();device.seed(191);let mut head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let marginals=previous(&context,&device);let mut state=head.initial_state(&plan,2);state.previous_marginals=Some(marginals.clone());
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);
    for field in 0..9{
        let mut gates=vec![0.0;9];gates[field]=1.0;head.field_gates=Param::from_tensor(float(gates,[9],&device));
        let expected=if field==0{marginals.0[0].clone().matmul(head.relation_labels.val().unsqueeze_dim::<3>(0))}
            else if field<5{marginals.0[field].clone().matmul(context.values.clone())}
            else{marginals.1.clone().slice([0..1,0..2,field-5..field-4,0..4]).reshape([1,2,4])
                .matmul(context.offset_features.clone().unsqueeze_dim::<3>(0))};
        let actual=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        close(&host(&actual.hidden),&host(&reference_hidden(&head,&plan,&cache,expected)),2e-5);
    }
}

#[test]
fn continuous_byte_factorization_matches_fp64_raw_token_times_offset_oracle_cpu(){
    let device=Device::ndarray();device.seed(8812);let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);let slots=plan.tensors(&device);
    let domains=RelationDomains::all(&plan,3,2,&device);let initial=head.initial_state(&plan,2);
    let base=head.round(&plan,&slots,&cache,&context,&domains,&initial,None).unwrap();
    let mut state=initial.clone();observe(&mut state,0,draw(1,1,0.5),2);
    state.continuous[0].centers[..5].fill(None);state.continuous[0].repeats[..5].fill(0);
    let mut weighted=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    let factors=weighted.feedback_weights(&state,3).unwrap();let prior=[0.2,0.3,0.5];
    for field in 0..4{
        let effective=host(factors[field+1].as_ref().unwrap());let mut raw=Vec::new();let mut conditional=Vec::new();let mut total=0.0;
        for token in 0..3{
            let base_bytes=host(&base.byte_log_distribution(0,field,token));
            let log_weights=host(&weighted.byte_log_weights(field,&[(0,token)]));
            conditional.push(host(&weighted.byte_log_distribution(0,field,token)));
            let mut mass=0.0;
            for byte in 0..context.byte_classes{
                let value=f64::from(base_bytes[byte]).exp()*f64::from(log_weights[byte]).exp();
                mass+=value;raw.push(prior[token]*value);total+=prior[token]*value;
            }
            assert!(mass>0.0);assert!((f64::from(effective[token]).exp()-mass).abs()<2e-6);
        }
        let factored_total:f64=(0..3).map(|token|prior[token]*f64::from(effective[token]).exp()).sum();
        for token in 0..3{for byte in 0..context.byte_classes{
            let oracle=raw[token*context.byte_classes+byte]/total;
            let actual=prior[token]*f64::from(effective[token]).exp()/factored_total*f64::from(conditional[token][byte]).exp();
            assert!((actual-oracle).abs()<3e-6);
            if oracle>0.0{assert!(actual>0.0,"continuous evidence cannot remove unselected legal values");}
        }}
    }
}

fn configure_strength(head:&mut TripletDenoiser,input:usize,device:&Device){
    let mut first=vec![0.0;10*32];first[input*32]=1.0;
    head.relation_strength.input.weight=Param::from_tensor(matrix(&first,10,32,device));
    head.relation_strength.input.bias=Some(Param::from_tensor(Tensor::zeros([32],device)));
    let mut output=vec![0.0;32];output[0]=0.5;
    head.relation_strength.output.weight=Param::from_tensor(matrix(&output,32,1,device));
}

#[test]
fn signed_strength_repeat_and_confidence_move_real_head_marginals_and_draws_cpu(){
    let device=Device::ndarray();device.seed(310);
    for (kind,input) in [(0,2),(1,4)]{ // Current slot hidden precedes repeat/max metadata.
        let mut head=tiny_head(&device);configure_strength(&mut head,input,&device);
        head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
        head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
        head.relation_head.bias=Some(Param::from_tensor(Tensor::zeros([3],&device)));
        let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
        let domains=RelationDomains::all(&plan,3,2,&device);let mut low=head.initial_state(&plan,2);
        low.continuous[0].centers[0]=Some(FieldCenter::Relation(0));low.continuous[0].repeats[0]=1;
        let mut high=low.clone();
        if kind==0{high.continuous[0].repeats[0]=3;}else{high.field_maximum[0][0]=1.0;}
        let a=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&low,None).unwrap();
        let b=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&high,None).unwrap();
        assert!(host(&b.feedback_strengths)[0]>host(&a.feedback_strengths)[0]+0.1);
        assert!(relation_probability(&b,0,0)>relation_probability(&a,0,0)+0.01);
        assert!(draws_with_label(&b,0)>draws_with_label(&a,0));
    }
}

fn correction_gold(device:&Device)->(JointGoldEvents,Vec<Vec<[usize;4]>>){
    (JointGoldEvents::from_host(vec![0,0],vec![1,0,0,1,1,1,0,1,1,1],vec![0,0],vec![true;5],1,device),
        vec![vec![[1,3,0,1]],vec![[1,0,0,1]]])
}
#[test]
fn signed_strength_zero_output_gets_gold_likelihood_gradient_cpu(){
    let device=Device::ndarray().autodiff();device.seed(411);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let mut state=head.initial_state(&plan,2);
    observe(&mut state,0,draw(0,0,0.9),3);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let (gold,aliases)=correction_gold(&device);
    let loss=round.raw_event_nll(&gold,&aliases).mean();
    assert!(host(&loss).iter().all(|x|x.is_finite()));
    let gradients=loss.backward();
    for network in [&head.relation_strength,&head.token_strength,&head.byte_strength]{
        let derivative=host(&network.output.weight.val().grad(&gradients).expect("zero output has live likelihood derivative"));
        assert!(derivative.iter().all(|x|x.is_finite()));
        assert!(derivative.iter().any(|x|x.abs()>1e-8),"SiLU hidden features open output weights on the first update");
    }
}

#[test]
fn signed_strength_negative_push_is_recoverable_by_gold_likelihood_cpu(){
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::zeros([3],&device)));
    let (layout,plan)=layout(&device);let mut state=head.initial_state(&plan,2);
    state.continuous[0].centers[0]=Some(FieldCenter::Relation(0));state.continuous[0].repeats[0]=1;
    let domains=RelationDomains::all(&plan,3,2,&device);let slots=plan.tensors(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let base=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    set_strength_bias(&mut head,-1.0,&device);
    let before=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    assert!(relation_probability(&before,0,0)<relation_probability(&base,0,0));
    assert!(draws_with_label(&before.without_autodiff(),0)<draws_with_label(&base.without_autodiff(),0));
    let gold=JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
    for _ in 0..12{
        let (cache,context)=source(&head,&layout,&plan,&device);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let gradients=round.prepared().event_nll(&gold).mean().backward();
        let bias=head.relation_strength.output.bias.as_ref().unwrap().val();
        let gradient=bias.grad(&gradients).unwrap();assert!(host(&gradient).iter().all(|x|x.is_finite()));
        head.relation_strength.output.bias=Some(Param::from_tensor((bias-gradient*0.2).detach().require_grad()));
    }
    let (cache,context)=source(&head,&layout,&plan,&device);
    let after=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    assert!(host(&after.feedback_strengths)[0]>0.0);
    assert!(relation_probability(&after,0,0)>relation_probability(&base,0,0));
    assert!(draws_with_label(&after.without_autodiff(),0)>draws_with_label(&before.without_autodiff(),0));
}

#[test]
fn actual_advance_near_empty_decodes_bool_storage_and_preserves_joint_absent_mass_cpu(){
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    let positive=(5e-9f64).ln() as f32;
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([positive,positive,0.0],&device)));
    let implied_empty=1.0/(1.0+2.0*f64::from(positive).exp());
    assert!(((1.0-implied_empty)-1e-8).abs()<1e-13);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.document_keys=vec![vec![772]];
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);
    for round_index in 0..2{
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let report=head.advance(&round,&context,&mut state,71,round_index).unwrap();
        assert_eq!(report.total_draws,2*TRIPLET_DRAWS);assert!(report.probability_clamps<=report.total_draws);
        for owner in 0..2{
            let chosen=state.chosen[owner].expect("EMPTY is a valid joint draw");assert_eq!(chosen.value,TripletValue::Empty);
            assert!(chosen.probability.is_some_and(|probability|probability.is_finite()&&(0.0..=1.0).contains(&probability)));
            assert_eq!(state.continuous[owner].repeats[0],round_index as u32+1);
            assert!(state.continuous[owner].centers[1..].iter().all(Option::is_none));
            assert!(state.continuous[owner].repeats[1..].iter().all(|count|*count==0));
            assert!(state.field_entropy[owner][1..].iter().all(|value|value.abs()<1e-5));
            assert!(state.field_maximum[owner][1..].iter().all(|value|(*value-1.0).abs()<1e-5));
        }
        let (fields,bytes)=state.previous_marginals.as_ref().expect("actual weighted field/byte posterior persisted");
        assert!(host(&fields[0]).iter().all(|value|value.is_finite()));
        for values in &fields[1..]{assert!(host(values).iter().all(|value|value.is_finite()&&value.abs()<1e-5));}
        assert!(host(bytes).iter().all(|value|value.is_finite()&&value.abs()<1e-5));
    }
}

fn correlated_gold(label:usize,device:&Device)->JointGoldEvents{
    JointGoldEvents::from_host(vec![0,1],vec![label as i64,0,0,0,0,label as i64,0,0,0,0],vec![0,1],[true,false,false,false,false].repeat(2),2,device)
}
fn trainable_root_fixture(head:&mut TripletDenoiser,device:&Device){
    head.joint_circuit.relation_table=Param::from_tensor(matrix(&[3.0,-3.0,-3.0,3.0,-4.0,-4.0],3,2,device));
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,0.0,-5.0],device)));
    let mut root_input=vec![0.0;(4+DOCUMENT_STATES)*2];
    for z in 0..DOCUMENT_STATES{root_input[(4+z)*2]=(if z<DOCUMENT_STATES/2{3.0}else{-1.0})/(1.0+z as f32/DOCUMENT_STATES as f32);}
    head.root_input.weight=Param::from_tensor(matrix(&root_input,4+DOCUMENT_STATES,2,device));
    head.root_input.bias=Some(Param::from_tensor(Tensor::zeros([2],device)));
    head.root_output.weight=Param::from_tensor(Tensor::zeros([2,2],device));head.root_output.bias=Some(Param::from_tensor(Tensor::zeros([2],device)));
}
fn mean_training_nll(head:&TripletDenoiser,layout:&BatchLayout,plan:&SlotPlan,device:&Device)->f64{
    let (cache,context)=source(head,layout,plan,device);let domains=RelationDomains::all(plan,3,2,device);
    let round=head.round(plan,&plan.tensors(device),&cache,&context,&domains,&head.initial_state(plan,2),None).unwrap();
    let bytes=vec![Vec::new();2];
    let a:f32=round.document_raw_event_nll(&correlated_gold(0,device),&bytes).mean().inner().into_scalar();
    let b:f32=round.document_raw_event_nll(&correlated_gold(1,device),&bytes).mean().inner().into_scalar();f64::from(a+b)*0.5
}
#[test]
fn actually_trained_root_passes_frozen_cross_slot_influence_gate_cpu(){
    let device=Device::ndarray().autodiff();device.seed(20261101);let mut head=tiny_head(&device);trainable_root_fixture(&mut head,&device);
    let (layout,plan)=layout(&device);let before=mean_training_nll(&head,&layout,&plan,&device);
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);let state=head.initial_state(&plan,2);let bytes=vec![Vec::new();2];
    for step in 0..48{
        let (cache,context)=source(&head,&layout,&plan,&device);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let loss=round.document_raw_event_nll(&correlated_gold(step%2,&device),&bytes).mean();
        let value:f32=loss.clone().inner().into_scalar();assert!(value.is_finite());let gradients=loss.backward();
        let weight=head.root_output.weight.val();let bias=head.root_output.bias.as_ref().unwrap().val();
        let dw=weight.grad(&gradients).expect("actual root coupling gradient");let db=bias.grad(&gradients).expect("actual root bias gradient");
        assert!(host(&dw).iter().all(|value|value.is_finite()));
        head.root_output.weight=Param::from_tensor((weight-dw*0.5).detach().require_grad());
        head.root_output.bias=Some(Param::from_tensor((bias-db*0.5).detach().require_grad()));
    }
    let after=mean_training_nll(&head,&layout,&plan,&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();let frozen=round.circuit.detach();let zero=frozen.zero_coupling();
    let intervention=[Some(float(vec![0.0,0.0,0.0,-2.0,0.0,0.0],[1,2,3],&device)),None,None,None,None];
    let mut report=evaluate_influence(&frozen,&zero,&round.supplied,2,&intervention,&[vec![vec![0,1]]],MINIMUM_INFLUENCE).unwrap();
    let a:f32=zero.joint_event_nll_with_log_factors(&correlated_gold(0,&device),&round.supplied,&Tensor::zeros([2],&device)).mean().inner().into_scalar();
    let b:f32=zero.joint_event_nll_with_log_factors(&correlated_gold(1,&device),&round.supplied,&Tensor::zeros([2],&device)).mean().inner().into_scalar();
    report.training_nll_before=Some(before);report.training_nll_after=Some(after);report.frozen_zero_coupling_nll=Some(f64::from(a+b)*0.5);
    eprintln!("{}",serde_json::json!({"kind":"trained_triplet_influence_gate","updates":48,"report":report}));
    assert!(report.passed);assert!(report.maximum_cross_slot_tv>1e-3);assert!(report.maximum_zero_coupling_tv<MINIMUM_INFLUENCE);
    assert!(after<before-1e-3);
    assert!(!evaluate_influence(&zero,&zero,&round.supplied,2,&intervention,&[vec![vec![0,1]]],MINIMUM_INFLUENCE).unwrap().passed);
}

#[test]
fn physical_permutation_preserves_continuous_history_and_keyed_joint_draws_cpu(){
    let device=Device::ndarray();device.seed(54321);let mut head=tiny_head(&device);
    head.tuple_output.weight=Param::from_tensor(matrix(&[0.1,0.0,0.0,0.1],2,2,&device));
    head.root_output.weight=Param::from_tensor(matrix(&[0.1,0.2,-0.3,0.1],2,2,&device));
    head.field_gates=Param::from_tensor(Tensor::full([9],0.05,&device));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.round=2;state.document_keys=vec![vec![771]];
    observe(&mut state,0,draw(0,0,0.4),3);observe(&mut state,1,draw(1,1,0.6),1);
    state.previous_marginals=Some(previous(&context,&device));
    state.previous_hidden=Some(float(vec![0.2,0.4,-0.7,0.9],[1,2,2],&device));
    state.field_maximum=vec![[0.8;9],[0.4;9]];state.field_entropy=vec![[0.2;9],[0.7;9]];
    state.root_summary=vec![[0.3,0.7],[0.6,0.4]];
    let permuted=plan.permute_slots(&[vec![1,0]]).unwrap();
    let (other_cache,other_context)=source(&head,&layout,&permuted,&device);
    let mut other=state.clone();other.chosen.swap(0,1);other.continuous.swap(0,1);other.logical_ids.swap(0,1);
    other.field_maximum.swap(0,1);other.field_entropy.swap(0,1);other.root_summary.swap(0,1);
    let indices=int(vec![1,0],[2],&device);
    other.previous_hidden=state.previous_hidden.as_ref().map(|values|values.clone().select(1,indices.clone()));
    other.previous_marginals=state.previous_marginals.as_ref().map(|(fields,bytes)|
        (fields.clone().map(|values|values.select(1,indices.clone())),bytes.clone().select(1,indices.clone())));
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let changed=head.round(&permuted,&permuted.tensors(&device),&other_cache,&other_context,&RelationDomains::all(&permuted,3,2,&device),&other,None).unwrap();
    for (a,b) in [(&round.hidden,&changed.hidden),(&round.relation_logits,&changed.relation_logits),
        (&round.feedback_strengths,&changed.feedback_strengths)]{
        let width=a.dims()[2];let original=host(a);let reordered=host(b);
        close(&reordered[..width],&original[width..],5e-5);close(&reordered[width..],&original[..width],5e-5);
    }
    head.advance(&round,&context,&mut state,19,2).unwrap();head.advance(&changed,&other_context,&mut other,19,2).unwrap();
    for owner in 0..2{
        assert_eq!(state.chosen[owner].map(|value|value.value),other.chosen[1-owner].map(|value|value.value));
        assert_eq!(state.continuous[owner],other.continuous[1-owner]);
        for field in 0..9{
            assert!((state.field_entropy[owner][field]-other.field_entropy[1-owner][field]).abs()<1e-4);
            assert!((state.field_maximum[owner][field]-other.field_maximum[1-owner][field]).abs()<1e-4);
        }
    }
}
#[test]
fn cuda_u8_bool_validity_decodes_without_requiring_native_storage_cpu(){
    let data=TensorData::from_bytes_vec(vec![0u8,1,1,0],[1,2,2],DType::Bool(BoolStore::U8));
    assert_eq!(data.dtype(),DType::Bool(BoolStore::U8));
    assert!(data.try_to_vec::<bool>().is_err(),"the former strict decoder reproduces the CUDA dtype failure");
    assert_eq!(draw_validity(&data).unwrap(),vec![false,true,true,false]);
    let native=TensorData::new(vec![false,true,true,false],[1,2,2]);
    assert_eq!(draw_validity(&native).unwrap(),draw_validity(&data).unwrap());
}

#[test]
fn first_valid_draw_is_retained_not_replaced_by_later_draws_cpu(){
    let mut selected=None;
    let first=draw(0,0,0.01);
    let later=draw(2,1,0.99);
    keep_first_valid(&mut selected,first);
    keep_first_valid(&mut selected,later);
    assert_eq!(selected,Some(first));
}

#[test]
fn roundoff_tolerance_preserves_small_positive_probability_cpu(){
    assert_eq!(probability_with_roundoff(1e-8).unwrap(),(1e-8,false));
    assert_eq!(probability_with_roundoff(1e-8+PROBABILITY_ROUNDOFF_TOLERANCE/2.0).unwrap().1,false);
}

#[test]
fn empty_feedback_weights_only_the_no_relation_event_cpu(){
    let device=Device::ndarray();let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);let mut state=head.initial_state(&plan,2);
    let empty=TripletCandidate{value:TripletValue::Empty,tokens:[999;4],byte_offsets:[999;4],probability:Some(0.9)};
    observe(&mut state,0,empty,2);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let weights=round.feedback_weights(&state,3).unwrap();
    let relation=host(weights[0].as_ref().expect("EMPTY has an R=NR factor"));
    assert_eq!(relation[2],0.0);assert!(relation[0]<0.0&&relation[1]<0.0);
    assert!(weights[1..].iter().all(Option::is_none));
    for field in 0..4 {
        assert!(host(&round.byte_log_weights(field,&[(0,0),(0,1),(0,context.none)]))
            .iter().all(|value|*value==0.0),"EMPTY leaves every byte likelihood equal to one");
    }
}

#[test]
fn actual_advance_uses_later_empty_when_first_stratum_is_incoherent_cpu(){
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,-100.0,0.0],&device)));
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.document_keys=vec![vec![772]];
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,
        &RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    round.supplied=CircuitEvidence::from_host(
        [vec![0],vec![context.none as i64;4]].concat().repeat(2),
        [false,true,true,true,true].repeat(2),1,2,&device);
    let prepared=round.circuit.prepared(&round.supplied);
    let selected=(1..=64).find(|&seed|{
        let uniforms=(0..2).flat_map(|owner|(0..5).map({
            let state=&state;
            move |field|indexed_uniform(seed,772,0,state.logical_ids[owner],0,field+1)
        })).collect();
        let draws=prepared.sample_stratified(
            &float(vec![indexed_uniform(seed,772,0,0,0,0)],[1,1],&device),
            &float(uniforms,[1,2,5],&device),TRIPLET_DRAWS);
        let values=draws.values.to_data().try_to_vec_as::<i32>().unwrap();
        let valid=draw_validity(&draws.valid.to_data()).unwrap();
        valid[0]&&values[0]!=2&&values[1..5].iter().all(|&value|value==context.none as i32)
    }).expect("fixture includes a first positive draw with incoherent NONE endpoints");
    let report=head.advance(&round,&context,&mut state,selected,0).unwrap();
    assert_eq!(report.total_draws,2*TRIPLET_DRAWS);
    assert!(report.invalid_draws>0);
    assert!(state.chosen.iter().all(|chosen|chosen.as_ref().is_some_and(|candidate|candidate.value==TripletValue::Empty)),
        "later valid EMPTY strata replace invalid first proposals, never fabricated facts");
}

#[test]
fn gold_relation_exposure_never_reaches_draws_history_or_strength_training_cpu(){
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let domains=RelationDomains::all(&plan,3,2,&device);
    let mut plain=head.initial_state(&plan,2);plain.document_keys=vec![vec![772]];
    let mut exposed=plain.clone();
    let seed=(1..256).find(|&seed|{
        let mut probe=exposed.clone();probe.set_relation_gold(&[Some(1),Some(0)],seed).unwrap();
        probe.relation_gold.iter().all(|gold|gold.is_some_and(|(_,level)|level>0.0))
    }).expect("fixture exposes both slots to gold");
    exposed.set_relation_gold(&[Some(1),Some(0)],seed).unwrap();
    let round_plain=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&plain,None).unwrap();
    let mut round_exposed=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&exposed,None).unwrap();
    let gold_evidence=host(&round_exposed.prepared().log_evidence());let own_evidence=host(&round_plain.prepared().log_evidence());
    assert_ne!(gold_evidence,own_evidence,"gold exposure still changes the supervised circuit");
    head.advance(&round_plain,&context,&mut plain,41,0).unwrap();
    head.advance(&round_exposed,&context,&mut exposed,41,0).unwrap();
    assert_eq!(plain.chosen,exposed.chosen,"draws come from the model's own evidence");
    assert_eq!(plain.candidates,exposed.candidates,"gold cannot enter retained proposal alternatives");
    assert_eq!(plain.field_maximum,exposed.field_maximum);assert_eq!(plain.field_entropy,exposed.field_entropy);
    assert_eq!(plain.root_summary,exposed.root_summary);
    let (a,b)=(plain.previous_marginals.as_ref().unwrap(),exposed.previous_marginals.as_ref().unwrap());
    for (x,y) in a.0.iter().zip(&b.0){assert_eq!(host(x),host(y));}
    assert_eq!(host(&a.1),host(&b.1));
    plain.round=TRIPLET_ROUNDS-1;exposed.round=TRIPLET_ROUNDS-1;
    let final_plain=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&plain,None).unwrap();
    let final_exposed=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&exposed,None).unwrap();
    head.finish(&final_plain,&context,&mut plain,41).unwrap();
    head.finish(&final_exposed,&context,&mut exposed,41).unwrap();
    assert_eq!(plain.chosen,exposed.chosen,"final fresh draws remain gold-isolated");
    assert_eq!(plain.candidates,exposed.candidates,"exact positive mode proposals remain gold-isolated");
    let weights=round_exposed.feedback_weights(&exposed_for_weights(&head,&plan,seed),3).unwrap()[0].clone().unwrap();
    assert!(host(&weights).iter().any(|value|*value<0.0),"exposed slots still receive gold evidence");
    let probe=Tensor::<1>::ones([1],&device).require_grad();
    let gradients=burn::optim::GradientsParams::from_grads((weights.sum()+probe).backward(),&head.relation_strength);
    assert!(gradients.is_empty(),"gold-centered rounds must not train relation strength");
}
fn exposed_for_weights(head:&TripletDenoiser,plan:&SlotPlan,seed:u64)->TripletEpisode{
    let mut state=head.initial_state(plan,2);state.document_keys=vec![vec![772]];
    state.set_relation_gold(&[Some(1),Some(0)],seed).unwrap();state
}

#[test]
fn gold_relation_levels_do_not_change_existing_own_evidence_cpu(){
    let device=Device::ndarray();let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let domains=RelationDomains::all(&plan,3,2,&device);
    for level in [0.0,0.2,1.0]{
        let mut plain=head.initial_state(&plan,2);plain.document_keys=vec![vec![772]];
        observe(&mut plain,0,draw(0,0,0.7),2);observe(&mut plain,1,draw(1,1,0.4),1);
        plain.round=1;
        let mut exposed=plain.clone();exposed.relation_gold=vec![Some((1,level)),Some((0,level))];
        let a=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&plain,None).unwrap();
        let b=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&exposed,None).unwrap();
        assert_eq!(host(&a.prepared_decisions().log_evidence()),host(&b.prepared_decisions().log_evidence()));
        head.advance(&a,&context,&mut plain,41,1).unwrap();head.advance(&b,&context,&mut exposed,41,1).unwrap();
        assert_eq!(plain.chosen,exposed.chosen);assert_eq!(plain.continuous,exposed.continuous);
        assert_eq!(plain.candidates,exposed.candidates);
        assert_eq!(plain.field_maximum,exposed.field_maximum);assert_eq!(plain.field_entropy,exposed.field_entropy);
        assert_eq!(plain.root_summary,exposed.root_summary);
        let (a,b)=(plain.previous_marginals.as_ref().unwrap(),exposed.previous_marginals.as_ref().unwrap());
        for (x,y) in a.0.iter().zip(&b.0){assert_eq!(host(x),host(y));}assert_eq!(host(&a.1),host(&b.1));
    }
}

#[test]
fn gold_relation_strength_detaches_only_exposed_slots_cpu(){
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);set_strength_bias(&mut head,1.0,&device);
    let (layout,plan)=layout(&device);
    for owner in 0..2{
        let (cache,context)=source(&head,&layout,&plan,&device);
        let mut state=head.initial_state(&plan,2);
        observe(&mut state,0,draw(0,0,0.7),2);observe(&mut state,1,draw(1,1,0.4),1);
        state.relation_gold=vec![Some((1,0.7)),None];
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        let weights=round.feedback_weights(&state,3).unwrap()[0].clone().unwrap();
        let probe=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(weights.slice([0..1,owner..owner+1]).sum()+probe).backward();
        let derivative=head.relation_strength.output.bias.as_ref().unwrap().val().grad(&gradients).map(|value|host(&value)[0]).unwrap_or(0.0);
        if owner==0{assert_eq!(derivative,0.0,"gold-centered slots contribute no strength gradient");}
        else{assert!(derivative.abs()>1e-6,"own-draw slots retain strength training");}
    }
}

#[test]
fn packed_sampler_download_preserves_coordinates_validity_and_supplied_indices_cpu(){
    let device=Device::ndarray();
    for supplied in [false,true]{
        let values=(0..20).map(|value|value-7).collect::<Vec<i32>>();
        let valid=vec![false,true,true,false];
        let spans=vec![-1,-1,0,2,3,4,-1,-1];
        let draws=CircuitSamples{
            values:int(values.clone(),[1,2,2,5],&device),
            valid:Tensor::from_data(TensorData::from_bytes_vec(vec![0u8,1,1,0],[1,2,2],DType::Bool(BoolStore::U8)),&device),
            supplied_span_indices:supplied.then(||int(spans.clone(),[1,2,2,2],&device)),
        };
        let (actual,flags,indices)=read_draws(&draws).unwrap();
        assert_eq!(actual,values);assert_eq!(flags,valid);
        assert_eq!(indices,supplied.then_some(spans));
    }
}

fn scalar_span_reference(head:&TripletDenoiser,cache:&TripletSourceCache,context:&SourcePointerContext,spans:&[[usize;6]])->Tensor<2>{
    let h=head.hidden;let device=context.values.device();let mut features=Vec::new();
    for &[row,query,start,end,start_byte,end_byte] in spans{
        let a=context.values.clone().slice([row..row+1,start..start+1]).reshape([1,h]);
        let b=context.values.clone().slice([row..row+1,end..end+1]).reshape([1,h]);
        let lo=start.min(end);let hi=start.max(end).min(context.none);
        let interior=if let Some((encoder,source))=&cache.span_prior{
            if start<context.none&&end<context.none{
                encoder.span_representations(source,&[crate::span_prior::SpanInterval{row,document:context.slot_documents[row][query].unwrap(),
                    token_start:start,token_end:end+1}]).unwrap()
            }else{Tensor::zeros([1,h],&device)}
        }else if lo<context.none{context.h_final.clone().slice([row..row+1,lo..hi+1]).mean_dim(1).reshape([1,h])}
            else{Tensor::zeros([1,h],&device)};
        let document=context.slot_documents[row][query].unwrap();
        let (first,last)=context.document_ranges[row][document];
        let position=|token|if token==context.none{1.0}else{(token-first) as f32/(last-first+1) as f32};
        let geometry=vec![position(end)-position(start),start_byte as f32,end_byte as f32,
            end_byte as f32-start_byte as f32,position(start),position(end),(start==end) as u8 as f32,1.0];
        features.push(Tensor::cat(vec![a,b,interior,float(geometry,[1,8],&device)],1));
    }
    silu(head.span_input.forward(Tensor::cat(features,0)))
}

#[test]
fn batched_span_features_match_scalar_values_and_adjoints_with_and_without_h2_cpu(){
    let device=Device::ndarray().autodiff();device.seed(20261103);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);
    let spans=[[0,0,0,0,0,1],[0,1,0,1,1,1],[0,0,1,1,0,1],[0,1,2,2,0,0]];
    for h2 in [false,true]{
        let mut outputs=Vec::new();let mut adjoints=Vec::new();
        let encoder=crate::span_prior::SpanPriorConfig::new(2).with_source_hidden(2).with_scorer_width(4).with_width_embedding(2)
            .with_heads(1).with_head_dim(2).with_feedforward_hidden(4).init(&device);
        for scalar in [true,false]{
            let (mut cache,mut context)=source(&head,&layout,&plan,&device);
            context.values=context.values.detach().require_grad();
            context.h_final=context.h_final.detach().require_grad();
            if h2{
                cache.span_prior=Some((encoder.clone(),crate::span_prior::SpanPriorCache::from_source(context.h_final.clone(),&layout)));
            }
            let value=if scalar{scalar_span_reference(&head,&cache,&context,&spans)}else{head.span_representations(&cache,&context,&spans)};
            outputs.push(host(&value));
            let gradients=value.square().sum().backward();
            adjoints.push((host(&head.span_input.weight.val().grad(&gradients).unwrap()),host(&context.values.grad(&gradients).unwrap())));
        }
        close(&outputs[0],&outputs[1],2e-5);
        close(&adjoints[0].0,&adjoints[1].0,3e-5);close(&adjoints[0].1,&adjoints[1].1,3e-5);
    }
}

#[test]
fn factored_root_affine_matches_expanded_values_and_parameter_input_adjoints_cpu(){
    let device=Device::ndarray().autodiff();device.seed(1007);
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_labels(3).with_circuit_states(3).init(&device);
    head.root_output.weight=Param::from_tensor(matrix(&[0.2,-0.4,0.8,-0.1,0.3,0.7],2,3,&device));
    let mut values=Vec::new();let mut derivatives=Vec::new();
    for expanded in [true,false]{
        let hidden=float(vec![0.4,-0.1,0.8,-0.7],[1,2,2],&device).require_grad();
        let summary=float(vec![-0.2,0.6,0.3,0.9],[1,2,2],&device).require_grad();
        let result=if expanded{
            let context=Tensor::cat(vec![hidden.clone(),summary.clone()],2).unsqueeze_dim::<4>(2).expand([1,2,DOCUMENT_STATES,4]);
            let codes=float((0..DOCUMENT_STATES).flat_map(|z|(0..DOCUMENT_STATES).map(move |column|
                if z==column{1.0+z as f32/DOCUMENT_STATES as f32}else{0.0})).collect(),[1,1,DOCUMENT_STATES,DOCUMENT_STATES],&device)
                .expand([1,2,DOCUMENT_STATES,DOCUMENT_STATES]);
            head.root_output.forward(silu(head.root_input.forward(Tensor::cat(vec![context,codes],3))))
        }else{head.root_delta(hidden.clone(),summary.clone())};
        values.push(host(&result));let gradients=result.square().sum().backward();
        derivatives.push(vec![host(&hidden.grad(&gradients).unwrap()),host(&summary.grad(&gradients).unwrap()),
            host(&head.root_input.weight.val().grad(&gradients).unwrap()),host(&head.root_input.bias.as_ref().unwrap().val().grad(&gradients).unwrap()),
            host(&head.root_output.weight.val().grad(&gradients).unwrap())]);
    }
    close(&values[0],&values[1],3e-5);
    for (a,b) in derivatives[0].iter().zip(&derivatives[1]){close(a,b,5e-5);}
}

#[test]
fn prepared_round_cache_is_reused_but_cloned_interventions_start_fresh_cpu(){
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&head.initial_state(&plan,2),None).unwrap();
    assert!(round.prepared.get().is_none());
    assert!(std::ptr::eq(round.prepared(),round.prepared()));
    let cloned=round.clone();assert!(cloned.prepared.get().is_none());
    let plain=round.without_autodiff();
    assert!(std::ptr::eq(round.prepared_decisions(),plain.prepared()));
    assert!(std::ptr::eq(round.prepared(),plain.prepared()));
    let (gold,bytes)=correction_gold(&device);
    let direct=round.circuit.prepared(&round.supplied).event_nll_with_log_factors(&gold,&round.raw_log_factors(&gold,&bytes));
    close(&host(&round.raw_event_nll(&gold,&bytes)),&host(&direct),1e-6);
}

#[test]
fn detached_matching_advance_and_duplicate_messages_share_one_preparation_cpu(){
    let device=Device::ndarray().autodiff();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&head.initial_state(&plan,2),None).unwrap();
    let matching=round.without_autodiff();let advance=round.without_autodiff();
    assert!(std::ptr::eq(matching.prepared(),advance.prepared()));
    assert!(std::ptr::eq(round.prepared_decisions(),matching.prepared()));
    assert!(!std::ptr::eq(round.prepared(),matching.prepared()));
    let (attached,_)=round.prepared().conditional_log_marginals(false);
    let (detached,_)=round.prepared_decisions().conditional_log_marginals(false);
    close(&host(&attached),&host(&detached),1e-6);
}

#[test]
fn skipped_empty_span_work_preserves_tuple_values_and_span_adjoints_cpu(){
    let device=Device::ndarray().autodiff();device.seed(2007);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);
    let empty=TripletCandidate{value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.5)};
    let records=[(0,draw(0,0,0.5)),(1,empty)];let mut outputs=Vec::new();let mut adjoints=Vec::new();
    for original in [true,false]{
        let (cache,mut context)=source(&head,&layout,&plan,&device);
        context.values=context.values.detach().require_grad();
        let slots=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device);
        let result=if original{
            let spans=[[0,0,0,0,0,1],[0,0,1,1,0,1],[0,1,2,2,0,0],[0,1,2,2,0,0]];
            let span=scalar_span_reference(&head,&cache,&context,&spans).reshape([2,2,2])
                .mask_fill(boolean(vec![false,true],[2,1,1],&device),0.0);
            let subject=span.clone().slice([0..2,0..1]).reshape([2,2]);let object=span.slice([0..2,1..2]).reshape([2,2]);
            let relation=head.relation_labels.val().select(0,int(vec![0,2],[2],&device));
            let source=cache.document_values.clone().select(0,int(vec![0,0],[2],&device));
            let geometry=records.iter().flat_map(|(owner,candidate)|{
                if candidate.value==TripletValue::Empty{return [0.0;8];}
                let row=owner/2;let query=owner%2;let document=context.slot_documents[row][query].unwrap();
                let (first,last)=context.document_ranges[row][document];
                std::array::from_fn(|field|if field<4{
                    let token=candidate.tokens[field];if token==context.none{1.0}else{(token-first) as f32/(last-first+1) as f32}
                }else{candidate.byte_offsets[field-4] as f32})
            }).collect();
            silu(head.tuple_input.forward(Tensor::cat(vec![subject,relation,object,slots.reshape([2,2]),source,float(geometry,[2,8],&device)],1)))
        }else{head.tuple_embeddings(&cache,&context,&slots,&records,2)};
        outputs.push(host(&result));let gradients=result.square().sum().backward();
        adjoints.push((host(&head.span_input.weight.val().grad(&gradients).unwrap()),host(&context.values.grad(&gradients).unwrap())));
    }
    close(&outputs[0],&outputs[1],2e-5);
    close(&adjoints[0].0,&adjoints[1].0,3e-5);close(&adjoints[0].1,&adjoints[1].1,3e-5);
}

#[test]
fn tiled_conditional_byte_sampling_matches_scalar_probabilities_and_keyed_draws_cpu(){
    let device=Device::ndarray();device.seed(1107);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.document_keys=vec![vec![712]];
    observe(&mut state,0,draw(1,1,0.7),2);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let mut coordinates=Vec::new();let mut valid=Vec::new();
    for owner in 0..2{for sample in 0..TRIPLET_DRAWS{
        coordinates.extend([if sample%3==0{2}else{1},(owner%2) as i32,0,1,(sample%3) as i32]);
        valid.push(sample%5!=0);
    }}
    let actual=round.sample_bytes(&coordinates,&valid,&state,17,0,&state.logical_ids).unwrap();
    for draw in 0..2*TRIPLET_DRAWS{for field in 0..4{
        let expected=if !valid[draw]||coordinates[draw*5]==2{0}else{
            let owner=draw/TRIPLET_DRAWS;
            let probability=host(&round.byte_log_distribution(owner,field,coordinates[draw*5+field+1] as usize).exp());
            let uniform=indexed_uniform(17,712,0,state.logical_ids[owner],draw%TRIPLET_DRAWS,field+8) as f64;
            let mut total=0.0;let mut selected=None;let mut last=None;
            for (byte,p) in probability.into_iter().enumerate(){if p>0.0{last=Some(byte);total+=p as f64;if uniform<total{selected=Some(byte);break;}}}
            selected.or(last).unwrap()
        };
        assert_eq!(actual[draw][field],expected,"draw {draw}, field {field}");
    }}
}

// The previous production path, including its table tiling and one download per
// tile. Keep FP32 logits/normalizers identical before the ascending host FP64 CDF.
fn sample_bytes_host_reference(round:&TripletRound,coordinates:&[i32],valid:&[bool],
    state:&TripletEpisode,seed:u64,round_index:usize)->Vec<[usize;4]>{
    let [batch,queries,h]=round.hidden.dims();let device=round.hidden.device();
    let classes=round.context.byte_classes;let width=round.context.none+1;
    let tile_rows=(262_144/classes.max(1)).clamp(1,4096);
    let mut bytes=vec![[0usize;4];batch*queries*TRIPLET_DRAWS];
    for field in 0..4{
        let mut needed=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
        for draw in 0..bytes.len(){
            if !valid[draw]||coordinates[draw*5] as usize==state.no_relation{continue;}
            needed.entry((draw/TRIPLET_DRAWS,coordinates[draw*5+field+1] as usize)).or_default().push(draw);
        }
        let entries:Vec<_>=needed.into_iter().collect();
        for tile in entries.chunks(tile_rows){
            let n=tile.len();
            let owners=int(tile.iter().map(|((owner,_),_)|*owner as i32).collect(),[n],&device);
            let sources=int(tile.iter().map(|((owner,token),_)|((owner/queries)*width+token) as i32).collect(),[n],&device);
            let query=round.byte_queries[field].clone().reshape([batch*queries,h]).select(0,owners);
            let logits=crate::pointer::conditional_byte_logits_selected(query,&round.context,sources);
            let rows:Vec<_>=tile.iter().map(|((owner,token),_)|(*owner,*token)).collect();
            let probability=log_softmax(log_softmax(logits,1)+round.byte_log_weights(field,&rows),1).exp();
            let probability=dre_core::profile::host_readback("reference_conditional_bytes",||host(&probability));
            for (index,((owner,_),draws)) in tile.iter().enumerate(){
                let document=round.context.slot_documents[owner/queries][owner%queries].unwrap();
                for &draw in draws{
                    let u=indexed_uniform(seed,state.document_keys[owner/queries][document],round_index,
                        state.logical_ids[*owner],draw%TRIPLET_DRAWS,field+8) as f64;
                    let mut total=0.0f64;let mut selected=None;let mut last=None;
                    for (byte,&p) in probability[index*classes..(index+1)*classes].iter().enumerate(){
                        if p>0.0{last=Some(byte);total+=p as f64;if u<total{selected=Some(byte);break;}}
                    }
                    bytes[draw][field]=selected.or(last).expect("reference has legal byte mass");
                }
            }
        }
    }
    bytes
}

fn compact_byte_sampling_admission_body(device:&Device){
    use dre_core::profile::host_readback_counts;
    device.seed(1217);let head=tiny_head(device);
    let (base_layout,base_plan)=layout(device);let (cache,context)=source(&head,&base_layout,&base_plan,device);
    let mut round=head.round(&base_plan,&base_plan.tensors(device),&cache,&context,
        &RelationDomains::all(&base_plan,3,2,device),&head.initial_state(&base_plan,2),None).unwrap();
    // Isolate the real sampler over enough distinct (owner,token) rows to cross
    // a tile boundary. It never reads the circuit or the other round features.
    let queries=259;let tokens=16;
    let host_layout=DocumentLayout::one_document_per_row(&[tokens],tokens);
    let plan=SlotPlan::queries(&host_layout,&[vec![queries]]).unwrap();
    let text="aé".repeat(tokens);let offsets:Vec<_>=(0..tokens).map(|token|(token*3,token*3+3)).collect();
    let values=float((0..tokens*2).map(|index|(index as f32*0.17).sin()).collect(),[1,tokens,2],device);
    round.hidden=Tensor::zeros([1,queries,2],device);
    round.byte_queries=std::array::from_fn(|field|float((0..queries*2)
        .map(|index|(index as f32*0.07+field as f32).cos()).collect(),[1,queries,2],device));
    round.feedback_strengths=float((0..queries*9).map(|index|((index%7) as f32-3.0)*0.2).collect(),[1,queries,9],device);
    round.byte_evidence=(0..queries).map(|owner|std::array::from_fn(|field|{
        let mut evidence=ByteEvidence::default();
        if owner%3==0{evidence.centers.entry((owner+field)%tokens).or_default().insert(1);}
        evidence
    })).collect();
    let mut state=head.initial_state(&plan,2);state.document_keys=vec![vec![712]];
    state.logical_ids=(0..queries).map(|owner|owner*37+3).collect();
    let mut coordinates=Vec::new();let mut valid=Vec::new();
    for owner in 0..queries{for sample in 0..TRIPLET_DRAWS{
        coordinates.push(if owner==0{2}else{1});
        coordinates.extend((0..4).map(|field|if owner<2{999}else{((sample+field)%tokens) as i32}));
        valid.push(owner!=1);
    }}
    for classes in [32,33,64]{
        round.context=SourcePointerContext::new_padded(&plan,values.clone(),&[
            crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:&text,token_offsets:&offsets}
        ],head.pointer_head.none.val(),classes).unwrap();
        let before=host_readback_counts();
        let expected=sample_bytes_host_reference(&round,&coordinates,&valid,&state,17,3);
        assert_eq!(host_readback_counts().since(before).calls,8,"two old tiles per field");
        let before=host_readback_counts();
        let actual=round.sample_bytes(&coordinates,&valid,&state,17,3,&state.logical_ids).unwrap();
        assert_eq!(host_readback_counts().since(before).calls,1,"all fields/tiles use one compact download");
        assert_eq!(actual,expected,"classes={classes}: keyed draws and FP32 normalization are unchanged");
        assert!(actual[..2*TRIPLET_DRAWS].iter().all(|bytes|*bytes==[0;4]),"EMPTY and invalid rows are skipped");
    }
    let all_invalid=vec![false;valid.len()];let before=host_readback_counts();
    assert!(round.sample_bytes(&coordinates,&all_invalid,&state,17,3,&state.logical_ids).unwrap().iter().all(|bytes|*bytes==[0;4]));
    assert_eq!(host_readback_counts().since(before).calls,0,"an empty selection needs no download");
    round.context.byte_outside=boolean(vec![true;(tokens+1)*64],[1,tokens+1,64],device);
    let before=host_readback_counts();
    assert_eq!(round.sample_bytes(&coordinates,&valid,&state,17,3,&state.logical_ids).unwrap_err(),
        "conditional byte draw has zero legal mass");
    assert_eq!(host_readback_counts().since(before).calls,1,"zero-mass errors use the compact sentinel download");
}

#[test]
fn compact_byte_sampling_matches_host_reference_one_readback_cuda_admission_body_cpu(){
    compact_byte_sampling_admission_body(&Device::cpu());
}

#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA GPU window required; DRE_TEST_GPU=1"]
fn compact_byte_sampling_matches_host_reference_one_readback_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    compact_byte_sampling_admission_body(&dre_core::gpu_device());
}

#[test]
fn compact_feedback_draws_and_persisted_marginals_are_detached_cpu(){
    let device=Device::ndarray().autodiff();device.seed(1227);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);observe(&mut state,0,draw(1,1,0.7),2);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,
        &RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let detached=round.without_autodiff();
    for value in [&detached.hidden,&detached.feedback_strengths,&detached.context.values]{
        assert!(!value.device().is_autodiff());
    }
    assert!(detached.byte_queries.iter().all(|query|!query.device().is_autodiff()));
    let coordinates:Vec<_>=(0..2*TRIPLET_DRAWS).flat_map(|draw|[1,(draw%2) as i32,0,1,1]).collect();
    let valid=vec![true;2*TRIPLET_DRAWS];
    let expected=sample_bytes_host_reference(&detached,&coordinates,&valid,&state,17,0);
    assert_eq!(detached.sample_bytes(&coordinates,&valid,&state,17,0,&state.logical_ids).unwrap(),expected);
    let report=head.advance(&round,&context,&mut state,17,0).unwrap();
    assert_eq!(report.total_draws,2*TRIPLET_DRAWS,"all M16 draws remain reported");
    let probe=Tensor::<1>::ones([1],&device).require_grad();
    let (fields,bytes)=state.previous_marginals.as_ref().unwrap();
    let mut loss=probe.clone().sum()+bytes.clone().sum()+state.previous_hidden.as_ref().unwrap().clone().sum();
    for field in fields{loss=loss+field.clone().sum();}
    let gradients=loss.backward();
    assert_eq!(host(&probe.grad(&gradients).unwrap()),vec![1.0]);
    assert!(head.pointer_head.subject_start_byte_query.weight.val().grad(&gradients).is_none());
    assert!(head.byte_strength.output.weight.val().grad(&gradients).is_none());
    assert!(head.joint_circuit.relation_table.val().grad(&gradients).is_none());
}

#[test]
fn all_empty_tuple_batch_keeps_explicit_zero_span_parameter_adjoints_cpu(){
    let device=Device::ndarray().autodiff();let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let candidate=TripletCandidate{value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.5)};
    let slots=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device);
    let result=head.tuple_embeddings(&cache,&context,&slots,&[(0,candidate),(1,candidate)],2);
    let gradients=result.square().sum().backward();
    let weight=head.span_input.weight.val().grad(&gradients).expect("zero gradient remains present for optimizer clocks");
    let bias=head.span_input.bias.as_ref().unwrap().val().grad(&gradients).expect("zero bias gradient remains present");
    assert!(host(&weight).iter().all(|&value|value==0.0));
    assert!(host(&bias).iter().all(|&value|value==0.0));
}

#[test]
fn packed_feedback_statistics_equal_separate_downloads_with_one_readback_instead_of_two_cpu(){
    use dre_core::profile::{host_readback,host_readback_counts};
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    let relation=float(vec![0.2,0.3,0.5,0.1,0.8,0.1],[1,2,3],&device);
    let positive=std::array::from_fn(|_|float(vec![0.1,0.2,0.2,0.2,0.3,0.4],[1,2,3],&device));
    let bytes=float((0..2).flat_map(|owner|(0..4).flat_map(move |_|if owner==0{[0.1,0.15,0.0,0.25]}else{[0.2,0.3,0.0,0.4]})).collect(),[1,2,4,4],&device);
    let root_log=float((1..=DOCUMENT_STATES).map(|value|value as f32/(DOCUMENT_STATES*(DOCUMENT_STATES+1)/2) as f32).collect(),
        [1,1,DOCUMENT_STATES],&device).log();
    // Original implementation: two separate field/root downloads.
    let absent=relation.clone().slice([0..1,0..2,2..3]);
    let mut entropy=Vec::new();let mut maximum=Vec::new();
    for field in 0..CONTINUOUS_FIELDS{
        let probability=if field==0{relation.clone()}else if field<5{positive[field-1].clone()}else{
            bytes.clone().slice([0..1,0..2,field-5..field-4,0..4]).reshape([1,2,4])};
        let logs=probability.clone().mask_fill(probability.clone().equal_elem(0.0),1.0).log();
        let mut uncertainty=(probability.clone()*logs).sum_dim(2).neg();let mut maxima=probability.max_dim(2);
        if field!=0{
            uncertainty=uncertainty-absent.clone()*absent.clone().mask_fill(absent.clone().equal_elem(0.0),1.0).log();
            maxima=maxima.clone().mask_where(absent.clone().greater(maxima),absent.clone());
        }
        entropy.push(uncertainty);maximum.push(maxima);
    }
    let old_before=host_readback_counts();
    let fields=host_readback("reference_separate_field_statistics",||
        host(&Tensor::cat(vec![Tensor::cat(entropy,2),Tensor::cat(maximum,2)],2)));
    let root_probability=root_log.clone().exp();
    let root_entropy=(root_probability.clone()*root_log.clone().mask_fill(root_probability.clone().equal_elem(0.0),0.0)).sum_dim(2).neg();
    let roots=host_readback("reference_separate_root_statistics",||host(&Tensor::cat(vec![root_entropy,root_probability.max_dim(2)],2)));
    assert_eq!(host_readback_counts().since(old_before).calls,2);
    let new_before=host_readback_counts();
    state.persist_marginals(&round,relation,positive,bytes,root_log,vec![Some(draw(0,1,0.4)),None]).unwrap();
    assert_eq!(host_readback_counts().since(new_before).calls,1);
    for owner in 0..2{
        for field in 0..CONTINUOUS_FIELDS{
            assert_eq!(state.field_entropy[owner][field],fields[owner*18+field] as f64);
            assert_eq!(state.field_maximum[owner][field],fields[owner*18+9+field] as f64);
        }
        assert_eq!(state.root_summary[owner],[roots[0] as f64,roots[1] as f64]);
    }
    assert_eq!(state.round,1);assert_eq!(state.continuous[0].repeats,[1;CONTINUOUS_FIELDS]);
    assert_eq!(state.continuous[1].repeats,[0;CONTINUOUS_FIELDS]);
}

#[test]
fn gathered_root_slot_summaries_match_per_slot_slices_and_source_adjoints_for_packed_padding_cpu(){
    let device=Device::ndarray().autodiff();
    let layout=DocumentLayout::packed(vec![vec![2,2],vec![3],vec![1,1,1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![2,1],vec![1],vec![0,2,1]]).unwrap().with_slot_padding(5)
        .permute_slots(&[vec![2,0,1],vec![0],vec![1,2,0]]).unwrap();
    let (batch,queries,h)=(3,5,2);let documents=3;
    let input=(0..batch*queries*h).map(|value|(value as f32-15.0)/10.0).collect::<Vec<_>>();
    let mut outputs=Vec::new();let mut adjoints=Vec::new();
    for original in [true,false]{
        let source=float(input.clone(),[batch,queries,h],&device).require_grad();
        let (summary,slots)=if original{
            let mut summaries=Vec::new();let mut per_slot=Vec::new();
            for row in 0..batch{
                let mut row_summary=Vec::new();
                for document in 0..documents{
                    let ids=plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document).map(|(query,_)|query as i32).collect::<Vec<_>>();
                    row_summary.push(if ids.is_empty(){Tensor::zeros([1,1,h],&device)}else{
                        let count=ids.len();source.clone().slice([row..row+1]).select(1,int(ids,[count],&device)).mean_dim(1)});
                }
                summaries.push(Tensor::cat(row_summary,1));
                for query in 0..queries{
                    let document=plan.slot(row,query).map(|slot|slot.document).unwrap_or(0);
                    per_slot.push(summaries.last().unwrap().clone().slice([0..1,document..document+1]));
                }
            }
            (Tensor::cat(summaries,0),Tensor::cat(per_slot,1).reshape([batch,queries,h]))
        }else{TripletDenoiser::root_summaries(&plan,&source)};
        outputs.push((host(&summary),host(&slots)));
        let gradients=(summary.square().sum()+slots.square().sum()).backward();
        adjoints.push(host(&source.grad(&gradients).unwrap()));
    }
    assert_eq!(outputs[0],outputs[1]);
    close(&adjoints[0],&adjoints[1],3e-6);
    assert!(adjoints[1][(queries+1)*h..2*queries*h].iter().all(|&value|value==0.0),
        "padded slots are never included in document means");
}

fn byte_contraction_fixture(device:&Device,classes:usize)->(TripletRound,[Tensor<3>;4]){
    let mut head=tiny_head(device);
    set_strength_bias(&mut head,-1.0,device);
    let host_layout=DocumentLayout::packed(vec![vec![65,3],vec![2]],70);
    let plan=SlotPlan::queries(&host_layout,&[vec![2,1],vec![1]]).unwrap().with_slot_padding(4);
    let layout=BatchLayout::new(host_layout,device);
    let source=float((0..2*70*2).map(|index|(index as f32*0.37).sin()).collect(),[2,70,2],device);
    let first_text="x".repeat(65);let first_offsets=(0..65).map(|index|(index,index+1)).collect::<Vec<_>>();
    let documents=[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:&first_text,token_offsets:&first_offsets},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:65,text:"éx",token_offsets:&[(0,2),(0,2),(2,3)]},
        crate::pointer::SourcePointerDocument{row:1,document:0,first_token:0,text:"yz",token_offsets:&[(0,1),(1,2)]},
    ];
    let mut context=SourcePointerContext::new_padded(&plan,source.clone(),&documents,head.pointer_head.none.val(),classes).unwrap();
    // A legal domain with byte zero removed still has byte one. This catches
    // kernels that assume every real token's first byte is always legal.
    let mut removed=vec![false;2*71*classes];removed[0]=true;
    context.byte_outside=context.byte_outside.bool_or(boolean(removed,[2,71,classes],device));
    let cache=head.prepare(source.clone(),source,&layout);
    let mut state=head.initial_state(&plan,2);
    for field in 0..4{
        state.continuous[0].centers[field+5]=Some(FieldCenter::Boundary(1));
        state.continuous[0].repeats[field+5]=3;
        // UTF-8 raw boundary two has three equivalent token encodings.
        state.continuous[2].centers[field+5]=Some(FieldCenter::Boundary(2));
        state.continuous[2].repeats[field+5]=2;
    }
    state.continuous[0].exact_known[5]=true;
    let round=head.round(&plan,&plan.tensors(device),&cache,&context,&RelationDomains::all(&plan,3,2,device),&state,None).unwrap();
    let token_logs=std::array::from_fn(|field|{
        let mut masses=vec![0.0f32;2*4*71];
        for owner in 0..8{
            let row=owner/4;let query=owner%4;
            let Some(document)=context.slot_documents[row][query]else{continue};
            // One full absent field/slot remains an exact all-zero contraction.
            if owner==1&&field==3{continue;}
            let (first,last)=context.document_ranges[row][document];
            let mass=0.2+0.1*(owner+field) as f32;
            let count=last-first+2;
            for token in (first..=last).chain(std::iter::once(context.none)){masses[owner*71+token]=mass/count as f32;}
        }
        float(masses,[2,4,71],device).log()
    });
    (round,token_logs)
}

fn fused_byte_contraction_reference_case(device:&Device,classes:usize){
    let (round,logs)=byte_contraction_fixture(device,classes);
    let actual=host(&round.positive_byte_marginals(&logs,None));
    let expected=host(&round.positive_byte_marginals_reference(&logs,None));
    // FP32 plane/tree sums change the source accumulation order, not the two
    // normalization stages. Absolute/relative tolerance is 5e-6.
    close(&actual,&expected,5e-6);
    for (index,(&value,&reference)) in actual.iter().zip(&expected).enumerate(){
        assert!(value.is_finite()&&value>=0.0,"finite nonnegative byte mass {index}");
        if reference==0.0{assert_eq!(value,0.0,"masked/padded/absent support {index}");}
        else{assert!(value>0.0,"positive FP32 support {index}");}
    }
    let mut shifted=round.clone();
    for row in Arc::make_mut(&mut shifted.context.token_offsets){
        for metadata in Arc::make_mut(row).iter_mut().flatten(){
            metadata.start+=i32::MAX as usize+17;metadata.end+=i32::MAX as usize+17;
        }
    }
    close(&host(&shifted.positive_byte_marginals(&logs,None)),&actual,5e-6);
    for owner in 0..8{for field in 0..4{
        let mass=actual[(owner*4+field)*classes..(owner*4+field+1)*classes].iter().sum::<f32>();
        let token_mass=host(&logs[field].clone().exp().reshape([8,71]).slice([owner..owner+1])).iter().sum::<f32>();
        assert!((mass-token_mass).abs()<5e-6,"positive joint mass is not conditionally renormalized: {owner}/{field}");
    }}
}

#[test]
fn fused_positive_byte_marginals_match_tiled_reference_cpu(){
    let device=Device::ndarray();
    for classes in [4,33]{fused_byte_contraction_reference_case(&device,classes);}
}

#[test]
fn wide_raw_byte_metadata_keeps_i64_with_i32_device_default_cpu(){
    const CHILD:&str="DRE_TEST_BYTE_METADATA_I32_CHILD";
    const NAME:&str="triplet_head::tests::wide_raw_byte_metadata_keeps_i64_with_i32_device_default_cpu";
    if std::env::var(CHILD).as_deref()!=Ok("1"){
        // Device defaults lock at first tensor creation. Isolate configuration
        // from every other CPU test rather than mutating process-global state.
        let output=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact",NAME,"--nocapture","--test-threads=1"])
            .env(CHILD,"1").env("BURN_DEVICE","ndarray").output().unwrap();
        assert!(output.status.success(),"isolated I32-default byte fixture failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        return;
    }
    let mut device=Device::ndarray();
    device.configure(burn::tensor::IntDType::I32).expect("configure I32 before the first CPU tensor");
    assert_eq!(device.settings().int_dtype,burn::tensor::IntDType::I32);
    // Calls the actual proposed head path, including the >i32::MAX raw-byte
    // shift. Casting after from_data would already have lost these coordinates.
    fused_byte_contraction_reference_case(&device,4);
}

fn fused_positive_byte_marginals_admission_body(device:&Device){
    use burn::backend::fusion::{custom::OperationIr,inspect::FusionInspector};
    use burn::tensor::StreamId;
    let inspector=FusionInspector::install(StreamId::current());
    for classes in [32,33,64]{
        fused_byte_contraction_reference_case(device,classes);
        device.sync().unwrap();
        let executed=inspector.drain().into_iter().flat_map(|report|report.blocks)
            .flat_map(|block|block.operations)
            .any(|operation|matches!(operation,OperationIr::Custom(op) if op.id=="byte_contract"));
        assert!(executed,"byte admission must execute production Fusion custom IR, classes={classes}");
    }
    crate::byte_contraction::tests::large_stride_case(device);
    device.sync().unwrap();
    let operations=inspector.drain().into_iter().flat_map(|report|report.blocks)
        .flat_map(|block|block.operations).filter_map(|operation|match operation{
            OperationIr::Custom(op)=>Some(op.id),_=>None}).collect::<Vec<_>>();
    assert!(operations.iter().any(|id|id=="byte_contract"),"wide-stride admission must execute the contraction");
    assert!(operations.iter().any(|id|id=="wide_byte_view"),"wide-stride admission must execute the actual metadata view");
}

#[test]
fn fused_positive_byte_marginals_cuda_admission_body_cpu(){
    // The LLVM CPU device executes the same CubeBackend custom operator and
    // strided metadata view as CUDA, not the NdArray scalar reference branch.
    fused_positive_byte_marginals_admission_body(&Device::cpu());
}

#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA GPU window required; DRE_TEST_GPU=1"]
fn fused_positive_byte_marginals_match_tiled_reference_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    fused_positive_byte_marginals_admission_body(&dre_core::gpu_device());
}

fn evidence_only_update(head:TripletDenoiser,device:&Device)->(TripletDenoiser,Option<Vec<f32>>){
    use burn::module::{Module,ModuleMapper};
    use burn::optim::GradientsParams;
    let (layout,plan)=layout(device);let (cache,context)=source(&head,&layout,&plan,device);
    let mut round=head.round(&plan,&plan.tensors(device),&cache,&context,&RelationDomains::all(&plan,3,2,device),
        &head.initial_state(&plan,2),None).unwrap();
    // Isolate the public tuple branch from the ordinary shared hidden-state loss.
    round.hidden=round.hidden.detach();
    let (start,end)=head.evidence_for_candidates(&cache,&context,&round,&[Some(draw(0,0,0.5)),Some(draw(2,1,0.5))],2);
    let loss=(log_softmax(start,2).slice([0..1,0..2,0..1]).mean()
        +log_softmax(end,2).slice([0..1,0..2,1..2]).mean()).neg()*0.1;
    let gradients=loss.backward();
    let recurrent=head.tuple_output.weight.val().grad(&gradients).map(|value|host(&value));
    let evidence=head.evidence_output.weight.val().grad(&gradients).expect("public evidence output has a live derivative");
    assert!(host(&evidence).iter().any(|value|value.abs()>1e-10));
    assert!(head.tuple_output.bias.as_ref().unwrap().val().grad(&gradients)
        .is_none_or(|value|host(&value).iter().all(|&value|value==0.0)));
    struct Step{gradients:GradientsParams}
    impl ModuleMapper for Step{
        fn map_float<const D:usize>(&mut self,param:Param<Tensor<D>>)->Param<Tensor<D>>{
            let gradient=self.gradients.get::<D>(param.id);
            param.map(|value|match gradient{Some(gradient)=>(value-gradient*0.2).detach().require_grad(),None=>value})
        }
    }
    let gradients=GradientsParams::from_grads(gradients,&head);
    (head.map(&mut Step{gradients}),recurrent)
}

#[test]
fn evidence_only_loss_does_not_train_recurrent_tuple_projection_cpu(){
    let device=Device::ndarray().autodiff();device.seed(883);
    let (_,gradient)=evidence_only_update(tiny_head(&device),&device);
    assert!(gradient.is_none_or(|values|values.iter().all(|&value|value==0.0)),
        "public evidence loss must not train the recurrent chosen-tuple output");
}

#[test]
fn evidence_only_update_preserves_closed_recurrent_input_cpu(){
    let device=Device::ndarray().autodiff();device.seed(883);
    let (head,_)=evidence_only_update(tiny_head(&device),&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);
    let initial=head.initial_state(&plan,2);let mut chosen=initial.clone();
    chosen.chosen=vec![Some(draw(0,0,0.5)),Some(draw(2,1,0.5))];
    let plain=head.round(&plan,&slots,&cache,&context,&domains,&initial,None).unwrap();
    let feedback=head.round(&plan,&slots,&cache,&context,&domains,&chosen,None).unwrap();
    close(&host(&feedback.hidden),&host(&plain.hidden),1e-7);
    close(&host(&feedback.relation_logits),&host(&plain.relation_logits),1e-7);
    for field in 0..4{close(&host(&feedback.token_logits[field]),&host(&plain.token_logits[field]),1e-7);}
}

#[test]
fn document_local_span_and_tuple_values_and_gradients_ignore_padding_and_packing_cpu(){
    let device=Device::ndarray().autodiff();device.seed(428);
    let mut head=tiny_head(&device);
    head.span_input.weight=Param::from_tensor(float((0..28).map(|i|(i as f32-9.0)*0.017).collect(),[14,2],&device));
    head.tuple_input.weight=Param::from_tensor(float((0..36).map(|i|(i as f32-15.0)*0.023).collect(),[18,2],&device));
    head.tuple_output.weight=Param::from_tensor(matrix(&[0.2,-0.1,0.3,0.4],2,2,&device));
    let encoder=crate::span_prior::SpanPriorConfig::new(2).with_source_hidden(2).with_scorer_width(4).with_width_embedding(2)
        .with_heads(1).with_head_dim(2).with_feedforward_hidden(4).init(&device);
    for h2 in [false,true]{
        let mut outputs=Vec::new();let mut derivatives=Vec::new();
        for (tokens,first) in [(2,0),(256,0),(256,3)]{
            let document=usize::from(first>0);
            let lengths=if first==0{vec![2]}else{vec![first,2]};
            let queries=if first==0{vec![1]}else{vec![0,1]};
            let layout=BatchLayout::new(DocumentLayout::packed(vec![lengths],tokens),&device);
            let plan=SlotPlan::queries(&layout.host,&[queries]).unwrap();
            let mut data=vec![0.0;tokens*2];data[first*2..(first+2)*2].copy_from_slice(&[-1.0,0.2,1.0,-0.3]);
            data[..first*2].fill(7.0);
            let features=float(data,[1,tokens,2],&device).require_grad();
            let mut documents=Vec::new();let preceding=vec![(0,1);first];
            if first>0{documents.push(crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"z",token_offsets:&preceding});}
            documents.push(crate::pointer::SourcePointerDocument{row:0,document,first_token:first,text:"aéx",token_offsets:&[(0,3),(3,4)]});
            let context=SourcePointerContext::new(&plan,features.clone(),&documents,head.pointer_head.none.val()).unwrap();
            let mut cache=head.prepare(features.clone(),features.clone(),&layout);
            if h2{cache.span_prior=Some((encoder.clone(),crate::span_prior::SpanPriorCache::from_source(context.h_final.clone(),&layout)));}
            let spans=[[0,0,first,first+1,1,1],[0,0,tokens,tokens,0,0]];
            assert_eq!(TripletDenoiser::token_coordinates(&context,0,0,[first,first+1,tokens]),[0.0,0.5,1.0]);
            let span=head.span_representations(&cache,&context,&spans);
            let mut candidate=draw(0,0,0.5);candidate.tokens=candidate.tokens.map(|token|token+first);
            // EMPTY ignores its unused addresses, including the physical NONE index.
            let empty=TripletCandidate{value:TripletValue::Empty,tokens:[tokens;4],byte_offsets:[0;4],probability:Some(0.5)};
            let slots=float(vec![0.2,-0.4],[1,1,2],&device).require_grad();
            let tuple=head.tuple_embeddings(&cache,&context,&slots,&[(0,candidate),(0,empty)],2);
            let projected=head.tuple_output.forward(tuple.clone());
            outputs.push([host(&span),host(&tuple),host(&projected)]);
            let gradients=(span.square().sum()+tuple.square().sum()+projected.square().sum()).backward();
            let source_gradient=host(&features.grad(&gradients).unwrap());
            assert!(source_gradient[..first*2].iter().chain(&source_gradient[(first+2)*2..]).all(|&value|value==0.0));
            derivatives.push(vec![source_gradient[first*2..(first+2)*2].to_vec(),host(&slots.grad(&gradients).unwrap()),
                host(&head.span_input.weight.val().grad(&gradients).unwrap()),host(&head.tuple_input.weight.val().grad(&gradients).unwrap()),
                host(&head.tuple_output.weight.val().grad(&gradients).unwrap())]);
        }
        for index in 1..3{
            for (actual,expected) in outputs[index].iter().zip(&outputs[0]){close(actual,expected,2e-5);}
            for (actual,expected) in derivatives[index].iter().zip(&derivatives[0]){close(actual,expected,3e-5);}
        }
    }
}

/// Independent tiny reference: enumerate RAW values, then ask the existing
/// union-event circuit scorer to sum all coherent token/byte aliases.
fn exhaustive_terminal_raw(round:&TripletRound,owner:usize)->Vec<(TripletValue,f64)> {
    let q=round.hidden.dims()[1];let row=owner/q;
    let document=round.context.slot_documents[row][owner%q].unwrap();
    let mut boundaries=std::collections::BTreeSet::new();
    for token in round.context.token_offsets[row].iter().flatten().filter(|t|t.document==document) {
        for &offset in &token.valid_offsets {boundaries.insert(token.start+offset);}
    }
    let spans:Vec<_>=boundaries.iter().flat_map(|&start|boundaries.iter().filter_map(move |&end|
        (start<end).then_some(RawSpan {start,end}))).filter(|span|
            round.context.span_endpoints(row,document,span.start,span.end).iter().any(|points|
                round.context.coherent_span(row,owner%q,points[0],points[1]).is_some())).collect();
    let mut candidates=vec![TripletValue::Empty];
    for relation in 0..round.relation_logits.dims()[2] {if relation!=round.no_relation {
        for &subject in &spans {for &object in &spans {candidates.push(TripletValue::Fact {subject,relation,object});}}
    }}
    let mut owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();let mut known=Vec::new();let mut bytes=Vec::new();
    for (group,&candidate) in candidates.iter().enumerate() {
        let mut aliases=std::collections::BTreeMap::<[i64;5],std::collections::BTreeSet<[usize;4]>>::new();
        match candidate {
            TripletValue::Empty=>{
                known.extend([true,false,false,false,false]);
                aliases.insert([round.no_relation as i64,0,0,0,0],Default::default());
            }
            TripletValue::Fact {subject,relation,object}=>{
                known.extend([true;5]);
                for s in round.context.span_endpoints(row,document,subject.start,subject.end) {
                    for o in round.context.span_endpoints(row,document,object.start,object.end) {
                        aliases.entry([relation as i64,s[0].token as i64,s[1].token as i64,o[0].token as i64,o[1].token as i64])
                            .or_default().insert([s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset]);
                    }
                }
            }
        }
        for (tokens,offsets) in aliases {owners.push(owner as i64);values.extend(tokens);groups.push(group as i64);bytes.push(offsets.into_iter().collect());}
    }
    let gold=JointGoldEvents::from_host(owners,values,groups,known,candidates.len(),&round.hidden.device());
    let nll=host(&round.raw_event_nll(&gold,&bytes));
    candidates.into_iter().zip(nll.into_iter().map(|n|(-f64::from(n)).exp())).collect()
}
fn assert_positive_proposal_exhaustive(round:&TripletRound,chosen:&[Option<TripletCandidate>]) {
    for (owner,chosen) in chosen.iter().enumerate() {
        if round.context.slot_documents[owner/round.hidden.dims()[1]][owner%round.hidden.dims()[1]].is_none() {
            assert!(chosen.is_none());continue;
        }
        let reference=exhaustive_terminal_raw(round,owner);
        let best=reference[1..].iter().map(|(_,p)|*p).fold(0.0,f64::max);
        if best==0.0{assert!(chosen.is_none(),"no coherent supported positive proposal");continue;}
        let chosen=chosen.expect("supported positive mode");
        assert!(matches!(chosen.value,TripletValue::Fact {..}));
        let actual=reference.iter().find(|(value,_)|*value==chosen.value).unwrap().1;
        assert!((actual-best).abs()<2e-5*best.max(1e-10),"selected {:?}: {actual}, exhaustive {best}",chosen.value);
        assert!((chosen.probability.unwrap()-actual).abs()<2e-5*actual.max(1e-10),"probability must match existing raw_event_nll");
        if let TripletValue::Fact {subject,object,..}=chosen.value {
            let row=owner/round.hidden.dims()[1];let query=owner%round.hidden.dims()[1];
            for (role,span) in [subject,object].into_iter().enumerate() {
                assert_eq!(round.context.coherent_span(row,query,
                    PointerEndpoint {token:chosen.tokens[role*2],byte_offset:chosen.byte_offsets[role*2]},
                    PointerEndpoint {token:chosen.tokens[role*2+1],byte_offset:chosen.byte_offsets[role*2+1]}),Some((span.start,span.end)));
            }
        }
    }
}

#[test]
fn exact_positive_proposal_matches_exhaustive_overlapping_utf8_aliases_cpu() {
    let device=Device::ndarray();device.seed(2301);let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,80.0,-30.0],&device)));
    let (layout,plan)=layout(&device);let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(1,4)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,2])],3,2,&device).unwrap();
    let state=head.initial_state(&plan,2);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&state,None).unwrap();
    let chosen=round.exact_positive_candidates().unwrap();
    assert_positive_proposal_exhaustive(&round,&chosen);
    assert!(chosen.iter().all(|c|matches!(c.unwrap().value,TripletValue::Fact {relation:0,..})));
    assert_eq!(context.span_endpoints(0,0,1,3).len(),3,"one of four overlapping endpoint pairs is incoherent");
    assert!(context.endpoints(0,0,2).is_empty(),"interior UTF8 byte must never become an endpoint");
}

#[test]
fn final_pool_retains_positive_mode_below_empty_and_samples_fresh_draws_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([19.0f32.ln(),-80.0,0.0],&device)));
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);state.round=TRIPLET_ROUNDS-1;
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    round.token_logits=std::array::from_fn(|_|float(vec![0.0,0.0,f32::NEG_INFINITY].repeat(2),[1,2,3],&device));
    round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,2,2],&device));
    let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,2],&device),&round.supplied);
    round.circuit=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,2,2,2],&device))
        .weighted(&std::array::from_fn(|_|None),2);
    let reference=exhaustive_terminal_raw(&round,0);
    assert!(reference[1..].iter().map(|(_,p)|p).sum::<f64>()>reference[0].1);
    assert!(reference[1..].iter().all(|(_,p)|*p<reference[0].1),
        "every individual positive is below EMPTY, but their coherent union wins");
    let feedback=head.finish(&round,&context,&mut state,991).unwrap();
    assert_eq!(feedback.total_draws,2*TRIPLET_DRAWS);
    assert!(state.previous_marginals.is_none(),"final proposals do not compute unused feedback");
    assert_eq!(state.round,TRIPLET_ROUNDS);
    let mode=round.exact_positive_candidates().unwrap();
    assert_positive_proposal_exhaustive(&round,&mode);
    for (owner,pool) in state.candidates.iter().enumerate(){
        assert_eq!(pool[0].value,TripletValue::Empty);
        assert!(pool.iter().any(|candidate|candidate.value==mode[owner].unwrap().value));
        assert!(pool.len()<=TRIPLET_DRAWS+2);
        assert!(pool.windows(2).all(|pair|pair[0].value<pair[1].value));
    }
    let records:Vec<_>=state.candidates.iter().enumerate().flat_map(|(owner,pool)|pool.iter().map(move |candidate|(owner,*candidate))).collect();
    assert!(host(&head.score_candidates(&cache,&context,&round.hidden,&records,2)).iter().all(|&score|score==0.0),
        "zero-initialized scalar head does not reproduce positive-mass branch selection");
}

#[test]
fn exact_positive_proposal_mixture_winner_is_neither_component_winner_cpu() {
    let device=Device::ndarray();let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_labels(4).with_circuit_states(2).init(&device);
    head.joint_circuit.relation_table=Param::from_tensor(matrix(&[0.51f32.ln(),0.01f32.ln(),0.01f32.ln(),0.51f32.ln(),
        0.48f32.ln(),0.48f32.ln(),-30.0,-30.0],4,2,&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[1],1),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let features=Tensor::zeros([1,1,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"x",token_offsets:&[(0,1)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,3);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,4,3,&device),&state,None).unwrap();
    round.relation_logits=Tensor::zeros([1,1,4],&device);
    round.token_logits=std::array::from_fn(|_|float(vec![0.0,f32::NEG_INFINITY],[1,1,2],&device));
    round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,1,2],&device));
    let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,1],&device),&round.supplied);
    round.circuit=call.with_document_root(Tensor::zeros([1,1,2],&device),
        float(vec![20.0,-20.0,-20.0,20.0],[1,1,2,2],&device)).weighted(&std::array::from_fn(|_|None),3);
    let chosen=round.exact_positive_candidates().unwrap();
    assert!(matches!(chosen[0].unwrap().value,TripletValue::Fact {relation:2,..}),
        "each component favors 0 or 1, but summed latent mass favors 2");
    assert_positive_proposal_exhaustive(&round,&chosen);
}

#[test]
fn exact_positive_proposal_supplied_alias_inventory_and_shared_root_conditioning_match_exhaustive_cpu() {
    let device=Device::ndarray();device.seed(781);let mut head=tiny_head(&device);
    trainable_root_fixture(&mut head,&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let spans=vec![vec![vec![[0,0,0,1],[0,1,0,0],[1,1,0,1]]]];
    for supplied in [None,Some(spans.as_slice())] {
        let state=head.initial_state(&plan,2);
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,supplied).unwrap();
        round.supplied=CircuitEvidence::from_host(vec![0,0,0,0,0,1,1,0,0,0],
            vec![false,false,false,false,false,true,true,false,false,false],1,2,&device);
        let known_before=round.supplied.known.to_data();
        let chosen=round.exact_positive_candidates().unwrap();assert_positive_proposal_exhaustive(&round,&chosen);
        assert_eq!(chosen[1].unwrap().tokens[0],1,"canonical aliases must respect the known token field");
        assert_eq!(round.supplied.known.to_data(),known_before,"unknown partial annotation fields remain unknown");
        if supplied.is_some() {for candidate in chosen.iter().flatten() {
            if let TripletValue::Fact {subject,object,..}=candidate.value {
                for span in [subject,object] {assert!([(0,1),(0,3),(3,4)].contains(&(span.start,span.end)));}
            }
        }}
    }
}

#[test]
fn exact_positive_proposal_packed_documents_padding_and_uncovered_gaps_match_exhaustive_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,-80.0,-30.0],&device)));
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![3,3],vec![3]],8),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![0,1],vec![2]]).unwrap();
    let features=Tensor::zeros([2,8,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"z",token_offsets:&[(0,1);3]},
        crate::pointer::SourcePointerDocument {row:0,document:1,first_token:3,text:"a é",token_offsets:&[(0,1),(0,1),(2,4)]},
        crate::pointer::SourcePointerDocument {row:1,document:0,first_token:0,text:"a é",token_offsets:&[(0,1),(0,1),(2,4)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,2);
    let domains=RelationDomains::all(&plan,3,2,&device);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&state,None).unwrap();
    let chosen=round.exact_positive_candidates().unwrap();assert_positive_proposal_exhaustive(&round,&chosen);
    assert!(chosen[1].is_none(),"physical padding has no proposal");
    for (owner,candidate) in chosen.iter().enumerate() {if let Some(candidate)=candidate {
        if let TripletValue::Fact {subject,object,..}=candidate.value {
            for span in [subject,object] {assert_ne!((span.start,span.end),(1,2),"uncovered source gap is not a coherent mention");}
            if owner==0 {assert!(candidate.tokens.iter().all(|&token|(3..6).contains(&token)));}
            else {assert!(candidate.tokens.iter().all(|&token|token<3));}
        }
    }}
}

#[test]
fn exact_positive_proposal_concentrated_late_boundary_and_supplied_alias_sum_match_exhaustive_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();let features=Tensor::zeros([1,3,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(0,1),(1,2)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,2);
    let inventory=vec![vec![vec![[0,0,0,1],[0,1,0,1],[1,1,0,1],[2,2,0,1]]]];
    for supplied in [false,true] {
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        round.relation_logits=float(vec![0.0,-80.0,-40.0],[1,1,3],&device);
        let logits=if supplied {vec![0.28f32.ln(),0.28f32.ln(),0.44f32.ln(),f32::NEG_INFINITY]}
            else {vec![-40.0,-20.0,0.0,f32::NEG_INFINITY]};
        round.token_logits=std::array::from_fn(|_|float(logits.clone(),[1,1,4],&device));
        round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,1,2],&device));
        if supplied {round.supplied_spans=Some(round.prepare_supplied_spans(&inventory,2).unwrap());}
        let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
            &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,1],&device),&round.supplied);
        round.circuit=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2,2],&device))
            .weighted(&std::array::from_fn(|_|None),2).with_supplied_spans(round.supplied_spans.clone());
        let chosen=round.exact_positive_candidates().unwrap();assert_positive_proposal_exhaustive(&round,&chosen);
        let span=if supplied {RawSpan {start:0,end:1}}else{RawSpan {start:1,end:2}};
        assert_eq!(chosen[0].unwrap().value,TripletValue::Fact {subject:span,relation:0,object:span},
            "supplied aliases must sum, while concentrated late endpoints remain discoverable");
    }
}

#[test]
fn exact_positive_proposal_rejects_incoherent_none_roles_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([19.0f32.ln(),-80.0,0.0],&device)));
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let state=head.initial_state(&plan,2);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    round.supplied=CircuitEvidence::from_host([vec![0],vec![context.none as i64;4]].concat().repeat(2),
        [false,true,true,true,true].repeat(2),1,2,&device);
    let (relation,_)=round.prepared().conditional_log_marginals(false);
    assert!(host(&relation.exp())[0]>0.9,"relation-positive mass exists only on invalid NONE roles");
    let chosen=round.exact_positive_candidates().unwrap();
    assert!(chosen.iter().all(Option::is_none));
    assert_positive_proposal_exhaustive(&round,&chosen);
}

#[test]
fn exact_positive_proposal_is_retained_when_positive_and_empty_have_equal_mass_cpu() {
    let device=Device::ndarray();let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_labels(2).with_circuit_states(1).init(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([2,1],&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,1],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();let features=Tensor::zeros([1,3,2],&device);
    // Deterministic byte endpoints, with an intervening covered interval:
    // empty token covers do not themselves make the raw span incoherent.
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"x",token_offsets:&[(0,0),(0,1),(1,1)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,1);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,2,1,&device),&state,None).unwrap();
    round.relation_logits=Tensor::zeros([1,1,2],&device);
    round.token_logits=std::array::from_fn(|field|float((0..4).map(|token|
        if token==if field%2==0 {0}else{2} {0.0}else{f32::NEG_INFINITY}).collect(),[1,1,4],&device));
    round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,1,2],&device));
    round.supplied_spans=Some(round.prepare_supplied_spans(&[vec![vec![[0,2,0,0]]]],1).unwrap());
    let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,1],&device),&round.supplied);
    round.circuit=call.with_document_root(Tensor::zeros([1,1,1],&device),Tensor::zeros([1,1,1,1],&device))
        .weighted(&std::array::from_fn(|_|None),1).with_supplied_spans(round.supplied_spans.clone());
    let reference=exhaustive_terminal_raw(&round,0);
    assert!((reference[0].1-reference[1].1).abs()<1e-6);
    let chosen=round.exact_positive_candidates().unwrap();
    assert_eq!(chosen[0].unwrap().value,reference[1].0);
    assert_positive_proposal_exhaustive(&round,&chosen);
}

#[test]
fn exact_positive_proposal_duplicate_supplied_spans_preserve_raw_probability_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[1],1),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();let features=Tensor::zeros([1,1,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"x",token_offsets:&[(0,1)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,2);
    let mut proposals=Vec::new();
    for copies in [1,2,3] {
        let inventory=vec![vec![vec![[0,0,0,1];copies]]];
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        round.relation_logits=float(vec![8.0f32.ln(),-80.0,0.0],[1,1,3],&device);
        round.token_logits=std::array::from_fn(|_|float(vec![0.0,f32::NEG_INFINITY],[1,1,2],&device));
        round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,1,2],&device));
        round.supplied_spans=Some(round.prepare_supplied_spans(&inventory,2).unwrap());
        let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
            &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,1],&device),&round.supplied);
        round.circuit=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2,2],&device))
            .weighted(&std::array::from_fn(|_|None),2).with_supplied_spans(round.supplied_spans.clone());
        let chosen=round.exact_positive_candidates().unwrap();
        assert_positive_proposal_exhaustive(&round,&chosen);
        proposals.push(chosen[0].unwrap());
    }
    for proposal in &proposals[1..]{
        assert_eq!(proposal.value,proposals[0].value);
        assert!((proposal.probability.unwrap()-proposals[0].probability.unwrap()).abs()<1e-6);
    }
}

#[test]
fn exact_positive_proposal_nonfinite_byte_factors_fail_cpu() {
    let device=Device::ndarray();let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    for invalid in [f32::NAN,f32::INFINITY] {
        let mut state=head.initial_state(&plan,2);state.round=TRIPLET_ROUNDS-1;
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        round.byte_queries[0]=Tensor::full([1,2,2],invalid,&device);
        assert!(round.exact_positive_candidates().is_err(),"nonfinite active byte probabilities must not be converted to a missing proposal");
    }
}

#[test]
fn exact_positive_proposal_uniform_alias_ties_and_nonmonotone_supplied_support_match_exhaustive_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[5],5),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();let features=Tensor::zeros([1,5,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"xxxxx",token_offsets:&[(0,1),(1,2),(2,3),(3,4),(4,5)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,2);
    for supplied in [false,true] {
        let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
        round.relation_logits=float(vec![0.0,0.0,-80.0].repeat(2),[1,2,3],&device);
        round.token_logits=std::array::from_fn(|_|float(vec![0.0,0.0,0.0,0.0,0.0,f32::NEG_INFINITY].repeat(2),[1,2,6],&device));
        round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,2,2],&device));
        if supplied {
            // The later start has two supplied end aliases. An earlier start
            // with the same emission cannot replace it under this inventory.
            round.supplied_spans=Some(round.prepare_supplied_spans(
                &[vec![vec![[1,1,0,1],[3,3,0,1],[3,4,0,0]]]],2).unwrap());
        }
        let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
            &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,2],&device),&round.supplied);
        round.circuit=call.with_document_root(Tensor::zeros([1,1,DOCUMENT_STATES],&device),Tensor::zeros([1,2,DOCUMENT_STATES,2],&device))
            .weighted(&std::array::from_fn(|_|None),2).with_supplied_spans(round.supplied_spans.clone());
        let chosen=round.exact_positive_candidates().unwrap();assert_positive_proposal_exhaustive(&round,&chosen);
        let span=if supplied {RawSpan {start:3,end:4}}else{RawSpan {start:1,end:2}};
        for candidate in chosen.iter().flatten() {
            assert_eq!(candidate.value,TripletValue::Fact {subject:span,relation:0,object:span},
                "symbolic reuse must retain the exact lexicographic positive mode and supplied coupling");
        }
    }
}

/// Real one-state circuit with one deterministic coherent RAW positive. Neural
/// potentials, learned tables and evidence stay separate inputs to the scorer.
fn terminal_compensated_relation_fixture(relation:[f32;2],table:[f32;2],weight:Option<[f32;2]>)->TripletRound {
    let device=Device::ndarray();let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_labels(2).with_circuit_states(1).init(&device);
    head.joint_circuit.relation_table=Param::from_tensor(matrix(&table,2,1,&device));
    for endpoint in &mut head.joint_circuit.endpoints {endpoint.weight=Param::from_tensor(Tensor::zeros([2,1],&device));}
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();let features=Tensor::zeros([1,3,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"x",token_offsets:&[(0,0),(0,1),(1,1)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);let state=head.initial_state(&plan,1);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,2,1,&device),&state,None).unwrap();
    round.relation_logits=float(relation.to_vec(),[1,1,2],&device);
    round.token_logits=std::array::from_fn(|field|float((0..4).map(|token|
        if token==if field%2==0 {0}else{2} {0.0}else{f32::NEG_INFINITY}).collect(),[1,1,4],&device));
    round.byte_queries=std::array::from_fn(|_|Tensor::zeros([1,1,2],&device));
    round.supplied_spans=Some(round.prepare_supplied_spans(&[vec![vec![[0,2,0,0]]]],1).unwrap());
    let call=head.joint_circuit.call(round.hidden.clone(),round.relation_logits.clone(),&round.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&Tensor::ones([1,1],&device),&round.supplied);
    let weights=std::array::from_fn(|field|if field==0 {weight.map(|value|float(value.to_vec(),[1,1,2],&device))}else{None});
    round.circuit=call.with_document_root(Tensor::zeros([1,1,1],&device),Tensor::zeros([1,1,1,1],&device))
        .weighted(&weights,1).with_supplied_spans(round.supplied_spans.clone());
    round
}

fn assert_terminal_compensated_relation_ratio(round:&TripletRound)->TripletCandidate {
    let reference=exhaustive_terminal_raw(round,0);
    assert_eq!(reference.len(),2,"one coherent positive and EMPTY");
    assert!((reference[1].1/reference[0].1-std::f64::consts::E).abs()<2e-5,
        "the existing compensated raw_event_nll scorer must retain the one-log-unit positive advantage");
    assert!((reference[0].1+reference[1].1-1.0).abs()<2e-6);
    let candidate=round.exact_positive_candidates().unwrap()[0].unwrap();
    assert_eq!(candidate.value,reference[1].0,
        "positive proposal preserves raw probability under common log-score shifts");
    assert!((candidate.probability.unwrap()-reference[1].1).abs()<2e-6);
    candidate
}

#[test]
fn exact_positive_proposal_relation_evidence_is_invariant_to_huge_common_neural_offset_cpu() {
    let large=2.0f32.powi(60);let mut baseline=None;
    for (neural,table) in [([0.0;2],[0.0;2]),([large;2],[0.0;2]),([large;2],[-large;2])] {
        let round=terminal_compensated_relation_fixture(neural,table,Some([0.0,-1.0]));
        let candidate=assert_terminal_compensated_relation_ratio(&round);
        if let Some(previous)=baseline {assert_eq!(candidate.value,previous);}
        else {baseline=Some(candidate.value);}
    }
}

#[test]
fn exact_positive_proposal_small_relation_table_is_invariant_to_huge_common_neural_offset_cpu() {
    for common in [0.0,2.0f32.powi(60)] {
        let round=terminal_compensated_relation_fixture([common;2],[0.0,-1.0],None);
        assert_terminal_compensated_relation_ratio(&round);
    }
}

#[test]
fn exact_positive_proposal_small_neural_relation_is_invariant_to_huge_common_table_offset_cpu() {
    for common in [0.0,2.0f32.powi(60)] {
        let round=terminal_compensated_relation_fixture([0.0,-1.0],[common;2],None);
        assert_terminal_compensated_relation_ratio(&round);
    }
}

#[test]
fn exact_positive_proposal_rare_known_relation_preserves_table_residual_through_conditioning_offset_cpu() {
    for rare in [0.0,-2.0f32.powi(60)] {
        let mut round=terminal_compensated_relation_fixture([rare,0.0],[-1.0,0.0],None);
        let device=round.hidden.device();
        round.supplied=CircuitEvidence::from_host(vec![0;5],vec![true,false,false,false,false],1,1,&device);
        let known_before=round.supplied.known.to_data();
        let reference=exhaustive_terminal_raw(&round,0);
        assert!(reference[0].1<1e-12);
        assert!((reference[1].1-1.0).abs()<2e-6,"conditioning on the sole positive leaves raw probability one");
        let candidate=round.exact_positive_candidates().unwrap()[0].unwrap();
        assert_eq!(candidate.value,reference[1].0);
        assert!((candidate.probability.unwrap()-reference[1].1).abs()<2e-6,
            "a common rare-evidence offset must cancel before the small table residual is rounded");
        assert_eq!(round.supplied.known.to_data(),known_before);
    }
}

#[test]
fn shared_candidate_scorer_matches_tuple_projection_values_and_gradients_across_tiles_cpu(){
    let device=Device::ndarray().autodiff();device.seed(4321);let mut head=tiny_head(&device);
    head.scoring_output.weight=Param::from_tensor(matrix(&[0.7,-0.3],2,1,&device));
    head.scoring_output.bias=Some(Param::from_tensor(float(vec![0.2],[1],&device)));
    let (layout,plan)=layout(&device);
    let empty=TripletCandidate {value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.9)};
    let records:Vec<_>=(0..515).map(|index|(index%2,match index%4{
        0=>empty,1=>draw(0,0,0.01),2=>draw(1,1,0.99),_=>draw(2,0,0.4),
    })).collect();
    let mut values=Vec::new();let mut derivatives=Vec::new();
    for factored in [false,true]{
        let (cache,mut context)=source(&head,&layout,&plan,&device);
        context.values=context.values.detach().require_grad();
        let hidden=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device).require_grad();
        let scores=if factored{head.score_candidates(&cache,&context,&hidden,&records,2)}else{
            head.scoring_output.forward(head.tuple_embeddings(&cache,&context,&hidden,&records,2)).reshape([records.len()])
        };
        values.push(host(&scores));
        let gradients=scores.square().mean().backward();
        derivatives.push(vec![
            host(&head.scoring_output.weight.val().grad(&gradients).unwrap()),
            host(&head.tuple_input.weight.val().grad(&gradients).unwrap()),
            host(&head.span_input.weight.val().grad(&gradients).unwrap()),
            host(&head.relation_labels.val().grad(&gradients).unwrap()),
            host(&hidden.grad(&gradients).unwrap()),
            host(&context.values.grad(&gradients).unwrap()),
        ]);
    }
    close(&values[0],&values[1],3e-5);
    for (reference,actual) in derivatives[0].iter().zip(&derivatives[1]){close(actual,reference,8e-5);}
}

#[test]
fn shared_candidate_scorer_changes_tuple_choice_without_probability_bypass_cpu(){
    let device=Device::ndarray();let mut head=tiny_head(&device);
    let mut weight=vec![0.0;18*2];weight[2*2]=1.0;
    head.tuple_input.weight=Param::from_tensor(matrix(&weight,18,2,&device));
    head.tuple_input.bias=Some(Param::from_tensor(Tensor::zeros([2],&device)));
    head.relation_labels=Param::from_tensor(matrix(&[1.0,0.0,-1.0,0.0,0.0,0.0],3,2,&device));
    head.scoring_output.bias=Some(Param::from_tensor(Tensor::zeros([1],&device)));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let hidden=Tensor::zeros([1,2,2],&device);
    let empty=TripletCandidate {value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.5)};
    let records=[(0,empty),(0,draw(0,0,0.01)),(0,draw(0,1,0.99))];
    head.scoring_output.weight=Param::from_tensor(matrix(&[1.0,0.0],2,1,&device));
    let first=host(&head.score_candidates(&cache,&context,&hidden,&records,2));
    assert!(first[1]>first[0]&&first[0]>first[2],"learned tuple score can favor the low-probability fact");
    head.scoring_output.weight=Param::from_tensor(matrix(&[-1.0,0.0],2,1,&device));
    let second=host(&head.score_candidates(&cache,&context,&hidden,&records,2));
    assert!(second[2]>second[0]&&second[0]>second[1]);
    let mut changed=records;for (_,candidate) in &mut changed{candidate.probability=candidate.probability.map(|probability|1.0-probability);}
    assert_eq!(second,host(&head.score_candidates(&cache,&context,&hidden,&changed,2)));
}

#[test]
fn zero_initialized_shared_candidate_output_receives_supervised_gradient_cpu(){
    let device=Device::ndarray().autodiff();device.seed(911);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let hidden=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device);
    let state=head.initial_state(&plan,2);let before=state.candidates.clone();
    let training_only_gold=[(0,draw(1,1,0.0))];
    let score=head.score_candidates(&cache,&context,&hidden,&training_only_gold,2);
    assert_eq!(host(&score),vec![0.0]);
    let gradients=score.neg().sum().backward();
    assert!(host(&head.scoring_output.weight.val().grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-7));
    assert_eq!(host(&head.scoring_output.bias.as_ref().unwrap().val().grad(&gradients).unwrap()),vec![-1.0]);
    assert_eq!(state.candidates,before,"training-only gold scoring cannot mutate inference history");
}

#[test]
fn ten_round_candidate_history_keeps_nonselected_raw_alternatives_cpu(){
    let device=Device::ndarray();device.seed(113);let head=tiny_head(&device);
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let domains=RelationDomains::all(&plan,3,2,&device);let mut state=head.initial_state(&plan,2);
    let mut alternative_seen=false;
    for index in 0..TRIPLET_ROUNDS{
        let before=state.candidates.clone();
        let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&state,None).unwrap();
        let report=if index+1==TRIPLET_ROUNDS{head.finish(&round,&context,&mut state,777).unwrap()}
            else{head.advance(&round,&context,&mut state,777,index).unwrap()};
        assert_eq!(report.total_draws,2*TRIPLET_DRAWS);
        for owner in 0..2{
            let pool=&state.candidates[owner];
            for candidate in &before[owner]{assert!(pool.iter().any(|retained|retained.value==candidate.value));}
            assert_eq!(pool[0].value,TripletValue::Empty);
            assert!(pool.windows(2).all(|pair|pair[0].value<pair[1].value));
            assert!(pool.len()<=1+(index+1)*TRIPLET_DRAWS+usize::from(index+1==TRIPLET_ROUNDS));
            assert!(pool.iter().all(|candidate|candidate.probability.is_none()),"retained alternatives are not contracted");
            alternative_seen|=pool.iter().any(|candidate|candidate.value!=TripletValue::Empty&&state.chosen[owner].is_none_or(|chosen|chosen.value!=candidate.value));
        }
    }
    assert!(alternative_seen,"history must include valid alternatives beyond the first stochastic feedback tuple");
}

#[test]
fn shared_candidate_scorer_is_identical_for_raw_equivalent_pointer_aliases_cpu(){
    let device=Device::ndarray();device.seed(88);let mut head=tiny_head(&device);
    head.scoring_output.weight=Param::from_tensor(matrix(&[0.7,-0.3],2,1,&device));
    let (layout,plan)=layout(&device);let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(1,4)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let hidden=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device);
    let subject=RawSpan {start:1,end:3};let object=RawSpan {start:3,end:4};
    let mut records=Vec::new();
    for s in context.span_endpoints(0,0,subject.start,subject.end){
        for o in context.span_endpoints(0,0,object.start,object.end){
            records.push((0,TripletCandidate {value:TripletValue::Fact {subject,relation:1,object},
                tokens:[s[0].token,s[1].token,o[0].token,o[1].token],
                byte_offsets:[s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset],probability:Some(0.4)}));
        }
    }
    assert!(records.len()>1);
    let scores=host(&head.score_candidates(&cache,&context,&hidden,&records,2));
    assert!(scores.iter().all(|score|*score==scores[0]),"raw aliases must not change shared score geometry");
    let original=host(&head.scoring_output.forward(head.tuple_embeddings(&cache,&context,&hidden,&records,2)).reshape([records.len()]));
    close(&scores,&original,2e-5);
    let mut state=head.initial_state(&plan,2);
    for &(owner,candidate) in &records{state.retain_candidate(owner,candidate);}
    assert_eq!(state.candidates[0].len(),2,"one raw fact plus EMPTY despite multiple pointer aliases");
}

#[test]
fn all_empty_shared_candidate_scores_keep_explicit_zero_span_adjoints_cpu(){
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);
    head.scoring_output.weight=Param::from_tensor(matrix(&[0.7,-0.3],2,1,&device));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let empty=TripletCandidate {value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:Some(0.5)};
    let hidden=float(vec![0.2,0.5,-0.7,0.1],[1,2,2],&device);
    let gradients=head.score_candidates(&cache,&context,&hidden,&[(0,empty),(1,empty)],2).sum().backward();
    let weight=head.span_input.weight.val().grad(&gradients).expect("preserve explicit zero span weight adjoint");
    let bias=head.span_input.bias.as_ref().unwrap().val().grad(&gradients).expect("preserve explicit zero span bias adjoint");
    assert!(host(&weight).iter().all(|&value|value==0.0));assert!(host(&bias).iter().all(|&value|value==0.0));
}

#[test]
fn selected_feedback_probabilities_match_full_pool_without_evaluating_history_cpu(){
    let device=Device::ndarray();device.seed(706);let mut head=tiny_head(&device);
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(float(vec![0.0,0.0,f32::NEG_INFINITY],[3],&device)));
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    for endpoint in &mut head.joint_circuit.endpoints{endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));}
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let domains=RelationDomains::all(&plan,3,2,&device);let mut state=head.initial_state(&plan,2);
    // One coherent supplied role and equal positive relation emissions give
    // two distinct raw facts with equal conditional mass. EMPTY has no support,
    // so sixteen strata must exercise both facts without seed search.
    let inventory=vec![vec![vec![[0,0,0,1]]]];
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&state,Some(&inventory)).unwrap();
    let sampling=round.without_autodiff();let seed=932;
    let roots=float(vec![indexed_uniform(seed,state.document_keys[0][0],0,0,0,0)],[1,1],&device);
    let uniforms=float((0..2).flat_map(|owner|(0..5).map({
        let state=&state;
        move |field|indexed_uniform(seed,state.document_keys[0][0],0,state.logical_ids[owner],0,field+1)
    })).collect(),[1,2,5],&device);
    let draws=sampling.prepared().sample_stratified(&roots,&uniforms,TRIPLET_DRAWS);
    let (coordinates,valid,indices)=read_draws(&draws).unwrap();
    let indices=indices.expect("exact supplied-span sample identities");
    let mut expected:Vec<std::collections::BTreeSet<_>>=(0..2).map(|_|[TripletValue::Empty].into_iter().collect()).collect();
    let mut first=[None;2];
    for owner in 0..2{for draw in owner*TRIPLET_DRAWS..(owner+1)*TRIPLET_DRAWS{
        if !valid[draw]{continue;}
        let relation=coordinates[draw*5] as usize;
        let value=if relation==2{TripletValue::Empty}else{
            let span=|role:usize|{
                let address=inventory[0][0][indices[draw*2+role] as usize];
                let raw=context.coherent_span(0,owner,
                    PointerEndpoint {token:address[0],byte_offset:address[2]},
                    PointerEndpoint {token:address[1],byte_offset:address[3]}).unwrap();
                RawSpan {start:raw.0,end:raw.1}
            };
            TripletValue::Fact {subject:span(0),relation,object:span(1)}
        };
        expected[owner].insert(value);
        if first[owner].is_none(){first[owner]=Some(value);}
    }}
    let report=head.advance(&round,&context,&mut state,seed,0).unwrap();
    assert_eq!(report.total_draws,2*TRIPLET_DRAWS);
    for owner in 0..2{
        assert_eq!(state.chosen[owner].map(|candidate|candidate.value),first[owner]);
        assert_eq!(state.candidates[owner].iter().map(|candidate|candidate.value).collect::<std::collections::BTreeSet<_>>(),expected[owner],
            "every valid draw remains available, including nonselected alternatives");
        assert!(state.candidates[owner].iter().all(|candidate|candidate.probability.is_none()));
    }
    assert!(expected.iter().any(|pool|pool.len()>2),"fixture includes multiple positive alternatives");
    // Reference deliberately contracts every retained option, reproducing the
    // previous expensive path while comparing only the actual feedback tuples.
    let mut reference=state.candidates.iter().enumerate().flat_map(|(owner,pool)|pool.iter().map(move |candidate|(owner,*candidate))).collect::<Vec<_>>();
    sampling.candidate_probabilities(&mut reference).unwrap();
    let mut reference_state=state.clone();
    for owner in 0..2{
        let selected=state.chosen[owner].unwrap();
        let candidate=reference.iter().find(|(query,candidate)|*query==owner&&candidate.value==selected.value).unwrap().1;
        let actual=selected.probability.expect("selected feedback has exact probability");
        let expected=candidate.probability.unwrap();
        assert!(actual.is_finite()&&(0.0..=1.0).contains(&actual));
        assert!((actual-expected).abs()<3e-6);
        reference_state.chosen[owner]=Some(candidate);
    }
    let actual=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&state,Some(&inventory)).unwrap();
    let expected=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&reference_state,Some(&inventory)).unwrap();
    close(&host(&actual.hidden),&host(&expected.hidden),3e-6);
    close(&host(&actual.feedback_strengths),&host(&expected.feedback_strengths),3e-6);
}
