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
    TripletCandidate {value:TripletValue::Fact {subject,relation,object:RawSpan {start:3,end:4}}, tokens,byte_offsets,probability}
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
fn learned_repeat_levels_start_at_thirds_are_monotone_and_third_can_decrease_cpu() {
    let device=Device::ndarray().autodiff();let mut head=tiny_head(&device);
    let initial=host(&head.repeat_levels());
    for values in initial.chunks_exact(3) {close(values,&[1.0/3.0,2.0/3.0,1.0],1e-6);}
    let raw=head.repeat_increments_raw.val();
    let gradients=head.repeat_levels().slice([0..1,2..3]).sum().backward();
    let derivative=raw.grad(&gradients).expect("third level has left derivative at one");
    assert!(host(&derivative)[..3].iter().all(|value|*value>0.0));
    head.repeat_increments_raw=Param::from_tensor((raw-derivative*0.2).detach().require_grad());
    let learned=host(&head.repeat_levels());
    assert!(learned[2]<0.999&&learned[2]>=learned[1]&&learned[1]>=learned[0]&&learned[0]>0.0);
    let (_,plan)=layout(&device);let mut state=head.initial_state(&plan,2);
    let a=draw(0,0,0.5);observe(&mut state,0,a,8);
    let levels=host(&head.levels_for_state(&state,1,2,&device));assert!((levels[0]-learned[2]).abs()<1e-6);
    state.continuous[0].observe(Some(&draw(0,1,0.5)),2);
    assert_eq!(state.continuous[0].repeats[0],1);
    assert_eq!(state.continuous[0].repeats[5],9); // Same raw endpoint did not reset.
    state.continuous[0].observe(Some(&draw(1,1,0.5)),2);
    assert_eq!(state.continuous[0].repeats[1],1);assert_eq!(state.continuous[0].repeats[5],1);
}

#[test]
fn exact_known_fields_have_zero_predicted_level_and_no_extra_weight_cpu() {
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);let mut state=head.initial_state(&plan,2);
    observe(&mut state,0,draw(1,1,0.7),3);state.continuous[0].exact_known.fill(true);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    assert!(host(&round.feedback_levels).iter().all(|value|*value==0.0));
    assert!(round.feedback_weights(&state,3).unwrap().iter().all(Option::is_none));
    for field in 0..4 {assert!(host(&round.byte_log_weights(field,&[(0,0),(0,1)])).iter().all(|value|*value==0.0));}
}

#[test]
fn negative_unbounded_offsets_switch_off_likelihoods_without_removing_support_cpu() {
    let device=Device::ndarray();let mut head=tiny_head(&device);
    head.feedback_strength_offset=Param::from_tensor(Tensor::full([9],-80.0,&device));
    let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
    let mut state=head.initial_state(&plan,2);observe(&mut state,0,draw(1,1,0.7),3);
    let mut round=head.round(&plan,&plan.tensors(&device),&cache,&context,&RelationDomains::all(&plan,3,2,&device),&state,None).unwrap();
    for field in round.feedback_weights(&state,3).unwrap().iter().flatten() {
        assert!(host(field).iter().all(|value|value.is_finite()&&value.abs()<2e-6));
    }
    for field in 0..4 {for token in 0..2 {
        assert!(host(&round.byte_log_weights(field,&[(0,token)])).iter().all(|value|value.abs()<2e-6));
        let values=host(&round.byte_log_distribution(0,field,token));
        for (offset,value) in values.into_iter().enumerate() {
            if context.token_offsets[0][token].as_ref().unwrap().valid_offsets.contains(&offset){assert!(value.is_finite());}
            else{assert_eq!(value,f32::NEG_INFINITY);}
        }
    }}
}

#[test]
fn raw_boundary_centers_cover_all_equivalent_token_encodings_cpu() {
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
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
    let device=Device::ndarray();device.seed(8812);let head=tiny_head(&device);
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

fn configure_context(head:&mut TripletDenoiser,input:usize,device:&Device){
    let mut first=vec![0.0;42*32];first[input*32]=1.0;
    head.feedback_context_input.weight=Param::from_tensor(matrix(&first,42,32,device));
    head.feedback_context_input.bias=Some(Param::from_tensor(Tensor::zeros([32],device)));
    let mut output=vec![0.0;32*19];output[0]=12.0;
    head.feedback_context_output.weight=Param::from_tensor(matrix(&output,32,19,device));
    head.feedback_context_output.bias=Some(Param::from_tensor(Tensor::zeros([19],device)));
}
fn contextual_round(head:&TripletDenoiser,base:&TripletRound,state:&TripletEpisode,hidden:Tensor<3>,domains:&RelationDomains)->TripletRound{
    let device=hidden.device();let log_domains=head.feedback_log_domains(state,&base.context,domains);
    let mut result=base.clone();
    result.feedback_offsets=head.feedback_strength_offset.val().reshape([1,1,9])
        +head.feedback_context(hidden,state,log_domains.clone()).slice([0..1,0..2,0..9]);
    result.feedback_strengths=calibrated_strength(result.feedback_offsets.clone(),log_domains);
    result.feedback_levels=head.levels_for_state(state,1,2,&device);
    let weights=result.feedback_weights(state,3).unwrap();result.circuit=base.circuit.weighted(&weights,state.no_relation);result
}

#[test]
fn opened_context_maps_repeat_confidence_and_hidden_to_weights_marginals_and_draws_cpu(){
    let device=Device::ndarray();device.seed(310);
    for (kind,input) in [(0,2),(1,11),(2,0)]{ // repeat0, maximum0, hidden0.
        let mut head=tiny_head(&device);configure_context(&mut head,input,&device);
        head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
        head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
        head.relation_head.bias=Some(Param::from_tensor(Tensor::zeros([3],&device)));
        let (layout,plan)=layout(&device);let (cache,context)=source(&head,&layout,&plan,&device);
        let domains=RelationDomains::all(&plan,3,2,&device);let initial=head.initial_state(&plan,2);
        let base=head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&initial,None).unwrap();
        let mut low=initial.clone();low.continuous[0].centers[0]=Some(FieldCenter::Relation(0));low.continuous[0].repeats[0]=1;
        let mut high=low.clone();let left_hidden=Tensor::zeros([1,2,2],&device);let mut right_hidden=left_hidden.clone();
        match kind{0=>high.continuous[0].repeats[0]=3,1=>high.field_maximum[0][0]=1.0,
            _=>right_hidden=float(vec![1.0,0.0,0.0,0.0],[1,2,2],&device)};
        let (a,b)=if kind<2{
            // Actual round wiring for history metadata interventions.
            (head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&low,None).unwrap(),
             head.round(&plan,&plan.tensors(&device),&cache,&context,&domains,&high,None).unwrap())
        }else{
            // A causal intervention only on the learned context's current-hidden
            // input: freeze neural logits/root and reuse the live weighting path.
            (contextual_round(&head,&base,&low,left_hidden,&domains),
             contextual_round(&head,&base,&high,right_hidden,&domains))
        };
        assert!(host(&b.feedback_offsets)[0]>host(&a.feedback_offsets)[0]+0.1);
        assert!(relation_probability(&b,0,0)>relation_probability(&a,0,0)+0.01);
        assert!(draws_with_label(&b,0)>draws_with_label(&a,0));
    }
}

fn correction_gold(device:&Device)->(JointGoldEvents,Vec<Vec<[usize;4]>>){
    (JointGoldEvents::from_host(vec![0,0],vec![1,0,0,1,1,1,0,1,1,1],vec![0,0],vec![true;5],1,device),
        vec![vec![[1,3,0,1]],vec![[1,0,0,1]]])
}
#[test]
fn wrong_positive_centers_are_corrected_by_actual_gold_loss_sgd_cpu(){
    let device=Device::ndarray().autodiff();device.seed(411);let mut head=tiny_head(&device);
    head.joint_circuit.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,3.0,-7.0],&device)));
    let (layout,plan)=layout(&device);let mut state=head.initial_state(&plan,2);observe(&mut state,0,draw(0,0,0.9),3);
    let slots=plan.tensors(&device);let domains=RelationDomains::all(&plan,3,2,&device);let (gold,aliases)=correction_gold(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);
    let before=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    let before_nll:f32=before.raw_event_nll(&gold,&aliases).mean().inner().into_scalar();
    let before_relation=relation_probability(&before,0,1);let before_byte=host(&before.byte_log_distribution(0,0,0))[1].exp();
    for _ in 0..24{
        let (cache,context)=source(&head,&layout,&plan,&device);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let gradients=round.raw_event_nll(&gold,&aliases).mean().backward();
        let parameter=head.feedback_strength_offset.val();let derivative=parameter.grad(&gradients).expect("full-domain gold reaches evidence strength");
        assert!(host(&derivative).iter().all(|value|value.is_finite()));
        head.feedback_strength_offset=Param::from_tensor((parameter-derivative*0.75).detach().require_grad());
    }
    let (cache,context)=source(&head,&layout,&plan,&device);
    let after=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    let after_nll:f32=after.raw_event_nll(&gold,&aliases).mean().inner().into_scalar();
    assert!(after_nll<before_nll-2.0);assert!(relation_probability(&after,0,1)>0.5);
    assert!(relation_probability(&after,0,1)>before_relation+0.25);
    assert!(host(&after.byte_log_distribution(0,0,0))[1].exp()>before_byte*2.0);
    assert_eq!(state.continuous[0].centers[0],Some(FieldCenter::Relation(0)),"the bad center was not manually overwritten");
    assert!(draws_with_label(&after.without_autodiff(),1)>draws_with_label(&before.without_autodiff(),1));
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
            assert!(chosen.probability.is_finite()&&(0.0..=1.0).contains(&chosen.probability));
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
        (&round.feedback_levels,&changed.feedback_levels),(&round.feedback_offsets,&changed.feedback_offsets)]{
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
    let device=Device::ndarray();let head=tiny_head(&device);let (layout,plan)=layout(&device);
    let (cache,context)=source(&head,&layout,&plan,&device);let mut state=head.initial_state(&plan,2);
    let empty=TripletCandidate{value:TripletValue::Empty,tokens:[999;4],byte_offsets:[999;4],probability:0.9};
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
