//! CPU-only objective, supervision and bounded-gradient regression fixtures.
use super::*;
use burn::module::{ModuleMapper,Param};
use dre_relations::triplet::{TripletFeedback,TripletValue};
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig};
fn alternative(tokens:[usize;5],bytes:[usize;4])->RawAlternative{RawAlternative{tokens,bytes}}

#[test]
fn complete_event_matching_is_global_multilabel_and_rejects_overflow_cpu(){
    assert_eq!(match_complete_costs(&[vec![1.0,2.0],vec![1.1,100.0]]).unwrap(),vec![1,0]);
    assert_eq!(match_complete_costs(&[vec![2.0,0.0,3.0],vec![0.0,2.0,3.0]]).unwrap(),vec![1,0]);
    assert!(match_complete_costs(&[vec![0.0],vec![1.0]]).is_err());
    assert!(match_complete_costs(&[vec![f64::NAN]]).is_err());
    assert!(match_complete_costs(&[]).unwrap().is_empty());
}
#[test]
fn raw_alias_union_keeps_same_token_byte_alternatives_and_empty_is_relation_only_cpu(){
    let mut events=RawEvents::default();
    let first=alternative([1,0,0,1,1],[0,1,0,1]);let second=alternative([1,0,0,1,1],[1,2,0,1]);
    events.push(0,&[first.clone(),second,first],false);
    events.push(1,&[alternative([0,9,9,9,9],[9;4])],true);
    assert_eq!(events.group_count,2);assert_eq!(events.owners,vec![0,1]);
    assert_eq!(events.bytes,vec![vec![[0,1,0,1],[1,2,0,1]],vec![]]);
    assert_eq!(&events.known[5..],&[true,false,false,false,false]);
    assert_eq!(&events.values[5..],&[0;5]);
    assert_eq!(events.tensors(&Device::ndarray()).groups,2);
}
#[test]
fn partial_source_unknowns_are_not_empty_and_normalization_counts_known_targets_cpu(){
    let (example,_)=super::super::exp004_tests::example();
    let mut partial=example.clone();partial.record.source="webred".into();
    let documents=vec![Document{example:0,row:0,document:0,first_token:0,queries:0..3},
        Document{example:1,row:0,document:1,first_token:2,queries:3..6}];
    let target=GoldTriplet{label:1,alternatives:vec![alternative([1,0,0,1,1],[0,1,0,1])],evidence:vec![]};
    let (events,known)=assigned_events(&documents,&[vec![target.clone()],vec![target]],&[vec![1],vec![2]],&[example,partial],6,0);
    assert_eq!(known,vec![3,1]);assert_eq!(events.group_count,4);assert_eq!(events.owners,vec![1,0,2,5]);
    let weights=host(document_weights(&documents,&known,1,2,2,&Device::ndarray()));
    assert!((f64::from(weights[0])-0.1/6.0).abs()<1e-8);
    assert!((f64::from(weights[1])-0.1/2.0).abs()<1e-8);assert!(!unmatched_empty_known("klue"));
}
fn fixture(device:&Device)->(TripletDenoiser,SlotPlan,BatchLayout,SourcePointerContext){
    device.seed(1507);
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(2).with_circuit_states(1).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2]],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new(vec![0.2f32;8],[1,2,4]),device);
    let context=SourcePointerContext::new_padded(&plan,source,&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val(),4).unwrap();
    (head,plan,layout,context)
}
struct ZeroParameters;
impl ModuleMapper for ZeroParameters{
    fn map_float<const D:usize>(&mut self,param:Param<Tensor<D>>)->Param<Tensor<D>>{
        param.map(|value|Tensor::zeros(value.dims(),&value.device()))
    }
}
// Independent FP64 enumeration of relation, token and conditional-byte values for uniform K1 leaves.
fn reference_probability(feedback:&TripletFeedback,target:&RawAlternative)->f64{
    let mut relation_mass=[0.0f64;2];
    let mut masses:[BTreeMap<(usize,usize),f64>;4]=std::array::from_fn(|_|BTreeMap::new());
    for candidate in &feedback.candidates{
        let label=match candidate.value{TripletValue::Empty=>0,TripletValue::Fact{relation,..}=>relation};
        relation_mass[label]+=candidate.probability;
        if matches!(candidate.value,TripletValue::Fact{..}){for field in 0..4{
            *masses[field].entry((candidate.tokens[field],candidate.byte_offsets[field])).or_default()+=candidate.probability;
        }}
    }
    let floor=0.05;let maximum=relation_mass.into_iter().fold(0.0,f64::max);
    let relations=relation_mass.map(|mass|if maximum==0.0{1.0}else{floor+(1.0-floor)*mass/maximum});
    let mut probability=relations[target.tokens[0]]/relations.iter().sum::<f64>();
    if target.tokens[0]==0{return probability;}
    for field in 0..4{
        let maximum=masses[field].values().copied().fold(0.0,f64::max);
        let weight=|token,byte|if maximum==0.0{1.0}else{floor+(1.0-floor)*masses[field].get(&(token,byte)).copied().unwrap_or(0.0)/maximum};
        let mut normalizer=0.0;
        for token in 0..3{let bytes=if token==2{1}else{2};for byte in 0..bytes{
            normalizer+=(1.0/3.0)*(1.0/bytes as f64)*weight(token,byte);
        }}
        probability*=(1.0/3.0)*0.5*weight(target.tokens[field+1],target.bytes[field])/normalizer;
    }
    probability
}
#[test]
fn ten_self_feedback_round_losses_match_fp64_full_domain_reference_cpu(){
    let device=Device::ndarray();let (head,plan,layout,context)=fixture(&device);let head=head.map(&mut ZeroParameters);
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let mut state=head.initial_state(&plan,0);state.document_keys=vec![vec![731]];
    let aliases=[alternative([1,0,0,1,1],[0,1,0,1]),alternative([1,1,1,1,1],[0,1,0,1])];
    let empty=alternative([0,0,0,0,0],[0;4]);let mut events=RawEvents::default();
    events.push(0,&aliases,false);events.push(1,&[empty.clone()],true);
    for index in 0..ROUNDS{
        let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let expected_mass=aliases.iter().map(|value|reference_probability(&state.feedback[0],value)).sum::<f64>()
            *reference_probability(&state.feedback[1],&empty);
        let expected= -expected_mass.ln()*ROUND_WEIGHT/2.0;
        let actual=f64::from(host(round.document_raw_event_nll(&events.tensors(&device),&events.bytes))[0])*ROUND_WEIGHT/2.0;
        assert!((actual-expected).abs()<2e-5,"round {index}: {actual} != FP64 {expected}");
        head.advance(&round,&context,&mut state,731,index).unwrap();
    }
}
#[test]
fn full_domain_gold_event_has_gradients_for_new_root_and_tuple_parameters_cpu(){
    let device=Device::ndarray().autodiff();let (head,plan,layout,context)=fixture(&device);
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let mut state=head.initial_state(&plan,0);let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let initial=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    head.advance(&initial,&context,&mut state,715,0).unwrap();drop(initial);
    let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    let mut events=RawEvents::default();events.push(0,&[alternative([1,0,0,1,1],[0,1,0,1])],false);
    let gradients=round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum().backward();
    for gradient in [head.root_output.weight.val().grad(&gradients),head.tuple_output.weight.val().grad(&gradients)]{
        let values=host(gradient.expect("new parameter must have an attached gradient"));
        assert!(values.iter().all(|value|value.is_finite()));
    }
}
#[test]
fn production_dispatch_has_only_the_triplet_objective(){
    let source=include_str!("production_query.rs");assert!(source.contains("triplet::objective(model"));
    assert!(!source.contains("mentions_first::objective"));assert!(!source.contains("baseline_logits"));
}

#[test]
fn immediate_round_backward_matches_retained_value_parameter_and_source_gradients_cpu(){
    use burn::module::ModuleVisitor;
    let device=Device::ndarray().autodiff();let (head,plan,layout,context)=fixture(&device);
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let mut events=RawEvents::default();events.push(0,&[alternative([1,0,0,1,1],[0,1,0,1])],false);
    events.push(1,&[alternative([0,0,0,0,0],[0;4])],true);
    let source=context.h_final.clone().detach().require_grad();
    let context_for=|value:Tensor<3>|SourcePointerContext::new_padded(&plan,value,&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val(),4).unwrap();
    let mut state=head.initial_state(&plan,0);state.document_keys=vec![vec![623]];
    let mut retained=Tensor::zeros([1],&device);
    for index in 0..ROUNDS{
        let context=context_for(source.clone());let cache=head.prepare(source.clone()*0.7,source.clone(),&layout);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        retained=retained+round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum()*ROUND_WEIGHT/2.0;
        head.advance(&round,&context,&mut state,623,index).unwrap();
    }
    let expected_value=f64::from(host(retained.clone().inner())[0]);let gradients=retained.backward();
    let expected_source=host(source.grad(&gradients).unwrap());
    let expected=GradientsParams::from_grads(gradients,&head);
    let mut accumulated=GradientsAccumulator::<TripletDenoiser>::new();
    let mut source_adjoint=Tensor::zeros(source.dims(),&device);let mut actual_value=0.0;
    let mut state=head.initial_state(&plan,0);state.document_keys=vec![vec![623]];
    for index in 0..ROUNDS{
        let leaf=source.clone().detach().require_grad();let context=context_for(leaf.clone());
        let cache=head.prepare(leaf.clone()*0.7,leaf.clone(),&layout);
        let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let loss=round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum()*ROUND_WEIGHT/2.0;
        actual_value+=f64::from(host(loss.clone().inner())[0]);
        head.advance(&round,&context,&mut state,623,index).unwrap();
        let gradients=loss.backward();
        source_adjoint=source_adjoint+leaf.grad(&gradients).unwrap().detach();
        accumulated.accumulate(&head,GradientsParams::from_grads(gradients,&head));
    }
    assert!((actual_value-expected_value).abs()<2e-5);
    for (actual,expected) in host(source_adjoint).into_iter().zip(expected_source){
        assert!((actual-expected).abs()<2e-5,"source adjoint {actual} != {expected}");
    }
    struct Compare<'a>{expected:&'a GradientsParams,actual:&'a GradientsParams}
    impl ModuleVisitor for Compare<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
            match (self.expected.get::<D>(param.id),self.actual.get::<D>(param.id)){
                (None,None)=>{},
                (Some(expected),Some(actual))=>for (a,b) in host(actual).into_iter().zip(host(expected)){
                    assert!((a-b).abs()<5e-5,"parameter {} gradient {a} != {b}",param.id.val());
                },
                _=>panic!("gradient presence changed for {}",param.id.val()),
            }
        }
    }
    head.visit(&mut Compare{expected:&expected,actual:&accumulated.grads()});
}

#[test]
fn partial_source_negative_masks_require_exact_unambiguous_rated_pairs_cpu(){
    use dre_relations::triplet::{TripletCandidate,RawSpan};
    let (mut example,config)=super::super::exp004_tests::example();
    example.record.source="webred".into();
    let device=Device::ndarray();let (head,plan,_,_)=fixture(&device);
    let mut state=head.initial_state(&plan,0);
    state.chosen[1]=Some(TripletCandidate{value:TripletValue::Fact{
        subject:RawSpan{start:14,end:18},relation:1,object:RawSpan{start:1,end:4}},
        tokens:[0,0,1,1],byte_offsets:[0,1,0,1],probability:0.25});
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let mut base=RawEvents::default();base.push(0,&[alternative([1,0,0,1,1],[0,1,0,1])],false);
    assert!(add_known_negative_empty(&base,&state,&documents,&[vec![0]],&[example.clone()],&config,2).is_none(),
        "an unrated reverse pair remains unknown");
    let mut negative=example.record.relations[0].clone();negative.subject=1;negative.object=0;negative.label="NO_RELATION".into();
    example.record.relations.push(negative);
    let targets=add_known_negative_empty(&base,&state,&documents,&[vec![0]],&[example],&config,2).unwrap();
    assert_eq!(targets.group_count,2);assert_eq!(targets.owners,vec![0,1]);
    assert_eq!(&targets.known[5..],&[true,false,false,false,false]);
    assert!(targets.bytes[1].is_empty());
}
