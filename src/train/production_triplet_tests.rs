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
// Independent FP64 enumeration: uniform K1 token leaves, but nonzero source-conditioned byte logits.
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
    // Zero query parameters leave context.values=[0.2;4] in the conditional-byte dot product.
    // H4 offset features use sin/cos pairs at frequencies 1 and 0.01, scaled by 1/sqrt(4).
    let byte_logits:[f64;2]=std::array::from_fn(|byte|{
        let offset=byte as f64;
        0.2/4.0_f64.sqrt()*(offset.sin()+offset.cos()+(offset*0.01).sin()+(offset*0.01).cos())
    });
    let byte_normalizer=byte_logits.iter().map(|logit|logit.exp()).sum::<f64>();
    let byte_probabilities=byte_logits.map(|logit|logit.exp()/byte_normalizer);
    let byte_probability=|token:usize,byte:usize|if token==2{1.0}else{byte_probabilities[byte]};
    for field in 0..4{
        let maximum=masses[field].values().copied().fold(0.0,f64::max);
        let weight=|token,byte|if maximum==0.0{1.0}else{floor+(1.0-floor)*masses[field].get(&(token,byte)).copied().unwrap_or(0.0)/maximum};
        let mut normalizer=0.0;
        for token in 0..3{let bytes=if token==2{1}else{2};for byte in 0..bytes{
            normalizer+=(1.0/3.0)*byte_probability(token,byte)*weight(token,byte);
        }}
        probability*=(1.0/3.0)*byte_probability(target.tokens[field+1],target.bytes[field])
            *weight(target.tokens[field+1],target.bytes[field])/normalizer;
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
}

fn span_prior(device:&Device)->dre_relations::span_prior::SpanPrior{
    dre_relations::span_prior::SpanPriorConfig::new(2).with_source_hidden(4).with_scorer_width(8)
        .with_width_embedding(3).with_heads(1).with_head_dim(4).with_radius(4)
        .with_feedforward_hidden(8).with_span_chunk(3).init(device)
}

#[test]
fn immediate_round_backward_matches_retained_head_h2_prior_and_source_gradients_cpu(){
    use burn::module::ModuleVisitor;
    use dre_relations::span_prior::{SpanPrior,SpanPriorCache,SpanPriorOutput};
    use dre_relations::triplet::{TripletCandidate,RawSpan};
    #[derive(Module,Debug)]
    struct Model{head:TripletDenoiser,mention_head:SpanPrior}
    let device=Device::ndarray().autodiff();let (mut head,plan,layout,context)=fixture(&device);
    // Exercise direct tuple-span gradients as well as endpoint-prior gradients.
    head.tuple_output.weight=head.tuple_output.weight.map(|value|Tensor::full(value.dims(),0.02,&device).require_grad());
    let model=Model{head,mention_head:span_prior(&device)};
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let mut events=RawEvents::default();events.push(0,&[alternative([1,0,0,1,1],[0,1,0,1])],false);
    events.push(1,&[alternative([0,0,0,0,0],[0;4])],true);
    let source=context.h_final.clone().detach().require_grad();
    let context_for=|value:Tensor<3>|SourcePointerContext::new_padded(&plan,value,&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],model.head.pointer_head.none.val(),4).unwrap();
    let weighted_priors=|output:&SpanPriorOutput| -> [Tensor<2>;2] {
        let values=output.token_priors(&layout);let strengths=model.mention_head.prior_strengths();
        std::array::from_fn(|field|values[field].clone()*strengths[field].clone().reshape([1,1]))
    };
    let initial=||{
        let mut state=model.head.initial_state(&plan,0);state.document_keys=vec![vec![623]];
        // An inference-valid wrong tuple, never a gold candidate injection.
        let wrong=TripletCandidate{value:TripletValue::Fact{
            subject:RawSpan{start:1,end:2},relation:1,object:RawSpan{start:0,end:1}},
            tokens:[1,1,0,0],byte_offsets:[0,1,0,1],probability:0.1};
        state.feedback[0]=TripletFeedback::from_candidates(&[wrong],8).unwrap();state.chosen[0]=Some(wrong);
        state
    };
    let retained_prior=model.mention_head.forward(source.clone(),&layout);
    let retained_priors=weighted_priors(&retained_prior);
    let mut state=initial();let mut retained=Tensor::zeros([1],&device);
    for index in 0..ROUNDS{
        let context=context_for(source.clone());let mut cache=model.head.prepare(source.clone()*0.7,source.clone(),&layout);
        cache.token_priors=Some(retained_priors.clone());
        cache.span_prior=Some((model.mention_head.clone(),retained_prior.cache.clone()));
        let round=model.head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        retained=retained+round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum()*ROUND_WEIGHT/2.0;
        model.head.advance(&round,&context,&mut state,623,index).unwrap();
    }
    let expected_value=f64::from(host(retained.clone().inner())[0]);let gradients=retained.backward();
    let expected_source=host(source.grad(&gradients).unwrap());
    assert!(host(model.mention_head.span_to_byte.weight.val().grad(&gradients).unwrap())
        .iter().any(|value|value.abs()>1e-9),"tuple spans must train the retained span projection");
    assert!(model.mention_head.start_prior_strength.val().grad(&gradients).is_some());
    let expected=GradientsParams::from_grads(gradients,&model);
    let mut accumulated=GradientsAccumulator::<Model>::new();
    let mut source_adjoint=Tensor::zeros(source.dims(),&device);let mut actual_value=0.0;
    let prior_source=source.clone().detach().require_grad();
    let stored_prior=model.mention_head.forward(prior_source.clone(),&layout);
    let stored_priors=weighted_priors(&stored_prior);
    let mut prior_adjoint:[Tensor<2>;2]=std::array::from_fn(|_|Tensor::zeros([1,3],&device));
    let mut h2_adjoint=Tensor::zeros(stored_prior.cache.source.dims(),&device);
    let mut state=initial();
    for index in 0..ROUNDS{
        let leaf=source.clone().detach().require_grad();let context=context_for(leaf.clone());
        let prior_leaves=stored_priors.each_ref().map(|value|value.clone().detach().require_grad());
        let h2_leaf=stored_prior.cache.source.clone().detach().require_grad();
        let mut cache=model.head.prepare(leaf.clone()*0.7,leaf.clone(),&layout);
        cache.token_priors=Some(prior_leaves.clone());
        cache.span_prior=Some((model.mention_head.clone(),SpanPriorCache::from_source(h2_leaf.clone(),&layout)));
        let round=model.head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
        let loss=round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum()*ROUND_WEIGHT/2.0;
        actual_value+=f64::from(host(loss.clone().inner())[0]);
        model.head.advance(&round,&context,&mut state,623,index).unwrap();
        let gradients=loss.backward();
        source_adjoint=source_adjoint+leaf.grad(&gradients).unwrap().detach();
        for field in 0..2{
            prior_adjoint[field]=prior_adjoint[field].clone()
                +prior_leaves[field].grad(&gradients).expect("per-round cached prior leaf").detach();
        }
        if let Some(gradient)=h2_leaf.grad(&gradients){h2_adjoint=h2_adjoint+gradient.detach();}
        accumulated.accumulate(&model,GradientsParams::from_grads(gradients,&model));
    }
    let prior_surrogate=(stored_priors[0].clone()*prior_adjoint[0].clone()).sum()
        +(stored_priors[1].clone()*prior_adjoint[1].clone()).sum()
        +(stored_prior.cache.source.clone()*h2_adjoint).sum();
    let prior_gradients=prior_surrogate.backward();
    source_adjoint=source_adjoint+prior_source.grad(&prior_gradients).expect("once-only prior source adjoint").detach();
    accumulated.accumulate(&model,GradientsParams::from_grads(prior_gradients,&model));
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
    model.visit(&mut Compare{expected:&expected,actual:&accumulated.grads()});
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

#[test]
fn cached_source_priors_train_with_a_frozen_encoder_without_retaining_round_graphs_cpu(){
    let device=Device::ndarray().autodiff();let (head,plan,layout,context)=fixture(&device);
    let source=context.h_final.clone().detach();
    let prior=span_prior(&device);
    let output=prior.forward(source.clone(),&layout);
    let values=output.token_priors(&layout);let strengths=prior.prior_strengths();
    let stored:[Tensor<2>;2]=std::array::from_fn(|field|values[field].clone()*strengths[field].clone().reshape([1,1]));
    let leaves=stored.each_ref().map(|value|value.clone().detach().require_grad());
    let mut cache=head.prepare(source.clone(),source.clone(),&layout);cache.token_priors=Some(leaves.clone());
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let state=head.initial_state(&plan,0);
    let round=head.round(&plan,&slots,&cache,&context,&domains,&state,None).unwrap();
    let mut events=RawEvents::default();events.push(0,&[alternative([1,0,0,1,1],[0,1,0,1])],false);
    let gradients=round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum().backward();
    assert!(prior.output.weight.val().grad(&gradients).is_none(),"round graph must stop at detached prior leaves");
    assert!(source.grad(&gradients).is_none(),"frozen source has no round adjoint");
    let surrogate=(stored[0].clone()*leaves[0].grad(&gradients).unwrap().detach()).sum()
        +(stored[1].clone()*leaves[1].grad(&gradients).unwrap().detach()).sum();
    let gradients=surrogate.backward();
    let values=host(prior.output.weight.val().grad(&gradients).expect("prior remains trainable with frozen source"));
    assert!(values.iter().all(|value|value.is_finite()));
    assert!(values.iter().any(|value|value.abs()>1e-8));
    assert!(source.grad(&gradients).is_none());
}
