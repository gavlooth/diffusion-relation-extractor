//! CPU checks of the production H070 corruption, pre-birth supervision and content consumer.
use super::*;

fn fixture_relays(config:&RelationExtractorConfig,placement:&[Vec<usize>],device:&Device)->Tensor<4> {
    let documents=placement.iter().map(Vec::len).sum();
    Tensor::zeros([documents,16,4,config.encoder.embedding.d_model],device)
}

fn example() -> (ProductionExample, RelationExtractorConfig) {
    super::super::exp004_tests::example()
}

#[test]
fn h154_label_regression_complete_aliases_and_supplied_fields_cpu() {
    use dre_relations::field_state::FieldConstraint;
    let device = Device::ndarray();
    let layout = DocumentLayout::one_document_per_row(&[4], 4);
    let plan = SlotPlan::queries(&layout, &[vec![3]]).unwrap();
    let context = SourcePointerContext::new(
        &plan,
        Tensor::zeros([1, 4, 2], &device),
        &[SourcePointerDocument {
            row: 0,
            document: 0,
            first_token: 0,
            text: "abcd",
            token_offsets: &[(0, 1), (1, 2), (2, 3), (3, 4)],
        }],
        Tensor::zeros([2], &device),
    )
    .unwrap();
    let domains = RelationDomains::all(&plan, 3, 0, &device);
    let reference = FieldReference::new(&plan, &context).unwrap();
    let first = RawAlternative {
        tokens: [1, 0, 0, 3, 3],
        bytes: [0, 1, 0, 1],
    };
    let second = RawAlternative {
        tokens: [1, 1, 1, 3, 3],
        bytes: [0, 1, 0, 1],
    };
    let gold = test_gold([0, 1, 1], vec![first, second.clone()]);
    let assignment = second.assignment();
    let constraints = [
        Some(FieldConstraint {
            values: assignment.clone(),
            known: [false, false, true, false, false],
        }),
        None,
        None,
    ];
    let mut state = MaskedState::hidden(&plan, &domains, &reference, 3, 0)
        .unwrap()
        .with_supplied(&constraints, &reference, &domains)
        .unwrap();
    let canonical = state.canonical_assignment(0, &assignment).unwrap();
    state.reveal(0, 0, 1).unwrap();
    state.reveal(0, 1, canonical[1]).unwrap();
    assert_eq!(
        remask_targets(&state, 0, Some(&gold)).unwrap(),
        [Some(false), Some(false), None, None, None]
    );
    // The impossible other reveal must not turn a correct boundary into a revision target.
    state
        .reveal(
            0,
            3,
            reference
                .canonical_index(
                    0,
                    PointerEndpoint {
                        token: 2,
                        byte_offset: 0,
                    },
                )
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        remask_targets(&state, 0, Some(&gold)).unwrap(),
        [Some(false), Some(false), None, Some(true), None]
    );
    state.reveal(1, 0, 1).unwrap();
    state.reveal(2, 0, 0).unwrap();
    assert_eq!(
        remask_targets(&state, 1, None).unwrap(),
        [Some(true), None, None, None, None]
    );
    assert_eq!(
        remask_targets(&state, 2, None).unwrap(),
        [Some(false), None, None, None, None]
    );
}

#[test]
fn remask_loss_has_opposing_gradients_only_on_labelled_reveals_cpu(){
    let device=Device::ndarray().autodiff();
    let targets=[[Some(true),Some(false),None,None,None],[None;CHAIN_FIELDS],
        [None;CHAIN_FIELDS],[None;CHAIN_FIELDS]];
    let logits=Tensor::<3>::zeros([2,2,CHAIN_FIELDS],&device).require_grad();
    let loss=remask_loss(logits.clone(),&targets);
    let values=host(loss.clone().inner());
    assert!((values[0]-2.0_f32.ln()).abs()<1e-6);
    assert_eq!(values[1],0.0);
    let gradients=loss.sum().backward();
    let gradient=host(logits.grad(&gradients).unwrap());
    assert_eq!(&gradient[..2],&[-0.25,0.25]);
    assert!(gradient[2..].iter().all(|&value|value==0.0));
}

#[test]
fn wave4b_plain_pre_keeps_revision_parameter_gradients_cpu() {
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::cpu().autodiff();
    device.seed(139);
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
    let output_shape=head.remask_out.weight.dims();
    head.remask_out.weight=burn::module::Param::from_tensor(Tensor::<2>::zeros(output_shape,&device).detach()).set_require_grad(true);
    let state=shown_state(2,&[Some(RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]}.assignment())],
        &[[true,false,false,false,false]]).detached_for(false);
    let plain=device.clone().without_autodiff();
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&plain);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&plain);
    let detached=head.valid();
    let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)],
    }],detached.pointer_head.none.val()).unwrap();
    let cache=detached.prepare(features.clone(),features,None,&layout);
    let domains=RelationDomains::all(&plan,2,1,&plain);
    let definitions=Tensor::zeros([2,2],&plain);
    let prior=CountPriorInput::h070_document(0,0,"redocred","en",2,4).unwrap();
    let (step,pass)=detached.step_with_count_inputs(&plan,&plan.tensors(&plain),&cache,&context,&definitions,&domains,
        &state,state.reference(),1.0,&[prior],false).unwrap();
    assert!(!step.hidden.device().is_autodiff());
    let logits=head.remask_logits_for_owners(&step,&state,&pass.unwrap(),&state.held_rows(&step),&[0]).unwrap();
    let gradients=remask_loss(logits,&[[Some(true),None,None,None,None]]).sum().backward();
    let output_bias=head.remask_out.bias.as_ref().unwrap().val();
    assert_eq!(host(output_bias.grad(&gradients).unwrap()),vec![-0.5,0.0,0.0,0.0,0.0]);
    assert!(head.pointer_head.none.val().grad(&gradients).is_none());
}


/// H089 tier 1: own-state coverage is the forward branch's. A slot covers a fact when its revealed
/// fields are consistent with one of the fact's aliases; one slot covers at most one fact; a
/// revealed EMPTY or revealed-inconsistent slot covers nothing. A row with more hidden slots than
/// facts has target 0 by design; the fully-revealed definition would have counted every fact missing.
#[test]
fn own_state_coverage_matches_forward_branch_cpu(){
    let device=Device::cpu().autodiff();
    let no_relation=2;
    let gold=vec![test_gold([0,1,0], vec![RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]}]),
        test_gold([1,0,1], vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}])];
    let fact0=gold[0].assignment(0);
    let state=|slots:usize,assignments:&[Option<FieldAssignment>],reveal:&[[bool;5]]|{
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
        let plan=SlotPlan::queries(&layout.host,&[vec![slots]]).unwrap();
        let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
        let context=SourcePointerContext::new(&plan,features,&[SourcePointerDocument{
            row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],Tensor::<1>::from_floats([0.0,0.0],&device)).unwrap();
        let domains=RelationDomains::all(&plan,3,no_relation,&device);
        let reference=FieldReference::new(&plan,&context).unwrap();
        MaskedState::revealed(&plan,&domains,&reference,3,no_relation,assignments,reveal).unwrap()
    };
    let covered=|state:&MaskedState,fully_revealed:bool|{
        let slots=consistent_slots(state,0..state.owners(),&gold).into_iter().enumerate()
            .filter(|(slot,_)|!fully_revealed||state.owner_conditioning(*slot).iter().all(Option::is_some))
            .map(|(_,slot)|slot).collect::<Vec<_>>();
        pre_opening_missing_target(&[0,1],&slots).covered_identities.len()
    };
    // More hidden slots than facts: every fact is covered, target 0; fully revealed covers none.
    let hidden=state(3,&[None,None,None],&[[false;5];3]);
    assert_eq!((covered(&hidden,false),covered(&hidden,true)),(2,0));
    // One-to-one: one hidden slot covers one of two facts.
    assert_eq!(covered(&state(1,&[None],&[[false;5]]),false),1);
    // A partly revealed slot (relation 0 shown) covers fact 0 only; a revealed EMPTY covers nothing.
    let empty=FieldAssignment{relation:no_relation,endpoints:fact0.endpoints};
    let partial=state(2,&[Some(fact0.clone()),Some(empty)],&[[true,false,false,false,false],[true,false,false,false,false]]);
    assert_eq!(covered(&partial,false),1);
    // Revealed relation 1 with fact 0's subject start is consistent with neither fact.
    let wrong=FieldAssignment{relation:1,endpoints:fact0.endpoints};
    assert_eq!(covered(&state(1,&[Some(wrong)],&[[true,true,false,false,false]]),false),0);
    // Two slots consistent with the same single fact cover it once.
    let fact0_only=state(2,&[Some(fact0.clone()),Some(fact0)],&[[true,false,false,false,false];2]);
    assert_eq!(covered(&fact0_only,false),1);
}
/// H102: on a partly labelled record every unmatched slot with a hidden relation excludes the facts
/// placed in other slots (all their aliases), and nothing else: it stays any unlabelled fact or
/// EMPTY. A complete record's event is unchanged (EMPTY on unmatched slots, no exclusion); a record
/// with nothing placed, a placed slot and an unmatched slot with a revealed relation are untouched.
#[test]
fn repeat_of_a_placed_fact_is_excluded_on_partial_records_only_cpu(){
    let point=|token:usize,byte:usize|PointerEndpoint{token,byte_offset:byte};
    let gold=vec![test_gold([0,1,1], vec![RawAlternative{tokens:[1,0,1,3,4],bytes:[0,0,0,0]},RawAlternative{tokens:[1,2,2,3,4],bytes:[0,1,0,0]}]),
        test_gold([2,3,2], vec![RawAlternative{tokens:[2,5,5,6,6],bytes:[0,0,0,0]}])];
    let (no_relation,none)=(0,9);
    let condition=ChainEvidence::hidden(4);
    let placed=vec![Some((0,0)),None,None,None];
    let partial=content_target(&condition,&placed,&gold,Vec::new(),false,no_relation,none).unwrap();
    let repeat=TupleSet{relations:vec![1],subjects:vec![[point(0,0),point(1,0)],[point(2,0),point(2,1)]],objects:vec![[point(3,0),point(4,0)]]};
    assert_eq!(partial.excluded_slots,3);
    assert_eq!(partial.empties,0,"partial records keep unknown slots unlabelled");
    assert!(partial.joint.slot_absent(0).is_empty(),"the placed slot keeps its fact");
    for slot in 1..4 {
        assert_eq!(partial.joint.slot_absent(slot),std::slice::from_ref(&repeat),"slot {slot}");
        assert!(partial.joint.fields[slot].iter().all(|field|matches!(field,FieldEvidence::Hidden)),"slot {slot} stays any fact or EMPTY");
    }
    // The unplaced labelled fact (and any unlabelled tuple) is not excluded anywhere.
    let other=[2,5,5,6,6];
    assert!(!(1..4).any(|slot|partial.joint.absent_at(slot).any(|set|set.relations.contains(&other[0]))));
    // Complete record: exactly the earlier event (EMPTY on unmatched slots, no exclusion).
    let trusted=content_target(&condition,&placed,&gold,Vec::new(),true,no_relation,none).unwrap();
    assert!(trusted.joint.slot_absent.is_empty());assert_eq!((trusted.empties,trusted.excluded_slots),(3,0));
    for slot in 1..4 {assert_eq!(trusted.joint.fields[slot][0],FieldEvidence::Values(vec![no_relation]));}
    // Nothing placed: no exclusion; an unmatched slot with a revealed relation is left as it is.
    let none_placed=content_target(&condition,&[None,None,None,None],&gold,Vec::new(),false,no_relation,none).unwrap();
    assert_eq!((none_placed.excluded_slots,none_placed.joint.clone()),(0,condition.clone()));
    let mut revealed=condition.clone();revealed.fields[2][0]=FieldEvidence::Values(vec![1]);
    let kept=content_target(&revealed,&placed,&gold,Vec::new(),false,no_relation,none).unwrap();
    assert_eq!(kept.excluded_slots,2);assert!(kept.joint.slot_absent(2).is_empty());
}
#[test]
fn h152_target_role_pair_projection_and_singleton_cpu() {
    let point = |token, byte_offset| PointerEndpoint { token, byte_offset };
    let subjects = [[point(0, 0), point(0, 1)], [point(1, 0), point(1, 1)], [point(2, 0), point(2, 1)]];
    let object = [point(3, 0), point(3, 1)];
    let alternative = |label, subject: EndpointPair| RawAlternative {
        tokens: [label, subject[0].token, subject[1].token, object[0].token, object[1].token],
        bytes: [subject[0].byte_offset, subject[1].byte_offset, object[0].byte_offset, object[1].byte_offset],
    };
    let gold = [
        test_gold([0, 1, 1], subjects.into_iter().chain([subjects[0]]).map(|pair| alternative(1, pair)).collect()),
        test_gold([2, 1, 2], vec![alternative(2, subjects[1])]),
    ];
    let mut condition = ChainEvidence::hidden(2);
    condition.supplied_endpoint_mentions = Some(vec![subjects[0], subjects[1], object]);
    condition.fields[0][1] = FieldEvidence::EndpointValues(subjects.map(|pair| pair[0]).to_vec());
    let original = condition.clone();
    let placed = [Some((0, 0)), Some((1, 0))];
    let target = content_target(&condition, &placed, &gold, Vec::new(), false, 0, 4).unwrap();
    assert_eq!(condition, original);
    assert!(!target.joint.ordered_endpoints);
    assert_eq!(target.positive_fields, 9);
    assert_eq!(target.joint.endpoint_pairs(0, 0), Some(&subjects[..2]));
    assert_eq!(target.joint.endpoint_pairs(0, 1), None);
    assert_eq!(target.joint.fields[0][3], FieldEvidence::EndpointValues(vec![object[0]]));
    assert_eq!(target.joint.fields[0][4], FieldEvidence::EndpointValues(vec![object[1]]));
    let (forward, fields) = forward_hidden_target(&condition, &target.joint, 1);
    assert_eq!(fields, 4);
    assert_eq!(forward.fields[0][1], condition.fields[0][1]);
    assert_eq!(forward.fields[0][2], FieldEvidence::EndpointValues(vec![subjects[0][1], subjects[1][1]]));
    assert_eq!(forward.fields[1], condition.fields[1]);
    assert!(forward.slot_endpoint_pairs.is_empty());

    condition.fields[0][1] = FieldEvidence::EndpointValues(vec![subjects[0][0], subjects[2][0]]);
    let singleton = content_target(&condition, &placed, &gold, Vec::new(), false, 0, 4).unwrap();
    assert!(singleton.joint.slot_endpoint_pairs.is_empty());
    assert_eq!(singleton.joint.fields[0][1], FieldEvidence::EndpointValues(vec![subjects[0][0]]));
    assert_eq!(singleton.joint.fields[0][2], FieldEvidence::EndpointValues(vec![subjects[0][1]]));
    condition.fields[0][1] = FieldEvidence::EndpointValues(vec![subjects[2][0]]);
    let error = content_target(&condition, &placed, &gold, Vec::new(), false, 0, 4).err().unwrap();
    assert!(error.contains("no compatible subject span at slot 0"));
}

#[test]
fn h152_target_exact_event_and_token_diagnostic_oracle_cpu() {
    use dre_relations::chain_circuit::{ByteConditionals, ChainCircuitConfig, HeadOutputs, SlotQuery};

    let device = Device::cpu();
    device.seed(152);
    let (mut example, config) = example();
    let span = |start, end, text: &str| crate::data::Span { start, end, text: text.into(), annotation_surfaceform: None };
    example.record.text = "ab".into();
    example.record.entities[0].mentions = vec![span(0, 1, "a"), span(1, 2, "b")];
    example.record.entities[1].mentions = vec![span(0, 2, "ab")];
    let layout = DocumentLayout::one_document_per_row(&[2], 2);
    let plan = SlotPlan::queries(&layout, &[vec![1]]).unwrap();
    let source = SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] };
    let features = Tensor::<3>::from_floats([[[0.3, -0.5], [0.7, 0.1]]], &device);
    let context = SourcePointerContext::new(&plan, features, &[source], Tensor::zeros([2], &device)).unwrap();
    let reference = FieldReference::new(&plan, &context).unwrap();
    let document = Document { example: 0, row: 0, document: 0, first_token: 0 };
    let gold = gold_triplets(&example, &config, &context, &document).unwrap();
    let no_relation = config.no_relation_label();
    let point = |token, byte_offset| PointerEndpoint { token, byte_offset };
    let subject_pairs = [[point(0, 0), point(0, 1)], [point(0, 0), point(1, 0)],
        [point(0, 1), point(1, 1)], [point(1, 0), point(1, 1)]];
    let object = [point(0, 0), point(1, 1)];
    let exact = |point| FieldEvidence::EndpointValues(vec![point]);
    let mut condition = ChainEvidence::hidden(1);
    condition.fields[0][3] = exact(object[0]);
    let target = content_target(&condition, &[Some((0, 0))], &gold, Vec::new(), true, no_relation, context.none).unwrap().joint;
    assert_eq!(target.endpoint_pairs(0, 0), Some(subject_pairs.as_slice()));
    for selected in 0..gold[0].alias_count() {
        let same_target = content_target(&condition, &[Some((0, selected))], &gold, Vec::new(), true, no_relation, context.none).unwrap();
        assert_eq!(target, same_target.joint);
    }
    let coarse = token_content_target(&condition, &target, &reference, 0).unwrap();
    assert_eq!(coarse.fields[0][3], exact(object[0]));
    assert_eq!(coarse.fields[0][4], FieldEvidence::Values(vec![1]));

    let circuit = ChainCircuitConfig::new(2).with_states(2).with_gate_groups(1).init(&device);
    let heads = HeadOutputs {
        relations: Tensor::zeros([2, 2], &device), relation_log_potential: Tensor::zeros([1, 1, 2], &device), no_relation,
        endpoint_log_potential: std::array::from_fn(|_| Tensor::zeros([1, 1, 3], &device)),
        byte_conditionals: ByteConditionals { queries: Tensor::zeros([4, 1, context.byte_classes], &device),
            source: Tensor::zeros([1, 3, context.byte_classes], &device) },
        transition_log_gates: Tensor::zeros([1, 1, 1, 1], &device), initial_log_gates: Tensor::zeros([1, 1, 1], &device),
        virtual_evidence: None,
    };
    let call = circuit.call(&context, &heads, 1.0);
    let query = |subject: EndpointPair, end| SlotQuery { slot: 0,
        evidence: [FieldEvidence::Values(vec![gold[0].label]), exact(subject[0]), exact(subject[1]), exact(object[0]), exact(end)],
        condition: condition.fields[0].clone() };
    let exact_terms = subject_pairs.map(|pair| query(pair, object[1]));
    let mut token_terms = Vec::new();
    for (start_token, end_token) in [(0, 0), (0, 1), (1, 1)] {
        for start_byte in 0..=1 {
            for end_byte in 0..=1 {
                for object_byte in 0..=1 {
                    token_terms.push(query([point(start_token, start_byte), point(end_token, end_byte)], point(1, object_byte)));
                }
            }
        }
    }
    let evidence = std::slice::from_ref(&condition);
    let nll = |event: &ChainEvidence| f64::from(host(call.event_nll(std::slice::from_ref(event), evidence))[0]);
    let enumerated_nll = |terms: &[SlotQuery]| {
        let laws = call.slot_queries(evidence, 0, terms, &[]);
        laws.log_condition[0] - laws.log_evidence.iter().map(|value| value.exp()).sum::<f64>().ln()
    };
    let exact_nll = nll(&target);
    let coarse_nll = nll(&coarse);
    assert!((exact_nll - enumerated_nll(&exact_terms)).abs() < 3e-5);
    assert!((coarse_nll - enumerated_nll(&token_terms)).abs() < 3e-5);
    assert!(exact_nll > coarse_nll);
    let (forward, fields) = forward_hidden_target(&condition, &target, 1);
    assert_eq!(fields, 4);
    assert_eq!(forward.endpoint_pairs(0, 0), target.endpoint_pairs(0, 0));
    assert!((nll(&forward) - exact_nll).abs() < 3e-5);
}

#[test]
fn wave4b_rank_one_alias_support_uses_separate_endpoints_cpu() {
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let starts=[point(0,1),point(1,0)];
    let ends=[point(1,1),point(2,0)];
    let subject=starts.into_iter().flat_map(|start|ends.map(|end|[start,end])).collect();
    let object=[point(2,0),point(2,1)];
    let gold=[GoldTriplet::new([0,1,1],subject,vec![object])];
    let condition=ChainEvidence::hidden(1);
    let target=content_target(&condition,&[Some((0,0))],&gold,Vec::new(),true,0,3).unwrap();
    assert!(target.joint.slot_endpoint_pairs.is_empty());
    assert_eq!(target.joint.fields[0][1],FieldEvidence::EndpointValues(starts.to_vec()));
    assert_eq!(target.joint.fields[0][2],FieldEvidence::EndpointValues(ends.to_vec()));
    assert_eq!(target.positive_fields,CHAIN_FIELDS);
}

#[test]
fn wave5b_pointer_role_loss_credits_exact_pairs_and_gradients_cpu() {
    use dre_relations::chain_circuit::ByteConditionals;
    use dre_relations::field_state::FieldConstraint;
    let device=Device::cpu().autodiff();
    let layout=DocumentLayout::one_document_per_row(&[3,3],3);
    let plan=SlotPlan::queries(&layout,&[vec![2],vec![2]]).unwrap();
    let documents=std::array::from_fn::<_,2,_>(|row|SourcePointerDocument{
        row,document:0,first_token:0,text:"abc",token_offsets:&[(0,1),(1,2),(2,3)],
    });
    let context=SourcePointerContext::new(&plan,Tensor::zeros([2,3,4],&device),&documents,Tensor::zeros([4],&device)).unwrap();
    let domains=RelationDomains::all(&plan,2,0,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let subject=[[point(0,0),point(0,1)],[point(1,0),point(2,0)]];
    let object=[point(2,0),point(2,1)];
    let partial=GoldTriplet::new([0,1,1],subject.to_vec(),vec![object]);
    let same_start=GoldTriplet::new([1,0,1],vec![[point(0,1),point(2,0)],[point(1,0),point(2,0)]],vec![object]);
    let supplied=FieldConstraint{values:same_start.assignment(0),known:[false,true,false,true,true]};
    let state=MaskedState::hidden(&plan,&domains,&reference,2,0).unwrap()
        .with_supplied(&[None,None,Some(supplied),None],&reference,&domains).unwrap();
    let mut targets=Vec::new();
    add_role_pointer_targets(&mut targets,&state,0,0,&partial).unwrap();
    add_role_pointer_targets(&mut targets,&state,1,2,&same_start).unwrap();
    add_role_pointer_targets(&mut targets,&state,0,1,&GoldTriplet::new([0,1,0],subject.to_vec(),vec![object])).unwrap();
    assert_eq!(targets.len(),3);
    assert_eq!(targets[2].aliases,[[None,Some(point(2,0))]].into_iter().collect());
    let token_scores=std::array::from_fn(|_|Tensor::<3>::zeros([2,2,4],&device).detach().set_require_grad(true));
    let byte_queries=Tensor::<3>::zeros([4,4,context.byte_classes],&device).detach().set_require_grad(true);
    let heads=HeadOutputs{
        relations:Tensor::zeros([2,4],&device),no_relation:0,
        relation_log_potential:Tensor::zeros([2,2,2],&device),endpoint_log_potential:token_scores.clone(),
        byte_conditionals:ByteConditionals{queries:byte_queries.clone(),source:Tensor::zeros([2,4,context.byte_classes],&device)},
        transition_log_gates:Tensor::zeros([2,2,1,1],&device),initial_log_gates:Tensor::zeros([2,2,1],&device),
        virtual_evidence:None,
    };
    let losses=role_pointer_losses(&heads,&context.byte_outside,&targets,2);
    let actual=host(losses.clone().inner());
    // Four equiprobable tokens including NONE. The visible tokens have two legal offsets.
    // The subject has two paired events, the object one. The second row predicts just one end.
    let expected=[32.0f32.ln()+64.0f32.ln(),8.0f32.ln()];
    assert!(actual.into_iter().zip(expected).all(|(value,expected)|(value-expected).abs()<2e-6));
    let gradients=losses.sum().backward();
    let start=host(token_scores[0].grad(&gradients).unwrap());
    assert!(start[..4].iter().any(|g|g.abs()>0.0));
    assert!(start[4..].iter().all(|&g|g==0.0),"supplied and unplaced starts have no loss");
    let object=host(token_scores[2].grad(&gradients).unwrap());
    assert!(object[4..].iter().all(|&g|g==0.0),"fully supplied and unplaced object endpoints have no loss");
    let bytes=host(byte_queries.grad(&gradients).unwrap());
    assert!(bytes.iter().all(|g|g.is_finite()));
    assert!(bytes.iter().any(|g|g.abs()>0.0));
}

#[test]
fn wave5b_rated_negative_only_event_preserves_judgements_without_slots_cpu() {
    let s=[PointerEndpoint{token:0,byte_offset:0},PointerEndpoint{token:0,byte_offset:1}];
    let o=[PointerEndpoint{token:1,byte_offset:0},PointerEndpoint{token:1,byte_offset:1}];
    let absent=TupleSet{relations:vec![1],subjects:vec![s],objects:vec![o]};
    let target=content_target(&ChainEvidence::hidden(0),&[],&[],vec![absent.clone()],false,0,2).unwrap();
    assert_eq!(target.joint.absent,[absent.clone()]);
    assert!(target.joint.fields.is_empty());
    assert_eq!(target.variables(),0,"zero slots already satisfy the negative event");
    let target=content_target(&ChainEvidence::hidden(1),&[None],&[],vec![absent.clone()],false,0,2).unwrap();
    assert_eq!(target.joint.absent,[absent]);
    assert_eq!(target.joint.fields[0][0],FieldEvidence::Hidden,"the judgement does not make a whole slot EMPTY");
    assert_eq!(target.variables(),1);
}

#[test]
fn wave4b_factored_alias_draws_keep_the_legacy_tuple_order_cpu() {
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let pairs=|t|vec![[point(t+1,0),point(t+2,1)],[point(t,1),point(t+1,2)],[point(t,0),point(t+1,2)]];
    let fact=GoldTriplet::new([0,1,1],pairs(0),pairs(3));
    let mut legacy=Vec::new();
    for (s,&[ss,se]) in fact.subject_aliases.iter().enumerate() {
        for (o,&[os,oe]) in fact.object_aliases.iter().enumerate() {
            legacy.push((RawAlternative{
                tokens:[1,ss.token,se.token,os.token,oe.token],
                bytes:[ss.byte_offset,se.byte_offset,os.byte_offset,oe.byte_offset],
            },[s,o]));
        }
    }
    legacy.sort_unstable();
    assert_eq!(fact.subject_aliases.len()+fact.object_aliases.len(),6);
    assert_eq!(fact.alias_count(),legacy.len());
    for (rank,(alias,indices)) in legacy.iter().enumerate() {
        assert_eq!(fact.alias_rank(*indices),rank);
        assert_eq!(fact.assignment(rank).endpoints,alias.assignment().endpoints);
    }
    let subjects=[0,1];
    let objects=[0,2];
    for (rank,(_,indices)) in legacy.iter().filter(|(_,indices)|subjects.contains(&indices[0])&&objects.contains(&indices[1])).enumerate() {
        assert_eq!(fact.alias_indices(rank,&subjects,&objects),*indices);
    }
}

#[test]
fn wave4b_exposure_compaction_trims_tokens_and_keeps_none_and_relays_cpu() {
    let device=Device::cpu();
    let layout=DocumentLayout::one_document_per_row(&[3,1,1,1,1],3);
    let plan=SlotPlan::queries(&layout,&vec![vec![0];5]).unwrap();
    let documents=std::array::from_fn::<_,5,_>(|row|SourcePointerDocument{
        row,document:0,first_token:0,text:if row==0 {"abc"} else {"a"},
        token_offsets:if row==0 {&[(0,1),(1,2),(2,3)]} else {&[(0,1)]},
    });
    let source=SourcePointerContext::new(&plan,Tensor::zeros([5,3,2],&device),&documents,Tensor::ones([2],&device)).unwrap();
    let domains=(0..5).map(|row|(row,0,vec![0,1])).collect::<Vec<_>>();
    let all=ExposureRows::new((0..5).collect(),&layout,&source,&domains,&documents).unwrap();
    assert!(!compact_exposure(&all,&[0,1,2,3],&[1;5],&documents));
    assert!(compact_exposure(&all,&[0,1,2,3],&[1,1,1,1,2],&documents));
    assert!(compact_exposure(&all,&[1,2,3,4],&[1;5],&documents));
    let short=ExposureRows::new(vec![1,2,3,4],&layout,&source,&domains,&documents).unwrap();
    assert_eq!(short.source.none,1);
    assert_eq!(short.source.byte_classes,source.byte_classes);
    assert_eq!(short.source.values.dims(),[4,2,2]);
    use dre_relations::sparse_global_attention::SourceBank;
    let bank=|width|SourceBank{key:Tensor::zeros([5,1,width,2],&device),value:Tensor::zeros([5,1,width,2],&device)};
    let cache=TripletSourceCache {
        early_bank:bank(3),final_bank:bank(5),relay_slots_per_document:2,relay_docs_per_row:1,
        projected_relays:None,doc_offsets:(0..5).collect(),
        token_priors:Some(std::array::from_fn(|_|Tensor::<2>::from_floats([[0.5,0.0,0.0,2.0]],&device).expand([5,4]))),
        span_band:Some(Tensor::zeros([5,3,2],&device)),prepared_extraction:None,
    };
    let picked=exposure_cache(&cache,&short);
    assert_eq!(picked.early_bank.key.dims(),[4,1,1,2]);
    assert_eq!(picked.final_bank.key.dims(),[4,1,3,2]);
    assert_eq!(picked.span_band.unwrap().dims(),[4,1,2]);
    assert_eq!(host(picked.token_priors.unwrap()[0].clone()),[0.5,2.0].repeat(4));
}

#[test]
fn trust_is_an_explicit_distinct_inventory_not_a_source_or_count_cpu(){
    let (mut example,config)=example();
    assert!(example.trusted_facts.is_none());
    let partial=gold_identities(&example,&config).unwrap();
    assert_eq!(partial.len(),1);
    example.trusted_facts=Some(vec![partial[0],partial[0]]);
    assert_eq!(gold_identities(&example,&config).unwrap(),partial);
    example.trusted_facts=Some(vec![]);
    assert!(gold_identities(&example,&config).unwrap().is_empty());
}

#[test]
fn absent_products_are_disjoint_from_gold_and_each_other() {
    let gold = test_gold([0, 1, 3], vec![
        RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0; 4] },
    ]);
    let span=|start,end,offset|[PointerEndpoint{token:start,byte_offset:0},PointerEndpoint{token:end,byte_offset:offset}];
    let sets = vec![
        TupleSet { relations: vec![3], subjects: vec![span(1,2,0),span(7,8,0)], objects: vec![span(5,6,0),span(9,10,0)] },
        TupleSet { relations: vec![3], subjects: vec![span(1,2,0)], objects: vec![span(9,10,0),span(11,12,0)] },
        TupleSet { relations: vec![4], subjects: vec![span(1,2,0)], objects: vec![span(5,6,0)] },
        // Identical tokens but a different end byte: distinct from the positive.
        TupleSet { relations: vec![3], subjects: vec![span(1,2,0)], objects: vec![span(5,6,1)] },
    ];
    let result = disjoint_absence(sets, std::slice::from_ref(&gold));
    let mut seen = BTreeSet::new();
    for set in &result {
        assert_eq!(set.relations.len(), 1);
        assert_eq!(set.subjects.len(), 1);
        for &object in &set.objects {
            assert!(seen.insert((set.relations[0], set.subjects[0], object)), "overlapping absent tuple");
            assert!(!(set.relations[0]==3 && set.subjects[0]==span(1,2,0) && object==span(5,6,0)),"absent intersects fact");
        }
    }
    assert!(seen.contains(&(3,span(1,2,0),span(5,6,1))));
    assert_eq!(seen.len(),6);
}

/// The fresh draws are keyed by the document, never by packing: the same document at another
/// row or with another neighbour draws the same time, coin and masks.
#[test]
fn time_and_masks_are_keyed_by_the_document_cpu() {
    let (example, _) = example();
    let key = source_key(&example, 3, 7, 11);
    assert_eq!(key, source_key(&example, 3, 7, 11));
    assert_ne!(key, source_key(&example, 4, 7, 11));
    let times = (0..4096u64).map(|seed| f64::from(indexed_uniform(seed, key, 0, 0, 0, TIME_PURPOSE))).collect::<Vec<_>>();
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    assert!((mean - 0.5).abs() < 0.02 && times.iter().all(|t| (0.0..1.0).contains(t)), "t is uniform on [0,1): mean {mean}");
}

#[test]
fn forward_corruption_deletes_whole_facts_in_nested_lifetime_order_cpu(){
    let gold=(0..32).map(|label|test_gold([0,1,label], vec![RawAlternative{tokens:[label,0,0,1,1],bytes:[0,1,0,1]}])).collect::<Vec<_>>();
    let order=creation_order(gold.len(),331,7);
    let coarse=forward_slots(&gold,&order,0.8,331,7);let fine=forward_slots(&gold,&order,0.2,331,7);
    assert!(!coarse.is_empty() && coarse.len()<fine.len() && fine.len()<gold.len());
    for (earlier,later) in coarse.iter().zip(&fine){
        assert_eq!(earlier.fact,later.fact);
        for field in 0..5{assert!(!earlier.reveal[field] || later.reveal[field]);}
    }
}

/// H113 tests[0], check 1: a forward-corrupted row's stored levels are its keyed lifetime and field
/// uniforms (the uniform's midpoint, so every level is positive): a field is hidden exactly as the
/// forward corruption hides it, and the attached decision receives the hidden reveal range.
#[test]
fn h158_due_zero_forward_rows_reconstruct_keyed_reveal_levels_cpu(){
    let gold=(0..32).map(|label|test_gold([0,1,label], vec![RawAlternative{tokens:[label,0,0,1,1],bytes:[0,1,0,1]}])).collect::<Vec<_>>();
    let order=creation_order(gold.len(),331,7);
    for level in [0.8,0.5,0.2] {
        let survivors=forward_slots(&gold,&order,level,331,7);
        let mut hidden=Vec::new();
        for (survivor,&(fact,lifetime)) in survivors.iter().zip(&order) {
            assert_eq!(survivor.fact,fact,"slots hold the facts in descending lifetime order");
            for field in 0..CHAIN_FIELDS {
                let uniform=f64::from(indexed_uniform(331,7,0,survivor.fact,field,REVEAL_PURPOSE));
                assert_eq!(survivor.levels[field],lifetime*(uniform+0.5/16_777_216.0));
                assert!(survivor.levels[field]>0.0);
                assert_eq!(survivor.reveal[field],uniform>=level/lifetime);
                if !survivor.reveal[field] {hidden.push(survivor.levels[field]);}
            }
        }
        hidden.sort_by(f64::total_cmp);
        assert_eq!(forward_hidden_reveal_levels(&survivors),hidden.first().copied().zip(hidden.last().copied()),"level {level}");
    }
}

/// A one-row state over the two-token text "ab" with `labels` relation values (EMPTY last) and one
/// slot per assignment, the flagged fields shown at their assignment's values.
fn shown_state(labels:usize,assignments:&[Option<FieldAssignment>],reveal:&[[bool;5]])->MaskedState{
    supplied_state(labels,assignments,reveal,&vec![None;assignments.len()])
}

/// `shown_state` with the fields the caller supplies for each slot (`MaskedState::with_supplied`).
fn supplied_state(labels:usize,assignments:&[Option<FieldAssignment>],reveal:&[[bool;5]],
    supplied:&[Option<dre_relations::field_state::FieldConstraint>])->MaskedState{
    let device=Device::cpu().autodiff();
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![assignments.len()]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let context=SourcePointerContext::new(&plan,features,&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],Tensor::<1>::from_floats([0.0,0.0],&device)).unwrap();
    let domains=RelationDomains::all(&plan,labels,labels-1,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    MaskedState::revealed(&plan,&domains,&reference,labels,labels-1,assignments,reveal).unwrap()
        .with_supplied(supplied,&reference,&domains).unwrap()
}

#[test]
fn h154_label_regression_partial_placement_and_complete_witness_cpu() {
    use dre_relations::field_state::FieldConstraint;
    let alternative = |tokens| RawAlternative {
        tokens,
        bytes: [0, 1, 0, 1],
    };
    let gold = [test_gold([0, 1, 0], vec![alternative([0, 0, 0, 1, 1]), alternative([0, 0, 1, 1, 1])])];
    let fact = gold[0].assignment(0);
    let alias = gold[0].assignment(1);
    let order = [(0, 0.5)];
    let (seed, key) = (331, 7);
    let unknown = FieldAssignment {
        relation: 1,
        endpoints: fact.endpoints,
    };
    let state = shown_state(3, &[Some(unknown)], &[[true; CHAIN_FIELDS]]);
    let placed = placed_facts(&state, 0..1, &gold, &order, None, seed, key);
    assert!(
        matches!(placed[0], Some((0, _))),
        "at capacity the content matcher uses the only slot"
    );
    let mut targets = [[None; CHAIN_FIELDS]; 1];
    partial_remask_targets(&state, 0..1, &placed, &gold, &[], &mut targets).unwrap();
    assert_eq!(
        targets, [[None; CHAIN_FIELDS]; 1],
        "an unknown partial fact stays unscored"
    );

    let relation = [true, false, false, false, false];
    let state = shown_state(
        3,
        &[Some(fact.clone()), Some(fact.clone())],
        &[relation, [true; CHAIN_FIELDS]],
    );
    let placed = placed_facts(&state, 0..2, &gold, &order, None, seed, key);
    assert!(matches!(placed.as_slice(), [Some((0, _)), None]));
    let mut targets = [[None; CHAIN_FIELDS]; 2];
    partial_remask_targets(&state, 0..2, &placed, &gold, &[], &mut targets).unwrap();
    assert_eq!(
        targets,
        [[Some(false), None, None, None, None], [None; CHAIN_FIELDS]],
        "a partial assignment does not erase the sole complete witness"
    );

    let supplied = [
        None,
        None,
        Some(FieldConstraint {
            values: alias.clone(),
            known: [false, false, false, true, false],
        }),
        None,
    ];
    let state = supplied_state(
        3,
        &[
            Some(fact.clone()),
            Some(fact),
            Some(alias.clone()),
            Some(alias),
        ],
        &[
            relation,
            [true; CHAIN_FIELDS],
            [true; CHAIN_FIELDS],
            relation,
        ],
        &supplied,
    );
    let placed = placed_facts(&state, 0..4, &gold, &order, None, seed, key);
    let mut targets = [[None; CHAIN_FIELDS]; 4];
    partial_remask_targets(&state, 0..4, &placed, &gold, &[], &mut targets).unwrap();
    assert_eq!(
        targets,
        [
            [Some(false), None, None, None, None],
            [None; CHAIN_FIELDS],
            [Some(true), Some(true), Some(true), None, Some(true)],
            [None; CHAIN_FIELDS]
        ],
        "a complete alias repeats the protected witness, and a partial alias or supplied field is unscored"
    );
}

#[test]
fn h154_label_regression_uses_final_augmenting_assignment_cpu() {
    use dre_relations::field_state::FieldConstraint;
    let alternative = |tokens| RawAlternative {
        tokens,
        bytes: [0, 1, 0, 1],
    };
    let gold = [
        test_gold([0, 1, 0], vec![alternative([0, 0, 0, 1, 1])]),
        test_gold([0, 1, 1], vec![alternative([1, 0, 0, 1, 1])]),
    ];
    let fact = gold[0].assignment(0);
    let reversed = alternative([0, 1, 1, 0, 0]).assignment();
    let state = supplied_state(
        3,
        &[Some(fact.clone()), Some(reversed)],
        &[
            [false, true, false, false, false],
            [false, false, false, true, false],
        ],
        &[
            None,
            Some(FieldConstraint {
                values: fact,
                known: [true, false, false, false, false],
            }),
        ],
    );
    let placed = placed_facts(&state, 0..2, &gold, &[(0, 0.75), (1, 0.25)], None, 331, 7);
    assert_eq!(
        placed,
        vec![Some((1, 0)), Some((0, 0))],
        "augmentation moves the original keeper to fact 1"
    );
    let mut targets = [[None; CHAIN_FIELDS]; 2];
    partial_remask_targets(&state, 0..2, &placed, &gold, &[], &mut targets).unwrap();
    assert_eq!(
        targets,
        [[None, Some(false), None, None, None], [None; CHAIN_FIELDS]],
        "a supplied-only final assignment cannot establish that the generated field is wrong"
    );
}

#[test]
fn wave4b_partial_remask_labels_checked_and_invalid_spans_cpu() {
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let subject=[point(0,0),point(0,1)];
    let object=[point(1,0),point(1,1)];
    let gold=[GoldTriplet::new([0,1,0],vec![subject],vec![object])];
    let [ss,se]=subject;
    let [os,oe]=object;
    let assign=|relation,a,b|Some(FieldAssignment{relation,endpoints:[a,b,os,oe]});
    let state=shown_state(3,&[assign(1,ss,se),assign(0,oe,ss),assign(0,ss,point(2,0)),assign(0,ss,oe)],
        &[[true;CHAIN_FIELDS];4]);
    let absent=[TupleSet{relations:vec![1],subjects:vec![subject],objects:vec![object]}];
    let mut targets=[[None;CHAIN_FIELDS];4];
    partial_remask_targets(&state,0..4,&[None;4],&gold,&absent,&mut targets).unwrap();
    assert_eq!(targets[0],[Some(true);CHAIN_FIELDS]);
    assert_eq!(targets[1],[None,Some(true),Some(true),None,None]);
    assert_eq!(targets[2],[None,None,Some(true),None,None]);
    assert_eq!(targets[3],[None,None,Some(true),None,None]);
}

#[test]
fn wave4b_h154_complete_remask_targets_precede_newborn_displacement_cpu() {
    use dre_relations::field_state::FieldConstraint;
    let device = Device::cpu();
    let layout = DocumentLayout::one_document_per_row(&[2, 2], 2);
    let documents = std::array::from_fn::<_, 2, _>(|row| SourcePointerDocument {
        row,
        document: 0,
        first_token: 0,
        text: "ab",
        token_offsets: &[(0, 1), (1, 2)],
    });
    let frame = |counts: &[Vec<usize>]| {
        let plan = SlotPlan::queries(&layout, counts).unwrap();
        let domains = RelationDomains::all(&plan, 2, 1, &device);
        let context = SourcePointerContext::new(
            &plan,
            Tensor::zeros([2, 2, 2], &device),
            &documents,
            Tensor::zeros([2], &device),
        )
        .unwrap();
        let reference = FieldReference::new(&plan, &context).unwrap();
        (plan, domains, reference)
    };
    let gold = [test_gold([0, 1, 0], vec![RawAlternative {
            tokens: [0, 0, 0, 1, 1],
            bytes: [0, 1, 0, 1],
        }])];
    let fact = gold[0].assignment(0);
    let mut prediction = fact.clone();
    prediction.endpoints[0] = PointerEndpoint {
        token: 1,
        byte_offset: 0,
    };
    let supplied = Some(FieldConstraint {
        values: fact,
        known: [false, false, false, true, false],
    });
    let (before, before_domains, before_reference) = frame(&[vec![1], vec![1]]);
    let (after, after_domains, after_reference) = frame(&[vec![1], vec![2]]);
    let state = MaskedState::revealed(
        &before,
        &before_domains,
        &before_reference,
        2,
        1,
        &[None, Some(prediction)],
        &[[false; CHAIN_FIELDS], [true, true, false, false, false]],
    )
    .unwrap()
    .with_supplied(&[None, supplied], &before_reference, &before_domains)
    .unwrap();
    let order = [(0, 0.5)];
    let (pre_owner, post_owner) = (before.slots_per_row(), after.slots_per_row());
    let pre = placed_facts(
        &state,
        pre_owner..pre_owner + 1,
        &gold,
        &order,
        None,
        331,
        7,
    );
    assert_eq!(pre, vec![Some((0, 0))]);
    assert_eq!(
        remask_targets(&state, pre_owner, Some(&gold[0])).unwrap(),
        [Some(false), Some(true), None, None, None]
    );
    let expanded = state
        .expanded(&after, &after_domains, &after_reference)
        .unwrap();
    assert_ne!(pre_owner, post_owner);
    assert_eq!(
        expanded.revealed_indices()[post_owner],
        state.revealed_indices()[pre_owner]
    );
    assert_eq!(
        expanded.supplied_indices()[post_owner],
        state.supplied_indices()[pre_owner]
    );
    let placed = placed_facts(
        &expanded,
        post_owner..post_owner + 2,
        &gold,
        &order,
        None,
        331,
        7,
    );
    assert_eq!(placed, vec![None, Some((0, 0))]);
    let content = content_target(
        &ChainEvidence::hidden(2),
        &placed,
        &gold,
        Vec::new(),
        true,
        1,
        after.tokens(),
    ).unwrap();
    assert_eq!(content.joint.fields[0][0], FieldEvidence::Values(vec![1]));
    let mut targets = [[None; CHAIN_FIELDS]; 2];
    complete_remask_targets(
        &state,
        pre_owner..pre_owner+1,
        &gold,
        &mut targets[pre_owner..pre_owner + 1],
    )
    .unwrap();
    assert_eq!(
        targets,
        [
            [None; CHAIN_FIELDS],
            [Some(false), Some(true), None, None, None]
        ],
        "the existing slot keeps its correct relation and reopens its wrong boundary"
    );
}

/// H120: on a forward row the survivors hold the first slots in descending lifetime order, and
/// every newborn slot is taught the next deleted fact in that order under its keyed alias. Spare
/// newborn slots get no fact, and with fewer newborn slots than deleted facts the lowest
/// lifetimes stay without a slot.
#[test]
fn forward_rows_teach_newborn_slots_the_deleted_facts_in_lifetime_order_cpu(){
    let labels=33;
    // Two aliases per fact at the same raw boundaries.
    let gold=(0..labels-1).map(|label|test_gold([0,1,label], vec![
        RawAlternative{tokens:[label,0,0,1,1],bytes:[0,1,0,1]},RawAlternative{tokens:[label,0,1,1,1],bytes:[0,0,0,1]}])).collect::<Vec<_>>();
    let (seed,key,level)=(331,7,0.8);
    let order=creation_order(gold.len(),seed,key);
    assert!(order.windows(2).all(|pair|pair[0].1>=pair[1].1),"highest lifetime first");
    assert!(order.iter().enumerate().all(|(i,&(fact,_))|fact==i),"H123: facts stay in canonical source order");
    let mut raw_lifetimes=(0..gold.len()).map(|fact|f64::from(indexed_uniform(seed,key,0,fact,0,LIFETIME_PURPOSE))).collect::<Vec<_>>();
    raw_lifetimes.sort_unstable_by(|a,b|b.total_cmp(a));
    assert_eq!(order.iter().map(|&(_,tau)|tau).collect::<Vec<_>>(),raw_lifetimes,"lifetimes are exact descending order statistics");
    let survivors=forward_slots(&gold,&order,level,seed,key);
    let kept=survivors.len();
    assert!(kept>0&&kept+1<gold.len(),"the level keeps some facts and deletes at least two: {kept}");
    assert!(order.iter().enumerate().all(|(position,&(_,lifetime))|(position<kept)==(lifetime>=level)),"the survivors are the lifetimes that reach the level");
    for slots in [kept,kept+1,gold.len(),gold.len()+2] {
        let (mut assignments,mut reveal)=(vec![None;slots],vec![[false;5];slots]);
        for (slot,survivor) in survivors.iter().enumerate(){
            assignments[slot]=Some(gold[survivor.fact].assignment(survivor.alias));
            reveal[slot]=survivor.reveal;
        }
        let placed=placed_facts(&shown_state(labels,&assignments,&reveal),0..slots,&gold,&order,Some(survivors.as_slice()),seed,key);
        assert_eq!(placed.len(),slots);
        for (slot,target) in placed.iter().enumerate(){
            assert_eq!(*target,order.get(slot).map(|&(fact,_)|(fact,drawn_alias(seed,key,fact,2))),"slot {slot} of {slots}");
        }
    }
}

/// H120: on an own-trajectory row a slot whose shown values agree with a labelled fact keeps one,
/// whatever the fact's lifetime, under an alias that agrees with what it shows; of two facts it
/// agrees with and no other slot wants, it keeps the higher lifetime. The fully hidden slots,
/// newborns included, take the uncovered facts in descending lifetime order. A slot agreeing with
/// no fact (another relation, or a shown EMPTY) takes a fact only after the hidden slots; the
/// placement does not read whether the record is complete. The facts on the keeping and hidden
/// slots before the opening number what the count target calls covered.
#[test]
fn own_rows_keep_consistent_slots_and_fill_hidden_slots_in_lifetime_order_cpu(){
    let (labels,seed)=(5,331);
    let one=|tokens:[usize;5]|RawAlternative{tokens,bytes:[0,1,0,1]};
    // Subject "a" with object "b", or the reverse; fact 4's object is also mentioned as "ab".
    let gold=vec![test_gold([0,1,0], vec![one([0,0,0,1,1])]),test_gold([1,0,0], vec![one([0,1,1,0,0])]),
        test_gold([0,1,1], vec![one([1,0,0,1,1])]),test_gold([1,0,1], vec![one([1,1,1,0,0])]),
        test_gold([0,1,2], vec![one([2,0,0,1,1]),one([2,0,0,0,1])])];
    let value=|fact:usize,alias:usize|gold[fact].assignment(alias);
    let relation_only=[true,false,false,false,false];
    let other=FieldAssignment{relation:3,endpoints:value(0,0).endpoints};
    let empty=FieldAssignment{relation:labels-1,endpoints:value(0,0).endpoints};
    // Slot 0 shows relation 1 (facts 2 and 3), slot 1 nothing, slot 2 a relation no fact has, slot 3
    // all of fact 0, slot 4 EMPTY, slot 5 relation 2 with the object start of fact 4's second alias.
    // Later slots are newborn.
    let state=|slots:usize|{
        let mut assignments=vec![Some(value(2,0)),None,Some(other.clone()),Some(value(0,0)),Some(empty.clone()),Some(value(4,1))];
        let mut reveal=vec![relation_only,[false;5],relation_only,[true;5],relation_only,[true,false,false,true,false]];
        assignments.resize(slots,None);reveal.resize(slots,[false;5]);
        shown_state(labels,&assignments,&reveal)
    };
    for key in 0..24u64 {
        let order=creation_order(gold.len(),seed,key);
        let facts=order.iter().map(|&(fact,_)|fact).collect::<Vec<_>>();
        let kept=*facts.iter().find(|&&fact|fact==2||fact==3).unwrap();
        let waiting=facts.iter().copied().filter(|&fact|fact==1||(fact!=kept&&(fact==2||fact==3))).collect::<Vec<_>>();
        let placed=|slots:usize|placed_facts(&state(slots),0..slots,&gold,&order,None,seed,key);
        let (keeps,whole,alias)=(Some((kept,0usize)),Some((0usize,0usize)),Some((4usize,1usize)));
        let (first,second)=(Some((waiting[0],0usize)),Some((waiting[1],0usize)));
        let before=placed(6);
        assert_eq!(before,vec![keeps,first,second,whole,None,alias],"key {key}: before the opening, the slot of another relation takes what the hidden slot left");
        assert_eq!(placed(7),vec![keeps,first,None,whole,None,alias,second],"key {key}: the newborn slot comes first");
        assert_eq!(placed(8),vec![keeps,first,None,whole,None,alias,second,None],"key {key}: two newborn slots");
        // One rule for count and content: the count target's covered facts are those on the keeping and hidden slots.
        let covered=own_coverage(&state(6),0..6,&gold)[0];
        assert_eq!((covered,[0,1,3,5].iter().filter(|&&slot|before[slot].is_some()).count()),(4,4),"key {key}");
    }
}

/// H120: slots that can hold different facts each get one whenever a one-to-one placement exists,
/// whichever fact has the higher lifetime. Slots differ only through values the caller supplied
/// for them (`MaskedState::with_supplied`; training supplies none, and extraction's mention pairs
/// are the document's, the same for every slot). Fact 0 can go on either slot, fact 1 on slot 0
/// alone. First row: neither slot keeps a fact; taking the facts one at a time left fact 1
/// without a slot when fact 0 had the higher lifetime. Second row: slot 0 keeps whichever fact has
/// the higher lifetime and exchanges it for the other when slot 1 can hold only the one it kept.
#[test]
fn slots_that_hold_different_facts_each_get_one_in_either_lifetime_order_cpu(){
    use dre_relations::field_state::FieldConstraint;
    let labels=5;
    let one=|tokens:[usize;5]|RawAlternative{tokens,bytes:[0,1,0,1]};
    // Subject "a" and object "b" under relations 0 and 1.
    let gold=vec![test_gold([0,1,0], vec![one([0,0,0,1,1])]),test_gold([0,1,1], vec![one([1,0,0,1,1])])];
    let fact=gold[0].assignment(0);
    // A relation no fact has, and an assignment whose object starts at "a", where no fact's does.
    let other=FieldAssignment{relation:3,endpoints:fact.endpoints};
    let reversed=one([0,1,1,0,0]).assignment();
    let (relation,subject,object)=([true,false,false,false,false],[false,true,false,false,false],[false,false,false,true,false]);
    let supplied=|known:[bool;5]|Some(FieldConstraint{values:fact.clone(),known});
    // In both rows slot 1 is given relation 0 (fact 0 alone) and shows an object start of neither fact, so it keeps nothing.
    let rows=[
        // Slot 0 is given the subject start (both facts) and shows the relation of neither.
        supplied_state(labels,&[Some(other),Some(reversed.clone())],&[relation,object],&[supplied(subject),supplied(relation)]),
        // Slot 0 is given nothing and shows the subject start of both facts: it keeps one.
        supplied_state(labels,&[Some(fact.clone()),Some(reversed)],&[subject,object],&[None,supplied(relation)]),
    ];
    for (row,state) in rows.iter().enumerate() {
        for order in [[(0usize,0.75),(1,0.25)],[(1,0.75),(0,0.25)]] {
            assert_eq!(placed_facts(state,0..2,&gold,&order,None,331,7),vec![Some((1,0)),Some((0,0))],"row {row}, fact {} has the higher lifetime",order[0].0);
        }
    }
}

/// H120: without caller-supplied values every free slot can hold every fact, so placing the facts
/// one-to-one moves none of them: the k-th free slot (the hidden and newborn slots in slot order,
/// then the slot that shows a value and keeps no fact) takes the k-th waiting fact in lifetime
/// order, with fewer free slots than waiting facts, as many, and more.
#[test]
fn rows_without_supplied_values_give_the_k_th_free_slot_the_k_th_waiting_fact_cpu(){
    let (labels,seed)=(8,331);
    let gold=(0..6).map(|label|test_gold([0,1,label], vec![RawAlternative{tokens:[label,0,0,1,1],bytes:[0,1,0,1]}])).collect::<Vec<_>>();
    let whole=gold[0].assignment(0);
    let other=FieldAssignment{relation:6,endpoints:whole.endpoints};
    for key in 0..8u64 {
        let order=creation_order(gold.len(),seed,key);
        let waiting=order.iter().map(|&(fact,_)|fact).filter(|&fact|fact!=0).collect::<Vec<_>>();
        for slots in [2,3,5,7,9] {
            // Slot 0 shows all of fact 0 and keeps it; slot 1 shows a relation no fact has; the others are hidden.
            let (mut assignments,mut reveal)=(vec![Some(whole.clone()),Some(other.clone())],vec![[true;5],[true,false,false,false,false]]);
            assignments.resize(slots,None);reveal.resize(slots,[false;5]);
            let mut expected=vec![None;slots];
            expected[0]=Some((0,0));
            for (slot,&fact) in (2..slots).chain([1]).zip(&waiting) {expected[slot]=Some((fact,0));}
            assert_eq!(placed_facts(&shown_state(labels,&assignments,&reveal),0..slots,&gold,&order,None,seed,key),expected,"key {key}, {slots} slots");
        }
    }
}

/// H120: the placement reads the shown values and the keyed forward draws only. A state that also
/// carries a head's soft mask (the model's marginals) is placed exactly as the same state without
/// it, for two differently initialised heads; the same key repeats the placement, and another
/// document occurrence or seed orders the facts differently.
#[test]
fn placement_reads_no_model_output_and_repeats_under_the_same_key_cpu(){
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::cpu().autodiff();
    let no_relation=2;
    let one=|tokens:[usize;5]|test_gold([0,1,tokens[0]], vec![RawAlternative{tokens,bytes:[0,1,0,1]}]);
    let gold=vec![one([0,0,0,1,1]),one([1,1,1,0,0]),one([1,0,0,1,1]),one([0,1,1,0,0])];
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![4]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let shown=gold[1].assignment(0);
    let mut placements=Vec::new();
    for head_seed in [73,91] {
        device.seed(head_seed);
        let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
            .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
        let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
            row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val()).unwrap();
        let domains=RelationDomains::all(&plan,3,no_relation,&device);
        let reference=FieldReference::new(&plan,&context).unwrap();
        // Slot 0 shows the relation of facts 1 and 2; the other three slots are hidden.
        let plain=MaskedState::revealed(&plan,&domains,&reference,3,no_relation,
            &[Some(shown.clone()),None,None,None],&[[true,false,false,false,false],[false;5],[false;5],[false;5]]).unwrap();
        let cache=head.prepare(features.clone(),features.clone(),None,&layout);
        let pre=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&plain,&reference,1.0).unwrap();
        let marginals=pre.own_canonical_marginals(&plain,&reference).unwrap();
        let soft=plain.clone().with_soft_mask(pre.soft_mask(&marginals,&reference));
        assert!(soft.soft_mask().is_some());
        let order=creation_order(gold.len(),331,7);
        let none:&[Survivor]=&[];
        for survivors in [None,Some(none)] {
            let placed=placed_facts(&plain,0..4,&gold,&order,survivors,331,7);
            assert_eq!(placed_facts(&soft,0..4,&gold,&order,survivors,331,7),placed,"the soft mask changes nothing");
            assert_eq!(placed_facts(&soft,0..4,&gold,&creation_order(gold.len(),331,7),survivors,331,7),placed,"the same key repeats the placement");
            assert_eq!(placed.iter().flatten().count(),4,"four slots take the four facts");
            placements.push(placed);
        }
    }
    assert_eq!(placements[..2],placements[2..],"another head places the same facts");
    let facts=|seed:u64,key:u64|creation_order(32,seed,key).into_iter().map(|(fact,_)|fact).collect::<Vec<_>>();
    let lifetimes=|seed:u64,key:u64|creation_order(32,seed,key).into_iter().map(|(_,tau)|tau).collect::<Vec<_>>();
    assert_eq!(facts(331,7),(0..32).collect::<Vec<_>>(),"H123: facts stay in canonical source order");
    assert_eq!(lifetimes(331,7),lifetimes(331,7));
    assert_ne!(lifetimes(331,7),lifetimes(331,8),"another document occurrence draws different order-statistic lifetimes");
    assert_ne!(lifetimes(331,7),lifetimes(332,7),"another seed draws different order-statistic lifetimes");
}

/// H123: `gold_triplets` sorts facts deterministically by minimum alias source span coordinates
/// (with `[subject_entity, object_entity]` tie-breaker) and keeps `entity_triple` locked to each fact.
#[test]
fn gold_triplets_sort_in_canonical_source_order_with_aligned_identities_cpu(){
    let mut gold = vec![
        test_gold([2, 0, 1], vec![RawAlternative { tokens: [1, 3, 4, 0, 1], bytes: [0, 0, 0, 0] }]),
        test_gold([1, 2, 2], vec![RawAlternative { tokens: [2, 0, 1, 3, 4], bytes: [0, 0, 0, 0] }]),
        test_gold([0, 2, 1], vec![RawAlternative { tokens: [1, 0, 1, 3, 4], bytes: [0, 0, 0, 0] }]),
        test_gold([3, 4, 1], vec![
            RawAlternative { tokens: [1, 5, 6, 7, 8], bytes: [0, 0, 0, 0] },
            RawAlternative { tokens: [1, 0, 0, 1, 2], bytes: [0, 1, 0, 0] },
        ]),
    ];
    gold.sort_unstable_by_key(GoldTriplet::source_order_key);
    let ordered: Vec<[usize; 3]> = gold.iter().map(|f| f.entity_triple).collect();
    // Fact [3,4,1] has minimum alias starting at (0,0)-(0,1), then [0,2,1] (0,0)-(1,0) label 1,
    // then [1,2,2] (0,0)-(1,0) label 2, then [2,0,1] (3,0)-(4,0).
    assert_eq!(ordered, vec![[3, 4, 1], [0, 2, 1], [1, 2, 2], [2, 0, 1]]);
    assert!(gold.iter().all(|f| f.entity_triple[2] == f.label));
}

/// Four trusted facts, one covered, one slot left: the count term is skipped and the document is
/// counted under `missing_beyond_capacity` in the training report, never a failed batch.
#[test]
fn count_target_beyond_capacity_is_counted_and_skipped_cpu(){
    let q=Tensor::<1>::from_floats([-0.1f32,-2.5],&Device::cpu());
    assert!(matches!(supervised_count(true,4,1,&q).unwrap(),CountTarget::BeyondCapacity));
    assert!(matches!(supervised_count(true,2,1,&q).unwrap(),CountTarget::Scored{missing:1,..}));
    let mut values=[0.0f64;JOINT_METRIC_WIDTH];
    values[DenoisingMetric::CountOverflows as usize]=1.0;
    let report=denoising_values_report(&values);
    assert_eq!((report["missing_beyond_capacity"].as_f64(),report["count_targets"].as_f64()),(Some(1.0),Some(0.0)));
}

/// Consumer regression on a real head and a duplicate-bearing pre-birth state. Both
/// label modes see the very same detached opening and materialized content joint.
#[test]
fn slot_born_trusted_vs_partial_consumer_cpu(){
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::cpu().autodiff();
    device.seed(73);
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let before=3;let cap=5;let no_relation=2;
    let plan=SlotPlan::queries(&layout.host,&[vec![before]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]
    }],head.pointer_head.none.val()).unwrap();
    let domains=RelationDomains::all(&plan,3,no_relation,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let gold=vec![test_gold([0,1,0], vec![
        RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]},
        RawAlternative{tokens:[0,0,1,1,1],bytes:[0,0,0,1]}]),
        test_gold([1,0,1], vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}])];
    // A later alias at the same raw boundary is still this fact, not another identity.
    let dup=gold[0].assignment(1);
    let state=MaskedState::revealed(&plan,&domains,&reference,3,no_relation,
        &[Some(dup.clone()),Some(dup),None],&[[true;5],[true;5],[false;5]]).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let prior=CountPriorInput::h070_document(0,0,"redocred","en",2,cap).unwrap();
    let (pre,_)=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,1.0,std::slice::from_ref(&prior),true).unwrap();
    let plain_state=state.detached_for(false);
    let (plain,_)=head.valid().step_with_count_inputs(&plan,&plan.tensors(&device).without_autodiff(),
        &cache.without_autodiff(),&context.without_autodiff(),&relations.clone().inner(),&domains,
        &plain_state,plain_state.reference(),1.0,&[prior],false).unwrap();
    assert_eq!(host(pre.missing_count_laws.as_ref().unwrap()[0].log_probabilities.clone().inner()),
        host(plain.missing_count_laws.as_ref().unwrap()[0].log_probabilities.clone()));
    assert!(plain.remask_logits.is_none());
    let [decision]=crate::extract::pre_openings(&pre,&[crate::extract::OpeningRow{row:0,level:0.5,key:73,call:1,hidden_reveal_levels:None}],31).unwrap()
        .try_into().unwrap_or_else(|_|panic!("one decision"));
    // Two revealed duplicates of fact 0 and one hidden slot: the hidden slot is consistent with
    // fact 1, so both facts are covered and the own target is 0 (H089).
    let slots=consistent_slots(&state,0..state.owners(),&gold);
    let covered=pre_opening_missing_target(&[0,1],&slots).covered_identities.len();
    assert_eq!(covered,2);
    let q=&pre.missing_count_laws.as_ref().unwrap()[0].log_probabilities;
    let CountTarget::Scored{missing,nll:count_nll}=supervised_count(true,gold.len(),covered,q).unwrap() else{panic!("trusted target fits")};
    assert_eq!(missing,0);assert!(host(count_nll.clone().inner())[0].is_finite());
    assert!(matches!(supervised_count(false,gold.len(),covered,q).unwrap(),CountTarget::Unknown));
    assert!(matches!(supervised_count(true,cap+1,covered,q).unwrap(),CountTarget::BeyondCapacity));
    let after=before+decision.openings;
    let post_plan=SlotPlan::queries(&layout.host,&[vec![after]]).unwrap();
    let post_context=context.with_plan(&post_plan).unwrap();
    let post_domains=RelationDomains::all(&post_plan,3,no_relation,&device);
    let post_ref=FieldReference::new(&post_plan,&post_context).unwrap();
    let post_state=state.expanded(&post_plan,&post_domains,&post_ref).unwrap();
    let post=head.step(&post_plan,&post_plan.tensors(&device),&cache,&post_context,&relations,
        &post_domains,&post_state,&post_ref,1.0).unwrap();
    let documents=post.call.documents();
    let evidence=post_state.to_chain_evidence(documents).remove(0);
    let condition=supplied_condition(evidence,&post_state,&documents[0],post.hidden.dims()[1]);
    // An own-trajectory row: slot 0 keeps fact 0, the hidden slot 2 takes fact 1, and no fact is
    // left for the repeat in slot 1 or for a newborn slot.
    let placed=placed_facts(&post_state,0..after,&gold,&creation_order(gold.len(),31,73),None,31,73);
    assert_eq!(placed.iter().map(|target|target.map(|(fact,_)|fact)).collect::<Vec<_>>(),
        [Some(0usize),None,Some(1)].into_iter().chain(std::iter::repeat_n(None,after-before)).collect::<Vec<_>>());
    let span=|token|[PointerEndpoint{token,byte_offset:0},PointerEndpoint{token,byte_offset:1}];
    let negative=TupleSet{relations:vec![1],subjects:vec![span(0)],objects:vec![span(1)]};
    let partial=content_target(&condition,&placed,&gold,vec![negative.clone()],false,no_relation,context.none).unwrap();
    let trusted=content_target(&condition,&placed,&gold,Vec::new(),true,no_relation,context.none).unwrap();
    assert_eq!(partial.joint.absent,vec![negative]);
    assert_eq!((partial.empties,trusted.empties),(0,after-2));
    for (slot,placement) in placed.iter().enumerate(){
        if placement.is_none(){
            assert_eq!(partial.joint.fields[slot],condition.fields[slot]);
            assert_eq!(trusted.joint.fields[slot][0],FieldEvidence::Values(vec![no_relation]));
        }
    }
    for target in [trusted,partial]{
        assert!(target.joint.fields.iter().flatten().any(|f|matches!(f,FieldEvidence::EndpointValues(_))));
        // Partition one token event into its exact legal byte outcomes. Checked
        // negatives may give those outcomes different weights even within one token.
        let mut event=target.joint;
        let (slot,field,token)=event.fields.iter().enumerate().find_map(|(slot,fields)|
            fields.iter().enumerate().find_map(|(field,evidence)|match evidence {
                FieldEvidence::EndpointValues(points) if matches!(condition.fields[slot][field], FieldEvidence::Hidden) =>
                    Some((slot,field,points[0].token)),
                _=>None,
            })).unwrap();
        let evidence=std::slice::from_ref(&condition);
        let nll=|event:&ChainEvidence|f64::from(host(post.call.event_nll(std::slice::from_ref(event),evidence).inner())[0]);
        let exact=nll(&event);
        event.fields[slot][field]=FieldEvidence::Values(vec![token]);
        let coarse=nll(&event);
        let mut total=0.0;
        for &point in post_ref.legal_pairs(slot).iter().filter(|p|p.token==token) {
            event.fields[slot][field]=FieldEvidence::EndpointValues(vec![point]);
            total+=(coarse-nll(&event)).exp();
        }
        assert!(exact.is_finite() && exact>=coarse-1e-5 && (total-1.0).abs()<1e-4,
            "joint NLL {exact}, token NLL {coarse}, conditional byte mass {total}");
    }
    let grads=GradientsParams::from_grads(count_nll.backward(),&head);
    let residual=host(grads.get::<2>(head.count_output.weight.id).expect("trusted pre-birth count reaches residual weights"));
    assert!(residual.iter().all(|v|v.is_finite()) && residual.iter().any(|&v|v!=0.0));
    let revision=remask_loss(pre.remask_logits.unwrap(),&[[Some(true);CHAIN_FIELDS],[Some(false);CHAIN_FIELDS],[None;CHAIN_FIELDS]]);
    let grads=revision.sum().backward();
    assert!(pre.hidden.grad(&grads).is_none());
    let grads=GradientsParams::from_grads(grads,&head);
    assert!(grads.get::<2>(head.remask_out.weight.id).is_some());
    assert!(grads.get::<2>(head.count_output.weight.id).is_none());
}

/// T09 keeps the original full target, weighting only the forward survivors' hidden
/// fields. Newborn content, EMPTY, checked negatives and alias-union repeat exclusions
/// remain in the unit-weight conditional remainder; own rows have no forward term.
#[test]
fn forward_hidden_partition_keeps_newborns_and_exclusions_at_unit_weight_cpu(){
    let gold=vec![test_gold([0,1,1], vec![
        RawAlternative{tokens:[1,0,0,1,1],bytes:[0,1,0,1]},
        RawAlternative{tokens:[1,0,1,1,1],bytes:[0,0,0,1]}]),
        test_gold([1,0,2], vec![RawAlternative{tokens:[2,1,1,0,0],bytes:[0,1,0,1]}])];
    let mut condition=ChainEvidence::hidden(3);
    condition.fields[0][0]=FieldEvidence::Values(vec![1]);
    let negative=TupleSet{relations:vec![2],subjects:placed_tuples(&gold[0]).subjects,objects:placed_tuples(&gold[0]).objects};
    for complete in [false,true] {
        let full=content_target(&condition,&[Some((0,0)),Some((1,0)),None],&gold,vec![negative.clone()],complete,0,2).unwrap();
        let original=full.joint.clone();
        let (bound,fields)=forward_hidden_target(&condition,&full.joint,1);
        assert_eq!(fields,4);
        assert_eq!(bound.fields[0],full.joint.fields[0],"exact byte targets retained");
        assert_eq!(bound.endpoint_pairs(0,0),full.joint.endpoint_pairs(0,0));
        assert_eq!(&bound.fields[1..],&condition.fields[1..],"newborn and spare slots excluded from B");
        assert_eq!(bound.absent,condition.absent,"checked negatives remain in the remainder");
        assert_eq!(bound.slot_absent,condition.slot_absent,"repeat alias unions remain in the remainder");
        assert_eq!(full.joint,original,"partition never changes the original target");
        let (own,fields)=forward_hidden_target(&condition,&full.joint,0);
        assert_eq!((own,fields),(condition.clone(),0));
        let (observed,fields)=forward_hidden_target(&full.joint,&full.joint,1);
        assert_eq!((observed,fields),(full.joint,0),"fully supplied fields are not reweighted");
    }
}

#[test]
fn h160_survival_exposure_weight_keeps_endpoints_finite_and_own_rows_unit_cpu() {
    let weight = |level| 1.0 + forward_hidden_extra_weight(false, level);
    assert_eq!(weight(0.0), 100.0);
    assert_eq!(weight(0.001), 100.0);
    assert_eq!(weight(1.0), 1.0);
    assert!((weight(0.01) * 0.01 * 100.0_f64.ln() - 1.0).abs() < 1e-12);
    assert!((weight(0.2) * 0.2 * 5.0_f64.ln() - 1.0).abs() < 1e-12);
    for level in [(-1.0_f64).exp(), 0.7, 1.0] {
        assert!((weight(level) - level.recip()).abs() < 1e-12);
    }
    for level in [0.0, 0.001, 0.01, 0.2, 1.0] {
        assert_eq!(forward_hidden_extra_weight(true, level), 0.0);
    }
}

#[test]
fn h160_own_content_conditions_only_on_supplied_fields_cpu() {
    use dre_relations::field_state::FieldConstraint;
    use dre_relations::triplet_head::TripletDenoiserConfig;

    let device=Device::cpu().autodiff();
    device.seed(119);
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val()).unwrap();
    let domains=RelationDomains::all(&plan,3,2,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let hidden=MaskedState::hidden(&plan,&domains,&reference,3,2).unwrap();
    let pre=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&hidden,&reference,1.0).unwrap();
    // The first slot has soft endpoint evidence, and the second stays completely hidden.
    let soft=pre.soft_mask(&pre.own_canonical_marginals(&hidden,&reference).unwrap(),&reference).kept(&[true,false]);
    let clean=RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]};
    let clean_assignment=clean.assignment();
    let hidden_clean=RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]};
    let hidden_ends=hidden_clean.assignment().endpoints;
    let mut prediction=clean_assignment.clone();
    prediction.endpoints[1]=PointerEndpoint{token:1,byte_offset:1};
    let supplied=[Some(FieldConstraint{values:clean_assignment.clone(),known:[true,false,false,false,false]}),None];
    let mut state=MaskedState::revealed(&plan,&domains,&reference,3,2,&[Some(prediction),None],&[[false,true,true,false,false],[false;5]]).unwrap()
        .with_supplied(&supplied,&reference,&domains).unwrap().with_soft_mask(soft);
    let ends=clean_assignment.endpoints;
    state.with_supplied_mentions(0,Some(vec![[ends[0],ends[1]],[ends[2],ends[3]],[ends[0],ends[3]]])).unwrap();
    let post=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,1.0).unwrap();
    let documents=post.call.documents();
    let observed=state.to_chain_evidence(documents).remove(0);
    let condition=supplied_condition(observed.clone(),&state,&documents[0],plan.slots_per_row());
    let mut expected_condition=ChainEvidence::hidden(2);
    expected_condition.fields[0][0]=FieldEvidence::Values(vec![0]);
    expected_condition.supplied_endpoint_mentions=state.supplied_endpoint_mentions(0).map(<[_]>::to_vec);
    assert_eq!(condition,expected_condition);
    assert_eq!(observed.fields[0][0],condition.fields[0][0]);
    assert!(matches!(observed.fields[0][1],FieldEvidence::EndpointValues(_)));
    assert!(matches!(observed.fields[0][2],FieldEvidence::EndpointValues(_)));
    let gold=[test_gold([0,1,0], vec![clean]),
        test_gold([1,0,1], vec![hidden_clean])];
    let target=content_target(&condition,&[Some((0,0)),Some((1,0))],&gold,Vec::new(),false,2,context.none).unwrap();
    assert_eq!(target.positive_fields,9);
    let mut expected_target=expected_condition.clone();
    for (field,endpoint) in expected_target.fields[0][1..].iter_mut().zip(ends) {
        *field=FieldEvidence::EndpointValues(vec![endpoint]);
    }
    expected_target.fields[1][0]=FieldEvidence::Values(vec![1]);
    for (field,endpoint) in expected_target.fields[1][1..].iter_mut().zip(hidden_ends) {
        *field=FieldEvidence::EndpointValues(vec![endpoint]);
    }
    assert_ne!(observed.fields[0][2],expected_target.fields[0][2]);
    let value=post.call.event_nll(&[target.joint],&[condition]);
    let expected=post.call.event_nll(&[expected_target],&[expected_condition]);
    assert!(host(value.clone().inner())[0].is_finite());
    assert_eq!(host(value.clone().inner()),host(expected.clone().inner()));
    let gradients=(value-expected).sum().backward();
    let query=head.pointer_head.subject_start_query.weight.val();
    let delta=query.grad(&gradients).unwrap();
    assert!(host(delta).iter().all(|value|value.abs()<1e-6));
}

/// Exact same-C partition values, neural gradients and both intrinsic flow channels on
/// a tiny real soft-masked head. The count score has derivative 1/D, never w(t)/D.
#[test]
fn forward_hidden_chain_rule_matches_neural_gradients_and_intrinsic_flows_cpu(){
    use burn::module::{Module,ModuleVisitor,Param};
    use dre_relations::triplet_head::TripletDenoiserConfig;
    let device=Device::cpu().autodiff();device.seed(91);
    for complete in [false,true] {for own in [false,true] {
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![3]]).unwrap();
    let features=Tensor::<3>::from_floats([[[-1.0,0.2],[1.0,-0.3]]],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val()).unwrap();
    let domains=RelationDomains::all(&plan,3,2,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,3,2).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let pre=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&hidden,&reference,1.0).unwrap();
    let marginals=pre.own_canonical_marginals(&hidden,&reference).unwrap();
    let state=hidden.with_soft_mask(pre.soft_mask(&marginals,&reference));
    let post=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,1.0).unwrap();
    let gold=vec![test_gold([0,1,0], vec![RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]}]),
        test_gold([1,0,1], vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}])];
    let condition=ChainEvidence::hidden(3);
    let negative=TupleSet{relations:vec![1],subjects:placed_tuples(&gold[0]).subjects,objects:placed_tuples(&gold[0]).objects};
        let target=content_target(&condition,&[Some((0,0)),Some((1,0)),None],&gold,vec![negative.clone()],complete,2,context.none).unwrap();
        let (bound,fields)=forward_hidden_target(&condition,&target.joint,if own {0} else {1});
        assert_eq!(fields,if own {0} else {5});
        let (targets,conditions,bounds)=([target.joint],[condition.clone()],[bound]);
        let extra=forward_hidden_extra_weight(own,0.2);
        let normalizer=7.0;
        let count=Tensor::<1>::from_floats([0.7],&device).require_grad();
        let (full,full_leaves)=post.call.event_nll_with_flows(&targets,&conditions);
        let (forward,forward_leaves)=post.call.event_nll_with_flows(&bounds,&conditions);
        let values=host(Tensor::cat(vec![full.clone().inner(),forward.clone().inner()],0));
        let residual=values[0]-values[1];
        assert!(residual>=-1e-4,"nested events have a nonnegative same-law conditional NLL");
        let loss=(full+forward*extra+count.clone()).sum()/normalizer;
        let total=host(loss.clone().inner())[0];
        let expected=((1.0+extra)*f64::from(values[1])+f64::from(residual)+0.7)/normalizer;
        assert!((f64::from(total)-expected).abs()<1e-4);
        // One shared forward and one backward: Burn consumes the tape. Subtract the
        // algebraic reference so each neural parameter receives the gradient difference.
        // Only the production term owns the flow leaves and count input checked below.
        let reference_full=post.call.event_nll(&targets,&conditions);
        let reference_hidden=post.call.event_nll(&bounds,&conditions);
        let reference=((reference_hidden.clone()*(1.0+extra))+(reference_full-reference_hidden)).sum()/normalizer;
        let gradients=(loss-reference).backward();
        assert!((f64::from(host(count.grad(&gradients).unwrap().inner())[0])-1.0/normalizer).abs()<1e-6);
        let first=full_leaves.extract(&gradients);let second=forward_leaves.extract(&gradients);
        let ordinary=post.call.flows(&targets,&conditions,&[1.0]);
        let additional=post.call.flows(&bounds,&conditions,&[extra]);
        let values=|set:dre_relations::chain_circuit::FlowSet|[host(set.initial),host(set.transition)].concat();
        for (actual,extra,expected,addition) in [
            (first.positive,second.positive,ordinary.positive,additional.positive),
            (first.negative,second.negative,ordinary.negative,additional.negative)] {
            for ((a,b),(c,d)) in values(actual).into_iter().zip(values(extra)).zip(values(expected).into_iter().zip(values(addition))) {
                assert!((f64::from(a+b)*normalizer-f64::from(c+d)).abs()<1e-4,"Eq.(9) receives the same weighted joint partitions");
            }
        }
        let difference=GradientsParams::from_grads(gradients,&head);
        struct Compare<'a>{difference:&'a GradientsParams,compared:usize}
        impl ModuleVisitor for Compare<'_>{
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
                if let Some(delta)=self.difference.get::<D>(param.id) {
                    assert!(host(delta).into_iter().all(|v|v.abs()<1e-4),"neural partition gradient difference");
                    self.compared+=1;
                }
            }
        }
        let mut compare=Compare{difference:&difference,compared:0};head.visit(&mut compare);
        assert!(compare.compared>0);
    }}
}

/// Decision 3's sign measurement (plan §B5 step 7, §A2.5): on the same frames (document, update,
/// seed: the same time, masks, alignment and draws), the gradient of the soft-evidence strength κ
/// with S1's soft input open and with it closed (E_MASK at the hidden fields while λ keeps acting
/// as the evidence strength). Gradient descent moves κ against the gradient: if κ's descent
/// direction is negative only while the soft input is open, the guess m enters twice (as input and
/// as circuit evidence) and κ < 0 cancels the double count. Only frames whose document drew the
/// soft mask (coin p_sm) carry κ; the others are counted and left out. Real model and documents:
/// DRE_SIGN_BUNDLE (a training bundle), DRE_SIGN_RECORDS (prepared JSONL), DRE_SIGN_DOCUMENTS,
/// DRE_SIGN_UPDATES (frames per document).
#[test]
#[ignore = "reads a real bundle and prepared records (DRE_SIGN_*) on the GPU"]
fn soft_evidence_strength_gradient_sign_with_the_soft_input_closed_and_open_gpu() {
    use std::io::BufRead;
    let variable = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} names the measured input"));
    let plain = dre_core::gpu_device(); let device = plain.clone().autodiff();
    let bundle = crate::train::checkpoint_bundle::load_bundle(std::path::Path::new(&variable("DRE_SIGN_BUNDLE")), &device).unwrap();
    let (model, config, tokenizer) = (bundle.model, bundle.config, bundle.tokenizer);
    let labels = crate::schema_domain::native_label_indices(&config.ontology).unwrap();
    let documents: usize = variable("DRE_SIGN_DOCUMENTS").parse().unwrap();
    let updates: usize = variable("DRE_SIGN_UPDATES").parse().unwrap();
    let file = std::fs::File::open(variable("DRE_SIGN_RECORDS")).unwrap();
    let examples = std::io::BufReader::new(file).lines().map(|line| line.unwrap()).filter(|line| !line.trim().is_empty())
        .filter_map(|line| crate::train::production_data::prepare_example(serde_json::from_str(&line).unwrap(), &tokenizer, &labels,
            config.encoder.max_tokens).unwrap())
        .filter(|example|gold_identities(example,&config).is_ok_and(|facts|!facts.is_empty())).take(documents).collect::<Vec<_>>();
    assert_eq!(examples.len(), documents, "enough scored documents");
    let pad = tokenizer.special_id("<pad>").unwrap();
    // κ's gradient only: the definitions are read as constants, encoded once.
    let relations = model.encode_prepared_relations(&model.prepare_relation_inventory(&tokenizer, &config.ontology.relations, &device).unwrap()).detach();
    let limits = crate::train::production_loop::ProductionOptions::default().packing_limits(&config);
    let max_slots=variable("DRE_SIGN_MAX_SLOTS").parse().unwrap();
    let max_calls=variable("DRE_SIGN_MAX_CALLS").parse().unwrap();
    let kappa = |objective: &JointObjective| objective.gradients.as_ref().and_then(|grads| grads.get::<1>(model.denoiser.soft_evidence.id))
        .map_or([0.0; 2], |gradient| { let values = host(gradient); [f64::from(values[0]), f64::from(values[1])] });
    let (mut frames, mut unmasked) = (Vec::new(), 0usize);
    let mut sums = [[0.0f64; 2]; 2];
    let mut descent_negative = [[0usize; 2]; 2];
    for (index, example) in examples.iter().enumerate() {
        let single = std::slice::from_ref(example);
        let plan = triplet_plans(single, &limits,max_slots).unwrap();
        assert_eq!(plan.len(), 1, "one document, one microbatch");
        for update in 0..updates {
            let mut measured = [[0.0f64; 2]; 2]; let mut soft = [0.0f32; 2];
            for (closed, gradient) in [false, true].into_iter().zip(&mut measured) {
                CLOSED_SOFT_INPUT.with(|cell| cell.set(closed));
                device.seed(crate::train::production_loop::seed(config.train.sampling_seed, update, index));
                let objective = objective(&model, &config, single, &plan[0],max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,update, config.train.sampling_seed, 0, pad, &relations, &device, false).unwrap();
                soft[usize::from(closed)] = objective.denoising_metrics[super::DenoisingMetric::SoftMaskedDocuments as usize];
                *gradient = kappa(&objective);
                assert!(gradient.iter().all(|value| value.is_finite()), "κ's gradient is finite");
            }
            CLOSED_SOFT_INPUT.with(|cell| cell.set(false));
            assert_eq!(soft[0], soft[1], "both passes read the same frame");
            if soft[0] == 0.0 { unmasked += 1; continue; }
            for (state, gradient) in measured.iter().enumerate() {
                for family in 0..2 {
                    sums[state][family] += gradient[family];
                    descent_negative[state][family] += usize::from(gradient[family] > 0.0);
                }
            }
            frames.push(serde_json::json!({"document": example.record.id, "update": update,
                "open": {"relation": measured[0][0], "endpoint": measured[0][1]},
                "closed": {"relation": measured[1][0], "endpoint": measured[1][1]}}));
        }
    }
    let measured = frames.len().max(1) as f64;
    let summary = serde_json::json!({"kind": "soft_evidence_sign", "frames": frames.len(), "frames_without_soft_mask": unmasked,
        "mean_gradient": {"open": {"relation": sums[0][0] / measured, "endpoint": sums[0][1] / measured},
            "closed": {"relation": sums[1][0] / measured, "endpoint": sums[1][1] / measured}},
        "frames_where_descent_lowers_kappa": {"open": {"relation": descent_negative[0][0], "endpoint": descent_negative[0][1]},
            "closed": {"relation": descent_negative[1][0], "endpoint": descent_negative[1][1]}},
        "semantics": "gradient of the objective with respect to κ (per family); descent lowers κ where the gradient is positive",
        "per_frame": frames});
    eprintln!("{summary}");
    assert!(summary["frames"].as_u64().unwrap() > 0, "at least one frame drew the soft mask");
}

/// The whole training objective after the encoder, on CPU with a freshly initialized model, one
/// slot of room and two calls. In one batch: a trusted one-fact document through the own-trajectory
/// branch and through the forward branch, a partly labelled document through each branch, and a
/// trusted two-fact document through the own branch, whose count target always exceeds the room
/// and is counted, not failed. Backward and the circuit flows run. `objective` only adds the
/// encoder call; the encoder's CPU kernels take tens of minutes, so fixed random banks stand in.
#[test]
fn objective_runs_both_branches_on_trusted_and_partial_documents_cpu(){
    use DenoisingMetric as M;
    let (partial,mut config)=example();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    let copy=|id:&str,trusted:Option<Vec<[usize;3]>>|{let mut example=partial.clone();example.record.id=id.into();example.trusted_facts=trusted;example};
    let one=gold_identities(&partial,&config).unwrap();
    let two=vec![one[0],[2,one[0][1],one[0][2]]];
    let examples=vec![copy("trusted-own",Some(one.clone())),copy("trusted-forward",Some(one)),
        copy("partial-own",None),copy("partial-forward",None),copy("trusted-two-own",Some(two))];
    let wanted=[true,false,true,false,true];
    let own=|seed:u64,index:usize|indexed_uniform(seed,source_key(&examples[index],0,index,seed),0,0,0,EXPOSURE_PURPOSE)<0.5;
    let seed=(0..100_000u64).find(|&seed|wanted.iter().enumerate().all(|(index,&branch)|own(seed,index)==branch)).unwrap();
    let device=Device::cpu().autodiff();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let hidden=config.denoiser.hidden;
    let labels=config.ontology.labels.len();
    let limits=crate::train::production_loop::ProductionOptions::default().packing_limits(&config);
    let max_slots=1;
    let mut metrics=vec![0.0f32;JOINT_METRIC_WIDTH];
    for plan in triplet_plans(&examples,&limits,max_slots).unwrap() {
        let rows=plan.placement.len();
        let bank=||Tensor::<3>::random([rows,plan.tokens,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let encoded=dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:fixture_relays(&config,&plan.placement,&device)};
        let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let objective=rollout(&model,&config,&examples,&plan,max_slots,2,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,encoded,relations,plan.tokens,false,None).unwrap();
        assert!(host(objective.total.clone().inner())[0].is_finite());
        assert!(objective.gradients.is_some(),"an attached objective has gradients");
        for (total,value) in metrics.iter_mut().zip(objective.denoising_metrics) {*total+=value;}
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(5.0,3.0));
    let (scored,beyond)=(metrics[M::CountTargets as usize],metrics[M::CountOverflows as usize]);
    assert_eq!(scored+beyond,3.0,"every trusted document is either scored or counted beyond capacity");
    assert!(scored>=1.0,"the forward one-fact document always fits");
    assert!(beyond>=1.0,"two facts never fit one slot");
    assert!(metrics[M::CountNll as usize].is_finite());
    let nll=metrics[M::TargetNll as usize];
    let bound=metrics[M::ForwardHiddenNll as usize];
    let extra=metrics[M::ForwardHiddenExtraNll as usize];
    let weighted=metrics[M::WeightedNll as usize];
    assert!((weighted-(nll+extra)).abs()<1e-4*(1.0+weighted.abs()));
    assert!((metrics[M::UnitRemainderNll as usize]-(nll-bound)).abs()<1e-4*(1.0+nll.abs()));
    let report=denoising_values_report(&metrics);
    assert_eq!(report["objective_partition"]["inverse_time_extra_nll"],json!(f64::from(extra)));
}

/// A forward row whose surviving facts outnumber `max_slots`: two facts survive the sampled
/// level and one slot is allowed. The row keeps the first survivor in lifetime order; the other
/// is a missing fact beyond the remaining slots, so the document has no count term and is
/// counted under `missing_beyond_capacity`, whether its labels are trusted or partial, and the
/// batch trains instead of failing.
#[test]
fn forward_survivors_beyond_max_slots_are_counted_not_failed_cpu(){
    use DenoisingMetric as M;
    let (partial,mut config)=example();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    let one=gold_identities(&partial,&config).unwrap();
    let mut trusted=partial.clone();
    trusted.record.id="trusted-forward-two".into();trusted.trusted_facts=Some(vec![one[0],[2,one[0][1],one[0][2]]]);
    let mut labelled=partial.clone();
    labelled.record.id="partial-forward-two".into();
    let mut second=labelled.record.relations.iter().find(|fact|fact.subject==one[0][0]&&fact.object==one[0][1]).unwrap().clone();
    second.subject=2;labelled.record.relations.push(second);
    let examples=vec![trusted,labelled];
    assert!(examples.iter().all(|example|gold_identities(example,&config).unwrap().len()==2));
    let both_survive=|seed:u64,index:usize|{
        let key=source_key(&examples[index],0,index,seed);
        let level=f64::from(indexed_uniform(seed,key,0,0,0,TIME_PURPOSE))+0.5/16_777_216.0;
        creation_order(2,seed,key).iter().all(|&(_,lifetime)|lifetime>=level)
    };
    let seed=(0..100_000u64).find(|&seed|(0..examples.len()).all(|index|both_survive(seed,index))).unwrap();
    let device=Device::cpu().autodiff();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let hidden=config.denoiser.hidden;
    let labels=config.ontology.labels.len();
    let limits=crate::train::production_loop::ProductionOptions::default().packing_limits(&config);
    let max_slots=1;
    let mut metrics=vec![0.0f32;JOINT_METRIC_WIDTH];
    for plan in triplet_plans(&examples,&limits,max_slots).unwrap() {
        let rows=plan.placement.len();
        let bank=||Tensor::<3>::random([rows,plan.tokens,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let encoded=dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:fixture_relays(&config,&plan.placement,&device)};
        let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let objective=rollout(&model,&config,&examples,&plan,max_slots,2,0.0,0,seed,0,encoded,relations,plan.tokens,false,None).unwrap();
        assert!(host(objective.total.clone().inner())[0].is_finite());
        assert!(objective.gradients.is_some(),"an attached objective has gradients");
        for (total,value) in metrics.iter_mut().zip(objective.denoising_metrics) {*total+=value;}
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(2.0,0.0));
    assert_eq!((metrics[M::LabelledFacts as usize],metrics[M::PreBirthSlots as usize],metrics[M::AssignedFacts as usize]),(4.0,2.0,2.0),
        "each row holds its first survivor in its one slot");
    assert_eq!((metrics[M::CountOverflows as usize],metrics[M::CountTargets as usize]),(2.0,0.0),
        "both documents are counted beyond capacity, none scored");
    assert_eq!(denoising_values_report(&metrics)["missing_beyond_capacity"].as_f64(),Some(2.0));
}

/// The batched objective equals the sum of each document's objective alone (a microbatch of one):
/// the objective without the linker term, every summed metric, the gradients of head and circuit
/// parameters, and the circuit flows, at f32 tolerance. Five documents through both branches, trusted and partial, two of
/// them packed in one encoder row; own exposure runs up to three calls, so rows stop their
/// exposure at different calls while the others continue. Fixed random banks stand in for the
/// encoder, the same banks alone and together.
#[test]
fn batched_objective_equals_each_document_alone_cpu(){
    use DenoisingMetric as M;
    let (partial,mut config)=example();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    // In this untrained model the δ of one slot's fields agree to about 1e-7 (measured), so the
    // lowest-δ choice would rest on f32 rounding, which differs between batch shapes; above
    // every δ the threshold commits all candidates and no decision rests on a near tie.
    config.guidance.dependence_threshold=1e3;
    let copy=|id:&str,trusted:Option<Vec<[usize;3]>>|{let mut example=partial.clone();example.record.id=id.into();example.trusted_facts=trusted;example};
    let one=gold_identities(&partial,&config).unwrap();
    let two=vec![one[0],[2,one[0][1],one[0][2]]];
    let examples=vec![copy("trusted-own",Some(one.clone())),copy("trusted-forward",Some(one)),
        copy("partial-own",None),copy("partial-forward",None),copy("trusted-two-own",Some(two))];
    let wanted=[true,false,true,false,true];
    let own=|seed:u64,index:usize|indexed_uniform(seed,source_key(&examples[index],0,index,seed),0,0,0,EXPOSURE_PURPOSE)<0.5;
    let seed=(0..100_000u64).find(|&seed|wanted.iter().enumerate().all(|(index,&branch)|own(seed,index)==branch)).unwrap();
    let device=Device::cpu().autodiff();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let hidden=config.denoiser.hidden;
    let labels=config.ontology.labels.len();
    let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let banks=examples.iter().map(|example|{
        let bank=||Tensor::<3>::random([1,example.tokenized.len(),hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        (bank(),bank())
    }).collect::<Vec<_>>();
    let (max_slots,max_calls)=(2,3);
    let run=|placement:Vec<Vec<usize>>|{
        let tokens=placement.iter().map(|row|row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>()).max().unwrap();
        let packed=|pick:fn(&(Tensor<3>,Tensor<3>))->Tensor<3>|Tensor::cat(placement.iter().map(|row|{
            let mut parts=row.iter().map(|&index|pick(&banks[index])).collect::<Vec<_>>();
            let used=row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>();
            if used<tokens {parts.push(Tensor::zeros([1,tokens-used,hidden],&device));}
            Tensor::cat(parts,1)
        }).collect(),0);
        let encoded=dre_encoder::EncoderOutput{h_early:packed(|banks|banks.0.clone()),h_final:packed(|banks|banks.1.clone()),
            relays_final:fixture_relays(&config,&placement,&device)};
        let plan=PlannedMicrobatch{placement,tokens,slots_per_row:max_slots,oversized_document:false};
        rollout(&model,&config,&examples,&plan,max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,encoded,relations.clone(),tokens,false,None).unwrap()
    };
    let together=run(vec![vec![0,1],vec![2],vec![3],vec![4]]);
    let alone=(0..examples.len()).map(|index|run(vec![vec![index]])).collect::<Vec<_>>();
    let failures=std::cell::RefCell::new(Vec::new());
    let close=|together:&[f32],alone:&[f32],what:&str|{
        assert_eq!(together.len(),alone.len(),"{what}");
        let scale=together.iter().chain(alone).fold(1.0f32,|scale,value|scale.max(value.abs()));
        for (index,(a,b)) in together.iter().zip(alone).enumerate() {
            if (a-b).abs()>2e-5*scale {failures.borrow_mut().push(format!("{what}[{index}]: {a} together against {b} alone"));}
        }
    };
    let sum=|values:Vec<Vec<f32>>|values.into_iter().reduce(|a,b|a.iter().zip(&b).map(|(a,b)|a+b).collect()).unwrap();
    // The linker's dropout draws from the device's random stream, whose order differs between a
    // batch and its documents alone: the total without the linker term is the objective metric.
    let metrics=together.denoising_metrics;
    let alone_metrics=alone.iter().map(|objective|objective.denoising_metrics).collect::<Vec<_>>();
    for (row,values) in alone_metrics.iter().enumerate() {
        let (nll,weighted,extra)=(values[M::TargetNll as usize],values[M::WeightedNll as usize],values[M::ForwardHiddenExtraNll as usize]);
        close(&[weighted],&[nll+extra],"per-document exact partition");
        if wanted[row] {
            assert_eq!(extra,0.0,"own trajectory {row} never inherits inverse-time weighting");
            assert_eq!(values[M::ForwardHiddenFields as usize],0.0);
            close(&[weighted],&[nll],"own content and count unit weight");
        }
    }
    let set=[M::Microbatches,M::SoftMaskScaleRelation,M::SoftMaskSteepnessRelation,M::SoftMaskCentreRelation,M::SoftMaskScaleEndpoint,
        M::SoftMaskSteepnessEndpoint,M::SoftMaskCentreEndpoint,M::SoftEvidenceRelation,M::SoftEvidenceEndpoint].map(|metric|metric as usize);
    let summed=sum(alone_metrics.iter().map(|metrics|metrics.to_vec()).collect());
    for index in (0..JOINT_METRIC_WIDTH).filter(|&index|index!=M::LinkerLoss as usize) {
        let expected=if set.contains(&index) {alone_metrics[0][index]} else {summed[index]};
        close(&[metrics[index]],&[expected],&format!("metric {index} (alone: {:?})",alone_metrics.iter().map(|metrics|metrics[index]).collect::<Vec<_>>()));
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(5.0,3.0));
    assert!(metrics[M::DetachedPasses as usize]>0.0,"own documents run detached exposure");
    assert_eq!(together.slots,alone.iter().map(|objective|objective.slots).sum::<usize>());
    let gradients=|objective:&JointObjective,id|->Vec<f32>{
        let gradients=objective.gradients.as_ref().expect("an attached objective has gradients");
        gradients.get::<1>(id).map(|tensor|tensor.into_data().to_vec::<f32>().unwrap()).unwrap_or_default()
    };
    let gradients2=|objective:&JointObjective,id|->Vec<f32>{
        let gradients=objective.gradients.as_ref().expect("an attached objective has gradients");
        gradients.get::<2>(id).map(|tensor|tensor.into_data().to_vec::<f32>().unwrap()).unwrap_or_default()
    };
    let padded=|values:Vec<f32>,length:usize|if values.is_empty() {vec![0.0;length]} else {values};
    for (name,id,length) in [("step_bias",model.denoiser.step_bias.id,hidden),("soft_evidence",model.denoiser.soft_evidence.id,2)] {
        close(&padded(gradients(&together,id),length),&sum(alone.iter().map(|objective|padded(gradients(objective,id),length)).collect()),name);
    }
    let projection=model.denoiser.chain_circuit.relation_projection.weight.id;
    let size=model.denoiser.chain_circuit.relation_projection.weight.val().dims().iter().product();
    close(&padded(gradients2(&together,projection),size),&sum(alone.iter().map(|objective|padded(gradients2(objective,projection),size)).collect()),
        "relation projection");
    // The endpoint byte laws' gradients: the four byte-query projections of the pointer head.
    let pointer=&model.denoiser.pointer_head;
    let mut byte_gradient=0.0f32;
    for (name,linear) in [("subject start byte query",&pointer.subject_start_byte_query),("subject end byte query",&pointer.subject_end_byte_query),
        ("object start byte query",&pointer.object_start_byte_query),("object end byte query",&pointer.object_end_byte_query)] {
        let (id,size)=(linear.weight.id,linear.weight.val().dims().iter().product());
        let together_gradient=padded(gradients2(&together,id),size);
        byte_gradient=together_gradient.iter().fold(byte_gradient,|largest,value|largest.max(value.abs()));
        close(&together_gradient,&sum(alone.iter().map(|objective|padded(gradients2(objective,id),size)).collect()),name);
    }
    assert!(byte_gradient>0.0,"the byte laws receive a gradient");
    let flows=|objective:&JointObjective|objective.circuit_flows.as_ref().map(|flows|{
        let set=|set:&dre_relations::chain_circuit::FlowSet|[host(set.initial.clone()),host(set.transition.clone())].concat();
        ([set(&flows.flows.positive),set(&flows.flows.negative),set(&flows.reach)].concat(),flows.documents,flows.targets)
    });
    let (together_flows,documents,targets)=flows(&together).expect("scored documents have flows");
    let alone_flows=alone.iter().filter_map(flows).collect::<Vec<_>>();
    let (alone_documents,alone_targets)=(alone_flows.iter().map(|flows|flows.1).sum::<usize>(),alone_flows.iter().map(|flows|flows.2).sum::<usize>());
    close(&together_flows,&sum(alone_flows.into_iter().map(|flows|flows.0).collect()),"circuit flows");
    let failures=failures.into_inner();
    assert!(failures.is_empty(),"{} mismatches:\n{}",failures.len(),failures.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
    assert_eq!((documents,targets),(alone_documents,alone_targets));
}

/// Per float parameter (module path and shape), the sum of its gradient over `sets`; None when no
/// set has one.
fn parameter_gradients(model:&impl burn::module::Module,sets:&[&GradientsParams])->Vec<(String,Option<Vec<f32>>)> {
    use burn::module::{ModuleVisitor,Param};
    struct Summed<'a>{sets:&'a [&'a GradientsParams],path:Vec<String>,out:Vec<(String,Option<Vec<f32>>)>}
    impl ModuleVisitor for Summed<'_> {
        fn enter_module(&mut self,name:&str,_kind:&str) {self.path.push(name.into());}
        fn exit_module(&mut self,_name:&str,_kind:&str) {self.path.pop();}
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            let sum=self.sets.iter().filter_map(|set|set.get::<D>(param.id)).map(|tensor|tensor.into_data().to_vec::<f32>().unwrap())
                .reduce(|a,b|a.iter().zip(&b).map(|(a,b)|a+b).collect());
            self.out.push((format!("{} {:?}",self.path.join("."),param.dims()),sum));
        }
    }
    let mut visitor=Summed{sets,path:Vec::new(),out:Vec::new()};
    model.visit(&mut visitor);
    visitor.out
}

/// Value comparisons at a relative tolerance (to the largest magnitude compared, at least 1),
/// collected so one assertion lists every mismatch.
struct Mismatches {tolerance:f32,found:std::cell::RefCell<Vec<String>>}
impl Mismatches {
    fn new(tolerance:f32)->Self {Self{tolerance,found:std::cell::RefCell::new(Vec::new())}}
    fn close(&self,expected:&[f32],actual:&[f32],what:&str) {
        if expected.len()!=actual.len() {self.found.borrow_mut().push(format!("{what}: {} values against {}",expected.len(),actual.len()));return;}
        let scale=expected.iter().chain(actual).fold(1.0f32,|scale,value|scale.max(value.abs()));
        let wrong=expected.iter().zip(actual).enumerate().filter(|(_,(a,b))|
            !a.is_finite()||!b.is_finite()||(*a-*b).abs()>self.tolerance*scale).collect::<Vec<_>>();
        if let Some(&(index,(a,b)))=wrong.first() {
            let worst=wrong.iter().map(|(_,(a,b))|(*a-*b).abs()).fold(0.0f32,f32::max);
            self.found.borrow_mut().push(format!("{what}: {} of {} values differ (worst {worst}, scale {scale}; first [{index}] {a} expected against {b})",
                wrong.len(),expected.len()));
        }
    }
    /// Every parameter's gradient (`parameter_gradients`); the number of parameters compared.
    fn gradients(&self,expected:&[(String,Option<Vec<f32>>)],actual:&[(String,Option<Vec<f32>>)])->usize {
        let mut compared=0;
        for ((name,a),(_,b)) in expected.iter().zip(actual) {
            match (a,b) {
                (Some(a),Some(b))=>{self.close(a,b,name);compared+=1;}
                (None,None)=>{}
                (Some(_),None)=>self.found.borrow_mut().push(format!("{name}: a gradient in the expected set only")),
                (None,Some(_))=>self.found.borrow_mut().push(format!("{name}: a gradient in the actual set only")),
            }
        }
        compared
    }
    fn assert_none(self,compared:usize) {
        let found=self.found.into_inner();
        assert!(found.is_empty(),"{} mismatches over {compared} parameters:\n{}",found.len(),found.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
    }
}

/// Five documents through both branches (own: 0, 2, 4; forward: 1, 3), trusted and partial, on an
/// untrained model with fixed random banks standing in for the encoder; the encoder trains (the
/// production H087 options). Every parameter is read once at construction, and the linker's
/// dropout is off, so a run draws nothing from the device's shared random stream.
struct MixedFixture {config:RelationExtractorConfig,examples:Vec<ProductionExample>,seed:u64,model:RelationExtractor,
    banks:Vec<(Tensor<3>,Tensor<3>)>,device:Device}
impl MixedFixture {
    fn new(device:Device)->Self {
        Self::with_small_heads(device, false)
    }

    fn with_small_heads(device: Device, small: bool) -> Self {
        use burn::module::{Module,ModuleVisitor,Param};
        let (partial,mut config)=example();
        config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
        // In this untrained model the δ of one slot's fields agree to about 1e-7, so the lowest-δ
        // choice would rest on f32 rounding; above every δ the threshold commits all candidates.
        config.guidance.dependence_threshold=1e3;
        config.train.freeze_encoder=false;
        let copy=|id:&str,trusted:Option<Vec<[usize;3]>>|{let mut example=partial.clone();example.record.id=id.into();example.trusted_facts=trusted;example};
        let one=gold_identities(&partial,&config).unwrap();
        let two=vec![one[0],[2,one[0][1],one[0][2]]];
        let examples=vec![copy("trusted-own",Some(one.clone())),copy("trusted-forward",Some(one)),
            copy("partial-own",None),copy("partial-forward",None),copy("trusted-two-own",Some(two))];
        let wanted=[true,false,true,false,true];
        let own=|seed:u64,index:usize|indexed_uniform(seed,source_key(&examples[index],0,index,seed),0,0,0,EXPOSURE_PURPOSE)<0.5;
        let seed=(0..100_000u64).find(|&seed|wanted.iter().enumerate().all(|(index,&branch)|own(seed,index)==branch)).unwrap();
        device.seed(7);
        let mut model=config.init(&device).unwrap();
        if small {
            // The test starts after the encoder. Smaller consumers still exercise every rollout,
            // pointer and circuit path while keeping CPU kernel compilation practical.
            let hidden = 64;
            config.denoiser = config.denoiser.clone().with_hidden(hidden).with_heads(1)
                .with_head_dim(hidden).with_graph_hidden(hidden).with_circuit_states(4).with_gate_groups(2);
            config.span_prior = config.span_prior.clone().with_source_hidden(hidden).with_heads(1)
                .with_head_dim(hidden).with_scorer_width(2 * hidden).with_feedforward_hidden(2 * hidden);
            model.denoiser = config.denoiser.init_with_relay_width(config.encoder.embedding.d_model, &device);
            model.mention_head = config.span_prior.init(&device);
            model.same_entity_linker = dre_relations::same_entity::SameEntityLinkerConfig::new()
                .with_source_hidden(hidden).init(&device);
        }
        // The linker's dropout would draw from the device's random stream, which tests running beside
        // this one share on the CPU: off, so both sides of a comparison draw nothing.
        model.same_entity_linker.mlp.first_dropout.prob=0.0;model.same_entity_linker.mlp.second_dropout.prob=0.0;
        let hidden=config.denoiser.hidden;
        let banks=examples.iter().map(|example|{
            let bank=||Tensor::<3>::random([1,example.tokenized.len(),hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
            (bank(),bank())
        }).collect::<Vec<_>>();
        struct Read;
        impl ModuleVisitor for Read {fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {let _=param.val();}}
        if small {
            model.denoiser.visit(&mut Read);
            model.mention_head.visit(&mut Read);
            model.same_entity_linker.visit(&mut Read);
        } else {
            model.visit(&mut Read);
        }
        device.sync().unwrap();
        Self{config,examples,seed,model,banks,device}
    }
    /// The objective of one microbatch (`placement`: documents per encoder row) at device seed `draws`.
    fn run(&self,placement:Vec<Vec<usize>>,max_slots:usize,max_calls:usize,relations:Tensor<2>,draws:u64)->JointObjective {
        let (examples,device,hidden)=(&self.examples,&self.device,self.config.denoiser.hidden);
        let tokens=placement.iter().map(|row|row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>()).max().unwrap();
        let packed=|pick:fn(&(Tensor<3>,Tensor<3>))->Tensor<3>|Tensor::cat(placement.iter().map(|row|{
            let mut parts=row.iter().map(|&index|pick(&self.banks[index])).collect::<Vec<_>>();
            let used=row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>();
            if used<tokens {parts.push(Tensor::zeros([1,tokens-used,hidden],device));}
            Tensor::cat(parts,1)
        }).collect(),0);
        let relay_width = self.config.encoder.embedding.d_model;
        let relays_per_document = 16 * 4 * relay_width;
        let relay_values = placement.iter().flatten().flat_map(|&document| (0..relays_per_document).map(move |channel|
            (document + 1) as f32 * (channel as f32 * 0.017).sin() * 0.01)).collect::<Vec<_>>();
        let relays_final = Tensor::from_data(TensorData::new(relay_values,
            [placement.iter().map(Vec::len).sum::<usize>(), 16, 4, relay_width]), device);
        let encoded=dre_encoder::EncoderOutput{h_early:packed(|banks|banks.0.clone()),h_final:packed(|banks|banks.1.clone()),relays_final};
        let plan=PlannedMicrobatch{placement,tokens,slots_per_row:max_slots,oversized_document:false};
        device.seed(draws);
        rollout(&self.model,&self.config,examples,&plan,max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,self.seed,0,
            encoded,relations,tokens,false,None).unwrap()
    }
}

#[test]
fn active_own_exposure_matches_full_batch_state_loss_and_gradients_cpu() {
    let device = Device::cpu().autodiff();
    let mut fixture = MixedFixture::with_small_heads(device.clone(), true);
    // The forward row owns the longest source. This also exercises rebuilding the canonical
    // soft-mask width when the own rows rejoin the full attached frame.
    let (_, tokenizer) = crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let forward = &mut fixture.examples[1];
    forward.record.text.push_str(" A longer source with more tokens and boundaries.");
    forward.tokenized = crate::text::TokenizedSource::new(&tokenizer, dre_text::SourceText::new(&forward.record.text)).unwrap();
    fixture.banks[1] = {
        let bank = || Tensor::<3>::random([1, forward.tokenized.len(), fixture.config.denoiser.hidden],
            burn::tensor::Distribution::Normal(0.0, 0.02), &device);
        (bank(), bank())
    };
    let branches = [true, false, true, false, true];
    fixture.seed = (0..100_000).find(|&seed| {
        let key = |row| source_key(&fixture.examples[row], 0, row, seed);
        let time = |row| f64::from(indexed_uniform(seed, key(row), 0, 0, 0, TIME_PURPOSE)) + 0.5/16_777_216.0;
        branches.iter().enumerate().all(|(row, &own)| own_trajectory(0.5, seed, key(row)) == own)
            && time(0) > 0.90 && time(2) < 0.10
            && creation_order(1, seed, key(1))[0].1 > time(1)
    }).expect("mixed rows with different stopping levels and a forward survivor");
    let definitions = Tensor::<2>::random([fixture.config.ontology.labels.len(), fixture.config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0, 0.02), &device).require_grad();
    let run = |full| {
        FULL_EXPOSURE_REFERENCE.with(|reference| reference.set(full));
        EXPOSURE_SHAPES.with(|shapes| *shapes.borrow_mut() = Some(Vec::new()));
        let objective = fixture.run(vec![vec![0, 1], vec![2]], 2, 3, definitions.clone(), 29);
        let shapes = EXPOSURE_SHAPES.with(|shapes| shapes.borrow_mut().take().unwrap());
        let state = EXPOSURE_RESULT.with(|capture| capture.borrow_mut().take().unwrap());
        FULL_EXPOSURE_REFERENCE.with(|reference| reference.set(false));
        (objective, shapes, state)
    };
    let (expected, full, (old, held_old)) = run(true);
    let (actual, compact, (new, held_new)) = run(false);
    assert_eq!(compact[0], (true, vec![0, 2], 0));
    assert!(full[0].2 > 0, "the full reference must include the forward survivor");
    assert!(compact.iter().any(|(before, active, width)| !before && !active.is_empty() && *width > 0));
    assert!(compact.iter().all(|(_, active, _)| active.iter().all(|&row| branches[row])));
    assert!(compact.iter().any(|(_, active, _)| active.len() < 2), "test must retire an own row");
    assert_eq!(old.revealed_indices(), new.revealed_indices());
    assert_eq!(old.supplied_indices(), new.supplied_indices());
    assert_eq!(held_old.held, held_new.held);
    assert_eq!(expected.slots, actual.slots);

    let check = Mismatches::new(2e-5);
    let (old_mask, new_mask) = (old.soft_mask().expect("own soft mask"), new.soft_mask().expect("own soft mask"));
    assert_eq!(old_mask.present, new_mask.present);
    assert_eq!(old_mask.input_closed, new_mask.input_closed);
    for (a, b) in [
        (&old_mask.relation, &new_mask.relation), (&old_mask.evidence_relation, &new_mask.evidence_relation),
        (&old_mask.inactive, &new_mask.inactive),
        (&old_mask.entropy, &new_mask.entropy),
    ].into_iter().chain(old_mask.token.iter().zip(&new_mask.token))
        .chain(old_mask.evidence_canonical.iter().zip(&new_mask.evidence_canonical)) {
        check.close(&host(a.clone()), &host(b.clone()), "pre-opening soft-mask row");
    }
    check.close(&host(old_mask.byte.clone()), &host(new_mask.byte.clone()), "soft-mask bytes");

    let compare_held = |left: &Tensor<3>, right: &Tensor<3>, field: usize| {
        let [_, queries, width] = left.dims();
        assert_eq!(left.dims(), right.dims());
        let (left, right) = (host(left.clone()), host(right.clone()));
        for (row, fields) in held_old.held.iter().enumerate() {
            for (slot, &flags) in fields.iter().enumerate() {
                if !flags[field] { continue; }
                let offset = (row * queries + slot) * width;
                let (a, b) = (&left[offset..offset+width], &right[offset..offset+width]);
                let finite = a.iter().zip(b).filter_map(|(&a, &b)| {
                    if a.is_finite() && b.is_finite() { Some((a, b)) } else { assert_eq!(a, b); None }
                }).unzip::<_, _, Vec<_>, Vec<_>>();
                check.close(&finite.0, &finite.1, "saved held law");
            }
        }
    };
    compare_held(&held_old.relation, &held_new.relation, 0);
    for field in 0..4 {
        compare_held(&held_old.endpoints[field], &held_new.endpoints[field], field+1);
        compare_held(&held_old.byte_queries[field], &held_new.byte_queries[field], field+1);
    }
    match (held_old.byte_sums, held_new.byte_sums) {
        (Some(old), Some(new)) => for field in 0..4 { compare_held(&old[field], &new[field], field+1); },
        (None, None) => (),
        _ => panic!("held byte law inventory differs"),
    }
    check.close(&host(expected.total.inner()), &host(actual.total.inner()), "total loss");
    check.close(&expected.denoising_metrics, &actual.denoising_metrics, "denoising metrics");
    check.close(&host(expected.relation_gradient.unwrap()), &host(actual.relation_gradient.unwrap()), "relation input gradient");
    // Compare the parameters of the denoiser exercised by both exposure schedules.
    let compared = check.gradients(
        &parameter_gradients(&fixture.model.denoiser, &[expected.gradients.as_ref().unwrap()]),
        &parameter_gradients(&fixture.model.denoiser, &[actual.gradients.as_ref().unwrap()]),
    );
    assert!(compared > 0);
    check.assert_none(compared);
}

/// The relation definitions encoded once per update (`UpdateRelations`) give the same objective
/// and the same gradient in every parameter as the path it replaced, one tracked pass of the
/// definitions per microbatch (reproduced here as the reference): two microbatches of the mixed
/// fixture's five documents, the same device seed per microbatch on both sides. Values at f32
/// rounding; gradients at f32 summation order (Σ_m Jᵀg_m against Jᵀ Σ_m g_m). With
/// `real_encoder` the definitions are the real encoder on the fixture definitions; without it
/// (the CPU twin: the encoder's CPU kernels do not finish in an hour) they are the definitions'
/// projection of fixed pooled inputs, so the leaf, the summed gradient and the one backward are
/// the same mechanism through a cheaper function of parameters.
fn relations_once_per_update_equal_a_pass_per_microbatch(device:Device,real_encoder:bool){
    let fixture=MixedFixture::new(device.clone());
    let (model,config)=(&fixture.model,&fixture.config);
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let inventory=model.prepare_relation_inventory(&tokenizer,&config.ontology.relations,&device).unwrap();
    let microbatches=[vec![vec![0,1],vec![2]],vec![vec![3],vec![4]]];
    let run=|micro:usize,relations:Tensor<2>|fixture.run(microbatches[micro].clone(),2,3,relations,100+micro as u64);
    let definitions=||if real_encoder {model.encode_prepared_relations(&inventory)} else {
        let [width,_]=model.relation_definition_projection.weight.dims();
        let count=config.ontology.relations.len();
        let pooled=(0..count*width).map(|index|((index*7919)%97) as f32/97.0-0.5).collect::<Vec<_>>();
        model.relation_definition_projection.forward(Tensor::<2>::from_data(TensorData::new(pooled,[count,width]),&device))
    };
    // Reference: a tracked pass of the definitions inside every microbatch, differentiated by its backward.
    let reference=(0..microbatches.len()).map(|micro|run(micro,definitions())).collect::<Vec<_>>();
    let mut relations=UpdateRelations::new(definitions(),config.train.freeze_encoder);
    let once=(0..microbatches.len()).map(|micro|{
        let mut objective=run(micro,relations.leaf().clone());
        relations.add(objective.relation_gradient.take());
        objective
    }).collect::<Vec<_>>();
    let encoder=relations.backward(model,definitions).expect("the definitions receive a gradient");
    let mismatches=Mismatches::new(2e-5);
    for (micro,(a,b)) in reference.iter().zip(&once).enumerate() {
        mismatches.close(&host(a.total.clone().inner()),&host(b.total.clone().inner()),&format!("microbatch {micro} total"));
        mismatches.close(&a.denoising_metrics,&b.denoising_metrics,&format!("microbatch {micro} metrics"));
        assert!(a.relation_gradient.is_none(),"the reference's definitions are no leaf");
    }
    fn gradients(objective:&JointObjective)->&GradientsParams {objective.gradients.as_ref().expect("an attached objective has gradients")}
    let expected=parameter_gradients(model,&reference.iter().map(gradients).collect::<Vec<_>>());
    let actual=parameter_gradients(model,&once.iter().map(gradients).chain(std::iter::once(&encoder)).collect::<Vec<_>>());
    let compared=mismatches.gradients(&expected,&actual);
    let projection=encoder.get::<2>(model.relation_definition_projection.weight.id).expect("the projection is differentiated");
    assert!(host(projection).iter().any(|value|*value!=0.0),"the definitions' projection receives a nonzero gradient");
    mismatches.assert_none(compared);
}

#[test]
fn relations_once_per_update_equal_a_pass_per_microbatch_cpu(){
    relations_once_per_update_equal_a_pass_per_microbatch(Device::cpu().autodiff(),false);
}

#[test]
fn relations_once_per_update_equal_a_pass_per_microbatch_gpu(){
    relations_once_per_update_equal_a_pass_per_microbatch(dre_core::gpu_device().autodiff(),true);
}

/// The refinement call on its listed documents (`ChainCall::documents_subset`) gives the training
/// objective of the whole call it replaced (`extract::EVERY_DOCUMENT`): one microbatch of the mixed
/// fixture, one document per row, whose own rows run their exposure calls beside the forward rows
/// (never listed) and stop at different calls. The same device seed on both sides; the total, every
/// metric, every parameter's gradient and the circuit flows at 1e-5.
fn listed_documents_objective_equals_the_whole_call(device:Device){
    use DenoisingMetric as M;
    let fixture=MixedFixture::new(device.clone());
    let relations=Tensor::<2>::random([fixture.config.ontology.labels.len(),fixture.config.denoiser.hidden],
        burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let run=|every:bool|{
        crate::extract::EVERY_DOCUMENT.with(|cell|cell.set(every));
        let objective=fixture.run((0..fixture.examples.len()).map(|document|vec![document]).collect(),2,4,relations.clone(),11);
        crate::extract::EVERY_DOCUMENT.with(|cell|cell.set(false));
        objective
    };
    let (whole,listed)=(run(true),run(false));
    let mismatches=Mismatches::new(1e-5);
    mismatches.close(&host(whole.total.clone().inner()),&host(listed.total.clone().inner()),"total");
    let metrics=whole.denoising_metrics;
    mismatches.close(&metrics,&listed.denoising_metrics,"metrics");
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(5.0,3.0));
    assert!(metrics[M::DetachedPasses as usize]>0.0,"own documents run detached exposure");
    let flows=|objective:&JointObjective|objective.circuit_flows.as_ref().map(|flows|{
        let set=|set:&dre_relations::chain_circuit::FlowSet|[host(set.initial.clone()),host(set.transition.clone())].concat();
        ([set(&flows.flows.positive),set(&flows.flows.negative),set(&flows.reach)].concat(),flows.documents,flows.targets)
    }).expect("scored documents have flows");
    let (whole_flows,listed_flows)=(flows(&whole),flows(&listed));
    mismatches.close(&whole_flows.0,&listed_flows.0,"circuit flows");
    assert_eq!((whole_flows.1,whole_flows.2),(listed_flows.1,listed_flows.2));
    let gradients=|objective:&JointObjective|parameter_gradients(&fixture.model,&[objective.gradients.as_ref().expect("an attached objective has gradients")]);
    let compared=mismatches.gradients(&gradients(&whole),&gradients(&listed));
    mismatches.assert_none(compared);
}

#[test]
fn listed_documents_objective_equals_the_whole_call_cpu(){
    listed_documents_objective_equals_the_whole_call(Device::cpu().autodiff());
}

#[test]
fn listed_documents_objective_equals_the_whole_call_gpu(){
    listed_documents_objective_equals_the_whole_call(dre_core::gpu_device().autodiff());
}

/// During the warm-up updates no occurrence takes its own trajectory; outside them the choice is
/// exactly today's draw `< 0.5` for every key. An update at probability 0 runs only forward rows.
#[test]
fn warmup_updates_select_no_own_trajectory_then_the_mix_resumes_with_todays_draws_cpu(){
    use crate::train::production_loop::ProductionOptions;
    use DenoisingMetric as M;
    let registered=ProductionOptions::default();
    let warmup=ProductionOptions{exposure_warmup_start_step:8064,exposure_warmup_updates:24,..ProductionOptions::default()};
    let seed=20261015u64;
    for step in [0usize,8063,8064,8087,8088,9000] {
        let warm=(8064..8088).contains(&step);
        let mut own=0usize;
        for key in 0..20_000u64 {
            let today=indexed_uniform(seed,key,0,0,0,EXPOSURE_PURPOSE)<0.5;
            assert_eq!(own_trajectory(registered.own_trajectory_probability(step),seed,key),today,"default schedule at {step}");
            let chosen=own_trajectory(warmup.own_trajectory_probability(step),seed,key);
            if warm {assert!(!chosen,"warm-up step {step}")} else {assert_eq!(chosen,today,"after the warm-up at {step}")}
            own+=usize::from(chosen);
        }
        if !warm {assert!((9_000..11_000).contains(&own),"{own}");}
    }
    let (partial,mut config)=example();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    let copy=|id:&str,trusted:Option<Vec<[usize;3]>>|{let mut example=partial.clone();example.record.id=id.into();example.trusted_facts=trusted;example};
    let one=gold_identities(&partial,&config).unwrap();
    let examples=vec![copy("trusted-a",Some(one.clone())),copy("trusted-b",Some(one)),copy("partial-a",None),copy("partial-b",None)];
    let device=Device::cpu().autodiff();
    device.seed(7);
    let model=config.init(&device).unwrap();
    let hidden=config.denoiser.hidden;
    let labels=config.ontology.labels.len();
    let limits=ProductionOptions::default().packing_limits(&config);
    let mut metrics=vec![0.0f32;JOINT_METRIC_WIDTH];
    for plan in triplet_plans(&examples,&limits,1).unwrap() {
        let rows=plan.placement.len();
        let bank=||Tensor::<3>::random([rows,plan.tokens,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let encoded=dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:fixture_relays(&config,&plan.placement,&device)};
        let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let objective=rollout(&model,&config,&examples,&plan,1,2,warmup.own_trajectory_probability(8064),8064,seed,0,encoded,relations,plan.tokens,false,None).unwrap();
        for (total,value) in metrics.iter_mut().zip(objective.denoising_metrics) {*total+=value;}
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(4.0,0.0));
}

/// The opening trace carries every field the H078 premise checks read, the counterfactual opening at
/// n̂ = the fact-target slots included.
#[test]
fn opening_trace_prints_every_field_cpu(){
    use dre_relations::slot_born::{OpeningDecision,OpeningKind,SlotBirthPlan};
    let device=Device::cpu();
    let law=dre_relations::triplet_head::MissingCountDistribution{row:2,document:0,n_hat:0,empty_mass:2.75,filled:0.25,max_slots:8,
        measures:Default::default(),log_probabilities:Tensor::<1>::from_floats([0.0f32].as_slice(),&device)};
    let decision=OpeningDecision{expected_missing:27.8,expected_f1:0.8,tail_cut:14,openings:1,next_level:0.96,kind:OpeningKind::Open};
    let plan=SlotBirthPlan{first_newborn_id:3,newborn_count:1,birth_level:1.0,next_level:0.96,
        kind:OpeningKind::Open,terminal:false,cap_terminal:false};
    let counterfactual=OpeningDecision{expected_missing:25.0,expected_f1:0.8,tail_cut:12,openings:3,next_level:0.88,kind:OpeningKind::Open};
    let counterfactual_plan=SlotBirthPlan{newborn_count:3,next_level:0.88,..plan};
    let record=opening_trace_record(8064,2,99,5,3,&law,&decision,0.25,&plan,1.0,2,16,&counterfactual,&counterfactual_plan);
    for key in ["kind","step","row","key","call","slots","n_hat","empty_mass","mu","tail_cut","expected_f1","content_change",
        "branch","newborns","level","next_level","terminal","fact_target_slots","gold_facts",
        "cf_n_hat","cf_mu","cf_tail_cut","cf_branch","cf_newborns","cf_next_level","cf_terminal"] {
        assert!(record.get(key).is_some(),"{key}");
    }
    assert_eq!((record["kind"].as_str(),record["branch"].as_str(),record["cf_branch"].as_str()),(Some("opening_trace"),Some("open_scale"),Some("open_scale")));
    assert_eq!((record["n_hat"].as_u64(),record["newborns"].as_u64(),record["fact_target_slots"].as_u64()),(Some(0),Some(1),Some(2)));
    assert_eq!((record["cf_n_hat"].as_u64(),record["cf_newborns"].as_u64(),record["cf_next_level"].as_f64()),(Some(2),Some(3),Some(0.88)));
    assert_eq!(record["empty_mass"].as_f64(),Some(2.75));
    let tail=OpeningDecision{expected_missing:1.0,kind:OpeningKind::Open,..decision};
    assert_eq!(opening_trace_record(1,0,0,0,3,&law,&tail,0.0,&plan,0.5,0,1,&tail,&plan)["branch"].as_str(),Some("open_tail"));
}

/// H091 tier 1 (a): the count reader records every pre-opening state once, and its inputs and
/// target reproduce the trainer's own count law and count target, read against the same rollout
/// without the reader (whose objective is the trainer's). Five documents through both branches,
/// trusted and partial, own exposure up to three calls; the same seeds and banks in both runs.
#[test]
fn count_reader_reproduces_the_trainer_law_and_target_cpu(){
    use DenoisingMetric as M;
    let (partial,mut config)=example();
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.dependence_threshold=1e3;
    let copy=|id:&str,trusted:Option<Vec<[usize;3]>>|{let mut example=partial.clone();example.record.id=id.into();example.trusted_facts=trusted;example};
    let one=gold_identities(&partial,&config).unwrap();
    let two=vec![one[0],[2,one[0][1],one[0][2]]];
    let examples=vec![copy("trusted-own",Some(one.clone())),copy("trusted-forward",Some(one)),
        copy("partial-own",None),copy("partial-forward",None),copy("trusted-two-own",Some(two))];
    let wanted=[true,false,true,false,true];
    let own=|seed:u64,index:usize|indexed_uniform(seed,source_key(&examples[index],0,index,seed),0,0,0,EXPOSURE_PURPOSE)<0.5;
    let seed=(0..100_000u64).find(|&seed|wanted.iter().enumerate().all(|(index,&branch)|own(seed,index)==branch)).unwrap();
    let device=Device::cpu().autodiff();
    device.seed(7);
    let mut model=config.init(&device).unwrap();
    // A nonzero output layer and gates, so the law reads every input, the state scalars included.
    model.denoiser.count_output.weight=model.denoiser.count_output.weight.clone()
        .map(|weight|weight.random_like(burn::tensor::Distribution::Normal(0.0,0.5)));
    model.denoiser.count_gates=model.denoiser.count_gates.clone().map(|gates|gates+0.7);
    let hidden=config.denoiser.hidden;
    let labels=config.ontology.labels.len();
    let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let tokens=examples.iter().map(|example|example.tokenized.len()).max().unwrap();
    let bank=||Tensor::<3>::random([examples.len(),tokens,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
    let (early,last)=(bank(),bank());
    let (max_slots,max_calls)=(3,3);
    let run=|read:bool|{
        device.seed(19);
        let plan=PlannedMicrobatch{placement:(0..examples.len()).map(|index|vec![index]).collect(),tokens,slots_per_row:max_slots,oversized_document:false};
        let encoded=dre_encoder::EncoderOutput{h_early:early.clone(),h_final:last.clone(),relays_final:fixture_relays(&config,&plan.placement,&device)};
        rollout(&model,&config,&examples,&plan,max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,
            encoded,relations.clone(),tokens,read,None).unwrap()
    };
    let (plain,read)=(run(false),run(true));
    assert!(plain.count_states.is_empty());
    let metrics=plain.denoising_metrics;
    assert!(read.gradients.is_none(),"a read ends at the decision pass, before any objective");
    let states=&read.count_states;
    for (index,example) in examples.iter().enumerate() {
        let mine=states.iter().filter(|state|state.example==index).collect::<Vec<_>>();
        let calls=mine.iter().map(|state|state.call).collect::<Vec<_>>();
        assert!(!mine.is_empty(),"{}: no state",example.record.id);
        assert!(mine.iter().all(|state|state.own==wanted[index]),"{}: branch",example.record.id);
        assert_eq!(calls,(0..calls.len()).collect::<Vec<_>>(),"{}: every call once, in order",example.record.id);
        if !wanted[index] {assert_eq!(calls.len(),1,"a forward document has its one state");}
        if example.trusted_facts.is_none() {assert!(mine.iter().all(|state|state.target.is_none()&&!state.beyond_capacity),"partial documents have no target");}
    }
    // The final pass of every document: its recorded law and target are the trainer's count term.
    let finals=(0..examples.len()).map(|index|states.iter().filter(|state|state.example==index).max_by_key(|state|state.call).unwrap()).collect::<Vec<_>>();
    let laws=crate::train::count_fit::state_laws(&model,&finals,&device);
    let scored=finals.iter().zip(&laws).filter_map(|(state,law)|state.target.map(|target|(target,-law[target]))).collect::<Vec<_>>();
    assert_eq!(scored.len() as f32,metrics[M::CountTargets as usize]);
    assert_eq!(scored.iter().map(|(target,_)|*target).sum::<usize>() as f32,metrics[M::MissingTargets as usize]);
    assert_eq!(finals.iter().filter(|state|state.beyond_capacity).count() as f32,metrics[M::CountOverflows as usize]);
    let nll=scored.iter().map(|(_,nll)|*nll).sum::<f64>();
    assert!((nll-f64::from(metrics[M::CountNll as usize])).abs()<1e-4*nll.abs().max(1.0),"recorded law {nll} against the trainer's {}",metrics[M::CountNll as usize]);
    // The state measures (H095): no change and nothing opened at a rollout's first state or on a
    // forward state; later states change by their difference from the previous state of the same row,
    // and what the previous call opened is the slot growth since then. The scalars the law read are
    // the shared function's at the state's own level and call.
    for state in states.iter().filter(|state|state.call==0||!state.own) {
        assert_eq!(state.change,StateMeasures::default(),"first and forward states have no change");
        assert_eq!(state.measures.opened,0.0);
    }
    for (index,state) in states.iter().enumerate().filter(|(_,state)|state.own&&state.call>0) {
        let previous=states[..index].iter().rev().find(|earlier|earlier.example==state.example).expect("a later call has a previous state");
        assert_eq!(state.change,state.measures.minus(previous.measures),"the change is from the previous call's state");
        assert_eq!(state.measures.opened,(state.slots-previous.slots) as f64);
    }
    for state in states.iter() {
        assert_eq!(state.measures.resolved+state.measures.unresolved,state.slots as f64);
        assert_eq!(state.measures.slots,state.slots as f64);
        let context=dre_relations::count_features::CountContext{level:state.level,call:state.call,previous:None};
        assert_eq!(state.scalars,dre_relations::count_features::count_scalars(&state.measures,&state.change,&context).to_vec());
    }
    // (g) A capped read: max_calls 2 lets each own rollout take one exposure call at most.
    device.seed(19);
    let plan=PlannedMicrobatch{placement:(0..examples.len()).map(|index|vec![index]).collect(),tokens,slots_per_row:max_slots,oversized_document:false};
    let encoded=dre_encoder::EncoderOutput{h_early:early.clone(),h_final:last.clone(),relays_final:fixture_relays(&config,&plan.placement,&device)};
    let capped=rollout(&model,&config,&examples,&plan,max_slots,2,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,
        encoded,relations.clone(),tokens,true,None).unwrap();
    assert!(capped.count_states.iter().all(|state|state.call<=1),"a capped rollout stops at its cap");
}
