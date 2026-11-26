//! CPU checks of the production H070 corruption, pre-birth supervision and content consumer.
use super::*;

fn example() -> (ProductionExample, RelationExtractorConfig) {
    super::super::exp004_tests::example()
}


/// H089 tier 1: own-state coverage is the forward branch's. A slot covers a fact when its revealed
/// fields are consistent with one of the fact's aliases; one slot covers at most one fact; a
/// revealed EMPTY or revealed-inconsistent slot covers nothing. A row with more hidden slots than
/// facts has target 0 by design; the fully-revealed definition would have counted every fact missing.
#[test]
fn own_state_coverage_matches_forward_branch_cpu(){
    let device=Device::cpu().autodiff();
    let no_relation=2;
    let gold=vec![GoldTriplet{label:0,alternatives:vec![RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]}]},
        GoldTriplet{label:1,alternatives:vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}]}];
    let fact0=GoldTriplet::assignment(&gold[0].alternatives[0]);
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
    let gold=vec![GoldTriplet{label:1,alternatives:vec![RawAlternative{tokens:[1,0,1,3,4],bytes:[0,0,0,0]},RawAlternative{tokens:[1,2,2,3,4],bytes:[0,1,0,0]}]},
        GoldTriplet{label:2,alternatives:vec![RawAlternative{tokens:[2,5,5,6,6],bytes:[0,0,0,0]}]}];
    let (no_relation,none)=(0,9);
    let condition=ChainEvidence::hidden(4);
    let placed=vec![Some((0,0)),None,None,None];
    let partial=content_target(&condition,&placed,&gold,Vec::new(),false,no_relation,none);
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
    let trusted=content_target(&condition,&placed,&gold,Vec::new(),true,no_relation,none);
    assert!(trusted.joint.slot_absent.is_empty());assert_eq!((trusted.empties,trusted.excluded_slots),(3,0));
    for slot in 1..4 {assert_eq!(trusted.joint.fields[slot][0],FieldEvidence::Values(vec![no_relation]));}
    // Nothing placed: no exclusion; an unmatched slot with a revealed relation is left as it is.
    let none_placed=content_target(&condition,&[None,None,None,None],&gold,Vec::new(),false,no_relation,none);
    assert_eq!((none_placed.excluded_slots,none_placed.joint.clone()),(0,condition.clone()));
    let mut revealed=condition.clone();revealed.fields[2][0]=FieldEvidence::Values(vec![1]);
    let kept=content_target(&revealed,&placed,&gold,Vec::new(),false,no_relation,none);
    assert_eq!(kept.excluded_slots,2);assert!(kept.joint.slot_absent(2).is_empty());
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
    let gold = GoldTriplet { label: 3, alternatives: vec![
        RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0; 4] },
    ]};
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
    let gold=(0..32).map(|label|GoldTriplet{label,alternatives:vec![RawAlternative{tokens:[label,0,0,1,1],bytes:[0,1,0,1]}]}).collect::<Vec<_>>();
    let coarse=forward_slots(&gold,0.8,331,7);let fine=forward_slots(&gold,0.2,331,7);
    assert!(!coarse.is_empty() && coarse.len()<fine.len() && fine.len()<gold.len());
    for (earlier,later) in coarse.iter().zip(&fine){
        assert_eq!(earlier.fact,later.fact);
        for field in 0..5{assert!(!earlier.reveal[field] || later.reveal[field]);}
    }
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
    let mut gold=vec![GoldTriplet{label:0,alternatives:vec![RawAlternative{tokens:[0,0,0,1,1],bytes:[0,1,0,1]}]},
        GoldTriplet{label:1,alternatives:vec![RawAlternative{tokens:[1,1,1,0,0],bytes:[0,1,0,1]}]}];
    // A later alias at the same raw boundary is still this fact, not another identity.
    gold[0].alternatives.push(RawAlternative{tokens:[0,0,1,1,1],bytes:[0,0,0,1]});
    let dup=GoldTriplet::assignment(&gold[0].alternatives[1]);
    let state=MaskedState::revealed(&plan,&domains,&reference,3,no_relation,
        &[Some(dup.clone()),Some(dup),None],&[[true;5],[true;5],[false;5]]).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let relations=Tensor::<2>::from_floats([[0.1,0.2],[0.3,0.4],[0.5,0.6]],&device);
    let prior=CountPriorInput::h070_document(0,0,"redocred","en",2,cap).unwrap();
    let pre=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,1.0,&[prior]).unwrap();
    let [decision]=crate::extract::pre_openings(&pre,&state,&[crate::extract::OpeningRow{row:0,level:0.5,key:73,call:1}],31).unwrap()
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
    let condition=supplied_condition(&post,&post_state,0).unwrap();
    let placed=matched_aliases(&post,std::slice::from_ref(&condition),0,&gold,&[]).unwrap();
    assert_eq!(placed.iter().flatten().count(),2);
    let span=|token|[PointerEndpoint{token,byte_offset:0},PointerEndpoint{token,byte_offset:1}];
    let negative=TupleSet{relations:vec![1],subjects:vec![span(0)],objects:vec![span(1)]};
    let partial=content_target(&condition,&placed,&gold,vec![negative.clone()],false,no_relation,context.none);
    let trusted=content_target(&condition,&placed,&gold,Vec::new(),true,no_relation,context.none);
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
        let [field,slot,token,_]=target.byte_points[0];
        let mut event=target.joint;
        let evidence=std::slice::from_ref(&condition);
        let nll=|event:&ChainEvidence|f64::from(host(post.call.event_nll(std::slice::from_ref(event),evidence).inner())[0]);
        let exact=nll(&event);
        event.fields[slot][field+1]=FieldEvidence::Values(vec![token]);
        let coarse=nll(&event);
        let mut total=0.0;
        for &point in post_ref.legal_pairs(slot).iter().filter(|p|p.token==token) {
            event.fields[slot][field+1]=FieldEvidence::EndpointValues(vec![point]);
            total+=(coarse-nll(&event)).exp();
        }
        assert!(exact.is_finite() && exact>=coarse-1e-5 && (total-1.0).abs()<1e-4,
            "joint NLL {exact}, token NLL {coarse}, conditional byte mass {total}");
    }
    let grads=GradientsParams::from_grads(count_nll.backward(),&head);
    let residual=host(grads.get::<2>(head.count_output.weight.id).expect("trusted pre-birth count reaches residual weights"));
    assert!(residual.iter().all(|v|v.is_finite()) && residual.iter().any(|&v|v!=0.0));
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
    let inventory = model.prepare_relation_inventory(&tokenizer, &config.ontology.relations, &device).unwrap();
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
                let objective = objective(&model, &config, single, &plan[0],max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,update, config.train.sampling_seed, 0, pad, &inventory, &device, false, None).unwrap();
                soft[usize::from(closed)] = host(objective.denoising_metrics.clone().inner())[super::DenoisingMetric::SoftMaskedDocuments as usize];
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
        let encoded=dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:Tensor::zeros([rows,16,4,hidden],&device)};
        let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let objective=rollout_alone(&model,&config,&examples,&plan,max_slots,2,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,encoded,relations,plan.tokens,false).unwrap();
        assert!(host(objective.total.clone().inner())[0].is_finite());
        assert!(objective.gradients.is_some(),"an attached objective has gradients");
        for (total,value) in metrics.iter_mut().zip(host(objective.denoising_metrics.inner())) {*total+=value;}
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(5.0,3.0));
    let (scored,beyond)=(metrics[M::CountTargets as usize],metrics[M::CountOverflows as usize]);
    assert_eq!(scored+beyond,3.0,"every trusted document is either scored or counted beyond capacity");
    assert!(scored>=1.0,"the forward one-fact document always fits");
    assert!(beyond>=1.0,"two facts never fit one slot");
    assert!(metrics[M::CountNll as usize].is_finite());
}

/// `rollout` of one microbatch whose own rows run their exposure alone.
#[allow(clippy::too_many_arguments)]
fn rollout_alone(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],plan:&PlannedMicrobatch,
    max_slots:usize,max_calls:usize,own_probability:f64,step:usize,seed:u64,occurrence_offset:usize,encoded:dre_encoder::EncoderOutput,
    relations:Tensor<2>,tokens:usize,read_counts:bool)->Result<JointObjective,String>{
    let plain=dre_encoder::EncoderOutput{h_early:encoded.h_early.clone().inner(),h_final:encoded.h_final.clone().inner(),
        relays_final:encoded.relays_final.clone().inner()};
    let exposed=exposures(model,config,examples,std::slice::from_ref(plan),&[Some(plain)],Some(relations.clone()),max_slots,max_calls,
        own_probability,step,seed,occurrence_offset,read_counts)?;
    rollout(model,config,examples,plan,max_slots,max_calls,own_probability,step,seed,occurrence_offset,encoded,relations,tokens,read_counts,&exposed)
}

/// Five documents through both branches, trusted and partial, for the batched tests: fixed random
/// banks stand in for the encoder (the same banks alone and together); own exposure runs up to
/// three calls, so rows stop their exposure at different calls while the others continue.
struct Fixture {
    examples:Vec<ProductionExample>,config:RelationExtractorConfig,model:RelationExtractor,device:Device,
    relations:Tensor<2>,banks:Vec<(Tensor<3>,Tensor<3>)>,seed:u64,
}
const FIXTURE_SLOTS:usize=2;
const FIXTURE_CALLS:usize=3;

fn fixture()->Fixture {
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
    Fixture{examples,config,model,device,relations,banks,seed}
}

impl Fixture {
    /// The objective of each microbatch of `plans` (each a placement of documents in encoder rows).
    /// `merged`: every microbatch's own rows run their exposure as one batch, as the trainer does;
    /// otherwise each microbatch's own rows run theirs alone. Also the exposures (one when merged).
    fn objectives(&self,plans:&[Vec<Vec<usize>>],merged:bool)->(Vec<JointObjective>,Vec<Exposures>) {
        let (examples,hidden)=(&self.examples,self.config.denoiser.hidden);
        let built=plans.iter().map(|placement|{
            let tokens=placement.iter().map(|row|row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>()).max().unwrap();
            let packed=|pick:fn(&(Tensor<3>,Tensor<3>))->Tensor<3>|Tensor::cat(placement.iter().map(|row|{
                let mut parts=row.iter().map(|&index|pick(&self.banks[index])).collect::<Vec<_>>();
                let used=row.iter().map(|&index|examples[index].tokenized.len()).sum::<usize>();
                if used<tokens {parts.push(Tensor::zeros([1,tokens-used,hidden],&self.device));}
                Tensor::cat(parts,1)
            }).collect(),0);
            let encoded=dre_encoder::EncoderOutput{h_early:packed(|banks|banks.0.clone()),h_final:packed(|banks|banks.1.clone()),
                relays_final:Tensor::zeros([placement.len(),16,4,hidden],&self.device)};
            (PlannedMicrobatch{placement:placement.clone(),tokens,slots_per_row:FIXTURE_SLOTS,oversized_document:false},encoded,tokens)
        }).collect::<Vec<_>>();
        let expose=|parts:&[&(PlannedMicrobatch,dre_encoder::EncoderOutput,usize)]|exposures(&self.model,&self.config,examples,
            &parts.iter().map(|part|part.0.clone()).collect::<Vec<_>>(),
            &parts.iter().map(|part|Some(dre_encoder::EncoderOutput{h_early:part.1.h_early.clone().inner(),h_final:part.1.h_final.clone().inner(),
                relays_final:part.1.relays_final.clone().inner()})).collect::<Vec<_>>(),
            Some(self.relations.clone()),FIXTURE_SLOTS,FIXTURE_CALLS,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,self.seed,0,false).unwrap();
        let exposed=if merged {vec![expose(&built.iter().collect::<Vec<_>>())]} else {built.iter().map(|part|expose(&[part])).collect()};
        let objectives=built.into_iter().enumerate().map(|(index,(plan,encoded,tokens))|rollout(&self.model,&self.config,examples,&plan,
            FIXTURE_SLOTS,FIXTURE_CALLS,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,self.seed,0,encoded,self.relations.clone(),tokens,false,
            &exposed[if merged {0} else {index}]).unwrap()).collect();
        (objectives,exposed)
    }
}

/// `together` equals the sum of `alone`: the objective without the linker term, every summed
/// metric, the gradients of head and circuit parameters, and the circuit flows, at f32 tolerance.
fn assert_sum_equal(fixture:&Fixture,together:&JointObjective,alone:&[JointObjective],what:&str){
    use DenoisingMetric as M;
    let (model,hidden)=(&fixture.model,fixture.config.denoiser.hidden);
    let failures=std::cell::RefCell::new(Vec::new());
    let close=|together:&[f32],alone:&[f32],name:&str|{
        assert_eq!(together.len(),alone.len(),"{what}: {name}");
        let scale=together.iter().chain(alone).fold(1.0f32,|scale,value|scale.max(value.abs()));
        for (index,(a,b)) in together.iter().zip(alone).enumerate() {
            if (a-b).abs()>2e-5*scale {failures.borrow_mut().push(format!("{what}: {name}[{index}]: {a} together against {b} alone"));}
        }
    };
    let sum=|values:Vec<Vec<f32>>|values.into_iter().reduce(|a,b|a.iter().zip(&b).map(|(a,b)|a+b).collect()).unwrap();
    // The linker's dropout draws from the device's random stream, whose order differs between a
    // batch and its documents alone: the total without the linker term is the objective metric.
    let metrics=host(together.denoising_metrics.clone().inner());
    let alone_metrics=alone.iter().map(|objective|host(objective.denoising_metrics.clone().inner())).collect::<Vec<_>>();
    let set=[M::Microbatches,M::SoftMaskScaleRelation,M::SoftMaskSteepnessRelation,M::SoftMaskCentreRelation,M::SoftMaskScaleEndpoint,
        M::SoftMaskSteepnessEndpoint,M::SoftMaskCentreEndpoint,M::SoftEvidenceRelation,M::SoftEvidenceEndpoint].map(|metric|metric as usize);
    let summed=sum(alone_metrics.clone());
    for index in (0..JOINT_METRIC_WIDTH).filter(|&index|index!=M::LinkerLoss as usize) {
        let expected=if set.contains(&index) {alone_metrics[0][index]} else {summed[index]};
        close(&[metrics[index]],&[expected],&format!("metric {index} (alone: {:?})",alone_metrics.iter().map(|metrics|metrics[index]).collect::<Vec<_>>()));
    }
    assert_eq!(together.slots,alone.iter().map(|objective|objective.slots).sum::<usize>(),"{what}: slots");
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
        close(&padded(gradients(together,id),length),&sum(alone.iter().map(|objective|padded(gradients(objective,id),length)).collect()),name);
    }
    let projection=model.denoiser.chain_circuit.relation_projection.weight.id;
    let size=model.denoiser.chain_circuit.relation_projection.weight.val().dims().iter().product();
    close(&padded(gradients2(together,projection),size),&sum(alone.iter().map(|objective|padded(gradients2(objective,projection),size)).collect()),
        "relation projection");
    // The endpoint byte laws' gradients: the four byte-query projections of the pointer head.
    let pointer=&model.denoiser.pointer_head;
    let mut byte_gradient=0.0f32;
    for (name,linear) in [("subject start byte query",&pointer.subject_start_byte_query),("subject end byte query",&pointer.subject_end_byte_query),
        ("object start byte query",&pointer.object_start_byte_query),("object end byte query",&pointer.object_end_byte_query)] {
        let (id,size)=(linear.weight.id,linear.weight.val().dims().iter().product());
        let together_gradient=padded(gradients2(together,id),size);
        byte_gradient=together_gradient.iter().fold(byte_gradient,|largest,value|largest.max(value.abs()));
        close(&together_gradient,&sum(alone.iter().map(|objective|padded(gradients2(objective,id),size)).collect()),name);
    }
    assert!(byte_gradient>0.0,"{what}: the byte laws receive a gradient");
    let flows=|objective:&JointObjective|objective.circuit_flows.as_ref().map(|flows|{
        let set=|set:&dre_relations::chain_circuit::FlowSet|[host(set.initial.clone()),host(set.transition.clone())].concat();
        ([set(&flows.flows.positive),set(&flows.flows.negative),set(&flows.reach)].concat(),flows.documents,flows.targets)
    });
    let (together_flows,documents,targets)=flows(together).expect("scored documents have flows");
    let alone_flows=alone.iter().filter_map(flows).collect::<Vec<_>>();
    let (alone_documents,alone_targets)=(alone_flows.iter().map(|flows|flows.1).sum::<usize>(),alone_flows.iter().map(|flows|flows.2).sum::<usize>());
    close(&together_flows,&sum(alone_flows.into_iter().map(|flows|flows.0).collect()),"circuit flows");
    let failures=failures.into_inner();
    assert!(failures.is_empty(),"{} mismatches:\n{}",failures.len(),failures.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
    assert_eq!((documents,targets),(alone_documents,alone_targets),"{what}: flow documents and targets");
}

/// The batched objective equals the sum of each document's objective alone (a microbatch of one),
/// two documents packed in one encoder row (`assert_sum_equal`).
#[test]
fn batched_objective_equals_each_document_alone_cpu(){
    use DenoisingMetric as M;
    let fixture=fixture();
    let together=fixture.objectives(&[vec![vec![0,1],vec![2],vec![3],vec![4]]],false).0.remove(0);
    let alone=(0..fixture.examples.len()).map(|index|fixture.objectives(&[vec![vec![index]]],false).0.remove(0)).collect::<Vec<_>>();
    let metrics=host(together.denoising_metrics.clone().inner());
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(5.0,3.0));
    assert!(metrics[M::DetachedPasses as usize]>0.0,"own documents run detached exposure");
    assert_sum_equal(&fixture,&together,&alone,"batched");
}

/// An update of two microbatches whose own rows run their exposure as one batch gives each
/// microbatch the loss, metrics, gradients and flows it has with its own rows exposed alone, and
/// every own row the same final slots, level, call, passes and revealed fields.
#[test]
fn merged_exposure_equals_each_microbatch_exposed_alone_cpu(){
    let fixture=fixture();
    let plans=[vec![vec![0,1],vec![2]],vec![vec![3],vec![4]]];
    let (merged,joint)=fixture.objectives(&plans,true);
    let (alone,separate)=fixture.objectives(&plans,false);
    assert_eq!(joint[0].rows(),3,"the three own documents run one exposure batch");
    for (index,(merged,alone)) in merged.iter().zip(&alone).enumerate() {
        assert_sum_equal(&fixture,merged,std::slice::from_ref(alone),&format!("microbatch {index}"));
    }
    let joint=&joint[0];
    for exposed in &separate {
        for (&example,&row) in &exposed.rows {
            let &merged_row=joint.rows.get(&example).expect("every own row is exposed once");
            assert_eq!((joint.counts[merged_row],joint.calls[merged_row],joint.passes[merged_row],joint.observed[merged_row]),
                (exposed.counts[row],exposed.calls[row],exposed.passes[row],exposed.observed[row]),"example {example}");
            assert_eq!(joint.levels[merged_row].to_bits(),exposed.levels[row].to_bits(),"example {example} level");
            let fields=|exposures:&Exposures,row:usize|{
                let state=exposures.state.as_ref().expect("an exposure with own rows has a state");
                let queries=state.owners()/exposures.rows();
                state.revealed_indices()[row*queries..row*queries+exposures.counts[row]].to_vec()
            };
            assert_eq!(fields(joint,merged_row),fields(exposed,row),"example {example} revealed fields");
        }
    }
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
        let encoded=dre_encoder::EncoderOutput{h_early:bank(),h_final:bank(),relays_final:Tensor::zeros([rows,16,4,hidden],&device)};
        let relations=Tensor::<2>::random([labels,hidden],burn::tensor::Distribution::Normal(0.0,0.02),&device);
        let objective=rollout_alone(&model,&config,&examples,&plan,1,2,warmup.own_trajectory_probability(8064),8064,seed,0,encoded,relations,plan.tokens,false).unwrap();
        for (total,value) in metrics.iter_mut().zip(host(objective.denoising_metrics.inner())) {*total+=value;}
    }
    assert_eq!((metrics[M::Documents as usize],metrics[M::OwnDocuments as usize]),(4.0,0.0));
}

/// The opening trace carries every field the H078 premise checks read, the counterfactual opening at
/// n̂ = the fact-target slots included.
#[test]
fn opening_trace_prints_every_field_cpu(){
    use dre_relations::slot_born::{OpeningDecision,OpeningKind,SlotBirthPlan};
    let device=Device::cpu();
    let law=dre_relations::triplet_head::MissingCountDistribution{row:2,document:0,n_hat:0,empty_mass:2.75,max_slots:8,
        measures:Default::default(),stalled:0,log_probabilities:Tensor::<1>::from_floats([0.0f32].as_slice(),&device)};
    let decision=OpeningDecision{expected_missing:27.8,expected_f1:0.8,tail_cut:14,openings:1,next_level:0.96,kind:OpeningKind::Open,futile:false};
    let plan=SlotBirthPlan{first_newborn_id:3,newborn_count:1,birth_level:1.0,next_level:0.96,existing_reveal_probability:0.04,
        kind:OpeningKind::Open,terminal:false,cap_terminal:false,futile:false};
    let counterfactual=OpeningDecision{expected_missing:25.0,expected_f1:0.8,tail_cut:12,openings:3,next_level:0.88,kind:OpeningKind::Open,futile:false};
    let counterfactual_plan=SlotBirthPlan{newborn_count:3,next_level:0.88,existing_reveal_probability:0.12,..plan};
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
        let encoded=dre_encoder::EncoderOutput{h_early:early.clone(),h_final:last.clone(),relays_final:Tensor::zeros([examples.len(),16,4,hidden],&device)};
        let plan=PlannedMicrobatch{placement:(0..examples.len()).map(|index|vec![index]).collect(),tokens,slots_per_row:max_slots,oversized_document:false};
        rollout_alone(&model,&config,&examples,&plan,max_slots,max_calls,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,
            encoded,relations.clone(),tokens,read).unwrap()
    };
    let (plain,read)=(run(false),run(true));
    assert!(plain.count_states.is_empty());
    let metrics=host(plain.denoising_metrics.clone().inner());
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
        let context=dre_relations::count_features::CountContext{level:state.level,call:state.call,previous:None,..Default::default()};
        assert_eq!(state.scalars,dre_relations::count_features::count_scalars(&state.measures,&state.change,&context).to_vec());
    }
    // H097: the trainer carries the same answer progress; an own rollout whose answer has not
    // improved for FUTILITY_PATIENCE passes has no later state.
    for index in 0..examples.len() {
        let mine=states.iter().filter(|state|state.example==index&&state.own).collect::<Vec<_>>();
        let mut carried=dre_relations::count_features::CountContext::default();
        for (position,state) in mine.iter().enumerate() {
            if carried.stalled(&state.measures)>=dre_relations::slot_born::FUTILITY_PATIENCE {
                assert_eq!(position+1,mine.len(),"{}: a stalled rollout stops",examples[index].record.id);
            }
            carried.carry(state.measures);
        }
    }
    // (g) A capped read: max_calls 2 lets each own rollout take one exposure call at most.
    device.seed(19);
    let encoded=dre_encoder::EncoderOutput{h_early:early.clone(),h_final:last.clone(),relays_final:Tensor::zeros([examples.len(),16,4,hidden],&device)};
    let plan=PlannedMicrobatch{placement:(0..examples.len()).map(|index|vec![index]).collect(),tokens,slots_per_row:max_slots,oversized_document:false};
    let capped=rollout_alone(&model,&config,&examples,&plan,max_slots,2,crate::train::production_loop::REGISTERED_OWN_PROBABILITY,0,seed,0,
        encoded,relations.clone(),tokens,true).unwrap();
    assert!(capped.count_states.iter().all(|state|state.call<=1),"a capped rollout stops at its cap");
}
