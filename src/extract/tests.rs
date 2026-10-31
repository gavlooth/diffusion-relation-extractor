use super::*;
use terminal::{FinalDecision,FinalFact};
fn labels()->Vec<String>{vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()]}
fn fact(query:usize,subject:(usize,usize),object:(usize,usize),relation:usize,p:f32)->FinalDecision{
    FinalDecision::Fact(FinalFact{query,subject,object,relation,probability:p,distribution:vec![0.1,0.6,0.3],
        evidence:Vec::new(),byte_offsets:[0;4]})
}
fn project(source:&SourceText,decisions:Vec<FinalDecision>,groups:Vec<usize>,links:&[(usize,usize,f32)])
    ->(ExtractionOutput,Vec<SlotReport>,terminal::Inventory){
    let labels=labels();let inventory=terminal::inventory(source,decisions,&labels,&[0,1,2],0);
    assert_eq!(groups.len(),inventory.mentions.len());
    let reps=terminal::representatives(&inventory,&groups,links);
    let emitted=reps.iter().enumerate().map(|(i,&rep)|i==rep).collect::<Vec<_>>();
    let (output,reports)=terminal::output("fixture",source,&labels,&inventory,&groups,&reps,&emitted,&vec![false;reps.len()],None).unwrap();
    (output,reports,inventory)
}
#[test]
fn terminal_aliases_never_rewrite_selected_source_spans_cpu(){
    let source=SourceText::new("Acme Bob ACME");
    let (output,reports,_)=project(&source,vec![fact(4,(0,4),(5,8),1,0.3),fact(8,(9,13),(5,8),1,0.8)],vec![0,1,0],&[]);
    assert_eq!(output.entities.len(),2);assert_eq!(output.relations.len(),2);
    assert_eq!(output.entities[0].mentions.as_ref().unwrap(),&vec![ByteSpan::new(0,4).unwrap(),ByteSpan::new(9,13).unwrap()]);
    assert_eq!(output.relations[1].subject_span,ByteSpan::new(9,13).unwrap());
    assert_eq!(reports[1].subject_span,output.relations[1].subject_span);
    let mut bad=output.clone();bad.relations[1].subject_span=ByteSpan::new(5,8).unwrap();
    assert!(verify_grounding(&bad,&source).is_err());
}
#[test]
fn terminal_exact_duplicate_preserves_strongest_fact_under_cardinality_cpu(){
    use crate::{OntologyConfig,TextConfig,fixture_tokenizer_config};
    use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance,SolverLimits};
    let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let labels=vec!["NO_RELATION".into(),"webred:P375".into(),"redfm:S".into()];
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(labels.clone(),"NO_RELATION".into()));
    let solver=crate::guidance::PreparedOntology::new(&config).unwrap().solver;
    let source=SourceText::new("A B C");
    let entities:Vec<_>=(0..3).map(|i|EntityFacts{id:i.to_string(),canonical_id:None,types:Vec::new(),
        provenance:TypeProvenance::Unknown,types_complete:false}).collect();
    for reverse in [false,true] {
        let mut decisions=vec![fact(0,(0,1),(2,3),1,0.01),fact(8,(0,1),(2,3),1,0.70),fact(2,(0,1),(4,5),1,0.20)];
        if reverse {decisions.reverse();}
        let inventory=terminal::inventory(&source,decisions,&labels,&[0,1],0);
        let slots:Vec<_>=inventory.endpoints.iter().map(|p|ConstraintSlot{subject:p[0],object:p[1]}).collect();
        let scores:Vec<Vec<f64>>=inventory.facts.iter().map(|f|f.distribution.iter().map(|&p|f64::from(p).ln()).collect()).collect();
        let probabilities:Vec<_>=inventory.facts.iter().map(|f|f64::from(f.probability)).collect();
        let fixed=vec![Some(1);2];let domain=[0,1];
        let projection=solver.project_facts(&slots,&entities,&[0,1,2],&scores,&probabilities,Some(&fixed),&[&domain,&domain],
            SolverLimits{max_component_slots:4,max_assignments:100,max_total_assignments:100}).unwrap();
        let emitted:Vec<_>=projection.solution.labels.iter().map(|&label|label!=0).collect();
        let (output,_)=terminal::output("fixture",&source,&labels,&inventory,&[0,1,2],&[0,1],&emitted,&[false,false],None).unwrap();
        assert_eq!(output.relations.len(),1);
        assert_eq!(output.relations[0].object_span,ByteSpan::new(2,3).unwrap(),"a weak earlier duplicate must not reverse the hard-constraint winner");
        assert_eq!(output.relations[0].raw_score,Some(0.70));
        assert_eq!(inventory.diagnostics.duplicate_removed,1);
    }
    let tied=terminal::inventory(&source,vec![fact(8,(0,1),(2,3),1,0.70),fact(2,(0,1),(2,3),1,0.70),
        fact(3,(0,1),(2,3),2,0.50)],&labels,&[0,1,2],0);
    assert_eq!(tied.facts.iter().map(|f|(f.query,f.relation)).collect::<Vec<_>>(),vec![(2,1),(3,2)]);
}
#[test]
fn terminal_learned_duplicate_representative_keeps_its_own_bytes_and_label_cpu(){
    let source=SourceText::new("Acme Bob ACME");
    let decisions=vec![fact(4,(0,4),(5,8),1,0.3),fact(8,(9,13),(5,8),1,0.8),fact(5,(0,4),(5,8),2,0.9)];
    // Inventory key order: (Acme,R,Bob), (Acme,S,Bob), (ACME,R,Bob).
    let (output,reports,_)=project(&source,decisions,vec![0,1,0],&[(0,2,0.99),(0,1,0.99)]);
    assert_eq!(output.relations.len(),2,"different selected relations cannot be merged");
    assert!(output.relations.iter().any(|r|r.subject_span==ByteSpan::new(9,13).unwrap()&&r.predicate_id=="redfm:R"));
    assert_eq!(reports[0].duplicate_representative,Some(8));assert!(!reports[0].emitted);
    assert!(reports[2].emitted);
}
#[test]
fn terminal_empty_invalid_incoherent_foreign_schema_decisions_are_not_fabricated_cpu(){
    let source=SourceText::new("李🙂 Bob");let labels=labels();
    let inventory=terminal::inventory(&source,vec![FinalDecision::Empty,FinalDecision::Invalid,
        fact(2,(1,3),(8,11),1,0.5), // starts inside a UTF-8 codepoint
        fact(3,(3,3),(8,11),1,0.5), // empty
        fact(4,(7,3),(8,11),1,0.5), // backwards
        fact(5,(0,3),(8,12),1,0.5), // beyond source
        fact(6,(0,3),(8,11),2,0.5), // foreign requested schema
        fact(7,(0,3),(8,11),0,0.5)],&labels,&[0,1],0);
    assert!(inventory.facts.is_empty());assert!(inventory.mentions.is_empty());
    assert_eq!(inventory.diagnostics.retained_no_relation,1);
    assert_eq!(inventory.diagnostics.boundary_no_answer,7);
    let (output,reports)=terminal::output("fixture",&source,&labels,&inventory,&[],&[],&[],&[],None).unwrap();
    assert!(output.entities.is_empty()&&output.relations.is_empty()&&reports.is_empty());
    let (_,_,empty)=project(&source,vec![FinalDecision::Empty],Vec::new(),&[]);
    assert!(empty.mentions.is_empty(),"EMPTY does not invent endpoint offsets");
}
#[test]
fn terminal_multibyte_in_token_repeated_spans_remain_byte_exact_cpu(){
    let text="é李🙂 é李🙂";let source=SourceText::new(text);
    // Select an in-token Chinese character and a separate emoji occurrence.
    let (output,_,_)=project(&source,vec![fact(0,(2,5),(15,19),1,0.4)],vec![0,1],&[]);
    let relation=&output.relations[0];
    assert_eq!(&text.as_bytes()[relation.subject_span.start()..relation.subject_span.end()],"李".as_bytes());
    assert_eq!(&text.as_bytes()[relation.object_span.start()..relation.object_span.end()],"🙂".as_bytes());
    assert_eq!(relation.object_span.start(),15,"repeated surfaces never relocate to their first occurrence");
    verify_grounding(&output,&source).unwrap();
}
#[test]
fn terminal_inventory_has_no_32_entity_cap_cpu(){
    let text="x".repeat(80);let source=SourceText::new(&text);
    let decisions=(0..40).map(|i|fact(i,(2*i,2*i+1),(2*i+1,2*i+2),1,0.5)).collect();
    let (output,_,inventory)=project(&source,decisions,(0..80).collect(),&[]);
    assert_eq!(inventory.mentions.len(),80);assert_eq!(output.entities.len(),80);assert_eq!(output.relations.len(),40);
}
#[test]
fn terminal_discarded_constraints_do_not_emit_isolated_entities_cpu(){
    let source=SourceText::new("Alice Bob");let labels=labels();
    let inventory=terminal::inventory(&source,vec![fact(0,(0,5),(6,9),1,0.5)],&labels,&[0,1,2],0);
    let (output,reports)=terminal::output("fixture",&source,&labels,&inventory,&[0,1],&[0],&[false],&[true],None).unwrap();
    assert!(output.entities.is_empty()&&output.relations.is_empty());
    assert_eq!(reports.len(),1);assert!(reports[0].hard_constraint_repair);
}
#[test]
fn terminal_public_json_round_trip_scores_native_exact_selected_spans_cpu(){
    use crate::{OntologyConfig,TextConfig,fixture_tokenizer_config};
    use crate::train::production_data::prepare_example;
    use dre_text::{EntityOutput,RelationOutput};
    let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(labels(),"NO_RELATION".into()));
    let record=serde_json::from_value(serde_json::json!({
        "id":"fixture","text":"Acme met Bob. ACME","source":"redfm","language":"en","split":"validation",
        "licence":"fixture","annotation_quality":"gold","text_origin":"publisher","source_id":null,
        "source_title":null,"converter_version":"fixture",
        "entities":[{"id":0,"mentions":[{"start":0,"end":4,"text":"Acme"},{"start":14,"end":18,"text":"ACME"}],"entity_type":"unknown","source_id":null},
            {"id":1,"mentions":[{"start":9,"end":12,"text":"Bob"}],"entity_type":"unknown","source_id":null}],
        "relations":[{"subject":0,"object":1,"label":"redfm:R","evidence":[],"evidence_granularity":null,"metadata":{}}]
    })).unwrap();
    let ids=config.ontology.labels.iter().cloned().enumerate().map(|(i,label)|(label,i)).collect();
    let example=prepare_example(record,&tokenizer,&ids,4096).unwrap().unwrap();
    let source=SourceText::new(&example.record.text);
    let (original,reports,inventory)=project(&source,vec![fact(0,(14,18),(9,12),1,0.7)],vec![0,1],&[]);
    let json:serde_json::Value=serde_json::from_str(&original.to_json()).unwrap();
    let span=|value:&serde_json::Value|ByteSpan::new(value["start_byte"].as_u64().unwrap() as usize,value["end_byte"].as_u64().unwrap() as usize).unwrap();
    let output=ExtractionOutput{source_id:json["source_id"].as_str().unwrap().into(),source_text_unchanged:json["source_text_unchanged"].as_bool().unwrap(),
        calibration_status:json["calibration_status"].as_str().unwrap().into(),
        entities:json["entities"].as_array().unwrap().iter().map(|e|EntityOutput{id:e["id"].as_str().unwrap().into(),span:span(&e["span"]),
            mentions:Some(e["mentions"].as_array().unwrap().iter().map(&span).collect()),confidence:None,raw_score:None}).collect(),
        relations:json["relations"].as_array().unwrap().iter().map(|r|RelationOutput{subject_entity_id:r["subject_entity_id"].as_str().unwrap().into(),
            object_entity_id:r["object_entity_id"].as_str().unwrap().into(),predicate_id:r["predicate_id"].as_str().unwrap().into(),
            subject_span:span(&r["subject_span"]),object_span:span(&r["object_span"]),fact_probability:None,confidence:None,
            raw_score:Some(r["raw_score"].as_f64().unwrap() as f32),evidence:r["evidence"].as_array().unwrap().iter().map(&span).collect(),
            fields_resolved_from_masks:vec!["subject","predicate","object","evidence"]}).collect(),constraints:Vec::new()};
    assert_eq!(output,original);
    let slots=output.relations.iter().zip(reports).map(|(wire,mut report)|{report.subject_entity_id=wire.subject_entity_id.clone();
        report.object_entity_id=wire.object_entity_id.clone();report.predicate_id=wire.predicate_id.clone();
        report.subject_span=wire.subject_span;report.object_span=wire.object_span;report}).collect();
    let extraction=Extraction{output,step_checks:Vec::new(),slots,terminal_fact_probabilities:Vec::new(),input_ids:Vec::new(),
        mode:ExtractionMode::ProposedEntities,average_refinement_steps:10.0,slot_steps:vec![10],output_diagnostics:inventory.diagnostics,
        diagnostics:None,refinement:Default::default(),round_readouts:Vec::new()};
    assert_eq!(crate::eval::modes::extraction_counts(&example,&extraction,&config),[1,0,0]);
    verify_grounding(&extraction.output,&source).unwrap();
}

#[test]
fn supplied_inventories_change_final_triplets_with_identical_neural_scores_and_seed_cpu(){
    use burn::module::Param;
    use dre_relations::joint_circuit::RelationDomains;
    let device=Device::ndarray();device.seed(31);
    let mut head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(&device);
    let zero=|linear:&mut burn::nn::Linear|{
        linear.weight=Param::from_tensor(Tensor::zeros(linear.weight.val().dims(),&device));
        if let Some(bias)=&linear.bias {linear.bias=Some(Param::from_tensor(Tensor::zeros(bias.val().dims(),&device)));}
    };
    zero(&mut head.relation_head);
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([-80.0,80.0,-80.0],&device)));
    for projection in [&mut head.pointer_head.subject_start_query,&mut head.pointer_head.subject_end_query,
        &mut head.pointer_head.object_start_query,&mut head.pointer_head.object_end_query,
        &mut head.pointer_head.subject_start_byte_query,&mut head.pointer_head.subject_end_byte_query,
        &mut head.pointer_head.object_start_byte_query,&mut head.pointer_head.object_end_byte_query] {zero(projection);}
    let source=Tensor::<3>::zeros([1,3,4],&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();let slots=plan.tensors(&device);
    let offsets=[(0,1),(2,3),(4,5)];
    let documents=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"A B C",token_offsets:&offsets}];
    let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,&layout);
    let domains=RelationDomains::all(&plan,3,0,&device);
    let a=vec![EntityMentions{id:"first".into(),mentions:vec![SpanInput{start_byte:0,end_byte:1}]}];
    let c=vec![EntityMentions{id:"last".into(),mentions:vec![SpanInput{start_byte:4,end_byte:5}]}];
    let run=|inventory:&[EntityMentions]|{
        let supplied=supplied_span_coordinates(&context,inventory).unwrap();
        let mut episode=head.initial_state(&plan,0);episode.document_keys=vec![vec![419]];
        let mut scores=Vec::new();
        for round in 0..TRIPLET_ROUNDS {
            let frame=head.round(&plan,&slots,&cache,&context,&domains,&episode,Some(&supplied)).unwrap();
            scores.push((frame.relation_logits.clone().to_data(),frame.token_logits.clone().map(|tensor|tensor.to_data())));
            if round+1==TRIPLET_ROUNDS {head.finish(&frame,&context,&mut episode).unwrap();}
            else {head.advance(&frame,&context,&mut episode,71,round).unwrap();}
            for candidate in &episode.chosen {
                let candidate=candidate.expect("singleton coherent evidence has no invalid positive assignment");
                let TripletValue::Fact{subject,object,relation}=candidate.value else{panic!("positive relation bias must not yield EMPTY");};
                assert_eq!(relation,1);
                for span in [subject,object] {assert!(inventory.iter().flat_map(|entity|&entity.mentions)
                    .any(|mention|span.start==mention.start_byte&&span.end==mention.end_byte));}
            }
        }
        (episode.chosen,scores)
    };
    let (chosen_a,scores_a)=run(&a);let (chosen_c,scores_c)=run(&c);
    assert_eq!(scores_a,scores_c,"hard evidence, not changed neural scores or seed, changes the final source tuples");
    assert_ne!(chosen_a.iter().map(|candidate|candidate.unwrap().value).collect::<Vec<_>>(),
        chosen_c.iter().map(|candidate|candidate.unwrap().value).collect::<Vec<_>>());
    let supplied=supplied_span_coordinates(&context,&[]).unwrap();
    let mut empty=head.initial_state(&plan,0);empty.document_keys=vec![vec![419]];
    let frame=head.round(&plan,&slots,&cache,&context,&domains,&empty,Some(&supplied)).unwrap();
    empty.round=TRIPLET_ROUNDS-1;
    let feedback=head.finish(&frame,&context,&mut empty).unwrap();
    assert_eq!(feedback.total_draws,0,"terminal inference never samples");
    assert!(empty.chosen.iter().all(|candidate|candidate.is_some_and(|candidate|candidate.value==TripletValue::Empty)),
        "an empty supplied inventory must leave exactly the EMPTY union event");
}

#[test]
fn tiny_raw_document_training_step_then_ten_round_grounded_extraction_cpu(){
    use burn::module::Param;
    use burn::optim::{GradientsParams,SgdConfig};
    use dre_relations::joint_circuit::{JointGoldEvents,RelationDomains};
    let device=Device::ndarray().autodiff();device.seed(113);
    let mut head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(&device);
    // Begin with a confidently wrong predicate. The real gold-event loss must
    // update the head even though its own chosen tuples miss the gold label.
    head.relation_head.weight=Param::from_tensor(Tensor::zeros([4,3],&device));
    head.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([-80.0,80.0,-80.0],&device)));
    let text="李 🙂 C";let raw=text.as_bytes().to_vec();let snapshot=sha256(&raw);
    let source_text=SourceText::new(text);
    let offsets=[(0,3),(4,8),(9,10)];
    let documents=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&offsets}];
    let features=Tensor::<3>::from_data(TensorData::new(vec![0.1,-0.2,0.3,0.4,0.2,0.1,-0.4,0.3,-0.1,0.4,0.2,-0.3],[1,3,4]),&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let slots=plan.tensors(&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&documents,head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features.clone(),&layout);
    let domains=RelationDomains::all(&plan,3,0,&device);
    let episode=head.initial_state(&plan,0);
    // Query 1 is unknown and integrated out of this document event. Gold is
    // used only in the loss, never as a recurrent input or supplied inventory.
    let gold=JointGoldEvents::from_host(vec![0],vec![2,0,0,1,1],vec![0],vec![true;5],1,&device);
    let bytes=vec![vec![[0,3,0,4]]];
    let frame=head.round(&plan,&slots,&cache,&context,&domains,&episode,None).unwrap();
    let loss=frame.document_raw_event_nll(&gold,&bytes).sum();
    let measured=loss.clone().inner().to_data().try_to_vec::<f32>().unwrap()[0];
    assert!(measured.is_finite()&&measured>0.0);
    let before=head.relation_head.bias.as_ref().unwrap().val().inner().to_data();
    let gradients=GradientsParams::from_grads(loss.backward(),&head);
    let bias_gradient=gradients.get::<1>(head.relation_head.bias.as_ref().unwrap().id).unwrap();
    assert!(bias_gradient.to_data().try_to_vec::<f32>().unwrap().iter().all(|value|value.is_finite()));
    assert!(bias_gradient.to_data().try_to_vec::<f32>().unwrap().iter().any(|value|value.abs()>1e-6));
    let mut optimizer=SgdConfig::new().init();
    head=optimizer.step(1e-3,head,gradients);
    assert_ne!(head.relation_head.bias.as_ref().unwrap().val().inner().to_data(),before,
        "a real raw-document backward and SGD step must change a current head parameter");
    drop(frame);drop(cache);drop(context);

    let inference=head.valid();let plain=Device::ndarray();let features=features.inner();
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&plain);
    let slots=plan.tensors(&plain);
    let context=SourcePointerContext::new(&plan,features.clone(),&documents,inference.pointer_head.none.val()).unwrap();
    let cache=inference.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::all(&plan,3,0,&plain);
    let entities=vec![EntityMentions{id:"subject".into(),mentions:vec![SpanInput{start_byte:0,end_byte:3}]},
        EntityMentions{id:"object".into(),mentions:vec![SpanInput{start_byte:4,end_byte:8}]}];
    let supplied=supplied_span_coordinates(&context,&entities).unwrap();
    let mut episode=inference.initial_state(&plan,0);episode.document_keys=vec![vec![1019]];
    let mut final_readout=None;
    for round in 0..TRIPLET_ROUNDS {
        let frame=inference.round(&plan,&slots,&cache,&context,&domains,&episode,Some(&supplied)).unwrap();
        if round+1==TRIPLET_ROUNDS {
            let feedback=inference.finish(&frame,&context,&mut episode).unwrap();
            assert_eq!(feedback.total_draws,0);assert_eq!(feedback.invalid_draws,0);
        }else {inference.advance(&frame,&context,&mut episode,29,round).unwrap();}
        if round+1==TRIPLET_ROUNDS {
            let (relation,_)=frame.circuit.prepared(&frame.supplied).conditional_log_marginals(false);
            let (distribution,_)=bounded_probability_readout(relation.exp().to_data().try_to_vec::<f32>().unwrap()).unwrap();
            let (start,end)=inference.evidence_for_candidates(&cache,&context,&frame,&episode.chosen,0);
            final_readout=Some((distribution,start.argmax(2).to_data().try_to_vec_as::<i32>().unwrap(),
                end.argmax(2).to_data().try_to_vec_as::<i32>().unwrap()));
        }
        assert_eq!(sha256(&raw),snapshot);assert!(source_text.matches(&raw));
        for candidate in episode.chosen.iter().flatten() {
            if let TripletValue::Fact{subject,object,..}=candidate.value {
                for span in [subject,object] {assert!([(0,3),(4,8)].contains(&(span.start,span.end)));}
            }
        }
    }
    assert_eq!(episode.round,TRIPLET_ROUNDS);
    let labels=labels();
    let (distribution,evidence_start,evidence_end)=final_readout.unwrap();
    let decisions=episode.chosen.iter().enumerate().map(|(query,candidate)|match candidate {
        None=>FinalDecision::Invalid,Some(candidate)=>match candidate.value {
            TripletValue::Empty=>FinalDecision::Empty,
            TripletValue::Fact{subject,relation,object}=>FinalDecision::Fact(FinalFact{
                query,subject:(subject.start,subject.end),object:(object.start,object.end),relation,
                probability:candidate.probability as f32,distribution:distribution[query*3..(query+1)*3].to_vec(),
                evidence:if evidence_start[query]>=0&&evidence_end[query]>=evidence_start[query]&&(evidence_end[query] as usize)<offsets.len(){
                    vec![ByteSpan::new(offsets[evidence_start[query] as usize].0,offsets[evidence_end[query] as usize].1).unwrap()]
                }else{Vec::new()},byte_offsets:candidate.byte_offsets}),
        }
    }).collect();
    let inventory=terminal::inventory(&source_text,decisions,&labels,&[0,1,2],0);
    assert!(!inventory.facts.is_empty(),"the trained tiny head must reach a positive terminal extraction");
    let groups:Vec<_>=(0..inventory.mentions.len()).collect();
    let representatives=terminal::representatives(&inventory,&groups,&[]);
    let emitted:Vec<_>=representatives.iter().enumerate().map(|(index,&representative)|index==representative).collect();
    let (output,reports)=terminal::output("trained-fixture",&source_text,&labels,&inventory,&groups,&representatives,&emitted,&vec![false;inventory.facts.len()],None).unwrap();
    let expected: BTreeSet<_>=output.relations.iter().flat_map(|relation|[relation.subject_span,relation.object_span]).collect();
    let actual: BTreeSet<_>=output.entities.iter().flat_map(|entity|entity.mentions.iter().flatten().copied()).collect();
    assert_eq!(actual,expected,"the emitted entity inventory is derived only from surviving final endpoints");
    assert_eq!(reports.iter().filter(|report|report.emitted).count(),output.relations.len());
    assert!(output.source_text_unchanged);verify_grounding(&output,&source_text).unwrap();
    assert_eq!(sha256(&raw),snapshot);assert!(source_text.matches(&raw));
}

#[test]
fn terminal_duplicate_features_share_exact_order_and_detached_relation_contract_cpu(){
    let device=Device::ndarray().autodiff();
    let source=Tensor::<3>::from_data(TensorData::new(vec![1.0f32,2.0,3.0,4.0,5.0,6.0],[1,3,2]),&device).require_grad();
    let hidden=Tensor::<3>::from_data(TensorData::new(vec![7.0f32,8.0],[1,1,2]),&device).require_grad();
    let relation=Tensor::<2>::from_floats([[0.2,0.3,0.5]],&device).require_grad();
    let base=terminal_duplicate_base(source.clone(),hidden.clone(),&[(0,0,[0,1,1,2])],relation.clone());
    assert_eq!(base.clone().inner().to_data().try_to_vec::<f32>().unwrap(),vec![7.0,8.0,2.0,3.0,4.0,5.0,0.2,0.3,0.5]);
    let gradients=base.sum().backward();
    assert!(relation.grad(&gradients).is_none(),"duplicate supervision must not train the circuit relation marginal");
    assert!(source.grad(&gradients).unwrap().to_data().try_to_vec::<f32>().unwrap().iter().any(|&value|value!=0.0));
    assert!(hidden.grad(&gradients).unwrap().to_data().try_to_vec::<f32>().unwrap().iter().all(|&value|value==1.0));
}


#[test]
fn circuit_marginal_roundoff_is_counted_without_renormalizing_or_hiding_errors_cpu(){
    let tolerance=dre_relations::triplet::PROBABILITY_ROUNDOFF_TOLERANCE as f32;
    let exact=vec![0.0,0.15,1.0];
    let (readout,count)=bounded_probability_readout(exact.clone()).unwrap();
    assert_eq!(readout,exact);assert_eq!(count,0);
    let (readout,count)=bounded_probability_readout(vec![1.0+tolerance*0.5,-tolerance*0.5,0.7]).unwrap();
    assert_eq!(readout,vec![1.0,0.0,0.7]);assert_eq!(count,2);
    let not_rescaled=vec![0.4,0.6+tolerance*0.5];
    let (readout,count)=bounded_probability_readout(not_rescaled.clone()).unwrap();
    assert_eq!(readout,not_rescaled,"bounded entries retain the exact weighted circuit marginal, without renormalization");
    assert_eq!(count,0);
    for invalid in [1.0+2.0*tolerance,-2.0*tolerance,f32::NAN,f32::INFINITY] {
        assert!(bounded_probability_readout(vec![invalid]).is_err(),
            "nonfinite or beyond-tolerance probabilities must remain explicit failures");
    }
}
