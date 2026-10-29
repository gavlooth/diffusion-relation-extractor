use super::*;
use terminal::{FinalDraw,FinalFact};
fn labels()->Vec<String>{vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()]}
fn fact(query:usize,subject:(usize,usize),object:(usize,usize),relation:usize,p:f32)->FinalDraw{
    FinalDraw::Fact(FinalFact{query,subject,object,relation,probability:p,distribution:vec![0.1,0.6,0.3],
        evidence:Vec::new(),byte_offsets:[0;4]})
}
fn project(source:&SourceText,draws:Vec<FinalDraw>,groups:Vec<usize>,links:&[(usize,usize,f32)])
    ->(ExtractionOutput,Vec<SlotReport>,terminal::Inventory){
    let labels=labels();let inventory=terminal::inventory(source,draws,&labels,&[0,1,2],0);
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
fn terminal_exact_dedup_is_deterministic_and_preserves_multiple_labels_cpu(){
    let source=SourceText::new("Alice Bob");let labels=labels();
    let inventory=terminal::inventory(&source,vec![fact(9,(0,5),(6,9),1,0.9),fact(2,(0,5),(6,9),1,0.1),fact(3,(0,5),(6,9),2,0.5)],&labels,&[0,1,2],0);
    assert_eq!(inventory.facts.len(),2);assert_eq!(inventory.facts[0].query,2);
    assert_eq!(inventory.diagnostics.duplicate_removed,1);
    let reversed=terminal::inventory(&source,vec![fact(3,(0,5),(6,9),2,0.5),fact(2,(0,5),(6,9),1,0.1),fact(9,(0,5),(6,9),1,0.9)],&labels,&[0,1,2],0);
    assert_eq!(inventory.facts.iter().map(|f|f.query).collect::<Vec<_>>(),reversed.facts.iter().map(|f|f.query).collect::<Vec<_>>());
}
#[test]
fn terminal_learned_duplicate_representative_keeps_its_own_bytes_and_label_cpu(){
    let source=SourceText::new("Acme Bob ACME");
    let draws=vec![fact(4,(0,4),(5,8),1,0.3),fact(8,(9,13),(5,8),1,0.8),fact(5,(0,4),(5,8),2,0.9)];
    // Inventory key order: (Acme,R,Bob), (Acme,S,Bob), (ACME,R,Bob).
    let (output,reports,_)=project(&source,draws,vec![0,1,0],&[(0,2,0.99),(0,1,0.99)]);
    assert_eq!(output.relations.len(),2,"different selected relations cannot be merged");
    assert!(output.relations.iter().any(|r|r.subject_span==ByteSpan::new(9,13).unwrap()&&r.predicate_id=="redfm:R"));
    assert_eq!(reports[0].duplicate_representative,Some(8));assert!(!reports[0].emitted);
    assert!(reports[2].emitted);
}
#[test]
fn terminal_empty_invalid_incoherent_foreign_schema_draws_are_not_fabricated_cpu(){
    let source=SourceText::new("李🙂 Bob");let labels=labels();
    let inventory=terminal::inventory(&source,vec![FinalDraw::Empty,FinalDraw::Invalid,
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
    let (_,_,empty)=project(&source,vec![FinalDraw::Empty],Vec::new(),&[]);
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
    let draws=(0..40).map(|i|fact(i,(2*i,2*i+1),(2*i+1,2*i+2),1,0.5)).collect();
    let (output,_,inventory)=project(&source,draws,(0..80).collect(),&[]);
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
            head.advance(&frame,&context,&mut episode,71,round).unwrap();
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
    head.advance(&frame,&context,&mut empty,71,0).unwrap();
    assert!(empty.chosen.iter().all(|candidate|candidate.is_some_and(|candidate|candidate.value==TripletValue::Empty)),
        "an empty supplied inventory must leave exactly the EMPTY union event");
}
