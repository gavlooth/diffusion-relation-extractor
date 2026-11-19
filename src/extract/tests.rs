use super::*;
use terminal::{FinalDecision,FinalFact};
use dre_relations::field_state::{FieldReference,FieldState};
fn labels()->Vec<String>{vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()]}
fn fact(query:usize,subject:(usize,usize),object:(usize,usize),relation:usize,p:f32)->FinalDecision{
    FinalDecision::Fact(FinalFact{query,subject,object,relation,probability:Some(p),score:p,tokens:[0;4],distribution:vec![0.1,0.6,0.3].into(),
        evidence:Vec::new(),byte_offsets:[0;4]})
}
fn project(source:&SourceText,decisions:Vec<FinalDecision>,groups:Vec<usize>,links:&[(usize,usize,f32)])
    ->(ExtractionOutput,Vec<SlotReport>,terminal::Inventory){
    let labels=labels();let mut inventory=terminal::inventory(source,decisions,&labels,&[0,1,2],0);
    assert_eq!(groups.len(),inventory.mentions.len());
    let mut duplicates=Vec::new();
    for a in 0..inventory.facts.len(){for b in a+1..inventory.facts.len(){
        let x=&inventory.facts[a];let y=&inventory.facts[b];
        let same=x.relation==y.relation&&(0..2).all(|role|groups[inventory.endpoints[a][role]]==groups[inventory.endpoints[b][role]]);
        if same&&((x.subject,x.object)==(y.subject,y.object)||links.iter().any(|&(i,j,p)|p>=0.5&&((a==i&&b==j)||(a==j&&b==i)))){duplicates.push((a,b));}
    }}
    let q=inventory.facts.iter().map(|fact|fact.query+1).max().unwrap_or(0);
    let keys=inventory.endpoints.iter().map(|ends|ends.iter().map(|&i|groups[i]).collect()).collect::<Vec<_>>();
    let selection=selection::select(&inventory,&vec![0.0;q],&vec![true;inventory.facts.len()],&keys,&duplicates,
        dre_relations::factor_constraints::SolverLimits::default(),|_|Ok(true)).unwrap();
    let emitted=(0..inventory.facts.len()).map(|i|selection.chosen.contains(&Some(i))).collect::<Vec<_>>();
    let reps=(0..inventory.facts.len()).map(|i|if emitted[i]{i}else{duplicates.iter().find_map(|&(a,b)|
        if a==i&&emitted[b]{Some(b)}else if b==i&&emitted[a]{Some(a)}else{None}).unwrap_or(i)}).collect::<Vec<_>>();
    inventory.diagnostics.duplicate_removed=selection.duplicate_removed;
    let (output,reports)=terminal::output("fixture",source,&labels,&inventory,&groups,&reps,&emitted,&selection.repaired,None).unwrap();
    (output,reports,inventory)
}

#[test]
fn production_tokenizer_covers_are_monotone_and_can_overlap_cpu() {
    let tokenizer=SentencePieceTokenizer::from_model_bytes(include_bytes!("../../models/tokenizer/tokenizer.model")).unwrap();
    let mut identical=false;
    for text in ["ab","e\u{301}","\u{fb2a}","\u{344}","\u{f73}","a\u{301}\u{323}"] {
        let tokenized=TokenizedSource::new(&tokenizer,SourceText::new(text)).unwrap();
        let covers=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        assert!(covers.windows(2).all(|pair|pair[0].0<=pair[1].0&&pair[0].1<=pair[1].1),
            "production source preparation preserves monotone starts and ends: {text:?}: {covers:?}");
        if covers.windows(2).any(|pair|pair[0]==pair[1]&&pair[0].0<pair[0].1) {
            identical=true;
            eprintln!("production tokenizer identical content covers: {text:?}: {covers:?}");
        }
    }
    assert!(identical,"normalization can map multiple production pieces onto the same nonempty raw cover");
}

#[test]
fn public_supplied_span_inventory_keeps_overlapping_cover_aliases_cpu() {
    use dre_relations::{plan::SlotPlan,pointer::SourcePointerDocument};
    let device=Device::ndarray();
    let plan=SlotPlan::queries(&dre_core::DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
        &[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
        Tensor::zeros([2],&device)).unwrap();
    let entities=vec![EntityMentions{id:"e0".into(),mentions:vec![
        SpanInput{start_byte:0,end_byte:2},SpanInput{start_byte:0,end_byte:2}]}];
    assert_eq!(supplied_span_coordinates(&context,&entities).unwrap(),
        vec![vec![vec![[0,0,0,2],[0,1,0,2],[1,0,0,2],[1,1,0,2]]]],
        "the public provided-entity path retains and deduplicates every legal alias");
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
fn terminal_duplicate_facts_keep_maximum_slot_odds_and_its_probability_cpu(){
    use dre_relations::factor_constraints::SolverLimits;
    let source=SourceText::new("A B C");let labels=labels();
    let decisions=vec![fact(0,(0,1),(2,3),1,0.6),fact(1,(0,1),(2,3),1,0.2)];
    let mut inventory=terminal::inventory(&source,decisions,&labels,&[0,1,2],0);
    inventory.facts[0].score=0.6f32.ln();inventory.facts[1].score=0.2f32.ln();
    let empty=[0.3f32.ln(),0.05f32.ln()];
    let choose=|inventory:&Inventory|selection::select(inventory,&empty,&vec![true;inventory.facts.len()],
        &vec![vec![0,1];inventory.facts.len()],&[],SolverLimits::default(),|_|Ok(true)).unwrap();
    let selection=choose(&inventory);
    assert_eq!(selection.chosen,vec![None,Some(1)],"odds 4 beat odds 2 despite a lower event probability");
    assert_eq!(selection.duplicate_removed,1);
    let chosen=inventory.facts[selection.chosen[1].unwrap()].clone();
    let selected=terminal::inventory(&source,vec![FinalDecision::Fact(chosen)],&labels,&[0,1,2],0);
    let (output,reports)=terminal::output("winning-slot",&source,&labels,&selected,&[0,1],&[0],&[true],&[false],None).unwrap();
    assert_eq!(output.relations[0].raw_score,Some(0.2));
    assert_eq!(reports[0].candidate_score,0.2f32.ln());
    inventory.facts.extend(std::iter::repeat_n(inventory.facts[0].clone(),8));
    assert_eq!(choose(&inventory).chosen,selection.chosen,"repetition cannot add probability or change the winning slot");
    for fact in &mut inventory.facts{fact.score=0.01f32.ln();}
    assert_eq!(choose(&inventory).chosen,vec![None,None],"repeated losing events cannot outvote EMPTY");
    assert_eq!(choose(&inventory).duplicate_removed,0,"losing to EMPTY is not duplicate removal");
}

#[test]
fn circuit_positive_mass_does_not_substitute_for_the_best_exact_tuple_cpu(){
    let source=SourceText::new("A B C");let labels=labels();
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.2),
        fact(0,(0,1),(4,5),1,0.2)],&labels,&[0,1,2],0);
    for fact in &mut inventory.facts{fact.score=0.2f32.ln();}
    let mut statistics=StepStatistics::default();
    record_circuit_statistics(&mut statistics,&inventory,&[0.4f32.ln(),0.8f32.ln()]);
    assert_eq!(statistics.measured_circuit_slots,2);
    assert!((statistics.positive_mass_sum-0.8).abs()<1e-6);
    assert!((statistics.best_retained_tuple_probability_sum-0.2).abs()<1e-6,
        "count the greatest exact tuple once per slot; unpooled slots have no retained tuple");
    let mut total=RefinementDiagnostics::default();
    total.add(&RefinementDiagnostics{steps:vec![statistics.clone()],..Default::default()});
    total.add(&RefinementDiagnostics{steps:vec![statistics],..Default::default()});
    assert_eq!(total.steps[0].measured_circuit_slots,4);
    assert!((total.steps[0].positive_mass_sum-1.6).abs()<1e-6);
}

#[test]
#[ignore="Exact circuit output comparison; requires DRE_TEST_GPU=1"]
fn current_circuit_reorders_retained_facts_and_empty_without_a_scorer_gpu(){
    use dre_relations::joint_circuit::RelationDomains;
    use dre_relations::triplet::RawSpan;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(791);
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(1).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[1],1),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();let slots=plan.tensors(&device);
    let features=Tensor::<3>::zeros([1,1,4],&device);let offsets=[(0,1)];
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"A",token_offsets:&offsets}],
        head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let domains=RelationDomains::all(&plan,3,0,&device);
    let state=FieldState::hidden(&plan,&domains,&reference,3,0).unwrap();
    let relations=Tensor::<2>::zeros([3,4],&device);
    let supplied=vec![vec![vec![[0,0,0,1]]]];
    let frame=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&supplied)).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,0,&device);
    let mut allocated=1;
    for step in 0..TRIPLET_STEPS {
        let feedback=head.propose(&frame,&context,&mut pool,&[vec![917]],&[0],31,step,step+1==TRIPLET_STEPS).unwrap();
        let draws=dre_relations::triplet_head::output_draws(step);allocated+=draws;
        assert_eq!(pool.capacity(),allocated+usize::from(step+1==TRIPLET_STEPS));
        assert_eq!(feedback.total_draws,draws);
        assert_eq!(feedback.modal_attempts,usize::from(step+1==TRIPLET_STEPS));
        assert_eq!(feedback.rejection_counts.sum().to_data(),feedback.invalid_draws.to_data(),
            "each failed random draw has exactly one reason");
    }
    assert_eq!(pool.capacity(),162);
    let fact=|relation|TripletCandidate{value:TripletValue::Fact{
        subject:RawSpan{start:0,end:1},relation,object:RawSpan{start:0,end:1}},
        tokens:[0;4],byte_offsets:[0,1,0,1],probability:None};
    let records=vec![(0,TripletCandidate{value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:None}),
        (0,fact(1)),(0,fact(2))];
    let read=|weights:[f32;3]|{
        let mut current=frame.clone();
        let mut factors=std::array::from_fn(|_|None);
        factors[0]=Some(Tensor::from_data(TensorData::new(weights.to_vec(),[1,1,3]),&device));
        current.replace_circuit(frame.circuit.weighted(&factors,0));
        let logp=current.candidate_log_probs(&records).to_data().try_to_vec_as::<f32>().unwrap();
        let mut probabilities=records.clone();current.candidate_probabilities(&mut probabilities).unwrap();
        for ((_,candidate),&value) in probabilities.iter().zip(&logp){
            assert!((candidate.probability.unwrap()-f64::from(value).exp()).abs()<2e-5);
        }
        let sum=probabilities.iter().map(|(_,candidate)|candidate.probability.unwrap()).sum::<f64>();
        assert!((sum-1.0).abs()<2e-5,"supplied single-span facts plus EMPTY exhaust the exact circuit");
        let scores=current.score_candidate_pool(&pool);
        let retained=pool.materialize_scored(&scores).unwrap();
        let exact=current.candidate_log_probs(&retained.iter().map(|&(owner,candidate,_)|(owner,candidate)).collect::<Vec<_>>())
            .to_data().try_to_vec_as::<f32>().unwrap();
        for ((_,_,score),expected) in retained.iter().zip(exact){assert!((*score-expected).abs()<2e-5);}
        logp
    };
    let first=read([0.0,16.0,-16.0]);let last=read([0.0,-16.0,16.0]);
    assert!(first[1]>first[2]&&last[2]>last[1],"the same proposals must follow current, never stale, circuit ordering");
    let empty=read([32.0,-16.0,-16.0]);
    assert!(empty[0]>empty[1]&&empty[0]>empty[2],"the exact EMPTY event defeats positive facts");
}
#[test]
fn terminal_learned_duplicate_representative_keeps_its_own_bytes_and_label_cpu(){
    let source=SourceText::new("Acme Bob ACME");
    let decisions=vec![fact(4,(0,4),(5,8),1,0.3),fact(8,(9,13),(5,8),1,0.8),fact(5,(0,4),(5,8),2,0.9)];
    let (output,_,_)=project(&source,decisions,vec![0,1,0],&[(0,2,0.99),(0,1,0.99)]);
    let actual=output.relations.iter().map(|relation|(relation.subject_span,relation.object_span,relation.predicate_id.as_str())).collect::<BTreeSet<_>>();
    let expected=BTreeSet::from([
        (ByteSpan::new(9,13).unwrap(),ByteSpan::new(5,8).unwrap(),"redfm:R"),
        (ByteSpan::new(0,4).unwrap(),ByteSpan::new(5,8).unwrap(),"redfm:S"),
    ]);
    assert_eq!(actual,expected,"the stronger duplicate keeps its own bytes, while a different relation remains independent");
}
#[test]
fn terminal_empty_incoherent_utf8_and_foreign_schema_decisions_are_not_fabricated_cpu(){
    let source=SourceText::new("李🙂 Bob");let labels=labels();
    let inventory=terminal::inventory(&source,vec![FinalDecision::Empty,
        fact(2,(1,3),(8,11),1,0.5), // starts inside a UTF-8 codepoint
        fact(3,(3,3),(8,11),1,0.5), // empty
        fact(4,(7,3),(8,11),1,0.5), // backwards
        fact(5,(0,3),(8,12),1,0.5), // beyond source
        fact(6,(0,3),(8,11),2,0.5), // foreign requested schema
        fact(7,(0,3),(8,11),0,0.5)],&labels,&[0,1],0);
    assert!(inventory.facts.is_empty());assert!(inventory.mentions.is_empty());
    assert_eq!(inventory.diagnostics.retained_no_relation,1);
    assert_eq!(inventory.diagnostics.boundary_no_answer,6);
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
        OntologyConfig::new(labels(),"NO_RELATION".into(),vec![crate::ontology::empty_definition(),
            crate::ontology::RelationDefinition::new("redfm:R".into(),"R".into(),"The subject has relation R to the object.".into()),
            crate::ontology::RelationDefinition::new("redfm:S".into(),"S".into(),"The subject has relation S to the object.".into())]));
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
    let extraction=Extraction{output,step_checks:Vec::new(),slots,input_ids:Vec::new(),
        integration_probe:None,
        diffusion_times:Vec::new(),
        mode:ExtractionMode::ProposedEntities,average_refinement_steps:TRIPLET_STEPS as f64,slot_steps:vec![TRIPLET_STEPS],output_diagnostics:inventory.diagnostics,
        diagnostics:None,refinement:Default::default(),step_readouts:Vec::new()};
    assert_eq!(crate::eval::modes::extraction_counts(&example,&extraction,&config),[1,0,0]);
    verify_grounding(&extraction.output,&source).unwrap();
}

#[test]
#[ignore="Controlled CUDA supplied-span comparison; requires DRE_TEST_GPU=1"]
fn supplied_inventories_change_final_triplets_with_identical_neural_scores_and_seed_gpu(){
    use burn::module::Param;
    use dre_relations::joint_circuit::RelationDomains;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(31);
    let mut head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(&device);
    let zero=|linear:&mut burn::nn::Linear|{
        linear.weight=Param::from_tensor(Tensor::zeros(linear.weight.val().dims(),&device));
        if let Some(bias)=&linear.bias {linear.bias=Some(Param::from_tensor(Tensor::zeros(bias.val().dims(),&device)));}
    };
    zero(&mut head.relation_head);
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
    let relations=Tensor::<2>::from_floats([[0.1,-0.2,0.3,0.1],[0.4,0.2,-0.1,0.2],[-0.2,0.1,0.3,-0.4]],&device);
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,&device).unwrap();
    let a=vec![EntityMentions{id:"first".into(),mentions:vec![SpanInput{start_byte:0,end_byte:1}]}];
    let c=vec![EntityMentions{id:"last".into(),mentions:vec![SpanInput{start_byte:4,end_byte:5}]}];
    let run=|inventory:&[EntityMentions]|{
        let supplied=supplied_span_coordinates(&context,inventory).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let mut state=FieldState::hidden(&plan,&domains,&reference,3,0).unwrap();
        let mut pool=GpuCandidatePool::new(&plan,0,&device);
        let mut scores=Vec::new();
        for step in 0..TRIPLET_STEPS {
            let frame=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&supplied)).unwrap();
            scores.push((frame.relation_logits.clone().to_data(),frame.token_logits.clone().map(|tensor|tensor.to_data())));
            head.propose(&frame,&context,&mut pool,&[vec![419]],&[0,1],71,step,step+1==TRIPLET_STEPS).unwrap();
            if step+1<TRIPLET_STEPS{
                let clean=frame.sample_clean_counted(&reference,&[vec![(0,2)]],&[vec![419]],&[0,1],71,step).unwrap();
                state.bridge(&clean,&reference,&[TRIPLET_STEPS-step-1;2],&[vec![419]],71,step+1024).unwrap();
            }
        }
        let records=pool.materialize().unwrap();
        for &(_,candidate) in &records {
            let TripletValue::Fact{subject,object,relation}=candidate.value else{continue;};
            assert_eq!(relation,1);
            for span in [subject,object] {assert!(inventory.iter().flat_map(|entity|&entity.mentions)
                .any(|mention|span.start==mention.start_byte&&span.end==mention.end_byte));}
        }
        (records,scores)
    };
    let (chosen_a,scores_a)=run(&a);let (chosen_c,scores_c)=run(&c);
    assert_eq!(scores_a[0],scores_c[0],"all-hidden neural inputs are identical before supplied evidence; later soft states remain revisable");
    assert_ne!(chosen_a.iter().map(|(_,candidate)|candidate.value).collect::<Vec<_>>(),
        chosen_c.iter().map(|(_,candidate)|candidate.value).collect::<Vec<_>>());
    let supplied=supplied_span_coordinates(&context,&[]).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=FieldState::hidden(&plan,&domains,&reference,3,0).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,0,&device);
    let frame=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&supplied)).unwrap();
    let feedback=head.propose(&frame,&context,&mut pool,&[vec![419]],&[0,1],71,TRIPLET_STEPS-1,true).unwrap();
    assert_eq!(feedback.total_draws,2*dre_relations::triplet_head::output_draws(TRIPLET_STEPS-1),"the final step still gathers its scheduled fresh proposals");
    assert!(pool.materialize().unwrap().iter().all(|(_,candidate)|candidate.value==TripletValue::Empty),
        "an empty supplied inventory must leave exactly the EMPTY union event");
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA grounded extraction comparison; requires DRE_TEST_GPU=1"]
fn tiny_raw_document_training_step_then_shared_state_grounded_extraction_gpu(){
    use burn::module::Param;
    use burn::optim::GradientsParams;
    use dre_relations::joint_circuit::{JointGoldEvents,RelationDomains};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(113);
    let mut head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(&device);
    // Gold is used only in the real raw-document event loss, never feedback.
    head.relation_head.weight=Param::from_tensor(Tensor::from_floats(
        [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]],&device));
    let relations=Tensor::<2>::from_floats([[0.1,-0.2,0.3,0.1],[0.4,0.2,-0.1,0.2],[-0.2,0.1,0.3,-0.4]],&device);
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
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=FieldState::hidden(&plan,&domains,&reference,3,0).unwrap();
    // Query 1 is unknown and integrated out of this document event. Gold is
    // used only in the loss, never as a recurrent input or supplied inventory.
    let gold=JointGoldEvents::from_host(vec![0],vec![2,0,0,1,1],vec![0],vec![true;5],1,&device);
    let bytes=vec![vec![[0,3,0,4]]];
    let frame=head.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,None).unwrap();
    let (log_probability,circuit_flows)=frame.document_raw_event_log_probability_and_flows(&gold,&bytes,
        Some(&Tensor::zeros([1,1],&device)),None).unwrap();
    let loss=log_probability.neg().sum();
    let measured=loss.clone().inner().to_data().try_to_vec::<f32>().unwrap()[0];
    assert!(measured.is_finite()&&measured>0.0);
    let before=head.relation_head.weight.val().inner().to_data();
    let gradients=GradientsParams::from_grads(loss.backward(),&head);
    let weight_gradient=gradients.get::<2>(head.relation_head.weight.id).unwrap();
    assert!(weight_gradient.to_data().try_to_vec::<f32>().unwrap().iter().all(|value|value.is_finite()));
    assert!(weight_gradient.to_data().try_to_vec::<f32>().unwrap().iter().any(|value|value.abs()>1e-6));
    let optimizer_config=crate::config::OptimizerConfig::new();
    let circuit_update=crate::train::production_circuit_optimizer::prepare_circuit_update(&head.joint_circuit,
        Some(&circuit_flows),crate::config::CIRCUIT_DUAL_FLOW_ALPHA).unwrap();
    let (gradients,norm)=crate::train::production_gradient::clip_neural_gradients(&head,&head.joint_circuit,
        gradients,optimizer_config.gradient_clip_norm);
    assert!(norm.is_finite()&&norm>0.0);
    let mut optimizer=crate::train::production_checkpoint::production_optimizer(&optimizer_config);
    head=optimizer.step(1e-3,head,gradients);
    circuit_update.apply_to_circuit(&mut head.joint_circuit);
    assert_ne!(head.relation_head.weight.val().inner().to_data(),before,
        "a real raw-document backward and dualflow/neural AdamW step must change a current head parameter");
    drop(frame);drop(cache);drop(context);

    let inference=head.valid();let plain=dre_core::gpu_device();let features=features.inner();
    let relations=relations.inner();
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&plain);
    let slots=plan.tensors(&plain);
    let context=SourcePointerContext::new(&plan,features.clone(),&documents,inference.pointer_head.none.val()).unwrap();
    let cache=inference.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::all(&plan,3,0,&plain);
    let entities=vec![EntityMentions{id:"subject".into(),mentions:vec![SpanInput{start_byte:0,end_byte:3}]},
        EntityMentions{id:"object".into(),mentions:vec![SpanInput{start_byte:4,end_byte:8}]}];
    let supplied=supplied_span_coordinates(&context,&entities).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    let mut state=FieldState::hidden(&plan,&domains,&reference,3,0).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,0,&plain);
    let mut terminal=None;
    for step in 0..TRIPLET_STEPS {
        let frame=inference.step(&plan,&slots,&cache,&context,&relations,&domains,&state,&reference,Some(&supplied)).unwrap();
        let feedback=inference.propose(&frame,&context,&mut pool,&[vec![1019]],&[0,1],29,step,step+1==TRIPLET_STEPS).unwrap();
        assert_eq!(feedback.total_draws,2*dre_relations::triplet_head::output_draws(step));
        assert_eq!(sha256(&raw),snapshot);assert!(source_text.matches(&raw));
        if step+1==TRIPLET_STEPS {
            let scores=frame.score_candidate_pool(&pool);
            terminal=Some((frame,scores));
        }else{
            let clean=frame.sample_clean_counted(&reference,&[vec![(0,2)]],&[vec![1019]],&[0,1],29,step).unwrap();
            state.bridge(&clean,&reference,&[TRIPLET_STEPS-step-1;2],&[vec![1019]],29,step+1024).unwrap();
        }
    }
    let (frame,scores)=terminal.unwrap();
    let records=pool.materialize_scored(&scores).unwrap();
    let exact=frame.candidate_log_probs(&records.iter().map(|&(query,candidate,_)|(query,candidate)).collect::<Vec<_>>())
        .to_data().try_to_vec_as::<f32>().unwrap();
    for ((_,_,score),logp) in records.iter().zip(exact){assert!((*score-logp).abs()<2e-5,"pool scores are current circuit logP, including EMPTY");}
    let mut chosen=vec![None;2];let mut energies=vec![f32::NEG_INFINITY;2];
    for &(query,candidate,score) in &records {
        if candidate.value==TripletValue::Empty {energies[query]=score;continue;}
        if score>energies[query] {energies[query]=score;chosen[query]=Some(candidate);}
    }
    let mut selected=chosen.iter().enumerate().filter_map(|(query,candidate)|candidate.map(|candidate|(query,candidate))).collect::<Vec<_>>();
    frame.candidate_probabilities(&mut selected).unwrap();
    for (query,candidate) in selected {chosen[query]=Some(candidate);}
    let (relation,_)=frame.circuit.prepared(&frame.supplied).conditional_log_marginals(false);
    let (distribution,_)=bounded_probability_readout(relation.exp().to_data().try_to_vec::<f32>().unwrap()).unwrap();
    let (start,end)=inference.evidence_for_candidates(&cache,&context,&frame,&chosen,0);
    let evidence_start=start.argmax(2).to_data().try_to_vec_as::<i32>().unwrap();
    let evidence_end=end.argmax(2).to_data().try_to_vec_as::<i32>().unwrap();
    let labels=labels();
    let decisions=chosen.iter().enumerate().map(|(query,candidate)|{
        let Some(candidate)=candidate else{return FinalDecision::Empty;};
        match candidate.value {
            TripletValue::Empty=>FinalDecision::Empty,
            TripletValue::Fact{subject,relation,object}=>FinalDecision::Fact(FinalFact{
                query,subject:(subject.start,subject.end),object:(object.start,object.end),relation,
                probability:candidate.probability.map(|probability|probability as f32),score:energies[query],tokens:candidate.tokens,distribution:std::sync::Arc::from(&distribution[query*3..(query+1)*3]),
                evidence:if evidence_start[query]>=0&&evidence_end[query]>=evidence_start[query]&&(evidence_end[query] as usize)<offsets.len(){
                    vec![ByteSpan::new(offsets[evidence_start[query] as usize].0,offsets[evidence_end[query] as usize].1).unwrap()]
                }else{Vec::new()},byte_offsets:candidate.byte_offsets}),
        }
    }).collect();
    let inventory=terminal::inventory(&source_text,decisions,&labels,&[0,1,2],0);
    assert!(inventory.facts.len()<=2,"EMPTY remains an ordinary legal final choice");
    let groups:Vec<_>=(0..inventory.mentions.len()).collect();
    let emitted=vec![true;inventory.facts.len()];
    let representatives=(0..inventory.facts.len()).collect::<Vec<_>>();
    let (output,reports)=terminal::output("trained-fixture",&source_text,&labels,&inventory,&groups,&representatives,&emitted,&vec![false;inventory.facts.len()],None).unwrap();
    let expected: BTreeSet<_>=output.relations.iter().flat_map(|relation|[relation.subject_span,relation.object_span]).collect();
    let actual: BTreeSet<_>=output.entities.iter().flat_map(|entity|entity.mentions.iter().flatten().copied()).collect();
    assert_eq!(actual,expected,"the emitted entity inventory is derived only from surviving final endpoints");
    assert_eq!(reports.iter().filter(|report|report.emitted).count(),output.relations.len());
    assert!(output.source_text_unchanged);verify_grounding(&output,&source_text).unwrap();
    assert_eq!(sha256(&raw),snapshot);assert!(source_text.matches(&raw));
    // Reusing global pair values must not reuse global transitive components:
    // a discarded alternative mention cannot bridge two selected endpoints.
    let spans=[(0,3),(4,8),(9,10)];
    let mut cache=EntityLinkCache::default();
    for (a,b,p) in [(0,1,0.9),(1,2,0.8),(0,2,0.1)] {
        cache.probabilities.insert((spans[a],spans[b]),p);
        if p>=0.5{cache.positive.entry(spans[a]).or_default().push(spans[b]);
            cache.positive.entry(spans[b]).or_default().push(spans[a]);}
    }
    let (full,_)=Extractor::link_final(&spans,None,&cache,true).unwrap();
    assert_eq!(full,vec![0,0,0]);
    let (subset,links)=Extractor::link_final(&[spans[0],spans[2]],None,&cache,true).unwrap();
    assert_eq!(subset,vec![0,1],"selection uses its induced learned graph");
    assert_eq!(links,vec![(0,1,0.1)]);
}

#[test]
fn terminal_duplicate_features_share_exact_order_and_detached_relation_contract_cpu(){
    let device=Device::ndarray().autodiff();
    let source=Tensor::<3>::from_data(TensorData::new(vec![1.0f32,2.0,3.0,4.0,5.0,6.0],[1,3,2]),&device).require_grad();
    let hidden=Tensor::<3>::from_data(TensorData::new(vec![7.0f32,8.0],[1,1,2]),&device).require_grad();
    let relation=Tensor::<2>::from_floats([[0.2,0.3,0.5]],&device).require_grad();
    let definitions=Tensor::<2>::from_floats([[1.0,0.0],[0.0,1.0],[2.0,3.0]],&device).require_grad();
    let rows=extraction_duplicate_rows(&SourceText::new("abc"),&[(0,1),(1,2),(2,3)],
        std::iter::once((0,[(0,2),(1,3)]))).unwrap();
    let base=terminal_duplicate_base(source.clone(),hidden.clone(),&rows,relation.clone(),definitions.clone());
    let values=base.clone().inner().to_data().try_to_vec::<f32>().unwrap();
    for (actual,expected) in values.iter().zip([7.0,8.0,2.0,3.0,4.0,5.0,1.2,1.8]){assert!((actual-expected).abs()<1e-6);}
    let gradients=base.sum().backward();
    assert!(relation.grad(&gradients).is_none(),"duplicate supervision must not train the circuit relation marginal");
    assert!(definitions.grad(&gradients).unwrap().to_data().try_to_vec::<f32>().unwrap().iter().any(|&value|value!=0.0));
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

#[test]
fn selected_step_event_probabilities_use_the_existing_roundoff_guard_cpu(){
    let source=SourceText::new("A B");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.5)],&labels(),&[0,1,2],0);
    let selected=selection::Selection{chosen:vec![Some(0)],repaired:vec![false],components:Vec::new(),duplicate_removed:0};
    let tolerance=dre_relations::triplet::PROBABILITY_ROUNDOFF_TOLERANCE;
    inventory.facts[0].score=(1.0+tolerance*0.5).ln() as f32;
    let (candidates,clamps)=selected_candidates(&inventory,&selected).unwrap();
    assert_eq!(candidates[0].unwrap().probability,Some(1.0));assert_eq!(clamps,1);
    for score in [(1.0+2.0*tolerance).ln() as f32,f32::NAN]{
        inventory.facts[0].score=score;
        assert!(selected_candidates(&inventory,&selected).is_err());
    }
}

#[test]
fn candidate_projection_rescues_nonempty_runner_up_from_ontology_conflict_cpu(){
    use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance,SolverLimits,OntologyConstraints,ComponentStatus};
    let labels=vec!["NO_RELATION".into(),"webred:P375".into(),"redfm:S".into()];
    let solver=OntologyConstraints::compile_many(&crate::guidance::builtin_constraint_specs(),&labels,0).unwrap();
    let source=SourceText::new("A B C D");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.01),
        fact(1,(0,1),(4,5),1,0.99),fact(1,(6,7),(4,5),1,0.02)],&labels,&[0,1,2],0);
    inventory.facts[0].score=10.0;inventory.facts[1].score=9.0;inventory.facts[2].score=8.0;
    let entities=(0..inventory.mentions.len()).map(|i|EntityFacts{id:i.to_string(),canonical_id:None,types:Vec::new(),
        provenance:TypeProvenance::Unknown,types_complete:false}).collect::<Vec<_>>();
    let keys=inventory.endpoints.iter().map(|ends|ends.to_vec()).collect::<Vec<_>>();
    for max_component_slots in [10,1] {
        let selection=selection::select(&inventory,&[0.0,0.0],&[true;3],&keys,&[],
            SolverLimits{max_component_slots,max_assignments:100,max_total_assignments:100},|selected|{
                let slots=selected.iter().map(|&i|ConstraintSlot{subject:inventory.endpoints[i][0],object:inventory.endpoints[i][1]}).collect::<Vec<_>>();
                let labels=selected.iter().map(|&i|inventory.facts[i].relation).collect::<Vec<_>>();
                solver.validate_assignments(&slots,&entities,&[0,1,2,3],&labels).map_err(ExtractError::Output)
            }).unwrap();
        assert_eq!(selection.chosen,vec![Some(0),Some(2)],
            "a conflicting best candidate must not erase its compatible nonempty runner-up");
        assert_eq!(selection.components[0].status,if max_component_slots==10{ComponentStatus::Exact}else{ComponentStatus::FallbackSizeLimit});
        assert!(selection.repaired[1]);
    }
}

#[test]
fn trusted_unary_legality_precedes_shared_score_and_empty_competition_cpu(){
    use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance,SolverLimits,OntologyConstraints};
    let labels=labels();
    let spec=OntologyConstraints::from_json(r#"{"version":1,"namespace":"redfm","rules":[
        {"id":"domain","hard":true,"source":"fixture","exceptions":[],"kind":"type_domain_range","label":"redfm:R","domain":["person"],"range":["person"]}
    ]}"#).unwrap();
    let solver=spec.compile(&labels,0).unwrap();
    let source=SourceText::new("A B C");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.99),fact(0,(4,5),(2,3),1,0.01)],&labels,&[0,1,2],0);
    inventory.facts[0].score=100.0;inventory.facts[1].score=2.0;
    let entities=["org","person","person"].into_iter().enumerate().map(|(i,t)|EntityFacts{id:i.to_string(),
        canonical_id:None,types:vec![t.into()],provenance:TypeProvenance::Provided,types_complete:true}).collect::<Vec<_>>();
    let slots=inventory.endpoints.iter().map(|ends|ConstraintSlot{subject:ends[0],object:ends[1]}).collect::<Vec<_>>();
    let allowed=solver.allowed_positive_labels(&slots,&entities).unwrap();
    let legal=allowed.iter().enumerate().map(|(i,row)|row[inventory.facts[i].relation]).collect::<Vec<_>>();
    assert_eq!(legal,vec![false,true]);
    let choose=|empty|selection::select(&inventory,&[empty],&legal,&[vec![0],vec![0]],&[],SolverLimits::default(),|_|Ok(true)).unwrap();
    assert_eq!(choose(0.0).chosen,vec![Some(1)],"legal runner-up wins despite illegal best score");
    assert_eq!(choose(3.0).chosen,vec![None],"EMPTY uses the same shared scoring scale");
}

#[test]
fn duplicate_edges_do_not_transitively_ban_compatible_outputs_cpu(){
    use dre_relations::factor_constraints::SolverLimits;
    let source=SourceText::new("A B C D");
    let inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.8),fact(1,(0,1),(4,5),1,0.9),
        fact(2,(0,1),(6,7),1,0.8)],&labels(),&[0,1,2],0);
    let selected=selection::select(&inventory,&[0.0;3],&[true;3],&[vec![0],vec![0],vec![0]],&[(0,1),(1,2)],
        SolverLimits::default(),|_|Ok(true)).unwrap();
    assert_eq!(selected.chosen,vec![Some(0),None,Some(2)],"A-B and B-C duplicate edges do not imply A-C");
}

/// An EMPTY at e^-45 or at an exact -∞ (structurally impossible) is a score like any other; only a
/// missing EMPTY record (NaN) is rejected. Both the independent and the exact component paths.
#[test]
fn rare_and_impossible_empty_are_scores_and_missing_empty_is_rejected_cpu(){
    use dre_relations::factor_constraints::SolverLimits;
    let source=SourceText::new("A B C D");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.8),fact(1,(0,1),(4,5),1,0.9)],&labels(),&[0,1,2],0);
    inventory.facts[0].score=-60.0;inventory.facts[1].score=-40.0;
    let choose=|empty:[f32;2],feasible:bool|selection::select(&inventory,&empty,&[true;2],&[vec![0],vec![0]],&[],
        SolverLimits::default(),|selected|Ok(feasible||selected.len()<2));
    // Independent path: an e^-45 EMPTY beats a fact at e^-60 and loses to one at e^-40.
    assert_eq!(choose([-45.0,-45.0],true).unwrap().chosen,vec![None,Some(1)]);
    // An impossible EMPTY makes the slot's best fact win, however rare.
    assert_eq!(choose([f32::NEG_INFINITY,-45.0],true).unwrap().chosen,vec![Some(0),Some(1)]);
    // Exact component path (both facts together infeasible): the finite assignment wins.
    assert_eq!(choose([f32::NEG_INFINITY,-45.0],false).unwrap().chosen,vec![Some(0),None]);
    // No finite assignment at all is an error, not a silent EMPTY.
    assert!(choose([f32::NEG_INFINITY,f32::NEG_INFINITY],false).is_err());
    assert!(choose([f32::NAN,0.0],true).is_err(),"a missing EMPTY record is not a score");
}

#[test]
fn candidate_projection_realistic_query_pool_keeps_all_owner_alternatives_cpu(){
    use dre_relations::factor_constraints::{SolverLimits,ComponentStatus};
    let q=512;let alternatives=161;let source=SourceText::new(&"x".repeat(2*(q+alternatives)));
    let decisions=(0..q).flat_map(|query|(0..alternatives).map(move |choice|
        fact(query,(2*query,2*query+1),(2*(q+choice),2*(q+choice)+1),1,0.5))).collect();
    let mut inventory=terminal::inventory(&source,decisions,&labels(),&[0,1,2],0);
    for fact in &mut inventory.facts{fact.score=1.0+fact.object.0 as f32/10_000.0;}
    assert_eq!(inventory.facts.len(),q*alternatives);
    let mut max_active=0;let mut trials=0;
    let selected=selection::select(&inventory,&vec![0.0;q],&vec![true;q*alternatives],
        &vec![vec![0];q*alternatives],&[],SolverLimits{max_component_slots:10,max_assignments:1024,max_total_assignments:1024},|active|{
            trials+=1;max_active=max_active.max(active.len());Ok(true)
        }).unwrap();
    assert_eq!(max_active,q,"host feasibility sees at most one tuple per owner, never the full pool");
    assert_eq!(selected.chosen.iter().flatten().count(),q);
    assert!(selected.chosen.iter().flatten().all(|&i|inventory.facts[i].object.0==2*(q+alternatives-1)));
    assert_eq!(selected.components[0].status,ComponentStatus::Exact);
    assert_eq!(trials,1,"a feasible independent maximizer proves global optimality in one active-assignment check");
    assert_eq!(selected.components[0].assignments,1);
    trials=0;
    let conflict=selection::select(&inventory,&vec![0.0;q],&vec![true;q*alternatives],&vec![vec![0];q*alternatives],&[],
        SolverLimits{max_component_slots:10,max_assignments:1024,max_total_assignments:1024},|active|{
            trials+=1;
            let winning=active.iter().filter(|&&i|inventory.facts[i].query<2
                &&inventory.facts[i].object.0==2*(q+alternatives-1)).count();
            Ok(winning<2)
        }).unwrap();
    assert_eq!(conflict.chosen.iter().flatten().count(),q,"a conflict rescues the runner-up rather than deleting an output");
    let runner_up=&inventory.facts[conflict.chosen[1].unwrap()];
    assert_eq!(runner_up.object.0,2*(q+alternatives-2));
    assert_eq!(conflict.components[0].status,ComponentStatus::FallbackSizeLimit);
    assert!(trials<=q+4,"conflict repair uses one greedy sweep and only genuinely improving revisits, not Q*C full assignments");
}

#[test]
fn shared_candidate_choice_preserves_provided_alias_ids_and_exact_evidence_cpu(){
    use dre_relations::factor_constraints::SolverLimits;
    let source=SourceText::new("Acme Bob ACME");let labels=labels();
    let mut pool=terminal::inventory(&source,vec![fact(0,(0,4),(5,8),1,0.99),fact(1,(9,13),(5,8),1,0.01)],&labels,&[0,1,2],0);
    pool.facts[0].score=1.0;pool.facts[1].score=2.0;
    pool.facts[1].evidence=vec![ByteSpan::new(5,13).unwrap()];
    let selected=selection::select(&pool,&[0.0;2],&[true;2],&[vec![0,1],vec![0,1]],&[(0,1)],
        SolverLimits::default(),|_|Ok(true)).unwrap();
    let decisions=selected.chosen.into_iter().flatten().map(|i|FinalDecision::Fact(pool.facts[i].clone())).collect();
    let inventory=terminal::inventory(&source,decisions,&labels,&[0,1,2],0);
    let supplied=vec![EntityMentions{id:"organisation".into(),mentions:vec![
        SpanInput{start_byte:0,end_byte:4},SpanInput{start_byte:9,end_byte:13}]},
        EntityMentions{id:"person".into(),mentions:vec![SpanInput{start_byte:5,end_byte:8}]}];
    let (output,reports)=terminal::output("provided",&source,&labels,&inventory,&[1,0],&[0],&[true],&[false],Some(&supplied)).unwrap();
    assert_eq!(output.relations.len(),1);let relation=&output.relations[0];
    assert_eq!(relation.subject_entity_id,"organisation");assert_eq!(relation.object_entity_id,"person");
    assert_eq!(relation.subject_span,ByteSpan::new(9,13).unwrap(),"the selected alias is never rewritten to the first provided mention");
    assert_eq!(relation.evidence,vec![ByteSpan::new(5,13).unwrap()]);
    assert_eq!(relation.raw_score,Some(0.01),"public raw_score remains the raw circuit probability");
    assert_eq!(reports[0].candidate_score,2.0,"slot logP stays separate from the public probability readout");
    verify_grounding(&output,&source).unwrap();
}

#[test]
fn exact_conflict_assignment_ties_prefer_empty_then_raw_tuple_per_owner_cpu(){
    use dre_relations::factor_constraints::SolverLimits;
    let source=SourceText::new("A B C D E F");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.5),
        fact(1,(4,5),(6,7),1,0.5),fact(2,(8,9),(10,11),1,0.5)],&labels(),&[0,1,2],0);
    for (fact,score) in inventory.facts.iter_mut().zip([0.0,2.0,1.0]){fact.score=score;}
    let chosen=selection::select(&inventory,&[0.0;3],&[true;3],&vec![vec![0];3],&[(1,2)],
        SolverLimits::default(),|_|Ok(true)).unwrap();
    assert_eq!(chosen.chosen,vec![None,Some(1),None],
        "a complete optimal assignment must not emit an unrelated positive tied with EMPTY");
    let mut inventory=terminal::inventory(&source,vec![fact(0,(0,1),(2,3),1,0.5),
        fact(0,(4,5),(6,7),1,0.5),fact(1,(8,9),(10,11),1,0.5)],&labels(),&[0,1,2],0);
    inventory.facts.swap(0,1);
    inventory.facts[0].score=2.0;inventory.facts[1].score=2.0;inventory.facts[2].score=3.0;
    let chosen=selection::select(&inventory,&[0.0;2],&[true;3],&vec![vec![0];3],&[(0,2),(1,2)],
        SolverLimits::default(),|_|Ok(true)).unwrap();
    assert_eq!(chosen.chosen,vec![None,Some(2)]);
    inventory.facts[2].score=1.0;
    let chosen=selection::select(&inventory,&[0.0;2],&[true;3],&vec![vec![0];3],&[(0,2),(1,2)],
        SolverLimits::default(),|_|Ok(true)).unwrap();
    assert_eq!(chosen.chosen,vec![Some(1),None],"equal positive choices use raw tuple identity, not storage order");
}

#[test]
#[ignore="GPU lazy-cache requested-pair check; requires DRE_TEST_GPU=1"]
fn terminal_lazy_link_cache_scores_only_new_selected_edges_gpu(){
    use burn::module::Param;
    use dre_relations::same_entity::SameEntityLinkerConfig;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let mut linker=SameEntityLinkerConfig::new().with_source_hidden(4).init(&device);
    linker.output.weight=Param::from_tensor(Tensor::zeros(linker.output.weight.val().dims(),&device));
    linker.output.bias=Some(Param::from_tensor(Tensor::full([1],-2.0,&device)));
    let spans=(0..4096).map(|i|(2*i,2*i+1)).collect::<Vec<_>>();
    let indices=spans.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
    let mentions=spans.iter().enumerate().map(|(i,&(start,end))|LinkMention{row:0,document:0,
        token_start:i,token_end:i+1,byte_start:start,byte_end:end,text:format!("m{}",i%17)}).collect::<Vec<_>>();
    let prepared=linker.prepare_mentions(Tensor::full([1,4096,4],0.2,&device),&mentions,None);
    let mut cache=EntityLinkCache::default();
    Extractor::prepare_link_cache(&linker,&spans[..8],&indices,Some(&prepared),&mut cache).unwrap();
    assert_eq!(cache.probabilities.len(),28,"only the active 8-mention clique, not 4096 choose 2");
    Extractor::prepare_link_cache(&linker,&spans[1..9],&indices,Some(&prepared),&mut cache).unwrap();
    assert_eq!(cache.probabilities.len(),35,"one replacement discovers only 7 missing edges");
    Extractor::prepare_link_cache(&linker,&spans[1..9],&indices,Some(&prepared),&mut cache).unwrap();
    assert_eq!(cache.probabilities.len(),35,"a repeated trial performs no pair inference");
    Extractor::prepare_link_cache(&linker,&[spans[1],spans[8]],&indices,Some(&prepared),&mut cache).unwrap();
    Extractor::prepare_link_cache(&linker,&[spans[0],spans[1],spans[8]],&indices,Some(&prepared),&mut cache).unwrap();
    assert_eq!(cache.probabilities.len(),36,"reactivating a mention queries its one previously unseen edge");
    assert!(cache.positive.is_empty());
    // A discarded endpoint is not a transitive bridge, even though both learned
    // positive edge values remain cached from earlier assignments.
    cache.probabilities.insert((spans[0],spans[1]),0.9);
    cache.probabilities.insert((spans[1],spans[8]),0.9);
    cache.positive.insert(spans[0],vec![spans[1]]);
    cache.positive.insert(spans[1],vec![spans[0],spans[8]]);
    cache.positive.insert(spans[8],vec![spans[1]]);
    let (groups,links)=Extractor::link_final(&[spans[0],spans[8]],None,&cache,true).unwrap();
    assert_eq!(groups,vec![0,1],"only the selected induced graph determines identity");
    assert_eq!(links.len(),1);
    assert!(links[0].2<0.5);
}

#[test]
#[ignore="Controlled GPU lazy selection comparison; requires DRE_TEST_GPU=1"]
fn terminal_lazy_link_selection_matches_complete_pair_oracle_gpu(){
    use burn::module::Param;
    use dre_relations::same_entity::SameEntityLinkerConfig;
    use dre_relations::factor_constraints::SolverLimits;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let mut linker=SameEntityLinkerConfig::new().with_source_hidden(4).init(&device);
    linker.output.weight=Param::from_tensor(Tensor::zeros(linker.output.weight.val().dims(),&device));
    linker.output.bias=Some(Param::from_tensor(Tensor::full([1],-2.0,&device)));
    let source=SourceText::new(&"x ".repeat(36));
    let mut decisions=Vec::new();
    for query in 0..2{for choice in 0..8{
        let (s,o)=if choice==0{(0,1)}else{(2+query*16+2*(choice-1),3+query*16+2*(choice-1))};
        decisions.push(fact(query,(2*s,2*s+1),(2*o,2*o+1),1,0.5));
    }}
    let mut inventory=terminal::inventory(&source,decisions,&labels(),&[0,1,2],0);
    for fact in &mut inventory.facts{
        fact.score=if fact.subject==(0,1){10.0-fact.query as f32}else{8.0-(fact.subject.0 as f32)/100.0};
    }
    let offsets=(0..36).map(|i|(2*i,2*i+1)).collect::<Vec<_>>();
    let mentions=final_link_mentions(&source,&offsets,&inventory.mentions).unwrap();
    let prepared=linker.prepare_mentions(Tensor::full([1,36,4],0.2,&device),&mentions,None);
    let indices=inventory.mentions.iter().copied().enumerate().map(|(i,span)|(span,i)).collect::<BTreeMap<_,_>>();
    let mut complete=EntityLinkCache::default();
    Extractor::prepare_link_cache(&linker,&inventory.mentions,&indices,Some(&prepared),&mut complete).unwrap();
    for max_component_slots in [10,1] {
        let choose=|cache:&mut EntityLinkCache|{
            selection::select(&inventory,&[0.0;2],&vec![true;inventory.facts.len()],&vec![vec![0];inventory.facts.len()],&[],
                SolverLimits{max_component_slots,max_assignments:1024,max_total_assignments:1024},|selected|{
                    let mut exact=BTreeSet::new();
                    for &i in selected{let fact=&inventory.facts[i];if !exact.insert((fact.subject,fact.relation,fact.object)){return Ok(false);}}
                    let spans=selected.iter().flat_map(|&i|[inventory.facts[i].subject,inventory.facts[i].object]).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
                    Extractor::prepare_link_cache(&linker,&spans,&indices,Some(&prepared),cache)?;
                    let (groups,_)=Extractor::link_final(&spans,None,cache,false)?;
                    assert_eq!(groups.len(),spans.len());
                    Ok(true)
                }).unwrap()
        };
        let expected=choose(&mut complete);
        let mut lazy=EntityLinkCache::default();let actual=choose(&mut lazy);
        assert_eq!(actual.chosen,expected.chosen,"exact and fallback choices preserve every legal runner-up");
        assert_eq!(actual.repaired,expected.repaired);
        assert_eq!(actual.chosen.iter().flatten().count(),2);
        assert!(lazy.probabilities.len()<complete.probabilities.len(),"unqueried alternatives never enter learned pair work");
    }
}


fn supplied_ontology(definitions:Vec<crate::ontology::RelationDefinition>)->crate::config::OntologyConfig {
    crate::config::OntologyConfig::new(definitions.iter().map(|definition|definition.id.clone()).collect(),"NO_RELATION".into(),definitions)
}

#[test]
fn supplied_ontology_rejects_identity_collisions_and_invalid_definitions_cpu(){
    use crate::ontology::{RelationDefinition,empty_definition};
    let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"0".repeat(64),32),
        crate::config::OntologyConfig::synthetic());
    let unseen=RelationDefinition::new("user:advises".into(),"Advises".into(),"The subject gives advice to the object.".into());
    let ontology=supplied_ontology(vec![empty_definition(),unseen.clone()]);
    let prepared=PreparedExtractionOntology::supplied(&config,&ontology).unwrap();
    assert_eq!(prepared.labels,vec!["NO_RELATION","user:advises"]);
    assert_eq!(prepared.allowed,vec![0,1]);
    let duplicate=supplied_ontology(vec![empty_definition(),unseen.clone(),unseen.clone()]);
    assert!(PreparedExtractionOntology::supplied(&config,&duplicate).err().unwrap().to_string().contains("duplicate"));
    let mut invalid=ontology.clone();invalid.relations[1].description=" ".into();
    assert!(PreparedExtractionOntology::supplied(&config,&invalid).is_err());
    let missing_empty=supplied_ontology(vec![unseen.clone()]);
    assert!(PreparedExtractionOntology::supplied(&config,&missing_empty).is_err());
    let mut mismatched=ontology.clone();mismatched.labels.swap(0,1);
    assert!(PreparedExtractionOntology::supplied(&config,&mismatched).is_err());
    let mut collision=unseen;collision.id=config.ontology.labels[1].clone();
    let collision=supplied_ontology(vec![empty_definition(),collision]);
    assert!(PreparedExtractionOntology::supplied(&config,&collision).err().unwrap().to_string().contains("collides"));
    let reordered=supplied_ontology(vec![ontology.relations[1].clone(),empty_definition()]);
    let prepared=PreparedExtractionOntology::supplied(&config,&reordered).unwrap();
    assert_eq!(prepared.no_relation,1,"EMPTY is an explicit inventory identity, not a fixed learned row");
}

#[test]
fn native_preparation_preserves_aliases_and_scopes_constraints_cpu(){
    use crate::ontology::{RelationDefinition,empty_definition};
    use crate::schema_domain::OutputSchemaConfig;
    let ontology=supplied_ontology(vec![empty_definition(),
        RelationDefinition::new("canonical:shared".into(),"Shared property".into(),"A directed shared property.".into())]);
    let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"0".repeat(64),32),ontology);
    config.output_schemas=["first","second"].into_iter().map(|schema|{
        let alias=format!("{schema}:native");
        OutputSchemaConfig::new(schema.into(),vec!["NO_RELATION".into(),alias.clone()],
            BTreeMap::from([("NO_RELATION".into(),"NO_RELATION".into()),(alias,"canonical:shared".into())]))
    }).collect();
    config.default_output_schema=None;
    config.guidance.constraint_specs=vec![dre_relations::factor_constraints::OntologyConstraints::from_json(r#"{
        "version":1,"namespace":"first","rules":[{"id":"first-only","hard":true,"source":"fixture","exceptions":[],
        "kind":"cardinality","label":"first:native","anchor":"subject","maximum":1}]}"#).unwrap()];
    crate::schema_domain::validate_schemas(&config).unwrap();
    let first=PreparedExtractionOntology::native(&config,"first").unwrap();
    let second=PreparedExtractionOntology::native(&config,"second").unwrap();
    assert_eq!(first.definitions,second.definitions,"native aliases share exactly one semantic definition");
    assert_eq!(first.labels[1],"first:native");assert_eq!(second.labels[1],"second:native");
    use dre_relations::factor_constraints::{ConstraintSlot,EntityFacts,TypeProvenance};
    let entities=(0..3).map(|i|EntityFacts{id:i.to_string(),canonical_id:None,types:Vec::new(),
        provenance:TypeProvenance::Unknown,types_complete:false}).collect::<Vec<_>>();
    let slots=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:0,object:2}];
    assert!(!first.solver.validate_assignments(&slots,&entities,&[0,1,2],&[1,1]).unwrap());
    assert!(second.solver.validate_assignments(&slots,&entities,&[0,1,2],&[1,1]).unwrap(),
        "canonical identity sharing must not leak a native source's constraints");
    assert!(PreparedExtractionOntology::native(&config,"unrecognized").is_err());
    config.output_schemas[0].label_mapping.remove("first:native");
    assert!(PreparedExtractionOntology::native(&config,"first").is_err());
}

#[test]
#[ignore="Real shared-encoder dynamic ontology extraction; requires DRE_TEST_GPU=1"]
fn supplied_text_ontologies_change_count_and_permute_on_identical_weights_gpu(){
    use burn::module::Param;
    use crate::ontology::{RelationDefinition,empty_definition};
    use dre_encoder::{Encoder,EncoderConfig,FactorizedEmbeddingConfig,Backbone15,BackboneStage,StageOperator};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    const H:usize=64;
    const E:usize=H+1;
    let device=dre_core::gpu_device();device.seed(871);
    let (tokenizer,_)=SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("fixture.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    let base=EncoderConfig::new();
    let encoder=Encoder{embedding:FactorizedEmbeddingConfig::new().with_vocab_size(tokenizer.vocab_size())
        .with_embedding_dim(H).with_d_model(E).init(&device),stream_init:base.stream_init.with_d_model(E).init(&device),
        backbone:Backbone15{stages:(0..15).map(|_|BackboneStage{
            ohc:base.backbone.ohc.clone().with_d_model(E).init(&device),
            operator:StageOperator::SwiGlu(base.backbone.swiglu.clone().with_d_model(E).with_d_ff(2*H).init(&device))}).collect(),
            early_readout:base.backbone.readout.clone().with_d_model(E).init(&device),
            final_readout:base.backbone.readout.clone().with_d_model(E).init(&device),
            relay_init:base.backbone.relay_init.clone().with_d_model(E).init(&device)},max_tokens:4096};
    let model=RelationExtractor{encoder,denoiser:TripletDenoiserConfig::new().with_hidden(H).with_heads(1).with_head_dim(H)
        .with_graph_hidden(2*H).with_circuit_states(2).with_slot_chunk(2).init(&device),
        encoder_bank_projection:burn::nn::LinearConfig::new(E-H,H).with_bias(false).init(&device),
        relation_definition_projection:burn::nn::Linear {weight:Param::from_tensor(Tensor::eye(H,&device)),bias:None},
        mention_head:dre_relations::span_prior::SpanPriorConfig::new(2).with_source_hidden(H).with_scorer_width(2*H)
            .with_width_embedding(3).with_heads(1).with_head_dim(H).with_feedforward_hidden(2*H).with_span_chunk(3).init(&device),
        duplicate_fact_detector:dre_relations::DuplicateFactDetector::new(H,&device),
        same_entity_linker:dre_relations::SameEntityLinkerConfig::new().with_source_hidden(H).init(&device)};
    let network=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1);
    let mut extractor=Extractor::new(config,model,tokenizer,network,device.clone()).unwrap();
    extractor.capture_diagnostics=true;
    extractor.record_step_readouts=true;
    let before=extractor.model.parameter_inventory().total;
    let advises=RelationDefinition::new("user:advises".into(),"Advises".into(),"The subject gives advice to the object.".into());
    let owns=RelationDefinition::new("user:owns".into(),"Owns".into(),"The subject owns the object.".into());
    let visits=RelationDefinition::new("user:visits".into(),"Visits".into(),"The subject visits the object.".into());
    let small=supplied_ontology(vec![empty_definition(),advises.clone()]);
    let large=supplied_ontology(vec![owns,empty_definition(),advises.clone(),visits]);
    let permutation=[2usize,3,1,0];
    let permuted=supplied_ontology(permutation.iter().map(|&index|large.relations[index].clone()).collect());
    let encode=|definitions:&[RelationDefinition]|extractor.model.encode_relations(&extractor.tokenizer,definitions,&device)
        .unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    let a=encode(&small.relations);let b=encode(&large.relations);let c=encode(&permuted.relations);
    for (x,y) in a[..H].iter().zip(&b[H..2*H]).chain(a[H..2*H].iter().zip(&b[2*H..3*H])){assert!((x-y).abs()<1e-4);}
    for (current,&original) in permutation.iter().enumerate(){
        for (x,y) in c[H*current..H*current+H].iter().zip(&b[H*original..H*original+H]){assert!((x-y).abs()<1e-4);}
    }
    let mut alias=advises;alias.id="different-namespace:same-semantics".into();
    for (x,y) in encode(&[alias]).iter().zip(&a[H..2*H]){assert!((x-y).abs()<1e-4,"IDs must not enter semantic text");}
    let raw=b"A B";
    let entities=[EntityMentions{id:"a".into(),mentions:vec![SpanInput{start_byte:0,end_byte:1}]},
        EntityMentions{id:"b".into(),mentions:vec![SpanInput{start_byte:2,end_byte:3}]}];
    let source=SourceText::from_bytes(raw).unwrap();
    let mut retained_positive=0;
    for ontology in [&small,&large,&permuted] {
        let result=extractor.extract_mode_with_ontology("dynamic",raw,Some(&entities),ExtractionMode::ProvidedEntities,ontology).unwrap();
        assert_eq!(result.step_readouts.iter().map(|readout|readout.step).collect::<Vec<_>>(),(1..=TRIPLET_STEPS).collect::<Vec<_>>(),
            "all recorded steps use the same source, supplied spans and exact circuit projection");
        assert_eq!(result.step_checks.len(),TRIPLET_STEPS);
        assert!(result.step_checks.iter().all(|check|check.source_unchanged&&check.input_ids_unchanged));
        assert_eq!(result.refinement.steps.len(),TRIPLET_STEPS);
        for (call,step) in result.refinement.steps.iter().enumerate() {
            assert_eq!(step.step,call+1);
            assert_eq!(step.total_draws,result.refinement.slots*dre_relations::triplet_head::output_draws(call) as u64);
        }
        assert_eq!(result.refinement.steps.iter().map(|step|step.total_draws).sum::<u64>(),
            result.refinement.slots*dre_relations::triplet_head::OUTPUT_DRAWS as u64);
        for slot in &result.slots {
            assert_eq!(slot.distribution.len(),ontology.relations.len());
            assert!(ontology.labels.contains(&slot.predicate_id));
            assert!(slot.candidate_score.is_finite()&&slot.fact_probability.is_finite());
        }
        let retained=&result.diagnostics.as_ref().unwrap().retained_candidates;
        retained_positive+=retained.facts.len();
        assert!(retained.facts.iter().all(|fact|fact.relation<ontology.labels.len()&&fact.relation!=ontology.no_relation_index().unwrap()
            &&fact.score.is_finite()));
        assert!(retained.empty_scores.iter().all(|score|score.is_finite()));
        verify_grounding(&result.output,&source).unwrap();
    }
    assert!(retained_positive>0,"exercise complete positive tuples and final circuit, not only EMPTY");
    let native=extractor.extract("native",raw,&entities).unwrap();
    assert_eq!(native.step_checks.len(),TRIPLET_STEPS);
    assert!(native.slots.iter().all(|slot|extractor.config.ontology.labels.contains(&slot.predicate_id)));
    let relations=extractor.model.encode_relations(&extractor.tokenizer,&extractor.config.ontology.relations,&device).unwrap();
    let schema=crate::schema_domain::schema_domain(&extractor.config,extractor.output_schema.as_deref()).unwrap();
    let reused=extractor.extract_mode_with_schema_and_relations("native",raw,Some(&entities),ExtractionMode::ProvidedEntities,
        None,schema.id(),&relations).unwrap();
    assert_eq!(serde_json::to_vec(&reused.output).unwrap(),serde_json::to_vec(&native.output).unwrap(),
        "sharing unchanged definition vectors must preserve the complete public output bytes");
    assert_eq!(extractor.model.parameter_inventory().total,before,"no relation-count-dependent learned rows or reload");
}
