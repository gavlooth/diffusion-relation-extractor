use super::*;

fn labels()->Vec<String>{vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()]}
fn fact(query:usize,subject:(usize,usize),object:(usize,usize),relation:usize,probability:f32)->FinalFact{
    FinalFact{query,subject,object,relation,probability}
}

#[test]
fn production_tokenizer_covers_are_monotone_and_can_overlap_cpu() {
    let tokenizer=SentencePieceTokenizer::from_model_bytes(include_bytes!("../../models/tokenizer/tokenizer.model")).unwrap();
    for text in ["ab","e\u{301}","\u{fb2a}","\u{344}","\u{f73}","a\u{301}\u{323}"] {
        let tokenized=TokenizedSource::new(&tokenizer,SourceText::new(text)).unwrap();
        let covers=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
        assert!(covers.windows(2).all(|pair|pair[0].0<=pair[1].0&&pair[0].1<=pair[1].1),
            "production source preparation preserves monotone starts and ends: {text:?}: {covers:?}");
    }
}

/// Invalid pooled facts (EMPTY relation, a relation outside the schema, an empty or out-of-source
/// span) are refused; valid ones keep their exact bytes and their trajectory frequency.
#[test]
fn terminal_output_keeps_exact_bytes_and_refuses_invalid_facts_cpu(){
    let source=SourceText::new("Ada met Bob. Ada left.");
    let labels=labels();
    let valid=fact(3,(0,3),(8,11),1,0.75);
    assert!(terminal::valid_fact(&source,&valid,&labels,&[1,2],0));
    for invalid in [fact(0,(0,3),(8,11),0,0.5),fact(0,(0,3),(8,11),2,0.5),fact(0,(3,3),(8,11),1,0.5),fact(0,(0,3),(8,99),1,0.5)] {
        assert!(!terminal::valid_fact(&source,&invalid,&labels,&[1],0));
    }
    let inventory=terminal::inventory(vec![valid.clone(),fact(5,(13,16),(8,11),1,0.25)],OutputDiagnostics::default());
    let groups=vec![0,1,0];
    let (output,reports)=terminal::output("fixture",&source,&labels,&inventory,&groups,&[true,false],None).unwrap();
    assert_eq!(output.relations.len(),1);
    assert_eq!((output.relations[0].subject_span.start(),output.relations[0].subject_span.end()),(0,3));
    assert_eq!(output.relations[0].raw_score,Some(0.75));
    assert_eq!(reports.iter().map(|report|(report.query,report.emitted,report.fact_probability)).collect::<Vec<_>>(),
        vec![(3,true,0.75),(5,false,0.25)]);
    // Both mentions of group 0 are listed under the emitted fact's entity.
    let ada=output.entities.iter().find(|entity|entity.id==output.relations[0].subject_entity_id).unwrap();
    assert_eq!(ada.mentions.as_ref().unwrap().len(),2);
    verify_grounding(&output,&source).unwrap();
}

/// A tiny model of the fixture tokenizer with a small chain, one trajectory.
fn tiny_extractor()->Extractor {
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut config=RelationExtractorConfig::for_tokenizer(crate::config::TextConfig::new("tokenizer.model".into(),
        tokenizer.model_sha256_hex(),tokenizer.vocab_size()),crate::config::OntologyConfig::synthetic());
    config.denoiser.circuit_states=32;config.denoiser.gate_groups=32;
    config.guidance.readout_trajectories=1;
    let device=Device::ndarray();
    let model=config.init(&device).unwrap();
    Extractor::new(config,model,tokenizer,device).unwrap()
}

/// The provided-entity mode runs the twelve calls end to end (it panicked in the stored head on
/// partial endpoint events with supplied spans): every emitted fact's endpoints are supplied
/// mentions and every entity is a supplied ID; the proposed mode runs on the same source.
#[test]
fn provided_and_proposed_modes_run_the_reverse_process_cpu(){
    let extractor=tiny_extractor();
    let text="Ada Lovelace worked with Charles Babbage in London.";
    let entities=vec![
        EntityMentions{id:"ada".into(),mentions:vec![SpanInput{start_byte:0,end_byte:12}]},
        EntityMentions{id:"charles".into(),mentions:vec![SpanInput{start_byte:25,end_byte:40}]},
        EntityMentions{id:"london".into(),mentions:vec![SpanInput{start_byte:44,end_byte:50}]}];
    let provided=extractor.extract("doc",text.as_bytes(),&entities).unwrap();
    assert_eq!(provided.step_checks.len(),TRIPLET_STEPS);
    assert!(provided.step_checks.iter().all(|check|check.source_unchanged&&check.input_ids_unchanged));
    assert!(provided.output.source_text_unchanged);
    let supplied=entities.iter().flat_map(|entity|entity.mentions.iter().map(|span|(span.start_byte,span.end_byte))).collect::<BTreeSet<_>>();
    for relation in &provided.output.relations {
        for span in [relation.subject_span,relation.object_span] {assert!(supplied.contains(&(span.start(),span.end())));}
    }
    assert!(provided.output.entities.iter().all(|entity|entities.iter().any(|supplied|supplied.id==entity.id)));
    assert_eq!(provided.refinement.steps.len(),TRIPLET_STEPS);
    let last=&provided.refinement.steps[TRIPLET_STEPS-1];
    assert_eq!(last.committed,last.hidden,"the last call commits every hidden field");
    let proposed=extractor.extract_mode("doc",text.as_bytes(),None,ExtractionMode::ProposedEntities).unwrap();
    verify_grounding(&proposed.output,&SourceText::new(text)).unwrap();
}
