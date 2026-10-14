//! M10 inference acceptance on immutable mixed-script bytes. Run only on the Spark GPU.
use diffusion_relation_extractor::{EntityMentions,Extractor,OntologyConfig,RelationExtractorConfig,SpanInput,TextConfig,fixture_tokenizer_config};
use diffusion_relation_extractor::extract::{ExtractionMode,verify_grounding};
use dre_core::gpu_device;
use dre_text::{SentencePieceTokenizer,SourceText};

#[test]
fn mode_separation() {
    let text="Alice founded Acme. 李🙂 e\u{301}";
    let source=SourceText::new(text);
    let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let text_config=TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let mut config=RelationExtractorConfig::for_tokenizer(text_config,OntologyConfig::synthetic());
    config.span_proposer.max_spans=4;
    config.span_proposer.max_span_tokens=8;
    config.span_proposer.min_confidence=0.0;
    config.guidance.energy_enabled=false;
    config.guidance.constraints_enabled=false;
    let device=gpu_device();device.seed(191);
    let model=config.init(&device).unwrap();
    let extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let mentions=vec![EntityMentions {id:"alice".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},
        EntityMentions {id:"acme".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    let provided=extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProvidedEntities).unwrap();
    assert_eq!(provided.mode,ExtractionMode::ProvidedEntities);
    assert_eq!(provided.output.entities.len(),2);
    assert!(provided.slots.iter().all(|slot|slot.subject_pointer_distribution.is_none()));
    let proposed=extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProposedEntities).unwrap();
    assert_eq!(proposed.mode,ExtractionMode::ProposedEntities);
    assert_eq!(proposed.output.entities.len(),4);
    assert!(!proposed.step_checks.is_empty());
    assert!(proposed.slots.iter().all(|slot|(0.0..=1.0).contains(&slot.mention_confidence)));
    let pointer=extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::MaskedPointer).unwrap();
    assert_eq!(pointer.mode,ExtractionMode::MaskedPointer);
    assert_eq!(extractor.report(text.as_bytes(),&pointer).mode,ExtractionMode::MaskedPointer);
    for result in [&provided,&proposed,&pointer] {
        verify_grounding(&result.output,&source).unwrap();
        assert!(result.output.source_text_unchanged);
        assert!(result.step_checks.iter().all(|step|step.source_unchanged&&step.input_ids_unchanged));
        for entity in &result.output.entities {assert!(text.get(entity.span.start()..entity.span.end()).is_some());}
    }
    for slot in &pointer.slots {
        assert!(slot.subject_pointer_distribution.is_some());
        assert!(slot.object_pointer_distribution.is_some());
    }
    for relation in &pointer.output.relations {
        assert!(relation.fields_resolved_from_masks.contains(&"subject"));
        assert!(relation.fields_resolved_from_masks.contains(&"object"));
    }
    assert!(extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProvidedEntities).is_err());
    assert!(extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProposedEntities).is_err());
}
