//! EXP-004 immutable mixed-script inference acceptance. Run only on the Spark GPU.
use super::output;
use diffusion_relation_extractor::{EntityMentions,Extractor,OntologyConfig,RelationExtractorConfig,SpanInput,TextConfig,fixture_tokenizer_config};
use diffusion_relation_extractor::extract::{ExtractionMode,verify_grounding};
use dre_core::gpu_device;
use dre_text::{SentencePieceTokenizer,SourceText};

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn exp004_mode_separation_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let text="Alice founded Acme. 李🙂 e\u{301}";
    let source=SourceText::new(text);
    let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let text_config=TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let mut config=RelationExtractorConfig::for_tokenizer(text_config,OntologyConfig::synthetic());
    config.denoiser.source_queries.minimum=4;
    config.denoiser.source_queries.density_numerator=1;
    config.denoiser.source_queries.density_denominator=32;
    config.guidance.energy_enabled=false;
    let device=gpu_device();device.seed(191);
    let mut model=config.init(&device).unwrap();
    let labels=config.ontology.labels.len();let nr=config.no_relation_label();
    let mut bias=vec![-1000.0;labels];bias[1]=1000.0;bias[nr]=-1000.0;
    output::set_output_biases(&mut model,&bias,&device);
    let mut extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    extractor.capture_diagnostics=true;
    let mentions=vec![EntityMentions {id:"alice".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},
        EntityMentions {id:"acme".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    let provided=extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProvidedEntities).unwrap();
    assert_eq!(provided.mode,ExtractionMode::ProvidedEntities);
    assert_eq!(provided.output.entities.len(),2);
    assert_eq!(provided.output.relations.len(),2,"the supported positive label commits on the first supplied-entity call");
    for slot in &provided.slots{
        assert_eq!(slot.boundary_probabilities,[1.0;2],"observed spans are not learned confidence estimates");
        assert_eq!(slot.boundary_none_probabilities,[0.0;2]);
        assert_eq!(slot.boundary_selected_options,[None;2],"observed roles never enter the 65-option scorer");
    }
    let proposed=extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProposedEntities).unwrap();
    assert_eq!(proposed.mode,ExtractionMode::ProposedEntities);
    assert_eq!(proposed.output_diagnostics.queries,extractor.config.denoiser.source_queries.count(proposed.input_ids.len()) as u64);
    assert!(!proposed.step_checks.is_empty());
    assert!(proposed.slots.iter().all(|slot|(0.0..=1.0).contains(&slot.fact_probability)));
    assert_eq!(proposed.diagnostics.as_ref().unwrap().fact_probabilities.len(),proposed.terminal_fact_probabilities.len());
    assert_eq!(extractor.report(text.as_bytes(),&proposed).mode,ExtractionMode::ProposedEntities);
    assert_eq!(provided.input_ids,proposed.input_ids);
    for result in [&provided,&proposed] {
        verify_grounding(&result.output,&source).unwrap();
        assert!(result.output.source_text_unchanged);
        assert!(result.step_checks.iter().all(|step|step.source_unchanged&&step.input_ids_unchanged));
        for entity in &result.output.entities {assert!(text.get(entity.span.start()..entity.span.end()).is_some());}
    }
    for slot in &proposed.slots {
        assert!(slot.pointer_distributions.iter().all(|field|field.len()==proposed.input_ids.len()+1));
        assert!(slot.boundary_selected_options.iter().all(|option|option.is_some_and(|index|index<64)),"emitted spans select one of the 64 source options, not NONE at index 64");
    }
    for relation in &proposed.output.relations {
        assert!(relation.fields_resolved_from_masks.contains(&"subject"));
        assert!(relation.fields_resolved_from_masks.contains(&"object"));
    }
    assert!(extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProvidedEntities).is_err());
    assert!(extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProposedEntities).is_err());
}
