//! EXP-004 immutable mixed-script inference acceptance. Run only on the Spark GPU.
use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::{EntityMentions,Extractor,OntologyConfig,RelationExtractorConfig,SpanInput,TextConfig,fixture_tokenizer_config};
use diffusion_relation_extractor::extract::{ExtractionMode,verify_grounding};
use dre_core::gpu_device;
use dre_text::{SentencePieceTokenizer,SourceText};

#[test]
fn exp004_mode_separation_gpu() {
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
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros(model.denoiser.relation_head.weight.val().dims(),&device));
    let mut bias=vec![0.0;labels];bias[nr]=8.0;
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(bias,[labels]),&device)));
    model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros(model.fact_output_decider.output.weight.val().dims(),&device));
    model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(vec![8.0],[1]),&device)));
    model.duplicate_fact_detector.output.weight=Param::from_tensor(Tensor::zeros(model.duplicate_fact_detector.output.weight.val().dims(),&device));
    model.duplicate_fact_detector.output.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(vec![-8.0],[1]),&device)));
    let mut extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    extractor.capture_diagnostics=true;
    let mentions=vec![EntityMentions {id:"alice".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},
        EntityMentions {id:"acme".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    let provided=extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProvidedEntities).unwrap();
    assert_eq!(provided.mode,ExtractionMode::ProvidedEntities);
    assert_eq!(provided.output.entities.len(),2);
    assert_eq!(provided.output.relations.len(),2,"Fact acceptance overrides the dominant NO_RELATION posterior");
    for slot in &provided.slots{
        assert_eq!(slot.boundary_probabilities,[1.0;2],"observed spans are not learned confidence estimates");
        assert_eq!(slot.boundary_none_probabilities,[0.0;2]);
        assert_eq!(slot.boundary_selected_options,[None;2],"observed roles never enter the65-option scorer");
    }
    let proposed=extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProposedEntities).unwrap();
    assert_eq!(proposed.mode,ExtractionMode::ProposedEntities);
    assert_eq!(proposed.output_diagnostics.queries,extractor.config.denoiser.source_queries.count(proposed.input_ids.len()) as u64);
    assert!(!proposed.step_checks.is_empty());
    assert!(proposed.slots.iter().all(|slot|(0.0..=1.0).contains(&slot.fact_probability)));
    assert_eq!(proposed.diagnostics.as_ref().unwrap().fact_probabilities.len(),proposed.output_diagnostics.queries as usize);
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
        assert!(slot.boundary_selected_options.iter().all(|option|option.is_some_and(|index|index<64)),"predicted report rows have actual scored span options");
    }
    for relation in &proposed.output.relations {
        assert!(relation.fields_resolved_from_masks.contains(&"subject"));
        assert!(relation.fields_resolved_from_masks.contains(&"object"));
    }
    assert!(extractor.extract_mode("mixed",text.as_bytes(),None,ExtractionMode::ProvidedEntities).is_err());
    assert!(extractor.extract_mode("mixed",text.as_bytes(),Some(&mentions),ExtractionMode::ProposedEntities).is_err());
}
