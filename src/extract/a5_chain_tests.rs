use super::*;
use burn::module::Param;

#[test]
fn a5_extraction_keeps_proposed_mode_runs_three_plus_seven_and_skips_head_in_provided_cpu() {
    let device=Device::ndarray();device.seed(20261025);
    let (_,tokenizer)=crate::train::checkpoint_bundle::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let text_config=crate::TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let mut old=RelationExtractorConfig::for_tokenizer(text_config,crate::OntologyConfig::synthetic());
    old.encoder.backbone.lngram.routes=1;old.encoder.backbone.lngram.bits_per_route=2;old.encoder.backbone.lngram.memory_dim=2;
    old.denoiser.source_queries.minimum=1;old.denoiser.source_queries.density_numerator=1;old.denoiser.source_queries.density_denominator=1024;
    let config=old.grow_a4(dre_relations::mention_head::MentionHeadConfig::new(1).with_rho(0.0).with_byte_alternatives(1),100).unwrap();
    for disabled in 0..3 {
        let mut invalid=config.clone();
        match disabled {
            0 => invalid.mentions_first.prior_on=false,
            1 => invalid.mentions_first.schedule_on=false,
            _ => invalid.mentions_first.entity_bank_on=false,
        }
        assert!(invalid.validate().is_err(), "A5 must not load a different inference chain");
    }
    let mut model=config.init(&device).unwrap().valid();
    let head=model.mention_head.as_mut().unwrap();
    head.output.weight=Param::from_tensor(Tensor::zeros(head.output.weight.dims(),&device));
    head.output.bias=Some(Param::from_tensor(Tensor::full([1],1000.0,&device)));
    model.same_entity_linker.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.same_entity_linker.output.bias=Some(Param::from_tensor(Tensor::full([1],-1000.0,&device)));
    model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros([512,1],&device));
    model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::full([1],-1000.0,&device)));
    let mut extractor=Extractor::new(config,model,tokenizer,device.clone()).unwrap();
    extractor.record_round_readouts=true;extractor.capture_diagnostics=true;
    let text=b"Bob X";
    let proposed=extractor.extract_mode("fixture",text,None,ExtractionMode::ProposedEntities).unwrap();
    assert_eq!(proposed.mode,ExtractionMode::ProposedEntities);
    assert_eq!(proposed.step_checks.iter().map(|check|check.step).collect::<Vec<_>>(),(1..=10).collect::<Vec<_>>());
    assert_eq!(proposed.round_readouts.iter().map(|round|round.round).collect::<Vec<_>>(),(1..=10).collect::<Vec<_>>());
    assert!(proposed.mention_bank.as_ref().unwrap().linked_entities>=2);
    let counts=proposed.mention_bank.as_ref().unwrap();
    assert!(proposed.output.entities.len()<=32);
    assert_eq!((counts.capped_documents,counts.dropped_entities,counts.dropped_mentions),(0,0,0));
    assert_eq!(proposed.mention_union.len(),counts.union);
    assert_eq!(proposed.mention_union.iter().filter(|mention|mention.kept).count(),counts.union-counts.dropped_mentions);
    assert!(proposed.slot_steps.iter().all(|&steps|steps==7));
    assert!(proposed.output.entities.iter().all(|entity|entity.id.starts_with("predicted_entity_")));
    assert!(proposed.output.relations.is_empty(),"Fact rejection must not erase the frozen mention inventory");
    assert!(proposed.output.source_text_unchanged);
    let endpoints=&proposed.diagnostics.as_ref().unwrap().query_endpoints;
    for round in 1..=10 {assert!(endpoints.iter().any(|endpoint|endpoint.round==round));}
    let supplied=[EntityMentions {id:"gold_bob".into(),mentions:vec![SpanInput {start_byte:0,end_byte:3}]},
        EntityMentions {id:"gold_x".into(),mentions:vec![SpanInput {start_byte:4,end_byte:5}]}];
    assert!(extractor.extract_mode("fixture",text,Some(&supplied),ExtractionMode::ProposedEntities).is_err());
    extractor.model.mention_head.as_mut().unwrap().output.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    let provided=extractor.extract("fixture",text,&supplied).unwrap();
    assert_eq!(provided.mode,ExtractionMode::ProvidedEntities);assert!(provided.mention_bank.is_none());
    assert_eq!(provided.step_checks.len(),10);assert!(provided.slot_steps.iter().all(|&steps|steps==10));
    assert_eq!(provided.output.entities.iter().map(|entity|entity.id.as_str()).collect::<std::collections::BTreeSet<_>>(),
        ["gold_bob","gold_x"].into_iter().collect());
    let equal_calls=extractor.extract_provided_diagnostic("fixture",text,&supplied,None,8).unwrap();
    assert_eq!(equal_calls.step_checks.len(),8);assert!(equal_calls.slot_steps.iter().all(|&steps|steps==8));
    assert_eq!(equal_calls.round_readouts.len(),8);
    assert_eq!(extractor.config.schedule().steps,10,"a diagnostic must not mutate native checkpoint metadata");
    assert!(extractor.extract_provided_diagnostic("fixture",text,&supplied,None,9).is_err());
}

#[test]
fn inference_proposals_replay_by_source_query_round_field_not_padding_or_call_slices_cpu() {
    let device=Device::ndarray();
    let layout=DocumentLayout::one_document_per_row(&[3],4);
    let plan=SlotPlan::queries(&layout,&[vec![3]]).unwrap();
    let padded=plan.clone().with_slot_padding(plan.slots_per_row()+8);
    let digest=sha256(b"same immutable document");
    let full=inference_proposal_uniforms(&plan,17,"source-id",&digest,0,10,&device);
    let padded_draws=inference_proposal_uniforms(&padded,17,"source-id",&digest,0,10,&device);
    let window=inference_proposal_uniforms(&plan,17,"source-id",&digest,3,10,&device);
    for round in 0..10 {
        let original=full[round].clone().slice([0..1,0..3]).to_data().try_to_vec_as::<f32>().unwrap();
        let padded=padded_draws[round].clone().slice([0..1,0..3]).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(original,padded);assert!(original.iter().all(|&value|(0.0..1.0).contains(&value)));
        if round>=3 {assert_eq!(full[round].to_data(),window[round-3].to_data());}
        assert!(original.windows(2).any(|pair|pair[0]!=pair[1]),"fields have independently indexed variates");
    }
    let changed=inference_proposal_uniforms(&plan,18,"source-id",&digest,0,1,&device);
    assert_ne!(full[0].to_data(),changed[0].to_data());
    let changed=inference_proposal_uniforms(&plan,17,"other-source",&digest,0,1,&device);
    assert_ne!(full[0].to_data(),changed[0].to_data());
}
