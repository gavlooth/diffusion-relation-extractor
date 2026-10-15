//! Relation temperatures are diagnostic; learned fact confidence stays raw. Spark GPU only.
use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::{EntityMentions, Extractor, OntologyConfig, RelationExtractorConfig, SpanInput, TextConfig, fixture_tokenizer_config};
use diffusion_relation_extractor::eval::calibration::{Calibration, CalibrationConfig, CalibrationExample, CalibrationField, model_sha256, write_bundle};
use dre_core::gpu_device;
use diffusion_relation_extractor::train::checkpoint_bundle::{BundleState, TokenizerFiles, save_bundle};

#[test]
fn exp004_relation_temperatures_are_diagnostic_and_fact_confidence_remains_raw_gpu() {
    let (tokenizer_files,tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).unwrap();
    let text_config = TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let ontology=OntologyConfig::new(vec!["NO_RELATION".into(),"fixture:works".into(),"fixture:other".into()],"NO_RELATION".into());
    let mut config = RelationExtractorConfig::for_tokenizer(text_config,ontology);
    config.guidance.energy_enabled=false;
    let device=gpu_device(); device.seed(391);
    let mut model=config.init(&device).unwrap();
    // A constant non-NO_RELATION head makes JSON score assertions non-vacuous.
    let shape=model.denoiser.relation_head.weight.val().dims();
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros(shape,&device));
    let labels=config.ontology.labels.len();
    let mut bias=vec![-4.0f32;labels]; bias[0]=0.0; bias[1]=2.0;
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::<1>::from_data(TensorData::new(bias,[labels]),&device)));
    model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros(model.fact_output_decider.output.weight.val().dims(),&device));
    model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(vec![8.0],[1]),&device)));
    model.duplicate_fact_detector.output.weight=Param::from_tensor(Tensor::zeros(model.duplicate_fact_detector.output.weight.val().dims(),&device));
    model.duplicate_fact_detector.output.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(vec![-8.0],[1]),&device)));
    // Independent validation fixture: model odds 9 and empirical odds 3 imply T=2.
    let rows: Vec<_>=[0usize,0,0,1].into_iter().map(|label| CalibrationExample {
        split:"validation".into(),native_validation:true,namespace:"fixture".into(),language:"en".into(),script:"Latn".into(),source:"synthetic_validation_fixture".into(),
        field:CalibrationField::Relation,probabilities:vec![0.9,0.1],gold_labels:vec![label],
    }).collect();
    let dir=std::env::temp_dir().join(format!("dre-calibrated-inference-{}",std::process::id()));
    save_bundle(&dir,&model,&config,&tokenizer_files,BundleState{phase:2,optimizer_steps:1}).unwrap();
    let calibration=Calibration::fit(&rows,model_sha256(&dir).unwrap(),diffusion_relation_extractor::eval::calibration::posterior_policy_sha256(&config),CalibrationConfig::default()).unwrap();
    write_bundle(&dir,&calibration,&calibration.report(&rows).unwrap()).unwrap();
    drop(model);
    let mut extractor=Extractor::from_bundle(&dir).unwrap();
    let text=b"Alice founded Acme.";
    let entities=vec![EntityMentions {id:"alice".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},
        EntityMentions {id:"acme".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    let extraction=extractor.extract("calibrated",text,&entities).unwrap();
    assert_eq!(extraction.output.relations.len(),2);
    for (relation,slot) in extraction.output.relations.iter().zip(&extraction.slots) {
        let expected_sum=slot.distribution.iter().map(|&p|f64::from(p).sqrt()).sum::<f64>();
        let expected=f64::from(slot.distribution[1]).sqrt()/expected_sum;
        assert!((f64::from(slot.calibrated_relation_probability.unwrap())-expected).abs()<1e-6);
        assert_eq!(relation.raw_score,Some(slot.distribution[1]));
        assert_eq!(relation.confidence,None);
        assert_eq!(relation.fact_probability,Some(slot.fact_probability));
        assert!(slot.fact_probability>0.99&&slot.emitted);
        assert!(slot.calibrated_distribution.is_some());
    }
    let json:serde_json::Value=serde_json::from_str(&extraction.output.to_json()).unwrap();
    assert!(json["relations"][0].get("confidence").is_none());
    assert!(json["relations"][0]["fact_probability"].is_number());
    assert!(json["relations"][0]["raw_score"].is_number());
    assert!(extraction.output.source_text_unchanged);
    assert!(extraction.step_checks.iter().all(|s|s.source_unchanged&&s.input_ids_unchanged));
    assert_eq!(extraction.output.calibration_status,"uncalibrated_fact_head");
    extractor.config.guidance.energy_enabled=true;
    let changed=extractor.extract("step-policy",text,&entities).unwrap();
    assert_eq!(changed.output.calibration_status,"uncalibrated_fact_head");
    assert!(changed.slots.iter().all(|slot|slot.calibrated_relation_probability.is_none()&&slot.calibrated_distribution.is_none()));
    extractor.config=config.clone();
    extractor.config.guidance.constraint_specs=vec![dre_relations::factor_constraints::OntologyConstraints::from_json(
        r#"{"version":1,"namespace":"fixture","rules":[{"id":"types","hard":true,"source":"test ontology","kind":"type_domain_range","label":"fixture:works","domain":["PER"],"range":["ORG"]}]}"#).unwrap()];
    use dre_relations::factor_constraints::{EntityFacts,TypeProvenance};
    extractor.entity_facts=Some(vec![
        EntityFacts {id:"alice".into(),canonical_id:None,types:vec!["PER".into()],provenance:TypeProvenance::Provided,types_complete:true},
        EntityFacts {id:"acme".into(),canonical_id:None,types:vec!["ORG".into()],provenance:TypeProvenance::Provided,types_complete:true}]);
    let changed=extractor.extract("constraints-policy",text,&entities).unwrap();
    assert_eq!(changed.output.calibration_status,"uncalibrated_fact_head");
    assert!(changed.output.relations.iter().all(|relation|relation.confidence.is_none()));
    assert_eq!(changed.output.relations.len(),2,"Fact acceptance must use the legal positive alternative, not the more likely NO_RELATION");
    assert!(changed.output.relations.iter().any(|relation|relation.predicate_id=="fixture:other"));
    extractor.config.guidance.constraint_specs=vec![dre_relations::factor_constraints::OntologyConstraints::from_json(
        r#"{"version":1,"namespace":"fixture","rules":[{"id":"types-a","hard":true,"source":"test ontology","kind":"type_domain_range","label":"fixture:works","domain":["PER"],"range":["ORG"]},{"id":"types-b","hard":true,"source":"test ontology","kind":"type_domain_range","label":"fixture:other","domain":["PER"],"range":["ORG"]}]}"#).unwrap()];
    let repaired=extractor.extract("all-positives-forbidden",text,&entities).unwrap();
    assert_eq!(repaired.output.relations.len(),1);
    assert_eq!(repaired.output_diagnostics.hard_repaired,1);
    assert!(repaired.slots.iter().any(|slot|slot.hard_constraint_repair&&!slot.emitted&&slot.fact_probability>0.99));
    extractor.entity_facts=None;
    extractor.config=config;
    assert_eq!(extractor.extract("restored-policy",text,&entities).unwrap().output.calibration_status,"uncalibrated_fact_head");
    extractor.calibration_namespace=Some("unfitted_namespace".into());
    let missing_namespace=extractor.extract("unfitted-namespace",text,&entities).unwrap();
    assert_eq!(missing_namespace.output.calibration_status,"uncalibrated_fact_head");
    assert!(missing_namespace.slots.iter().all(|slot|slot.calibrated_relation_probability.is_none()&&slot.calibrated_distribution.is_none()));
    extractor.calibration_namespace=None;
    for temperature in &mut extractor.calibration.as_mut().unwrap().temperatures{temperature.field=CalibrationField::ProposedRelation;}
    let missing_field=extractor.extract("unfitted-field",text,&entities).unwrap();
    assert_eq!(missing_field.output.calibration_status,"uncalibrated_fact_head");
    assert!(missing_field.output.relations.iter().all(|relation|relation.confidence.is_none()));
    std::fs::remove_dir_all(dir).unwrap();
}

