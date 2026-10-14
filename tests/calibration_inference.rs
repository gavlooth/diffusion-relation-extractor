//! FP32 GPU extraction with CPU-fitted temperatures. Run on the Spark, never the local GPU.
use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::{EntityMentions, Extractor, OntologyConfig, RelationExtractorConfig, SpanInput, TextConfig, fixture_tokenizer_config};
use diffusion_relation_extractor::eval::calibration::{Calibration, CalibrationConfig, CalibrationExample, CalibrationField, model_sha256, write_bundle};
use dre_core::gpu_device;
use diffusion_relation_extractor::train::checkpoint_bundle::{BundleState, TokenizerFiles, save_bundle};

#[test]
fn calibrated_json_keeps_raw_score_and_uses_full_final_distribution() {
    let (tokenizer_files,tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).unwrap();
    let text_config = TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let ontology=OntologyConfig::new(vec!["NO_RELATION".into(),"fixture:works".into(),"fixture:other".into()],"NO_RELATION".into());
    let mut config = RelationExtractorConfig::for_tokenizer(text_config,ontology);
    config.guidance.energy_enabled=false;
    config.guidance.constraints_enabled=false;
    let device=gpu_device(); device.seed(391);
    let mut model=config.init(&device).unwrap();
    // A constant non-NO_RELATION head makes JSON score assertions non-vacuous.
    let shape=model.denoiser.relation_head.weight.val().dims();
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros(shape,&device));
    let labels=config.ontology.labels.len();
    let mut bias=vec![-4.0f32;labels]; bias[0]=0.0; bias[1]=2.0;
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::<1>::from_data(TensorData::new(bias,[labels]),&device)));
    // Independent validation fixture: model odds 9 and empirical odds 3 imply T=2.
    let rows: Vec<_>=[0usize,0,0,1].into_iter().map(|label| CalibrationExample {
        split:"validation".into(),native_validation:true,namespace:"fixture".into(),language:"en".into(),script:"Latn".into(),source:"synthetic_validation_fixture".into(),
        field:CalibrationField::Relation,probabilities:vec![0.9,0.1],gold_labels:vec![label],mention_confidence:None,no_relation:Some(0),
    }).collect();
    let dir=std::env::temp_dir().join(format!("dre-calibrated-inference-{}",std::process::id()));
    save_bundle(&dir,&model,&config,&tokenizer_files,BundleState {phase:2,optimizer_steps:1,self_conditioning_converged_at:None}).unwrap();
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
        assert!((f64::from(relation.confidence.unwrap())-expected).abs()<1e-6);
        assert_eq!(relation.raw_score,Some(slot.distribution[1]));
        assert!((relation.confidence.unwrap()-relation.raw_score.unwrap()).abs()>1e-3);
        assert_eq!(slot.probability,relation.confidence);
        assert!(slot.calibrated_distribution.is_some());
    }
    let json:serde_json::Value=serde_json::from_str(&extraction.output.to_json()).unwrap();
    assert!(json["relations"][0]["confidence"].is_number());
    assert!(json["relations"][0]["raw_score"].is_number());
    assert!(extraction.output.source_text_unchanged);
    assert!(extraction.step_checks.iter().all(|s|s.source_unchanged&&s.input_ids_unchanged));
    assert_eq!(extraction.output.calibration_status,"calibrated");
    extractor.config.guidance.energy_step_guidance=true;
    extractor.config.guidance.energy_enabled=true;
    let changed=extractor.extract("step-policy",text,&entities).unwrap();
    assert_eq!(changed.output.calibration_status,"uncalibrated_policy_mismatch");
    assert!(changed.slots.iter().all(|slot|slot.probability.is_none() && slot.calibrated_distribution.is_none()));
    extractor.config=config.clone();
    extractor.config.guidance.constraints_enabled=true;
    extractor.config.guidance.constraint_specs=vec![dre_relations::factor_constraints::OntologyConstraints::from_json(
        r#"{"version":1,"namespace":"fixture","rules":[{"id":"types","hard":true,"source":"test ontology","kind":"type_domain_range","label":"fixture:works","domain":["PER"],"range":["ORG"]}]}"#).unwrap()];
    use dre_relations::factor_constraints::{EntityFacts,TypeProvenance};
    extractor.entity_facts=Some(vec![
        EntityFacts {id:"alice".into(),canonical_id:None,types:vec!["PER".into()],provenance:TypeProvenance::Provided,types_complete:true},
        EntityFacts {id:"acme".into(),canonical_id:None,types:vec!["ORG".into()],provenance:TypeProvenance::Provided,types_complete:true}]);
    let changed=extractor.extract("constraints-policy",text,&entities).unwrap();
    assert_eq!(changed.output.calibration_status,"uncalibrated_policy_mismatch");
    assert!(changed.output.relations.iter().all(|relation|relation.confidence.is_none()));
    assert_eq!(changed.output.relations.len(),1,"the overridden type mask changes the effective posterior");
    extractor.entity_facts=None;
    extractor.config=config;
    assert_eq!(extractor.extract("restored-policy",text,&entities).unwrap().output.calibration_status,"calibrated");
    extractor.calibration_namespace=Some("unfitted_namespace".into());
    let missing_namespace=extractor.extract("unfitted-namespace",text,&entities).unwrap();
    assert_eq!(missing_namespace.output.calibration_status,"uncalibrated_missing_fit");
    assert!(missing_namespace.slots.iter().all(|slot|slot.probability.is_none() && slot.calibrated_distribution.is_none()));
    extractor.calibration_namespace=None;
    for temperature in &mut extractor.calibration.as_mut().unwrap().temperatures {temperature.field=CalibrationField::Span;}
    let missing_field=extractor.extract("unfitted-field",text,&entities).unwrap();
    assert_eq!(missing_field.output.calibration_status,"uncalibrated_missing_fit");
    assert!(missing_field.output.relations.iter().all(|relation|relation.confidence.is_none()));
    std::fs::remove_dir_all(dir).unwrap();
}
