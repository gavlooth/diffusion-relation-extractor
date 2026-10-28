//! Relation temperatures are diagnostic; learned fact confidence stays raw on CPU and CUDA.
use super::{common, output};
use diffusion_relation_extractor::{EntityMentions, Extractor, OntologyConfig, RelationExtractorConfig, SpanInput, TextConfig, fixture_tokenizer_config};
use diffusion_relation_extractor::eval::calibration::{Calibration, CalibrationConfig, CalibrationExample, CalibrationField, model_sha256, write_bundle};
use dre_core::gpu_device;
use diffusion_relation_extractor::train::checkpoint_bundle::{BundleState, TokenizerFiles, save_bundle};

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn exp004_relation_temperatures_are_diagnostic_and_fact_confidence_remains_raw_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    relation_temperatures_case(gpu_device(),|dir,_|Extractor::from_bundle(dir).unwrap());
}

#[test]
fn current_relation_calibration_and_committed_label_rejection_cpu() {
    relation_temperatures_case(burn::prelude::Device::ndarray(),|dir,device| {
        let bundle=diffusion_relation_extractor::train::checkpoint_bundle::load_bundle(dir,device).unwrap();
        let mut extractor=Extractor::new(bundle.config,bundle.model,bundle.tokenizer,device.clone()).unwrap();
        extractor.manifest=Some(bundle.manifest);
        extractor.calibration=diffusion_relation_extractor::eval::calibration::read_bundle(dir).unwrap();
        extractor
    });
}

fn relation_temperatures_case(device:burn::prelude::Device,
    load:impl Fn(&std::path::Path,&burn::prelude::Device)->Extractor) {
    let (tokenizer_files,tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).unwrap();
    let text_config = TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let ontology=OntologyConfig::new(vec!["NO_RELATION".into(),"fixture:works".into(),"fixture:other".into()],"NO_RELATION".into());
    let mut config = RelationExtractorConfig::for_tokenizer(text_config,ontology);
    config.guidance.energy_enabled=false;
    device.seed(391);
    let mut model=config.init(&device).unwrap();
    // A constant non-NO_RELATION head makes JSON score assertions non-vacuous.
    let labels=config.ontology.labels.len();
    let mut bias=vec![-1000.0f32;labels]; bias[1]=1000.0;
    output::set_output_biases(&mut model,&bias,&device);
    // Independent validation fixture: model odds 9 and empirical odds 3 imply T=2.
    let rows: Vec<_>=[0usize,0,0,1].into_iter().map(|label| CalibrationExample {
        split:"validation".into(),native_validation:true,namespace:"fixture".into(),language:"en".into(),script:"Latn".into(),source:"synthetic_validation_fixture".into(),
        field:CalibrationField::Relation,probabilities:vec![0.9,0.1],gold_labels:vec![label],
    }).collect();
    let dir=common::TempRoot::new("dre-calibrated-inference");
    save_bundle(&dir,&model,&config,&tokenizer_files,BundleState{phase:2,optimizer_steps:1}).unwrap();
    let calibration=Calibration::fit(&rows,model_sha256(&dir).unwrap(),diffusion_relation_extractor::eval::calibration::posterior_policy_sha256(&config),CalibrationConfig::default()).unwrap();
    write_bundle(&dir,&calibration,&calibration.report(&rows).unwrap()).unwrap();
    drop(model);
    let mut extractor=load(&dir,&device);
    let text=b"Alice founded Acme.";
    let entities=vec![EntityMentions {id:"alice".into(),mentions:vec![SpanInput {start_byte:0,end_byte:5}]},
        EntityMentions {id:"acme".into(),mentions:vec![SpanInput {start_byte:14,end_byte:18}]}];
    let extraction=extractor.extract("calibrated",text,&entities).unwrap();
    assert_eq!(extraction.output.relations.len(),2);
    assert_eq!(extraction.slots.len(),2);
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
    for temperature in &mut extractor.calibration.as_mut().unwrap().temperatures{temperature.temperature=1.25;}
    let temperature_only=extractor.extract("calibrated",text,&entities).unwrap();
    assert_eq!(serde_json::to_value(&temperature_only.output.relations).unwrap(),serde_json::to_value(&extraction.output.relations).unwrap(),
        "diagnostic relation temperatures cannot change learned output selection or raw scores");
    assert_eq!(temperature_only.slots.iter().map(|slot|slot.fact_probability).collect::<Vec<_>>(),
        extraction.slots.iter().map(|slot|slot.fact_probability).collect::<Vec<_>>());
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
    assert_eq!(changed.output.relations.len(),1,"a hard rule rejects the forbidden direction without relabeling the committed sample");
    assert!(changed.output.relations.iter().all(|relation|relation.predicate_id=="fixture:works"));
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
}

