//! Pinned mandatory ontology provenance and learned-output hard projection with energy on/off.
use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::{EntityMentions,Extractor,OntologyConfig,RelationExtractorConfig,SpanInput,TextConfig,fixture_tokenizer_config};
use dre_relations::factor_constraints::{OntologyConstraints,Rule};
use dre_text::SentencePieceTokenizer;
use sha2::{Digest,Sha256};

#[test]
fn guidance_pinned_rules_are_mandatory_and_snapshots_match_checksums() {
    let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/ontology_constraints");
    let manifest:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(root.join("manifest.json")).unwrap()).unwrap();
    for property in manifest["properties"].as_array().unwrap(){
        if property["status"]=="http_404_no_rules"{assert_eq!(property["property"],"P450");continue;}
        let raw=std::fs::read(root.join(property["file"].as_str().unwrap())).unwrap();
        assert_eq!(format!("{:x}",Sha256::digest(&raw)),property["sha256"].as_str().unwrap());
    }
    for namespace in ["sredfm","redfm","redocred","webred","klue"]{
        let raw=std::fs::read(root.join(format!("{namespace}.json"))).unwrap();
        assert_eq!(format!("{:x}",Sha256::digest(&raw)),manifest["outputs"][namespace].as_str().unwrap());
        let spec=OntologyConstraints::from_json(std::str::from_utf8(&raw).unwrap()).unwrap();
        assert!(spec.candidates.iter().all(|c|!c.active&&c.violations==0&&c.support>=1000&&c.opportunities>=100));
        for declaration in &spec.rules {
            let statement_id=declaration.id.split(':').next().unwrap();
            let property=statement_id.split('$').next().unwrap();
            let raw:serde_json::Value=serde_json::from_slice(&std::fs::read(root.join("wikidata").join(format!("{property}.json"))).unwrap()).unwrap();
            let statement=raw["entities"][property]["claims"]["P2302"].as_array().unwrap().iter().find(|s|s["id"]==statement_id).unwrap();
            let mandatory=statement["qualifiers"]["P2316"].as_array().is_some_and(|snaks|snaks.iter().any(|s|s["datavalue"]["value"]["id"]=="Q21502408"));
            assert_eq!(declaration.hard,mandatory);
            assert_ne!(statement["rank"],"deprecated");
            let exceptions=statement["qualifiers"]["P2303"].as_array().map(|v|v.iter().filter_map(|s|s["datavalue"]["value"]["id"].as_str()).map(String::from).collect::<Vec<_>>()).unwrap_or_default();
            assert_eq!(declaration.exceptions,exceptions);
            if matches!(declaration.rule,Rule::Antisymmetric{..}){assert_ne!(statement["mainsnak"]["datavalue"]["value"]["id"],"Q21510862");}
        }
        if namespace=="klue"{assert!(spec.rules.is_empty());}
    }
}

#[test]
fn exp004_mandatory_hard_projection_keeps_positive_facts_with_energy_on_or_off_gpu() {
    let (tokenizer,_)=SentencePieceTokenizer::load(&fixture_tokenizer_config()).unwrap();
    let text_config=TextConfig::new("fixture_unigram_4099.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size());
    let ontology=OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into());
    let mut config=RelationExtractorConfig::for_tokenizer(text_config,ontology);
    config.guidance.constraint_specs=vec![OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[{"id":"a-direction","hard":true,"source":"explicit test ontology","kind":"antisymmetric","label":"toy:a"}]}"#).unwrap()];
    let device=dre_core::gpu_device();device.seed(803);
    let mut model=config.init(&device).unwrap();
    model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros(model.denoiser.relation_head.weight.val().dims(),&device));
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,12.0,-4.0],&device)));
    model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros(model.fact_output_decider.output.weight.val().dims(),&device));
    model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::from_floats([8.0],&device)));
    model.duplicate_fact_detector.output.weight=Param::from_tensor(Tensor::zeros(model.duplicate_fact_detector.output.weight.val().dims(),&device));
    model.duplicate_fact_detector.output.bias=Some(Param::from_tensor(Tensor::from_floats([-8.0],&device)));
    model.refinement_decider.acceptance_output.weight=Param::from_tensor(Tensor::zeros(model.refinement_decider.acceptance_output.weight.val().dims(),&device));
    model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::from_floats([-8.0;8],&device)));
    model.refinement_decider.outcome_output.weight=Param::from_tensor(Tensor::zeros(model.refinement_decider.outcome_output.weight.val().dims(),&device));
    model.refinement_decider.outcome_output.bias=Some(Param::from_tensor(Tensor::zeros([12],&device)));
    model.energy.local.weight=Param::from_tensor(Tensor::zeros([512,3],&device));
    model.energy.local.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,-1.0,1.0],&device)));
    model.energy.interaction.weight=Param::from_tensor(Tensor::zeros([3,3],&device));
    let mut extractor=Extractor::new(config,model,tokenizer,device).unwrap();
    let mentions=vec![EntityMentions{id:"alice".into(),mentions:vec![SpanInput{start_byte:0,end_byte:5}]},
        EntityMentions{id:"acme".into(),mentions:vec![SpanInput{start_byte:6,end_byte:10}]}];
    for energy in [false,true]{
        extractor.config.guidance.energy_enabled=energy;
        let output=extractor.extract("toy","Alice Acme".as_bytes(),&mentions).unwrap();
        let positive=output.slots.iter().filter(|slot|slot.predicate_id=="toy:a").count();
        assert_eq!(positive,1);assert_eq!(output.output.relations.len(),2);
        assert!(!output.output.constraints[0].fallback);
        assert!(output.slots.iter().all(|slot|slot.emitted&&!slot.hard_constraint_repair));
        assert_eq!(output.energy_candidates,if energy{4}else{1});
        assert!(output.output.source_text_unchanged);assert!(output.step_checks.iter().all(|s|s.source_unchanged&&s.input_ids_unchanged));
        assert_eq!(output.average_refinement_steps,8.0);
    }
    extractor.model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::from_floats(
        [8.0,-8.0,-8.0,-8.0,-8.0,-8.0,-8.0,-8.0],&extractor.model.refinement_decider.acceptance_output.weight.val().device())));
    let retained=extractor.extract("retained","Alice Acme".as_bytes(),&mentions).unwrap();
    assert_eq!(retained.output.relations.len(),1,"mandatory antisymmetry may reject, not relabel, a retained fact");
    assert!(retained.slots.iter().all(|slot|slot.predicate_id=="toy:a"));
    assert_eq!(retained.slots.iter().filter(|slot|slot.emitted).count(),1);
    extractor.model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::from_floats(
        [-8.0;8],&extractor.model.refinement_decider.acceptance_output.weight.val().device())));
    extractor.config.guidance.energy_enabled=false;
    extractor.config.guidance.max_component_slots=1;
    let fallback=extractor.extract("dense","Alice Acme".as_bytes(),&mentions).unwrap();
    let json=serde_json::to_value(&fallback.output).unwrap();
    assert_eq!(json["constraints"][0]["fallback"],true);
    assert_eq!(json["constraints"][0]["components"][0]["status"],"fallback_size_limit");
}

#[test]
fn guidance_document_budget_preserves_legacy_decode_and_records_new_policy() {
    use diffusion_relation_extractor::config::GuidanceConfig;
    let config = GuidanceConfig::new();
    assert_eq!(config.max_assignments, 65_536);
    assert_eq!(config.max_total_assignments, Some(65_536));
    let mut legacy = serde_json::to_value(&config).unwrap();
    legacy.as_object_mut().unwrap().remove("max_total_assignments");
    legacy["max_assignments"] = serde_json::json!(1_000_000);
    let decoded: GuidanceConfig = serde_json::from_value(legacy).unwrap();
    assert_eq!(decoded.max_total_assignments, None);
    assert_eq!(decoded.max_assignments, 1_000_000);
}
