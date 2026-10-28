//! A native bundle and the actual `extract` CLI consume mixed-script raw UTF-8 and provided
//! byte-offset mentions. File/stdin parity, phase-1 refusal, selected source spans, evidence,
//! every executed round's source checks and missing-mention rejection are consumer assertions.

use super::{common, native_bundle, output};
use std::collections::HashSet;
use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;

const DOCUMENT: &str = "Maria Lindqvist founded Bluefin Labs after leaving university. Bluefin Labs has its headquarters \
in Ravenport. Ο Νίκος Παππάς εργάζεται στην εταιρεία Αλφανέτ. 李建国出生于临川。 \
राहुल वर्मा का जन्म सोनपुर शहर में हुआ। Иван Петров посетил город Березань. وُلد خالد منصور في مدينة تل السنابل. 🙂";

const ENTITIES: [(&str, &str); 12] = [
    ("maria", "Maria Lindqvist"),
    ("bluefin", "Bluefin Labs"),
    ("ravenport", "Ravenport"),
    ("nikos", "Νίκος Παππάς"),
    ("alfanet", "Αλφανέτ"),
    ("li", "李建国"),
    ("linchuan", "临川"),
    ("rahul", "राहुल वर्मा"),
    ("sonpur", "सोनपुर"),
    ("ivan", "Иван Петров"),
    ("khalid", "خالد منصور"),
    ("tell", "تل السنابل"),
];

fn entities_json() -> (String, Vec<(String, Vec<(usize, usize)>)>) {
    let mut expected = Vec::new();
    let entities: Vec<Value> = ENTITIES
        .iter()
        .map(|&(id, surface)| {
            let mentions: Vec<(usize, usize)> =
                DOCUMENT.match_indices(surface).map(|(start, _)| (start, start + surface.len())).collect();
            assert!(!mentions.is_empty(), "{surface} occurs in the document");
            expected.push((id.to_string(), mentions.clone()));
            serde_json::json!({
                "id": id,
                "mentions": mentions.iter().map(|&(s, e)| serde_json::json!({"start_byte": s, "end_byte": e})).collect::<Vec<_>>(),
            })
        })
        .collect();
    (serde_json::json!({ "entities": entities }).to_string(), expected)
}

fn span(value: &Value) -> (usize, usize) {
    (value["start_byte"].as_u64().unwrap() as usize, value["end_byte"].as_u64().unwrap() as usize)
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn cli_end_to_end() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let root = common::TempRoot::new("dre-cli-end-to-end");
    let bundle = root.join("bundle");
    let input = root.join("mixed.txt");
    let entities_path = root.join("entities.json");
    let report_path = root.join("report.json");
    let (entities, expected) = entities_json();
    std::fs::write(&input, DOCUMENT).unwrap();
    std::fs::write(&entities_path, &entities).unwrap();
    use diffusion_relation_extractor::train::checkpoint_bundle::{BundleState, save_bundle};
    let (config,files,_) = native_bundle::fixture();
    let maximum_rounds = config.schedule().steps;
    let device = dre_core::gpu_device();device.seed(2810);
    let mut model = config.init(&device).expect("native model");
    save_bundle(&bundle,&model,&config,&files,BundleState {phase:1,optimizer_steps:0}).unwrap();
    let refused = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap()])
        .args(["--entities", entities_path.to_str().unwrap(), "--mode", "provided_entities"])
        .output().expect("extract runs");
    assert!(!refused.status.success(),"phase-1 bundles are not deployable");
    // A controlled native head fixture must emit facts to exercise real CLI span grounding.
    let mut bias = vec![-4.0;config.ontology.labels.len()];
    bias[config.no_relation_label()] = 0.0;bias[1] = 8.0;
    output::set_output_biases(&mut model,&bias,&device);
    let bundle = root.join("emitting");
    save_bundle(&bundle,&model,&config,&files,BundleState {phase:2,optimizer_steps:0}).unwrap();
    drop(model);


    let output = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap()])
        .args(["--entities", entities_path.to_str().unwrap(), "--report", report_path.to_str().unwrap()])
        .args(["--mode", "provided_entities"])
        .output()
        .expect("extract runs");
    assert!(output.status.success(), "extract failed: {}", String::from_utf8_lossy(&output.stderr));
    let json: Value = serde_json::from_slice(&output.stdout).expect("stdout is JSON");
    println!("{}", String::from_utf8_lossy(&output.stdout));

    assert_eq!(json["source_id"], "mixed");
    assert_eq!(json["source_text_unchanged"], Value::Bool(true));
    assert_eq!(json["calibration_status"],"uncalibrated_fact_head");
    let output_entities = json["entities"].as_array().expect("entities");
    assert_eq!(output_entities.len(), expected.len());
    let mut ids = HashSet::new();
    for (entity, (id, mentions)) in output_entities.iter().zip(&expected) {
        assert_eq!(entity["id"], id.as_str());
        assert!(mentions.contains(&span(&entity["span"])), "{id}: selected alias is a supplied source mention");
        let actual:Vec<_>=entity["mentions"].as_array().expect("every group exposes member spans").iter().map(span).collect();
        assert_eq!(&actual,mentions,"provided entity groups and aliases remain fixed");
        ids.insert(id.clone());
    }
    let labels = ["FOUNDED", "BORN_IN", "WORKS_FOR", "LOCATED_IN"];
    let relations = json["relations"].as_array().expect("relations");
    assert!(!relations.is_empty(), "the fixed positive head must exercise CLI relation grounding");
    for relation in relations {
        let subject = relation["subject_entity_id"].as_str().unwrap();
        let object = relation["object_entity_id"].as_str().unwrap();
        assert!(ids.contains(subject) && ids.contains(object) && subject != object, "{relation}");
        assert!(labels.contains(&relation["predicate_id"].as_str().unwrap()), "{relation}");
        assert!(relation.get("confidence").is_none(), "uncalibrated bundles must not label raw scores calibrated");
        let fact_probability=relation["fact_probability"].as_f64().expect("raw learned fact score");
        assert!((0.5..=1.0).contains(&fact_probability));
        for (id,field) in [(subject,"subject_span"),(object,"object_span")]{
            let selected=span(&relation[field]);
            let supplied=&expected.iter().find(|(entity,_)|entity==id).unwrap().1;
            assert!(supplied.contains(&selected),"fact endpoints must be selected source mentions, not just group IDs");
            assert!(DOCUMENT.get(selected.0..selected.1).is_some());
        }
        let raw_score = relation["raw_score"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&raw_score));
        assert_eq!(relation["fields_resolved_from_masks"], serde_json::json!(["predicate", "evidence"]));
        let evidence = relation["evidence"].as_array().unwrap();
        assert_eq!(evidence.len(), 1, "one evidence span per relation");
        let (start, end) = span(&evidence[0]);
        assert!(start < end && DOCUMENT.get(start..end).is_some(), "evidence [{start},{end}) slices the source");
    }

    let report: Value = serde_json::from_str(&std::fs::read_to_string(&report_path).unwrap()).unwrap();
    let checks = report["step_checks"].as_array().expect("step checks");
    assert!(!checks.is_empty() && checks.len() <= maximum_rounds,"one source check per actual native call");
    for (index,check) in checks.iter().enumerate() {
        assert_eq!(check["step"],index+1,"source checks follow executed calls");
        assert_eq!(check["source_unchanged"], Value::Bool(true));
        assert_eq!(check["input_ids_unchanged"], Value::Bool(true));
    }
    let n = expected.len();
    assert_eq!(report["slots"].as_array().unwrap().len() as u64+report["output_diagnostics"]["retained_no_relation"].as_u64().unwrap(),(n*(n-1)) as u64);
    let refinement=&report["refinement"];
    assert_eq!(refinement["slots"],n*(n-1));
    let rounds=refinement["rounds"].as_array().unwrap();
    assert_eq!(rounds.len(),checks.len(),"checks and diagnostics describe the same calls");
    let executed:u64=rounds.iter().map(|round|round["executed_slots"].as_u64().unwrap()).sum();
    let mean=executed as f64/(n*(n-1)) as f64;
    assert!(mean>0.0&&mean<=maximum_rounds as f64);
    assert!((refinement["mean_executed_rounds"].as_f64().unwrap()-mean).abs()<1e-12);
    for round in rounds {
        for field in 1..5{
            assert_eq!(round["eligible"][field],0,"supplied boundaries are never commitment candidates");
            assert!(round["commitment_rate"][field].is_null());
        }
    }

    // stdin gives the same JSON (source id "stdin" aside).
    let mut child = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--entities", entities_path.to_str().unwrap()])
        .args(["--source-id", "mixed"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("extract runs");
    child.stdin.take().unwrap().write_all(DOCUMENT.as_bytes()).unwrap();
    let piped = child.wait_with_output().expect("extract finishes");
    assert!(piped.status.success());
    let piped_json: Value = serde_json::from_slice(&piped.stdout).unwrap();
    assert_eq!(piped_json["entities"], json["entities"]);
    assert_eq!(piped_json["relations"],json["relations"],"file/stdin preserve labels and exact grounded spans");

    // Explicit provided-entity mode still requires mentions, while proposed mode may omit them.
    let refused = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap(), "--mode", "provided_entities"])
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(1));
}
