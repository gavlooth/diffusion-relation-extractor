//! `cli_end_to_end` (PLAN §7, M12; spec §9): the `train` binary writes a bundle, then the `extract` binary turns a
//! mixed-script raw UTF-8 document plus provided entity mentions (raw byte offsets) into spec §9 JSON. The JSON is
//! grounded: entity spans are the provided ones, every relation points at provided entity ids with an ontology
//! label other than `NO_RELATION`, every evidence span slices the original bytes on character boundaries, and
//! `source_text_unchanged` is true. The verification report shows the source and token ids unchanged after each
//! of the eight learned-refinement rounds. File and stdin input give the same JSON;
//! explicit provided-entity mode requires mentions.
//!
//! Full-source boundary-query extraction has its own `pointer_modes` acceptance test. Long-document
//! reconciliation (PLAN D5 / M11) is outside this regression.

mod common;
#[path = "common/output.rs"]
mod output;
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
    let status = Command::new(env!("CARGO_BIN_EXE_train"))
        .args(["--phase", "1", "--steps", "3", "--batch", "2", "--max-tokens", "64", "--warmup", "1"])
        .args(["--train-documents", "32", "--heldout-documents", "4", "--eval-interval", "0", "--quiet"])
        .args(["--output", bundle.to_str().unwrap()])
        .status()
        .expect("train runs");
    assert!(status.success(), "train failed");
    let refused = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap()])
        .args(["--entities", entities_path.to_str().unwrap(), "--mode", "provided_entities"])
        .output().expect("extract runs");
    assert!(!refused.status.success(),"phase-1 bundles are not deployable");
    let phase2 = root.join("phase2");
    let status = Command::new(env!("CARGO_BIN_EXE_train"))
        .args(["--phase","2","--steps","1","--batch","1","--max-tokens","64","--warmup","1"])
        .args(["--train-documents","32","--heldout-documents","4","--eval-interval","0","--quiet"])
        .args(["--init",bundle.to_str().unwrap(),"--output",phase2.to_str().unwrap()])
        .status().expect("phase-2 train runs");
    assert!(status.success());
    // Keep the trained bundle, but make the CLI grounding fixture emit positive facts.
    let device = dre_core::gpu_device();
    let mut trained = diffusion_relation_extractor::load_bundle(&phase2, &device).unwrap();
    trained.config.guidance.energy_enabled = false;
    let mut bias = vec![-4.0; trained.config.ontology.labels.len()];
    bias[trained.config.no_relation_label()] = 0.0;
    bias[1] = 8.0;
    output::set_output_biases(&mut trained.model, &bias, &device);
    let bundle = root.join("emitting");
    use diffusion_relation_extractor::train::checkpoint_bundle::{BundleState, save_bundle};
    save_bundle(&bundle, &trained.model, &trained.config, &trained.tokenizer_files,
        BundleState { phase: 2, optimizer_steps: trained.manifest.optimizer_steps }).unwrap();
    drop(trained);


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
        assert_eq!(span(&entity["span"]), mentions[0], "{id}: first mention as provided");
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
    assert_eq!(checks.len(),8,"retention never skips a real denoiser call");
    for check in checks {
        assert_eq!(check["source_unchanged"], Value::Bool(true));
        assert_eq!(check["input_ids_unchanged"], Value::Bool(true));
    }
    let n = expected.len();
    assert_eq!(report["slots"].as_array().unwrap().len() as u64+report["output_diagnostics"]["retained_no_relation"].as_u64().unwrap(),(n*(n-1)) as u64);
    let refinement=&report["refinement"];
    assert_eq!(refinement["slots"],n*(n-1));
    assert_eq!(refinement["mean_executed_rounds"],8.0);
    assert_eq!(refinement["rounds"].as_array().unwrap().len(),8);
    for round in refinement["rounds"].as_array().unwrap(){
        for field in 1..5{
            assert_eq!(round["eligible"][field],0,"provided boundaries are never eligible for remasking");
            assert!(round["remask_rate"][field].is_null());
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
    assert_eq!(piped_json["relations"].as_array().unwrap().len(), json["relations"].as_array().unwrap().len());

    // Explicit provided-entity mode still requires mentions, while proposed mode may omit them.
    let refused = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap(), "--mode", "provided_entities"])
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(1));
}
