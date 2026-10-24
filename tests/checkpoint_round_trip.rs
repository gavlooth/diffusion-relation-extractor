//! `checkpoint_round_trip` (PLAN §7, M5): train the synthetic diagnostic model and save/load its bundle.
//! (1) every spec §8.3 artifact is present: config (dimensions, ontology version and label order,
//!     commitment/proposal policies, optimizer, seeds), the exact tokenizer model with matching
//!     checksums, Burnpack weights, manifest checksums;
//! (2) the loaded tokenizer gives identical ids and every loaded parameter equals the trained one bit for bit;
//! (3) outputs match under PLAN §8.1: in-process from the reloaded bundle, and in a fresh process (the `extract`
//!     binary on the bundle), against the in-memory trained model.

use super::common;
use std::path::Path;
use std::process::Command;

use burn::config::config_to_json;
use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::*;
use diffusion_relation_extractor::train::checkpoint_bundle::{CONFIG_FILE, MANIFEST_FILE, TOKENIZER_CONFIG_FILE, WEIGHTS_FILE};
use diffusion_relation_extractor::train::synthetic::generate_corpus;
use diffusion_relation_extractor::{
    EntityMentions, EntityMentionsFile, Extractor, OntologyConfig, Phase, SpanInput, TrainOptions,
    fixture_tokenizer_config, load_bundle, train,
};
use dre_core::gpu_device;
use dre_text::source::{sha256, sha256_hex};
use dre_text::{SentencePieceTokenizer, SourceText, normalize_nfc};

#[derive(Default)]
struct Collect {
    path: Vec<String>,
    values: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl ModuleVisitor for Collect {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        let shape = tensor.dims().to_vec();
        let values = tensor.into_data().try_to_vec_as::<f32>().expect("float parameter");
        self.values.push((self.path.join("."), shape, values));
    }
}

fn parameters<M: Module>(module: &M) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut collect = Collect::default();
    module.visit(&mut collect);
    collect.values
}

/// PLAN §8.1 elementwise rule with the default scale (`s₀ = rms(ref)`); prints the required error report.
fn assert_close(name: &str, got: &[f32], reference: &[f32]) {
    assert_eq!(got.len(), reference.len(), "{name}: length");
    let rms = (reference.iter().map(|&r| f64::from(r).powi(2)).sum::<f64>() / reference.len().max(1) as f64).sqrt();
    let (rtol, atol) = (1e-4, 1e-5 * rms);
    let mut ratios = Vec::with_capacity(got.len());
    let (mut max_abs, mut max_rel) = (0.0f64, None::<f64>);
    for (&x, &r) in got.iter().zip(reference) {
        let (x, r) = (f64::from(x), f64::from(r));
        let error = (x - r).abs();
        max_abs = max_abs.max(error);
        if r.abs() > atol {
            max_rel = Some(max_rel.unwrap_or(0.0).max(error / r.abs()));
        }
        ratios.push(error / (atol + rtol * r.abs()));
    }
    ratios.sort_by(f64::total_cmp);
    let at = |q: f64| ratios[((ratios.len() - 1) as f64 * q).round() as usize];
    println!(
        "{name}: max abs {max_abs:.3e}, max rel {}, ratio p50 {:.3e} p99 {:.3e}",
        max_rel.map_or("none: all |ref| <= atol".to_string(), |v| format!("{v:.3e}")),
        at(0.5),
        at(0.99)
    );
    assert!(ratios.iter().all(|&ratio| ratio <= 1.0), "{name}: outside |x - ref| <= atol + rtol|ref|");
}

fn distributions(slots: &[diffusion_relation_extractor::extract::SlotReport]) -> Vec<f32> {
    slots.iter().flat_map(|slot| slot.distribution.iter().copied()).collect()
}

fn run_extract(bundle: &Path, input: &Path, entities: &Path, report: &Path) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_extract"))
        .args(["--bundle", bundle.to_str().unwrap(), "--input", input.to_str().unwrap()])
        .args(["--entities", entities.to_str().unwrap(), "--report", report.to_str().unwrap()])
        .args(["--source-id", "roundtrip"])
        .output()
        .expect("extract runs");
    assert!(output.status.success(), "extract failed: {}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).expect("extract prints JSON")
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn checkpoint_round_trip() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let root = common::TempRoot::new("dre-checkpoint-round-trip");
    let bundle_dir = root.join("bundle");
    let options = TrainOptions {
        phase: Phase::Baseline,
        steps: 4,
        batch: 2,
        max_tokens: 64,
        pack_documents: None,
        packed_row_tokens: None,
        output: root.join("phase1"),
        init: None,
        tokenizer: fixture_tokenizer_config(),
        warmup_steps: 1,
        eval_interval: 0,
        train_documents: Some(32),
        heldout_documents: Some(4),
        learning_rate: None,
        lngram_tables_reference_rule: false,
        verbose: false,
        export_heldout: 0,
    };
    train(&options).expect("baseline training writes a bundle");
    let report=train(&TrainOptions {phase:Phase::Denoiser,steps:1,init:Some(options.output.clone()),
        output:bundle_dir.clone(),..options}).expect("denoiser training writes a deployable bundle");
    let trained = report.model.valid();

    // (1) Artifacts.
    let fixture = fixture_tokenizer_config();
    let (tokenizer, tokenizer_config) = SentencePieceTokenizer::load(&fixture).expect("fixture tokenizer");
    let fixture_model_bytes =
        std::fs::read(fixture.parent().unwrap().join(&tokenizer_config.model_file)).expect("fixture model");
    for file in [CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_CONFIG_FILE, MANIFEST_FILE, tokenizer_config.model_file.as_str()] {
        assert!(bundle_dir.join(file).is_file(), "{file} missing from the bundle");
    }
    let copied_model = std::fs::read(bundle_dir.join(&tokenizer_config.model_file)).expect("model copy");
    assert_eq!(copied_model, fixture_model_bytes, "the bundle holds the exact tokenizer model");
    assert_eq!(sha256_hex(&sha256(&copied_model)), tokenizer_config.model_sha256);

    let bundle = load_bundle(&bundle_dir, &gpu_device()).expect("bundle loads");
    assert_eq!(config_to_json(&bundle.config), config_to_json(&report.config), "config round trip");
    assert_eq!(bundle.config.ontology.labels, OntologyConfig::synthetic().labels, "label order");
    assert_eq!(bundle.config.ontology.version, "synthetic-v1");
    assert_eq!(bundle.config.text.tokenizer_model_sha256, tokenizer_config.model_sha256);
    assert_eq!(bundle.config.train.denoiser.no_relation_weight, 0.25);
    assert_eq!(bundle.config.train.denoiser.evidence_loss_weight, 1.0);
    assert_eq!(bundle.config.denoiser.refinement_steps, 8);
    assert_eq!(bundle.config.learned_output_policy,"learned_output_heads_v6");
    assert_eq!(bundle.config.model,diffusion_relation_extractor::config::DIAGNOSTIC_MODEL);
    assert_eq!(bundle.config.denoiser.circuit_states,64);
    assert_eq!(bundle.config.train.joint_weighting_policy,"a5_uniform_round_joint_nll_v1");
    assert_eq!(bundle.config.train.commitment_threshold,0.05);
    assert_eq!(bundle.config.train.model_seed, report.config.train.model_seed);
    assert!(bundle.config.text.alignment_code_version.starts_with("dre-text "));
    assert_eq!(bundle.manifest.phase, 2);
    assert_eq!(bundle.manifest.optimizer_steps, 1);
    assert_eq!(bundle.manifest.files.len(), 4, "every bundle file has a checksum");
    assert_eq!(bundle.tokenizer.vocab_sha256_hex(), tokenizer_config.vocab_sha256);

    // (2) Identical tokenizer ids and parameters.
    let probe = SourceText::new("Alice Mercer founded Acme Robotics. 王晓明在星河科技工作。 وُلد سامي الحداد Cafe\u{301} 🙂");
    let ids = |tokenizer: &SentencePieceTokenizer| tokenizer.encode(&normalize_nfc(&probe)).expect("encodes").ids().to_vec();
    assert_eq!(ids(&bundle.tokenizer), ids(&tokenizer), "identical tokenizer ids");
    let before = parameters(&trained);
    let after = parameters(&bundle.model);
    assert_eq!(before.len(), after.len(), "parameter count");
    for ((path, shape, values), (loaded_path, loaded_shape, loaded)) in before.iter().zip(&after) {
        assert_eq!((path, shape), (loaded_path, loaded_shape));
        assert!(values.iter().zip(loaded).all(|(a, b)| a.to_bits() == b.to_bits()), "{path} differs after reload");
    }
    println!("{} parameter tensors identical after reload", before.len());

    // (3) Outputs: in-memory trained model vs reloaded bundle, in-process and in a fresh process.
    let example = generate_corpus("roundtrip", 31, 1, 128, &tokenizer, &bundle.config.ontology)
        .expect("document")
        .remove(0);
    let entities: Vec<EntityMentions> = example
        .document
        .entities
        .iter()
        .enumerate()
        .map(|(index, entity)| EntityMentions {
            id: format!("e{}", index + 1),
            mentions: entity.mentions.iter().map(|span| SpanInput { start_byte: span.start(), end_byte: span.end() }).collect(),
        })
        .collect();
    let text_raw = example.document.text.as_bytes();
    let original = Extractor::new(report.config.clone(), trained, tokenizer, gpu_device()).expect("extractor");
    let expected = original.extract("roundtrip", text_raw, &entities).expect("extraction");
    let reloaded = Extractor::from_bundle(&bundle_dir).expect("extractor from bundle");
    let in_process = reloaded.extract("roundtrip", text_raw, &entities).expect("extraction");
    assert_close("in-process reload Z_rel", &distributions(&in_process.slots), &distributions(&expected.slots));

    let input = root.join("document.txt");
    let entities_path = root.join("entities.json");
    let report_path = root.join("report.json");
    std::fs::write(&input, text_raw).expect("write input");
    let file = EntityMentionsFile { entities: entities.clone() };
    std::fs::write(&entities_path, serde_json::to_string(&file).unwrap()).expect("write entities");
    let fresh_output = run_extract(&bundle_dir, &input, &entities_path, &report_path);
    let fresh_report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report_path).expect("report")).expect("report JSON");
    let fresh: Vec<f32> = fresh_report["slots"]
        .as_array()
        .expect("slots")
        .iter()
        .flat_map(|slot| slot["distribution"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap() as f32).collect::<Vec<_>>())
        .collect();
    assert_close("fresh-process reload Z_rel", &fresh, &distributions(&expected.slots));
    assert_eq!(fresh_output["source_text_unchanged"], serde_json::Value::Bool(true));
    let labels: Vec<&str> = expected.slots.iter().map(|slot| slot.predicate_id.as_str()).collect();
    let fresh_labels: Vec<&str> =
        fresh_report["slots"].as_array().unwrap().iter().map(|slot| slot["predicate_id"].as_str().unwrap()).collect();
    assert_eq!(fresh_labels, labels, "same decoded labels in a fresh process");
}
