//! Count the actual native v10 model supplied by a config or checkpoint bundle, on the CPU only.
//!
//! ```sh
//! cargo run --release --features cpu --bin param_count -- --config /path/to/config.json
//! cargo run --release --features cpu --bin param_count -- --bundle /path/to/latest --json
//! ```
//!
//! Both modes construct the supplied twenty-block, ten-round model, including its recorded ontology and
//! mention head. Bundle mode compares every saved name, shape and dtype with that constructor and reports
//! the saved parameter IDs (decimal strings in JSON, without floating-point precision loss). It reads
//! Burnpack metadata, not tensor payloads, and does not verify bundle checksums or load weights. Config
//! mode reports fresh constructor IDs, not checkpoint identities.

use std::{collections::BTreeSet, env, io::{self, Write}, path::PathBuf};

use burn::module::Module;
use burn::prelude::Device;
use burn::store::{ModuleSnapshot, burn_pack::{Reader, Tensor as PackedTensor}};
use burn::tensor::DType;
use diffusion_relation_extractor::{RelationExtractor, RelationExtractorConfig};
use diffusion_relation_extractor::model::ParameterInventory;
use dre_relations::mention_head::MentionHeadConfig;
use serde::Serialize;

const USAGE: &str = "param_count (--config PATH | --bundle DIR) [--json]\n\
    Requires --features cpu. Constructs native v10 on the CPU only; no GPU or forward pass.\n\
    --bundle reports saved IDs after matching constructor metadata; no weight load/checksum verification.\n\
    --config reports fresh constructor IDs. --json writes the full parameter inventory to stdout.";

#[derive(Debug, Serialize)]
#[serde(tag = "kind", content = "path", rename_all = "snake_case")]
enum Source {
    Config(PathBuf),
    Bundle(PathBuf),
}

struct Options {
    source: Source,
    json: bool,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
    let mut args = args;
    let mut source = None;
    let mut json = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--json" => json = true,
            "--config" | "--bundle" => {
                if source.is_some() {
                    return Err("supply exactly one --config PATH or --bundle DIR".into());
                }
                let path = PathBuf::from(args.next().ok_or_else(|| format!("missing value for {flag}"))?);
                source = Some(if flag == "--config" { Source::Config(path) } else { Source::Bundle(path) });
            }
            _ => return Err(format!("unknown argument {flag}\n{USAGE}")),
        }
    }
    Ok(Some(Options { source: source.ok_or_else(|| format!("an explicit native config or bundle is required\n{USAGE}"))?, json }))
}

fn native_config(text: &str) -> Result<RelationExtractorConfig, String> {
    let config = RelationExtractorConfig::from_bundle_json(text)?;
    if !config.is_a5() {
        return Err("param_count requires native v10 with twenty encoder blocks, ten refinement rounds and its recorded mention head; diagnostic models are not counted".into());
    }
    Ok(config)
}

#[derive(Debug, Serialize)]
struct Parameter {
    name: String,
    shape: Vec<usize>,
    dtype: DType,
    param_id: String,
    elements: usize,
}

fn parameters(tensors: Vec<PackedTensor>) -> Result<Vec<Parameter>, String> {
    let mut ids = BTreeSet::new();
    let mut parameters = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        let param_id = tensor.param_id.ok_or_else(|| format!("parameter has no ID: {}", tensor.name))?;
        if !ids.insert(param_id) {
            return Err(format!("duplicate parameter ID {param_id}: {}", tensor.name));
        }
        let elements = tensor.shape.iter().try_fold(1usize, |size, &dimension| size.checked_mul(dimension))
            .ok_or_else(|| format!("parameter size overflows: {}", tensor.name))?;
        parameters.push(Parameter { name: tensor.name, shape: tensor.shape.to_vec(), dtype: tensor.dtype, param_id: param_id.to_string(), elements });
    }
    parameters.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    if parameters.windows(2).any(|pair| pair[0].name == pair[1].name) {
        return Err("duplicate parameter name".into());
    }
    Ok(parameters)
}

fn match_constructor(saved: &[Parameter], constructed: &[Parameter]) -> Result<(), String> {
    if saved.len() != constructed.len() {
        return Err(format!("bundle has {} parameter tensors; native constructor has {}", saved.len(), constructed.len()));
    }
    for (saved, expected) in saved.iter().zip(constructed) {
        if saved.name != expected.name || saved.shape != expected.shape || saved.dtype != expected.dtype {
            return Err(format!("bundle parameter {} {:?} {:?} differs from constructor {} {:?} {:?}",
                saved.name, saved.shape, saved.dtype, expected.name, expected.shape, expected.dtype));
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct Report<'a> {
    schema: u32,
    source: &'a Source,
    model: &'a str,
    learned_output_policy: &'a str,
    mixer_policy: &'a str,
    encoder_blocks: usize,
    refinement_steps: usize,
    max_refinement_steps: usize,
    vocabulary_size: usize,
    ontology_labels: usize,
    mention_head: &'a MentionHeadConfig,
    parameter_id_source: &'static str,
    parameter_tensors: usize,
    parameter_elements: usize,
    components: ParameterInventory,
    parameters: Vec<Parameter>,
}

fn row(name: &str, count: usize) {
    println!("| {name} | {count} |");
}

fn relation_rows(model: &RelationExtractor) {
    let pairs = &model.pairs;
    row("pair encoder (mention/entity pooling, pair features)", pairs.num_params());
    row("baseline head (phase 1)", model.baseline.num_params());
    row("graph energy (local, pair and soft-rule coefficients)", model.energy.num_params());
    let denoiser = &model.denoiser;
    row(
        "denoiser: evidence value/key projections",
        denoiser.evidence_source.num_params()
            + denoiser.evidence_start_key.num_params()
            + denoiser.evidence_end_key.num_params(),
    );
    row(
        "denoiser: label and mask embeddings",
        denoiser.relation_labels.num_params()
            + denoiser.relation_mask.num_params()
            + denoiser.evidence_start_mask.num_params()
            + denoiser.evidence_end_mask.num_params(),
    );
    row(
        "denoiser: field projections W_f",
        denoiser.relation_field.num_params()
            + denoiser.subject_field.num_params()
            + denoiser.object_field.num_params()
            + denoiser.evidence_start_field.num_params()
            + denoiser.evidence_end_field.num_params(),
    );
    row("denoiser: step embedding + query norm", denoiser.step_embedding.num_params() + denoiser.query_norm.num_params());
    row("denoiser: SparseGlobalAttention1 (early bank, Q/K/V/O)", denoiser.sparse_global_attention_1.num_params());
    row("denoiser: graph mixer", denoiser.graph.num_params());
    row("denoiser: SparseGlobalAttention2 (final bank, Q/K/V/O)", denoiser.sparse_global_attention_2.num_params());
    row(
        "denoiser: relation and evidence heads",
        denoiser.head_norm.num_params()
            + denoiser.relation_head.num_params()
            + denoiser.evidence_start_query.num_params()
            + denoiser.evidence_end_query.num_params(),
    );
    row("denoiser: joint annotation circuit",denoiser.joint_circuit.num_params());
    row("denoiser total", denoiser.num_params());
    let boundary=model.boundary_pair_scorer.num_params();
    let fact=model.fact_output_decider.num_params();
    let duplicate=model.duplicate_fact_detector.num_params();
    let linker=model.same_entity_linker.num_params();
    row("learned boundary pair scorer",boundary);
    row("learned fact output decider",fact);
    row("learned duplicate fact detector",duplicate);
    row("learned same-entity linker",linker);
    row("learned mention selection",model.mention_selection.num_params());
    row("learned output-group selection",model.output_selection.num_params());
    row("learned output modules total",model.parameter_inventory().learned_output_total);
    if let Some(head)=&model.mention_head {row("query-independent mention head",head.num_params());}
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Some(options) = parse(env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    let config_path = match &options.source {
        Source::Config(path) => path.clone(),
        Source::Bundle(dir) => dir.join("config.json"),
    };
    let text = std::fs::read_to_string(&config_path)
        .map_err(|error| format!("{}: {error}", config_path.display()))?;
    let config = native_config(&text).map_err(|error| format!("{}: {error}", config_path.display()))?;
    let device = Device::flex();
    let model = config.init(&device)?;
    let constructed = parameters(model.collect(None, None, false))?;
    let (parameters, parameter_id_source) = match &options.source {
        Source::Config(_) => (constructed, "fresh_constructor"),
        Source::Bundle(dir) => {
            let saved = parameters(Reader::from_file_exact(dir.join("model.bpk"))?.into_tensors()?)?;
            match_constructor(&saved, &constructed)?;
            (saved, "saved_bundle")
        }
    };
    let parameter_elements = parameters.iter().try_fold(0usize, |total, parameter| total.checked_add(parameter.elements))
        .ok_or("total parameter count overflows")?;
    let components = model.parameter_inventory();
    if parameter_elements != components.total {
        return Err(format!("record parameter total {parameter_elements} differs from model total {}", components.total).into());
    }
    let report = Report {
        schema: 1,
        source: &options.source,
        model: &config.model,
        learned_output_policy: &config.learned_output_policy,
        mixer_policy: &config.mixer_policy,
        encoder_blocks: model.encoder.backbone.stages.len(),
        refinement_steps: config.denoiser.refinement_steps,
        max_refinement_steps: config.denoiser.max_refinement_steps,
        vocabulary_size: config.text.vocab_size,
        ontology_labels: config.ontology.labels.len(),
        mention_head: config.mention_head.as_ref().expect("native configuration validated"),
        parameter_id_source,
        parameter_tensors: parameters.len(),
        parameter_elements,
        components,
        parameters,
    };
    if options.json {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, &report)?;
        writeln!(stdout)?;
    } else {
        println!("Model: {}", report.model);
        println!("Policies: {}, {}.", report.learned_output_policy, report.mixer_policy);
        println!("CPU constructor: {} encoder blocks, {} refinement rounds, V = {}, R = {}.",
            report.encoder_blocks, report.refinement_steps, report.vocabulary_size, report.ontology_labels);
        println!("Parameter tensors: {}; ID source: {}.", report.parameter_tensors, report.parameter_id_source);
        println!("Counts include every serialized parameter, not just forward-consumed parameters.");
        if matches!(&options.source, Source::Bundle(_)) {
            println!("Saved names/shapes/dtypes match the constructor; weights and checksums were not loaded/verified.");
        }
        println!("\nEncoder breakdown:\n\n```text\n{}```\n", model.encoder.parameter_counts());
        println!("| component | parameters |\n|---|---:|");
        row("encoder total", report.components.encoder);
        row("  of which Lngram n-gram tables", lngram_table_count(&model));
        relation_rows(&model);
        row("**model total**", report.parameter_elements);
    }
    Ok(())
}

fn lngram_table_count(model: &RelationExtractor) -> usize {
    model
        .encoder
        .backbone
        .stages
        .iter()
        .filter_map(|stage| match &stage.operator {
            dre_encoder::StageOperator::Lngram(lngram) => Some(lngram.tables.iter().map(|t| t.num_params()).sum::<usize>()),
            _ => None,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use diffusion_relation_extractor::{OntologyConfig, TextConfig};

    #[test]
    fn parameter_counter_rejects_diagnostic_config() {
        let diagnostic = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(), "0".repeat(64), 32), OntologyConfig::synthetic());
        let diagnostic_json = serde_json::to_string(&diagnostic).unwrap();
        assert!(native_config(&diagnostic_json).is_err());
    }
}
