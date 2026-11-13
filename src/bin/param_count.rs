//! Parameter counts of the spec-dimension model (spec §12.1 replaced by actual counts, PLAN M8).
//!
//! ```sh
//! cargo run --release --bin param_count
//! ```
//!
//! Prints the encoder breakdown and the relation modules at the spec vocabulary (`V = 131072`) and at the
//! fixture tokenizer's vocabulary (`V = 4099`, the model trained by `train`). Parameters are counted from their
//! declared shapes; nothing is allocated on the GPU.

use burn::module::Module;
use burn::prelude::Device;
use diffusion_relation_extractor::{OntologyConfig, RelationExtractor, RelationExtractorConfig, TextConfig};

fn row(name: &str, count: usize) {
    println!("| {name} | {count} |");
}

fn relation_rows(model: &RelationExtractor) {
    let inventory=model.parameter_inventory();
    row("residual encoder bank projection",inventory.encoder_bank_projection);
    row("relation definition projection",inventory.relation_definition_projection);
    row("whole-triplet denoiser",inventory.denoiser);
    row("  of which weighted shared-root Codpula",inventory.joint_circuit);
    row("terminal duplicate detector",inventory.duplicate_fact_detector);
    row("terminal same-entity linker",inventory.same_entity_linker);
}

fn main() {
    let device = Device::default();
    println!("K64 semantic circuit at H=512 (parameter count independent of relation inventory): {} parameters.",
        dre_relations::joint_circuit::JointCircuitConfig::new(512).with_states(64).init(&device).num_params());
    for (title, vocab) in [("spec vocabulary V = 131072", 131_072usize), ("fixture tokenizer V = 4099", 4099)] {
        let text = TextConfig::new("(none)".to_string(), String::new(), vocab);
        let config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
        let model = config.init(&device).expect("spec configuration is valid");
        let encoder = model.encoder.parameter_counts();
        println!("## {title} (R = {} labels)\n", config.ontology.labels.len());
        println!("Source bank positions: early {}, final {}.",dre_encoder::EARLY_BANK_STAGE,model.encoder.backbone.stages.len());
        println!("Encoder breakdown:\n\n```text\n{encoder}```\n");
        println!("| component | parameters |\n|---|---:|");
        row("encoder total", encoder.total());
        row("  of which Lngram n-gram tables", lngram_table_count(&model));
        relation_rows(&model);
        row("**model total**", model.num_params());
        println!();
    }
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
