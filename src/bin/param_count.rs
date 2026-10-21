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
    row("denoiser: SparseGlobalAttention1 (stage-5 bank, Q/K/V/O)", denoiser.sparse_global_attention_1.num_params());
    row("denoiser: graph mixer", denoiser.graph.num_params());
    row("denoiser: SparseGlobalAttention2 (stage-15 bank, Q/K/V/O)", denoiser.sparse_global_attention_2.num_params());
    row(
        "denoiser: relation and evidence heads",
        denoiser.head_norm.num_params()
            + denoiser.relation_head.num_params()
            + denoiser.evidence_start_query.num_params()
            + denoiser.evidence_end_query.num_params(),
    );
    row("denoiser: retained-context markers (4H)",denoiser.retained_markers.num_params());
    row("denoiser: joint annotation circuit",denoiser.joint_circuit.num_params());
    row("denoiser total", denoiser.num_params());
    let boundary=model.boundary_pair_scorer.num_params();
    let fact=model.fact_output_decider.num_params();
    let duplicate=model.duplicate_fact_detector.num_params();
    let linker=model.same_entity_linker.num_params();
    let remask=model.refinement_decider.num_params();
    row("learned boundary pair scorer",boundary);
    row("learned fact output decider",fact);
    row("learned duplicate fact detector",duplicate);
    row("learned same-entity linker",linker);
    row("learned acceptance/replacement and keep/remask outcome decider",remask);
    row("learned output and refinement modules total",boundary+fact+duplicate+linker+remask);
}

fn main() {
    let device = Device::ndarray();
    for (title, vocab) in [("spec vocabulary V = 131072", 131_072usize), ("fixture tokenizer V = 4099", 4099)] {
        let text = TextConfig::new("(none)".to_string(), String::new(), vocab);
        let config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
        let model = config.init(&device).expect("spec configuration is valid");
        let encoder = model.encoder.parameter_counts();
        println!("## {title} (R = {} labels)\n", config.ontology.labels.len());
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
