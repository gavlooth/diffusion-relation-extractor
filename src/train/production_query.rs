//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::{exhaustive_source,gold_likelihood};

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum DenoisingMetric {
    Objective, TargetVariables, TargetNll, WeightedNll, ByteNll,
    LinkerLoss, LabelledLogProbability, Documents, ExhaustiveDocuments, LabelledFacts,
    AbsentSets, NoiseTime, SoftMaskedDocuments, RevealedFields, TargetFields,
    DetachedPasses, QueryRows, Microbatches,
    SoftMaskScaleRelation, SoftMaskSteepnessRelation, SoftMaskCentreRelation,
    SoftMaskScaleEndpoint, SoftMaskSteepnessEndpoint, SoftMaskCentreEndpoint, SoftEvidenceRelation, SoftEvidenceEndpoint,
    StopGateSlots, StopGateSum, StopGateSquares, StopGateMaximum, TransitionGateSquares,
    ExhaustiveTargetVariables, ExhaustiveTargetNll, ExhaustiveWeightedNll, ExhaustiveByteNll, ExhaustiveLabelledFacts,
    CanvasBlocks, CanvasMultiBlockDocuments, CanvasCapDocuments, CanvasNegativeCapDocuments, CapChainPositions, CanvasChainPositions, Count,
}
/// Logged per-update sums; reporting derives means. `objective` is the batch's S2 Eq.(7) loss
/// Σ_d w(t_d)(−log p(x₀^{M_t} | x_t)) / Σ_d n_d; `target_nll` sums the unweighted per-document
/// target NLLs (incl. the byte factors in `byte_nll`) and `weighted_nll` the w(t) weighted ones;
/// `labelled_log_probability` sums the exact log P(labelled facts) of the all-hidden circuit per
/// document (value only); `stop_gate_*` are
/// over every real slot after the first of a document and every gate group; `exhaustive_*` are
/// `target_variables`, `target_nll`, `weighted_nll` and `byte_nll` over the exhaustive documents
/// alone (the partial documents' share is the total minus these); `canvas_*` count each document's
/// canvas (H054): its blocks, documents with more than one block, documents at their cap, partial
/// documents held at the cap by known negatives; `*_chain_positions` sum per call the documents
/// times the longest chain times five fields, for the cap call and the canvas calls.
const METRIC_NAMES: [&str; DenoisingMetric::Count as usize] = [
    "objective", "target_variables", "target_nll", "weighted_nll", "byte_nll",
    "linker_loss", "labelled_log_probability", "documents",
    "exhaustive_documents", "labelled_facts", "absent_sets", "noise_time", "soft_masked_documents",
    "revealed_fields", "target_fields", "detached_passes", "query_rows", "microbatches",
    "soft_mask_scale_relation", "soft_mask_steepness_relation", "soft_mask_centre_relation",
    "soft_mask_scale_endpoint", "soft_mask_steepness_endpoint", "soft_mask_centre_endpoint",
    "soft_evidence_relation", "soft_evidence_endpoint",
    "stop_gate_slots", "stop_gate_sum", "stop_gate_squares", "stop_gate_maximum", "transition_gate_squares",
    "exhaustive_target_variables", "exhaustive_target_nll", "exhaustive_weighted_nll", "exhaustive_byte_nll", "exhaustive_labelled_facts",
    "canvas_blocks", "canvas_multi_block_documents", "canvas_cap_documents", "canvas_negative_cap_documents",
    "cap_chain_positions", "canvas_chain_positions",
];
/// Per field R, SS, SE, OS, OE: revealed fields of the attached query, soft-masked hidden fields,
/// and over those the sums of the soft-mask strength λ and of the soft mask's entropy.
pub(super) const METRIC_FIELD_START: usize = DenoisingMetric::Count as usize;
pub(super) const METRIC_FIELD_BLOCKS: usize = 4;
/// Loss by noise level: `NOISE_BINS` equal bins of t, each with documents, soft-masked documents,
/// target variables, the unweighted and the weighted NLL, the hidden target variables and the sum of t.
pub(super) const NOISE_BINS: usize = 10;
pub(super) const METRIC_NOISE_START: usize = METRIC_FIELD_START + METRIC_FIELD_BLOCKS * 5;
pub(super) const METRIC_NOISE_FIELDS: usize = 7;
pub(super) const METRIC_ENTROPY_START: usize = METRIC_NOISE_START + NOISE_BINS * METRIC_NOISE_FIELDS;
/// Histogram of the soft mask's entropy over soft-masked hidden fields per family (relation,
/// endpoint): bins of `ENTROPY_BIN_NATS`, the last one open. Reporting resolution only; it
/// gives the S1 App. B.2 lower bound LB (5% quantile of −H) the soft-mask scalars start from.
pub(super) const ENTROPY_BINS: usize = 160;
pub(super) const ENTROPY_BIN_NATS: f64 = 0.05;
/// Histogram of canvas blocks per document: bin b − 1 counts documents of b blocks, the last bin
/// documents of more than `CANVAS_BLOCK_BINS − 1` (a 256-slot cap is 40 blocks).
pub(super) const CANVAS_BLOCK_BINS: usize = 41;
pub(super) const METRIC_CANVAS_START: usize = METRIC_ENTROPY_START + 2 * ENTROPY_BINS;
pub(super) const JOINT_METRIC_WIDTH: usize = METRIC_CANVAS_START + CANVAS_BLOCK_BINS;

pub(super) fn canvas_block_metric_index(blocks: usize) -> usize { METRIC_CANVAS_START + blocks.clamp(1, CANVAS_BLOCK_BINS) - 1 }

/// The histogram slot of a soft-masked field of `family` (0 relation, 1 endpoint) with this entropy.
pub(super) fn entropy_bin_metric_index(family: usize, entropy: f32) -> usize {
    let bin = (f64::from(entropy).max(0.0) / ENTROPY_BIN_NATS) as usize;
    METRIC_ENTROPY_START + family * ENTROPY_BINS + bin.min(ENTROPY_BINS - 1)
}

/// S1 App. B.2 per family from the entropy histogram: LB = 5% quantile of −H (the upper edge of
/// the bin holding the 95% quantile of H), centre ω_b = LB/2, steepness ω_a = −10/LB.
fn soft_mask_entropy_bound(counts: &[f64]) -> Option<Value> {
    let total = counts.iter().sum::<f64>();
    if total <= 0.0 { return None; }
    let mut cumulative = 0.0;
    let bin = counts.iter().position(|&count| { cumulative += count; cumulative >= 0.95 * total })?;
    let lower = -((bin + 1) as f64 * ENTROPY_BIN_NATS);
    Some(json!({"fields": total, "lower_bound": lower, "centre": lower / 2.0, "steepness": -10.0 / lower,
        "open_bin": bin + 1 == ENTROPY_BINS}))
}

pub(super) fn field_metric_index(block: usize, field: usize) -> usize { METRIC_FIELD_START + block * 5 + field }

pub(super) fn noise_metric_index(time: f64, field: usize) -> usize {
    METRIC_NOISE_START + ((time * NOISE_BINS as f64) as usize).min(NOISE_BINS - 1) * METRIC_NOISE_FIELDS + field
}

/// Every stored value is an additive sum; only reporting derives field means.
pub(super) fn accumulate_denoising_metrics(sum: &mut [f64], values: &[f32]) {
    for (sum, &value) in sum.iter_mut().zip(values) { *sum += f64::from(value); }
}

pub(super) fn denoising_values_report<T: Copy + Into<f64>>(v: &[T]) -> Value {
    let value = |index: usize| Into::<f64>::into(v[index]);
    let mut report = serde_json::Map::new();
    for (index, name) in METRIC_NAMES.iter().enumerate() {
        report.insert((*name).into(), json!(value(index)));
    }
    use DenoisingMetric as M;
    let ratio = |sum: f64, count: f64| (count > 0.0).then(|| sum / count);
    let rows = value(M::QueryRows as usize).max(1.0);
    report.insert("field_revealed_fraction".into(), json!((0..5).map(|f| value(field_metric_index(0, f)) / rows).collect::<Vec<_>>()));
    report.insert("field_soft_masked_fraction".into(), json!((0..5).map(|f| value(field_metric_index(1, f)) / rows).collect::<Vec<_>>()));
    for (block, name) in [(2, "field_soft_mask_strength"), (3, "field_soft_mask_entropy")] {
        report.insert(name.into(), json!((0..5).map(|f| ratio(value(field_metric_index(block, f)), value(field_metric_index(1, f)))).collect::<Vec<_>>()));
        let family = |fields: std::ops::Range<usize>| ratio(fields.clone().map(|f| value(field_metric_index(block, f))).sum(),
            fields.map(|f| value(field_metric_index(1, f))).sum());
        report.insert(format!("{name}_by_family"), json!({"relation": family(0..1), "endpoint": family(1..5)}));
    }
    let microbatches = value(M::Microbatches as usize);
    let scalar = |metric: DenoisingMetric| ratio(value(metric as usize), microbatches);
    report.insert("soft_mask_parameters".into(), json!({
        "relation": {"scale": scalar(M::SoftMaskScaleRelation), "steepness": scalar(M::SoftMaskSteepnessRelation), "centre": scalar(M::SoftMaskCentreRelation)},
        "endpoint": {"scale": scalar(M::SoftMaskScaleEndpoint), "steepness": scalar(M::SoftMaskSteepnessEndpoint), "centre": scalar(M::SoftMaskCentreEndpoint)}}));
    report.insert("soft_evidence_strength".into(), json!({
        "relation": scalar(M::SoftEvidenceRelation), "endpoint": scalar(M::SoftEvidenceEndpoint)}));
    let gates = value(M::StopGateSlots as usize);
    let mean = ratio(value(M::StopGateSum as usize), gates);
    report.insert("stop_gate".into(), json!({"mean": mean,
        "std": mean.and_then(|mean| ratio(value(M::StopGateSquares as usize), gates).map(|square| (square - mean * mean).max(0.0).sqrt())),
        "maximum_abs_mean_over_microbatches": scalar(M::StopGateMaximum)}));
    let documents = value(M::Documents as usize);
    report.insert("objective_per_target".into(), json!(ratio(value(M::WeightedNll as usize), value(M::TargetVariables as usize))));
    let exhaustive_variables = value(M::ExhaustiveTargetVariables as usize);
    let exhaustive_weighted = value(M::ExhaustiveWeightedNll as usize);
    let partial_variables = value(M::TargetVariables as usize) - exhaustive_variables;
    let partial_weighted = value(M::WeightedNll as usize) - exhaustive_weighted;
    report.insert("objective_by_kind".into(), json!({
        "exhaustive": {"target_variables": exhaustive_variables, "weighted_nll": exhaustive_weighted,
            "weighted_nll_per_target": ratio(exhaustive_weighted, exhaustive_variables)},
        "partial": {"target_variables": partial_variables, "weighted_nll": partial_weighted,
            "weighted_nll_per_target": ratio(partial_weighted, partial_variables)}}));
    // Per labelled fact by document kind: the unweighted and the w(t) weighted NLL.
    let exhaustive_facts = value(M::ExhaustiveLabelledFacts as usize);
    let partial_facts = value(M::LabelledFacts as usize) - exhaustive_facts;
    let exhaustive_nll = value(M::ExhaustiveTargetNll as usize);
    let partial_nll = value(M::TargetNll as usize) - exhaustive_nll;
    report.insert("loss_per_labelled_fact_by_kind".into(), json!({
        "exhaustive": {"labelled_facts": exhaustive_facts, "target_nll_per_fact": ratio(exhaustive_nll, exhaustive_facts),
            "weighted_nll_per_fact": ratio(exhaustive_weighted, exhaustive_facts)},
        "partial": {"labelled_facts": partial_facts, "target_nll_per_fact": ratio(partial_nll, partial_facts),
            "weighted_nll_per_fact": ratio(partial_weighted, partial_facts)}}));
    report.insert("labelled_nll_per_document".into(), json!(ratio(-value(M::LabelledLogProbability as usize), documents)));
    let canvas_bins = (0..CANVAS_BLOCK_BINS).map(|bin| value(METRIC_CANVAS_START + bin)).collect::<Vec<_>>();
    report.insert("canvas".into(), json!({
        "blocks_mean": ratio(value(M::CanvasBlocks as usize), documents),
        "blocks_maximum": canvas_bins.iter().rposition(|&count| count > 0.0).map(|bin| bin + 1),
        "multi_block_share": ratio(value(M::CanvasMultiBlockDocuments as usize), documents),
        "cap_share": ratio(value(M::CanvasCapDocuments as usize), documents),
        "negative_cap_share": ratio(value(M::CanvasNegativeCapDocuments as usize), documents),
        "cap_chain_positions_per_document": ratio(value(M::CapChainPositions as usize), documents),
        "canvas_chain_positions_per_document": ratio(value(M::CanvasChainPositions as usize), documents),
        "blocks_histogram": canvas_bins}));
    report.insert("noise_time_mean".into(), json!(ratio(value(M::NoiseTime as usize), documents)));
    report.insert("soft_masked_share".into(), json!(ratio(value(M::SoftMaskedDocuments as usize), documents)));
    let histogram = |family: usize| (0..ENTROPY_BINS).map(|bin| value(METRIC_ENTROPY_START + family * ENTROPY_BINS + bin)).collect::<Vec<_>>();
    report.insert("soft_mask_entropy_bound".into(), json!({
        "relation": soft_mask_entropy_bound(&histogram(0)), "endpoint": soft_mask_entropy_bound(&histogram(1))}));
    report.insert("loss_by_noise".into(), json!((0..NOISE_BINS).map(|bin| (0..METRIC_NOISE_FIELDS).map(|field|
        value(METRIC_NOISE_START + bin * METRIC_NOISE_FIELDS + field)).collect::<Vec<_>>()).collect::<Vec<_>>()));
    // The corruption check: per bin of t, the fraction of target variables hidden next to the
    // bin's mean t (each variable is hidden with probability t, so the two should agree).
    report.insert("hidden_fraction_by_noise".into(), json!((0..NOISE_BINS).map(|bin| {
        let at = |field: usize| value(METRIC_NOISE_START + bin * METRIC_NOISE_FIELDS + field);
        json!({"documents": at(0), "mean_t": ratio(at(6), at(0)), "hidden_fraction": ratio(at(5), at(2))})
    }).collect::<Vec<_>>()));
    Value::Object(report)
}

pub(super) fn denoising_report(values: &[f64; JOINT_METRIC_WIDTH]) -> Value {
    json!({"denoising_pass": denoising_values_report(values),
        "objective_semantics": "S2 Eq.(7) per document: w(t)(-log p(x0^{M_t} | x_t)), w(t) = 1/max(t, 1e-2), t uniform on [0,1); x0 = every gold field and END at L on exhaustive documents, the labelled facts' fields at their drawn slots and the variable c on partial documents; batch sum divided by the sum of n_d (a per-target mean over the update)",
        "alignment_semantics": "labelled facts placed at slots and alternatives drawn from the exact all-hidden posterior of the labelled-subsequence event with absence of the known negatives (plan A1.7); exhaustive documents keep slots 0..L-1",
        "field_components": ["R", "SS", "SE", "OS", "OE"],
        "training_passes": "one detached all-hidden call on every document's cap (alignment and reach); with probability soft_mask_probability one detached first pass at x_t giving the top-3 soft mask; one attached pass; both on each document's canvas (H054): the fewest 32-position blocks holding the drawn placement and the next relation field, open past its edge, the cap for a partial document with known negatives",
        "loss_by_noise_fields": ["documents", "soft_masked_documents", "target_variables", "target_nll", "weighted_nll", "hidden_variables", "noise_time"],
        "auxiliary_semantics": "the span prior's Bernoulli likelihood of every scored interval with the gold mentions as positives (mean per interval); the same-entity linker on its own parameters; no other loss",
        "rng_identity": "document occurrence key, logical slot, semantic field and purpose; no physical padding identity"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub denoising_metrics:Tensor<1>,pub gradients:Option<GradientsParams>,
    pub circuit_flows:Option<crate::train::production_circuit_optimizer::UpdateFlows>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub denoising_wall_seconds:f64,
    #[cfg(test)]
    pub source_adjoints:Option<[Tensor<3>;2]>,
    #[cfg(test)]
    pub relation_adjoint:Option<Tensor<2>>,
}
impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        Self {total:Tensor::zeros([1],device),
            denoising_metrics:Tensor::zeros([JOINT_METRIC_WIDTH],device),
            gradients:None,circuit_flows:None,tokens,slots:0,byte_classes:0,
            timing:Default::default(),denoising_wall_seconds:0.0,
            #[cfg(test)]
            source_adjoints:None,
            #[cfg(test)]
            relation_adjoint:None}
    }
}
pub(super) fn triplet_slot_count(example:&ProductionExample)->usize {
    dre_relations::triplet_head::TripletDenoiserConfig::query_count(example.tokenized.len())
}
pub(crate) fn triplet_plans(examples:&[ProductionExample],limits:&MicrobatchLimits)->Result<Vec<PlannedMicrobatch>,String> {
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    let queries=examples.iter().map(triplet_slot_count).collect::<Vec<_>>();
    plan_query_microbatches(&lengths,&queries,limits)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn triplet_objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,step:usize,rng_seed:u64,occurrence_offset:usize,pad:u32,
    relation_inventory:&crate::model::PreparedRelationInventory,device:&Device)->Result<JointObjective,String> {
    triplet::objective(model,config,examples,physical,step,rng_seed,occurrence_offset,pad,relation_inventory,device)
}
#[cfg(test)]
pub(crate) mod exp004_tests {
    use super::*;
    /// Explicit metadata for intentionally invented test predicates, never runtime ontology inference.
    pub(super) fn refresh_schemas(config:&mut RelationExtractorConfig){
        config.ontology.relations=config.ontology.labels.iter().enumerate().map(|(index,id)|{
            if id==&config.ontology.no_relation{return crate::ontology::empty_definition();}
            config.ontology.relations.iter().find(|definition|&definition.id==id).cloned()
                .unwrap_or_else(||crate::ontology::RelationDefinition::new(id.clone(),
                    format!("Fixture relation {index}"),format!("The fixture subject has semantic relation number {index} to its object.")))
        }).collect();
        config.output_schemas=crate::schema_domain::schemas_for_ontology(&config.ontology).unwrap().0;
    }
    pub(crate) fn example()->(ProductionExample,RelationExtractorConfig) {
        let record=serde_json::from_value(json!({"id":"triplet-query-data","text":"Alice founded Acme. Bob.",
            "entities":[{"id":0,"mentions":[{"start":1,"end":4,"text":"lic"}],"entity_type":"PER","source_id":null},
                {"id":1,"mentions":[{"start":14,"end":18,"text":"Acme"}],"entity_type":"ORG","source_id":null},
                {"id":2,"mentions":[{"start":20,"end":23,"text":"Bob"}],"entity_type":"PER","source_id":null}],
            "relations":[{"subject":0,"object":1,"label":"redocred:r","evidence":[],"evidence_granularity":null,"metadata":null}],
            "language":"en","source":"redocred","split":"train","licence":"fixture","annotation_quality":"human",
            "text_origin":"released_raw_text","source_id":null,"source_title":null,"converter_version":"triplet-test"})).unwrap();
        let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let config=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:r".into()],"NO_RELATION".into(),
                vec![crate::ontology::empty_definition(),
                    crate::ontology::RelationDefinition::new("redocred:r".into(),"Founded".into(),
                    "The subject founded the organization named by the object.".into())]));
        let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
        (super::super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap(),config)
    }
}
