//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::gold_likelihood;

pub(super) const TRAINING_TIMES: usize = dre_relations::triplet_head::TRIPLET_STEPS;

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum DenoisingMetric {
    Objective, KnownTargets, InvalidDraws, TotalDraws, CoverageLoss, NegativeLoss,
    SameEntityLoss, DuplicateLoss, EvidenceLoss, QueryRows, DetachedPasses,
    ProbabilityClamps, SoftMaskedDocuments, CompletionEntropy, StepCe, StepLoss,
    ExhaustiveStepCe, PartialStepCe, NoiseIndex, StepFields, RevealedFields, TargetFields,
    Rows, PositiveTargets, EmptyTargets, UnknownSlots, PartialNegativeLoss, SourceFalseLoss,
    Microbatches, SoftMaskScaleRelation, SoftMaskSteepnessRelation, SoftMaskCentreRelation,
    SoftMaskScaleEndpoint, SoftMaskSteepnessEndpoint, SoftMaskCentreEndpoint, SoftEvidenceRelation, SoftEvidenceEndpoint, Count,
}
/// Logged per-update sums. Document terms are divided by logical documents; counts are plain
/// sums. `completion_entropy` is the sampled -log r of the one alias completion drawn per
/// document (labelled slots only on partial documents), not an exact entropy. `step_ce` is the
/// step's event NLL -log P(x_0,R_j | x_j, m) and `step_loss` is K times it; their split by
/// inventory kind is `exhaustive_step_ce`/`partial_step_ce`. `noise_index` sums the drawn j;
/// `step_fields` counts the fields revealed by the step (R_j), `revealed_fields` the gold fields
/// revealed in x_j and `target_fields` every gold field put through the masked process.
/// `soft_masked_documents` counts documents whose attached pass read a first pass's soft mask
/// (the others read no soft input). `soft_mask_*` are the S1 Eq.(3) scalars ω_s, ω_a, ω_b per
/// family summed over microbatches (divide by `microbatches`).
const METRIC_NAMES: [&str; DenoisingMetric::Count as usize] = [
    "main_objective", "known_targets", "invalid_draws", "total_draws", "coverage_loss",
    "negative_tuple_complement_loss", "same_entity_loss", "duplicate_loss", "evidence_loss",
    "executed_query_rows", "detached_passes", "draw_probability_roundoff_clamps",
    "soft_masked_documents", "completion_entropy", "step_ce", "step_loss",
    "exhaustive_step_ce", "partial_step_ce", "noise_index", "step_fields", "revealed_fields",
    "target_fields", "rows", "positive_targets", "empty_targets", "unknown_slots",
    "explicit_partial_negative_loss", "source_false_loss", "microbatches",
    "soft_mask_scale_relation", "soft_mask_steepness_relation", "soft_mask_centre_relation",
    "soft_mask_scale_endpoint", "soft_mask_steepness_endpoint", "soft_mask_centre_endpoint",
    "soft_evidence_relation", "soft_evidence_endpoint",
];
/// Per field R, SS, SE, OS, OE: revealed fields of the attached rows, soft-masked hidden fields,
/// and over those the sums of the soft-mask strength λ and of the soft mask's entropy.
pub(super) const METRIC_FIELD_START: usize = DenoisingMetric::Count as usize;
pub(super) const METRIC_FIELD_BLOCKS: usize = 4;
pub(super) const METRIC_TIME_LOSS_START: usize = METRIC_FIELD_START + METRIC_FIELD_BLOCKS * 5;
pub(super) const METRIC_TIME_LOSS_FIELDS: usize = 6;
pub(super) const METRIC_ENTROPY_START: usize = METRIC_TIME_LOSS_START + TRAINING_TIMES * METRIC_TIME_LOSS_FIELDS;
/// Histogram of the soft mask's entropy over soft-masked hidden fields per family (relation,
/// endpoint): bins of `ENTROPY_BIN_NATS`, the last one open. Reporting resolution only; it
/// gives the S1 App. B.2 lower bound LB (5% quantile of −H) the soft-mask scalars start from.
pub(super) const ENTROPY_BINS: usize = 160;
pub(super) const ENTROPY_BIN_NATS: f64 = 0.05;
pub(super) const JOINT_METRIC_WIDTH: usize = METRIC_ENTROPY_START + 2 * ENTROPY_BINS;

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

pub(super) fn time_loss_metric_index(target: usize, field: usize) -> usize {
    METRIC_TIME_LOSS_START + (target - 1) * METRIC_TIME_LOSS_FIELDS + field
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
    let rows = value(DenoisingMetric::QueryRows as usize).max(1.0);
    let ratio = |sum: f64, count: f64| (count > 0.0).then(|| sum / count);
    report.insert("field_revealed_fraction".into(), json!((0..5).map(|f| value(field_metric_index(0, f)) / rows).collect::<Vec<_>>()));
    report.insert("field_soft_masked_fraction".into(), json!((0..5).map(|f| value(field_metric_index(1, f)) / rows).collect::<Vec<_>>()));
    for (block, name) in [(2, "field_soft_mask_strength"), (3, "field_soft_mask_entropy")] {
        report.insert(name.into(), json!((0..5).map(|f| ratio(value(field_metric_index(block, f)), value(field_metric_index(1, f)))).collect::<Vec<_>>()));
        let family = |fields: std::ops::Range<usize>| ratio(fields.clone().map(|f| value(field_metric_index(block, f))).sum(),
            fields.map(|f| value(field_metric_index(1, f))).sum());
        report.insert(format!("{name}_by_family"), json!({"relation": family(0..1), "endpoint": family(1..5)}));
    }
    let microbatches = value(DenoisingMetric::Microbatches as usize);
    let scalar = |metric: DenoisingMetric| ratio(value(metric as usize), microbatches);
    use DenoisingMetric as M;
    report.insert("soft_mask_parameters".into(), json!({
        "relation": {"scale": scalar(M::SoftMaskScaleRelation), "steepness": scalar(M::SoftMaskSteepnessRelation), "centre": scalar(M::SoftMaskCentreRelation)},
        "endpoint": {"scale": scalar(M::SoftMaskScaleEndpoint), "steepness": scalar(M::SoftMaskSteepnessEndpoint), "centre": scalar(M::SoftMaskCentreEndpoint)}}));
    report.insert("soft_evidence_strength".into(), json!({
        "relation": scalar(M::SoftEvidenceRelation), "endpoint": scalar(M::SoftEvidenceEndpoint)}));
    let histogram = |family: usize| (0..ENTROPY_BINS).map(|bin| value(METRIC_ENTROPY_START + family * ENTROPY_BINS + bin)).collect::<Vec<_>>();
    report.insert("soft_mask_entropy_bound".into(), json!({
        "relation": soft_mask_entropy_bound(&histogram(0)), "endpoint": soft_mask_entropy_bound(&histogram(1))}));
    let documents = (1..=TRAINING_TIMES).map(|target| value(time_loss_metric_index(target, 0))).sum::<f64>();
    report.insert("soft_masked_share".into(), json!(ratio(value(DenoisingMetric::SoftMaskedDocuments as usize), documents)));
    report.insert("noise_index_mean".into(), json!(ratio(value(DenoisingMetric::NoiseIndex as usize), documents)));
    report.insert("loss_by_noise".into(), json!((1..=TRAINING_TIMES).map(|target| (0..METRIC_TIME_LOSS_FIELDS).map(|field|
        value(time_loss_metric_index(target, field))).collect::<Vec<_>>()).collect::<Vec<_>>()));
    Value::Object(report)
}

pub(super) fn denoising_report(values: &[f64; JOINT_METRIC_WIDTH]) -> Value {
    json!({"denoising_pass": denoising_values_report(values),
        "main_objective_semantics": "document mean of the masked step bound (soft_masked_diffusion_design.md B3, B5): K * -log P(x_0,R_j | x_j, m) + log r per document at one drawn time j, R_j the gold fields revealed by the step j -> j-1, revealed fields of x_j as exact evidence, every other hidden field summed by the circuit; partial documents put only their labelled slots through the masked process, unlabelled slots stay hidden throughout",
        "completion_semantics": "both document kinds: one canonical alias per labelled gold slot from the detached all-hidden circuit conditioned on the gold event (exhaustive C = L, partial C >= L); unlabelled slots are never completed",
        "field_components": ["R", "SS", "SE", "OS", "OE"],
        "training_passes": "one detached all-hidden call with 40 auxiliary proposals per slot; with probability soft_mask_probability (j < K) one detached first pass at x_j whose count-view marginals give the soft mask of the hidden fields of the rows; exactly one attached denoiser pass at x_j",
        "loss_by_noise_fields": ["documents", "soft_masked_documents", "step_ce", "step_loss", "completion_log_r", "step_fields"],
        "auxiliary_semantics": "checked-negative weight1; coverage, evidence, same-entity and duplicate retain separate configured coefficients and independent masks; all outside the denoising loss",
        "training_document_draw_values": "four little-endian u16 document-key chunks, drawn j, soft-mask flag, then each real logical slot id and its five reveal times",
        "rng_identity": "document occurrence key, logical slot, semantic field and purpose; no physical padding identity"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub denoising_metrics:Tensor<1>,pub gradients:Option<GradientsParams>,
    pub circuit_flows:Option<dre_relations::joint_circuit::LogCircuitFlows>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub denoising_wall_seconds:f64,
    /// H049 count-network gradient and count raw evidence of this microbatch.
    pub count:crate::train::count_network::CountUpdate,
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
            timing:Default::default(),denoising_wall_seconds:0.0,count:Default::default(),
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
    relation_inventory:&crate::model::PreparedRelationInventory,network:&crate::train::count_network::CountNetwork,
    device:&Device)->Result<JointObjective,String> {
    triplet::objective(model,config,examples,physical,step,rng_seed,occurrence_offset,pad,relation_inventory,network,device)
}

#[cfg(test)]
mod exp004_tests {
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
    pub(super) fn example()->(ProductionExample,RelationExtractorConfig) {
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
