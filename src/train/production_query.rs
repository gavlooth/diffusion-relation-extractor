//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::gold_likelihood;

pub(super) const JOINT_METRIC_PASSES: usize = 1;
pub(super) const TRAINING_TIMES: usize = dre_relations::triplet_head::TRIPLET_STEPS;

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum DenoisingMetric {
    Objective, KnownTargets, InvalidDraws, TotalDraws, CoverageLoss, NegativeLoss,
    SameEntityLoss, DuplicateLoss, EvidenceLoss, QueryRows, DetachedPasses,
    ProbabilityClamps, DirectDocuments, OwnDocuments, CompletionEntropy,
    CompleteCe, ObservedCe, DirectCompleteLoss, DirectObservedLoss, OwnObservedLoss, PositiveObservedCe,
    EmptyObservedCe, CompleteMinusObservedCe, PositiveTargets, EmptyTargets,
    UnknownSlots, PartialNegativeLoss, SourceFalseLoss, RequestedPrefixCalls,
    ExecutedPrefixCalls, NonfiniteFailures, SeedConfidentWrongFields,
    AttachedStateConfidentWrongFields, PrefixConfidentErrorRecoveries,
    PrefixConfidentErrorsRemaining, Count,
}
/// Logged per-update sums divided by logical documents. `completion_entropy` is the sampled
/// whole-document -log r of the one completion actually drawn per direct-branch exhaustive document
/// (partial documents draw none), not a per-slot or exact entropy. `complete_ce` and
/// `complete_minus_observed_ce` cover only the direct-branch documents whose complete document is
/// scored (exhaustive sources); the difference includes the cost of naming one gold mention
/// alternative. `direct_complete_loss` is 2(K*complete CE + log r) on those documents and
/// `direct_observed_loss` is K*observed CE on partial documents (always direct, design §24.2);
/// their sum is the direct-branch loss.
const METRIC_NAMES: [&str; DenoisingMetric::Count as usize] = [
    "main_objective", "known_targets", "invalid_draws", "total_draws", "coverage_loss",
    "negative_tuple_complement_loss", "same_entity_loss", "duplicate_loss", "evidence_loss",
    "executed_query_rows", "detached_passes", "draw_probability_roundoff_clamps",
    "direct_documents", "own_documents", "completion_entropy", "complete_ce", "observed_ce",
    "direct_complete_loss", "direct_observed_loss", "own_observed_loss", "positive_observed_ce", "conditional_empty_observed_ce",
    "complete_minus_observed_ce", "positive_targets", "empty_targets", "unknown_slots",
    "explicit_partial_negative_loss", "source_false_loss", "requested_prefix_calls",
    "executed_prefix_calls", "nonfinite_failures", "seed_confident_wrong_fields",
    "attached_state_confident_wrong_fields", "prefix_confident_error_recoveries",
    "prefix_confident_errors_remaining",
];
pub(super) const METRIC_FIELD_START: usize = DenoisingMetric::Count as usize;
pub(super) const METRIC_TIME_START: usize = METRIC_FIELD_START + 3 * 5;
pub(super) const METRIC_TRAJECTORY_START: usize = METRIC_TIME_START + 5 * 3;
pub(super) const METRIC_TIME_LOSS_START: usize = METRIC_TRAJECTORY_START + 4 * TRAINING_TIMES * TRAINING_TIMES;
pub(super) const METRIC_TIME_LOSS_FIELDS: usize = 7;
pub(super) const JOINT_METRIC_WIDTH: usize = METRIC_TIME_LOSS_START + 2 * TRAINING_TIMES * METRIC_TIME_LOSS_FIELDS;
pub(super) const JOINT_METRIC_VALUES: usize = JOINT_METRIC_PASSES * JOINT_METRIC_WIDTH;

pub(super) fn trajectory_metric_index(direct: bool, origin: usize, seed: usize, target: usize) -> usize {
    METRIC_TRAJECTORY_START
        + (((usize::from(!direct) * 2 + origin) * TRAINING_TIMES + seed - 1) * TRAINING_TIMES + target - 1)
}

pub(super) fn time_loss_metric_index(direct: bool, target: usize, field: usize) -> usize {
    METRIC_TIME_LOSS_START
        + (usize::from(!direct) * TRAINING_TIMES + target - 1) * METRIC_TIME_LOSS_FIELDS + field
}

/// Every stored value is an additive sum; only reporting derives field means.
pub(super) fn accumulate_denoising_metrics(sum: &mut [f64], values: &[f32]) {
    for (sum, &value) in sum.iter_mut().zip(values) { *sum += f64::from(value); }
}

pub(super) fn denoising_values_report<T: Copy + Into<f64>>(v: &[T]) -> Value {
    let mut report = serde_json::Map::new();
    for (index, name) in METRIC_NAMES.iter().enumerate() {
        report.insert((*name).into(), json!(Into::<f64>::into(v[index])));
    }
    let rows = Into::<f64>::into(v[DenoisingMetric::QueryRows as usize]).max(1.0);
    for (field, name) in ["evidence_strengths", "field_visibility", "field_entropy"].into_iter().enumerate() {
        report.insert(name.into(), json!((0..5).map(|f|
            Into::<f64>::into(v[METRIC_FIELD_START + field * 5 + f]) / rows).collect::<Vec<_>>()));
    }
    report.insert("field_time_inputs".into(), json!((0..5).map(|field| (0..3).map(|coordinate|
        Into::<f64>::into(v[METRIC_TIME_START + field * 3 + coordinate]) / rows).collect::<Vec<_>>()).collect::<Vec<_>>()));
    report.insert("trajectory_documents".into(), json!((0..2).map(|branch| (0..2).map(|origin|
        (1..=TRAINING_TIMES).map(|seed| (1..=TRAINING_TIMES).map(|target|
            Into::<f64>::into(v[trajectory_metric_index(branch == 0, origin, seed, target)]))
            .collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>()));
    report.insert("loss_by_branch_noise".into(), json!((0..2).map(|branch|
        (1..=TRAINING_TIMES).map(|target| (0..METRIC_TIME_LOSS_FIELDS).map(|field|
            Into::<f64>::into(v[time_loss_metric_index(branch == 0, target, field)]))
            .collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>()));
    Value::Object(report)
}

pub(super) fn denoising_report(values: &[f64; JOINT_METRIC_VALUES]) -> Value {
    json!({"denoising_pass": denoising_values_report(values),
        "main_objective_semantics": "document mean; exhaustive documents: direct Bernoulli half 2*(K*complete canonical document CE + frozen log r), own Bernoulli half 2*observed canonical document CE; partial documents: always direct, K*observed canonical event CE at the projected state (labelled slots only, count unobserved; design section 24.2, not the section 6 bound); not an exact ELBO",
        "completion_semantics": "exhaustive documents only: detached all-hidden whole-document circuit conditioned jointly on B with gold facts on the prefix in fixed source order and C = L; canonical aliases and shared root summed; partial documents draw no completion",
        "field_components": ["R", "SS", "SE", "OS", "OE"],
        "field_time_coordinates": ["j/K", "a", "sigma"],
        "training_passes": "one detached all-hidden completion call with 40 auxiliary proposals per slot (no gold matching); sampled actual reverse prefix; exactly one attached denoiser pass",
        "trajectory_axes": ["branch DIRECT/OWN", "origin H/CORRUPTED", "seed noise 1..K", "target noise 1..K"],
        "loss_by_branch_noise_fields": ["documents", "complete_ce", "observed_ce", "direct_complete_ce", "direct_log_r", "direct_observed_ce", "own_observed_loss"],
        "attribution_semantics": "positive and conditional EMPTY CE decompose observed CE; complete CE minus observed CE is latent-completion CE, not a gold assertion; no target-count normalization",
        "auxiliary_semantics": "checked-negative weight1; coverage, evidence, same-entity and duplicate retain separate configured coefficients and independent masks; all outside the direct bound",
        "confident_error_semantics": "confidence >0.9 in the Gaussian state; compare seed and attached-input canonical MAP with the same latent completion; prefix recovery is not an assertion of unknown gold",
        "training_document_draw_values": "four little-endian u16 document-key chunks, direct flag, target j, seed s, requested prefix, executed prefix; then each real logical slot id and its ordered 15 actual field-time inputs",
        "rng_identity": "document occurrence key, logical slot, semantic field, actual noise index and purpose; no physical padding identity"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub denoising_metrics:Tensor<2>,pub gradients:Option<GradientsParams>,
    pub circuit_flows:Option<dre_relations::joint_circuit::LogCircuitFlows>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub denoising_wall_seconds:[f64;JOINT_METRIC_PASSES],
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
            denoising_metrics:Tensor::zeros([JOINT_METRIC_PASSES,JOINT_METRIC_WIDTH],device),
            gradients:None,circuit_flows:None,tokens,slots:0,byte_classes:0,
            timing:Default::default(),denoising_wall_seconds:[0.0;JOINT_METRIC_PASSES],count:Default::default(),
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
