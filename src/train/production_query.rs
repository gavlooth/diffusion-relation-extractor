//! Production training routes exclusively to whole-triplet diffusion.
use super::*;
use crate::model::PreparedRelationInventory;
#[path = "production_triplet.rs"]
mod triplet;
#[path = "production_head_targets.rs"]
mod head_targets;
#[path = "checked_training_negatives.rs"]
pub(crate) mod checked_training_negatives;
pub(crate) use triplet::{CountState,gold_likelihood};

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum DenoisingMetric {
    Objective, TargetVariables, TargetNll, WeightedNll, ByteNll,
    LinkerLoss, Documents, ExhaustiveDocuments, LabelledFacts,
    AbsentSets, NoiseTime, SoftMaskedDocuments, RevealedFields, TargetFields,
    DetachedPasses, QueryRows, Microbatches,
    SoftMaskScaleRelation, SoftMaskSteepnessRelation, SoftMaskCentreRelation,
    SoftMaskScaleEndpoint, SoftMaskSteepnessEndpoint, SoftMaskCentreEndpoint, SoftEvidenceRelation, SoftEvidenceEndpoint,
    TransitionGateSquares,
    ExhaustiveTargetVariables, ExhaustiveTargetNll, ExhaustiveWeightedNll, ExhaustiveByteNll, ExhaustiveLabelledFacts,
    CountNll, CountTargets, MissingTargets, AssignedFacts, PreBirthSlots, Openings, OwnDocuments,
    DuplicateSlots, SpareSlots, EmptyTargets, NaturalStops, CallCapExits, CapacityExits, CountOverflows, RepeatExcludedSlots,
    ForwardHiddenFields, ForwardHiddenNll, ForwardHiddenExtraNll, UnitRemainderNll,
    RevisionEligibleDocuments, RevisionInterventions, RevisionApplicablePairs,
    RevisionPartialPairs, RevisionPartialUnjudgedPairs,
    RevisionSubjectPair, RevisionObjectPair, RevisionWholeFact, RevisionProbability, RevisionWeight,
    RevisionSignedUtility, RevisionGainSquaredError, RevisionStrengthTargets, RevisionStrengthSkipped,
    RevisionStrengthSum, RevisionUnitNll, RevisionStrengthSurrogate,
    InformativeGainPairs, InformativeStrengthPairs, Count,
}
/// Additive sums. Count likelihood has its own trusted-record denominator; surplus slots
/// on partial records are not negative examples. `objective` is a document mean.
const METRIC_NAMES: [&str; DenoisingMetric::Count as usize] = [
    "objective", "target_variables", "target_nll", "weighted_nll", "byte_nll",
    "linker_loss", "documents",
    "exhaustive_documents", "labelled_facts", "absent_sets", "noise_time", "soft_masked_documents",
    "revealed_fields", "target_fields", "detached_passes", "query_rows", "microbatches",
    "soft_mask_scale_relation", "soft_mask_steepness_relation", "soft_mask_centre_relation",
    "soft_mask_scale_endpoint", "soft_mask_steepness_endpoint", "soft_mask_centre_endpoint",
    "soft_evidence_relation", "soft_evidence_endpoint",
    "transition_gate_squares",
    "exhaustive_target_variables", "exhaustive_target_nll", "exhaustive_weighted_nll", "exhaustive_byte_nll", "exhaustive_labelled_facts",
    "count_nll", "count_targets", "missing_target_sum", "assigned_facts", "pre_birth_slots", "openings", "own_documents",
    "represented_duplicate_slots", "unassigned_slots", "empty_targets", "natural_stops", "call_cap_exits", "capacity_exits",
    "missing_beyond_capacity", "repeat_excluded_slots",
    "forward_hidden_fields", "forward_hidden_nll", "forward_hidden_extra_nll", "unit_remainder_nll",
    "revision_eligible_documents", "revision_interventions", "revision_applicable_pairs",
    "revision_partial_pairs", "revision_partial_unjudged_pairs",
    "revision_subject_pair", "revision_object_pair", "revision_whole_fact", "revision_probability_sum", "revision_weight_sum",
    "revision_signed_utility_sum", "revision_gain_squared_error_sum", "revision_strength_targets", "revision_strength_skipped",
    "revision_strength_sum", "revision_unit_nll_sum", "revision_strength_surrogate_sum",
    "informative_gain_pairs", "informative_strength_pairs",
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
pub(super) const JOINT_METRIC_WIDTH:usize = METRIC_ENTROPY_START + 2 * ENTROPY_BINS;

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
    let metric = |key: DenoisingMetric| value(key as usize);
    report.insert("revision_partial_unjudged_to_unjudged_share".into(),
        json!(ratio(metric(M::RevisionPartialUnjudgedPairs), metric(M::RevisionPartialPairs))));
    for (name, sum, count) in [
        ("revision_sampling_probability_mean", M::RevisionProbability, M::RevisionInterventions),
        ("revision_sampling_weight_mean", M::RevisionWeight, M::RevisionInterventions),
        ("revision_signed_utility_mean", M::RevisionSignedUtility, M::RevisionApplicablePairs),
        ("revision_gain_squared_error_mean", M::RevisionGainSquaredError, M::RevisionApplicablePairs),
        ("revision_strength_mean", M::RevisionStrengthSum, M::RevisionInterventions),
        ("revision_unit_nll_mean", M::RevisionUnitNll, M::RevisionStrengthTargets),
    ] {
        report.insert(name.into(), json!(ratio(metric(sum), metric(count))));
    }
    report.insert("trusted_count_nll_mean".into(), json!(ratio(value(M::CountNll as usize),value(M::CountTargets as usize))));
    report.insert("objective_partition".into(),json!({
        "forward_hidden_fields":value(M::ForwardHiddenFields as usize),
        "forward_hidden_nll":value(M::ForwardHiddenNll as usize),
        "inverse_time_extra_nll":value(M::ForwardHiddenExtraNll as usize),
        "unit_remainder_nll":value(M::UnitRemainderNll as usize),
        "policy":"forward_hidden_survivor_joint_inverse_time; remaining_content_conditional_and_count_unit; own_unit"}));
    report.insert("assignment_coverage".into(),json!(ratio(value(M::AssignedFacts as usize),value(M::LabelledFacts as usize))));
    report.insert("noise_time_mean".into(), json!(ratio(value(M::NoiseTime as usize), documents)));
    report.insert("soft_masked_share".into(), json!(ratio(value(M::SoftMaskedDocuments as usize), documents)));
    let histogram = |family: usize| (0..ENTROPY_BINS).map(|bin| value(METRIC_ENTROPY_START + family * ENTROPY_BINS + bin)).collect::<Vec<_>>();
    report.insert("soft_mask_entropy_bound".into(), json!({
        "relation": soft_mask_entropy_bound(&histogram(0)), "endpoint": soft_mask_entropy_bound(&histogram(1))}));
    report.insert("loss_by_noise".into(), json!((0..NOISE_BINS).map(|bin| (0..METRIC_NOISE_FIELDS).map(|field|
        value(METRIC_NOISE_START + bin * METRIC_NOISE_FIELDS + field)).collect::<Vec<_>>()).collect::<Vec<_>>()));
    Value::Object(report)
}

pub(super) fn denoising_report(values: &[f64; JOINT_METRIC_WIDTH]) -> Value {
    json!({"denoising_pass": denoising_values_report(values),
        "objective_semantics": "Document mean of NLL(T|C)+(w(t)-1)NLL(B|C)+trusted pre-birth count NLL, w(t)=1/max(t,1e-2). B contains only hidden fields of forward-surviving facts; it is empty on own rows. By the exact chain rule this is w(t)NLL(B|C)+NLL(T|B,C)+count, with one unchanged joint and original condition C (including byte and soft-evidence factors). Newborn content, EMPTY, exclusions, own rows and categorical count retain unit weight. Unknown partial slots are marginalized; only trusted unmatched slots get local EMPTY targets.",
        "alignment_semantics": "The forward draw decides which fact a slot is taught; no model probability enters. Forward rows: survivors hold their slots in descending lifetime order and each newborn slot takes the next deleted fact in that order, under its keyed alias. Own-trajectory rows: a slot whose shown values agree with a labelled fact keeps one (the count target's one-to-one rule), hidden and newborn slots take the uncovered facts in descending lifetime order, and a slot agreeing with no fact left for it comes after them and takes the next uncovered fact if one is left. A slot the caller supplied values for can hold only the facts agreeing with them; the uncovered facts are then placed one-to-one in lifetime order, and training supplies no values. Facts left without a slot remain visible in assignment coverage.",
        "field_components": ["R", "SS", "SE", "OS", "OE"],
        "training_passes": "Document-keyed mixture of whole-slot forward corruption and detached own-trajectory exposure. The pre-birth step selects openings from its own count law and supplies full-support detached feedback on the S1 coin. The attached content step runs only over materialized slots.",
        "loss_by_noise_fields": ["documents", "soft_masked_documents", "target_variables", "target_nll", "weighted_nll", "supervised_positive_fields", "noise_time"],
        "auxiliary_semantics": "The span prior trains through content likelihood only. The same-entity linker trains on its own parameters. One paired legal intervention per eligible own document supervises signed gain by judged set F1 and rejection strength by an exact detached single-unit likelihood derivative. Only the revision layers receive these auxiliary gradients.",
        "rng_identity": "document occurrence key, logical slot, semantic field and purpose; no physical padding identity"})
}

pub(crate) struct JointObjective {
    pub total:Tensor<1>,pub denoising_metrics:[f32; JOINT_METRIC_WIDTH],pub gradients:Option<GradientsParams>,
    pub circuit_flows:Option<crate::train::production_circuit_optimizer::UpdateFlows>,
    pub tokens:usize,pub slots:usize,pub byte_classes:usize,
    pub timing:dre_core::profile::PhaseMeasurement,pub denoising_wall_seconds:f64,
    /// The pre-opening states read when the objective was asked to (`read_counts`); empty otherwise.
    pub count_states:Vec<CountState>,
    /// The objective's gradient in the relation definitions it read, when they are a gradient leaf
    /// (`UpdateRelations::leaf`); the encoder's own gradients come from `UpdateRelations::backward`.
    pub relation_gradient:Option<Tensor<2>>,
}
impl JointObjective {
    pub(super) fn zero(device:&Device,tokens:usize)->Self {
        Self {total:Tensor::zeros([1],device),
            denoising_metrics:[0.0; JOINT_METRIC_WIDTH],
            gradients:None,circuit_flows:None,tokens,slots:0,byte_classes:0,
            timing:Default::default(),denoising_wall_seconds:0.0,count_states:Vec::new(),relation_gradient:None}
    }
}

/// Encode relation values on the backend of the model and prepared inventory.
pub(super) fn relation_embeddings(
    model: &RelationExtractor,
    inventory: &PreparedRelationInventory,
    frozen_bank: Option<&Tensor<3>>,
) -> Tensor<2> {
    match frozen_bank {
        Some(bank) => model.pool_relation_definitions(bank.clone(), inventory),
        None => model.encode_prepared_relations(inventory),
    }
}

/// Every microbatch reads one leaf from the plain relation forward. The tracked forward is
/// recomputed once on the summed leaf gradient (`Σ_m Jᵀg_m = Jᵀ Σ_m g_m`).
pub(crate) struct UpdateRelations {leaf:Tensor<2>,gradient:Option<Tensor<2>>}
impl UpdateRelations {
    /// Make the relation values a leaf on the training backend.
    pub(crate) fn new(encoded: Tensor<2>, frozen: bool) -> Self {
        let trainable = !frozen && (!encoded.is_autodiff() || encoded.is_tracked());
        let leaf = Tensor::from_inner(encoded.inner()).set_require_grad(trainable);
        Self { leaf, gradient: None }
    }
    /// The definitions every objective of the update reads.
    pub(crate) fn leaf(&self)->&Tensor<2> {&self.leaf}
    /// Add one microbatch's gradient in the leaf (`JointObjective::relation_gradient`).
    pub(crate) fn add(&mut self,gradient:Option<Tensor<2>>) {
        if let Some(gradient)=gradient {
            self.gradient=Some(match self.gradient.take() {Some(sum)=>sum+gradient,None=>gradient});
        }
    }
    /// Recompute the definition graph once on the summed leaf gradient: returns parameter gradients,
    /// or `None` when no microbatch produced a leaf gradient.
    pub(crate) fn backward<F:FnOnce()->Tensor<2>>(self,model:&RelationExtractor,recompute:F)->Option<GradientsParams> {
        let gradient=self.gradient?;
        let encoded=recompute();
        Some(GradientsParams::from_grads((encoded*gradient).sum().backward(),model))
    }
}

#[cfg(test)]
mod relation_embedding_tests {
    use super::*;
    use std::cell::Cell;

    fn assert_close<const D: usize>(actual: Tensor<D>, expected: Tensor<D>, label: &str) {
        assert_eq!(actual.dims(), expected.dims(), "{label}");
        for (index, (got, want)) in host(actual).into_iter().zip(host(expected)).enumerate() {
            assert!(
                (got - want).abs() <= 2e-5 * want.abs().max(1.0),
                "{label}[{index}] got {got}, expected {want}",
            );
        }
    }

    fn check_plain_forward_and_recompute(device: &Device, frozen: bool) {
        let config = RelationExtractorConfig::for_tokenizer(
            TextConfig::new("fixture.model".into(), "0".repeat(64), 32),
            OntologyConfig::synthetic(),
        );
        device.seed(205);
        let model = config.init(device).unwrap();
        let inventory = model.prepare_relation_inventory_from_ids(
            &[vec![4, 5], vec![6], vec![7, 8, 9, 10]], 0, device,
        ).unwrap();
        let plain_inventory = inventory.without_autodiff();
        let width = config.denoiser.hidden;
        let frozen_bank = frozen.then(|| {
            // A cached bank isolates pooling, normalization, and projection in the CPU check.
            let values = (0..7 * width).map(|i| (i * 13 % 31) as f32 / 16.0 - 0.9375).collect();
            Tensor::from_data(TensorData::new(values, [1, 7, width]), &device.clone().without_autodiff())
        });
        let tracked_bank = frozen_bank.clone().map(Tensor::from_inner);
        let encode_tracked = || relation_embeddings(&model, &inventory, tracked_bank.as_ref());
        let tracked = encode_tracked();
        assert!(tracked.is_tracked());
        let encoded = relation_embeddings(&model.valid(), &plain_inventory, frozen_bank.as_ref());
        assert!(!encoded.is_autodiff());
        assert_close(encoded.clone(), tracked.clone().inner(), "relation values");

        let seeds = [11, 23].map(|salt| {
            let values = (0..3 * width).map(|i| ((i * salt + 1) % 29) as f32 / 64.0 - 0.25).collect();
            Tensor::<2>::from_data(TensorData::new(values, [3, width]), device)
        });
        let total = seeds[0].clone() + seeds[1].clone();
        let expected = GradientsParams::from_grads((tracked * total).sum().backward(), &model);
        let mut relations = UpdateRelations::new(encoded, false);
        assert!(relations.leaf().is_require_grad());
        for seed in seeds {
            let leaf = relations.leaf().clone();
            let gradients = (leaf.clone() * seed).sum().backward();
            relations.add(Some(leaf.grad(&gradients).unwrap()));
        }
        let recomputes = Cell::new(0);
        let actual = relations.backward(&model, || {
            recomputes.set(recomputes.get() + 1);
            encode_tracked()
        }).unwrap();
        assert_eq!(recomputes.get(), 1);
        assert!(!expected.is_empty());
        assert_eq!(actual.len(), expected.len());

        struct Compare<'a> {
            actual: &'a GradientsParams,
            expected: &'a GradientsParams,
        }
        impl ModuleVisitor for Compare<'_> {
            fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
                let expected = self.expected.get::<D>(parameter.id);
                let actual = self.actual.get::<D>(parameter.id);
                match (actual, expected) {
                    (Some(actual), Some(expected)) => {
                        assert_close(actual, expected, &format!("gradient {:?}", parameter.id));
                    }
                    (None, None) => {}
                    _ => panic!("gradient presence differs for {:?}", parameter.id),
                }
            }
        }
        assert!(actual.get::<2>(model.relation_definition_pool.weight.id).is_some());
        assert!(actual.get::<1>(model.relation_definition_norm.gamma.id).is_some());
        assert!(actual.get::<2>(model.relation_definition_projection.weight.id).is_some());
        if !frozen {
            assert!(actual.len() > 3, "the encoder must also receive gradients");
        }
        model.visit(&mut Compare { actual: &actual, expected: &expected });
    }

    #[test]
    fn detached_relation_encoder_recompute_matches_tracked_gradients_cpu() {
        check_plain_forward_and_recompute(&Device::ndarray().autodiff(), true);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA requires DRE_TEST_GPU=1"]
    fn detached_relation_encoder_recompute_matches_tracked_gradients_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        check_plain_forward_and_recompute(&gpu_device().autodiff(), false);
    }
}
pub(crate) fn triplet_plans(examples:&[ProductionExample],limits:&MicrobatchLimits,max_slots:usize)->Result<Vec<PlannedMicrobatch>,String> {
    let lengths=examples.iter().map(|example|example.tokenized.len()).collect::<Vec<_>>();
    // The encoder and the unpacked query pass share these microbatch boundaries. Keep the
    // per-document slot reservation until the query pass has its own planning and replay limits.
    let queries=vec![max_slots;examples.len()];
    plan_query_microbatches(&lengths,&queries,limits)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn triplet_objective(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    physical:&PlannedMicrobatch,max_slots:usize,max_calls:usize,own_probability:f64,step:usize,rng_seed:u64,occurrence_offset:usize,pad:u32,
    relations:&Tensor<2>,device:&Device,read_counts:bool)->Result<JointObjective,String> {
    triplet::objective(model,config,examples,physical,max_slots,max_calls,own_probability,step,rng_seed,occurrence_offset,pad,relations,device,read_counts)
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
