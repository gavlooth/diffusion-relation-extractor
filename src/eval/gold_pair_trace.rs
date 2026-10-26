//! Read-only, per-positive-gold-triple tracing of captured production decisions.
//!
//! Stable JSON v1: `gold_triples` is sorted/deduplicated by native (subject, object,
//! label); each row has `bucket`, `furthest_stage`, `legacy_bucket`, `recovered`,
//! `inventory`, `rounds`, `candidate_queries`, and independent `flags`. `counts`
//! contains `gold_triples`, `recovered`, `false_negatives`, `score_exact` [TP, FP, FN],
//! and additive `buckets`, `legacy_buckets`, `furthest_stages` maps. Byte spans are
//! [start, end) alternatives, never overlap matches or identities borrowed from groups.
//!
//! Outcome precedence (first applicable, across ALL terminal queries): recovered;
//! source pair unrated; correct relation survives Fact and Duplicate but final
//! selection loses it; correct relation passes Fact but moves to a Duplicate
//! representative; correct relation fails Fact; unfixed live endpoint row without
//! correct relation evidence; wrong retained positive relation; terminal retained NR;
//! terminal zero mass; pair selected only earlier; missing final inventory endpoint;
//! pair never selected. Correct relation evidence means an observed retained gold
//! label, or raw all-label argmax == gold when the relation is not fixed. Within a
//! query, a wrong retained positive is the first irreversible cause even if its raw
//! argmax is gold and Fact also rejects; it is never attributed to final projection.
//! Raw/Fact/Duplicate observations remain independent flags. Across queries, an
//! unfixed/correct-fixed alternative reaching a correct relation stage outranks that
//! conflict, and any final rescue wins. Raw NR is not a gate. Equal-rank relation
//! errors retain all raw NR/wrong-positive observations rather than inventing a cause.
//!
//! `legacy_bucket` reproduces modes::score's FN partition, whose endpoint set uses
//! SlotReport only. Thus its `wrong_boundary_or_no_answer` DOES NOT prove a physical
//! pair was not selected: retained NR/zero-mass queries have no SlotReport. The refined
//! buckets use QueryEndpoint before those exclusions, even if inventory is missing.
//!
//! Query IDs are local to a layout; A5 span rounds 1..=3 and the later relation
//! layout must not be joined. `first_retained_no_relation_observed_round` is the
//! first captured readout, NOT the round that wrote a commitment. Terminal
//! `query_index` and Duplicate targets preserve the captured flattened head-batch
//! indices; `query` is local. `reported_predicate_id` is a positive proposal even
//! for rejected slots; only `final_emitted_label` denotes an accepted label.
//! Raw gold rank is 1-based with ontology-order tie-breaking (including NR).
//! Fact uses the existing >=0.5 decision, without replay. Projection versus energy
//! attribution is unobservable here; hard-repair/conflict flags do not establish
//! counterfactual causation. No neural calls, threshold replay, or device readbacks.
//!
//! Additive `entity_funnel` covers every native entity once, with exact per-alias
//! proposal/head/retained/selection/output/query observations. Triple endpoint
//! reports reference these entity indices; secondary counts never change buckets.
//! Evidence arrays are bounded, not their counts. Nearest wrong-boundary spans
//! are diagnostics only. The preproposal top-K and causes of kept-but-missing
//! output inventory are not captured, so neither is called a head/linker error.
//! Duplicate components use only validated captured A5 fixed-pair Fact-row links.
//! Retained R and unchanged non-emitted reports prove prepared positive labels;
//! an emitted unfixed representative's raw argmax does not.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{Value, json};

use crate::RelationExtractorConfig;
use crate::extract::{Extraction, ExtractionDiagnostics, ExtractionMode, SlotReport};
use crate::learned_output::QueryEndpoint;
use crate::train::production_data::ProductionExample;
use super::modes::{exact_entity_matches, native_entities, native_slot_matches, score};

const BUCKETS: [&str; 12] = ["recovered", "source_pair_unrated", "final_projection_or_energy_loss",
    "duplicate_representative_loss", "fact_threshold_loss", "raw_relation_not_gold",
    "retained_wrong_relation", "retained_no_relation", "zero_mass_relation", "endpoint_pair_lost_before_terminal",
    "missing_inventory_endpoint", "endpoint_pair_never_selected"];

const FUNNEL_EVIDENCE_LIMIT: usize = 3;

#[derive(Clone, Copy)]
struct EndpointEvidence {
    round: usize,
    row: usize,
    query: usize,
    layout: &'static str,
    role: &'static str,
    terminal: bool,
}

#[derive(Default)]
struct SpanEvidence<'a> {
    union_indices: Vec<usize>,
    output_entity_ids: BTreeSet<&'a str>,
    endpoints: Vec<EndpointEvidence>,
}

struct EntityFunnelSummary {
    status: &'static str,
    alias_count: usize,
    raw_union: bool,
    kept: bool,
    discarded: bool,
    inventory: bool,
    head_alias_count: usize,
    retained_alias_count: usize,
    inventory_alias_count: usize,
}

impl EntityFunnelSummary {
    fn reference(&self, entity_index: usize) -> Value {
        json!({"entity_index":entity_index,"inventory_status":self.status,"alias_count":self.alias_count,
            "any_exact_raw_union":self.raw_union,"any_exact_kept_union":self.kept,
            "any_exact_discarded_union":self.discarded,"final_inventory_exact":self.inventory,
            "head_alias_count":self.head_alias_count,"retained_alias_count":self.retained_alias_count,
            "inventory_alias_count":self.inventory_alias_count})
    }
}

struct Endpoint<'a> {
    value: &'a QueryEndpoint,
    layout: &'static str,
    subjects: Vec<usize>,
    objects: Vec<usize>,
}

struct TerminalSlot<'a> {
    value: &'a SlotReport,
    query_index: usize,
    subjects: Vec<usize>,
    objects: Vec<usize>,
    label: usize,
    raw_argmax: usize,
}

struct DuplicateEdge {
    left: usize,
    right: usize,
    left_fact_row: usize,
    right_fact_row: usize,
    probability: f32,
}

struct DuplicateComponent {
    representative: usize,
    queries: Vec<usize>,
    edges: Vec<usize>,
}

struct CapturedDuplicates {
    fact_rows: usize,
    fact_row_for_query: BTreeMap<usize, usize>,
    edges: Vec<DuplicateEdge>,
    adjacency: BTreeMap<usize, Vec<(usize, usize)>>,
    component_for_query: BTreeMap<usize, usize>,
    components: Vec<DuplicateComponent>,
}

fn layout(config: &RelationExtractorConfig, extraction: &Extraction, round: usize) -> &'static str {
    if config.is_a5() && extraction.mode == ExtractionMode::ProposedEntities
        && config.mentions_first.entity_bank_on && round <= 3 { "span" } else { "relation" }
}

fn raw_argmax(distribution: &[f32]) -> usize {
    distribution.iter().enumerate().fold(0, |best, (index, &p)|
        if p > distribution[best] { index } else { best })
}

fn increment(counts: &mut BTreeMap<String, u64>, key: &str) {
    *counts.entry(key.into()).or_default() += 1;
}

fn correct_relation(slot: &TerminalSlot<'_>, endpoint: &QueryEndpoint, label: usize) -> bool {
    endpoint.retained_relation.map_or(slot.raw_argmax == label, |fixed| fixed == label)
}

fn slot_bucket(slot: &TerminalSlot<'_>, endpoint: &QueryEndpoint, label: usize) -> &'static str {
    if endpoint.retained_relation.is_some_and(|fixed| fixed != label) { "retained_wrong_relation" }
    else if !correct_relation(slot, endpoint, label) { "raw_relation_not_gold" }
    else if slot.value.fact_probability < 0.5 { "fact_threshold_loss" }
    else if slot.value.duplicate_representative != Some(slot.query_index) { "duplicate_representative_loss" }
    else { "final_projection_or_energy_loss" }
}

fn stage(bucket: &str) -> &'static str {
    match bucket {
        "recovered" => "final_acceptance",
        "source_pair_unrated" => "source_pair_unrated",
        "final_projection_or_energy_loss" => "correct_relation_fact_and_duplicate_survived",
        "duplicate_representative_loss" => "correct_relation_fact_passed",
        "fact_threshold_loss" => "correct_relation_observed",
        "raw_relation_not_gold" => "terminal_endpoint_fact_row",
        "retained_wrong_relation" => "terminal_endpoint_wrong_retained_relation",
        "retained_no_relation" | "zero_mass_relation" => "terminal_endpoints_selected",
        "endpoint_pair_lost_before_terminal" => "earlier_endpoints_selected",
        "missing_inventory_endpoint" => "inventory_endpoint_missing",
        _ => "inventory_endpoints_covered",
    }
}


fn label_namespace(label: &str) -> Option<&str> {
    label.split_once(':').map(|(namespace, _)| namespace)
}

fn raw_rank(distribution: &[f32], label: usize) -> usize {
    let probability = distribution[label];
    1 + distribution.iter().enumerate().filter(|&(index, &p)|
        p > probability || (p == probability && index < label)).count()
}

fn best_raw_label(distribution: &[f32], eligible: impl Fn(usize) -> bool) -> Option<usize> {
    distribution.iter().enumerate().filter(|&(index, _)| eligible(index))
        .fold(None, |best: Option<usize>, (index, &p)|
            if best.is_none_or(|old| p > distribution[old]) { Some(index) } else { best })
}

fn relation_summary(distribution: &[f32], gold: usize, config: &RelationExtractorConfig) -> Value {
    let best = raw_argmax(distribution);
    let nr = config.no_relation_label();
    let gold_namespace = label_namespace(&config.ontology.labels[gold]);
    let next = best_raw_label(distribution,|index| index != best);
    let non_gold = if best != gold { Some(best) } else { next };
    let foreign = gold_namespace.and_then(|namespace| best_raw_label(distribution,|index| index != nr
        && label_namespace(&config.ontology.labels[index]).is_some_and(|candidate| candidate != namespace)));
    let describe = |index: usize| {
        let label = &config.ontology.labels[index];
        let namespace = label_namespace(label);
        json!({"label":label,"label_id":index,"namespace":namespace,"probability":distribution[index],
            "rank":raw_rank(distribution,index),"kind":if index == nr {"no_relation"}
                else if index == gold {"gold"} else {"wrong_positive"},
            "same_namespace_as_gold":(index != nr && namespace.is_some() && gold_namespace.is_some())
                .then_some(namespace == gold_namespace)})
    };
    json!({"gold_probability":distribution[gold],"gold_rank":raw_rank(distribution,gold),
        "gold_label":config.ontology.labels[gold],"gold_label_id":gold,"gold_namespace":gold_namespace,
        "argmax":describe(best),"next_ranked":next.map(describe),"best_non_gold":non_gold.map(describe),
        "best_different_namespace_positive":foreign.map(describe),
        "gold_minus_best_non_gold_probability":non_gold.map(|index| distribution[gold]-distribution[index]),
        "different_namespace_definition":"positive label with an explicit namespace different from explicit gold namespace; not a correctness threshold"})
}

fn endpoint_evidence(endpoint: &EndpointEvidence) -> Value {
    json!({"round":endpoint.round,"row":endpoint.row,"layout":endpoint.layout,"query":endpoint.query,
        "role":endpoint.role,"terminal":endpoint.terminal})
}

fn span_evidence(evidence: &SpanEvidence<'_>, extraction: &Extraction) -> Value {
    let union = evidence.union_indices.iter().map(|&index| &extraction.mention_union[index]);
    json!({"raw_union_matches":evidence.union_indices.len(),
        "head_matches":union.clone().filter(|mention| mention.head_score.is_some()).count(),
        "retained_matches":union.clone().filter(|mention| !mention.retained.is_empty()).count(),
        "kept_matches":union.clone().filter(|mention| mention.kept).count(),
        "discarded_matches":union.filter(|mention| !mention.kept).count(),
        "union_evidence":evidence.union_indices.iter().take(FUNNEL_EVIDENCE_LIMIT).map(|&index| {
            let mention = &extraction.mention_union[index];
            json!({"union_index":index,"row":mention.row,"document":mention.document,
                "head_score":mention.head_score,"kept":mention.kept,"retained_count":mention.retained.len(),
                "retained_evidence":mention.retained.iter().take(FUNNEL_EVIDENCE_LIMIT).map(|retained|
                    json!({"query":retained.query,"role":if retained.role == 0 {"subject"} else {"object"},
                        "writing_round":retained.writing_round,"endpoint_rounds":retained.endpoint_rounds}))
                    .collect::<Vec<_>>()})
        }).collect::<Vec<_>>(),
        "output_entity_count":evidence.output_entity_ids.len(),
        "output_entity_ids":evidence.output_entity_ids.iter().take(FUNNEL_EVIDENCE_LIMIT).collect::<Vec<_>>(),
        "query_endpoint_count":evidence.endpoints.len(),
        "subject_query_endpoint_count":evidence.endpoints.iter().filter(|endpoint| endpoint.role == "subject").count(),
        "object_query_endpoint_count":evidence.endpoints.iter().filter(|endpoint| endpoint.role == "object").count(),
        "terminal_query_endpoint_count":evidence.endpoints.iter().filter(|endpoint| endpoint.terminal).count(),
        "query_endpoint_evidence":evidence.endpoints.iter().take(FUNNEL_EVIDENCE_LIMIT).map(endpoint_evidence).collect::<Vec<_>>(),
        "terminal_query_endpoint_evidence":evidence.endpoints.iter().filter(|endpoint| endpoint.terminal)
            .take(FUNNEL_EVIDENCE_LIMIT).map(endpoint_evidence).collect::<Vec<_>>()})
}

fn boundary_distance(left: (usize,usize), right: (usize,usize)) -> usize {
    left.0.abs_diff(right.0).saturating_add(left.1.abs_diff(right.1))
}

fn overlap_bytes(left: (usize,usize), right: (usize,usize)) -> usize {
    left.1.min(right.1).saturating_sub(left.0.max(right.0))
}

fn wrong_boundary_evidence(candidate: (usize,usize), alias: (usize,usize),
    evidence: &SpanEvidence<'_>, extraction: &Extraction) -> Value {
    let overlap = overlap_bytes(candidate,alias);
    let union = (candidate.1-candidate.0)+(alias.1-alias.0)-overlap;
    json!({"span":[candidate.0,candidate.1],"nearest_gold_alias":[alias.0,alias.1],
        "exact_match":false,"counts_as_gold_match":false,"boundary_distance_bytes":boundary_distance(candidate,alias),
        "overlap_bytes":overlap,"overlaps":overlap > 0,"intersection_over_union":if union == 0 {0.0}
            else {overlap as f64/union as f64},
        "same_start":candidate.0 == alias.0,"same_end":candidate.1 == alias.1,
        "observed_sources":span_evidence(evidence,extraction)})
}

fn entity_funnel(example: &ProductionExample, extraction: &Extraction, endpoints: &[Endpoint<'_>],
    present: &BTreeSet<usize>, gold: &BTreeSet<(usize,usize,usize)>, terminal_round: Option<usize>)
    -> (Value, Vec<EntityFunnelSummary>) {
    let captured = extraction.mention_bank.is_some() || !extraction.mention_union.is_empty();
    let mut spans = BTreeMap::<(usize,usize),SpanEvidence<'_>>::new();
    for (index, mention) in extraction.mention_union.iter().enumerate().filter(|(_,mention)| mention.document == 0) {
        spans.entry((mention.raw_start,mention.raw_end)).or_default().union_indices.push(index);
    }
    for entity in &extraction.output.entities {
        for raw in std::iter::once((entity.span.start(),entity.span.end()))
            .chain(entity.mentions.iter().flatten().map(|span| (span.start(),span.end()))) {
            spans.entry(raw).or_default().output_entity_ids.insert(entity.id.as_str());
        }
    }
    for endpoint in endpoints {
        let e = endpoint.value;
        for (role, raw) in [("subject",e.subject_span),("object",e.object_span)] {
            if let Some(raw) = raw {
                spans.entry(raw).or_default().endpoints.push(EndpointEvidence {round:e.round,row:e.row,query:e.query,
                    layout:endpoint.layout,role,terminal:Some(e.round) == terminal_round && endpoint.layout == "relation"});
            }
        }
    }
    let mut reports = Vec::with_capacity(example.record.entities.len());
    let mut summaries = Vec::with_capacity(example.record.entities.len());
    let mut entity_flags = BTreeMap::new();
    let mut alias_flags = BTreeMap::new();
    let mut statuses = BTreeMap::new();
    let mut total_aliases = 0;
    for (entity_index, entity) in example.record.entities.iter().enumerate() {
        let aliases: BTreeSet<_> = entity.mentions.iter().map(|mention| (mention.start,mention.end)).collect();
        total_aliases += aliases.len();
        let mut alias_rows = Vec::with_capacity(aliases.len());
        let mut flags = BTreeMap::<&str,bool>::new();
        let mut covered_aliases = 0;
        let mut head_alias_count = 0;
        let mut retained_alias_count = 0;
        for &alias in &aliases {
            let empty = SpanEvidence::default();
            let evidence = spans.get(&alias).unwrap_or(&empty);
            let union = evidence.union_indices.iter().map(|&index| &extraction.mention_union[index]);
            let head = union.clone().any(|mention| mention.head_score.is_some());
            let retained = union.clone().any(|mention| !mention.retained.is_empty());
            head_alias_count += usize::from(head);
            retained_alias_count += usize::from(retained);
            let kept = union.clone().any(|mention| mention.kept);
            let discarded = union.clone().any(|mention| !mention.kept);
            let alias_inventory = !evidence.output_entity_ids.is_empty();
            covered_aliases += usize::from(alias_inventory);
            let alias_observations = [
                ("any_exact_raw_union",!evidence.union_indices.is_empty()),("any_exact_head",head),
                ("any_exact_retained",retained),("any_exact_head_only",union.clone()
                    .any(|mention| mention.head_score.is_some() && mention.retained.is_empty())),
                ("any_exact_retained_only",union.clone()
                    .any(|mention| mention.head_score.is_none() && !mention.retained.is_empty())),
                ("any_exact_stream_overlap",union.clone()
                    .any(|mention| mention.head_score.is_some() && !mention.retained.is_empty())),
                ("any_exact_kept_union",kept),("any_exact_discarded_union",discarded),
                ("final_inventory_exact",alias_inventory),("any_exact_query_endpoint",!evidence.endpoints.is_empty()),
                ("any_exact_terminal_query_endpoint",evidence.endpoints.iter().any(|endpoint| endpoint.terminal)),
            ];
            for &(name, observed) in &alias_observations {
                *flags.entry(name).or_default() |= observed;
                if observed { increment(&mut alias_flags,name); } else { alias_flags.entry(name.into()).or_default(); }
            }
            alias_rows.push(json!({"span":[alias.0,alias.1],"flags":alias_observations.into_iter().collect::<BTreeMap<_,_>>(),
                "evidence":span_evidence(evidence,extraction)}));
        }
        let get = |name: &str| flags.get(name).copied().unwrap_or(false);
        let inventory = get("final_inventory_exact");
        let raw_union = get("any_exact_raw_union");
        let kept = get("any_exact_kept_union");
        let discarded = get("any_exact_discarded_union");
        let status = if inventory { "final_inventory_present" }
            else if kept { "kept_union_missing_final_inventory" }
            else if raw_union { "exact_union_selection_discarded" }
            else if captured { "absent_from_both_captured_proposal_streams" }
            else { "proposal_streams_not_captured" };
        let mut nearest = None;
        let mut nearest_overlap = None;
        let mut overlapping_candidates = 0;
        for (&candidate, evidence) in &spans {
            if aliases.contains(&candidate) { continue; }
            let mut overlaps = false;
            for &alias in &aliases {
                let key = (boundary_distance(candidate,alias),candidate,alias);
                if nearest.as_ref().is_none_or(|(old,_)| key < *old) { nearest = Some((key,evidence)); }
                if overlap_bytes(candidate,alias) > 0 {
                    overlaps = true;
                    if nearest_overlap.as_ref().is_none_or(|(old,_)| key < *old) {
                        nearest_overlap = Some((key,evidence));
                    }
                }
            }
            overlapping_candidates += usize::from(overlaps);
        }
        flags.insert("inventory_alias_rescue",inventory && covered_aliases < aliases.len());
        flags.insert("scoring_inventory_covered",present.contains(&entity_index));
        for (&name, &observed) in &flags {
            if observed { increment(&mut entity_flags,name); } else { entity_flags.entry(name.into()).or_default(); }
        }
        increment(&mut statuses,status);
        reports.push(json!({"entity_index":entity_index,"source_entity_id":entity.id,
            "source_mention_count":entity.mentions.len(),"alias_count":aliases.len(),
            "positive_gold_triple_count":gold.iter().filter(|&&(subject,object,_)|
                subject == entity_index || object == entity_index).count(),
            "inventory_status":status,"flags":flags,"aliases":alias_rows,"inventory_alias_count":covered_aliases,
            "head_alias_count":head_alias_count,"retained_alias_count":retained_alias_count,
            "overlapping_wrong_boundary_candidate_count":overlapping_candidates,
            "nearest_wrong_boundary_candidate":nearest.map(|((_,candidate,alias),evidence)|
                wrong_boundary_evidence(candidate,alias,evidence,extraction)),
            "nearest_overlapping_wrong_boundary_candidate":nearest_overlap.map(|((_,candidate,alias),evidence)|
                wrong_boundary_evidence(candidate,alias,evidence,extraction))}));
        summaries.push(EntityFunnelSummary {status,alias_count:aliases.len(),raw_union,kept,discarded,inventory,
            head_alias_count,retained_alias_count,inventory_alias_count:covered_aliases});
    }
    (json!({"schema_version":1,"proposal_stream_capture":if captured {"captured_union"} else {"not_captured"},
        "raw_topk_preproposal":"not_observable_in_existing_capture","evidence_limit":FUNNEL_EVIDENCE_LIMIT,
        "mention_bank_counts":extraction.mention_bank,
        "counts":{"entities":reports.len(),"aliases":total_aliases,"entity_flags":entity_flags,
            "alias_flags":alias_flags,"inventory_statuses":statuses},"entities":reports,
        "semantics":{"identity":"native entity index; aliases deduplicated within entity only; entities counted once per document row",
            "proposal_absence":"no exact alias in either captured union stream; raw preproposal top-K/head failure is not observable",
            "discarded":"exact union mention has kept=false after linked-entity selection/cap; not a learned linker error",
            "kept_missing":"exact kept union alias absent from final output inventory; cause not observable",
            "alias_rescue":"at least one but not every exact alias occurs in final inventory",
            "boundary_diagnostics":"nearest non-exact observed span by sum of absolute start/end byte errors, then span/alias order; overlap never counts as exact",
            "evidence":"counts cover all matches; evidence arrays are bounded; retained provenance omits writing-score tensors"}}),summaries)
}

/// `duplicate_links` indexes all prepared Fact rows, not the final SlotReport list.
/// Scope: the A5 proposed fixed-pair relation layout, whose physical row is zero.
/// Its final prepare call appends a query-ordered endpoint suffix. NONE remains a
/// Fact row, whereas retained NR and zero mass do not.
fn captured_duplicates(diagnostics: &ExtractionDiagnostics, terminal_round: usize,
    queries: usize, slots: &BTreeMap<usize, TerminalSlot<'_>>) -> Result<CapturedDuplicates, String> {
    if diagnostics.fact_probabilities.is_empty() && diagnostics.duplicate_representatives.is_empty()
        && diagnostics.duplicate_links.is_empty() {
        return Err("captured Fact-row metadata is unavailable".into());
    }
    let first = diagnostics.query_endpoints.len().checked_sub(queries)
        .ok_or("gold-pair trace duplicate capture lacks the final head-batch endpoint suffix")?;
    let suffix = &diagnostics.query_endpoints[first..];
    if queries == 0 || suffix.iter().enumerate().any(|(query, endpoint)|
        endpoint.row != 0 || endpoint.query != query || endpoint.round != terminal_round) {
        return Err("gold-pair trace duplicate capture has an inconsistent physical head-batch endpoint suffix".into());
    }
    let fact_rows: Vec<_> = suffix.iter().filter(|endpoint| !endpoint.retained_no_relation && !endpoint.zero_mass).collect();
    if diagnostics.fact_probabilities.len() != fact_rows.len()
        || diagnostics.duplicate_representatives.len() != fact_rows.len() {
        return Err("gold-pair trace duplicate Fact-row arrays do not match the captured live head-batch endpoints".into());
    }
    let query_index = |endpoint: &QueryEndpoint| endpoint.query;
    let mut graph = CapturedDuplicates {fact_rows:fact_rows.len(),fact_row_for_query:BTreeMap::new(),
        edges:Vec::new(),adjacency:BTreeMap::new(),component_for_query:BTreeMap::new(),components:Vec::new()};
    for (index, endpoint) in fact_rows.iter().enumerate() {
        let probability = diagnostics.fact_probabilities[index];
        if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
            return Err("gold-pair trace duplicate capture has an invalid Fact probability".into());
        }
        let active = probability >= 0.5 && endpoint.subject_span.is_some() && endpoint.object_span.is_some();
        let representative = diagnostics.duplicate_representatives[index];
        if representative.is_some() != active || representative.is_some_and(|target| target >= fact_rows.len()) {
            return Err("gold-pair trace duplicate representative does not identify an active captured Fact row".into());
        }
        if endpoint.subject_span.is_none() || endpoint.object_span.is_none() { continue; }
        let query = query_index(endpoint);
        let slot = slots.get(&query).ok_or("gold-pair trace duplicate Fact row lacks its terminal SlotReport")?;
        if probability != slot.value.fact_probability
            || representative.map(|target| query_index(fact_rows[target])) != slot.value.duplicate_representative {
            return Err("gold-pair trace duplicate Fact-row/query mapping disagrees with the terminal SlotReport".into());
        }
        graph.fact_row_for_query.insert(query,index);
        if active { graph.adjacency.insert(query,Vec::new()); }
    }
    if graph.fact_row_for_query.len() != slots.len() {
        return Err("gold-pair trace duplicate Fact-row mapping does not cover all terminal SlotReports".into());
    }
    let mut seen_edges = BTreeSet::new();
    for &(left, right, probability) in &diagnostics.duplicate_links {
        if left >= fact_rows.len() || right >= fact_rows.len() || left == right
            || !probability.is_finite() || !(0.5..=1.0).contains(&probability)
            || !seen_edges.insert((left.min(right),left.max(right))) {
            return Err("gold-pair trace duplicate link has an invalid captured Fact-row identity/probability".into());
        }
        let (a,b) = (fact_rows[left],fact_rows[right]);
        if a.row != b.row || a.document != b.document
            || a.subject_span.is_none() || a.object_span.is_none() || b.subject_span.is_none() || b.object_span.is_none()
            || diagnostics.fact_probabilities[left] < 0.5 || diagnostics.fact_probabilities[right] < 0.5
            || diagnostics.duplicate_representatives[left] != diagnostics.duplicate_representatives[right] {
            return Err("gold-pair trace duplicate link is inconsistent with its active captured component".into());
        }
        let (a_query,b_query) = (query_index(a),query_index(b));
        let edge = graph.edges.len();
        graph.edges.push(DuplicateEdge {left:a_query,right:b_query,left_fact_row:left,right_fact_row:right,probability});
        graph.adjacency.get_mut(&a_query).ok_or("gold-pair trace duplicate source is not a terminal active row")?
            .push((b_query,edge));
        graph.adjacency.get_mut(&b_query).ok_or("gold-pair trace duplicate target is not a terminal active row")?
            .push((a_query,edge));
    }
    for adjacent in graph.adjacency.values_mut() { adjacent.sort_unstable_by_key(|&(query,_)| query); }
    for &root in graph.adjacency.keys() {
        if graph.component_for_query.contains_key(&root) { continue; }
        let component_index = graph.components.len();
        let mut queue = VecDeque::from([root]);
        let mut component_queries = Vec::new();
        graph.component_for_query.insert(root,component_index);
        while let Some(query) = queue.pop_front() {
            component_queries.push(query);
            for &(neighbor,_) in &graph.adjacency[&query] {
                if let std::collections::btree_map::Entry::Vacant(entry) = graph.component_for_query.entry(neighbor) {
                    entry.insert(component_index);
                    queue.push_back(neighbor);
                }
            }
        }
        component_queries.sort_unstable();
        let representative = slots[&root].value.duplicate_representative
            .ok_or("gold-pair trace duplicate active component lacks its representative")?;
        if !component_queries.contains(&representative)
            || component_queries.iter().any(|query| slots[query].value.duplicate_representative != Some(representative)) {
            return Err("gold-pair trace duplicate captured links do not connect the reported representative/component".into());
        }
        graph.components.push(DuplicateComponent {representative,queries:component_queries,edges:Vec::new()});
    }
    for (edge_index, edge) in graph.edges.iter().enumerate() {
        graph.components[graph.component_for_query[&edge.left]].edges.push(edge_index);
    }
    Ok(graph)
}

fn duplicate_edge(edge: &DuplicateEdge, index_to_query: &BTreeMap<usize,usize>) -> Value {
    json!({"left_query_index":edge.left,"right_query_index":edge.right,
        "left_query":index_to_query[&edge.left],"right_query":index_to_query[&edge.right],
        "left_fact_row_index":edge.left_fact_row,"right_fact_row_index":edge.right_fact_row,
        "probability":edge.probability})
}

fn duplicate_path(capture: &Result<CapturedDuplicates,String>, source: usize,
    index_to_query: &BTreeMap<usize,usize>, moved: bool) -> Option<Value> {
    let graph = match capture {
        Ok(graph) => graph,
        Err(reason) => return moved.then(|| json!({"capture_status":"not_observable","reason":reason,
            "source_query_index":source})),
    };
    let component = &graph.components[*graph.component_for_query.get(&source)?];
    if component.queries.len() == 1 { return None; }
    let target = component.representative;
    let mut parents = BTreeMap::new();
    let mut queue = VecDeque::from([source]);
    parents.insert(source,(source,usize::MAX));
    while let Some(query) = queue.pop_front() {
        if query == target { break; }
        for &(neighbor, edge) in &graph.adjacency[&query] {
            if let std::collections::btree_map::Entry::Vacant(entry) = parents.entry(neighbor) {
                entry.insert((query,edge));
                queue.push_back(neighbor);
            }
        }
    }
    let mut path_queries = vec![target];
    let mut path_edges = Vec::new();
    let mut cursor = target;
    while cursor != source {
        let &(previous,edge) = &parents[&cursor];
        path_edges.push(edge);
        path_queries.push(previous);
        cursor = previous;
    }
    path_queries.reverse();
    path_edges.reverse();
    Some(json!({"capture_status":"validated_captured_links","component_id":target,
        "source_query_index":source,"representative_query_index":target,
        "connection":if source == target {"representative_self"} else if path_edges.len() == 1 {"direct_edge"}
            else {"transitive_path"},
        "path_query_indices":path_queries,
        "path_queries":path_queries.iter().map(|index| index_to_query[index]).collect::<Vec<_>>(),
        "path_edges":path_edges.iter().map(|&edge| duplicate_edge(&graph.edges[edge],index_to_query)).collect::<Vec<_>>(),
        "path_selection":"shortest captured-link path with ascending query-index traversal; not a causal ordering"}))
}

fn preprojection_positive(slot: &TerminalSlot<'_>, endpoint: &QueryEndpoint) -> (Option<usize>, &'static str) {
    if let Some(label) = endpoint.retained_relation { (Some(label),"captured_retained_relation") }
    else if !slot.value.emitted { (Some(slot.label),"non_emitted_report_preserves_prepared_positive_label") }
    else { (None,"unobservable_for_unfixed_emitted_representative") }
}

fn duplicate_components(capture: &Result<CapturedDuplicates,String>, slots: &BTreeMap<usize,TerminalSlot<'_>>,
    terminal_endpoints: &BTreeMap<usize,&Endpoint<'_>>, index_to_query: &BTreeMap<usize,usize>,
    gold: &BTreeSet<(usize,usize,usize)>, config: &RelationExtractorConfig) -> Value {
    let graph = match capture {
        Ok(graph) => graph,
        Err(reason) => return json!({"capture_status":"not_observable","reason":reason,"components":[]}),
    };
    let gold_pairs: BTreeSet<_> = gold.iter().map(|&(subject,object,_)| (subject,object)).collect();
    let components: Vec<_> = graph.components.iter().filter(|component| component.queries.len() > 1
        && component.queries.iter().any(|query| {
            let slot = &slots[query];
            slot.subjects.iter().any(|subject| slot.objects.iter().any(|object| gold_pairs.contains(&(*subject,*object))))
        })).map(|component| {
            json!({"component_id":component.representative,"representative_query_index":component.representative,
                "nodes":component.queries.iter().map(|query| {
                    let slot = &slots[query];
                    let endpoint = terminal_endpoints[&index_to_query[query]].value;
                    let (positive, provenance) = preprojection_positive(slot,endpoint);
                    let raw_positive = best_raw_label(&slot.value.distribution,|label| label != config.no_relation_label());
                    json!({"query_index":query,"query":index_to_query[query],"fact_row_index":graph.fact_row_for_query[query],
                        "subject_entity_id":slot.value.subject_entity_id,"object_entity_id":slot.value.object_entity_id,
                        "subject_span":[slot.value.subject_span.start(),slot.value.subject_span.end()],
                        "object_span":[slot.value.object_span.start(),slot.value.object_span.end()],
                        "retained_relation":endpoint.retained_relation.map(|label| config.ontology.labels[label].as_str()),
                        "retained_relation_id":endpoint.retained_relation,
                        "preprojection_positive_label":positive.map(|label| config.ontology.labels[label].as_str()),
                        "preprojection_positive_label_id":positive,"preprojection_positive_label_provenance":provenance,
                        "preprojection_to_reported_label_changed":positive.map(|label| label != slot.label),
                        "raw_positive_argmax_label":raw_positive.map(|label| config.ontology.labels[label].as_str()),
                        "raw_positive_argmax_probability":raw_positive.map(|label| slot.value.distribution[label]),
                        "reported_predicate_id":slot.value.predicate_id,"emitted":slot.value.emitted,
                        "final_emitted_label":slot.value.emitted.then_some(slot.value.predicate_id.as_str()),
                        "fact_probability":slot.value.fact_probability,
                        "duplicate_representative_query_index":slot.value.duplicate_representative})
                }).collect::<Vec<_>>(),
                "edges":component.edges.iter().map(|&edge| duplicate_edge(&graph.edges[edge],index_to_query)).collect::<Vec<_>>()})
        }).collect();
    json!({"capture_status":"validated_captured_links","captured_fact_rows":graph.fact_rows,
        "terminal_components":graph.components.len(),"gold_touching_nontrivial_components":components.len(),"components":components,
        "semantics":{"index_mapping":"validated A5 proposed fixed-pair final endpoint suffix excluding retained NR/zero mass; mapped Fact scores/representatives reconcile to terminal SlotReports",
            "links":"all captured positive Duplicate edges (existing >=0.5 decision); rejected pair probabilities are not captured",
            "identity":"resolved entity ID strings come directly from SlotReports; no native-ID equality determines edges, paths, or representatives",
            "preprojection":"retained R proves the prepared label; decide_outputs_at_threshold initializes result.labels from FactRow.positive_label and updates only emitted representatives; extract copies those labels to SlotReports, so a non-emitted report preserves the prepared label",
            "raw_positive":"argmax excluding NR is diagnostic only, not proof of the allowed-mask/preprojection label",
            "components":"complete captured terminal components touching an exact positive gold pair, stored once; paths reference component_id"}})
}

fn slot_details(slot: &TerminalSlot<'_>, endpoint: &QueryEndpoint, subject: usize, object: usize,
    label: usize, config: &RelationExtractorConfig, all_slots: &BTreeMap<usize, TerminalSlot<'_>>,
    index_to_query: &BTreeMap<usize, usize>, limited: &BTreeSet<usize>,
    duplicates: &Result<CapturedDuplicates,String>) -> Value {
    let report = slot.value;
    let gold_p = report.distribution[label];
    let raw_relation_summary = relation_summary(&report.distribution,label,config);
    let pair_matches = |other: &TerminalSlot<'_>|
        other.subjects.contains(&subject) && other.objects.contains(&object);
    let target = report.duplicate_representative.and_then(|index| all_slots.get(&index).map(|target| {
        json!({"query_index":index,"query":index_to_query[&index],
            "subject_span":[target.value.subject_span.start(),target.value.subject_span.end()],
            "object_span":[target.value.object_span.start(),target.value.object_span.end()],
            "matches_gold_pair":pair_matches(target),"reported_predicate_id":target.value.predicate_id,
            "final_emitted_label":target.value.emitted.then_some(target.value.predicate_id.as_str()),
            "emits_gold_triple":pair_matches(target) && target.label == label && target.value.emitted,
            "endpoint_move":if pair_matches(target) {"same_native_pair"} else {"different_native_pair"}})
    }));
    json!({"query_index":slot.query_index,"scoring_pair_matches":pair_matches(slot),
        "subject_span":[report.subject_span.start(),report.subject_span.end()],
        "object_span":[report.object_span.start(),report.object_span.end()],
        "raw_gold_probability":gold_p,"raw_gold_rank":raw_relation_summary["gold_rank"],
        "raw_relation_summary":raw_relation_summary,
        "raw_argmax_label":config.ontology.labels[slot.raw_argmax],"raw_argmax_label_id":slot.raw_argmax,
        "raw_argmax_probability":report.distribution[slot.raw_argmax],
        "raw_argmax_kind":if slot.raw_argmax == config.no_relation_label() {"no_relation"}
            else if slot.raw_argmax == label {"gold"} else {"wrong_positive"},
        "retained_label_conflict":endpoint.retained_relation.is_some_and(|fixed| fixed != label),
        "retained_label_conflict_with_raw_gold":slot.raw_argmax == label
            && endpoint.retained_relation.is_some_and(|fixed| fixed != label),
        "correct_relation_evidence":correct_relation(slot,endpoint,label),
        "fact_probability":report.fact_probability,"fact_passed":report.fact_probability >= 0.5,
        "duplicate_representative_query_index":report.duplicate_representative,
        "duplicate_is_self":report.duplicate_representative == Some(slot.query_index),"duplicate_target":target,
        "duplicate_link_trace":if pair_matches(slot) {duplicate_path(duplicates,slot.query_index,index_to_query,
            report.duplicate_representative.is_some_and(|target| target != slot.query_index))} else {None},
        "reported_predicate_id":report.predicate_id,"emitted":report.emitted,
        "final_emitted_label":report.emitted.then_some(report.predicate_id.as_str()),
        "final_label":if report.emitted {Some(report.predicate_id.as_str())}
            else if report.fact_probability >= 0.5 && report.duplicate_representative == Some(slot.query_index) {
                Some(config.ontology.no_relation.as_str())
            } else {None},
        "hard_constraint_repair":report.hard_constraint_repair,
        "limited_search_conflict":limited.contains(&slot.query_index),
        "stage_bucket_if_not_rescued":if !pair_matches(slot) {"endpoint_pair_not_gold"}
            else if report.emitted && slot.label == label {"recovered"} else {slot_bucket(slot,endpoint,label)},
        "final_selection_attribution":"projection_vs_energy_not_observable"})
}

/// Consume already captured CPU diagnostics using the same source-rated exact score.
/// Missing capture or inconsistent query identity is an error, never an empty trace.
pub(crate) fn trace_document(example: &ProductionExample, extraction: &Extraction,
    config: &RelationExtractorConfig) -> Result<Value, String> {
    if example.record.split != "validation" {
        return Err("gold-pair trace requires validation records; no test split is permitted".into());
    }
    let diagnostics = extraction.diagnostics.as_ref().ok_or("gold-pair trace requires capture_diagnostics")?;
    if extraction.round_readouts.is_empty() {
        return Err("gold-pair trace requires record_round_readouts and actual cached rounds".into());
    }
    if diagnostics.report_slot_indices.len() != extraction.slots.len() {
        return Err("gold-pair trace captured report query identities differ from slots".into());
    }
    let labels: BTreeMap<_, _> = config.ontology.labels.iter().enumerate().map(|(i, l)| (l.as_str(), i)).collect();
    let nr = config.no_relation_label();
    let gold: BTreeSet<_> = example.gold.iter().filter(|g| g.label != nr)
        .map(|g| (g.subject, g.object, g.label)).collect();
    if gold.iter().any(|&(s, o, l)| s >= example.record.entities.len() || o >= example.record.entities.len()
        || l >= config.ontology.labels.len()) {
        return Err("gold-pair trace has a gold identity outside the native inventory/ontology".into());
    }
    let mut readouts = BTreeMap::new();
    for readout in &extraction.round_readouts {
        if readout.round == 0 || readouts.insert(readout.round, readout).is_some() {
            return Err("gold-pair trace has duplicate or nonpositive cached readout rounds".into());
        }
        if readout.facts.iter().any(|fact| !labels.contains_key(fact.predicate_id.as_str())) {
            return Err("gold-pair trace cached readout label is outside the ontology".into());
        }
    }
    let mut endpoints = Vec::with_capacity(diagnostics.query_endpoints.len());
    let mut seen = BTreeSet::new();
    for endpoint in &diagnostics.query_endpoints {
        if endpoint.document != 0 || !readouts.contains_key(&endpoint.round)
            || !seen.insert((endpoint.round, endpoint.query)) {
            return Err("gold-pair trace endpoint capture has missing rounds, duplicate queries, or multiple documents".into());
        }
        if endpoint.subject_none != endpoint.subject_span.is_none() || endpoint.object_none != endpoint.object_span.is_none()
            || endpoint.retained_no_relation != (endpoint.retained_relation == Some(nr))
            || endpoint.retained_relation.is_some_and(|label| label >= config.ontology.labels.len()) {
            return Err("gold-pair trace endpoint exclusion/retention metadata is inconsistent".into());
        }
        endpoints.push(Endpoint {value:endpoint,layout:layout(config,extraction,endpoint.round),
            subjects:exact_entity_matches(&example.record,endpoint.subject_span.into_iter()),
            objects:exact_entity_matches(&example.record,endpoint.object_span.into_iter())});
    }
    endpoints.sort_by_key(|endpoint| (endpoint.value.round, endpoint.value.query));
    let terminal_round = readouts.keys().rev().find(|&&round| layout(config,extraction,round) == "relation").copied();
    let terminal_endpoints: BTreeMap<_, _> = endpoints.iter()
        .filter(|endpoint| Some(endpoint.value.round) == terminal_round)
        .map(|endpoint| (endpoint.value.query, endpoint)).collect();
    let terminal_count = usize::try_from(extraction.output_diagnostics.queries)
        .map_err(|_| "gold-pair trace terminal query count overflows usize")?;
    if terminal_endpoints.len() != terminal_count || terminal_endpoints.keys().copied().ne(0..terminal_count) {
        return Err("gold-pair trace is missing actual terminal query endpoints".into());
    }
    // extract_mode builds a single-document, unpadded plan. Batched A4 cached rounds
    // flatten [round-row, query]; A5 relation rounds keep physical row zero.
    let terminal_row = terminal_endpoints.values().next().map_or(0, |endpoint| endpoint.value.row);
    if terminal_endpoints.values().any(|endpoint| endpoint.value.row != terminal_row) {
        return Err("gold-pair trace terminal endpoint rows disagree".into());
    }
    let offset = terminal_row.checked_mul(terminal_count).ok_or("gold-pair trace query offset overflow")?;
    let index_to_query: BTreeMap<_, _> = terminal_endpoints.keys().map(|&query| (offset + query, query)).collect();
    let provided = extraction.mode == ExtractionMode::ProvidedEntities;
    let bank = native_entities(example,extraction,provided);
    let present: BTreeSet<_> = bank.values().flatten().copied().collect();
    let mut slots = BTreeMap::new();
    for (report, &index) in extraction.slots.iter().zip(&diagnostics.report_slot_indices) {
        let &query = index_to_query.get(&index).ok_or("gold-pair trace slot query identity has no terminal endpoint")?;
        let endpoint = terminal_endpoints[&query].value;
        if endpoint.subject_span != Some((report.subject_span.start(),report.subject_span.end()))
            || endpoint.object_span != Some((report.object_span.start(),report.object_span.end()))
            || endpoint.retained_no_relation || endpoint.zero_mass {
            return Err("gold-pair trace slot disagrees with its pre-exclusion terminal endpoints".into());
        }
        if report.distribution.len() != config.ontology.labels.len() || report.distribution.is_empty()
            || report.distribution.iter().any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
            || !report.fact_probability.is_finite() || !(0.0..=1.0).contains(&report.fact_probability) {
            return Err("gold-pair trace slot has missing or invalid cached probabilities".into());
        }
        let label = *labels.get(report.predicate_id.as_str()).ok_or("gold-pair trace slot label is outside ontology")?;
        let (subjects,objects) = native_slot_matches(example,report,provided,&bank);
        let slot = TerminalSlot {value:report,query_index:index,subjects:subjects.into_owned(),objects:objects.into_owned(),
            label,raw_argmax:raw_argmax(&report.distribution)};
        if slots.insert(index,slot).is_some() { return Err("gold-pair trace has duplicate captured slot query indices".into()); }
    }
    for (&query, endpoint) in &terminal_endpoints {
        let e = endpoint.value;
        if e.subject_span.is_some() && e.object_span.is_some() && !e.retained_no_relation && !e.zero_mass
            && !slots.contains_key(&(offset + query)) {
            return Err("gold-pair trace terminal live endpoint pair is missing its SlotReport".into());
        }
    }
    if slots.values().any(|slot| slot.value.duplicate_representative.is_some_and(|target| !slots.contains_key(&target))) {
        return Err("gold-pair trace Duplicate representative is missing its terminal SlotReport".into());
    }
    if slots.values().any(|slot| {
        let passed = slot.value.fact_probability >= 0.5;
        (passed && slot.value.duplicate_representative.is_none())
            || (slot.value.emitted && (!passed || slot.value.duplicate_representative != Some(slot.query_index)))
    }) {
        return Err("gold-pair trace cached emission/Fact/Duplicate decisions disagree".into());
    }
    if extraction.step_checks.iter().any(|check| !readouts.contains_key(&check.step)) {
        return Err("gold-pair trace is missing a cached readout for an actual refinement round".into());
    }
    let mut by_round = BTreeMap::<usize,Vec<&Endpoint<'_>>>::new();
    let mut by_query = BTreeMap::<(&str,usize),Vec<&Endpoint<'_>>>::new();
    for endpoint in &endpoints {
        by_round.entry(endpoint.value.round).or_default().push(endpoint);
        by_query.entry((endpoint.layout,endpoint.value.query)).or_default().push(endpoint);
    }
    let mut round_inventory = BTreeMap::new();
    let mut round_emitted = BTreeMap::<usize,BTreeMap<(usize,usize,usize),BTreeSet<usize>>>::new();
    for (&round, readout) in &readouts {
        round_inventory.insert(round,exact_entity_matches(&example.record,
            readout.mentions.iter().map(|span| (span.start(),span.end()))));
        let mut emitted = BTreeMap::<_,BTreeSet<usize>>::new();
        for fact in readout.facts.iter().filter(|fact| fact.emitted) {
            let subjects = exact_entity_matches(&example.record,fact.subject_span.iter().map(|span| (span.start(),span.end())));
            let objects = exact_entity_matches(&example.record,fact.object_span.iter().map(|span| (span.start(),span.end())));
            let label = labels[fact.predicate_id.as_str()];
            for &subject in &subjects { for &object in &objects {
                emitted.entry((subject,object,label)).or_default().insert(fact.query);
            }}
        }
        round_emitted.insert(round,emitted);
    }
    let limited: BTreeSet<_> = diagnostics.limited_search_conflicts.iter().copied().collect();
    let duplicate_capture = match terminal_round {
        Some(round) if config.is_a5() && config.mentions_first.entity_bank_on && !provided
            && extraction.mention_bank.is_some() && terminal_row == 0 && round > 3 =>
                captured_duplicates(diagnostics,round,terminal_count,&slots),
        _ => Err("outside the captured A5 proposed fixed-pair relation layout".into()),
    };
    let rated: BTreeSet<_> = example.candidate_pairs.iter().copied().collect();
    let mut bucket_counts: BTreeMap<String,u64> = BUCKETS.iter().map(|&bucket| (bucket.into(),0)).collect();
    let mut legacy_counts: BTreeMap<String,u64> = ["recovered","missing_span","wrong_boundary_or_no_answer","wrong_relation"]
        .into_iter().map(|bucket| (bucket.into(),0)).collect();
    let mut stages = BTreeMap::new();
    let mut triples = Vec::with_capacity(gold.len());
    let mut recovered_count = 0u64;
    let (mut funnel, entity_summaries) = entity_funnel(example,extraction,&endpoints,&present,&gold,terminal_round);
    let mut gold_triple_funnel_flags = BTreeMap::new();
    let mut missed_triple_funnel_flags = BTreeMap::new();
    let mut triple_endpoint_statuses = BTreeMap::new();
    for &(subject, object, label) in &gold {
        let matching_slots: Vec<_> = slots.values().filter(|slot|
            slot.subjects.contains(&subject) && slot.objects.contains(&object)).collect();
        let matching_terminal: Vec<_> = terminal_endpoints.values().filter(|endpoint|
            endpoint.subjects.contains(&subject) && endpoint.objects.contains(&object)).collect();
        let selected_any = endpoints.iter().any(|endpoint|
            endpoint.subjects.contains(&subject) && endpoint.objects.contains(&object));
        let inventory_covered = present.contains(&subject) && present.contains(&object);
        let rated_pair = rated.contains(&(subject,object));
        let recovered_queries: Vec<_> = matching_slots.iter().filter(|slot|
            rated_pair && slot.label == label && slot.value.emitted).map(|slot| index_to_query[&slot.query_index]).collect();
        let recovered = !recovered_queries.is_empty();
        let mut bucket = if recovered { "recovered" } else if !rated_pair { "source_pair_unrated" }
            else if !matching_terminal.is_empty() {
                if matching_terminal.iter().any(|endpoint| endpoint.value.retained_no_relation) { "retained_no_relation" }
                else { "zero_mass_relation" }
            } else if selected_any { "endpoint_pair_lost_before_terminal" }
            else if !inventory_covered { "missing_inventory_endpoint" } else { "endpoint_pair_never_selected" };
        if !recovered && rated_pair {
            for slot in &matching_slots {
                let query = index_to_query[&slot.query_index];
                let candidate = slot_bucket(slot,terminal_endpoints[&query].value,label);
                if BUCKETS.iter().position(|&b| b == candidate) < BUCKETS.iter().position(|&b| b == bucket) { bucket = candidate; }
            }
        }
        let legacy = if recovered { "recovered" } else if !inventory_covered { "missing_span" }
            else if matching_slots.is_empty() { "wrong_boundary_or_no_answer" } else { "wrong_relation" };
        increment(&mut bucket_counts,bucket); increment(&mut legacy_counts,legacy); increment(&mut stages,stage(bucket));
        recovered_count += u64::from(recovered);
        let subject_funnel = &entity_summaries[subject];
        let object_funnel = &entity_summaries[object];
        let endpoint_statuses = [subject_funnel.status,object_funnel.status];
        let funnel_flags = [
            ("both_endpoints_exact_raw_union",subject_funnel.raw_union && object_funnel.raw_union),
            ("both_endpoints_exact_kept_union",subject_funnel.kept && object_funnel.kept),
            ("both_endpoints_final_inventory_exact",subject_funnel.inventory && object_funnel.inventory),
            ("any_endpoint_missing_final_inventory",!subject_funnel.inventory || !object_funnel.inventory),
            ("any_endpoint_absent_from_both_captured_streams",
                endpoint_statuses.contains(&"absent_from_both_captured_proposal_streams")),
            ("any_endpoint_selection_discarded",endpoint_statuses.contains(&"exact_union_selection_discarded")),
            ("any_endpoint_kept_missing_final_inventory",endpoint_statuses.contains(&"kept_union_missing_final_inventory")),
            ("any_endpoint_proposal_streams_not_captured",endpoint_statuses.contains(&"proposal_streams_not_captured")),
        ];
        for &(name, observed) in &funnel_flags {
            if observed { increment(&mut gold_triple_funnel_flags,name); }
            else { gold_triple_funnel_flags.entry(name.into()).or_default(); }
            if !recovered && observed { increment(&mut missed_triple_funnel_flags,name); }
            else { missed_triple_funnel_flags.entry(name.into()).or_default(); }
        }
        for status in endpoint_statuses { increment(&mut triple_endpoint_statuses,status); }
        let mut round_rows = Vec::with_capacity(readouts.len());
        for &round in readouts.keys() {
            let round_endpoints = by_round.get(&round).map_or(&[][..],Vec::as_slice);
            let subject_queries: Vec<_> = round_endpoints.iter().filter(|endpoint| endpoint.subjects.contains(&subject)).map(|e| e.value.query).collect();
            let object_queries: Vec<_> = round_endpoints.iter().filter(|endpoint| endpoint.objects.contains(&object)).map(|e| e.value.query).collect();
            let pair_queries: Vec<_> = round_endpoints.iter().filter(|endpoint|
                endpoint.subjects.contains(&subject) && endpoint.objects.contains(&object)).map(|e| e.value.query).collect();
            let inventory = &round_inventory[&round];
            let empty_queries = BTreeSet::new();
            let emitted_gold_queries = round_emitted[&round].get(&(subject,object,label)).unwrap_or(&empty_queries);
            round_rows.push(json!({"round":round,"layout":layout(config,extraction,round),
                "inventory":{"subject_covered":inventory.contains(&subject),"object_covered":inventory.contains(&object)},
                "subject_queries":subject_queries,"object_queries":object_queries,"selected_pair_queries":pair_queries,
                "retained_no_relation_pair_queries":round_endpoints.iter().filter(|endpoint| endpoint.subjects.contains(&subject)
                    && endpoint.objects.contains(&object) && endpoint.value.retained_no_relation).map(|e| e.value.query).collect::<Vec<_>>(),
                "zero_mass_pair_queries":round_endpoints.iter().filter(|endpoint| endpoint.subjects.contains(&subject)
                    && endpoint.objects.contains(&object) && endpoint.value.zero_mass).map(|e| e.value.query).collect::<Vec<_>>(),
                "emitted_gold_queries":emitted_gold_queries}));
        }
        let candidates: BTreeSet<_> = endpoints.iter().filter(|endpoint| endpoint.subjects.contains(&subject) || endpoint.objects.contains(&object)
            || (Some(endpoint.value.round) == terminal_round && slots.get(&(offset + endpoint.value.query)).is_some_and(|slot|
                slot.subjects.contains(&subject) && slot.objects.contains(&object))))
            .map(|endpoint| (endpoint.layout,endpoint.value.query)).collect();
        let mut candidate_rows = Vec::with_capacity(candidates.len());
        for (candidate_layout, query) in candidates {
            let observations = &by_query[&(candidate_layout,query)];
            let pair_match = |e: &&Endpoint<'_>| e.subjects.contains(&subject) && e.objects.contains(&object);
            let terminal = terminal_endpoints.get(&query).filter(|e| e.layout == candidate_layout);
            let terminal_slot = terminal.and_then(|endpoint| slots.get(&(offset + query)).map(|slot|
                slot_details(slot,endpoint.value,subject,object,label,config,&slots,&index_to_query,&limited,&duplicate_capture)));
            candidate_rows.push(json!({"layout":candidate_layout,"query":query,
                "raw_relation_summary_status":if terminal_slot.is_some() {"cached_terminal_slot"}
                    else {"not_observable_no_terminal_slot"},
                "first_selected_pair_round":observations.iter().find(|e| pair_match(e)).map(|e| e.value.round),
                "first_retained_no_relation_observed_round":observations.iter().find(|e| e.value.retained_no_relation).map(|e| e.value.round),
                "first_pair_retained_no_relation_observed_round":observations.iter().find(|e| pair_match(e) && e.value.retained_no_relation).map(|e| e.value.round),
                "observations":observations.iter().map(|endpoint| {
                    let e = endpoint.value;
                    let fact = readouts[&e.round].facts.iter().find(|fact| fact.query == query);
                    json!({"round":e.round,"row":e.row,"subject_span":e.subject_span,"object_span":e.object_span,
                        "subject_matches":endpoint.subjects.contains(&subject),"object_matches":endpoint.objects.contains(&object),
                        "pair_matches":pair_match(endpoint),"retained_relation":e.retained_relation.map(|label| config.ontology.labels[label].as_str()),
                        "retained_relation_id":e.retained_relation,"retained_no_relation":e.retained_no_relation,"zero_mass":e.zero_mass,
                        "subject_none":e.subject_none,"object_none":e.object_none,
                        "round_reported_predicate_id":fact.map(|fact| fact.predicate_id.as_str()),"round_emitted":fact.map(|fact| fact.emitted)})
                }).collect::<Vec<_>>(),"terminal_slot":terminal_slot}));
        }
        let raw_gold = matching_slots.iter().any(|slot| slot.raw_argmax == label);
        let retained_gold = matching_terminal.iter().any(|endpoint| endpoint.value.retained_relation == Some(label));
        let correct_failed = |expected| matching_slots.iter().any(|slot|
            (!slot.value.emitted || slot.label != label)
                && slot_bucket(slot,terminal_endpoints[&index_to_query[&slot.query_index]].value,label) == expected);
        triples.push(json!({"subject":subject,"object":object,"label":config.ontology.labels[label],"label_id":label,
            "rated_pair":rated_pair,"recovered":recovered,"recovered_queries":recovered_queries,
            "bucket":bucket,"furthest_stage":stage(bucket),"legacy_bucket":legacy,
            "inventory":{"subject_covered":present.contains(&subject),"object_covered":present.contains(&object),
                "subject_aliases":example.record.entities[subject].mentions.iter().map(|m| [m.start,m.end]).collect::<BTreeSet<_>>(),
                "object_aliases":example.record.entities[object].mentions.iter().map(|m| [m.start,m.end]).collect::<BTreeSet<_>>()},
            "rounds":round_rows,"candidate_queries":candidate_rows,
            "endpoint_reports":{"subject":subject_funnel.reference(subject),"object":object_funnel.reference(object)},
            "endpoint_funnel_flags":funnel_flags.into_iter().collect::<BTreeMap<_,_>>(),
            "flags":{"inventory_pair_covered":inventory_covered,"selected_pair_any_round":selected_any,
                "selected_pair_terminal":!matching_terminal.is_empty(),"terminal_slot_present":!matching_slots.is_empty(),
                "terminal_retained_no_relation":matching_terminal.iter().any(|endpoint| endpoint.value.retained_no_relation),
                "terminal_zero_mass":matching_terminal.iter().any(|endpoint| endpoint.value.zero_mass),
                "raw_gold_argmax":raw_gold,"raw_no_relation_argmax":matching_slots.iter().any(|slot| slot.raw_argmax == nr),
                "raw_wrong_positive_argmax":matching_slots.iter().any(|slot| slot.raw_argmax != nr && slot.raw_argmax != label),
                "retained_gold_relation":retained_gold,
                "retained_wrong_positive_relation":matching_terminal.iter().any(|endpoint| endpoint.value.retained_relation.is_some_and(|l| l != nr && l != label)),
                "retained_label_conflict_with_raw_gold":matching_slots.iter().any(|slot| slot.raw_argmax == label
                    && terminal_endpoints[&index_to_query[&slot.query_index]].value.retained_relation.is_some_and(|fixed| fixed != label)),
                "correct_relation_fact_rejected":correct_failed("fact_threshold_loss"),
                "correct_relation_duplicate_removed":correct_failed("duplicate_representative_loss"),
                "correct_relation_final_selection_lost":correct_failed("final_projection_or_energy_loss"),
                "any_fact_rejected":matching_slots.iter().any(|slot| slot.value.fact_probability < 0.5),
                "any_duplicate_moved":matching_slots.iter().any(|slot| slot.value.duplicate_representative.is_some_and(|target| target != slot.query_index)),
                "duplicate_target_other_pair":matching_slots.iter().filter_map(|slot| slot.value.duplicate_representative)
                    .any(|target| !slots[&target].subjects.contains(&subject) || !slots[&target].objects.contains(&object)),
                "hard_constraint_repair":matching_slots.iter().any(|slot| slot.value.hard_constraint_repair),
                "limited_search_conflict":matching_slots.iter().any(|slot| limited.contains(&slot.query_index)),
                "terminal_wrong_label_emitted":matching_slots.iter().any(|slot| slot.value.emitted && slot.label != label),
                "gold_emitted_but_unrated":!rated_pair && matching_slots.iter().any(|slot| slot.value.emitted && slot.label == label),
                "earlier_emitted_gold":round_emitted.iter().any(|(&round,emitted)|
                    Some(round) != terminal_round && emitted.contains_key(&(subject,object,label))),
                "recovered_despite_failed_alternative_query":recovered && (matching_slots.iter().any(|slot| !slot.value.emitted || slot.label != label)
                    || matching_terminal.iter().any(|endpoint| endpoint.value.retained_no_relation || endpoint.value.zero_mass))},
            "final_selection_attribution":"projection_vs_energy_not_observable"}));
    }
    let exact = score(example,extraction,config,provided);
    if recovered_count != exact.tp || gold.len() as u64 - recovered_count != exact.fn_
        || legacy_counts["missing_span"] != exact.missing_span
        || legacy_counts["wrong_boundary_or_no_answer"] != exact.wrong_boundary_or_no_answer
        || legacy_counts["wrong_relation"] != exact.wrong_relation
        || bucket_counts.values().sum::<u64>() != gold.len() as u64 {
        return Err("gold-pair trace outcomes do not reconcile with strict source-rated scoring".into());
    }
    funnel["counts"]["gold_triples"] = json!(gold.len());
    funnel["counts"]["gold_triple_flags"] = json!(gold_triple_funnel_flags);
    funnel["counts"]["false_negative_triple_flags"] = json!(missed_triple_funnel_flags);
    funnel["counts"]["gold_triple_endpoint_roles_by_status"] = json!(triple_endpoint_statuses);
    Ok(json!({"schema_version":1,"mode":extraction.mode,"terminal_round":terminal_round,
        "last_observed_round":readouts.keys().next_back(),"bucket_precedence":BUCKETS,
        "counts":{"gold_triples":gold.len(),"recovered":recovered_count,"false_negatives":exact.fn_,
            "score_exact":[exact.tp,exact.fp,exact.fn_],"buckets":bucket_counts,"legacy_buckets":legacy_counts,
            "furthest_stages":stages,"emitted_positive_slots":exact.emitted_positive_slots,
            "unscored_positive_slots":exact.unscored_positive_slots},"gold_triples":triples,
        "entity_funnel":funnel,
        "duplicate_components":duplicate_components(&duplicate_capture,&slots,&terminal_endpoints,&index_to_query,&gold,config),
        "semantics":{"matching":"exact native byte aliases; provided mode uses native supplied IDs as modes::score does",
            "scoring":"deduplicated triples; only source-rated candidate pairs; unknown outputs are unscored, not FP",
            "first_nr_round":"first observed diagnostic readout within this layout, not the commitment writing round",
            "relation":"current circuit conditioned on exact selected endpoint tokens; all-label argmax includes NR",
            "fact_threshold":0.5,"missing_probabilities":"null for excluded NR/zero-mass queries, never synthesized",
            "final_selection":"projection versus energy cannot be separated from captured outputs"}}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{ExtractionDiagnostics, OutputDiagnostics, RoundFact, RoundReadout};
    use dre_text::{ByteSpan, EntityOutput, ExtractionOutput, SentencePieceTokenizer};

    fn fixture() -> (ProductionExample, RelationExtractorConfig) {
        let (tokenizer, _) = SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
        let config = RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:R".into(),"redfm:S".into()],"NO_RELATION".into()));
        let record = serde_json::from_value(json!({
            "id":"gold-trace-fixture","text":"Acme met Bob. Acme","source":"redfm","language":"en","split":"validation",
            "licence":"fixture","annotation_quality":"gold","text_origin":"publisher","source_id":null,
            "source_title":null,"converter_version":"fixture",
            "entities":[
                {"id":0,"mentions":[{"start":0,"end":4,"text":"Acme"},{"start":14,"end":18,"text":"Acme"}],"entity_type":"unknown","source_id":null},
                {"id":1,"mentions":[{"start":9,"end":12,"text":"Bob"}],"entity_type":"unknown","source_id":null}],
            "relations":[{"subject":0,"object":1,"label":"redfm:R","evidence":[],"evidence_granularity":null,"metadata":{}}]
        })).unwrap();
        let labels = config.ontology.labels.iter().cloned().enumerate().map(|(i,l)| (l,i)).collect();
        (crate::train::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap(),config)
    }

    fn span(raw: (usize,usize)) -> ByteSpan { ByteSpan::new(raw.0,raw.1).unwrap() }

    fn endpoint(query: usize, subject: Option<(usize,usize)>, object: Option<(usize,usize)>) -> QueryEndpoint {
        QueryEndpoint {row:0,document:0,query,round:2,subject_span:subject,object_span:object,retained_relation:None,
            retained_no_relation:false,zero_mass:false,subject_none:subject.is_none(),object_none:object.is_none()}
    }

    fn slot(subject: (usize,usize), object: (usize,usize), query: usize) -> SlotReport {
        SlotReport {subject_entity_id:"entity_0".into(),object_entity_id:"entity_1".into(),
            subject_span:span(subject),object_span:span(object),predicate_id:"redfm:R".into(),emitted:true,
            fact_probability:0.9,duplicate_representative:Some(query),hard_constraint_repair:false,
            calibrated_relation_probability:None,raw_score:0.8,distribution:vec![0.1,0.8,0.1],calibrated_distribution:None,
            boundary_probabilities:[1.0;2],boundary_none_probabilities:[0.0;2],boundary_selected_options:[Some(0);2],
            pointer_distributions:std::array::from_fn(|_| Vec::new()),byte_offsets:[0;4]}
    }

    fn extraction(endpoints: Vec<QueryEndpoint>, slots: Vec<(usize,SlotReport)>, inventory: &[(usize,usize)]) -> Extraction {
        let round = endpoints.iter().map(|endpoint| endpoint.round).max().unwrap_or(2);
        let queries = endpoints.iter().filter(|endpoint| endpoint.round == round).count();
        let reports: Vec<_> = slots.iter().map(|(_,slot)| slot.clone()).collect();
        let facts = endpoints.iter().filter(|endpoint| endpoint.round == round && !endpoint.retained_no_relation && !endpoint.zero_mass)
            .map(|endpoint| {
                let report = slots.iter().find(|(index,_)| *index == endpoint.query).map(|(_,slot)| slot);
                RoundFact {query:endpoint.query,subject_span:endpoint.subject_span.map(span),object_span:endpoint.object_span.map(span),
                    predicate_id:report.map_or("redfm:R",|slot| slot.predicate_id.as_str()).into(),
                    emitted:report.is_some_and(|slot| slot.emitted)}
            }).collect();
        Extraction {output:ExtractionOutput {source_id:"gold-trace-fixture".into(),source_text_unchanged:true,
                calibration_status:"uncalibrated_fact_head".into(),entities:inventory.iter().enumerate().map(|(index,&raw)|
                    EntityOutput {id:format!("entity_{index}"),span:span(raw),mentions:None,confidence:None,raw_score:None}).collect(),
                relations:Vec::new(),constraints:Vec::new()},
            step_checks:Vec::new(),slots:reports,terminal_fact_probabilities:Vec::new(),input_ids:Vec::new(),
            mode:ExtractionMode::ProposedEntities,average_refinement_steps:2.0,slot_steps:Vec::new(),energy_candidates:0,
            output_diagnostics:OutputDiagnostics {queries:queries as u64,..Default::default()},
            diagnostics:Some(ExtractionDiagnostics {fact_probabilities:Vec::new(),duplicate_links:Vec::new(),same_entity_links:Vec::new(),
                mention_groups:Vec::new(),duplicate_representatives:Vec::new(),hard_repaired_queries:Vec::new(),
                limited_search_conflicts:Vec::new(),report_slot_indices:slots.iter().map(|&(query,_)| query).collect(),
                query_endpoints:endpoints,threshold_replays:Vec::new()}),
            refinement:Default::default(),round_readouts:vec![RoundReadout {round,facts,mentions:inventory.iter().copied().map(span).collect()}],
            mention_bank:None,mention_union:Vec::new()}
    }

    fn only(trace: &Value) -> &Value {
        assert_eq!(trace["gold_triples"].as_array().unwrap().len(),1);
        &trace["gold_triples"][0]
    }

    fn union_mention(raw: (usize,usize), head: Option<f32>, retained: bool, kept: bool)
        -> crate::mentions_first::UnionMention {
        crate::mentions_first::UnionMention {row:0,document:0,raw_start:raw.0,raw_end:raw.1,token_start:0,token_end:1,
            head_score:head,retained:if retained {vec![crate::mentions_first::RetainedMentionRecord {
                query:0,role:0,writing_round:2,endpoint_rounds:[1,2],age:0.1,token_start:0,token_end:1,
                start_byte:0,end_byte:0,writing_statistics:[0.0;2*dre_relations::commitment::ENDPOINT_STATISTICS]}]}
                else {Vec::new()},kept}
    }

    fn captured_union(output: &mut Extraction, mentions: Vec<crate::mentions_first::UnionMention>) {
        output.mention_bank = Some(crate::mentions_first::MentionBankCounts {
            head_only:mentions.iter().filter(|mention| mention.head_score.is_some() && mention.retained.is_empty()).count(),
            retained_only:mentions.iter().filter(|mention| mention.head_score.is_none() && !mention.retained.is_empty()).count(),
            overlap:mentions.iter().filter(|mention| mention.head_score.is_some() && !mention.retained.is_empty()).count(),
            union:mentions.len(),..Default::default()});
        output.mention_union = mentions;
    }

    fn a5_duplicate_fixture() -> (ProductionExample,RelationExtractorConfig,Extraction) {
        let (example,mut config) = fixture();
        config.model = crate::config::A5_MODEL.into();
        config.mentions_first.entity_bank_on = true;
        let mut nr = endpoint(0,Some((9,12)),Some((14,18)));
        nr.retained_relation = Some(0); nr.retained_no_relation = true;
        let mut zero = endpoint(1,Some((9,12)),Some((14,18))); zero.zero_mass = true;
        let source = endpoint(2,Some((14,18)),Some((9,12)));
        let mut representative = endpoint(3,Some((9,12)),Some((14,18)));
        representative.retained_relation = Some(2);
        let endpoints = vec![nr,zero,source,representative].into_iter().map(|mut endpoint| {endpoint.round=4;endpoint}).collect();
        let mut removed = slot((14,18),(9,12),2);
        removed.emitted = false; removed.fact_probability = 0.8; removed.duplicate_representative = Some(3);
        let mut kept = slot((9,12),(14,18),3);
        kept.subject_entity_id = "entity_1".into(); kept.object_entity_id = "entity_0".into();
        kept.predicate_id = "redfm:S".into(); kept.fact_probability = 0.95;
        let mut output = extraction(endpoints,vec![(2,removed),(3,kept)],&[(14,18),(9,12)]);
        captured_union(&mut output,vec![union_mention((14,18),Some(0.8),true,true),
            union_mention((9,12),Some(0.7),true,true)]);
        let mut earlier = endpoint(0,Some((0,4)),Some((9,12))); earlier.round = 3;
        let diagnostics = output.diagnostics.as_mut().unwrap();
        diagnostics.query_endpoints.insert(0,earlier);
        // Raw Fact rows 0/1 are queries 2/3; retained NR and zero mass have no Fact row.
        diagnostics.fact_probabilities = vec![0.8,0.95];
        diagnostics.duplicate_representatives = vec![Some(1),Some(1)];
        diagnostics.duplicate_links = vec![(0,1,0.8)];
        output.round_readouts.insert(0,RoundReadout {round:3,facts:Vec::new(),mentions:vec![span((0,4)),span((9,12))]});
        (example,config,output)
    }

    #[test]
    fn gold_pair_trace_alternate_aliases_deduplicate_and_match_exact_tp_cpu() {
        let (mut example,config) = fixture();
        example.gold.push(example.gold[0].clone());
        let output = extraction(vec![endpoint(0,Some((14,18)),Some((9,12))),endpoint(1,Some((0,4)),Some((9,12)))],
            vec![(0,slot((14,18),(9,12),0)),(1,slot((0,4),(9,12),1))],&[(14,18),(9,12)]);
        let before = serde_json::to_value(&output.slots).unwrap();
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(trace["counts"]["score_exact"],json!([1,0,0]));
        assert_eq!(only(&trace)["bucket"],"recovered");
        assert_eq!(only(&trace)["recovered_queries"],json!([0,1]));
        assert_eq!(only(&trace)["inventory"]["subject_aliases"],json!([[0,4],[14,18]]));
        assert_eq!(serde_json::to_value(&output.slots).unwrap(),before,"tracing must not alter cached decisions");
    }

    #[test]
    fn gold_pair_trace_multiple_query_rescue_overrides_failed_alternative_cpu() {
        let (example,config) = fixture();
        let mut failed = slot((0,4),(9,12),0);
        failed.fact_probability = 0.1; failed.emitted = false; failed.duplicate_representative = None;
        let mut nr = endpoint(2,Some((14,18)),Some((9,12)));
        nr.retained_relation = Some(0); nr.retained_no_relation = true;
        let output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12))),endpoint(1,Some((14,18)),Some((9,12))),nr],
            vec![(0,failed),(1,slot((14,18),(9,12),1))],&[(0,4),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        let gold = only(&trace);
        assert_eq!(gold["bucket"],"recovered");
        assert_eq!(gold["furthest_stage"],"final_acceptance");
        assert_eq!(gold["flags"]["correct_relation_fact_rejected"],true);
        assert_eq!(gold["flags"]["terminal_retained_no_relation"],true);
        assert_eq!(gold["flags"]["recovered_despite_failed_alternative_query"],true);
        assert_eq!(trace["counts"]["buckets"]["fact_threshold_loss"],0);
    }

    #[test]
    fn gold_pair_trace_retained_nr_and_zero_mass_omitted_slots_are_not_pair_absence_cpu() {
        let (example,config) = fixture();
        let mut nr = endpoint(0,Some((14,18)),Some((9,12)));
        nr.retained_relation = Some(0); nr.retained_no_relation = true;
        let mut early = nr.clone(); early.round = 1; early.object_span = None; early.object_none = true;
        let mut zero = endpoint(1,Some((0,4)),Some((9,12))); zero.zero_mass = true;
        let mut output = extraction(vec![early,nr,zero],Vec::new(),&[(14,18),(9,12)]);
        output.round_readouts.insert(0,RoundReadout {round:1,facts:Vec::new(),mentions:vec![span((14,18))]});
        let trace = trace_document(&example,&output,&config).unwrap();
        let gold = only(&trace);
        assert_eq!(gold["legacy_bucket"],"wrong_boundary_or_no_answer");
        assert_eq!(gold["bucket"],"retained_no_relation");
        assert_eq!(gold["flags"]["terminal_zero_mass"],true);
        assert_eq!(gold["flags"]["terminal_slot_present"],false);
        assert_eq!(gold["candidate_queries"][0]["first_retained_no_relation_observed_round"],1);
        assert_eq!(gold["candidate_queries"][0]["first_pair_retained_no_relation_observed_round"],2);
        assert!(gold["candidate_queries"][0]["terminal_slot"].is_null(),"retained NR has no invented Fact/raw distribution");
        assert_eq!(gold["rounds"][1]["selected_pair_queries"],json!([0,1]));
        let diagnostics = output.diagnostics.as_mut().unwrap();
        diagnostics.query_endpoints.retain(|endpoint| endpoint.query == 1);
        diagnostics.query_endpoints[0].query = 0;
        output.output_diagnostics.queries = 1;
        output.round_readouts.remove(0);
        assert_eq!(only(&trace_document(&example,&output,&config).unwrap())["bucket"],"zero_mass_relation");
    }

    #[test]
    fn gold_pair_trace_fact_duplicate_and_final_selection_loss_precedence_cpu() {
        let (example,config) = fixture();
        let mut fact = slot((0,4),(9,12),0);
        fact.emitted = false; fact.fact_probability = 0.49; fact.duplicate_representative = None;
        let mut output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12)))],vec![(0,fact)],&[(0,4),(9,12)]);
        assert_eq!(only(&trace_document(&example,&output,&config).unwrap())["bucket"],"fact_threshold_loss");
        let mut duplicate = slot((0,4),(9,12),1);
        duplicate.emitted = false; duplicate.duplicate_representative = Some(2);
        let wrong_pair = slot((9,12),(0,4),2);
        output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12))),endpoint(1,Some((0,4)),Some((9,12))),
                endpoint(2,Some((9,12)),Some((0,4)))],
            vec![(0,output.slots.remove(0)),(1,duplicate),(2,wrong_pair)],&[(0,4),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"duplicate_representative_loss");
        assert_eq!(only(&trace)["flags"]["duplicate_target_other_pair"],true);
        assert_eq!(only(&trace)["candidate_queries"][1]["terminal_slot"]["duplicate_target"]["matches_gold_pair"],false);
        let mut survivor = slot((14,18),(9,12),3);
        survivor.emitted = false; survivor.hard_constraint_repair = true;
        output.diagnostics.as_mut().unwrap().query_endpoints.push(endpoint(3,Some((14,18)),Some((9,12))));
        output.diagnostics.as_mut().unwrap().report_slot_indices.push(3);
        output.slots.push(survivor); output.output_diagnostics.queries = 4;
        output.round_readouts[0].facts.push(RoundFact {query:3,subject_span:Some(span((14,18))),object_span:Some(span((9,12))),
            predicate_id:"redfm:R".into(),emitted:false});
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"final_projection_or_energy_loss");
        assert_eq!(only(&trace)["flags"]["correct_relation_fact_rejected"],true);
        assert_eq!(only(&trace)["flags"]["correct_relation_duplicate_removed"],true);
        assert_eq!(only(&trace)["flags"]["hard_constraint_repair"],true);
        assert_eq!(only(&trace)["final_selection_attribution"],"projection_vs_energy_not_observable");
    }

    #[test]
    fn gold_pair_trace_same_pair_multilabel_and_raw_nr_wrong_positive_are_distinct_cpu() {
        let (mut example,config) = fixture();
        let mut second = example.gold[0].clone(); second.label = 2; example.gold.push(second);
        let mut report = slot((0,4),(9,12),0);
        report.distribution = vec![0.5,0.5,0.0];
        let output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12)))],vec![(0,report)],&[(0,4),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(trace["counts"]["score_exact"],json!([1,0,1]));
        assert_eq!(trace["gold_triples"][0]["bucket"],"recovered");
        let missed = &trace["gold_triples"][1];
        assert_eq!(missed["bucket"],"raw_relation_not_gold");
        assert_eq!(missed["candidate_queries"][0]["terminal_slot"]["raw_argmax_kind"],"no_relation");
        assert_eq!(missed["candidate_queries"][0]["terminal_slot"]["raw_gold_rank"],3);
        let mut wrong = output.clone(); wrong.slots[0].distribution = vec![0.1,0.8,0.1];
        let trace = trace_document(&example,&wrong,&config).unwrap();
        assert_eq!(trace["gold_triples"][1]["candidate_queries"][0]["terminal_slot"]["raw_argmax_kind"],"wrong_positive");
        assert_eq!(trace["gold_triples"][1]["flags"]["raw_wrong_positive_argmax"],true);
        let mut retained = wrong.clone();
        retained.diagnostics.as_mut().unwrap().query_endpoints[0].retained_relation = Some(2);
        assert_eq!(trace_document(&example,&retained,&config).unwrap()["gold_triples"][1]["bucket"],"final_projection_or_energy_loss",
            "retained gold relation is correct evidence even when current raw argmax disagrees");
    }

    #[test]
    fn gold_pair_trace_wrong_fixed_positive_overrides_raw_gold_without_false_projection_cpu() {
        let (example,config) = fixture();
        let mut fixed = endpoint(0,Some((0,4)),Some((9,12)));
        fixed.retained_relation = Some(2);
        let mut report = slot((0,4),(9,12),0);
        report.predicate_id = "redfm:S".into();
        let mut output = extraction(vec![fixed],vec![(0,report)],&[(0,4),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"retained_wrong_relation");
        assert_eq!(trace["counts"]["score_exact"],json!([0,1,1]));
        assert_eq!(only(&trace)["flags"]["raw_gold_argmax"],true);
        assert_eq!(only(&trace)["flags"]["retained_label_conflict_with_raw_gold"],true);
        assert_eq!(only(&trace)["flags"]["correct_relation_final_selection_lost"],false);
        assert_eq!(only(&trace)["candidate_queries"][0]["terminal_slot"]["correct_relation_evidence"],false);
        output.slots[0].fact_probability = 0.1;
        output.slots[0].emitted = false;
        output.slots[0].duplicate_representative = None;
        output.round_readouts[0].facts[0].emitted = false;
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"retained_wrong_relation","fixed conflict precedes a simultaneous Fact rejection");
        assert_eq!(only(&trace)["flags"]["any_fact_rejected"],true);
        assert_eq!(only(&trace)["flags"]["retained_label_conflict_with_raw_gold"],true);
        let mut alternative = slot((14,18),(9,12),1);
        alternative.fact_probability = 0.1; alternative.emitted = false; alternative.duplicate_representative = None;
        output.diagnostics.as_mut().unwrap().query_endpoints.push(endpoint(1,Some((14,18)),Some((9,12))));
        output.diagnostics.as_mut().unwrap().report_slot_indices.push(1);
        output.output_diagnostics.queries = 2;
        output.slots.push(alternative);
        output.round_readouts[0].facts.push(RoundFact {query:1,subject_span:Some(span((14,18))),object_span:Some(span((9,12))),
            predicate_id:"redfm:R".into(),emitted:false});
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"fact_threshold_loss","usable raw-gold alternative reaches a farther correct stage");
        assert_eq!(only(&trace)["flags"]["retained_label_conflict_with_raw_gold"],true);
        output.slots[1].fact_probability = 0.9; output.slots[1].emitted = true; output.slots[1].duplicate_representative = Some(1);
        output.round_readouts[0].facts[1].emitted = true;
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"recovered","an unfixed alternative query rescues the wrong fixed label");
        assert_eq!(only(&trace)["recovered_queries"],json!([1]));
        assert_eq!(only(&trace)["flags"]["retained_label_conflict_with_raw_gold"],true);
    }

    #[test]
    fn gold_pair_trace_unknown_outputs_unscored_missing_inventory_and_pair_selection_cpu() {
        let (example,config) = fixture();
        let output = extraction(vec![endpoint(0,Some((9,12)),Some((14,18)))],
            vec![(0,slot((9,12),(14,18),0))],&[(14,18),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(trace["counts"]["score_exact"],json!([0,0,1]),"unknown reverse pair is not FP");
        assert_eq!(trace["counts"]["unscored_positive_slots"],1);
        assert_eq!(only(&trace)["bucket"],"endpoint_pair_never_selected");
        let mut missing = extraction(vec![endpoint(0,Some((14,18)),None)],Vec::new(),&[(14,18)]);
        assert_eq!(only(&trace_document(&example,&missing,&config).unwrap())["bucket"],"missing_inventory_endpoint");
        let endpoint = &mut missing.diagnostics.as_mut().unwrap().query_endpoints[0];
        endpoint.object_span = Some((9,12)); endpoint.object_none = false;
        endpoint.retained_no_relation = true; endpoint.retained_relation = Some(0);
        let trace = trace_document(&example,&missing,&config).unwrap();
        assert_eq!(only(&trace)["legacy_bucket"],"missing_span");
        assert_eq!(only(&trace)["bucket"],"retained_no_relation","physical selection evidence outranks missing output inventory");
        assert_eq!(only(&trace)["flags"]["inventory_pair_covered"],false);
    }

    #[test]
    fn gold_pair_trace_batched_query_indices_and_duplicate_target_normalize_cpu() {
        let (example,config) = fixture();
        let mut first = endpoint(0,Some((14,18)),Some((9,12))); first.row = 1;
        let mut second = endpoint(1,Some((0,4)),Some((9,12))); second.row = 1;
        let mut removed = slot((14,18),(9,12),2); removed.emitted = false; removed.duplicate_representative = Some(3);
        let output = extraction(vec![first,second],vec![(2,removed),(3,slot((0,4),(9,12),3))],&[(14,18),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"recovered");
        assert_eq!(only(&trace)["recovered_queries"],json!([1]));
        assert_eq!(only(&trace)["candidate_queries"][0]["terminal_slot"]["duplicate_target"]["query"],1);
        assert_eq!(only(&trace)["candidate_queries"][0]["terminal_slot"]["duplicate_target"]["query_index"],3);
        assert_eq!(only(&trace)["candidate_queries"][0]["terminal_slot"]["duplicate_target"]["emits_gold_triple"],true);
    }

    #[test]
    fn gold_pair_trace_earlier_pair_and_a5_layouts_do_not_fabricate_nr_writing_round_cpu() {
        let (example,mut config) = fixture();
        config.model = crate::config::A5_MODEL.into();
        config.mentions_first.entity_bank_on = true;
        let mut span_endpoint = endpoint(0,Some((0,4)),Some((9,12))); span_endpoint.round = 3;
        let mut relation_endpoint = endpoint(0,Some((14,18)),None); relation_endpoint.round = 4;
        relation_endpoint.retained_no_relation = true; relation_endpoint.retained_relation = Some(0);
        let mut output = extraction(vec![span_endpoint,relation_endpoint],Vec::new(),&[(14,18),(9,12)]);
        output.round_readouts.insert(0,RoundReadout {round:3,facts:Vec::new(),mentions:vec![span((0,4)),span((9,12))]});
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"endpoint_pair_lost_before_terminal");
        assert_eq!(only(&trace)["candidate_queries"].as_array().unwrap().len(),2);
        let relation = only(&trace)["candidate_queries"].as_array().unwrap().iter().find(|q| q["layout"] == "relation").unwrap();
        assert_eq!(relation["first_retained_no_relation_observed_round"],4);
        assert!(relation["first_selected_pair_round"].is_null(),"span query 0 must not lend relation query 0 its history");
    }

    #[test]
    fn gold_pair_trace_missing_capture_is_error_and_never_empty_success_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12)))],
            vec![(0,slot((0,4),(9,12),0))],&[(0,4),(9,12)]);
        let diagnostics = output.diagnostics.take().unwrap();
        assert!(trace_document(&example,&output,&config).unwrap_err().contains("capture_diagnostics"));
        output.diagnostics = Some(diagnostics);
        let rounds = std::mem::take(&mut output.round_readouts);
        assert!(trace_document(&example,&output,&config).unwrap_err().contains("record_round_readouts"));
        output.round_readouts = rounds;
        output.diagnostics.as_mut().unwrap().query_endpoints.clear();
        assert!(trace_document(&example,&output,&config).unwrap_err().contains("terminal query endpoints"));
        let mut test = example.clone(); test.record.split = "test".into();
        assert!(trace_document(&test,&output,&config).unwrap_err().contains("no test split"));
    }

    #[test]
    fn gold_pair_trace_entity_funnel_alias_rescue_and_exact_output_mentions_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,Some((14,18)),Some((9,12)))],
            vec![(0,slot((14,18),(9,12),0))],&[(1,4),(9,12)]);
        output.output.entities[0].mentions = Some(vec![span((14,18))]);
        captured_union(&mut output,vec![union_mention((14,18),Some(0.8),false,true),
            union_mention((9,12),None,true,true)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        let entity = &trace["entity_funnel"]["entities"][0];
        assert_eq!(entity["entity_index"],0,"native entity zero is a real identity");
        assert_eq!(entity["inventory_status"],"final_inventory_present");
        assert_eq!(entity["flags"]["inventory_alias_rescue"],true);
        assert_eq!(entity["aliases"][0]["flags"]["any_exact_raw_union"],false);
        assert_eq!(entity["aliases"][1]["flags"]["any_exact_raw_union"],true);
        assert_eq!(entity["aliases"][1]["evidence"]["output_entity_ids"],json!(["entity_0"]));
        assert_eq!(entity["aliases"][1]["evidence"]["terminal_query_endpoint_count"],1);
        assert_eq!(trace["counts"]["score_exact"],json!([1,0,0]));
        assert_eq!(only(&trace)["endpoint_reports"]["subject"]["entity_index"],0);
        assert!(only(&trace)["endpoint_reports"]["subject"].get("aliases").is_none(),
            "triple endpoint reports reference the entity report rather than copying its alias evidence");
    }

    #[test]
    fn gold_pair_trace_entity_funnel_head_only_retained_only_and_stream_overlap_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,None,None)],Vec::new(),&[]);
        let mut overlap = union_mention((9,12),Some(0.7),true,true);
        overlap.retained = vec![overlap.retained[0].clone();FUNNEL_EVIDENCE_LIMIT+1];
        captured_union(&mut output,vec![union_mention((0,4),Some(0.9),false,true),
            union_mention((14,18),None,true,true),overlap]);
        let trace = trace_document(&example,&output,&config).unwrap();
        let entities = &trace["entity_funnel"]["entities"];
        assert_eq!(entities[0]["flags"]["any_exact_head_only"],true);
        assert_eq!(entities[0]["flags"]["any_exact_retained_only"],true);
        assert_eq!(entities[0]["aliases"][1]["evidence"]["union_evidence"][0]["retained_evidence"][0]["endpoint_rounds"],
            json!([1,2]));
        assert_eq!(entities[1]["flags"]["any_exact_stream_overlap"],true);
        let evidence = &entities[1]["aliases"][0]["evidence"]["union_evidence"][0];
        assert_eq!(evidence["retained_count"],FUNNEL_EVIDENCE_LIMIT+1);
        assert_eq!(evidence["retained_evidence"].as_array().unwrap().len(),FUNNEL_EVIDENCE_LIMIT);
        assert_eq!(trace["entity_funnel"]["counts"]["entity_flags"]["any_exact_head_only"],1);
        assert_eq!(trace["entity_funnel"]["counts"]["alias_flags"]["any_exact_retained_only"],1);
    }

    #[test]
    fn gold_pair_trace_entity_funnel_cap_discard_and_kept_missing_inventory_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,None,None)],Vec::new(),&[]);
        captured_union(&mut output,vec![union_mention((14,18),Some(0.8),false,false),
            union_mention((9,12),None,true,true)]);
        let counts = output.mention_bank.as_mut().unwrap();
        counts.capped_documents = 1; counts.dropped_entities = 1; counts.dropped_mentions = 1;
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(trace["entity_funnel"]["entities"][0]["inventory_status"],"exact_union_selection_discarded");
        assert_eq!(trace["entity_funnel"]["entities"][1]["inventory_status"],"kept_union_missing_final_inventory");
        assert_eq!(only(&trace)["bucket"],"missing_inventory_endpoint","secondary funnel does not replace bucket precedence");
        assert_eq!(only(&trace)["endpoint_reports"]["subject"]["any_exact_discarded_union"],true);
        assert_eq!(only(&trace)["endpoint_reports"]["object"]["any_exact_kept_union"],true);
        assert_eq!(trace["entity_funnel"]["counts"]["false_negative_triple_flags"]["any_endpoint_selection_discarded"],1);
        assert_eq!(trace["entity_funnel"]["counts"]["false_negative_triple_flags"]["any_endpoint_kept_missing_final_inventory"],1);
        assert_eq!(trace["entity_funnel"]["mention_bank_counts"]["capped_documents"],1);
    }

    #[test]
    fn gold_pair_trace_entity_funnel_absent_streams_and_uncaptured_are_distinct_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,None,None)],Vec::new(),&[]);
        let uncaptured = trace_document(&example,&output,&config).unwrap();
        assert_eq!(uncaptured["entity_funnel"]["entities"][0]["inventory_status"],"proposal_streams_not_captured");
        captured_union(&mut output,Vec::new());
        let captured = trace_document(&example,&output,&config).unwrap();
        assert_eq!(captured["entity_funnel"]["entities"][0]["inventory_status"],"absent_from_both_captured_proposal_streams");
        assert_eq!(captured["entity_funnel"]["raw_topk_preproposal"],"not_observable_in_existing_capture");
        assert_eq!(captured["entity_funnel"]["counts"]["inventory_statuses"]["absent_from_both_captured_proposal_streams"],2);
        assert_eq!(captured["counts"],uncaptured["counts"],"observability never changes scoring or existing outcome counts");
    }

    #[test]
    fn gold_pair_trace_entity_funnel_wrong_boundary_nearest_never_counts_exact_cpu() {
        let (example,config) = fixture();
        let mut output = extraction(vec![endpoint(0,Some((1,4)),Some((9,12)))],
            vec![(0,slot((1,4),(9,12),0))],&[(1,4),(9,12)]);
        captured_union(&mut output,vec![union_mention((1,4),Some(0.9),false,true),
            union_mention((13,18),Some(0.7),false,true),union_mention((9,12),None,true,true)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        let entity = &trace["entity_funnel"]["entities"][0];
        let nearest = &entity["nearest_wrong_boundary_candidate"];
        assert_eq!(nearest["span"],json!([1,4]),"equal byte-error ties use observed span order");
        assert_eq!(nearest["nearest_gold_alias"],json!([0,4]));
        assert_eq!(nearest["overlap_bytes"],3);
        assert_eq!(nearest["boundary_distance_bytes"],1);
        assert_eq!(nearest["counts_as_gold_match"],false);
        assert_eq!(nearest["observed_sources"]["head_matches"],1);
        assert_eq!(nearest["observed_sources"]["output_entity_count"],1);
        assert_eq!(nearest["observed_sources"]["terminal_query_endpoint_count"],1);
        assert_eq!(entity["overlapping_wrong_boundary_candidate_count"],2);
        assert_eq!(entity["flags"]["any_exact_raw_union"],false);
        assert_eq!(entity["flags"]["final_inventory_exact"],false);
        assert_eq!(trace["counts"]["score_exact"],json!([0,0,1]),"non-exact/unknown output is not a TP or FP");
    }

    #[test]
    fn gold_pair_trace_entity_funnel_duplicate_multilabel_native_entities_once_cpu() {
        let (mut example,config) = fixture();
        example.gold.push(example.gold[0].clone());
        let mut second = example.gold[0].clone(); second.label = 2; example.gold.push(second);
        let mut duplicate_entity = example.record.entities[0].clone(); duplicate_entity.id = 2;
        example.record.entities.push(duplicate_entity);
        let mut duplicate_gold = example.gold[0].clone(); duplicate_gold.subject = 2; example.gold.push(duplicate_gold);
        example.candidate_pairs.push((2,1));
        let mut output = extraction(vec![endpoint(0,Some((14,18)),Some((9,12)))],
            vec![(0,slot((14,18),(9,12),0))],&[(14,18),(9,12)]);
        captured_union(&mut output,vec![union_mention((14,18),Some(0.8),false,true),
            union_mention((9,12),None,true,true)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(trace["counts"]["score_exact"],json!([2,0,1]));
        assert_eq!(trace["entity_funnel"]["counts"]["entities"],3,"shared aliases do not merge native entity identities");
        assert_eq!(trace["entity_funnel"]["counts"]["aliases"],5,"aliases deduplicate within each entity, not across native identities");
        assert_eq!(trace["entity_funnel"]["counts"]["gold_triples"],3,"duplicate positive triples deduplicate, multilabel triples remain distinct");
        assert_eq!(trace["entity_funnel"]["entities"][0]["positive_gold_triple_count"],2);
        assert_eq!(trace["entity_funnel"]["entities"][2]["positive_gold_triple_count"],1);
        assert_eq!(trace["entity_funnel"]["counts"]["entity_flags"]["final_inventory_exact"],3,
            "entity coverage is not multiplied by relation labels or duplicate annotations");
    }

    #[test]
    fn gold_pair_trace_query_relation_summary_namespace_next_label_and_ties_cpu() {
        let (example,mut config) = fixture();
        config.ontology.labels.push("docred:P57".into());
        let mut report = slot((0,4),(9,12),0);
        report.distribution = vec![0.05,0.4,0.1,0.45]; report.predicate_id = "docred:P57".into();
        let mut output = extraction(vec![endpoint(0,Some((0,4)),Some((9,12)))],vec![(0,report)],&[(0,4),(9,12)]);
        let trace = trace_document(&example,&output,&config).unwrap();
        let summary = &only(&trace)["candidate_queries"][0]["terminal_slot"]["raw_relation_summary"];
        assert_eq!(summary["gold_rank"],2);
        assert_eq!(summary["gold_namespace"],"redfm");
        assert_eq!(summary["argmax"]["label"],"docred:P57");
        assert_eq!(summary["argmax"]["same_namespace_as_gold"],false);
        assert_eq!(summary["next_ranked"]["label"],"redfm:R");
        assert_eq!(summary["best_different_namespace_positive"]["label_id"],3);
        assert_eq!(trace["counts"]["score_exact"],json!([0,1,1]));
        output.slots[0].distribution = vec![0.4,0.4,0.1,0.1];
        let tied = trace_document(&example,&output,&config).unwrap();
        let summary = &only(&tied)["candidate_queries"][0]["terminal_slot"]["raw_relation_summary"];
        assert_eq!(summary["argmax"]["kind"],"no_relation");
        assert!(summary["argmax"]["namespace"].is_null());
        assert_eq!(summary["gold_rank"],2,"ontology-order ties include NR");
        assert_eq!(summary["best_different_namespace_positive"]["rank"],4);
    }

    #[test]
    fn gold_pair_trace_duplicate_a5_fact_rows_exclude_nr_zero_and_resolve_entity_ids_cpu() {
        let (example,config,output) = a5_duplicate_fixture();
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"duplicate_representative_loss");
        assert_eq!(trace["duplicate_components"]["capture_status"],"validated_captured_links");
        assert_eq!(trace["duplicate_components"]["captured_fact_rows"],2);
        let component = &trace["duplicate_components"]["components"][0];
        assert_eq!(component["component_id"],3);
        assert_eq!(component["nodes"][0]["query_index"],2);
        assert_eq!(component["nodes"][0]["fact_row_index"],0);
        assert_eq!(component["nodes"][1]["query_index"],3);
        assert_eq!(component["nodes"][1]["fact_row_index"],1);
        assert_eq!(component["nodes"][0]["subject_entity_id"],"entity_0");
        assert_eq!(component["nodes"][1]["subject_entity_id"],"entity_1");
        assert_eq!(component["nodes"][1]["object_entity_id"],"entity_0");
        assert_eq!(component["nodes"][0]["preprojection_positive_label"],"redfm:R");
        assert_eq!(component["nodes"][0]["preprojection_positive_label_provenance"],
            "non_emitted_report_preserves_prepared_positive_label");
        assert_eq!(component["nodes"][1]["retained_relation"],"redfm:S");
        assert_eq!(component["nodes"][1]["preprojection_positive_label"],"redfm:S");
        assert_eq!(component["nodes"][1]["raw_positive_argmax_label"],"redfm:R");
        assert_eq!(component["nodes"][1]["final_emitted_label"],"redfm:S");
        assert_eq!(component["edges"][0]["left_fact_row_index"],0);
        assert_eq!(component["edges"][0]["left_query_index"],2);
        let source = only(&trace)["candidate_queries"].as_array().unwrap().iter()
            .find(|query| query["layout"] == "relation" && query["query"] == 2).unwrap();
        let path = &source["terminal_slot"]["duplicate_link_trace"];
        assert_eq!(path["connection"],"direct_edge");
        assert_eq!(path["path_query_indices"],json!([2,3]));
        assert_eq!(path["path_edges"][0]["right_fact_row_index"],1);
    }

    #[test]
    fn gold_pair_trace_duplicate_unfixed_emitted_preprojection_is_not_raw_argmax_cpu() {
        let (example,config,mut output) = a5_duplicate_fixture();
        output.diagnostics.as_mut().unwrap().query_endpoints.last_mut().unwrap().retained_relation = None;
        let trace = trace_document(&example,&output,&config).unwrap();
        let representative = &trace["duplicate_components"]["components"][0]["nodes"][1];
        assert_eq!(representative["raw_positive_argmax_label"],"redfm:R");
        assert_eq!(representative["reported_predicate_id"],"redfm:S");
        assert_eq!(representative["final_emitted_label"],"redfm:S");
        assert!(representative["preprojection_positive_label"].is_null(),
            "raw positive argmax does not prove the allowed-mask/preprojection label");
        assert!(representative["preprojection_to_reported_label_changed"].is_null());
        assert_eq!(representative["preprojection_positive_label_provenance"],"unobservable_for_unfixed_emitted_representative");
        assert_eq!(only(&trace)["bucket"],"duplicate_representative_loss");
    }

    #[test]
    fn gold_pair_trace_duplicate_transitive_bridge_and_representative_rescue_cpu() {
        let (example,mut config) = fixture();
        config.model = crate::config::A5_MODEL.into(); config.mentions_first.entity_bank_on = true;
        let mut source = slot((0,4),(9,12),0);
        source.fact_probability = 0.7; source.emitted = false; source.duplicate_representative = Some(2);
        let mut bridge = slot((9,12),(0,4),1);
        bridge.subject_entity_id = "entity_1".into(); bridge.object_entity_id = "entity_0".into();
        bridge.predicate_id = "redfm:S".into(); bridge.distribution = vec![0.1,0.1,0.8];
        bridge.fact_probability = 0.8; bridge.emitted = false; bridge.duplicate_representative = Some(2);
        let mut representative = slot((14,18),(9,12),2); representative.fact_probability = 0.95;
        let endpoints = vec![endpoint(0,Some((0,4)),Some((9,12))),endpoint(1,Some((9,12)),Some((0,4))),
            endpoint(2,Some((14,18)),Some((9,12)))].into_iter().map(|mut endpoint| {
                endpoint.round=4; endpoint.retained_relation=Some(if endpoint.query == 1 {2} else {1}); endpoint
            }).collect();
        let mut output = extraction(endpoints,vec![(0,source),(1,bridge),(2,representative)],&[(0,4),(9,12)]);
        output.output.entities[0].mentions = Some(vec![span((0,4)),span((14,18))]);
        captured_union(&mut output,vec![union_mention((0,4),Some(0.7),true,true),
            union_mention((14,18),Some(0.8),true,true),union_mention((9,12),Some(0.7),true,true)]);
        let diagnostics = output.diagnostics.as_mut().unwrap();
        diagnostics.fact_probabilities = vec![0.7,0.8,0.95];
        diagnostics.duplicate_representatives = vec![Some(2),Some(2),Some(2)];
        diagnostics.duplicate_links = vec![(0,1,0.7),(1,2,0.9)];
        let trace = trace_document(&example,&output,&config).unwrap();
        assert_eq!(only(&trace)["bucket"],"recovered","a correct representative rescues the removed same-gold-pair source");
        assert_eq!(only(&trace)["flags"]["recovered_despite_failed_alternative_query"],true);
        let component = &trace["duplicate_components"]["components"][0];
        assert_eq!(component["nodes"].as_array().unwrap().len(),3);
        assert_eq!(component["edges"].as_array().unwrap().len(),2);
        assert_eq!(component["nodes"][1]["retained_relation"],"redfm:S");
        assert_eq!(component["nodes"][1]["subject_entity_id"],"entity_1");
        let source = only(&trace)["candidate_queries"].as_array().unwrap().iter().find(|query| query["query"] == 0).unwrap();
        let path = &source["terminal_slot"]["duplicate_link_trace"];
        assert_eq!(path["connection"],"transitive_path");
        assert_eq!(path["path_query_indices"],json!([0,1,2]));
        assert_eq!(path["path_edges"].as_array().unwrap().len(),2);
        assert_eq!(path["path_edges"][0]["left_query_index"],0);
        assert_eq!(path["path_edges"][0]["right_query_index"],1);
        assert_eq!(path["path_edges"][1]["left_query_index"],1);
        assert_eq!(path["path_edges"][1]["right_query_index"],2);
        let representative = only(&trace)["candidate_queries"].as_array().unwrap().iter().find(|query| query["query"] == 2).unwrap();
        assert_eq!(representative["terminal_slot"]["duplicate_link_trace"]["connection"],"representative_self");
    }

    #[test]
    fn gold_pair_trace_duplicate_ambiguous_capture_or_other_layout_preserves_attribution_cpu() {
        let (example,config,mut output) = a5_duplicate_fixture();
        let original = trace_document(&example,&output,&config).unwrap();
        output.diagnostics.as_mut().unwrap().fact_probabilities.push(0.9);
        let ambiguous = trace_document(&example,&output,&config).unwrap();
        assert_eq!(ambiguous["duplicate_components"]["capture_status"],"not_observable");
        assert_eq!(ambiguous["counts"],original["counts"]);
        assert_eq!(only(&ambiguous)["bucket"],"duplicate_representative_loss");
        let (_,other_config) = fixture();
        let unsupported = trace_document(&example,&output,&other_config).unwrap();
        assert_eq!(unsupported["duplicate_components"]["capture_status"],"not_observable");
        assert_eq!(unsupported["counts"],original["counts"]);
        assert_eq!(only(&unsupported)["bucket"],"duplicate_representative_loss");
    }
}

