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

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::RelationExtractorConfig;
use crate::extract::{Extraction, ExtractionMode, SlotReport};
use crate::learned_output::QueryEndpoint;
use crate::train::production_data::ProductionExample;
use super::modes::{exact_entity_matches, native_entities, native_slot_matches, score};

const BUCKETS: [&str; 12] = ["recovered", "source_pair_unrated", "final_projection_or_energy_loss",
    "duplicate_representative_loss", "fact_threshold_loss", "raw_relation_not_gold",
    "retained_wrong_relation", "retained_no_relation", "zero_mass_relation", "endpoint_pair_lost_before_terminal",
    "missing_inventory_endpoint", "endpoint_pair_never_selected"];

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

fn slot_details(slot: &TerminalSlot<'_>, endpoint: &QueryEndpoint, subject: usize, object: usize,
    label: usize, config: &RelationExtractorConfig, all_slots: &BTreeMap<usize, TerminalSlot<'_>>,
    index_to_query: &BTreeMap<usize, usize>, limited: &BTreeSet<usize>) -> Value {
    let report = slot.value;
    let gold_p = report.distribution[label];
    let gold_rank = 1 + report.distribution.iter().enumerate()
        .filter(|&(index, &p)| p > gold_p || (p == gold_p && index < label)).count();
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
        "raw_gold_probability":gold_p,"raw_gold_rank":gold_rank,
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
    let rated: BTreeSet<_> = example.candidate_pairs.iter().copied().collect();
    let mut bucket_counts: BTreeMap<String,u64> = BUCKETS.iter().map(|&bucket| (bucket.into(),0)).collect();
    let mut legacy_counts: BTreeMap<String,u64> = ["recovered","missing_span","wrong_boundary_or_no_answer","wrong_relation"]
        .into_iter().map(|bucket| (bucket.into(),0)).collect();
    let mut stages = BTreeMap::new();
    let mut triples = Vec::with_capacity(gold.len());
    let mut recovered_count = 0u64;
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
                slot_details(slot,endpoint.value,subject,object,label,config,&slots,&index_to_query,&limited)));
            candidate_rows.push(json!({"layout":candidate_layout,"query":query,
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
    Ok(json!({"schema_version":1,"mode":extraction.mode,"terminal_round":terminal_round,
        "last_observed_round":readouts.keys().next_back(),"bucket_precedence":BUCKETS,
        "counts":{"gold_triples":gold.len(),"recovered":recovered_count,"false_negatives":exact.fn_,
            "score_exact":[exact.tp,exact.fp,exact.fn_],"buckets":bucket_counts,"legacy_buckets":legacy_counts,
            "furthest_stages":stages,"emitted_positive_slots":exact.emitted_positive_slots,
            "unscored_positive_slots":exact.unscored_positive_slots},"gold_triples":triples,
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
}

