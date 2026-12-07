use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::chain_circuit::{ChainDocument, ChainSample, RELATION};
use crate::factor_constraints::{
    ConstraintRule, ConstraintSlot, EntityFacts, OntologyConstraints, Rule, SolverLimits,
    TypeProvenance,
};
use crate::field_state::FieldReference;

use crate::coupled_revision::Grouped;

pub(super) fn project(
    sample: &ChainSample,
    documents: &[ChainDocument],
    reference: &FieldReference,
    queries: usize,
    labels: usize,
    scores: &Grouped,
    pool_four_trajectories: bool,
) -> Result<Value, String> {
    let no_relation = labels - 1;
    let labels_by_index = (0..labels)
        .map(|label| format!("synthetic:{label}"))
        .collect::<Vec<_>>();
    let solver = OntologyConstraints {
        version: 1,
        namespace: "synthetic".into(),
        rules: labels_by_index[..no_relation]
            .iter()
            .enumerate()
            .map(|(i, label)| ConstraintRule {
                id: format!("test0_antisymmetry_{i}"),
                hard: true,
                source: "H162 synthetic fixture".into(),
                exceptions: Vec::new(),
                rule: Rule::Antisymmetric {
                    label: label.clone(),
                },
            })
            .collect(),
        candidates: Vec::new(),
        notes: Vec::new(),
    }
    .compile(&labels_by_index, no_relation)?;
    let output_domain = (0..labels).collect::<Vec<_>>();
    let mut raw = 0usize;
    let mut invalid = 0usize;
    let mut duplicate = 0usize;
    let mut kept = 0usize;
    let mut repairs = 0usize;
    let mut limited_search_conflicts = 0usize;
    let mut pooled_count = 0usize;
    if sample.documents.len() != documents.len() || scores.alone.len() != documents.len() {
        return Err("terminal document shapes differ".into());
    }
    let source_rows = if pool_four_trajectories { 4 } else { 1 };
    if pool_four_trajectories {
        let owner = |doc: &ChainDocument| doc.slots.first().map(|slot| doc.row * queries + slot);
        let first = documents
            .first()
            .and_then(owner)
            .ok_or("missing pooled source")?;
        if documents.len() != 4
            || documents.iter().any(|doc| {
                owner(doc)
                    .is_none_or(|owner| reference.boundaries(owner) != reference.boundaries(first))
            })
        {
            return Err("four trajectory rows must have the same synthetic byte boundaries".into());
        }
    }
    for source in (0..documents.len()).step_by(source_rows) {
        let mut pooled = BTreeMap::<_, (usize, f64)>::new();
        for row in source..source + source_rows {
            let draw = &sample.documents[row];
            let document = &documents[row];
            let scores = &scores.alone[row];
            if draw.facts.len() != scores.len() || draw.facts.len() != document.slots.len() {
                return Err("terminal scores do not cover the joint draw".into());
            }
            // Each canonical fact contributes at most one vote from each complete joint draw.
            let mut canonical = BTreeMap::<_, f64>::new();
            for (slot, (values, &log_mass)) in draw.facts.iter().zip(scores).enumerate() {
                let relation = values[RELATION];
                if relation == no_relation {
                    continue;
                }
                if relation >= labels || !log_mass.is_finite() || log_mass > 1e-5 {
                    return Err("invalid terminal fact or normalized log probability".into());
                }
                raw += 1;
                let owner = document.row * queries + document.slots[slot];
                let endpoints = draw.endpoints[slot].map(|point| {
                    let index = reference.canonical_index(owner, point)?;
                    reference.boundaries(owner).get(index).copied()
                });
                let [Some(a), Some(b), Some(c), Some(d)] = endpoints else {
                    invalid += 1;
                    continue;
                };
                if a >= b || c >= d {
                    invalid += 1;
                    continue;
                }
                canonical
                    .entry(((a, b), relation, (c, d)))
                    .and_modify(|score| {
                        *score = score.max(log_mass);
                        duplicate += 1;
                    })
                    .or_insert(log_mass);
            }
            for (fact, score) in canonical {
                pooled
                    .entry(fact)
                    .and_modify(|(votes, mass)| {
                        *votes += 1;
                        *mass = mass.max(score);
                    })
                    .or_insert((1, score));
            }
        }
        pooled_count += pooled.len();
        let mut entity_index = BTreeMap::new();
        let mut slots = Vec::new();
        let mut fixed = Vec::new();
        let mut log_scores = Vec::new();
        let mut probabilities = Vec::new();
        for ((subject, relation, object), (votes, mass)) in pooled {
            let next = entity_index.len();
            let subject = *entity_index.entry(subject).or_insert(next);
            let next = entity_index.len();
            let object = *entity_index.entry(object).or_insert(next);
            slots.push(ConstraintSlot { subject, object });
            fixed.push(Some(relation));
            let mut row = vec![f64::NEG_INFINITY; labels];
            row[relation] = mass;
            log_scores.push(row);
            probabilities.push(votes as f64 / source_rows as f64);
        }
        let entities = (0..entity_index.len())
            .map(|index| EntityFacts {
                id: format!("span_{index}"),
                canonical_id: None,
                types: Vec::new(),
                provenance: TypeProvenance::Unknown,
                types_complete: false,
            })
            .collect::<Vec<_>>();
        let groups = (0..entities.len()).collect::<Vec<_>>();
        let domains = vec![output_domain.as_slice(); slots.len()];
        let projected = solver.project_facts(
            &slots,
            &entities,
            &groups,
            &log_scores,
            &probabilities,
            Some(&fixed),
            &domains,
            SolverLimits::default(),
        )?;
        kept += projected
            .solution
            .labels
            .iter()
            .filter(|&&label| label != no_relation)
            .count();
        repairs += projected.repaired.len();
        limited_search_conflicts += projected.limited_search_conflicts.len();
    }
    Ok(json!({
        "drawn_positive_slots":raw,
        "invalid_source_spans":invalid,
        "duplicate_facts_in_draws":duplicate,
        "canonical_candidates_after_pooling":pooled_count,
        "trajectories_per_source":source_rows,
        "projected_facts":kept,
        "rule_repairs":repairs,
        "limited_search_conflicts":limited_search_conflicts,
        "projection_method":"exact canonical tuple pooling and synthetic ontology projection",
    }))
}
