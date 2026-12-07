//! One scheduled coupled transition. The policy supplies action nominations and finite strengths.
use super::*;
use crate::reverse::{CoupledMark, CoupledMarks, CoupledRelease};
use dre_relations::chain_circuit::ChainCall;
use dre_relations::coupled_revision::{
    CoupledAction, RepeatPenalty, UnitEvent, UnitKind, WeightedPass,
};

/// Policy inputs contain source, observations and normalized circuit laws only.
pub(super) trait RevisionPolicy {
    fn actions(
        &self,
        denoiser: &TripletDenoiser,
        pre: &TripletStep,
        state: &MaskedState,
        pass: Option<&ConditionPass>,
        rows: &[PrepassRow<'_>],
    ) -> Result<Vec<Vec<CoupledAction>>, String>;

    fn penalties(
        &self,
        unit_law: &WeightedPass,
        events: &[Vec<UnitEvent>],
    ) -> Result<Vec<Vec<RepeatPenalty>>, String>;

    /// The fixed-checkpoint policy still reads H139's saved law features.
    fn uses_saved_laws(&self) -> bool {
        false
    }

    /// The ordinary coupled content law uses the native temperature.
    fn temperature(&self, _old_temperature: f32) -> f32 {
        1.0
    }
}

pub(super) struct Opening {
    pub releases: Vec<Vec<CoupledRelease>>,
    pub reports: Vec<CallReport>,
}

impl Opening {
    pub fn released_fields(&self, queries: usize) -> Vec<[bool; CHAIN_FIELDS]> {
        let mut fields = vec![[false; CHAIN_FIELDS]; self.releases.len() * queries];
        for (row, releases) in self.releases.iter().enumerate() {
            for release in releases {
                fields[row * queries + release.slot] = release.members;
            }
        }
        fields
    }

    pub fn has_releases(&self) -> bool {
        self.releases.iter().any(|rows| !rows.is_empty())
    }
}

/// Apply all selected releases to the same frozen prepass before refreshing their soft evidence.
pub(super) fn open(
    policy: &dyn RevisionPolicy,
    denoiser: &TripletDenoiser,
    pre: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [PrepassRow<'_>],
    marginals: Option<&CanonicalFieldMarginals>,
    pass: Option<&ConditionPass>,
) -> Result<Opening, String> {
    let _phase = dre_core::profile::component("coupled_release_feedback", || pre.hidden.device());
    let documents = pre.call.documents();
    let queries = pre.hidden.dims()[1];
    let mut opening = Opening {
        releases: vec![Vec::new(); documents.len()],
        reports: vec![CallReport::default(); documents.len()],
    };
    let actions = policy.actions(denoiser, pre, state, pass, rows)?;
    if actions.len() != rows.len() {
        return Err("one coupled action list is required per advancing row".into());
    }
    let mut active = Vec::new();
    for (row, actions) in rows.iter_mut().zip(actions) {
        let document = documents
            .get(row.document)
            .ok_or("coupled revision addresses no document")?;
        if document.row != row.document
            || document.slots.len() != row.host.slots
            || row.births.first_newborn_id != row.host.slots
        {
            return Err("coupled revision requires the extraction slot layout".into());
        }
        let (report, releases) = row.host.release_coupled(&actions)?;
        for field in &report.remasked {
            state.remask(
                document.row * queries + document.slots[field.slot],
                field.field,
            )?;
        }
        if !document.slots.is_empty() {
            active.push(document.row);
        }
        opening.releases[row.document] = releases;
        opening.reports[row.document] = report;
    }
    if let Some(marginals) = marginals {
        let original = pre.soft_mask(marginals, reference);
        let feedback = if opening.has_releases() {
            let evidence = state.to_chain_evidence(documents);
            let released = pre
                .call
                .condition_pass(&evidence)
                .canonical_marginals(reference)?;
            original.with_rows_of(
                &pre.soft_mask(&released, reference),
                &opening.released_fields(queries),
            )
        } else {
            original
        };
        state.set_soft_mask_rows(feedback, &active);
    }
    Ok(opening)
}

fn value_evidence(
    field: usize,
    value: FieldValue,
    owner: usize,
    reference: &FieldReference,
    step: &TripletStep,
) -> FieldEvidence {
    match value {
        FieldValue::Empty if field == RELATION => FieldEvidence::Values(vec![step.no_relation]),
        FieldValue::Empty => FieldEvidence::Values(vec![step.context.none + 1]),
        FieldValue::Value(value) if field == RELATION => FieldEvidence::Values(vec![value]),
        FieldValue::Value(value) => {
            FieldEvidence::EndpointValues(reference.aliases(owner, value).to_vec())
        }
    }
}

fn proposal(
    mark: &CoupledMark,
    value: &[[usize; CHAIN_FIELDS]],
    owners: &[usize],
    reference: &FieldReference,
    step: &TripletStep,
) -> UnitEvent {
    UnitEvent {
        slot: mark.slot,
        unit: mark.unit,
        fields: std::array::from_fn(|field| {
            if mark.members[field] {
                value_evidence(
                    field,
                    drawn_value(
                        value,
                        step.no_relation,
                        FieldRef {
                            slot: mark.slot,
                            field,
                        },
                    ),
                    owners[mark.slot],
                    reference,
                    step,
                )
            } else {
                FieldEvidence::Hidden
            }
        }),
    }
}

fn draw_scores(
    pass: &WeightedPass,
    rows: &[RowCall<'_>],
    drawn: &[Vec<[usize; CHAIN_FIELDS]>],
    owners: &[Vec<usize>],
    reference: &FieldReference,
    step: &TripletStep,
    readout_rows: &BTreeSet<usize>,
) -> Result<Vec<Option<Vec<f32>>>, String> {
    let events = rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            if !readout_rows.contains(&row.document) {
                return Vec::new();
            }
            drawn[index]
                .iter()
                .enumerate()
                .filter_map(|(slot, values)| {
                    let owner = owners[index][slot];
                    let boundaries = reference.boundaries(owner);
                    (values[RELATION] != step.no_relation
                        && values[1..].iter().all(|&value| value < boundaries.len())
                        && values[1] < values[2]
                        && values[3] < values[4])
                        .then(|| UnitEvent {
                            slot,
                            unit: UnitKind::WholeFact,
                            fields: std::array::from_fn(|field| {
                                value_evidence(
                                    field,
                                    FieldValue::Value(values[field]),
                                    owner,
                                    reference,
                                    step,
                                )
                            }),
                        })
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    if events.iter().all(Vec::is_empty) {
        return Ok(rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                readout_rows
                    .contains(&row.document)
                    .then(|| vec![0.0; drawn[index].len()])
            })
            .collect());
    }
    let totals = pass
        .log_evidence()
        .into_data()
        .try_to_vec_as::<f64>()
        .map_err(|error| format!("cannot read weighted draw log evidence: {error}"))?;
    let probabilities = pass.alone_log_probabilities(&events);
    rows.iter()
        .enumerate()
        .map(|(index, row)| {
            if !readout_rows.contains(&row.document) {
                return Ok(None);
            }
            let total = totals.get(index).copied().unwrap_or(0.0);
            if !total.is_finite() {
                return Err(format!(
                    "weighted draw condition has invalid log evidence {total}"
                ));
            }
            let mut result = vec![0.0; drawn[index].len()];
            for (event, &log) in events[index].iter().zip(&probabilities[index]) {
                let event_log = total + log;
                let rounding = f64::from(f32::EPSILON)
                    * (1.0 + event_log.abs().max(total.abs()))
                    * (1.0 + drawn[index].len() as f64 * CHAIN_FIELDS as f64);
                if !log.is_finite() || log > rounding {
                    return Err(format!(
                        "weighted draw has invalid canonical mass at slot {}: log={log} total={total} rounding={rounding}",
                        event.slot
                    ));
                }
                result[event.slot] = log.min(0.0).exp() as f32;
            }
            Ok(Some(result))
        })
        .collect()
}

pub(super) struct Draws {
    pub outcomes: Vec<RefinedDraw>,
    pub repeats: Vec<Vec<RepeatPenalty>>,
}

pub(super) fn refine(
    policy: &dyn RevisionPolicy,
    step: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [RowCall<'_>],
    releases: &[Vec<CoupledRelease>],
    threshold: f64,
    readout_rows: &BTreeSet<usize>,
    alternate: Option<&TripletStep>,
) -> Result<Draws, String> {
    let _phase = dre_core::profile::component("coupled_content_law", || step.hidden.device());
    let listed = rows.iter().map(|row| row.document).collect::<Vec<_>>();
    if !listed.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err("coupled content rows must be in document order".into());
    }
    let call = step.call.documents_subset(&listed);
    let documents = call.documents();
    let queries = step.hidden.dims()[1];
    let owners = documents
        .iter()
        .map(|document| {
            document
                .slots
                .iter()
                .map(|&slot| document.row * queries + slot)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let evidence = state.to_chain_evidence(documents);
    let mut uniforms = ChainUniforms {
        documents: Vec::with_capacity(rows.len()),
    };
    let mut old_events = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter_mut().enumerate() {
        let document = &documents[index];
        if document.slots.len() != row.host.slots {
            return Err("coupled content differs from materialized slots".into());
        }
        uniforms.documents.push(
            (0..ChainUniforms::per_document(document.slots.len()))
                .map(|_| row.rng.random())
                .collect(),
        );
        old_events.push(
            releases[row.document]
                .iter()
                .map(|release| UnitEvent {
                    slot: release.slot,
                    unit: release.kind(),
                    fields: std::array::from_fn(|field| {
                        release.old[field].map_or(FieldEvidence::Hidden, |value| {
                            value_evidence(
                                field,
                                value,
                                owners[index][release.slot],
                                reference,
                                step,
                            )
                        })
                    }),
                })
                .collect::<Vec<_>>(),
        );
    }
    let native = WeightedPass::new(&call, &evidence, &vec![Vec::new(); rows.len()]);
    let repeats = policy.penalties(&native, &old_events)?;
    if repeats.len() != rows.len() {
        return Err("coupled strengths differ from the content rows".into());
    }
    let applied = repeats
        .iter()
        .any(|row| row.iter().any(|repeat| repeat.strength != 0.0));
    let weighted = applied.then(|| WeightedPass::new(&call, &evidence, &repeats));
    let law = weighted.as_ref().unwrap_or(&native);
    let sample = law.sample_weighted(&uniforms);
    let drawn = sample
        .documents
        .iter()
        .zip(&owners)
        .map(|(draw, owners)| record_values(draw, owners, reference, step.no_relation))
        .collect::<Result<Vec<_>, _>>()?;
    let scores = draw_scores(law, rows, &drawn, &owners, reference, step, readout_rows)?;

    #[cfg(test)]
    if h162_test1::active() {
        h162_test1::record_content(
            step,
            &call,
            law,
            &evidence,
            &uniforms,
            rows,
            releases,
            &old_events,
            &repeats,
            &drawn,
            &scores,
            &owners,
            reference,
            alternate,
            &native,
        )?;
    }
    #[cfg(not(test))]
    let _ = alternate;

    let marks = rows
        .iter_mut()
        .zip(&drawn)
        .zip(&sample.documents)
        .map(|((row, values), sample)| {
            CoupledMarks::new(
                row.host,
                sample,
                row.births,
                std::mem::take(&mut row.revisions),
                &releases[row.document],
                |field| drawn_value(values, step.no_relation, field),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let events = marks
        .iter()
        .enumerate()
        .map(|(row, marks)| {
            marks
                .score_marks()
                .iter()
                .map(|mark| proposal(mark, &drawn[row], &owners[row], reference, step))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let alone = law.alone_log_probabilities(&events);
    let ranked = rows
        .iter()
        .zip(&drawn)
        .zip(marks)
        .zip(alone)
        .map(|(((row, values), marks), confidence)| {
            marks.rank(row.host.slots, confidence, |field| {
                drawn_value(values, step.no_relation, field)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let events = ranked
        .iter()
        .enumerate()
        .map(|(row, marks)| {
            marks
                .dependence_marks()
                .iter()
                .map(|mark| proposal(mark, &drawn[row], &owners[row], reference, step))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let dependence = law.grouped_alone_and_dependence(&events).dependence;
    let recorded = rows
        .iter()
        .zip(documents)
        .filter(|(row, _)| row.host.slots > 0 && row.births.next_level != 0.0)
        .map(|(_, document)| document.row)
        .collect::<Vec<_>>();
    if !recorded.is_empty() {
        let marginals = law.canonical_marginals(reference)?;
        if policy.uses_saved_laws() {
            state.record_call(step, &marginals, &[], &recorded);
        } else {
            state.set_soft_mask_rows(step.soft_mask(&marginals, reference), &recorded);
        }
    }

    let outcomes = rows
        .iter_mut()
        .zip(drawn)
        .zip(ranked)
        .zip(dependence)
        .zip(scores)
        .zip(&owners)
        .map(|(((((row, values), marks), dependence), scores), owners)| {
            let report = marks.commit(row.host, &dependence, threshold, |field| {
                drawn_value(&values, step.no_relation, field)
            })?;
            for &(field, value) in &report.committed {
                let owner = owners[field.slot];
                let value = match value {
                    FieldValue::Value(value) => value,
                    FieldValue::Empty if field.field == RELATION => step.no_relation,
                    FieldValue::Empty => reference.inactive_index(owner),
                };
                state.reveal(owner, field.field, value)?;
            }
            Ok((report, values, scores))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut physical_repeats = vec![Vec::new(); step.call.documents().len()];
    for (row, repeats) in listed.into_iter().zip(repeats) {
        physical_repeats[row] = repeats;
    }
    Ok(Draws {
        outcomes,
        repeats: physical_repeats,
    })
}
