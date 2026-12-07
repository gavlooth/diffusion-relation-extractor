//! One coupled revision and draw on a scheduled reverse call.
use super::*;
use crate::reverse::{CoupledMark, CoupledMarks, CoupledRelease};
use dre_relations::chain_circuit::{ChainCall, ChainSample};
use dre_relations::coupled_revision::{CoupledAction, RepeatPenalty, UnitEvent, UnitKind, WeightedPass};
use dre_relations::triplet_head::{REVISION_ACTIONS, RevisionPredictions, SoftMask, legal_revision_actions, select_coupled_action};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Nomination {
    pub slot: usize,
    pub action: CoupledAction,
    pub strength: f32,
}

pub(crate) fn eligible_owners(pre: &TripletStep, state: &MaskedState, documents: &[usize]) -> Vec<usize> {
    let queries = pre.hidden.dims()[1];
    let chain = pre.call.documents();
    let mut owners = documents.iter().flat_map(|&document| {
        let document = &chain[document];
        document.slots.iter().map(move |&slot| document.row * queries + slot)
    }).filter(|&owner| legal_revision_actions(state, owner).into_iter().any(|legal| legal)).collect::<Vec<_>>();
    owners.sort_unstable();
    owners.dedup();
    owners
}

pub(crate) fn nominate(
    pre: &TripletStep,
    state: &MaskedState,
    owners: &[usize],
    predictions: &RevisionPredictions,
    documents: &[usize],
) -> Result<Vec<Vec<Nomination>>, String> {
    let chain = pre.call.documents();
    let mut nominations = vec![Vec::new(); chain.len()];
    if owners.is_empty() {
        return Ok(nominations);
    }
    let actions = REVISION_ACTIONS.len();
    let scores = Tensor::cat(vec![predictions.gains.clone().inner(), predictions.strengths.clone().inner()], 1)
        .into_data().try_to_vec_as::<f32>().map_err(|error| error.to_string())?;
    let queries = pre.hidden.dims()[1];
    for &index in documents {
        let doc = &chain[index];
        for (slot, &owner_slot) in doc.slots.iter().enumerate() {
            let owner = doc.row * queries + owner_slot;
            let Ok(features) = owners.binary_search(&owner) else { continue; };
            let scores = &scores[features * 2 * actions..(features + 1) * 2 * actions];
            let gains = std::array::from_fn(|action| scores[action]);
            let action = select_coupled_action(gains, legal_revision_actions(state, owner))?;
            if let Some(position) = REVISION_ACTIONS.iter().position(|&candidate| candidate == action) {
                nominations[index].push(Nomination { slot, action, strength: scores[actions + position] });
            }
        }
    }
    Ok(nominations)
}

pub(crate) struct Opening {
    pub releases: Vec<Vec<CoupledRelease>>,
    pub reports: Vec<CallReport>,
}

/// Release every selected unit under the same frozen pre-opening law.
pub(crate) fn open(
    pre: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [PrepassRow<'_>],
    nominations: &[Vec<Nomination>],
    ordinary_mask: Option<&SoftMask>,
    soft_rows: &[usize],
) -> Result<Opening, String> {
    let documents = pre.call.documents();
    let queries = pre.hidden.dims()[1];
    if nominations.len() != documents.len() {
        return Err("nominations do not match pre-opening documents".into());
    }
    let mut opening = Opening {
        releases: vec![Vec::new(); documents.len()],
        reports: vec![CallReport::default(); documents.len()],
    };
    let mut refresh_rows = soft_rows.iter().copied().collect::<BTreeSet<_>>();
    let mut planned = Vec::new();
    let mut seen = BTreeSet::new();
    for row in rows.iter() {
        let doc = documents.get(row.document).ok_or("revision addresses no chain document")?;
        if !seen.insert(row.document) || doc.slots.len() != row.host.slots
            || row.births.first_newborn_id != row.host.slots
        {
            return Err("revision does not match the frozen pre-opening slots".into());
        }
        let mut selected = BTreeSet::new();
        for nomination in &nominations[row.document] {
            if !selected.insert(nomination.slot) || !nomination.strength.is_finite() || nomination.strength < 0.0 {
                return Err("invalid or duplicate coupled revision nomination".into());
            }
            let mut release = row.host.coupled_release(nomination.slot, nomination.action)
                .ok_or("illegal coupled revision nomination")?;
            release.strength = nomination.strength;
            let owner = doc.row * queries + doc.slots[release.slot];
            for (field, &member) in release.members.iter().enumerate() {
                if member && (state.supplied_indices()[owner][field].is_some()
                    || state.revealed_indices()[owner][field] != release.old[field].map(|old| state_value(old, field, owner, state.no_relation, reference)))
                {
                    return Err("coupled release does not match the pre-opening evidence".into());
                }
            }
            planned.push((owner, release));
            opening.releases[row.document].push(release);
            refresh_rows.insert(doc.row);
        }
    }
    #[cfg(test)]
    tests::CALL_SHAPE.with(|hook| if let Some(hook) = hook.borrow_mut().as_mut() {
        let released = opening.releases.iter().map(|releases| releases.iter().flat_map(|release|
            release.old.iter().enumerate().filter(|(_, old)| old.is_some())
                .map(|(field, _)| FieldRef { slot: release.slot, field })).collect()).collect::<Vec<_>>();
        hook(&state.to_chain_evidence(documents), &released);
    });
    let ordinary = if soft_rows.is_empty() {
        None
    } else if let Some(mask) = ordinary_mask {
        Some(mask.clone())
    } else {
        Some(pre.soft_mask(&pre.own_canonical_marginals(state, reference)?, reference))
    };
    if planned.is_empty() {
        if let Some(mask) = ordinary { state.set_soft_mask_rows(mask, soft_rows); }
    } else {
        let _phase = dre_core::profile::phase("release_feedback", || pre.hidden.device());
        let mut next = state.clone();
        let mut released_fields = vec![[false; CHAIN_FIELDS]; state.owners()];
        for (owner, release) in planned {
            released_fields[owner] = release.members;
            for (field, old) in release.old.iter().enumerate() {
                if old.is_some() { next.remask(owner, field)?; }
            }
        }
        let evidence = next.to_chain_evidence(documents);
        let reduced = pre.call.condition_pass(&evidence).canonical_marginals(reference)?;
        let mut released = pre.soft_mask(&reduced, reference);
        released.input_closed = ordinary_mask.or_else(|| state.soft_mask()).is_some_and(|mask| mask.input_closed);
        let keep = (0..state.owners()).map(|owner| soft_rows.contains(&(owner / queries))).collect::<Vec<_>>();
        let ordinary = ordinary.as_ref().unwrap_or(&released);
        let ordinary = if keep.iter().all(|&keep| keep) { ordinary.clone() } else { ordinary.kept(&keep) };
        let merged = ordinary.with_rows_of(&released, &released_fields);
        next.set_soft_mask_rows(merged, &refresh_rows.into_iter().collect::<Vec<_>>());
        *state = next;
    }
    for row in rows {
        opening.reports[row.document] = row.host.release_coupled(&opening.releases[row.document]);
    }
    Ok(opening)
}

fn state_value(value: FieldValue, field: usize, owner: usize, no_relation: usize, reference: &FieldReference) -> usize {
    match value {
        FieldValue::Value(value) => value,
        FieldValue::Empty if field == RELATION => no_relation,
        FieldValue::Empty => reference.inactive_index(owner),
    }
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

pub(super) fn draw_scores(
    pass: &WeightedPass,
    documents: &[usize],
    drawn: &[Vec<[usize; CHAIN_FIELDS]>],
    owners: &[Vec<usize>],
    reference: &FieldReference,
    no_relation: usize,
    readout_rows: &BTreeSet<usize>,
) -> Result<Vec<Option<Vec<f32>>>, String> {
    let events = documents
        .iter()
        .enumerate()
        .map(|(index, document)| {
            if !readout_rows.contains(document) {
                return Vec::new();
            }
            drawn[index]
                .iter()
                .enumerate()
                .filter_map(|(slot, values)| {
                    let owner = owners[index][slot];
                    let boundaries = reference.boundaries(owner);
                    (values[RELATION] != no_relation
                        && values[1..].iter().all(|&value| value < boundaries.len())
                        && values[1] < values[2]
                        && values[3] < values[4])
                        .then(|| UnitEvent {
                            slot,
                            unit: UnitKind::WholeFact,
                            fields: std::array::from_fn(|field| {
                                if field == RELATION {
                                    FieldEvidence::Values(vec![values[field]])
                                } else {
                                    FieldEvidence::EndpointValues(reference.aliases(owner, values[field]).to_vec())
                                }
                            }),
                        })
                })
                .collect()
        })
        .collect::<Vec<Vec<_>>>();
    if events.iter().all(Vec::is_empty) {
        return Ok(documents
            .iter()
            .enumerate()
            .map(|(index, document)| {
                readout_rows
                    .contains(document)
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
    documents.iter()
        .enumerate()
        .map(|(index, document)| {
            if !readout_rows.contains(document) {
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

pub(crate) struct Draws {
    pub outcomes: Vec<RefinedDraw>,
    pub repeats: Vec<Vec<RepeatPenalty>>,
}

pub(crate) struct ContentLaw {
    pub law: WeightedPass,
    pub owners: Vec<Vec<usize>>,
    pub repeats: Vec<Vec<RepeatPenalty>>,
    call: ChainCall,
    evidence: Vec<ChainEvidence>,
}

pub(crate) struct ContentDraw {
    pub(crate) sample: ChainSample,
    pub drawn: Vec<Vec<[usize; CHAIN_FIELDS]>>,
}

impl ContentLaw {
    /// Complete FFBS outcomes for both the live transition and its detached intervention.
    pub(crate) fn draw(&self, uniforms: &ChainUniforms, reference: &FieldReference, no_relation: usize)
        -> Result<ContentDraw, String>
    {
        let _phase = dre_core::profile::component("extract_call_draw", || self.law.log_evidence().device());
        let sample = self.law.sample_weighted(uniforms);
        let drawn = sample.documents.iter().zip(&self.owners)
            .map(|(draw, owners)| record_values(draw, owners, reference, no_relation))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ContentDraw { sample, drawn })
    }
}

/// One normalized content law for all listed chain documents.
pub(crate) fn content_law(
    step: &TripletStep,
    state: &MaskedState,
    reference: &FieldReference,
    documents: &[usize],
    releases: &[Vec<CoupledRelease>],
) -> Result<ContentLaw, String> {
    if !documents.windows(2).all(|pair| pair[0] < pair[1])
        || documents.iter().any(|&document| document >= step.call.documents().len())
        || releases.len() != step.call.documents().len()
    {
        return Err("coupled content documents do not match the circuit layout".into());
    }
    let call = step.call.documents_subset(documents);
    let queries = step.hidden.dims()[1];
    let owners = call.documents().iter().map(|document| {
        document.slots.iter().map(|&slot| document.row * queries + slot).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let evidence = state.to_chain_evidence(call.documents());
    let repeats = documents.iter().zip(&owners).map(|(&document, owners)| {
        releases[document].iter().map(|release| {
            let owner = *owners.get(release.slot).ok_or("repeat event outside the materialized slots")?;
            let old_empty = release.old[RELATION] == Some(FieldValue::Empty);
            let fields = std::array::from_fn(|field| {
                if old_empty && field != RELATION { return FieldEvidence::Hidden; }
                release.old[field].map_or(FieldEvidence::Hidden, |value| value_evidence(field, value, owner, reference, step))
            });
            Ok(RepeatPenalty {
                event: UnitEvent { slot: release.slot, unit: release.kind(), fields },
                strength: release.strength,
            })
        }).collect::<Result<Vec<_>, String>>()
    }).collect::<Result<Vec<_>, _>>()?;
    let law = {
        let _phase = dre_core::profile::component("extract_call_pass", || step.hidden.device());
        WeightedPass::new(&call, &evidence, &repeats)
    };
    Ok(ContentLaw { law, owners, repeats, call, evidence })
}

pub(crate) fn refine(
    step: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [RowCall<'_>],
    releases: &[Vec<CoupledRelease>],
    threshold: f64,
    readout_rows: &BTreeSet<usize>,
) -> Result<Draws, String> {
    if rows.is_empty() {
        return Ok(Draws { outcomes: Vec::new(), repeats: vec![Vec::new(); releases.len()] });
    }
    let listed = rows.iter().map(|row| row.document).collect::<Vec<_>>();
    let content = content_law(step, state, reference, &listed, releases)?;
    let documents = content.call.documents();
    let owners = &content.owners;
    let law = &content.law;
    let mut uniforms = ChainUniforms { documents: Vec::with_capacity(rows.len()) };
    for (row, document) in rows.iter_mut().zip(documents) {
        if document.slots.len() != row.host.slots {
            return Err("coupled content differs from materialized slots".into());
        }
        uniforms.documents.push((0..ChainUniforms::per_document(document.slots.len()))
            .map(|_| row.rng.random()).collect());
    }
    let ContentDraw { sample, drawn } = content.draw(&uniforms, reference, step.no_relation)?;
    if dre_core::profile::component_profile_enabled() && rows.iter().any(|row| row.births.next_level == 0.0 && readout_rows.contains(&row.document)) {
        terminal_slot_dump(step, &content, &drawn, rows, reference, readout_rows)?;
    }
    let scores = draw_scores(law, &listed, &drawn, owners, reference, step.no_relation, readout_rows)?;

    let marks = rows.iter_mut().zip(&drawn).zip(&sample.documents).map(|((row, values), sample)| {
        CoupledMarks::new(row.host, sample, row.births, std::mem::take(&mut row.revisions),
            &releases[row.document], |field| drawn_value(values, step.no_relation, field))
    }).collect::<Result<Vec<_>, _>>()?;
    let events = marks.iter().enumerate().map(|(row, marks)| marks.score_marks().iter()
        .map(|mark| proposal(mark, &drawn[row], &owners[row], reference, step)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let alone = if events.iter().all(Vec::is_empty) { vec![Vec::new(); rows.len()] } else {
        let _phase = dre_core::profile::component("extract_call_scores", || step.hidden.device());
        law.alone_log_probabilities(&events)
    };
    let ranked = rows.iter().zip(&drawn).zip(marks).zip(alone).map(|(((row, values), marks), confidence)| {
        marks.rank(row.host.slots, confidence, |field| drawn_value(values, step.no_relation, field))
    }).collect::<Result<Vec<_>, _>>()?;
    let events = ranked.iter().enumerate().map(|(row, marks)| marks.dependence_marks().iter()
        .map(|mark| proposal(mark, &drawn[row], &owners[row], reference, step)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let dependence = if events.iter().all(Vec::is_empty) {
        vec![Vec::new(); rows.len()]
    } else {
        let _phase = dre_core::profile::phase("grouped_dependence", || step.hidden.device());
        law.grouped_alone_and_dependence(&events).dependence
    };
    let recorded = rows.iter().zip(documents)
        .filter(|(row, _)| row.host.slots > 0 && row.births.next_level != 0.0)
        .map(|(_, document)| document.row).collect::<Vec<_>>();
    let marginals = (!recorded.is_empty()).then(|| law.canonical_marginals(reference)).transpose()?;

    let mut outcomes = Vec::with_capacity(rows.len());
    let mut hosts = Vec::with_capacity(rows.len());
    let mut next = state.clone();
    for (((((row, values), marks), dependence), scores), owners) in rows.iter().zip(drawn)
        .zip(ranked).zip(dependence).zip(scores).zip(owners)
    {
        let report = marks.plan_commit(&dependence, threshold, &releases[row.document], |field| {
            drawn_value(&values, step.no_relation, field)
        })?;
        let mut host = row.host.clone();
        for &(field, value) in &report.committed {
            let owner = owners[field.slot];
            host.reveal(field, value)?;
            next.reveal(owner, field.field, state_value(value, field.field, owner, step.no_relation, reference))?;
        }
        hosts.push(host);
        outcomes.push((report, values, scores));
    }
    if let Some(marginals) = marginals {
        next.record_call(step, &marginals, &recorded);
    }
    for (row, host) in rows.iter_mut().zip(hosts) {
        *row.host = host;
    }
    *state = next;
    let mut all_repeats = vec![Vec::new(); releases.len()];
    for (document, repeats) in listed.into_iter().zip(content.repeats) {
        all_repeats[document] = repeats;
    }
    Ok(Draws { outcomes, repeats: all_repeats })
}

/// The weighted terminal law and the plain unit-law reference for profiling.
fn terminal_slot_dump(step:&TripletStep,content:&ContentLaw,values:&[Vec<[usize;CHAIN_FIELDS]>],
    rows:&[RowCall<'_>],reference:&FieldReference,readout_rows:&BTreeSet<usize>)->Result<(),String>{
    let marginals=content.law.canonical_marginals(reference)?;
    let read=|log:Tensor<3>|->Result<(Vec<f32>,usize),String>{
        let width=log.dims()[2];
        Ok((log.exp().into_data().convert::<f32>().to_vec::<f32>().map_err(|error|format!("{error:?}"))?,width))
    };
    let (relation,labels)=read(marginals.log_relation)?;
    let unit=if content.repeats.iter().flatten().any(|penalty| penalty.strength != 0.0) {
        read(content.call.canonical_field_marginals(&content.evidence,reference)?.log_relation)?.0
    } else {relation.clone()};
    let mut endpoints=Vec::with_capacity(4);
    for tensor in marginals.log_endpoints {endpoints.push(read(tensor)?);}
    let argmax=|values:&[f32]|values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).map(|(index,&p)|(index,p));
    for (d,(row,values)) in rows.iter().zip(values).enumerate().filter(|(_, (row,_))|row.births.next_level==0.0 && readout_rows.contains(&row.document)) {
        let document=&content.call.documents()[d];
        for (slot,&owner) in content.owners[d].iter().enumerate() {
            let boundaries=reference.boundaries(owner);
            let byte=|index:usize|boundaries.get(index).copied();
            let law=&relation[owner*labels..(owner+1)*labels];
            let best=argmax(&law.iter().enumerate().map(|(label,&p)|if label==step.no_relation {f32::NEG_INFINITY} else {p}).collect::<Vec<_>>());
            let unit_law=&unit[owner*labels..(owner+1)*labels];
            let unit_best=argmax(&unit_law.iter().enumerate().map(|(label,&p)|if label==step.no_relation {f32::NEG_INFINITY} else {p}).collect::<Vec<_>>());
            let unit_above=unit_law.iter().enumerate().filter(|&(label,&p)|label!=step.no_relation&&p>0.01).map(|(label,&p)|serde_json::json!([label,p])).collect::<Vec<_>>();
            let unit_below=unit_law.iter().enumerate().filter(|&(label,&p)|label!=step.no_relation&&p<=0.01).map(|(_,&p)|f64::from(p)).sum::<f64>();
            let ends=endpoints.iter().map(|(values,width)|{
                let (index,p)=argmax(&values[owner*width..(owner+1)*width]).unwrap_or((usize::MAX,0.0));
                serde_json::json!([byte(index),p])
            }).collect::<Vec<_>>();
            let hidden=(0..CHAIN_FIELDS).map(|field|matches!(content.evidence[d].fields[slot][field],FieldEvidence::Hidden)).collect::<Vec<_>>();
            let draw=values[slot];
            eprintln!("{}",serde_json::json!({"kind":"terminal_slot","row":document.row,"trajectory":row.trajectory,"slot":slot,
                "p_no_relation":law.get(step.no_relation),"relation":best.map(|b|b.0),"p_relation":best.map(|b|b.1),
                "temperature":step.call.temperature(),
                "unit":{"p_no_relation":unit_law.get(step.no_relation),"relation":unit_best.map(|b|b.0),"p_relation":unit_best.map(|b|b.1),
                    "relations_above_1pct":unit_above.len(),"above_1pct":unit_above,"mass_below_1pct":unit_below},
                "endpoints":ends,"hidden":hidden,
                "draw":{"relation":draw[RELATION],"subject":[byte(draw[1]),byte(draw[2])],"object":[byte(draw[3]),byte(draw[4])]}}));
        }
    }
    Ok(())
}
