//! Circuit-scored revision followed by ordinary fresh-field draws.
use super::*;
use crate::reverse::{CoupledMark, CoupledMarks, CoupledRelease};
use dre_relations::chain_circuit::{ChainCall, ChainSample, ConditionPass, HeldScope};
use dre_relations::coupled_revision::{CoupledAction, UnitEvent, UnitKind};
use dre_relations::triplet_head::SoftMask;
#[cfg(test)]
thread_local! { static SINGLE_REVISION_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }

/// Select the proposal width for the registered fixed-checkpoint validation.
#[cfg(test)]
pub(crate) fn set_single_revision_scope(single: bool) { SINGLE_REVISION_SCOPE.with(|value|value.set(single)); }

fn single_revision_scope() -> bool {
    #[cfg(test)] { SINGLE_REVISION_SCOPE.with(std::cell::Cell::get) }
    #[cfg(not(test))] { true }
}

pub(crate) fn revision_seed(key: u64, call: usize) -> u64 {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"held-scope-circuit-revision");
    hash.update(key.to_le_bytes());
    hash.update((call as u64).to_le_bytes());
    u64::from_le_bytes(hash.finalize()[..8].try_into().expect("eight hash bytes"))
}

pub(crate) struct Opening { pub reports: Vec<CallReport> }

/// Compare complete replacement events before changing either representation of the state.
pub(crate) fn open(
    pre: &TripletStep, state: &mut MaskedState, reference: &FieldReference,
    rows: &mut [PrepassRow<'_>], ordinary_mask: Option<&SoftMask>, soft_rows: &[usize],
) -> Result<Opening, String> {
    let documents = pre.call.documents();
    let queries = pre.hidden.dims()[1];
    let evidence = state.to_chain_evidence(documents);
    let mut candidates = vec![Vec::<CoupledRelease>::new(); documents.len()];
    let mut seen = BTreeSet::new();
    for row in rows.iter() {
        if !seen.insert(row.document) { return Err("duplicate revision document".into()); }
        let doc = documents.get(row.document).ok_or("revision addresses no chain document")?;
        if doc.slots.len() != row.host.slots || row.births.first_newborn_id != row.host.slots {
            return Err("revision differs from existing slots".into());
        }
        for slot in 0..row.host.slots {
            for action in [CoupledAction::SubjectPair, CoupledAction::ObjectPair, CoupledAction::WholeFact] {
                if let Some(release) = row.host.coupled_release(slot, action) {
                    let owner = doc.row * queries + doc.slots[slot];
                    for (field, old) in release.old.iter().enumerate() {
                        if let Some(old) = old {
                            if state.supplied_indices()[owner][field].is_some()
                                || state.revealed_indices()[owner][field] != Some(state_value(*old,field,owner,state.no_relation,reference)) {
                                return Err("revision differs from the held input state".into());
                            }
                        }
                    }
                    if !candidates[row.document].iter().any(|old| old.slot == release.slot
                        && old.old.map(|value|value.is_some()) == release.old.map(|value|value.is_some())) {
                        candidates[row.document].push(release);
                    }
                }
            }
        }
    }
    let scopes = candidates.iter().map(|list| list.iter().map(|release| HeldScope {
        slot: release.slot, fields: std::array::from_fn(|field| release.old[field].is_some()),
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    #[cfg(test)]
    tests::CALL_SHAPE.with(|hook| if let Some(hook) = hook.borrow_mut().as_mut() {
        let released = candidates.iter().map(|list| list.iter().flat_map(|release|
            release.old.iter().enumerate().filter(|(_,old)|old.is_some())
                .map(|(field,_)|FieldRef{slot:release.slot,field})).collect()).collect::<Vec<_>>();
        hook(&evidence,&released);
    });
    let logs = if scopes.iter().all(Vec::is_empty) { vec![Vec::new(); documents.len()] }
        else { pre.call.held_scope_log_probabilities(&evidence, &scopes)? };
    let mut selected = vec![Vec::<CoupledRelease>::new(); documents.len()];
    let mut uniforms = ChainUniforms { documents: vec![Vec::new(); documents.len()] };
    for row in rows.iter() {
        let mut rng = StdRng::seed_from_u64(row.revision_key);
        let mut ranked = BTreeMap::<usize, (f64, f64, CoupledRelease)>::new();
        if logs[row.document].len() != candidates[row.document].len() { return Err("missing held-scope score".into()); }
        for (release, &log) in candidates[row.document].iter().zip(&logs[row.document]) {
            if log.is_nan() || log == f64::INFINITY { return Err("invalid held-scope conditional probability".into()); }
            let meaningful = if release.old[RELATION] == Some(FieldValue::Empty) { 1 }
                else { release.old.iter().filter(|value| value.is_some()).count() };
            let surprise = -log.min(0.0) / meaningful as f64;
            let disagreement = -log.min(0.0).exp_m1();
            let entry = ranked.entry(release.slot).or_insert((surprise, disagreement, *release));
            if surprise > entry.0 { *entry = (surprise, disagreement, *release); }
        }
        let mut ranked = ranked.into_values().collect::<Vec<_>>();
        ranked.sort_by(|a,b| b.0.total_cmp(&a.0).then(a.2.slot.cmp(&b.2.slot)));
        let mass = ranked.iter().map(|entry| entry.1).sum::<f64>();
        let rounding = rng.random::<f64>();
        let count = if single_revision_scope() { usize::from(!ranked.is_empty()) }
            else { mass.floor() as usize + usize::from(rounding < mass.fract()) };
        selected[row.document] = ranked.into_iter().take(count).map(|entry| entry.2).collect();
        uniforms.documents[row.document] = (0..ChainUniforms::per_document(row.host.slots)).map(|_| rng.random()).collect();
    }
    let mut reduced = evidence.clone();
    for (document, list) in selected.iter().enumerate() {
        for release in list {
            for (field, old) in release.old.iter().enumerate() {
                if old.is_some() { reduced[document].fields[release.slot][field] = FieldEvidence::Hidden; }
            }
        }
    }
    let mut reports = vec![CallReport::default(); documents.len()];
    let mut next = state.clone();
    let mut hosts = rows.iter().map(|row| row.host.clone()).collect::<Vec<_>>();
    for (index,row) in rows.iter().enumerate() { reports[row.document] = hosts[index].release_coupled(&[]); }
    if selected.iter().any(|list| !list.is_empty()) {
        // Include only active rows: an inactive packed document has no random draw to consume.
        let listed = rows.iter().map(|row| row.document).collect::<Vec<_>>();
        let call = pre.call.documents_subset(&listed);
        let condition = listed.iter().map(|&document| reduced[document].clone()).collect::<Vec<_>>();
        let pass = call.condition_pass(&condition);
        let uniforms = ChainUniforms { documents: listed.iter().map(|&document| uniforms.documents[document].clone()).collect() };
        let sample = call.sample(&pass, &uniforms);
        let owners = call.documents().iter().map(|doc| doc.slots.iter().map(|&slot|doc.row*queries+slot).collect::<Vec<_>>()).collect::<Vec<_>>();
        let drawn = sample.documents.iter().zip(&owners).map(|(draw, owners)| record_values(draw,owners,reference,pre.no_relation)).collect::<Result<Vec<_>,_>>()?;
        let per_document = listed.iter().enumerate().map(|(index,&document)| {
            let old = selected[document].iter().map(|release| UnitEvent { slot: release.slot, unit: release.kind(),
                fields: std::array::from_fn(|field| if field != RELATION && release.old[RELATION] == Some(FieldValue::Empty) { FieldEvidence::Hidden } else { release.old[field].map_or(FieldEvidence::Hidden, |value|
                    value_evidence(field,value,owners[index][release.slot],reference,pre)) }) }).collect::<Vec<_>>();
            let proposed = selected[document].iter().map(|release| UnitEvent { slot: release.slot, unit: release.kind(),
                fields: std::array::from_fn(|field| if release.old[field].is_some()
                    && (field == RELATION || release.old[RELATION] != Some(FieldValue::Empty)
                        && drawn[index][release.slot][RELATION] != pre.no_relation) {
                    value_evidence(field,drawn_value(&drawn[index],pre.no_relation,FieldRef {slot:release.slot,field}),owners[index][release.slot],reference,pre)
                } else {FieldEvidence::Hidden}) }).collect::<Vec<_>>();
            vec![old,proposed]
        }).collect::<Vec<_>>();
        let alternatives = (0..2).map(|alternative| per_document.iter().map(|document|document[alternative].clone()).collect::<Vec<_>>()).collect::<Vec<_>>();
        let scores = pass.joint_log_probabilities(&alternatives);
        let normalizers = pass.log_evidence().into_data().try_to_vec_as::<f64>()
            .map_err(|error|format!("cannot read revision normalizers: {error}"))?;
        for (index, row) in rows.iter().enumerate() {
            let document = row.document;
            let pair = [scores[0][index],scores[1][index]];
            if pair.iter().any(|log|log.is_nan() || *log == f64::INFINITY)
                || !normalizers[index].is_finite() { return Err("invalid joint revision scores".into()); }
            let same_event = alternatives[0][index].iter().zip(&alternatives[1][index])
                .all(|(old,new)|old.slot == new.slot && old.fields == new.fields);
            let old_zero = pair[0] == f64::NEG_INFINITY;
            let scale = pair.iter().filter(|log|log.is_finite()).map(|log|(normalizers[index]+log).abs())
                .fold(normalizers[index].abs(),f64::max);
            // FP32 partition sums set the resolution; this does not select a model threshold.
            let resolution = f64::from(f32::EPSILON) * (1.0 + scale)
                * (1.0 + call.documents()[index].slots.len() as f64 * CHAIN_FIELDS as f64);
            let gain = pair[1]-pair[0];
            let accepted = !selected[document].is_empty() && !same_event && pair[1].is_finite()
                && (old_zero || gain > resolution);
            if accepted {
                reports[document] = hosts[index].release_coupled(&selected[document]);
                for release in &selected[document] {
                    for (field, old) in release.old.iter().enumerate() {
                        if old.is_some() { next.remask(owners[index][release.slot],field)?; }
                    }
                }
                for release in &selected[document] {
                    let mut same = true;
                    for (field, old) in release.old.iter().enumerate() {
                        if let Some(old) = old {
                            let at = FieldRef {slot:release.slot,field};
                            let value = drawn_value(&drawn[index],pre.no_relation,at);
                            let meaningful = field == RELATION || release.old[RELATION] != Some(FieldValue::Empty);
                            if meaningful { same &= value == *old; }
                            let owner = owners[index][release.slot];
                            if meaningful && (field == RELATION || drawn[index][release.slot][RELATION] != pre.no_relation) {
                                reports[document].returned_same += usize::from(value == *old);
                                reports[document].returned_changed += usize::from(value != *old);
                                hosts[index].reveal(at,value)?;
                                next.reveal(owner,field,state_value(value,field,owner,pre.no_relation,reference))?;
                            }
                        }
                    }
                    reports[document].drawn_same_units += usize::from(same);
                    reports[document].drawn_changed_units += usize::from(!same);
                    reports[document].committed_same_units += usize::from(same);
                    reports[document].committed_changed_units += usize::from(!same);
                }
            }
            reports[document].kept_fields = hosts[index].release_coupled(&[]).kept_fields;
            if dre_core::profile::component_profile_enabled() {
                eprintln!("{}",serde_json::json!({"kind":"revision","row":documents[document].row,
                    "revision_eligible":candidates[document].len(),"revision_selected":selected[document].len(),
                    "revision_accepted":accepted,"revision_log_gain":if accepted && !old_zero {gain} else {0.0},
                    "revision_zero_mass_recovered":accepted && old_zero,"revision_comparison_resolution":resolution,
                    "revision_old_log_p":pair[0].is_finite().then_some(pair[0]),
                    "revision_proposed_log_p":pair[1].is_finite().then_some(pair[1]),"invalid":false}));
            }
        }
    }
    if dre_core::profile::component_profile_enabled() && selected.iter().all(Vec::is_empty) {
        for row in rows.iter() {
            eprintln!("{}",serde_json::json!({"kind":"revision","row":documents[row.document].row,
                "revision_eligible":candidates[row.document].len(),"revision_selected":0,
                "revision_accepted":false,"revision_log_gain":0.0,"invalid":false}));
        }
    }
    let ordinary = if soft_rows.is_empty() {None} else if let Some(mask) = ordinary_mask {Some(mask.clone())}
        else {Some(pre.soft_mask(&pre.own_canonical_marginals(state,reference)?,reference))};
    if let Some(mask) = ordinary { next.set_soft_mask_rows(mask,soft_rows); }
    for (row, host) in rows.iter_mut().zip(hosts) { *row.host = host; }
    *state = next;
    Ok(Opening {reports})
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
    pass: &ConditionPass,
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
        .map_err(|error| format!("cannot read draw log evidence: {error}"))?;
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
                    "draw condition has invalid log evidence {total}"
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
                        "draw has invalid canonical mass at slot {}: log={log} total={total} rounding={rounding}",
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
}

pub(crate) struct ContentLaw {
    pub law: ConditionPass,
    pub owners: Vec<Vec<usize>>,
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
        let sample = self.call.sample(&self.law, uniforms);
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
    documents: &[usize],
) -> Result<ContentLaw, String> {
    if !documents.windows(2).all(|pair| pair[0] < pair[1])
        || documents.iter().any(|&document| document >= step.call.documents().len())
    {
        return Err("coupled content documents do not match the circuit layout".into());
    }
    let call = step.call.documents_subset(documents);
    let queries = step.hidden.dims()[1];
    let owners = call.documents().iter().map(|document| {
        document.slots.iter().map(|&slot| document.row * queries + slot).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let evidence = state.to_chain_evidence(call.documents());
    let law = call.condition_pass(&evidence);
    Ok(ContentLaw { law, owners, call, evidence })
}

pub(crate) fn refine(
    step: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [RowCall<'_>],
    threshold: f64,
    readout_rows: &BTreeSet<usize>,
) -> Result<Draws, String> {
    if rows.is_empty() {
        return Ok(Draws { outcomes: Vec::new() });
    }
    let listed = rows.iter().map(|row| row.document).collect::<Vec<_>>();
    let content = content_law(step, state, &listed)?;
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
            |field| drawn_value(values, step.no_relation, field))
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
        let report = marks.plan_commit(&dependence, threshold, |field| {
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
    Ok(Draws { outcomes })
}

/// Terminal circuit marginals for profiling.
fn terminal_slot_dump(step:&TripletStep,content:&ContentLaw,values:&[Vec<[usize;CHAIN_FIELDS]>],
    rows:&[RowCall<'_>],reference:&FieldReference,readout_rows:&BTreeSet<usize>)->Result<(),String>{
    let marginals=content.law.canonical_marginals(reference)?;
    let read=|log:Tensor<3>|->Result<(Vec<f32>,usize),String>{
        let width=log.dims()[2];
        Ok((log.exp().into_data().convert::<f32>().to_vec::<f32>().map_err(|error|format!("{error:?}"))?,width))
    };
    let (relation,labels)=read(marginals.log_relation)?;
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
            let unit_above=law.iter().enumerate().filter(|&(label,&p)|label!=step.no_relation&&p>0.01).map(|(label,&p)|serde_json::json!([label,p])).collect::<Vec<_>>();
            let unit_below=law.iter().enumerate().filter(|&(label,&p)|label!=step.no_relation&&p<=0.01).map(|(_,&p)|f64::from(p)).sum::<f64>();
            let ends=endpoints.iter().map(|(values,width)|{
                let (index,p)=argmax(&values[owner*width..(owner+1)*width]).unwrap_or((usize::MAX,0.0));
                serde_json::json!([byte(index),p])
            }).collect::<Vec<_>>();
            let hidden=(0..CHAIN_FIELDS).map(|field|matches!(content.evidence[d].fields[slot][field],FieldEvidence::Hidden)).collect::<Vec<_>>();
            let draw=values[slot];
            eprintln!("{}",serde_json::json!({"kind":"terminal_slot","row":document.row,"trajectory":row.trajectory,"slot":slot,
                "p_no_relation":law.get(step.no_relation),"relation":best.map(|b|b.0),"p_relation":best.map(|b|b.1),
                "temperature":step.call.temperature(),
                "unit":{"p_no_relation":law.get(step.no_relation),"relation":best.map(|b|b.0),"p_relation":best.map(|b|b.1),
                    "relations_above_1pct":unit_above.len(),"above_1pct":unit_above,"mass_below_1pct":unit_below},
                "endpoints":ends,"hidden":hidden,
                "draw":{"relation":draw[RELATION],"subject":[byte(draw[1]),byte(draw[2])],"object":[byte(draw[3]),byte(draw[4])]}}));
        }
    }
    Ok(())
}
