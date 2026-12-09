//! Circuit-scored revision followed by ordinary fresh-field draws, whose offered fields the keep
//! network keeps or defers.
use super::*;
use crate::reverse::{CoupledMark, CoupledMarks, CoupledRelease};
use dre_relations::chain_circuit::{ChainCall, ChainSample, ConditionPass, HeldScope};
use dre_relations::coupled_revision::{CoupledAction, UnitEvent, UnitKind};
use dre_relations::triplet_head::{KEEP_WIDTH, KeepDecision, KeepNetwork, KeepSlotInput, SoftMask, keep_inputs, offered_field_mask, offered_log_probability};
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
    let mut selected = vec![None; documents.len()];
    let mut uniforms = ChainUniforms { documents: vec![Vec::new(); documents.len()] };
    for row in rows.iter() {
        let mut rng = StdRng::seed_from_u64(row.revision_key);
        let mut best_by_slot = BTreeMap::<usize, (f64, CoupledRelease)>::new();
        if logs[row.document].len() != candidates[row.document].len() { return Err("missing held-scope score".into()); }
        for (release, &log) in candidates[row.document].iter().zip(&logs[row.document]) {
            if log.is_nan() || log == f64::INFINITY { return Err("invalid held-scope conditional probability".into()); }
            let meaningful = if release.old[RELATION] == Some(FieldValue::Empty) { 1 }
                else { release.old.iter().filter(|value| value.is_some()).count() };
            let surprise = -log.min(0.0) / meaningful as f64;
            let entry = best_by_slot.entry(release.slot).or_insert((surprise, *release));
            if surprise > entry.0 { *entry = (surprise, *release); }
        }
        selected[row.document] = best_by_slot.into_values()
            .reduce(|first, next| if next.0.total_cmp(&first.0).is_gt() { next } else { first })
            .map(|(_, release)| release);
        // Keep the circuit uniforms at the same offsets as the validated rank-one replay.
        let _ = rng.random::<f64>();
        uniforms.documents[row.document] = (0..ChainUniforms::per_document(row.host.slots)).map(|_| rng.random()).collect();
    }
    let mut reduced = evidence.clone();
    for (document, release) in selected.iter().enumerate() {
        if let Some(release) = release {
            for (field, old) in release.old.iter().enumerate() {
                if old.is_some() { reduced[document].fields[release.slot][field] = FieldEvidence::Hidden; }
            }
        }
    }
    let mut reports = vec![CallReport::default(); documents.len()];
    let mut next = state.clone();
    let mut hosts = rows.iter().map(|row| row.host.clone()).collect::<Vec<_>>();
    for (index,row) in rows.iter().enumerate() { reports[row.document] = hosts[index].release_coupled(&[]); }
    if selected.iter().any(Option::is_some) {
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
            let accepted = selected[document].is_some() && !same_event && pair[1].is_finite()
                && (old_zero || gain > resolution);
            if accepted {
                reports[document] = hosts[index].release_coupled(selected[document].as_slice());
                if let Some(release) = selected[document] {
                    for (field, old) in release.old.iter().enumerate() {
                        if old.is_some() { next.remask(owners[index][release.slot],field)?; }
                    }
                }
                if let Some(release) = selected[document] {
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
                    "revision_eligible":candidates[document].len(),"revision_selected":usize::from(selected[document].is_some()),
                    "revision_accepted":accepted,"revision_log_gain":if accepted && !old_zero {gain} else {0.0},
                    "revision_zero_mass_recovered":accepted && old_zero,"revision_comparison_resolution":resolution,
                    "revision_old_log_p":pair[0].is_finite().then_some(pair[0]),
                    "revision_proposed_log_p":pair[1].is_finite().then_some(pair[1]),"invalid":false}));
            }
        }
    }
    if dre_core::profile::component_profile_enabled() && selected.iter().all(Option::is_none) {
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

/// One slot's reading by the keep network on an ordinary call.
pub(crate) struct KeepSlot {
    /// The call row (index into the call's rows), the slot there and its row in the state.
    pub row: usize,
    pub slot: usize,
    pub owner: usize,
    /// Per field: the keep logit of an offered field.
    #[cfg(test)]
    pub logits: [Option<f32>; CHAIN_FIELDS],
    /// Per offered field: the log probability of its drawn value alone as the network reads it
    /// (`offered_log_probability`); the keep label's tie rule compares them (H169).
    pub alone: [Option<f32>; CHAIN_FIELDS],
    pub decision: KeepDecision,
    /// H172: the held unsupplied fields before the call on an ordinary call (the fields it may
    /// reopen) and those it reopened.
    pub reopenable: usize,
    pub reopened: usize,
}

/// The keep network's reading of one call: one input row per slot with a scored proposal.
pub(crate) struct KeepCall {
    /// `[N, keep_input_width(hidden)]` off the graph, in the order of `slots`.
    pub inputs: Tensor<2>,
    pub slots: Vec<KeepSlot>,
}

pub(crate) struct Draws {
    pub outcomes: Vec<RefinedDraw>,
    pub keep: Option<KeepCall>,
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

/// One reverse call of the listed rows: the joint draw, the keep network's decision on every
/// offered field, and the commits. `keep` reads each offered slot's inputs and its state in its
/// row's trajectory (`TrajectoryState::keep`), which the call then updates; `relations` is the
/// runtime relation-vector tensor. Training reads the inputs and decisions from the returned `KeepCall`.
pub(crate) fn refine(
    step: &TripletStep,
    state: &mut MaskedState,
    reference: &FieldReference,
    rows: &mut [RowCall<'_>],
    keep: &KeepNetwork,
    relations: &Tensor<2>,
    readout_rows: &BTreeSet<usize>,
) -> Result<Draws, String> {
    if rows.is_empty() {
        return Ok(Draws { outcomes: Vec::new(), keep: None });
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
    if dre_core::profile::component_profile_enabled() && rows.iter().any(|row| row.births.last && readout_rows.contains(&row.document)) {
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
    if alone.iter().flatten().any(|log| log.is_nan()) {
        return Err("invalid proposal log probabilities".into());
    }
    let recorded = rows.iter().zip(documents)
        .filter(|(row, _)| row.host.slots > 0 && !row.births.last)
        .map(|(_, document)| document.row).collect::<Vec<_>>();
    let marginals = (!recorded.is_empty()).then(|| law.canonical_marginals(reference)).transpose()?;
    // The offered fields of each slot with a scored mark and the log probability of each drawn value alone.
    let offered = marks.iter().zip(&alone).map(|(marks, alone)| {
        let mut offered = BTreeMap::<usize, [Option<f64>; CHAIN_FIELDS]>::new();
        for (mark, &log) in marks.score_marks().iter().zip(alone) {
            for (field, member) in mark.members.iter().enumerate() {
                if *member { offered.entry(mark.slot).or_insert([None; CHAIN_FIELDS])[field] = Some(log); }
            }
        }
        offered
    }).collect::<Vec<_>>();
    // H170: the circuit's log probability of each slot's offered drawn values together given the
    // held ones, one event per slot with two or more offered fields on the draw's condition pass.
    let together = offered.iter().enumerate().map(|(index, offered)| offered.iter().map(|(&slot, logs)| {
        (slot, std::array::from_fn(|field| if logs[field].is_some() {
            value_evidence(field, drawn_value(&drawn[index], step.no_relation, FieldRef { slot, field }), owners[index][slot], reference, step)
        } else { FieldEvidence::Hidden }))
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    let joint = {
        let _phase = dre_core::profile::component("extract_call_joint", || step.hidden.device());
        law.together_log_probabilities(&together)
    };
    if joint.iter().flatten().flatten().any(|log| log.is_nan()) {
        return Err("invalid joint log probabilities".into());
    }
    // One keep input row per slot with a scored mark and, on an ordinary call, per slot holding an
    // unsupplied field (H172), in row then slot order. The other slots a row's slot is compared
    // with, and its duplicates, are those of its own trajectory.
    let mut slot_inputs = Vec::new();
    let mut keep_slots = Vec::new();
    let mut offered_masks = Vec::new();
    for (index, ((row, offered), joint)) in rows.iter().zip(offered).zip(joint).enumerate() {
        let facts = row.host.held_facts();
        let mut read = offered.into_iter().zip(joint).map(|((slot, offered), joint)| (slot, (offered, joint))).collect::<BTreeMap<_, _>>();
        if !row.births.last {
            for slot in 0..row.host.slots {
                let (held, supplied) = (row.host.held(slot), row.host.supplied(slot));
                if (0..CHAIN_FIELDS).any(|field| held[field] && !supplied[field]) {
                    read.entry(slot).or_insert(([None; CHAIN_FIELDS], None));
                }
            }
        }
        for (slot, (offered, joint)) in read {
            let owner = owners[index][slot];
            let drawn = drawn[index][slot];
            let (held, supplied) = (row.host.held(slot), row.host.supplied(slot));
            slot_inputs.push(KeepSlotInput { owner, drawn, next_level: row.births.next_level, held, offered,
                previous: row.host.keep.decisions(slot), duplicates: facts.get(&drawn).copied().unwrap_or(0), joint });
            offered_masks.push(offered_field_mask(&offered));
            keep_slots.push(KeepSlot { row: index, slot, owner,
                #[cfg(test)]
                logits: [None; CHAIN_FIELDS],
                alone: offered.map(|log| log.map(offered_log_probability)), decision: KeepDecision::default(),
                reopenable: (0..CHAIN_FIELDS).filter(|&field| !row.births.last && held[field] && !supplied[field])
                    .fold(0, |mask, field| mask | 1 << field),
                reopened: 0 });
        }
    }
    let mut kept = rows.iter().map(|row| vec![0; row.host.slots]).collect::<Vec<_>>();
    let mut reopen = vec![Vec::new(); rows.len()];
    let keep_call = if slot_inputs.is_empty() { None } else {
        let _phase = dre_core::profile::component("extract_call_keep", || step.hidden.device());
        let marginals = marginals.as_ref().ok_or("a keep call has no field marginals")?;
        let inputs = keep_inputs(step, reference, relations, marginals, &slot_inputs)?;
        // The slots' states before this call, read by every slot's decision whichever order the rows come in.
        let previous = keep.previous_states(&keep_slots.iter().map(|slot| rows[slot.row].host.keep.state(slot.slot)).collect::<Vec<_>>());
        let groups = keep_slots.iter().map(|slot| slot.row).collect::<Vec<_>>();
        let read = keep.step(inputs.clone(), previous, &groups);
        let mut keep_read = keep.read_call(&read, &offered_masks)?;
        let decisions = std::mem::take(&mut keep_read.decisions);
        for (index, ((slot, &offered), decision)) in keep_slots.iter_mut().zip(&offered_masks).zip(decisions).enumerate() {
            #[cfg(test)]
            {
                slot.logits = std::array::from_fn(|field| slot.alone[field].map(|_| keep_read.logits(index)[field]));
            }
            // A held unsupplied field with a positive reopen logit is hidden again at the end of
            // the call (H172); a field kept on this call was hidden before it, so it is not reopened.
            slot.reopened = (0..CHAIN_FIELDS).filter(|&field| slot.reopenable >> field & 1 != 0 && keep_read.reopen(index)[field] > 0.0)
                .fold(0, |mask, field| mask | 1 << field);
            let reopened = slot.reopened;
            let previous_decisions = std::array::from_fn(|field| {
                let bit = 1 << field;
                if reopened & bit != 0 || (offered & bit != 0 && decision.kept & bit == 0) { -1.0 }
                else if offered & bit != 0 { 1.0 } else { 0.0 }
            });
            rows[slot.row].host.keep.set(slot.slot, keep_read.state(index).into(), previous_decisions);
            kept[slot.row][slot.slot] = decision.kept;
            reopen[slot.row].extend((0..CHAIN_FIELDS).filter(|&field| reopened >> field & 1 != 0)
                .map(|field| FieldRef { slot: slot.slot, field }));
            slot.decision = decision;
        }
        Some(KeepCall { inputs, slots: keep_slots })
    };

    let mut outcomes = Vec::with_capacity(rows.len());
    let mut hosts = Vec::with_capacity(rows.len());
    let mut next = state.clone();
    for (((((((row, values), marks), confidence), kept), scores), owners), reopen) in rows.iter().zip(drawn)
        .zip(marks).zip(alone).zip(kept).zip(scores).zip(owners).zip(reopen)
    {
        let mut report = marks.plan_commit(&confidence, &kept, |field| {
            drawn_value(&values, step.no_relation, field)
        })?;
        let mut host = row.host.clone();
        for &(field, value) in &report.committed {
            let owner = owners[field.slot];
            host.reveal(field, value)?;
            next.reveal(owner, field.field, state_value(value, field.field, owner, step.no_relation, reference))?;
        }
        // After the call's keeps, the reopened fields return to hidden (H172).
        for field in reopen {
            host.reopen(field)?;
            next.remask(owners[field.slot], field.field)?;
            report.reopened.push(field);
        }
        hosts.push(host);
        outcomes.push((report, values, scores));
    }
    if let Some(marginals) = &marginals {
        next.record_call(step, marginals, &recorded);
    }
    for (row, host) in rows.iter_mut().zip(hosts) {
        *row.host = host;
    }
    *state = next;
    Ok(Draws { outcomes, keep: keep_call })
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
    for (d,(row,values)) in rows.iter().zip(values).enumerate().filter(|(_, (row,_))|row.births.last && readout_rows.contains(&row.document)) {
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
                "unit":{"p_no_relation":law.get(step.no_relation),"relation":best.map(|b|b.0),"p_relation":best.map(|b|b.1),
                    "relations_above_1pct":unit_above.len(),"above_1pct":unit_above,"mass_below_1pct":unit_below},
                "endpoints":ends,"hidden":hidden,
                "draw":{"relation":draw[RELATION],"subject":[byte(draw[1]),byte(draw[2])],"object":[byte(draw[3]),byte(draw[4])]}}));
        }
    }
    Ok(())
}
