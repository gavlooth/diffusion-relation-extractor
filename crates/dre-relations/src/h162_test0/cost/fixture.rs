use std::collections::BTreeSet;

use burn::prelude::*;
use dre_core::{BatchLayout, DocumentLayout};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};

use crate::chain_circuit::{
    CHAIN_FIELDS, ChainDocument, ChainEvidence, ChainSample, FieldEvidence, HeldFieldLaws,
    RELATION, TupleSet,
};
use crate::field_state::{FieldAssignment, FieldConstraint, FieldReference, MaskedState};
use crate::plan::{SlotPlan, SlotTensors, float};
use crate::pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument};
use crate::relation_domains::RelationDomains;
use crate::triplet_head::{
    TripletDenoiser, TripletDenoiserConfig, TripletSourceCache, TripletStep,
};

use crate::coupled_revision::{UnitEvent as Event, Grouped, RepeatPenalty as Repeat, Strength, UnitKind as Unit};
use super::Case;

const HIDDEN: usize = 512;

pub(super) struct Fixture {
    pub head: TripletDenoiser,
    pub baseline_head: TripletDenoiser,
    pub plan: SlotPlan,
    pub reference: FieldReference,
    slots: SlotTensors,
    cache: TripletSourceCache,
    context: SourcePointerContext,
    domains: RelationDomains,
    relations: Tensor<2>,
    owners: Vec<Vec<usize>>,
    label_count: usize,
}

type Preopening = (
    MaskedState,
    TripletStep,
    Vec<ChainEvidence>,
    Vec<ChainEvidence>,
    Vec<Vec<Repeat>>,
    Vec<Vec<[bool; CHAIN_FIELDS]>>,
);

fn aliases_for_pair(
    reference: &FieldReference,
    owner: usize,
    start: usize,
    end: usize,
) -> Vec<[PointerEndpoint; 2]> {
    reference
        .aliases(owner, start)
        .iter()
        .copied()
        .flat_map(|first| {
            reference
                .aliases(owner, end)
                .iter()
                .copied()
                .map(move |end| [first, end])
        })
        .collect()
}

fn point_pair_index(mut code: usize, width: usize) -> [usize; 2] {
    let mut distance = 1;
    while code >= width - distance {
        code -= width - distance;
        distance += 1;
    }
    [code, code + distance]
}

fn synthetic_exclusions(
    first: usize,
    count: usize,
    owner: usize,
    reference: &FieldReference,
    labels: usize,
) -> Result<Vec<TupleSet>, String> {
    let width = reference.boundaries(owner).len();
    let pairs = width
        .checked_mul(width.saturating_sub(1))
        .ok_or("boundary pair indexing overflow")?
        / 2;
    if pairs == 0 && count > 0 {
        return Err("positive exclusions need a nonempty source span".into());
    }
    let positive_labels = labels - 2; // The held positive label is left legal.
    let mut result = Vec::with_capacity(count);
    let end = first
        .checked_add(count)
        .ok_or("exclusion indexing overflow")?;
    for next in first..end {
        let subject_code = next % pairs;
        let object_code = (next / pairs) % pairs;
        let relation = next / pairs / pairs;
        if relation >= positive_labels {
            return Err("exclusion count exceeds unique synthetic tuples".into());
        }
        let subject = point_pair_index(subject_code, width);
        let object = point_pair_index(object_code, width);
        result.push(TupleSet {
            relations: vec![relation],
            subjects: aliases_for_pair(reference, owner, subject[0], subject[1]),
            objects: aliases_for_pair(reference, owner, object[0], object[1]),
        });
    }
    Ok(result)
}

impl Fixture {
    pub(super) fn new(case: &Case, device: &Device) -> Result<Self, String> {
        let labels = case.labels.ok_or("missing relation axis")?;
        let byte_classes = case.byte_classes.ok_or("missing physical byte axis")?;
        if labels < 3 || byte_classes < 2 || case.rows == 0 || case.tokens == 0 || case.queries == 0
        {
            return Err(
                "fixture needs positive physical axes, two relation labels, and EMPTY".into(),
            );
        }
        if case.documents.is_empty()
            || case.documents.iter().all(|document| document.slots == 0)
            || case
                .documents
                .windows(2)
                .any(|p| (p[0].row, p[0].first_token) >= (p[1].row, p[1].first_token))
        {
            return Err(
                "documents must follow physical row and token order with at least one active slot"
                    .into(),
            );
        }
        let mut lengths = vec![Vec::new(); case.rows];
        let mut counts = vec![Vec::new(); case.rows];
        let mut row_end = vec![0usize; case.rows];
        let mut row_slots = vec![0usize; case.rows];
        let mut document_ids = Vec::with_capacity(case.documents.len());
        let mut owners = Vec::with_capacity(case.documents.len());
        let mut covers = Vec::with_capacity(case.documents.len());
        let mut texts = Vec::with_capacity(case.documents.len());
        for doc in &case.documents {
            if doc.row >= case.rows || doc.tokens == 0 || doc.first_token != row_end[doc.row] {
                return Err("packed document differs from the declared rectangle".into());
            }
            row_end[doc.row] = doc
                .first_token
                .checked_add(doc.tokens)
                .ok_or("source shape overflows")?;
            if row_end[doc.row] > case.tokens {
                return Err("packed document exceeds source rectangle".into());
            }
            let slot_start = row_slots[doc.row];
            row_slots[doc.row] = slot_start
                .checked_add(doc.slots)
                .ok_or("slot shape overflows")?;
            if row_slots[doc.row] > case.queries {
                return Err("packed document exceeds slot rectangle".into());
            }
            if doc.exclusion_count.is_none()
                || doc
                    .slot_exclusion_counts
                    .as_ref()
                    .is_some_and(|counts| counts.len() != doc.slots)
                || doc
                    .repeat_excluded_slots
                    .is_some_and(|count| count > doc.slots)
            {
                return Err("missing or inconsistent synthetic exclusion counts".into());
            }
            let fanout = doc.alias_fanout.ok_or("missing alias fanout")?;
            if fanout == 0 || fanout > doc.tokens {
                return Err("alias fanout is outside the document".into());
            }
            let offsets = (0..doc.tokens)
                .map(|token| {
                    let first = (token / fanout) * byte_classes;
                    (first, first + byte_classes - 1)
                })
                .collect::<Vec<_>>();
            texts.push("a".repeat(offsets.last().unwrap().1));
            covers.push(offsets);
            document_ids.push(lengths[doc.row].len());
            lengths[doc.row].push(doc.tokens);
            counts[doc.row].push(doc.slots);
            owners.push(
                (slot_start..row_slots[doc.row])
                    .map(|slot| doc.row * case.queries + slot)
                    .collect(),
            );
        }
        let layout = BatchLayout::new(DocumentLayout::packed(lengths, case.tokens), device);
        let plan = SlotPlan::queries(&layout.host, &counts)
            .map_err(|error| error.to_string())?
            .with_slot_padding(case.queries);
        let slots = plan.tensors(device);
        let pooled_source = case.pools_four_trajectories();
        let source_rows = if pooled_source { 1 } else { case.rows };
        let random = || {
            Tensor::<3>::random(
                [source_rows, case.tokens, HIDDEN],
                burn::tensor::Distribution::Normal(0.0, 0.02),
                device,
            )
            .expand([case.rows, case.tokens, HIDDEN])
        };
        let early = random();
        let final_bank = random();
        let relay_width = case.relay_width.unwrap_or(HIDDEN);
        let baseline_head = TripletDenoiserConfig::new()
            .init_with_relay_width(relay_width, &device.clone().autodiff());
        let head = baseline_head.valid();
        let relays = case.relay_slots.filter(|&count| count != 0).map(|count| {
            Tensor::<4>::random(
                [
                    if pooled_source {
                        1
                    } else {
                        case.documents.len()
                    },
                    count,
                    4,
                    relay_width,
                ],
                burn::tensor::Distribution::Normal(0.0, 0.02),
                device,
            )
            .expand([case.documents.len(), count, 4, relay_width])
        });
        let documents = case
            .documents
            .iter()
            .enumerate()
            .map(|(index, doc)| SourcePointerDocument {
                row: doc.row,
                document: document_ids[index],
                first_token: doc.first_token,
                text: &texts[index],
                token_offsets: &covers[index],
            })
            .collect::<Vec<_>>();
        let context = SourcePointerContext::new_padded(
            &plan,
            final_bank.clone(),
            &documents,
            head.pointer_head.none.val(),
            byte_classes,
        )?;
        let cache = head.prepare(early, final_bank, relays, &layout);
        let domains = RelationDomains::all(&plan, labels, labels - 1, device);
        let reference = FieldReference::new(&plan, &context)?;
        let relations = Tensor::<2>::random(
            [labels, HIDDEN],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        );
        Ok(Self {
            head,
            baseline_head,
            plan,
            reference,
            slots,
            cache,
            context,
            domains,
            relations,
            owners,
            label_count: labels,
        })
    }

    pub(super) fn physical_axes(&self) -> (Value, Value) {
        let axis = self.owners.iter().map(|owners|owners.first().map_or_else(
            ||json!(null), |&owner| {
                let boundaries=self.reference.boundaries(owner).len();
                let fanout=(0..boundaries).map(|index|self.reference.aliases(owner,index).len()).max();
                json!({"real_slots":owners.len(), "canonical_boundaries":boundaries,"actual_alias_fanout":fanout})
            })).collect::<Vec<_>>();
        (
            json!({"labels": self.label_count, "empty": self.label_count-1}),
            json!({
                "rows": self.plan.batch(),
                "tokens": self.plan.tokens(),
                "slots": self.plan.slots_per_row(),
                "byte_classes": self.context.byte_classes,
                "documents": axis,
            }),
        )
    }

    pub(super) fn step(&self, state: &MaskedState) -> Result<TripletStep, String> {
        self.head.step(
            &self.plan,
            &self.slots,
            &self.cache,
            &self.context,
            &self.relations,
            &self.domains,
            state,
            &self.reference,
            1.0,
        )
    }

    pub(super) fn preopening(&self, case: &Case) -> Result<Preopening, String> {
        let no_relation = self.label_count - 1;
        let mut state = MaskedState::hidden(
            &self.plan,
            &self.domains,
            &self.reference,
            self.label_count,
            no_relation,
        )?;
        // Read a preceding hidden call so the current predicted reveals have genuine saved rows.
        let prior = self.step(&state)?;
        let hidden = state.to_chain_evidence(prior.call.documents());
        let prior_marginals = prior
            .call
            .condition_pass(&hidden)
            .canonical_marginals(&self.reference)?;
        state.record_call(
            &prior,
            &prior_marginals,
            &[],
            &(0..case.rows).collect::<Vec<_>>(),
        );
        drop(prior_marginals);
        drop(prior);

        let mut supplied = vec![None; state.owners()];
        for owners in &self.owners {
            for (slot, &owner) in owners.iter().enumerate() {
                if slot % 4 == 3 {
                    continue;
                }
                let empty = slot % 11 == 10;
                state.reveal(
                    owner,
                    RELATION,
                    if empty { no_relation } else { no_relation - 1 },
                )?;
                if empty {
                    continue;
                }
                let last = self.reference.boundaries(owner).len() - 1;
                // Vary both ends while keeping nonempty spans in the synthetic source.
                let start = slot % last.max(1);
                let object_start = (last.saturating_sub(1)).saturating_sub(start);
                let indices = [
                    start,
                    (start + 1).min(last),
                    object_start,
                    (object_start + 1).min(last),
                ];
                for (field, &index) in indices.iter().enumerate() {
                    if !(field == 3 && slot % 5 == 4) && !(field == 0 && slot % 7 == 6) {
                        state.reveal(owner, field + 1, index)?;
                    }
                }
                if slot % 7 == 6 {
                    supplied[owner] = Some(FieldConstraint {
                        known: [false, true, false, false, false],
                        values: FieldAssignment {
                            relation: no_relation - 1,
                            endpoints: indices.map(|index| self.reference.aliases(owner, index)[0]),
                        },
                    });
                }
            }
        }
        let state = state.with_supplied(&supplied, &self.reference, &self.domains)?;
        let step = self.step(&state)?;
        let documents = step.call.documents();
        let mut pinned = state.to_chain_evidence(documents);
        // The layout can retain documents with zero slots. Their exclusions never reach a
        // physical slot, but the manifest remains explicit about the shape.
        if pinned.len() != case.documents.len() {
            return Err("circuit document layout differs from manifest".into());
        }
        for (index, (doc, condition)) in case.documents.iter().zip(&mut pinned).enumerate() {
            if let Some(&first) = self.owners[index].first() {
                condition.absent = synthetic_exclusions(
                    0,
                    doc.exclusion_count.unwrap(),
                    first,
                    &self.reference,
                    self.label_count,
                )?;
                let repeats = doc.repeat_excluded_slots.unwrap_or(0);
                if doc.slot_exclusion_counts.is_some() || repeats > 0 {
                    condition.slot_absent = self.owners[index]
                        .iter()
                        .enumerate()
                        .map(|(slot, &owner)| {
                            let provided = doc
                                .slot_exclusion_counts
                                .as_ref()
                                .map_or(0, |counts| counts[slot]);
                            synthetic_exclusions(
                                doc.exclusion_count.unwrap(),
                                provided + usize::from(slot < repeats),
                                owner,
                                &self.reference,
                                self.label_count,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                }
            } else if doc.exclusion_count != Some(0) {
                return Err("nonzero exclusions on a zero-slot document".into());
            }
        }

        let mut actions = Vec::with_capacity(pinned.len());
        let mut requested = Vec::with_capacity(pinned.len());
        for (condition, owners) in pinned.iter().zip(&self.owners) {
            let mut rows = Vec::new();
            let mut flags = vec![[false; CHAIN_FIELDS]; owners.len()];
            for (slot, &owner) in owners.iter().enumerate() {
                let empty = state.revealed_indices()[owner][RELATION] == Some(no_relation);
                if (case.sparse_actions && slot % 5 != 0) || slot % 4 == 3 {
                    continue;
                }
                let unit = if empty {
                    Unit::WholeFact
                } else {
                    match slot % 3 {
                        0 => Unit::SubjectPair,
                        1 => Unit::ObjectPair,
                        _ => Unit::WholeFact,
                    }
                };
                let mut fields = std::array::from_fn(|_| FieldEvidence::Hidden);
                for field in member_fields(unit) {
                    if state.supplied_indices()[owner][field].is_some() {
                        continue;
                    }
                    if empty && field != RELATION {
                        continue;
                    }
                    if state.revealed_indices()[owner][field].is_some() {
                        fields[field] = condition.fields[slot][field].clone();
                        flags[slot][field] = true;
                    }
                }
                if flags[slot].iter().any(|value| *value) {
                    rows.push(Repeat {
                        event: Event { slot, unit, fields },
                        strength: 1.0,
                    });
                }
            }
            actions.push(rows);
            requested.push(flags);
        }
        let reduced = self.released_evidence(&state, &pinned, &actions);
        Ok((state, step, pinned, reduced, actions, requested))
    }

    pub(super) fn select_held_laws(
        &self,
        held_laws: Vec<HeldFieldLaws>,
        requested: &[Vec<[bool; CHAIN_FIELDS]>],
    ) -> Result<Vec<HeldFieldLaws>, String> {
        let mut reopened: [BTreeSet<usize>; CHAIN_FIELDS] = Default::default();
        for (flags, owners) in requested.iter().zip(&self.owners) {
            for (slot_flags, &owner) in flags.iter().zip(owners) {
                for (field, &flag) in slot_flags.iter().enumerate() {
                    if flag {
                        reopened[field].insert(owner);
                    }
                }
            }
        }
        let mut laws = Vec::new();
        for mut law in held_laws {
            if reopened[law.field].is_empty() {
                continue;
            }
            let (indices, selected): (Vec<_>, Vec<_>) = law
                .owners
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, owner)| reopened[law.field].remove(&owner))
                .map(|(offset, owner)| (offset as i32, owner))
                .unzip();
            if indices.is_empty() {
                continue;
            }
            if indices.len() != law.owners.len() {
                let count = indices.len();
                let at = Tensor::<1, Int>::from_data(
                    TensorData::new(indices, [count]),
                    &law.log_mass.device(),
                );
                law.owners = selected;
                law.log_mass = law.log_mass.select(0, at.clone());
                law.log_aliases = law.log_aliases.map(|aliases| aliases.select(0, at));
            }
            laws.push(law);
        }
        if reopened.iter().any(|owners| !owners.is_empty()) {
            return Err("a reopened field is missing its held law".into());
        }
        Ok(laws)
    }

    pub(super) fn released_evidence(
        &self,
        state: &MaskedState,
        pinned: &[ChainEvidence],
        actions: &[Vec<Repeat>],
    ) -> Vec<ChainEvidence> {
        let mut reduced = pinned.to_vec();
        for ((rows, owners), condition) in actions.iter().zip(&self.owners).zip(&mut reduced) {
            for repeat in rows {
                let slot = repeat.event.slot;
                let owner = owners[slot];
                for field in member_fields(repeat.event.unit) {
                    if state.supplied_indices()[owner][field].is_none() {
                        condition.fields[slot][field] = FieldEvidence::Hidden;
                    }
                }
            }
        }
        reduced
    }

    pub(super) fn release(
        &self,
        state: &mut MaskedState,
        actions: &[Vec<Repeat>],
    ) -> Result<(), String> {
        for (rows, owners) in actions.iter().zip(&self.owners) {
            for repeat in rows {
                let owner = owners[repeat.event.slot];
                for field in member_fields(repeat.event.unit) {
                    if state.supplied_indices()[owner][field].is_none() {
                        state.remask(owner, field)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn member_fields(unit: Unit) -> std::ops::Range<usize> {
    match unit {
        Unit::Relation => 0..1,
        Unit::SubjectStart => 1..2,
        Unit::SubjectEnd => 2..3,
        Unit::ObjectStart => 3..4,
        Unit::ObjectEnd => 4..5,
        Unit::SubjectPair => 1..3,
        Unit::ObjectPair => 3..5,
        Unit::WholeFact => 0..5,
    }
}

pub(super) fn teacher_actions(actions: &[Vec<Repeat>]) -> Vec<Vec<Repeat>> {
    let mut random = StdRng::seed_from_u64(162);
    actions
        .iter()
        .enumerate()
        .map(|(document, options)| {
            if options.is_empty() {
                Vec::new()
            } else {
                // Rotate the units over eligible documents so the small stress rectangle
                // measures both endpoint roles as well as positive and EMPTY facts.
                let unit = [Unit::SubjectPair, Unit::ObjectPair, Unit::WholeFact, Unit::WholeFact][document % 4];
                let mut preferred = options
                    .iter()
                    .filter(|repeat| {
                        if repeat.event.unit != unit {
                            return false;
                        }
                        if unit != Unit::WholeFact {
                            return true;
                        }
                        let old_empty = match &repeat.event.fields[RELATION] {
                            FieldEvidence::Values(_) => repeat
                                .event
                                .fields
                                .iter()
                                .skip(1)
                                .all(|field| matches!(field, FieldEvidence::Hidden)),
                            _ => false,
                        };
                        old_empty == (document % 4 == 3)
                    })
                    .collect::<Vec<_>>();
                if preferred.is_empty() {
                    preferred.extend(options);
                }
                vec![preferred[random.random_range(0..preferred.len())].clone()]
            }
        })
        .collect()
}

pub(super) fn action_counts(actions: &[Vec<Repeat>]) -> Value {
    let mut counts = [0usize; 3];
    for action in actions.iter().flatten() {
        let group = match action.event.unit {
            Unit::SubjectPair => 0,
            Unit::ObjectPair => 1,
            _ => 2,
        };
        counts[group] += 1;
    }
    json!({"subject":counts[0],"object":counts[1],"fact":counts[2]})
}

#[derive(Clone, Copy)]
pub(super) enum DrawQueries<'a> {
    Reopened(&'a [Vec<Repeat>]),
    Refinement(&'a [Vec<Repeat>]),
    AllFacts,
}

pub(super) fn sample_events(
    sample: &ChainSample,
    documents: &[ChainDocument],
    reference: &FieldReference,
    queries: usize,
    no_relation: usize,
    request: DrawQueries<'_>,
) -> Result<Vec<Vec<Event>>, String> {
    let mut events = Vec::with_capacity(documents.len());
    for (d, (draw, document)) in sample.documents.iter().zip(documents).enumerate() {
        let mut rows = Vec::with_capacity(document.slots.len());
        let mut selected = match request {
            DrawQueries::Reopened(actions) | DrawQueries::Refinement(actions) => {
                Some(actions[d].iter().peekable())
            }
            DrawQueries::AllFacts => None,
        };
        for (slot, &physical) in document.slots.iter().enumerate() {
            let owner = document.row * queries + physical;
            let relation = draw.facts[slot][RELATION];
            let choice = selected.as_mut().and_then(|next| {
                if next.peek().is_some_and(|repeat| repeat.event.slot == slot) {
                    next.next()
                } else {
                    None
                }
            });
            if matches!(request, DrawQueries::Reopened(_)) && choice.is_none() {
                continue;
            }
            let singletons = [
                Unit::Relation,
                Unit::SubjectStart,
                Unit::SubjectEnd,
                Unit::ObjectStart,
                Unit::ObjectEnd,
            ];
            let unit = if matches!(request, DrawQueries::AllFacts) {
                Unit::WholeFact
            } else if relation == no_relation {
                Unit::Relation
            } else {
                choice.map_or(singletons[slot % singletons.len()], |repeat| {
                    repeat.event.unit
                })
            };
            let mut fields = std::array::from_fn(|_| FieldEvidence::Hidden);
            if relation == no_relation {
                fields[RELATION] = FieldEvidence::Values(vec![relation]);
            } else {
                for field in member_fields(unit) {
                    fields[field] = if field == RELATION {
                        FieldEvidence::Values(vec![relation])
                    } else {
                        let value = reference
                            .canonical_index(owner, draw.endpoints[slot][field - 1])
                            .ok_or("sampled endpoint lies outside the immutable source support")?;
                        FieldEvidence::EndpointValues(reference.aliases(owner, value).to_vec())
                    };
                }
            }
            rows.push(Event { slot, unit, fields });
        }
        events.push(rows);
    }
    Ok(events)
}

pub(super) fn paired_events(
    actions: &[Vec<Repeat>],
    gold: Vec<Vec<Event>>,
) -> Vec<Vec<(Event, Event)>> {
    actions
        .iter()
        .zip(gold)
        .map(|(actions, gold)| {
            actions
                .iter()
                .zip(gold)
                .map(|(repeat, gold)| {
                    let selected = &repeat.event;
                    let mut target = selected.clone();
                    if selected.slot % 2 != 0
                        && member_fields(gold.unit) == member_fields(selected.unit)
                    {
                        for field in member_fields(selected.unit) {
                            if !matches!(target.fields[field], FieldEvidence::Hidden) {
                                target.fields[field] = gold.fields[field].clone();
                            }
                        }
                    }
                    (selected.clone(), target)
                })
                .collect()
        })
        .collect()
}

pub(super) fn strength_gradients(
    actions: &[Vec<Repeat>],
    ratios: &[Vec<Option<Strength>>],
    docs: &[ChainDocument],
    rows: usize,
    queries: usize,
    device: &Device,
) -> Result<(usize, Tensor<2>), String> {
    let mut values = vec![0.0; rows * queries * 3];
    let mut eligible = 0;
    for ((actions, ratios), doc) in actions.iter().zip(ratios).zip(docs) {
        for (repeat, ratio) in actions.iter().zip(ratios) {
            let Some(ratio) = ratio else {
                continue;
            };
            if !ratio.gradient.is_finite() || !ratio.nll.is_finite() {
                return Err("nonfinite strength ratio".into());
            }
            let output = match repeat.event.unit {
                Unit::SubjectPair => 0,
                Unit::ObjectPair => 1,
                _ => 2,
            };
            let owner = doc.row * queries + doc.slots[repeat.event.slot];
            values[3 * owner + output] = ratio.gradient as f32;
            eligible += 1;
        }
    }
    if eligible == 0 {
        return Err("no compatible paired strength events".into());
    }
    Ok((
        eligible,
        float(values, [rows * queries, 3], device).autodiff(),
    ))
}

pub(super) fn check_grouped(grouped: &Grouped) -> Result<(usize, usize), String> {
    let candidate_events = grouped.alone.iter().map(Vec::len).sum();
    if grouped.unit_passes > 8
        || grouped.forward_sweeps > 1
        || grouped.backward_sweeps > 2
        || grouped
            .alone
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        || grouped
            .dependence
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err("nonfinite or ungrouped proposal dependence".into());
    }
    Ok((grouped.unit_passes, candidate_events))
}

pub(super) fn log_evidence_range(log_evidence: Tensor<1>) -> Result<[f32; 2], String> {
    let data = log_evidence
        .into_data()
        .try_to_vec_as::<f32>()
        .map_err(|error| format!("{error:?}"))?;
    if data.is_empty() || data.iter().any(|value| !value.is_finite()) {
        return Err("invalid weighted normalizers".into());
    }
    Ok([
        data.iter().copied().fold(f32::INFINITY, f32::min),
        data.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    ])
}
