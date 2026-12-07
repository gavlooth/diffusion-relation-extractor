//! Exact repeat penalties on the compact chain and ordered slot programs.
use super::*;
use crate::chain_partial::WeightedBranch;
use std::{borrow::Cow, collections::BTreeSet};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum UnitKind {
    Relation,
    SubjectStart,
    SubjectEnd,
    ObjectStart,
    ObjectEnd,
    SubjectPair,
    ObjectPair,
    WholeFact,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CoupledAction {
    Keep,
    SubjectPair,
    ObjectPair,
    WholeFact,
}

#[derive(Clone, Copy, Debug)]
pub struct RepeatLogMasses {
    pub event: f64,
    pub complement: f64,
}

#[derive(Clone, Debug)]
pub struct UnitEvent {
    pub slot: usize,
    pub unit: UnitKind,
    pub fields: [FieldEvidence; CHAIN_FIELDS],
}

#[derive(Clone, Debug)]
pub struct RepeatPenalty {
    pub event: UnitEvent,
    pub strength: f32,
}

#[derive(Debug)]
pub struct Grouped {
    /// Normalized log probability of each event with the other proposals free.
    pub alone: Vec<Vec<f64>>,
    pub dependence: Vec<Vec<f64>>,
    /// Distinct named units processed together by the two replacement contractions.
    pub unit_passes: usize,
    /// Full chain sweeps measured inside this query, including the first use of cached suffixes.
    #[cfg(test)]
    pub forward_sweeps: usize,
    #[cfg(test)]
    pub backward_sweeps: usize,
}

/// Detached log probability ratios for one gold target at one slot.
#[derive(Clone, Copy, Debug)]
pub struct StrengthPartitions {
    gold_log_probability: f64,
    repeat_log_probability: f64,
    repeat_given_gold_log_probability: f64,
}

impl StrengthPartitions {
    /// Derivative of the single-unit NLL with respect to the repeat penalty.
    /// Use this value as a constant when differentiating the learned strength.
    pub fn detached_gradient(&self) -> f64 {
        self.repeat_given_gold_log_probability.exp() - self.repeat_log_probability.exp()
    }

    /// Exact single-unit gold NLL for reporting.
    pub fn single_unit_nll(&self) -> f64 {
        -self.gold_log_probability
    }
}

pub struct WeightedPass {
    pass: ConditionPass,
    repeats: Vec<Vec<RepeatPenalty>>,
}

impl UnitEvent {
    fn compact(&self, call: &ChainCall, document: usize) -> Self {
        let fields = call
            .endpoint_layout
            .as_ref()
            .filter(|layout| !layout.shares_physical_axis())
            .map_or_else(
                || self.fields.clone(),
                |layout| layout.fields(document, &self.fields),
            );
        Self {
            slot: self.slot,
            unit: self.unit,
            fields,
        }
    }

    fn apply(&self, evidence: &mut ChainEvidence) {
        let slot = &mut evidence.fields[self.slot];
        for (field, allowed) in slot.iter_mut().zip(&self.fields) {
            *field = intersection(field, allowed);
        }
    }
}

fn intersection(a: &FieldEvidence, b: &FieldEvidence) -> FieldEvidence {
    use FieldEvidence::*;
    match (a, b) {
        (Hidden, other) | (other, Hidden) => other.clone(),
        (Values(a), Values(b)) => Values(
            a.iter()
                .copied()
                .filter(|value| b.contains(value))
                .collect(),
        ),
        (EndpointValues(a), EndpointValues(b)) => EndpointValues(
            a.iter()
                .copied()
                .filter(|point| b.contains(point))
                .collect(),
        ),
        (Values(tokens), EndpointValues(points)) | (EndpointValues(points), Values(tokens)) => {
            EndpointValues(
                points
                    .iter()
                    .copied()
                    .filter(|point| tokens.contains(&point.token))
                    .collect(),
            )
        }
    }
}

fn contains_value(evidence: &FieldEvidence, value: usize) -> bool {
    match evidence {
        FieldEvidence::Hidden => true,
        FieldEvidence::Values(values) => values.contains(&value),
        FieldEvidence::EndpointValues(_) => false,
    }
}

fn endpoint_points(
    evidence: &FieldEvidence,
    endpoint: usize,
    call: &ChainCall,
    support: &[PointerEndpoint],
) -> Vec<PointerEndpoint> {
    let [_, _, tokens, bytes] = call.byte_dims(endpoint);
    match evidence {
        FieldEvidence::Hidden => support
            .iter()
            .copied()
            .filter(|p| p.token < tokens && p.byte_offset < bytes)
            .collect(),
        FieldEvidence::Values(values) => support
            .iter()
            .copied()
            .filter(|p| p.token < tokens && p.byte_offset < bytes && values.contains(&p.token))
            .collect(),
        FieldEvidence::EndpointValues(points) => points
            .iter()
            .copied()
            .filter(|p| p.token < tokens && p.byte_offset < bytes)
            .collect(),
    }
}

/// Disjointly split the legal positive branch by the first old field that failed
/// to repeat. The final piece matches every observed old field. Absent sets and
/// geometry are still the original ones in every piece. Only selected aliases
/// enter a complement predicate and no joint endpoint table is constructed.
fn positive_branches(
    call: &ChainCall,
    allowed: &[FieldEvidence; CHAIN_FIELDS],
    repetition: &RepeatPenalty,
    support: &[PointerEndpoint],
) -> Option<Vec<WeightedBranch>> {
    let relation_classes = call.potentials[RELATION].dims()[2];
    let old = &repetition.event.fields;
    if repetition.strength == 0.0
        || !(0..relation_classes)
            .any(|value| value != call.no_relation && contains_value(&old[RELATION], value))
        || (1..CHAIN_FIELDS).any(|field| {
            matches!(&old[field], FieldEvidence::Values(values)
            if values.iter().all(|&value| value >= call.byte_dims(field - 1)[2]))
        })
    {
        // An EMPTY-only repeat changes the EMPTY leaf and leaves all positive rows alone.
        return None;
    }
    let mut prefix = allowed.clone();
    let mut pieces = Vec::new();
    for (field, old_field) in old.iter().enumerate() {
        if matches!(old_field, FieldEvidence::Hidden) {
            continue;
        }
        let mut fields = prefix.clone();
        let excluded_points = if field == RELATION {
            fields[field] = FieldEvidence::Values(
                (0..relation_classes)
                    .filter(|&value| {
                        contains_value(&prefix[field], value) && !contains_value(old_field, value)
                    })
                    .collect(),
            );
            None
        } else {
            let points = endpoint_points(old_field, field - 1, call, support);
            Some((field, points.into_iter().collect()))
        };
        pieces.push(WeightedBranch {
            fields,
            excluded_points,
            log_weight: 0.0,
        });
        let matching = intersection(&prefix[field], old_field);
        prefix[field] = if field == RELATION {
            matching
        } else {
            FieldEvidence::EndpointValues(endpoint_points(&matching, field - 1, call, support))
        };
    }
    if repetition.strength.is_finite() {
        pieces.push(WeightedBranch {
            fields: prefix,
            excluded_points: None,
            log_weight: -repetition.strength,
        });
    }
    Some(pieces)
}

pub(crate) fn weighted_inputs(
    call: &ChainCall,
    evidence: &[ChainEvidence],
    condition: &[ChainEvidence],
    banks: &[FieldBank; CHAIN_FIELDS],
    repeats: &[Vec<RepeatPenalty>],
    reuse: Option<[Option<&ChainInputs>; CHAIN_FIELDS]>,
) -> ChainInputs {
    if repeats.iter().all(Vec::is_empty) {
        return call.inputs_with(evidence, condition, banks, reuse, None);
    }
    let (documents, slots, _) = call.dims();
    let mut empty_shift = vec![0.0; documents * slots];
    let branches = evidence
        .iter()
        .zip(repeats)
        .enumerate()
        .map(|(document, (evidence, repeats))| {
            let mut slots_for_doc: Vec<Option<Vec<WeightedBranch>>> =
                (0..evidence.fields.len()).map(|_| None).collect();
            if repeats.is_empty() {
                return slots_for_doc;
            }
            let mut support = call
                .endpoint_coordinates(document)
                .into_iter()
                .map(|(point, _)| point)
                .collect::<Vec<_>>();
            support.push(PointerEndpoint {
                token: call.byte_dims(0)[2] - 1,
                byte_offset: 0,
            });
            for repetition in repeats {
                let slot = repetition.event.slot;
                let old = &repetition.event.fields;
                let repeats_empty = contains_value(&old[RELATION], call.no_relation)
                    && (1..CHAIN_FIELDS)
                        .all(|field| contains_value(&old[field], call.byte_dims(field - 1)[2]));
                if repeats_empty {
                    empty_shift[document * slots + slot] = -repetition.strength;
                }
                slots_for_doc[slot] =
                    positive_branches(call, &evidence.fields[slot], repetition, &support);
            }
            slots_for_doc
        })
        .collect::<Vec<_>>();
    let has_program = branches.iter().flatten().any(Option::is_some);
    let mut inputs = call.inputs_with(
        evidence,
        condition,
        banks,
        reuse,
        has_program.then_some(branches.as_slice()),
    );
    if empty_shift.iter().any(|shift| *shift != 0.0) {
        let device = call.gates.device();
        inputs.empty =
            inputs.empty + crate::plan::float(empty_shift, [documents, slots, 1], &device);
    }
    inputs
}

impl WeightedPass {
    pub fn new(
        call: &ChainCall,
        evidence: &[ChainEvidence],
        repeats: &[Vec<RepeatPenalty>],
    ) -> Self {
        assert_eq!(repeats.len(), evidence.len());
        let compact = call.compact_evidence(evidence);
        let call = call.without_autodiff().conditioned_bytes(&compact);
        let repeats = repeats
            .iter()
            .enumerate()
            .map(|(document, repeats)| {
                let mut used = BTreeSet::new();
                repeats
                    .iter()
                    .map(|repeat| {
                        assert!(repeat.strength.is_finite() && repeat.strength >= 0.0);
                        assert!(
                            repeat.event.slot < compact[document].fields.len()
                                && used.insert(repeat.event.slot)
                        );
                        assert!(
                            repeat
                                .event
                                .fields
                                .iter()
                                .any(|field| !matches!(field, FieldEvidence::Hidden))
                        );
                        RepeatPenalty {
                            event: repeat.event.compact(&call, document),
                            strength: repeat.strength,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut pass = ConditionPass::new(call, &compact, &compact, &repeats);
        if matches!(&compact, Cow::Owned(_)) {
            pass.physical_condition = Some(evidence.to_vec());
        }
        Self { pass, repeats }
    }

    pub fn log_evidence(&self) -> Tensor<1> {
        self.pass.forward.log_evidence.clone()
    }

    pub fn sample_weighted(&self, uniforms: &ChainUniforms) -> ChainSample {
        self.pass.call.sample(&self.pass, uniforms)
    }

    pub fn canonical_marginals(
        &self,
        reference: &FieldReference,
    ) -> Result<CanonicalFieldMarginals, String> {
        self.pass.canonical_marginals(reference)
    }

    pub fn relation_marginals(&self) -> Tensor<3> {
        self.pass.relation_marginals()
    }

    pub fn token_marginals(&self) -> FieldMarginals {
        self.pass.token_marginals()
    }

    pub fn role_slot_queries(
        &self,
        document: usize,
        targets: &[SlotRoleQuery],
        laws: &[SlotQuery],
    ) -> SlotAnswers {
        self.pass.call.role_slot_queries_with_repeats(
            &self.pass,
            document,
            targets,
            laws,
            &self.repeats[document],
        )
    }

    /// Normalized log probability of each event with the other proposals free.
    pub fn alone_log_probabilities(&self, proposals: &[Vec<UnitEvent>]) -> Vec<Vec<f64>> {
        let events = self.compact_events(proposals);
        if events.iter().all(Vec::is_empty) {
            return vec![vec![]; events.len()];
        }
        self.alternatives(&events)
    }

    /// Event and complement log probabilities before applying repeat penalties.
    /// The complement is contracted from disjoint legal branches, including when
    /// only one outcome has support.
    pub fn repeat_log_masses(&self, proposals: &[Vec<UnitEvent>]) -> Vec<Vec<RepeatLogMasses>> {
        assert!(self.repeats.iter().all(Vec::is_empty));
        let pass = &self.pass;
        let events = self.compact_events(proposals);
        if events.iter().all(Vec::is_empty) {
            return vec![vec![]; events.len()];
        }
        let mut selected = BTreeSet::new();
        let mut evidence = pass.condition.clone();
        let exclude = events
            .iter()
            .zip(&mut evidence)
            .map(|(events, evidence)| {
                let mut used = BTreeSet::new();
                events
                    .iter()
                    .map(|event| {
                        assert!(used.insert(event.slot), "use one repeat event per slot");
                        selected.insert(event.slot);
                        event.apply(evidence);
                        // An infinite internal penalty drops the matching positive and EMPTY branches.
                        RepeatPenalty {
                            event: event.clone(),
                            strength: f32::INFINITY,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let complement = weighted_inputs(
            &pass.call,
            &pass.condition,
            &pass.condition,
            pass.banks.as_ref().expect("query has slots"),
            &exclude,
            Some([Some(&pass.inputs); CHAIN_FIELDS]),
        );
        let (_, width) = pass.inputs.dims();
        let slots = vec![selected.into_iter().collect::<Vec<_>>(); 2];
        let (log_z, scores) = self.replacements(
            &pass.forward,
            pass.right(),
            &[self.replaced_inputs(&evidence), complement],
            &slots,
        );
        events
            .iter()
            .enumerate()
            .map(|(document, events)| {
                events
                    .iter()
                    .map(|event| {
                        let row = document * width + event.slot;
                        RepeatLogMasses {
                            event: scores[0][row] - log_z[document],
                            complement: scores[1][row] - log_z[document],
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn compact_events(&self, proposals: &[Vec<UnitEvent>]) -> Vec<Vec<UnitEvent>> {
        let pass = &self.pass;
        assert_eq!(proposals.len(), pass.condition.len());
        proposals
            .iter()
            .enumerate()
            .map(|(document, events)| {
                events
                    .iter()
                    .map(|event| {
                        assert!(event.slot < pass.call.counts[document]);
                        event.compact(&pass.call, document)
                    })
                    .collect()
            })
            .collect()
    }

    fn replaced_inputs(&self, evidence: &[ChainEvidence]) -> ChainInputs {
        let pass = &self.pass;
        let reuse = std::array::from_fn(|field| {
            evidence
                .iter()
                .zip(&pass.condition)
                .all(|(query, base)| {
                    query
                        .fields
                        .iter()
                        .zip(&base.fields)
                        .all(|(after, before)| after[field] == before[field])
                })
                .then_some(&pass.inputs)
        });
        weighted_inputs(
            &pass.call,
            evidence,
            &pass.condition,
            pass.banks.as_ref().expect("query has slots"),
            &self.repeats,
            Some(reuse),
        )
    }

    fn replacements(
        &self,
        forward: &Forward,
        right: &[(Tensor<2>, Tensor<1>)],
        variants: &[ChainInputs],
        slots: &[Vec<usize>],
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        self.pass.replacement_partitions(
            forward,
            right,
            variants,
            slots,
            Some(forward.log_evidence.clone()),
        )
    }

    pub fn grouped_alone_and_dependence(&self, proposals: &[Vec<UnitEvent>]) -> Grouped {
        let pass = &self.pass;
        #[cfg(test)]
        let (forward_before, backward_before) = crate::chain_kernels::sweep_counts();
        assert_eq!(proposals.len(), pass.condition.len());
        let mut query_slots = BTreeSet::new();
        let mut units = BTreeSet::new();
        let mut duplicate_slots = false;
        let compact = proposals
            .iter()
            .enumerate()
            .map(|(document, events)| {
                let mut occupied = BTreeSet::new();
                events
                    .iter()
                    .map(|event| {
                        units.insert(event.unit);
                        query_slots.insert(event.slot);
                        duplicate_slots |= !occupied.insert(event.slot);
                        event.compact(&pass.call, document)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        if query_slots.is_empty() {
            let empty = vec![Vec::new(); proposals.len()];
            return Grouped {
                alone: empty.clone(),
                dependence: empty,
                unit_passes: 0,
                #[cfg(test)]
                forward_sweeps: 0,
                #[cfg(test)]
                backward_sweeps: 0,
            };
        }
        let slots = vec![query_slots.into_iter().collect::<Vec<_>>()];
        let mut joint_evidence = pass.condition.clone();
        for (events, evidence) in compact.iter().zip(&mut joint_evidence) {
            for event in events {
                event.apply(evidence);
            }
        }
        let joint_inputs = self.replaced_inputs(&joint_evidence);
        let (_, width) = pass.inputs.dims();
        let use_joint = |document: usize, event: &UnitEvent| document * width + event.slot;
        let alone: Vec<Vec<f64>> = if duplicate_slots {
            self.alternatives(&compact)
        } else {
            let (z, masses) =
                self.replacements(&pass.forward, pass.right(), &[joint_inputs.clone()], &slots);
            compact
                .iter()
                .enumerate()
                .map(|(document, events)| {
                    events
                        .iter()
                        .map(|event| masses[0][use_joint(document, event)] - z[document])
                        .collect()
                })
                .collect()
        };
        let dependence = if duplicate_slots {
            self.dependence_with_alternatives(&compact, joint_inputs, &alone)
        } else {
            let intrinsic = pass.call.intrinsic();
            let joint = likelihood_forward(
                &joint_inputs,
                &intrinsic,
                &pass.transfer,
                Some(pass.forward.log_normalisers.clone()),
            );
            let right =
                backward(&joint_inputs, &intrinsic, &pass.transfer, &joint, None).empty_beta;
            let (joint_log_z, rest) =
                self.replacements(&joint, &right, std::slice::from_ref(&pass.inputs), &slots);
            compact
                .iter()
                .enumerate()
                .map(|(document, events)| {
                    events
                        .iter()
                        .zip(&alone[document])
                        .map(|(event, alone)| {
                            dependence_value(
                                joint_log_z[document],
                                rest[0][use_joint(document, event)],
                                *alone,
                            )
                        })
                        .collect()
                })
                .collect()
        };
        #[cfg(test)]
        let (forward_after, backward_after) = crate::chain_kernels::sweep_counts();
        Grouped {
            alone,
            dependence,
            unit_passes: units.len(),
            #[cfg(test)]
            forward_sweeps: forward_after - forward_before,
            #[cfg(test)]
            backward_sweeps: backward_after - backward_before,
        }
    }

    /// Score alternate proposals for one slot without treating them as one event.
    fn alternatives(&self, compact: &[Vec<UnitEvent>]) -> Vec<Vec<f64>> {
        let (inputs, slots, at) = self.alternate_inputs(compact, false);
        let (log_z, scores) =
            self.replacements(&self.pass.forward, self.pass.right(), &inputs, &slots);
        at.into_iter()
            .enumerate()
            .map(|(document, rows)| {
                rows.into_iter()
                    .map(|(pass, row)| scores[pass][row] - log_z[document])
                    .collect()
            })
            .collect()
    }

    fn dependence_with_alternatives(
        &self,
        compact: &[Vec<UnitEvent>],
        inputs: ChainInputs,
        alone: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let pass = &self.pass;
        let intrinsic = pass.call.intrinsic();
        let joint = likelihood_forward(
            &inputs,
            &intrinsic,
            &pass.transfer,
            Some(pass.forward.log_normalisers.clone()),
        );
        let right = backward(&inputs, &intrinsic, &pass.transfer, &joint, None).empty_beta;
        let (inputs, slots, at) = self.alternate_inputs(compact, true);
        let (log_z, rest) = self.replacements(&joint, &right, &inputs, &slots);
        at.into_iter()
            .enumerate()
            .map(|(document, rows)| {
                rows.into_iter()
                    .zip(&alone[document])
                    .map(|((pass, row), alone)| {
                        dependence_value(log_z[document], rest[pass][row], *alone)
                    })
                    .collect()
            })
            .collect()
    }

    fn alternate_inputs(
        &self,
        compact: &[Vec<UnitEvent>],
        omit: bool,
    ) -> (Vec<ChainInputs>, Vec<Vec<usize>>, Vec<Vec<(usize, usize)>>) {
        let pass = &self.pass;
        let (_, width) = pass.inputs.dims();
        let mut evidence: Vec<Vec<ChainEvidence>> = Vec::new();
        let mut slots: Vec<BTreeSet<usize>> = Vec::new();
        let at = compact
            .iter()
            .enumerate()
            .map(|(document, events)| {
                let mut used = BTreeMap::<usize, usize>::new();
                events
                    .iter()
                    .enumerate()
                    .map(|(index, event)| {
                        let layer = used.entry(event.slot).or_default();
                        if *layer == evidence.len() {
                            evidence.push(pass.condition.clone());
                            slots.push(BTreeSet::new());
                        }
                        let query = &mut evidence[*layer][document];
                        if omit {
                            for (other, sibling) in events.iter().enumerate() {
                                if other != index && sibling.slot == event.slot {
                                    sibling.apply(query);
                                }
                            }
                        } else {
                            event.apply(query);
                        }
                        slots[*layer].insert(event.slot);
                        let address = (*layer, document * width + event.slot);
                        *layer += 1;
                        address
                    })
                    .collect()
            })
            .collect();
        (
            evidence
                .iter()
                .map(|queries| self.replaced_inputs(queries))
                .collect(),
            slots
                .into_iter()
                .map(|slots| slots.into_iter().collect())
                .collect(),
            at,
        )
    }

    /// Get each selected unit's gold, repeat, and joint masses by replacing its
    /// slot against the current weighted prefix and suffix. Gold events in other
    /// slots stay out of each ratio. A zero-mass gold event (including a conflict
    /// with a supplied value) has no strength target.
    pub fn strength_partitions(
        &self,
        paired: &[Vec<(UnitEvent, UnitEvent)>],
    ) -> Vec<Vec<Option<StrengthPartitions>>> {
        let pass = &self.pass;
        assert_eq!(paired.len(), pass.condition.len());
        if paired.iter().all(Vec::is_empty) {
            return vec![vec![]; paired.len()];
        }
        let (_, width) = pass.inputs.dims();
        let mut selected = BTreeSet::new();
        let mut evidence = std::array::from_fn::<_, 3, _>(|_| pass.condition.clone());
        for (document, events) in paired.iter().enumerate() {
            let mut used = BTreeSet::new();
            for (repeat, gold) in events {
                assert_eq!(repeat.slot, gold.slot);
                assert!(gold.slot < pass.call.counts[document]);
                assert!(used.insert(gold.slot), "use one strength target per slot");
                selected.insert(gold.slot);
                let repeat = repeat.compact(&pass.call, document);
                let gold = gold.compact(&pass.call, document);
                repeat.apply(&mut evidence[0][document]);
                gold.apply(&mut evidence[1][document]);
                repeat.apply(&mut evidence[2][document]);
                gold.apply(&mut evidence[2][document]);
            }
        }
        let variants = evidence
            .each_ref()
            .map(|evidence| self.replaced_inputs(evidence));
        let slots = vec![selected.into_iter().collect::<Vec<_>>(); variants.len()];
        let (normalizers, masses) =
            self.replacements(&pass.forward, pass.right(), &variants, &slots);
        let [repeat, gold, overlap] = masses.as_slice() else {
            unreachable!("repeat, gold and overlap were contracted");
        };
        paired
            .iter()
            .enumerate()
            .map(|(document, events)| {
                events
                    .iter()
                    .map(|(_, target)| {
                        let row = document * width + target.slot;
                        let gold_mass = gold[row];
                        let normalizer = normalizers[document];
                        (gold_mass.is_finite() && normalizer.is_finite()).then(|| {
                            StrengthPartitions {
                                gold_log_probability: gold_mass - normalizer,
                                repeat_log_probability: repeat[row] - normalizer,
                                repeat_given_gold_log_probability: overlap[row] - gold_mass,
                            }
                        })
                    })
                    .collect()
            })
            .collect()
    }
}

fn dependence_value(joint: f64, rest: f64, alone: f64) -> f64 {
    if joint.is_finite() && rest.is_finite() && alone.is_finite() {
        (joint - rest - alone).abs()
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
#[path = "coupled_revision_tests.rs"]
mod tests;
