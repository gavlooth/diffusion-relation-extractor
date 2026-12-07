//! Test-only candidate law over the existing compact chain and ordered slot programs.
use super::*;
use crate::chain_partial::WeightedBranch;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Unit {
    Relation,
    SubjectStart,
    SubjectEnd,
    ObjectStart,
    ObjectEnd,
    Subject,
    Object,
    Fact,
}

#[derive(Clone, Debug)]
pub(crate) struct Event {
    pub slot: usize,
    pub unit: Unit,
    pub fields: [FieldEvidence; CHAIN_FIELDS],
}

#[derive(Clone, Debug)]
pub(crate) struct Repeat {
    pub event: Event,
    pub strength: f32,
}

#[derive(Debug)]
pub(crate) struct Grouped {
    /// Normalized log probability of each event with the other proposals free.
    pub alone: Vec<Vec<f64>>,
    pub dependence: Vec<Vec<f64>>,
    /// Distinct named units processed together by the two replacement contractions.
    pub unit_passes: usize,
    /// Full chain sweeps measured inside this query, including the first use of cached suffixes.
    pub forward_sweeps: usize,
    pub backward_sweeps: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Strength {
    pub nll: f64,
    pub gradient: f64,
    pub repeat_probability: f64,
    pub gold_repeat_probability: f64,
}

pub(crate) struct WeightedPass {
    pass: ConditionPass,
    repeats: Vec<Vec<Repeat>>,
}

impl Event {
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
    repetition: &Repeat,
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
    pieces.push(WeightedBranch {
        fields: prefix,
        excluded_points: None,
        log_weight: -repetition.strength,
    });
    Some(pieces)
}

fn weighted_inputs(
    call: &ChainCall,
    evidence: &[ChainEvidence],
    condition: &[ChainEvidence],
    banks: &[FieldBank; CHAIN_FIELDS],
    repeats: &[Vec<Repeat>],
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
    pub(crate) fn new(
        call: &ChainCall,
        evidence: &[ChainEvidence],
        repeats: &[Vec<Repeat>],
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
                        Repeat {
                            event: repeat.event.compact(&call, document),
                            strength: repeat.strength,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let banks = (call.dims().1 > 0).then(|| call.banks(&compact));
        let inputs = if let Some(banks) = &banks {
            weighted_inputs(&call, &compact, &compact, banks, &repeats, None)
        } else {
            call.inputs(&compact, &compact)
        };
        let forward = forward(&inputs, &intrinsic, &transfer, true);
        let physical_condition = matches!(&compact, Cow::Owned(_)).then(|| evidence.to_vec());
        Self {
            repeats,
            pass: ConditionPass {
                condition: compact.into_owned(),
                physical_condition,
                own: true,
                call,
                banks,
                inputs,
                transfer,
                forward,
                generic_draw: OnceCell::new(),
                swept: OnceCell::new(),
                swept_tokens: OnceCell::new(),
                proposal_aliases: OnceCell::new(),
                scored: RefCell::new(None),
                right: OnceCell::new(),
            },
        }
    }

    pub(crate) fn log_evidence(&self) -> Tensor<1> {
        self.pass.forward.log_evidence.clone()
    }

    pub(crate) fn sample(&self, uniforms: &ChainUniforms) -> ChainSample {
        self.pass.call.sample(&self.pass, uniforms)
    }

    pub(crate) fn canonical_marginals(
        &self,
        reference: &FieldReference,
    ) -> Result<CanonicalFieldMarginals, String> {
        self.pass.canonical_marginals(reference)
    }

    pub(crate) fn program_rows(&self) -> usize {
        self.pass
            .inputs
            .programs
            .iter()
            .flatten()
            .map(|program| program.sources.len())
            .sum()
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

    pub(crate) fn grouped(&self, proposals: &[Vec<Event>]) -> Grouped {
        let pass = &self.pass;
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
                forward_sweeps: 0,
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
        let use_joint = |document: usize, event: &Event| document * width + event.slot;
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
        let (forward_after, backward_after) = crate::chain_kernels::sweep_counts();
        Grouped {
            alone,
            dependence,
            unit_passes: units.len(),
            forward_sweeps: forward_after - forward_before,
            backward_sweeps: backward_after - backward_before,
        }
    }

    /// Score alternate proposals for one slot without treating them as one event.
    fn alternatives(&self, compact: &[Vec<Event>]) -> Vec<Vec<f64>> {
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
        compact: &[Vec<Event>],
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
        compact: &[Vec<Event>],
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

    pub(crate) fn strength(
        &self,
        document: usize,
        repeat: &Event,
        gold: &Event,
    ) -> Option<Strength> {
        let mut paired = vec![Vec::new(); self.pass.condition.len()];
        paired[document].push((repeat.clone(), gold.clone()));
        self.strengths(&paired)[document].pop().flatten()
    }

    pub(crate) fn strengths(&self, paired: &[Vec<(Event, Event)>]) -> Vec<Vec<Option<Strength>>> {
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
        let (z, masses) = self.replacements(&pass.forward, pass.right(), &variants, &slots);
        paired
            .iter()
            .enumerate()
            .map(|(document, events)| {
                events
                    .iter()
                    .map(|(_, gold)| {
                        let row = document * width + gold.slot;
                        let gold_mass = masses[1][row];
                        if !gold_mass.is_finite() || !z[document].is_finite() {
                            return None;
                        }
                        let repeat_probability = (masses[0][row] - z[document]).exp();
                        let gold_repeat_probability = (masses[2][row] - gold_mass).exp();
                        Some(Strength {
                            nll: z[document] - gold_mass,
                            gradient: gold_repeat_probability - repeat_probability,
                            repeat_probability,
                            gold_repeat_probability,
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
