//! Canonical unit events and their exact scores under a shared circuit condition.
use super::*;
use std::collections::BTreeSet;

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
    SubjectPair,
    ObjectPair,
    WholeFact,
}

#[derive(Clone, Debug)]
pub struct UnitEvent {
    pub slot: usize,
    pub unit: UnitKind,
    pub fields: [FieldEvidence; CHAIN_FIELDS],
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

impl ConditionPass {
    /// The condition partition of each document on this pass.
    pub fn log_evidence(&self) -> Tensor<1> {
        self.forward.log_evidence.clone()
    }

    /// Log probability of each alternative's joint event, one value per document.
    /// The condition and its leaf banks stay fixed for every alternative.
    pub fn joint_log_probabilities(&self, alternatives: &[Vec<Vec<UnitEvent>>]) -> Vec<Vec<f64>> {
        let normalizers = host(self.log_evidence());
        let intrinsic = self.call.intrinsic();
        alternatives
            .iter()
            .map(|alternative| {
                let events = self.compact_events(alternative);
                if events.iter().all(Vec::is_empty) {
                    return vec![0.0; events.len()];
                }
                let mut evidence = self.condition.clone();
                for (row, events) in evidence.iter_mut().zip(&events) {
                    for event in events {
                        event.apply(row);
                    }
                }
                let inputs = self.replaced_inputs(&evidence);
                let joint = likelihood_forward(
                    &inputs,
                    &intrinsic,
                    &self.transfer,
                    Some(self.forward.log_normalisers.clone()),
                );
                host(joint.log_evidence)
                    .into_iter()
                    .zip(&normalizers)
                    .zip(&events)
                    .map(
                        |((joint, base), events)| {
                            if events.is_empty() { 0.0 } else { joint - base }
                        },
                    )
                    .collect()
            })
            .collect()
    }

    /// Normalized log probability of each event with the other proposals free.
    pub fn alone_log_probabilities(&self, proposals: &[Vec<UnitEvent>]) -> Vec<Vec<f64>> {
        let events = self.compact_events(proposals);
        if events.iter().all(Vec::is_empty) {
            return vec![vec![]; events.len()];
        }
        self.alternatives(&events)
    }

    fn compact_events(&self, proposals: &[Vec<UnitEvent>]) -> Vec<Vec<UnitEvent>> {
        let pass = self;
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
        let pass = self;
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
        pass.call.inputs_with(
            evidence,
            &pass.condition,
            pass.banks.as_ref().expect("query has slots"),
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
        self.replacement_partitions(
            forward,
            right,
            variants,
            slots,
            Some(forward.log_evidence.clone()),
        )
    }

    pub fn grouped_alone_and_dependence(&self, proposals: &[Vec<UnitEvent>]) -> Grouped {
        let pass = self;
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
        let (log_z, scores) = self.replacements(&self.forward, self.right(), &inputs, &slots);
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
        let pass = self;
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
        let pass = self;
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
}

impl ChainCall {
    /// Score each old held event with just that scope released. A single pinned
    /// sweep supplies the prefix and suffix for every replacement slot.
    pub fn held_scope_log_probabilities(
        &self,
        evidence: &[ChainEvidence],
        scopes: &[Vec<HeldScope>],
    ) -> Result<Vec<Vec<f64>>, String> {
        if scopes.len() != self.documents().len() || evidence.len() != scopes.len() {
            return Err("held revision scopes must follow circuit document order".into());
        }
        if scopes.iter().all(Vec::is_empty) {
            return Ok(vec![vec![]; scopes.len()]);
        }
        let pass = self.condition_pass(evidence);
        let mut variants = std::array::from_fn::<_, 3, _>(|_| pass.condition.clone());
        let mut slots: [BTreeSet<usize>; 3] = Default::default();
        let layer = |fields: &[bool; CHAIN_FIELDS]| {
            let subject = fields[1..3].contains(&true);
            let object = fields[3..5].contains(&true);
            if fields[0] || (subject && object) {
                2
            } else if subject {
                0
            } else {
                1
            }
        };
        for (document, events) in scopes.iter().enumerate() {
            let mut seen: [BTreeSet<usize>; 3] = Default::default();
            for event in events {
                let kind = layer(&event.fields);
                let Some(held) = variants[kind][document].fields.get_mut(event.slot) else {
                    return Err("held revision scope is outside the materialized slots".into());
                };
                if !event.fields.contains(&true) || !seen[kind].insert(event.slot) {
                    return Err(
                        "held revision scope must be nonempty and unique within its slot and role"
                            .into(),
                    );
                }
                for (field, &release) in held.iter_mut().zip(&event.fields) {
                    if release {
                        if matches!(field, FieldEvidence::Hidden) {
                            return Err("held revision scope contains a hidden field".into());
                        }
                        *field = FieldEvidence::Hidden;
                    }
                }
                slots[kind].insert(event.slot);
            }
        }
        let inputs = variants
            .each_ref()
            .map(|variant| pass.replaced_inputs(variant));
        let slots = slots.map(|set| set.into_iter().collect::<Vec<_>>());
        let (pinned, released) = pass.replacements(&pass.forward, pass.right(), &inputs, &slots);
        let (_, width) = pass.inputs.dims();
        scopes.iter().enumerate().map(|(document, events)| {
            events.iter().map(|event| {
                let reduced = released[layer(&event.fields)][document * width + event.slot];
                let log_p = pinned[document] - reduced;
                let precision = f64::from(f32::EPSILON)
                    * (1.0 + pinned[document].abs().max(reduced.abs()))
                    * (1.0 + (pass.call.counts[document] * CHAIN_FIELDS) as f64);
                if !reduced.is_finite() || !(log_p.is_finite() || log_p == f64::NEG_INFINITY)
                    || log_p > precision {
                    return Err(format!("invalid held revision log probability {log_p} for document {document}, slot {}", event.slot));
                }
                Ok(log_p.min(0.0))
            }).collect()
        }).collect()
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
