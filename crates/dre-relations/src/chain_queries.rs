//! Exact queries on one call of the chain circuit, on the plain device: marginals with the
//! stop law, joint draws (forward filtering, backward sampling), the confidence c_i,
//! the held-row leave-one-out r_f and the Eq. (12) dependence δ. Leave-one-out
//! quantities for every position come from one forward–backward pass: α_p ∘ β_p is
//! the state weight of position p with its own leaf removed (plan §A1.5).
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;

use crate::chain_circuit::*;
use crate::chain_kernels::{ChainInputs, Forward, backward, forward, log_product, safe_log};
use crate::plan::{boolean, int};

/// One forward–backward pass under an evidence (soft evidence from its condition).
pub(crate) struct Pass {
    pub inputs: ChainInputs,
    pub forward: Forward,
    pub beta: Vec<Vec<(Tensor<2>, Tensor<1>)>>,
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    dre_core::profile::host_readback("chain_queries", || tensor.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy"))
        .into_iter().map(f64::from).collect()
}

/// A profiled part of a query (`DRE_COMPONENT_PROFILE=1`): seconds with the device synchronised
/// at both ends, and the counted host reads.
fn phase(name: &'static str, call: &ChainCall) -> Option<dre_core::profile::ComponentProfile> {
    dre_core::profile::component(name, || call.gates.device())
}

fn log_sum(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    let shift = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if shift == f64::NEG_INFINITY { return shift; }
    shift + values.iter().map(|v| (v - shift).exp()).sum::<f64>().ln()
}

/// Inverse CDF of unnormalised log weights; the last positive class absorbs roundoff.
fn categorical(log_weights: &[f64], uniform: f64) -> usize {
    let total = log_sum(log_weights.iter().copied());
    assert!(total.is_finite(), "a draw from an impossible event");
    let mut cumulative = 0.0;
    let mut last = 0;
    for (index, &weight) in log_weights.iter().enumerate() {
        if weight == f64::NEG_INFINITY { continue; }
        last = index;
        cumulative += (weight - total).exp();
        if uniform < cumulative { return index; }
    }
    last
}

/// log P(count = c | evidence) `[Dd,Qm+1]` from one forward pass.
fn log_count_law(inputs: &ChainInputs, forward: &Forward) -> Tensor<2> {
    let stops = Tensor::<1>::stack::<2>(forward.stops.clone(), 1);
    let [documents, boundaries] = stops.dims();
    stops + inputs.end.clone() - forward.log_evidence.clone().reshape([documents, 1]).expand([documents, boundaries])
}

impl ChainUniforms {
    /// Values one document's draw consumes: the count, then a state and a value per position.
    pub fn per_document(slots: usize) -> usize { 1 + 10 * slots }

    pub fn from_seed(seed: u64, documents: &[ChainDocument]) -> Self {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed);
        Self { documents: documents.iter().map(|document|
            (0..Self::per_document(document.slots.len())).map(|_| rng.random::<f64>()).collect()).collect() }
    }
}

impl ChainCall {
    pub(crate) fn pass(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence]) -> Pass {
        let intrinsic = self.intrinsic();
        let transfer = self.transfer(&intrinsic);
        let inputs = self.inputs(evidence, condition);
        let forward = forward(&inputs, &intrinsic, &transfer, true);
        let beta = backward(&inputs, &intrinsic, &transfer, &forward, None).beta;
        Pass { inputs, forward, beta }
    }

    /// log of α_p ∘ β_p with scales, field f at every slot `[Dd,Qm,S]`: the mass of
    /// "running at position p in state z, all other evidence", p's own leaf removed.
    fn without_leaf(&self, pass: &Pass, field: usize) -> Tensor<3> {
        let (documents, slots, states) = self.dims();
        let positions = |list: &Vec<Vec<(Tensor<2>, Tensor<1>)>>| {
            let messages: Vec<Tensor<2>> = (0..slots).map(|slot| list[slot][field].0.clone()).collect();
            let scales: Vec<Tensor<1>> = (0..slots).map(|slot| list[slot][field].1.clone()).collect();
            (Tensor::<2>::stack::<3>(messages, 1), Tensor::<1>::stack::<2>(scales, 1))
        };
        let (alpha, alpha_scale) = positions(&pass.forward.alpha);
        let (beta, beta_scale) = positions(&pass.beta);
        safe_log(alpha) + safe_log(beta) + (alpha_scale + beta_scale).reshape([documents, slots, 1]).expand([documents, slots, states])
    }

    /// The field's value axis with the evidence's value sets and the condition's soft
    /// evidence applied to log ψ/γ `[Dd,Qm,V]` (−∞ outside a revealed set).
    fn event_potential(&self, potential: Tensor<3>, evidence: &[ChainEvidence], condition: &[ChainEvidence], field: usize) -> Tensor<3> {
        let (documents, slots, _) = self.dims();
        let classes = potential.dims()[2];
        let (revealed, allowed) = self.field_masks(evidence, field);
        let mut event = potential.mask_fill(revealed.expand([documents, slots, classes]).bool_and(allowed.bool_not()), f32::NEG_INFINITY);
        if let Some(virtual_evidence) = &self.virtual_evidence {
            let (fixed, _) = self.field_masks(condition, field);
            event = event + virtual_evidence.values[field].clone().mask_fill(fixed.expand([documents, slots, classes]), 0.0);
        }
        event
    }

    /// log P(x_p = v, all other evidence) at every slot of field f for the potential
    /// row `potential` at p (`[Dd,Qm,V]`, unnormalised), the value weights `event`.
    fn value_mass(&self, without: Tensor<3>, potential: Tensor<3>, event: Tensor<3>, field: usize) -> Tensor<3> {
        let table = self.tables[field].clone();
        let normaliser = log_product(potential, table.clone());
        log_product(without - normaliser, table.swap_dims(1, 2)) + event
    }

    /// `[Dd,Qm,X]` per chain document back to the head's `[rows,queries,X]`; slots of
    /// no document stay zero.
    fn to_rows(&self, values: Tensor<3>) -> Tensor<3> {
        let (documents, slots, _) = self.dims();
        let classes = values.dims()[2];
        let device = values.device();
        let (mut source, mut target) = (Vec::new(), Vec::new());
        for (index, document) in self.documents.iter().enumerate() {
            for (k, &slot) in document.slots.iter().enumerate() {
                source.push((index * slots + k) as i32);
                target.push((document.row * self.queries + slot) as i32);
            }
        }
        let count = source.len();
        let picked = values.reshape([documents * slots, classes]).select(0, int(source, [count], &device));
        Tensor::<2>::zeros([self.rows * self.queries, classes], &device)
            .select_assign(0, int(target, [count], &device), picked, IndexingUpdateOp::Add)
            .reshape([self.rows, self.queries, classes])
    }

    pub fn marginals(&self, condition: &[ChainEvidence]) -> FieldMarginals {
        let call = self.without_autodiff();
        let pass = call.pass(condition, condition);
        let (documents, slots, _) = call.dims();
        let log_z = pass.forward.log_evidence.clone();
        let mass = |field: usize| {
            let classes = call.potentials[field].dims()[2];
            let event = call.event_potential(call.potentials[field].clone(), condition, condition, field);
            let joint = call.value_mass(call.without_leaf(&pass, field), call.potentials[field].clone(), event, field);
            call.to_rows((joint - log_z.clone().reshape([documents, 1, 1]).expand([documents, slots, classes])).exp())
        };
        let stop = log_count_law(&pass.inputs, &pass.forward).exp();
        // P(slot i EMPTY) = P(count ≤ i).
        let cumulative = crate::plan::float((0..=slots).flat_map(|c| (0..slots).map(move |i| (c <= i) as u8 as f32)).collect(),
            [slots + 1, slots], &stop.device());
        let empty = call.to_rows(stop.clone().matmul(cumulative).reshape([documents, slots, 1]));
        FieldMarginals {
            relation: mass(RELATION), endpoints: std::array::from_fn(|field| mass(field + 1)),
            empty: empty.reshape([self.rows, self.queries]), stop, log_evidence: log_z,
        }
    }

    pub fn sample(&self, condition: &[ChainEvidence], uniforms: &ChainUniforms) -> ChainSample {
        let call = self.without_autodiff();
        let (documents, slots, states) = call.dims();
        assert_eq!(uniforms.documents.len(), documents);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let inputs = call.inputs(condition, condition);
        let pass = forward(&inputs, &intrinsic, &transfer, true);
        let count_law = host(log_count_law(&inputs, &pass));
        let alpha = host(Tensor::<2>::stack::<3>(pass.alpha.iter().flatten().map(|(x, _)| x.clone()).collect(), 1));
        let out = host(Tensor::<2>::stack::<3>(pass.out.iter().map(|(x, _)| x.clone()).collect(), 1));
        let leaves: Vec<Vec<f64>> = inputs.leaves.iter().map(|leaf| host(leaf.clone())).collect();
        let (mut stop_logs, mut cont_logs) = (Vec::new(), Vec::new());
        for boundary in 1..=slots {
            let (stop, cont) = inputs.stop(&intrinsic, boundary);
            stop_logs.push(host(stop));
            cont_logs.push(host(cont));
        }
        let groups = call.groups;
        let width = states / groups;
        let weights = host(call.log_transition.clone().exp());
        let gates = host(call.gates.clone());
        let normalisers = host(transfer.normaliser(call.gates.clone().reshape([documents * slots, groups, groups])));
        let gated = |document: usize, slot: usize, from: usize, to: usize| {
            weights[from * states + to] * gates[((document * slots + slot) * groups + from / width) * groups + to / width]
                / normalisers[(document * slots + slot) * states + from]
        };
        // Backward sampling of the count and of every position's state.
        let mut chosen = vec![vec![0usize; 5 * slots]; documents];
        let mut counts = vec![0usize; documents];
        for document in 0..documents {
            let u = &uniforms.documents[document];
            assert!(u.len() >= ChainUniforms::per_document(call.counts[document]));
            let count = categorical(&count_law[document * (slots + 1)..(document + 1) * (slots + 1)], u[0]);
            counts[document] = count;
            if count == 0 { continue; }
            let last = 5 * count - 1;
            let mut state = categorical(&(0..states).map(|z| out[(document * slots + count - 1) * states + z].ln()
                + stop_logs[count - 1][document * states + z]).collect::<Vec<_>>(), u[1 + last]);
            chosen[document][last] = state;
            for position in (1..=last).rev() {
                let (slot, previous) = (position / 5, position - 1);
                let field = previous % 5;
                let weights: Vec<f64> = (0..states).map(|z| {
                    let mut log = alpha[(document * 5 * slots + previous) * states + z].ln()
                        + leaves[field][(document * slots + previous / 5) * states + z]
                        + gated(document, slot, z, state).ln();
                    if position % 5 == 0 { log += cont_logs[slot - 1][document * states + z]; }
                    log
                }).collect();
                state = categorical(&weights, u[1 + previous]);
                chosen[document][previous] = state;
            }
        }
        // Values given states: g_z(v) restricted to the evidence, with soft evidence.
        let mut facts: Vec<Vec<[usize; CHAIN_FIELDS]>> = counts.iter().map(|&count| vec![[0; CHAIN_FIELDS]; count]).collect();
        let device = call.gates.device();
        for field in 0..CHAIN_FIELDS {
            let classes = call.potentials[field].dims()[2];
            let index = int((0..documents * slots).flat_map(|flat| {
                let z = chosen[flat / slots][5 * (flat % slots) + field] as i32;
                std::iter::repeat_n(z, classes)
            }).collect(), [documents, slots, classes], &device);
            let base = call.tables[field].clone().swap_dims(1, 2).gather(1, index);
            let logits = host(base + call.event_potential(call.potentials[field].clone(), condition, condition, field));
            for document in 0..documents {
                for slot in 0..counts[document] {
                    let row = &logits[(document * slots + slot) * classes..(document * slots + slot + 1) * classes];
                    let u = uniforms.documents[document][1 + 5 * slots + 5 * slot + field];
                    facts[document][slot][field] = categorical(row, u);
                }
            }
        }
        ChainSample { documents: counts.into_iter().zip(facts).map(|(count, facts)| DocumentSample { count, facts }).collect() }
    }

    /// log P(x_p ∈ wanted(p) | other evidence) for every (document, slot) of one field,
    /// with `potential` the ψ row used at p (current or held). With `revealed` p is
    /// revealed in the condition: no soft evidence weighs p, and slot p's own EMPTY
    /// factor leaves the stopped part. Otherwise the condition's soft evidence weighs
    /// p, so "p hidden" carries its soft leaf Σ_v g(v) e^{u(v)}.
    fn leave_one_out(&self, pass: &Pass, evidence: &[ChainEvidence], condition: &[ChainEvidence], field: usize,
        potential: Tensor<3>, wanted: &[Vec<Option<Vec<usize>>>], revealed: bool) -> Vec<Vec<Option<f64>>> {
        let (documents, slots, _) = self.dims();
        let classes = potential.dims()[2];
        let without = self.without_leaf(pass, field);
        let running_log = host({
            let shift = crate::chain_kernels::finite_shift(without.clone().max_dim(2));
            safe_log((without.clone() - shift.clone()).exp().sum_dim(2)) + shift
        });
        let mut event = potential.clone();
        if let Some(virtual_evidence) = &self.virtual_evidence {
            let (fixed, _) = self.field_masks(condition, field);
            event = event + virtual_evidence.values[field].clone().mask_fill(fixed.expand([documents, slots, classes]), 0.0);
        }
        let mass = host(self.value_mass(without, potential, event, field));
        let stops = host(Tensor::<1>::stack::<2>(pass.forward.stops.clone(), 1));
        let soft_end = host(pass.inputs.soft_end.clone());
        let slot_end = self.virtual_evidence.as_ref().map(|v| host(v.end.clone()));
        (0..documents).map(|document| (0..slots).map(|slot| {
            let values = wanted[document].get(slot)?.as_ref()?;
            let at = |v: usize| mass[(document * slots + slot) * classes + v];
            let numerator = log_sum(values.iter().map(|&v| at(v)));
            let running = if revealed { running_log[document * slots + slot] } else { log_sum((0..classes).map(at)) };
            let except = Some(FieldRef { slot, field });
            let stopped = (0..=slot).filter(|&c| !end_blocked(&evidence[document], self.counts[document], c, except))
                .map(|c| {
                    let own = match (&slot_end, revealed) { (Some(end), true) => end[(document * slots + slot) * CHAIN_FIELDS + field], _ => 0.0 };
                    stops[document * (slots + 1) + c] + soft_end[document * (slots + 1) + c] - own
                });
            let denominator = log_sum(std::iter::once(running).chain(stopped));
            Some(numerator - denominator)
        }).collect()).collect()
    }

    /// The call's scores (plan §A4 steps 4–5): each the log-probability of the event its commit
    /// asserts, given the revealed fields and, for a ∅ only, that the list reached its slot:
    /// - hidden positive field at slot j < ĉ (ĉ the proposal's count): c_i = log P(x̂_i | condition),
    ///   which holds log P(count > j | condition): a commit pays for the existence it asserts, which
    ///   is free only where a revealed field already makes it certain;
    /// - hidden ∅ field at slot j ≥ ĉ: the stop hazard at ĉ, log P(count = ĉ | count ≥ ĉ, condition).
    ///   At j = ĉ it is the field's own decision. At j > ĉ the ∅ follows with certainty from the
    ///   stop at ĉ, so its probability along the chain is hazard(ĉ) · 1: it carries the score of the
    ///   decision it follows from and never outranks the ∅ at ĉ (field order breaks the tie);
    /// - revealed positive field: its held-row leave-one-out log P(v_f | every other revealed field).
    ///
    /// NECESSARY ADAPTATION (a set of facts of unknown size): S2 ranks tokens inside its active
    /// block and leaves padding unsupervised (A.1, Algorithm 3), so its confidences never compare
    /// a real token with padding. Here every field below the stop bound is a candidate, and the
    /// plain marginal of a ∅ at slot j is P(count ≤ j), near 1 in the far tail: those fields took
    /// 100–107 of ~107 places on calls 1–10 (r15). Scoring a ∅ by its stop hazard keeps the
    /// candidate set (every non-implied hidden field) and only changes the order.
    pub fn scores(&self, condition: &[ChainEvidence], proposal: &ChainSample, held: &HeldRows) -> CallScores {
        let call = self.without_autodiff();
        let (documents, slots, _) = call.dims();
        let pass_phase = phase("chain_scores_pass", &call);
        let pass = call.pass(condition, condition);
        let law = host(log_count_law(&pass.inputs, &pass.forward));
        let log_z = host(pass.forward.log_evidence.clone());
        drop(pass_phase);
        // The stop hazard log P(count = c | count ≥ c, condition) per document at c = 0..=slots.
        let hazard: Vec<Vec<f64>> = (0..documents).map(|document| {
            let law = &law[document * (slots + 1)..(document + 1) * (slots + 1)];
            (0..=slots).map(|c| law[c] - log_sum(law[c..].iter().copied())).collect()
        }).collect();
        let mut confidence: Vec<Vec<[Option<f64>; CHAIN_FIELDS]>> = call.counts.iter().map(|&n| vec![[None; CHAIN_FIELDS]; n]).collect();
        let mut remask = confidence.clone();
        let index = |values: &[ChainDocument]| int(values.iter().enumerate().flat_map(|(_, document)| {
            (0..slots).map(move |k| (document.row * self.queries + document.slots[k.min(document.slots.len() - 1)]) as i32)
        }).collect(), [documents * slots], &call.gates.device());
        let rows = index(&call.documents);
        for field in 0..CHAIN_FIELDS {
            let _field_phase = phase("chain_scores_field", &call);
            let classes = call.potentials[field].dims()[2];
            let event = call.event_potential(call.potentials[field].clone(), condition, condition, field);
            let mass = host(call.value_mass(call.without_leaf(&pass, field), call.potentials[field].clone(), event, field));
            for (document, sample) in proposal.documents.iter().enumerate() {
                for slot in 0..call.counts[document] {
                    if condition[document].fields[slot][field] != FieldEvidence::Hidden { continue; }
                    confidence[document][slot][field] = Some(if slot < sample.count {
                        mass[(document * slots + slot) * classes + sample.facts[slot][field]] - log_z[document]
                    } else {
                        hazard[document][sample.count]
                    });
                }
            }
            // Held-row leave-one-out of revealed predicted fields.
            let wanted: Vec<Vec<Option<Vec<usize>>>> = condition.iter().enumerate().map(|(document, evidence)|
                evidence.fields.iter().enumerate().map(|(slot, fields)| match &fields[field] {
                    FieldEvidence::Values(values) if held.held[document][slot][field] => Some(values.clone()),
                    _ => None,
                }).collect()).collect();
            if wanted.iter().flatten().all(Option::is_none) { continue; }
            let _held_phase = phase("chain_scores_held_leave_one_out", &call);
            let rows_tensor = if field == RELATION { held.relation.clone() } else { held.endpoints[field - 1].clone() };
            let potential = rows_tensor.detach().inner().reshape([self.rows * self.queries, classes]).select(0, rows.clone())
                .reshape([documents, slots, classes]) / self.temperature as f64;
            let scores = call.leave_one_out(&pass, condition, condition, field, potential, &wanted, true);
            for (document, per_slot) in scores.into_iter().enumerate() {
                for (slot, score) in per_slot.into_iter().enumerate().take(call.counts[document]) {
                    if score.is_some() { remask[document][slot][field] = score; }
                }
            }
        }
        CallScores { confidence, remask }
    }

    /// r_f of a revealed ∅ (plan §A4 step 5): per document, the stop hazard at its slot e,
    /// log P(count = e | count ≥ e, condition), for the revealed ∅ field `fields[d]`: the same
    /// form as a hidden ∅'s confidence in `scores` (conditional on its slot being reached), so one
    /// ranking compares it with the other fields. `condition` holds every other revealed field: the
    /// field's own stop bound is removed and the next-lowest revealed ∅ still bounds. The field is
    /// revealed in the state, so no soft evidence weighs it (its κλ log m row and its own ∅ factor
    /// drop out, as for a revealed positive value in `scores`); hidden in the evidence, its leaf
    /// then sums to one in every state, so its held ψ row and this call's row give the same value.
    pub fn revealed_empty(&self, condition: &[ChainEvidence], fields: &[FieldRef]) -> Vec<f64> {
        let mut call = self.without_autodiff();
        let (documents, slots, _) = call.dims();
        assert_eq!(fields.len(), documents, "one revealed ∅ per chain document");
        let device = call.gates.device();
        if let Some(virtual_evidence) = call.virtual_evidence.as_mut() {
            let own = |field: usize| boolean((0..documents * slots)
                .map(|flat| fields[flat / slots] == FieldRef { slot: flat % slots, field }).collect(), [documents, slots, 1], &device);
            for field in 0..CHAIN_FIELDS {
                let dims = virtual_evidence.values[field].dims();
                virtual_evidence.values[field] = virtual_evidence.values[field].clone().mask_fill(own(field).expand(dims), 0.0);
            }
            let end = boolean((0..documents * slots * CHAIN_FIELDS).map(|flat| {
                let (document, slot, field) = (flat / (slots * CHAIN_FIELDS), flat / CHAIN_FIELDS % slots, flat % CHAIN_FIELDS);
                fields[document] == FieldRef { slot, field }
            }).collect(), [documents, slots, CHAIN_FIELDS], &device);
            virtual_evidence.end = virtual_evidence.end.clone().mask_fill(end, 0.0);
        }
        let intrinsic = call.intrinsic();
        let inputs = call.inputs(condition, condition);
        let law = host(log_count_law(&inputs, &forward(&inputs, &intrinsic, &call.transfer(&intrinsic), false)));
        fields.iter().enumerate().map(|(document, field)| {
            assert!(field.slot < call.counts[document], "the revealed ∅ lies inside the document");
            let law = &law[document * (slots + 1)..(document + 1) * (slots + 1)];
            law[field.slot] - log_sum(law[field.slot..].iter().copied())
        }).collect()
    }

    pub fn dependence(&self, condition: &[ChainEvidence], proposal: &ChainSample, candidates: &[Vec<FieldRef>]) -> Vec<Vec<f64>> {
        let call = self.without_autodiff();
        let documents = call.documents.len();
        assert_eq!(candidates.len(), documents);
        let base_phase = phase("chain_dependence_base_pass", &call);
        let base = call.pass(condition, condition);
        let base_law = host(log_count_law(&base.inputs, &base.forward));
        let base_z = host(base.forward.log_evidence.clone());
        drop(base_phase);
        let slots = call.dims().1;
        // e_C: every candidate fixed to its proposal value; EMPTY candidates stop the chain.
        // `skip` leaves one EMPTY candidate out of the stop bound.
        let fixed = |document: usize, skip: Option<FieldRef>| -> ChainEvidence {
            let mut evidence = condition[document].clone();
            let sample = &proposal.documents[document];
            for candidate in &candidates[document] {
                if candidate.slot < sample.count {
                    evidence.fields[candidate.slot][candidate.field] = FieldEvidence::Values(vec![sample.facts[candidate.slot][candidate.field]]);
                } else if skip != Some(*candidate) {
                    evidence.stopped_by = Some(evidence.stopped_by.map_or(candidate.slot, |s| s.min(candidate.slot)));
                }
            }
            evidence
        };
        let all: Vec<ChainEvidence> = (0..documents).map(|document| fixed(document, None)).collect();
        let all_phase = phase("chain_dependence_joint_pass", &call);
        let pass = call.pass(&all, condition);
        let all_z = host(pass.forward.log_evidence.clone());
        // An EMPTY candidate only bounds the stop of e_C, and the forward's stop masses do not depend
        // on that bound: ℓ(e_C without the EMPTY at e) sums the same stop terms (mass before END times
        // the END factor) over the boundaries the remaining evidence allows. No candidate needs a pass.
        let stops = host(Tensor::<1>::stack::<2>(pass.forward.stops.clone(), 1));
        let soft_end = host(pass.inputs.soft_end.clone());
        drop(all_phase);
        let mut positive: Vec<std::collections::HashMap<FieldRef, f64>> = vec![Default::default(); documents];
        for field in 0..CHAIN_FIELDS {
            let _field_phase = phase("chain_dependence_field", &call);
            let classes = call.potentials[field].dims()[2];
            let wanted: Vec<Vec<Option<Vec<usize>>>> = (0..documents).map(|document| {
                let sample = &proposal.documents[document];
                (0..slots).map(|slot| candidates[document].iter().any(|c| c.slot == slot && c.field == field && slot < sample.count)
                    .then(|| vec![sample.facts[slot][field]])).collect()
            }).collect();
            if wanted.iter().flatten().all(Option::is_none) { continue; }
            let scores = call.leave_one_out(&pass, &all, condition, field, call.potentials[field].clone(), &wanted, false);
            let mass_base = host(call.value_mass(call.without_leaf(&base, field), call.potentials[field].clone(),
                call.event_potential(call.potentials[field].clone(), condition, condition, field), field));
            for document in 0..documents {
                for slot in 0..slots {
                    if let Some(loo) = scores[document][slot] {
                        let value = proposal.documents[document].facts[slot][field];
                        let alone = mass_base[(document * slots + slot) * classes + value] - base_z[document];
                        positive[document].insert(FieldRef { slot, field }, (loo - alone).abs());
                    }
                }
            }
        }
        (0..documents).map(|document| candidates[document].iter().map(|candidate| {
            if let Some(&delta) = positive[document].get(candidate) { return delta; }
            // EMPTY candidate at slot e: log P(count ≤ e | others) against log P(count ≤ e | K).
            // Another EMPTY candidate at a slot ≤ e keeps the bound, so ℓ(C ∖ {i}) = ℓ(C) and
            // δ_i = −log P(count ≤ e | K).
            let others = fixed(document, Some(*candidate));
            let rest = log_sum((0..=slots).filter(|&c| !end_blocked(&others, call.counts[document], c, None))
                .map(|c| stops[document * (slots + 1) + c] + soft_end[document * (slots + 1) + c]));
            let with = all_z[document] - rest;
            let alone = log_sum((0..=candidate.slot).map(|c| base_law[document * (slots + 1) + c]));
            (with - alone).abs()
        }).collect()).collect()
    }
}
