//! Exact queries on one call of the chain circuit, on the plain device: marginals with the
//! stop law, joint draws (forward filtering, backward sampling), the confidence c_i,
//! the held-row leave-one-out r_f and the Eq. (12) dependence δ. Leave-one-out
//! quantities for every position come from one forward–backward pass: α_p ∘ β_p is
//! the state weight of position p with its own leaf removed (plan §A1.5).
//!
//! With supplied mentions (plan §A1.6) every slot is a program of one row per document whose
//! subject and object (start, end) pairs each run over the mentions, Σ_m D(start_m) W D(end_m).
//! A pair is then one position: its messages are the program's segment boundaries (α at the
//! pair's entry, β after it), each mention's mass is Σ_{z,z′} α(z) g_z(start_m) W(z,z′)
//! g_{z′}(end_m) β(z′), an endpoint's mass sums the mentions with its value, and a draw takes
//! the mention jointly with the states around it.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;

use crate::chain_circuit::*;
use crate::chain_kernels::{ChainInputs, Forward, Gated, Intrinsic, Layout, Transfer, backward, finite_shift, forward, log_product, renormalise, safe_log};
use crate::plan::{boolean, int};

/// One field's leave-one-out law (`ChainCall::left_out`): host log masses `[Dd,Qm,V]` and, per
/// flagged (document, slot), (log stopped mass, log P(other evidence)).
struct LeftOut { mass: Vec<f64>, classes: usize, slots: usize, parts: Vec<Vec<Option<(f64, f64)>>> }
impl LeftOut {
    fn log_mass(&self, document: usize, slot: usize, value: usize) -> f64 { self.mass[(document * self.slots + slot) * self.classes + value] }
}

/// One forward–backward pass under an evidence (soft evidence from its condition). The
/// backward sweep runs the first time β is read: a draw needs only the forward messages.
pub(crate) struct Pass {
    pub inputs: ChainInputs,
    pub intrinsic: Intrinsic,
    pub forward: Forward,
    beta: std::cell::OnceCell<Vec<Vec<(Tensor<2>, Tensor<1>)>>>,
    pub transfer: Transfer,
    /// The evidence's supplied mention pairs per document, `None` for plain evidence.
    pub mentions: Option<Vec<Vec<[usize; 2]>>>,
}

impl Pass {
    /// β per position (`chain_kernels::Backward::beta`).
    fn beta(&self) -> &[Vec<(Tensor<2>, Tensor<1>)>] {
        self.beta.get_or_init(|| backward(&self.inputs, &self.intrinsic, &self.transfer, &self.forward, None).beta)
    }
}

/// The pass of one call under one condition (`ChainCall::condition_pass`), read by the call's
/// joint draw, its scores and its dependence base: all three condition on the same revealed
/// fields of the same circuit, so one pass serves them.
pub struct ConditionPass { condition: Vec<ChainEvidence>, pass: Pass }

/// The supplied mention pairs of each document, or `None` when no document has them.
fn supplied(evidence: &[ChainEvidence]) -> Option<Vec<Vec<[usize; 2]>>> {
    let with = evidence.iter().filter(|evidence| evidence.supplied_mentions.is_some()).count();
    if with == 0 { return None; }
    assert_eq!(with, evidence.len(), "a query takes supplied mentions on every document or on none");
    Some(evidence.iter().map(|evidence| evidence.supplied_mentions.clone().expect("supplied mentions")).collect())
}

/// The longest mention list, the mention axis M of pair tensors.
fn mention_width(mentions: &[Vec<[usize; 2]>]) -> usize { mentions.iter().map(Vec::len).max().unwrap_or(0).max(1) }

/// The kept message of every slot at `position` `[Dd,Qm,S]` with its log scale `[Dd,Qm]`.
fn stacked(list: &[Vec<(Tensor<2>, Tensor<1>)>], position: usize) -> (Tensor<3>, Tensor<2>) {
    let messages: Vec<Tensor<2>> = list.iter().map(|slot| slot[position].0.clone()).collect();
    let scales: Vec<Tensor<1>> = list.iter().map(|slot| slot[position].1.clone()).collect();
    (Tensor::<2>::stack::<3>(messages, 1), Tensor::<1>::stack::<2>(scales, 1))
}

/// Mention masses `[Dd,Qm,M]` summed by the value of their endpoint `side` (0 start, 1 end),
/// log `[Dd,Qm,classes]`; −∞ at values no mention has.
fn by_value(masses: Tensor<3>, mentions: &[Vec<[usize; 2]>], side: usize, classes: usize) -> Tensor<3> {
    let [documents, slots, width] = masses.dims();
    let device = masses.device();
    let shift = finite_shift(masses.clone().max_dim(2));
    let target = int((0..documents * slots * width).map(|flat| {
        let (document, mention) = (flat / (slots * width), flat % width);
        (flat / width * classes + mentions[document].get(mention).map_or(0, |pair| pair[side])) as i32
    }).collect(), [documents * slots * width], &device);
    let weights = (masses - shift.clone().expand([documents, slots, width])).exp().reshape([documents * slots * width]);
    let summed = Tensor::<1>::zeros([documents * slots * classes], &device).select_assign(0, target, weights, IndexingUpdateOp::Add);
    safe_log(summed.reshape([documents, slots, classes])) + shift.expand([documents, slots, classes])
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
        Pass { inputs, intrinsic, forward, beta: std::cell::OnceCell::new(), transfer, mentions: supplied(evidence) }
    }

    /// The pass of this call under `condition`, for `sample`, `scores` and `dependence`.
    pub fn condition_pass(&self, condition: &[ChainEvidence]) -> ConditionPass {
        ConditionPass { condition: condition.to_vec(), pass: self.without_autodiff().pass(condition, condition) }
    }

    /// log of α_p ∘ β_p with scales at kept position `position` of every slot `[Dd,Qm,S]`: the
    /// mass of "running at position p in state z, all other evidence", p's own leaf removed.
    fn without_leaf(&self, pass: &Pass, position: usize) -> Tensor<3> {
        let (documents, slots, states) = self.dims();
        let (alpha, alpha_scale) = stacked(&pass.forward.alpha, position);
        let (beta, beta_scale) = stacked(pass.beta(), position);
        safe_log(alpha) + safe_log(beta) + (alpha_scale + beta_scale).reshape([documents, slots, 1]).expand([documents, slots, states])
    }

    /// The gated transitions of every (document, slot) as one batch of Dd·Qm.
    fn slot_gated(&self, inputs: &ChainInputs, transfer: &Transfer) -> Gated {
        let (documents, slots, _) = self.dims();
        let gates = inputs.gates.clone().reshape([documents * slots, self.groups, self.groups]);
        transfer.gated(gates.clone(), transfer.normaliser(gates))
    }

    /// The message at the entry of pair segment `segment` (1 subject, 2 object), after the
    /// transfer from the segment before, at every slot `[Dd,Qm,S]` with its log scale `[Dd,Qm]`.
    fn pair_entry(&self, forward: &Forward, inputs: &ChainInputs, transfer: &Transfer, segment: usize) -> (Tensor<3>, Tensor<2>) {
        let (documents, slots, states) = self.dims();
        let (before, scale) = stacked(&forward.alpha, segment);
        let moved = self.slot_gated(inputs, transfer).forward(before.reshape([documents * slots, states]), &Layout::own(documents * slots));
        let (x, scale) = renormalise(moved, scale.reshape([documents * slots]));
        (x.reshape([documents, slots, states]), scale.reshape([documents, slots]))
    }

    /// Leaf parts of endpoint `field` at each supplied mention's value: the value weights `event`
    /// `[Dd,Qm,M]`, log π `[Dd,M,S]` and the Eq. (10) normaliser of the ψ row `potential` `[Dd,Qm,S]`.
    fn pair_leaves(&self, mentions: &[Vec<[usize; 2]>], field: usize, potential: Tensor<3>, event: Tensor<3>) -> [Tensor<3>; 3] {
        let (documents, slots, states) = self.dims();
        let classes = potential.dims()[2];
        let width = mention_width(mentions);
        let side = (field + 1) % 2;
        let device = self.gates.device();
        let value = |document: usize, mention: usize| mentions[document].get(mention).map_or(0, |pair| pair[side]);
        let at = int((0..documents * slots * width).map(|flat| value(flat / (slots * width), flat % width) as i32).collect(),
            [documents, slots, width], &device);
        let rows = int((0..documents * width).map(|flat| (flat / width * classes + value(flat / width, flat % width)) as i32).collect(),
            [documents * width], &device);
        let table = self.tables[field].clone().reshape([documents * classes, states]).select(0, rows).reshape([documents, width, states]);
        [event.gather(2, at), table, log_product(potential, self.tables[field].clone())]
    }

    /// log Σ_{z,z′} α(z) g_z(start_m) W(z,z′) g_{z′}(end_m) β(z′) of each supplied mention m in pair
    /// segment `segment` at every slot `[Dd,Qm,M]` (−∞ past a document's list), with α at the
    /// pair's entry and β after it; `sides` give each endpoint's (ψ row, value weights).
    fn mention_masses(&self, pass: &Pass, mentions: &[Vec<[usize; 2]>], segment: usize, sides: [(Tensor<3>, Tensor<3>); 2]) -> Tensor<3> {
        let (documents, slots, states) = self.dims();
        let width = mention_width(mentions);
        let shape = [documents, slots, width, states];
        let leaves: Vec<Tensor<4>> = sides.into_iter().enumerate().map(|(side, (potential, event))| {
            let [score, table, normaliser] = self.pair_leaves(mentions, 2 * segment - 1 + side, potential, event);
            score.reshape([documents, slots, width, 1]).expand(shape) + table.reshape([documents, 1, width, states]).expand(shape)
                - normaliser.reshape([documents, slots, 1, states]).expand(shape)
        }).collect();
        let (alpha, alpha_scale) = self.pair_entry(&pass.forward, &pass.inputs, &pass.transfer, segment);
        let (beta, beta_scale) = stacked(pass.beta(), segment);
        let left = safe_log(alpha).reshape([documents, slots, 1, states]).expand(shape) + leaves[0].clone();
        let left_shift = finite_shift(left.clone().max_dim(3));
        let rows = documents * slots * width;
        let owners: Vec<usize> = (0..rows).map(|row| row / width).collect();
        let layout = Layout::new(&owners, documents * slots, &self.gates.device());
        let moved = self.slot_gated(&pass.inputs, &pass.transfer).forward((left - left_shift.clone()).exp().reshape([rows, states]), &layout)
            .reshape(shape);
        let right = leaves[1].clone() + safe_log(beta).reshape([documents, slots, 1, states]).expand(shape);
        let right_shift = finite_shift(right.clone().max_dim(3));
        let mass = (safe_log((moved * (right - right_shift.clone()).exp()).sum_dim(3)) + left_shift + right_shift).reshape([documents, slots, width]);
        let padding = boolean((0..rows).map(|flat| flat % width >= mentions[flat / (slots * width)].len()).collect(),
            [documents, slots, width], &self.gates.device());
        (mass + (alpha_scale + beta_scale).reshape([documents, slots, 1]).expand([documents, slots, width])).mask_fill(padding, f32::NEG_INFINITY)
    }

    /// log P(x_p = v, all other evidence) `[Dd,Qm,V]` of field f at every slot, with `potential`
    /// the ψ row at p and `event` its value weights. With supplied mentions an endpoint's mass sums
    /// its pair's mentions with that value, the pair's other endpoint weighed by `evidence` under
    /// `condition`; the relation keeps its own position (kept position 0 of a pair program).
    fn field_mass(&self, pass: &Pass, evidence: &[ChainEvidence], condition: &[ChainEvidence], field: usize,
        potential: Tensor<3>, event: Tensor<3>) -> Tensor<3> {
        let Some(mentions) = pass.mentions.as_ref().filter(|_| field != RELATION) else {
            return self.value_mass(self.without_leaf(pass, field), potential, event, field);
        };
        let classes = potential.dims()[2];
        let (segment, side) = ((field + 1) / 2, (field + 1) % 2);
        let partner = if side == 0 { field + 1 } else { field - 1 };
        let other = (self.potentials[partner].clone(), self.event_potential(self.potentials[partner].clone(), evidence, condition, partner));
        let sides = if side == 0 { [(potential, event), other] } else { [other, (potential, event)] };
        by_value(self.mention_masses(pass, mentions, segment, sides), mentions, side, classes)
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
            let joint = call.field_mass(&pass, condition, condition, field, call.potentials[field].clone(), event);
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

    /// A joint draw of every document under the pass's condition.
    pub fn sample(&self, pass: &ConditionPass, uniforms: &ChainUniforms) -> ChainSample {
        let call = self.without_autodiff();
        let (documents, slots, states) = call.dims();
        assert_eq!(uniforms.documents.len(), documents);
        let ConditionPass { condition, pass } = pass;
        let mentions = pass.mentions.clone();
        let (inputs, transfer, forward) = (&pass.inputs, &pass.transfer, &pass.forward);
        let count_law = host(log_count_law(inputs, forward));
        // Kept messages per slot: five positions of a plain slot, three segment boundaries of a pair program.
        let kept = forward.alpha[0].len();
        assert!(forward.alpha.iter().all(|slot| slot.len() == kept), "per-position messages exist only for plain evidence and supplied mentions");
        let alpha = host(Tensor::<2>::stack::<3>(forward.alpha.iter().flatten().map(|(x, _)| x.clone()).collect(), 1));
        let message = |document: usize, slot: usize, position: usize, z: usize| alpha[((document * slots + slot) * kept + position) * states + z];
        let out = host(Tensor::<2>::stack::<3>(forward.out.iter().map(|(x, _)| x.clone()).collect(), 1));
        let leaves: Vec<Vec<f64>> = inputs.leaves.iter().map(|leaf| host(leaf.clone())).collect();
        // Gated stop and continue logs at boundaries 1..=Qm `[Dd,Qm,S]`, one host read each.
        let (stop_logs, cont_logs): (Vec<Tensor<2>>, Vec<Tensor<2>>) = (1..=slots).map(|boundary| inputs.stop(&pass.intrinsic, boundary)).unzip();
        let (stop_logs, cont_logs) = (host(Tensor::<2>::stack::<3>(stop_logs, 1)), host(Tensor::<2>::stack::<3>(cont_logs, 1)));
        let at_boundary = |logs: &[f64], document: usize, boundary: usize, z: usize| logs[(document * slots + boundary - 1) * states + z];
        let groups = call.groups;
        let width = states / groups;
        let weights = host(call.log_transition.clone().exp());
        let gates = host(call.gates.clone());
        let normalisers = host(transfer.normaliser(call.gates.clone().reshape([documents * slots, groups, groups])));
        let gated = |document: usize, slot: usize, from: usize, to: usize| {
            weights[from * states + to] * gates[((document * slots + slot) * groups + from / width) * groups + to / width]
                / normalisers[(document * slots + slot) * states + from]
        };
        // Supplied mentions: per pair segment its entry message `[Dd,Qm,S]` and, per endpoint, the
        // leaf parts at the mentions' values (value weights `[Dd,Qm,M]`, log π `[Dd,M,S]`, normaliser `[Dd,Qm,S]`).
        let mention_axis = mentions.as_deref().map_or(1, mention_width);
        let pairs: Option<Vec<(Vec<f64>, [[Vec<f64>; 3]; 2])>> = mentions.as_ref().map(|mentions| (1..=2).map(|segment| {
            let entry = host(call.pair_entry(forward, inputs, transfer, segment).0);
            let sides = [0, 1].map(|side| {
                let field = 2 * segment - 1 + side;
                let event = call.event_potential(call.potentials[field].clone(), condition, condition, field);
                call.pair_leaves(mentions, field, call.potentials[field].clone(), event).map(host)
            });
            (entry, sides)
        }).collect());
        // (mention, state before the pair's first leaf) of pair segment `segment` given the state
        // after its second leaf: ∝ α(z) g_z(start_m) W(z, z′) g_{z′}(end_m).
        let pair_draw = |document: usize, slot: usize, segment: usize, next: usize, u_mention: f64, u_state: f64| -> (usize, usize) {
            let (entry, [first, second]) = &pairs.as_ref().expect("pair draws need supplied mentions")[segment - 1];
            let at = document * slots + slot;
            let column: Vec<f64> = (0..states).map(|z| entry[at * states + z].ln() + gated(document, slot, z, next).ln() - first[2][at * states + z]).collect();
            let start = |mention: usize, z: usize| column[z] + first[1][(document * mention_axis + mention) * states + z];
            let count = mentions.as_ref().map_or(0, |mentions| mentions[document].len());
            let weights: Vec<f64> = (0..count).map(|mention| first[0][at * mention_axis + mention] + log_sum((0..states).map(|z| start(mention, z)))
                + second[0][at * mention_axis + mention] + second[1][(document * mention_axis + mention) * states + next]
                - second[2][at * states + next]).collect();
            let mention = categorical(&weights, u_mention);
            (mention, categorical(&(0..states).map(|z| start(mention, z)).collect::<Vec<_>>(), u_state))
        };
        // Backward sampling of the count and, slot by slot from the last, of every position's state.
        let mut chosen = vec![vec![0usize; 5 * slots]; documents];
        let mut picked = vec![vec![[0usize; 2]; slots]; documents];
        let mut counts = vec![0usize; documents];
        for document in 0..documents {
            let u = &uniforms.documents[document];
            assert!(u.len() >= ChainUniforms::per_document(call.counts[document]));
            let count = categorical(&count_law[document * (slots + 1)..(document + 1) * (slots + 1)], u[0]);
            counts[document] = count;
            if count == 0 { continue; }
            let after = |slot: usize, z: usize| out[(document * slots + slot) * states + z].ln();
            let mut state = categorical(&(0..states).map(|z| after(count - 1, z) + at_boundary(&stop_logs, document, count, z))
                .collect::<Vec<_>>(), u[5 * count]);
            for slot in (0..count).rev() {
                let position_uniform = |position: usize| u[1 + 5 * slot + position];
                chosen[document][5 * slot + 4] = state;
                if pairs.is_some() {
                    let value_uniform = |field: usize| u[1 + 5 * slots + 5 * slot + field];
                    let before = |position: usize, next: usize| -> Vec<f64> {
                        (0..states).map(|z| message(document, slot, position, z).ln() + gated(document, slot, z, next).ln()).collect()
                    };
                    let (object, z3) = pair_draw(document, slot, 2, state, value_uniform(3), position_uniform(3));
                    let z2 = categorical(&before(2, z3), position_uniform(2));
                    let (subject, z1) = pair_draw(document, slot, 1, z2, value_uniform(1), position_uniform(1));
                    state = categorical(&before(1, z1), position_uniform(0));
                    [chosen[document][5 * slot + 1], chosen[document][5 * slot + 2], chosen[document][5 * slot + 3]] = [z1, z2, z3];
                    picked[document][slot] = [subject, object];
                } else {
                    for position in (0..4).rev() {
                        let weights: Vec<f64> = (0..states).map(|z| message(document, slot, position, z).ln()
                            + leaves[position][(document * slots + slot) * states + z] + gated(document, slot, z, state).ln()).collect();
                        state = categorical(&weights, position_uniform(position));
                        chosen[document][5 * slot + position] = state;
                    }
                }
                chosen[document][5 * slot] = state;
                if slot > 0 {
                    state = categorical(&(0..states).map(|z| after(slot - 1, z) + at_boundary(&cont_logs, document, slot, z)
                        + gated(document, slot, z, state).ln()).collect::<Vec<_>>(), u[5 * slot]);
                }
            }
        }
        // Values given states: g_z(v) restricted to the evidence, with soft evidence; with supplied
        // mentions the endpoints are the drawn mentions'.
        let mut facts: Vec<Vec<[usize; CHAIN_FIELDS]>> = counts.iter().map(|&count| vec![[0; CHAIN_FIELDS]; count]).collect();
        let device = call.gates.device();
        for field in 0..if mentions.is_some() { 1 } else { CHAIN_FIELDS } {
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
        if let Some(mentions) = &mentions {
            for (document, facts) in facts.iter_mut().enumerate() {
                for (slot, fact) in facts.iter_mut().enumerate() {
                    let [subject, object] = picked[document][slot];
                    [fact[1], fact[2]] = mentions[document][subject];
                    [fact[3], fact[4]] = mentions[document][object];
                }
            }
        }
        ChainSample { documents: counts.into_iter().zip(facts).map(|(count, facts)| DocumentSample { count, facts }).collect() }
    }

    /// The leave-one-out law of one field at every (document, slot) flagged by `at`, with
    /// `potential` the ψ row used at p (current or held): log P(x_p = v, running, other evidence)
    /// for every v, and per flagged slot (log P(slot p not reached, other evidence), log P(other
    /// evidence)). With `revealed` p is revealed in the condition: no soft evidence weighs p, and
    /// slot p's own EMPTY factor leaves the stopped part. Otherwise the condition's soft evidence
    /// weighs p, so "p hidden" carries its soft leaf Σ_v g(v) e^{u(v)}.
    fn left_out(&self, pass: &Pass, evidence: &[ChainEvidence], condition: &[ChainEvidence], field: usize,
        potential: Tensor<3>, at: impl Fn(usize, usize) -> bool, revealed: bool) -> LeftOut {
        let (documents, slots, _) = self.dims();
        let classes = potential.dims()[2];
        let mut event = potential.clone();
        if let Some(virtual_evidence) = &self.virtual_evidence {
            let (fixed, _) = self.field_masks(condition, field);
            event = event + virtual_evidence.values[field].clone().mask_fill(fixed.expand([documents, slots, classes]), 0.0);
        }
        let mass = host(self.field_mass(pass, evidence, condition, field, potential, event));
        let stops = host(Tensor::<1>::stack::<2>(pass.forward.stops.clone(), 1));
        let soft_end = host(pass.inputs.soft_end.clone());
        let slot_end = self.virtual_evidence.as_ref().map(|v| host(v.end.clone()));
        let parts = (0..documents).map(|document| (0..slots).map(|slot| {
            if !at(document, slot) { return None; }
            let running = log_sum((0..classes).map(|v| mass[(document * slots + slot) * classes + v]));
            let except = Some(FieldRef { slot, field });
            let stopped = log_sum((0..=slot).filter(|&c| !end_blocked(&evidence[document], self.counts[document], c, except))
                .map(|c| {
                    let own = match (&slot_end, revealed) { (Some(end), true) => end[(document * slots + slot) * CHAIN_FIELDS + field], _ => 0.0 };
                    stops[document * (slots + 1) + c] + soft_end[document * (slots + 1) + c] - own
                }));
            Some((stopped, log_sum([running, stopped].into_iter())))
        }).collect()).collect();
        LeftOut { mass, classes, slots, parts }
    }

    /// log P(x_p ∈ wanted(p) | other evidence) for every (document, slot) of one field (`left_out`).
    fn leave_one_out(&self, pass: &Pass, evidence: &[ChainEvidence], condition: &[ChainEvidence], field: usize,
        potential: Tensor<3>, wanted: &[Vec<Option<Vec<usize>>>], revealed: bool) -> Vec<Vec<Option<f64>>> {
        let slots = self.dims().1;
        let law = self.left_out(pass, evidence, condition, field, potential,
            |document, slot| wanted[document].get(slot).is_some_and(Option::is_some), revealed);
        wanted.iter().enumerate().map(|(document, wanted)| (0..slots).map(|slot| {
            let values = wanted.get(slot)?.as_ref()?;
            let (_, denominator) = law.parts[document][slot]?;
            Some(log_sum(values.iter().map(|&v| law.log_mass(document, slot, v))) - denominator)
        }).collect()).collect()
    }

    /// The soft-mask law of re-masked fields of one field index (S1 Algorithm 2 line 6: sm reads
    /// this call's p): at every chain (document, slot) flagged in `at`, the field's leave-one-out
    /// law given every other revealed field, on its held ψ row (the row r_f scores; the current
    /// row has seen the value), at this call's temperature. As `FieldMarginals` rows: `relation`
    /// or `endpoints[field − 1]` holds P(x_p = v, running | others) and `empty` P(slot not reached
    /// | others) at the flagged slots; every other entry is zero.
    pub fn left_out_marginals(&self, condition: &[ChainEvidence], field: usize, at: &[Vec<bool>], held: &HeldRows) -> FieldMarginals {
        let call = self.without_autodiff();
        let (documents, slots, _) = call.dims();
        let pass = call.pass(condition, condition);
        let potential = call.held_potential(held, field);
        let classes = potential.dims()[2];
        let law = call.left_out(&pass, condition, condition, field, potential, |document, slot| at[document].get(slot).copied().unwrap_or(false), true);
        let (mut rows, mut empty) = (vec![0.0f32; documents * slots * classes], vec![0.0f32; documents * slots]);
        for (document, parts) in law.parts.iter().enumerate() {
            for (slot, part) in parts.iter().enumerate() {
                let Some((stopped, denominator)) = *part else { continue };
                for v in 0..classes { rows[(document * slots + slot) * classes + v] = (law.log_mass(document, slot, v) - denominator).exp() as f32; }
                empty[document * slots + slot] = (stopped - denominator).exp() as f32;
            }
        }
        let device = call.gates.device();
        let rows = call.to_rows(crate::plan::float(rows, [documents, slots, classes], &device));
        let empty = call.to_rows(crate::plan::float(empty, [documents, slots, 1], &device)).reshape([self.rows, self.queries]);
        let zeros = |f: usize| Tensor::<3>::zeros([self.rows, self.queries, self.potentials[f].dims()[2]], &device);
        FieldMarginals {
            relation: if field == RELATION { rows.clone() } else { zeros(RELATION) },
            endpoints: std::array::from_fn(|endpoint| if endpoint + 1 == field { rows.clone() } else { zeros(endpoint + 1) }),
            empty, stop: Tensor::zeros([documents, slots + 1], &device), log_evidence: Tensor::zeros([documents], &device),
        }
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
    pub fn scores(&self, pass: &ConditionPass, proposal: &ChainSample, held: &HeldRows) -> CallScores {
        let call = self.without_autodiff();
        let (documents, slots, _) = call.dims();
        let ConditionPass { condition, pass } = pass;
        let pass_phase = phase("chain_scores_pass", &call);
        pass.beta();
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
        for field in 0..CHAIN_FIELDS {
            let _field_phase = phase("chain_scores_field", &call);
            let classes = call.potentials[field].dims()[2];
            let event = call.event_potential(call.potentials[field].clone(), condition, condition, field);
            let mass = host(call.field_mass(&pass, condition, condition, field, call.potentials[field].clone(), event));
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
            let potential = call.held_potential(held, field);
            let scores = call.leave_one_out(&pass, condition, condition, field, potential, &wanted, true);
            for (document, per_slot) in scores.into_iter().enumerate() {
                for (slot, score) in per_slot.into_iter().enumerate().take(call.counts[document]) {
                    if score.is_some() { remask[document][slot][field] = score; }
                }
            }
        }
        CallScores { confidence, remask }
    }

    /// One field's held log ψ / γ rows gathered to the chain's documents `[Dd,Qm,V]`.
    fn held_potential(&self, held: &HeldRows, field: usize) -> Tensor<3> {
        let (documents, slots, _) = self.dims();
        let classes = self.potentials[field].dims()[2];
        let rows = int(self.documents.iter().flat_map(|document| (0..slots)
            .map(move |k| (document.row * self.queries + document.slots[k.min(document.slots.len() - 1)]) as i32)).collect(),
            [documents * slots], &self.gates.device());
        let rows_tensor = if field == RELATION { held.relation.clone() } else { held.endpoints[field - 1].clone() };
        rows_tensor.detach().inner().reshape([self.rows * self.queries, classes]).select(0, rows)
            .reshape([documents, slots, classes]) / self.temperature as f64
    }

    /// r_f of a revealed ∅ (plan §A4 step 5): per document, the stop hazard at its slot e,
    /// log P(count = e | count ≥ e, condition), for the revealed ∅ field `fields[d]` on the circuit
    /// with the field's held ψ row: the same form as a hidden ∅'s confidence in `scores`
    /// (conditional on its slot being reached), so one ranking compares it with the other fields.
    /// `condition` holds every other revealed field: the field's own stop bound is removed and the
    /// next-lowest revealed ∅ still bounds. The field is revealed in the state, so no soft evidence
    /// weighs it (its κλ log m row and its own ∅ factor drop out, as for a revealed positive value
    /// in `scores`). Hidden in the evidence, its leaf sums to one in every state on a plain chain;
    /// in a supplied-mention pair its row weighs the mentions, so the held row enters there.
    pub fn revealed_empty(&self, condition: &[ChainEvidence], fields: &[FieldRef], held: &HeldRows) -> Vec<f64> {
        let mut call = self.without_autodiff();
        let (documents, slots, _) = call.dims();
        assert_eq!(fields.len(), documents, "one revealed ∅ per chain document");
        let device = call.gates.device();
        let own = |field: usize| boolean((0..documents * slots)
            .map(|flat| fields[flat / slots] == FieldRef { slot: flat % slots, field }).collect(), [documents, slots, 1], &device);
        for field in 0..CHAIN_FIELDS {
            let dims = call.potentials[field].dims();
            call.potentials[field] = call.potentials[field].clone().mask_where(own(field).expand(dims), call.held_potential(held, field));
        }
        if let Some(virtual_evidence) = call.virtual_evidence.as_mut() {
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

    /// δ of each candidate given the base pass's condition (the kept revealed set).
    pub fn dependence(&self, base: &ConditionPass, proposal: &ChainSample, candidates: &[Vec<FieldRef>]) -> Vec<Vec<f64>> {
        let call = self.without_autodiff();
        let documents = call.documents.len();
        assert_eq!(candidates.len(), documents);
        let ConditionPass { condition, pass: base } = base;
        let base_phase = phase("chain_dependence_base_pass", &call);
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
            let mass_base = host(call.field_mass(&base, condition, condition, field, call.potentials[field].clone(),
                call.event_potential(call.potentials[field].clone(), condition, condition, field)));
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
