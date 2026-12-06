//! The likelihood queries of the chain (ℓ(e), the event NLL and the Eq. (9) flows) as one
//! custom autodiff operation. Its inputs are the call's head outputs, normalized byte
//! laws, tempered byte sums, gates and soft evidence. Its forward runs one recursion
//! per term on the plain device; autodiff retains the forward messages and forms input
//! derivatives during backward. The Eq. (9) flows keep local normalizers fixed and
//! reach the caller through zero log-ω perturbations.
use std::sync::{Arc, Mutex};

use burn::backend::{Backend, DispatchKindConversion, DispatchTensor, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
        ops::{Backward, NodeGuard, Ops, OpsKind}},
    tensor::FloatTensor};
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{AliasEntry, Boundary, ChainInputs, Differentiate, DocumentFlows, EndpointComplementDerivatives, Forward,
    Intrinsic, Transfer, ValueRows, backward, complement_derivatives, complement_log_masses, endpoint_derivatives, endpoint_log_masses,
    finite_shift, forward, likelihood_forward, log_add, log_scatter, log_total, safe_log};
use crate::chain_log_product::{log_product_derivative, log_product_derivative_with_total, log_product_masses_with_total};
use crate::chain_partial::{paired_slot, sparse_endpoint_masses};
use crate::plan::float;

/// What a likelihood call computes: Σ_t sign_t ℓ(evidence_t | condition_t) per document.
#[derive(Debug, Clone)]
struct Term { evidence: Vec<ChainEvidence>, condition: Vec<ChainEvidence>, sign: f32 }

/// The host part of one likelihood call: the call's layout and its terms.
#[derive(Debug)]
pub(crate) struct Likelihood {
    documents: Vec<ChainDocument>,
    counts: Vec<usize>,
    no_relation:usize,
    groups: usize,
    rows: usize,
    queries: usize,
    temperature: f32,
    virtual_evidence: bool,
    byte_sums: bool,
    role_log_transitions: bool,
    endpoint_order: Option<EndpointOrder>,
    terms: Vec<Term>,
    /// ψ of fields revealed in each term's condition carry no gradient (S2 A.1).
    masked: bool,
    /// The two inputs after the soft evidence are the zero log-ω perturbations of the
    /// condition and joint terms.
    flows: bool,
    shared_condition: Option<Arc<Mutex<SharedCondition>>>,
}

#[derive(Default)]
struct SharedCondition {
    banks: Option<[FieldBank; CHAIN_FIELDS]>,
    value: Option<Tensor<1>>,
    derivatives: Option<InputDerivatives>,
    pass: Option<Forward>,
    #[cfg(test)]
    eager_reference: bool,
}

impl std::fmt::Debug for SharedCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedCondition").finish_non_exhaustive()
    }
}

/// Inputs: potentials ×5, tables ×5, transition/start gates, intrinsic log ρ/W,
/// soft evidence ×5, byte log probabilities ×4, gathered tempered byte sums ×4,
/// the two flow perturbations, and optional role log weights. Absent inputs are `[1]` zeros.
const OMEGA: usize = 12;
const VIRTUAL: usize = 14;
const BYTES: usize = 19;
const BYTE_SUMS: usize = 23;
const FLOWS: usize = 27;
const ROLE_WEIGHTS: usize = 29;
const INPUTS: usize = 30;

/// Packed Eq. (9) flows: log W `[S·S]`, then log ρ `[S]`.
fn packed_flows(states: usize) -> usize { states * states + states }

fn pack(flows: DocumentFlows) -> Tensor<2> {
    let [documents, states, _] = flows.transition.dims();
    Tensor::cat(vec![flows.transition.reshape([documents, states * states]), flows.initial], 1)
}

fn unpack(packed: Tensor<1>, states: usize) -> FlowSet {
    let square = states * states;
    let part = |from: usize, count: usize| packed.clone().slice([from..from + count]);
    FlowSet {
        transition: part(0, square).reshape([states, states]), initial: part(square, states),
    }
}

/// The zero log-ω perturbations of `event_nll_with_flows`: their gradients are the flows.
pub struct EventFlowLeaves { condition: Tensor<1>, joint: Tensor<1>, states: usize }

impl EventFlowLeaves {
    /// Eq. (9) flows from the NLL backward: condition contributes positively, joint negatively.
    pub fn extract(&self, grads: &burn::tensor::Gradients) -> ChainFlows {
        let flow_set = |leaf: &Tensor<1>, sign: f64| {
            let gradient = leaf.grad(grads).map(Tensor::inner)
                .unwrap_or_else(|| Tensor::zeros(leaf.dims(), &leaf.device().inner()));
            unpack(gradient * sign, self.states)
        };
        ChainFlows { positive: flow_set(&self.joint, -1.0), negative: flow_set(&self.condition, 1.0) }
    }
}

/// ∂ log Z per document in each tensor of the call (and the per-document flows).
#[derive(Clone)]
struct InputDerivatives {
    potentials: [Tensor<3>; CHAIN_FIELDS],
    tables: [Tensor<3>; CHAIN_FIELDS],
    gates: Tensor<5>,
    initial_gates: Tensor<2>,
    bytes: [Option<Tensor<4>>; 4],
    byte_sums: [Option<Tensor<3>>; 4],
    virtual_evidence: Option<[Tensor<3>; CHAIN_FIELDS]>,
    flows: Option<Tensor<2>>,
    role_log_transitions: Option<Tensor<4>>,
}

struct FieldDerivatives {
    potential: Tensor<3>,
    table: Tensor<3>,
    soft: Option<Tensor<3>>,
    bytes: Option<Tensor<4>>,
    byte_sum: Option<Tensor<3>>,
}

/// Moves each plain slot's alias-set leaf derivative (`plain_aliases`, the leaf `inputs_with` builds)
/// out of the token-level leaves `[D,Q,S]` into the field's alias-set entries, as a slot program's;
/// returns the slots moved `[D,Q,1]`.
fn plain_alias_rows(evidence: &[ChainEvidence], leaves: &Tensor<3>, field: usize,
    rows: &mut Option<EndpointComplementDerivatives>) -> Option<Tensor<3, Bool>> {
    let [documents, slots, states] = leaves.dims();
    let device = leaves.device();
    let entries = if field == RELATION { Vec::new() } else { plain_aliases(evidence, field) };
    if entries.is_empty() { return None; }
    let flat: Vec<usize> = entries.iter().map(|&(d, slot, _, _)| d * slots + slot).collect();
    let moved = leaves.clone().reshape([documents * slots, states])
        .select(0, crate::plan::int(flat.iter().map(|&at| at as i32).collect(), [flat.len()], &device));
    let owned = entries.iter().map(|&(d, slot, points, except)| (d, slot, points.to_vec(), except)).collect::<Vec<_>>();
    *rows = Some(match rows.take() {
        Some(EndpointComplementDerivatives { mut entries, derivative }) => {
            entries.extend(owned);
            EndpointComplementDerivatives { entries, derivative: Tensor::cat(vec![derivative, moved], 0) }
        }
        None => EndpointComplementDerivatives { entries: owned, derivative: moved },
    });
    let mut replaced = vec![false; documents * slots];
    for &at in &flat { replaced[at] = true; }
    Some(crate::plan::boolean(replaced, [documents, slots, 1], &device))
}

fn endpoint_batches<'a>(rows: &'a EndpointComplementDerivatives, evidence: &[ChainEvidence])
    -> impl Iterator<Item = (bool, Vec<AliasEntry<'a>>, Tensor<2>)> {
    let mut dense = Vec::new();
    let mut sparse = Vec::new();
    for (index, (d, q, points, except)) in rows.entries.iter().enumerate() {
        let structured = !*except && paired_slot(&evidence[*d], *q);
        let batch = if structured { &mut sparse } else { &mut dense };
        batch.push((index, (*d, *q, points.as_slice(), *except)));
    }
    [(false, dense), (true, sparse)].into_iter().filter(|(_, batch)| !batch.is_empty())
        .map(move |(sparse, batch)| {
            let (indices, entries): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
            let derivative = if entries.len() == rows.entries.len() { rows.derivative.clone() } else {
                let at = crate::plan::int(indices.iter().map(|&i| i as i32).collect(), [indices.len()], &rows.derivative.device());
                rows.derivative.clone().select(0, at)
            };
            (sparse, entries, derivative)
        })
}

impl ChainCall {
    /// log Z of one evidence under its condition per document, with the closed-form
    /// derivatives in every tensor of the call. On the plain device.
    fn derivatives(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], masked: bool, flows: bool,
        boundary: Option<Boundary>) -> (Tensor<1>, InputDerivatives) {
        let intrinsic = self.intrinsic();
        let transfer = self.transfer(&intrinsic);
        let banks = self.banks(condition);
        self.derivatives_with(evidence, condition, &intrinsic, &transfer, &banks, masked, flows, boundary)
    }

    /// log Z of one evidence under its condition per document, with the closed-form
    /// derivatives in every tensor of the call. On the plain device, reusing caller-supplied
    /// `intrinsic`, `transfer`, and `banks` across terms sharing a condition.
    #[allow(clippy::too_many_arguments)]
    fn derivatives_with(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], intrinsic: &Intrinsic,
        transfer: &Transfer, banks: &[FieldBank; CHAIN_FIELDS], masked: bool, flows: bool,
        boundary: Option<Boundary>) -> (Tensor<1>, InputDerivatives) {
        let (documents, slots, states) = self.dims();
        let device = self.gates.device();
        if slots == 0 {
            assert_eq!(evidence.len(), documents, "one evidence per chain document");
            assert_eq!(condition.len(), documents, "one condition per chain document");
            for document in evidence { assert!(document.fields.is_empty(), "evidence covers zero slots"); }
            let zero = |tensor: &Tensor<3>| Tensor::zeros(tensor.dims(), &device);
            return (Tensor::zeros([documents], &device), InputDerivatives {
                potentials: self.potentials.each_ref().map(zero), tables: self.tables.each_ref().map(zero),
                gates: Tensor::zeros(self.gates.dims(), &device),
                initial_gates: Tensor::zeros(self.initial_gates.dims(), &device),
                bytes: [None, None, None, None],
                byte_sums: [None, None, None, None],
                virtual_evidence: self.virtual_evidence.as_ref().map(|v| v.values.each_ref().map(zero)),
                flows: flows.then(|| Tensor::zeros([documents, packed_flows(states)], &device)),
                role_log_transitions: None,
            });
        }
        let mut inputs = self.inputs_with(evidence, condition, banks, None);
        inputs.boundary = boundary;
        let pass = forward(&inputs, intrinsic, transfer, true);
        let derivatives = self.swept_derivatives(evidence, condition, banks, &inputs, intrinsic, transfer, &pass, masked, flows);
        (pass.log_evidence, derivatives)
    }

    /// `derivatives` from `pass`, the kept forward sweep of `inputs` (this call's inputs of
    /// `evidence` under `condition`, built from `banks`).
    #[allow(clippy::too_many_arguments)]
    fn swept_derivatives(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
        inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, pass: &Forward, masked: bool, flows: bool) -> InputDerivatives {
        let (documents, slots, states) = self.dims();
        let device = self.gates.device();
        let classes: [usize; CHAIN_FIELDS] = std::array::from_fn(|field| self.potentials[field].dims()[2]);
        let swept = backward(inputs, intrinsic, transfer, pass, Some(Differentiate { posterior: false, flows }));
        let derivatives = swept.derivatives.expect("a sweep that differentiates");
        let padded = self.padded();
        let mut values = derivatives.values;
        let mut complements = derivatives.complements;
        let mut endpoint_rows = derivatives.endpoint_complements;
        let mut endpoint_values = derivatives.endpoint_values;
        let mut ordered_endpoints = derivatives.ordered_endpoints;
        let aliases: [Option<Tensor<3, Bool>>; CHAIN_FIELDS] = std::array::from_fn(|field|
            plain_alias_rows(evidence, &derivatives.leaves[field], field, &mut endpoint_rows[field]));
        let field = |field: usize| {
            let bank = &banks[field];
            let classes = classes[field];
            let (event, unit) = self.leaf_event(bank, evidence, field, &padded);
            let token_level = match &aliases[field] { Some(alias) => unit.clone().bool_or(alias.clone()), None => unit.clone() };
            let leaf = derivatives.leaves[field].clone().mask_fill(token_level.expand([documents, slots, states]), 0.0);
            let (event_score, event_table) = log_product_derivative_with_total(
                event, bank.table.clone(), leaf.clone(), inputs.event_totals[field].clone());
            let mut score = event_score;
            let mut table = event_table;
            let mut normaliser = leaf.neg();
            // EMPTY's posterior mass: the derivative in its own potential score, its soft evidence and its
            // relation posterior alike; never scaled by γ (γ enters only through db/da below).
            let empty_mass = (field==RELATION).then(|| {
                let empty=derivatives.empty.clone();
                let mass=empty.clone().sum_dim(2);
                score=score.clone().slice_assign([0..documents,0..slots,self.no_relation..self.no_relation+1],mass.clone());
                let empty_table=empty.clone().sum_dim(1).reshape([documents,1,states]);
                table=table.clone().slice_assign([0..documents,self.no_relation..self.no_relation+1,0..states],empty_table);
                // The reference law (tests only): EMPTY divides by the positive leaves' normaliser.
                if bank.empty_normaliser.is_none() {normaliser=normaliser.clone()-empty;}
                mass
            });
            // Program entries of one value: leaf = score + log π row − normaliser.
            if let Some(ValueRows { entries, derivative }) = values[field].take() {
                let count = entries.len();
                let index = |at: Vec<i32>| crate::plan::int(at, [count], &device);
                let add = burn::tensor::IndexingUpdateOp::Add;
                let score_at = index(entries.iter().map(|&(d, slot, v)| ((d * slots + slot) * classes + v) as i32).collect());
                let table_at = index(entries.iter().map(|&(d, _, v)| (d * classes + v) as i32).collect());
                let normaliser_at = index(entries.iter().map(|&(d, slot, _)| (d * slots + slot) as i32).collect());
                score = score + Tensor::<1>::zeros([documents * slots * classes], &device)
                    .select_assign(0, score_at, derivative.clone().sum_dim(1).reshape([count]), add).reshape([documents, slots, classes]);
                table = table + Tensor::<2>::zeros([documents * classes, states], &device)
                    .select_assign(0, table_at, derivative.clone(), add).reshape([documents, classes, states]);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, normaliser_at, derivative.neg(), add).reshape([documents, slots, states]);
            }
            // Complement entries: leaf = log Σ over their values of ψ π − normaliser. Slot by slot
            // (the entries arrive grouped by slot): padded rows of every slot at once would hold
            // all of a document's entries against every state.
            if let Some(complement) = complements[field].take() {
                let device = bank.potential.device();
                let (mut rows, mut start) = (Vec::new(), 0);
                while start < complement.entries.len() {
                    let slot = complement.entries[start].1;
                    let end = start + complement.entries[start..].iter().take_while(|entry| entry.1 == slot).count();
                    let entries: Vec<(usize, usize, &[usize])> = complement.entries[start..end].iter()
                        .map(|(d, slot, mask)| (*d, *slot, mask.as_slice())).collect();
                    let (event, entry_table) = complement_derivatives(bank, &entries, complement.derivative.clone().slice([start..end]));
                    rows.push(event);
                    table = table + entry_table;
                    start = end;
                }
                let count = complement.entries.len();
                let at = crate::plan::int(complement.entries.iter().map(|(d, slot, _)| (d * slots + slot) as i32).collect(), [count], &device);
                let add = burn::tensor::IndexingUpdateOp::Add;
                score = score + Tensor::<2>::zeros([documents * slots, classes], &device)
                    .select_assign(0, at.clone(), Tensor::cat(rows, 0), add).reshape([documents, slots, classes]);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, at, complement.derivative.neg(), add).reshape([documents, slots, states]);
            }
            let mut byte_derivative: Option<Tensor<4>> = None;
            let mut sum_derivative: Option<Tensor<3>> = None;
            if let Some(endpoint) = endpoint_values[field].take() {
                let count = endpoint.entries.len();
                let byte_classes = self.byte_log_probabilities[field - 1].dims()[3];
                let index = |values: Vec<i32>| crate::plan::int(values, [count], &device);
                let token_at = index(endpoint.entries.iter()
                    .map(|&(d, q, p)| ((d * slots + q) * classes + p.token) as i32).collect());
                let slot_at = index(endpoint.entries.iter().map(|&(d, q, _)| (d * slots + q) as i32).collect());
                let table_at = index(endpoint.entries.iter().map(|&(d, _, p)| (d * classes + p.token) as i32).collect());
                let byte_at = index(endpoint.entries.iter()
                    .map(|&(d, q, p)| (((d * slots + q) * classes + p.token) * byte_classes + p.byte_offset) as i32).collect());
                let add = burn::tensor::IndexingUpdateOp::Add;
                let mass = endpoint.derivative.clone().sum_dim(1).reshape([count]);
                let token = Tensor::<1>::zeros([documents * slots * classes], &device)
                    .select_assign(0, token_at, mass.clone(), add).reshape([documents, slots, classes]);
                score = score + token.clone();
                table = table + Tensor::<2>::zeros([documents * classes, states], &device)
                    .select_assign(0, table_at, endpoint.derivative.clone(), add).reshape([documents, classes, states]);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, slot_at, endpoint.derivative.neg(), add).reshape([documents, slots, states]);
                let mass = Tensor::<1>::zeros([documents * slots * classes * byte_classes], &device)
                    .select_assign(0, byte_at, mass, add).reshape([documents, slots, classes, byte_classes]);
                byte_derivative = Some(mass / f64::from(self.temperature));
                sum_derivative = Some(token.neg());
            }
            if let Some(endpoint) = endpoint_rows[field].take() {
                let count = endpoint.entries.len();
                let byte_classes = self.byte_log_probabilities[field - 1].dims()[3];
                let add = burn::tensor::IndexingUpdateOp::Add;
                let slot_at = |entries: &[AliasEntry]| crate::plan::int(
                    entries.iter().map(|(d, q, _, _)| (d * slots + q) as i32).collect(), [entries.len()], &device);
                for (sparse, entries, incoming) in endpoint_batches(&endpoint, evidence) {
                    let (token, mass) = if sparse {
                        let mut table_rows = Some(table.reshape([documents * classes, states]));
                        let mut indices = Vec::new();
                        let mut parts = Vec::new();
                        sparse_endpoint_masses(bank, &entries, incoming, false, |points, mass| {
                            let at = crate::plan::int(points.iter().map(|&(d, _, p)| (d * classes + p.token) as i32)
                                .collect(), [points.len()], &device);
                            table_rows = Some(table_rows.take().expect("table gradient").select_assign(0, at, mass.clone(), add));
                            indices.extend(points.iter().map(|&(d, q, p)| ((d * slots + q) * classes + p.token) * byte_classes + p.byte_offset));
                            parts.push(mass.sum_dim(1).reshape([points.len()]));
                        });
                        table = table_rows.expect("table gradient").reshape([documents, classes, states]);
                        if parts.is_empty() { continue; }
                        let at = crate::plan::int(indices.iter().map(|&i| i as i32).collect(), [indices.len()], &device);
                        let mass = Tensor::<1>::zeros([documents * slots * classes * byte_classes], &device)
                            .select_assign(0, at, Tensor::cat(parts, 0), add)
                            .reshape([documents, slots, classes, byte_classes]);
                        (mass.clone().sum_dim(3).reshape([documents, slots, classes]), mass)
                    } else {
                        let (token, mass, entry_table) = endpoint_derivatives(bank, &entries, incoming);
                        table = table + entry_table;
                        let at = slot_at(&entries);
                        let token = Tensor::<2>::zeros([documents * slots, classes], &device)
                            .select_assign(0, at.clone(), token, add).reshape([documents, slots, classes]);
                        let mass = Tensor::<2>::zeros([documents * slots, classes * byte_classes], &device)
                            .select_assign(0, at, mass.reshape([entries.len(), classes * byte_classes]), add)
                            .reshape([documents, slots, classes, byte_classes]);
                        (token, mass)
                    };
                    score = score + token.clone();
                    sum_derivative = Some(match sum_derivative.take() {
                        Some(sum) => sum - token,
                        None => token.neg(),
                    });
                    let scaled = mass / f64::from(self.temperature);
                    byte_derivative = Some(match byte_derivative.take() {
                        Some(prev) => prev + scaled,
                        None => scaled,
                    });
                }
                let at = crate::plan::int(endpoint.entries.iter().map(|(d, q, _, _)| (d * slots + q) as i32).collect(),
                    [count], &device);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, at, endpoint.derivative.neg(), add).reshape([documents, slots, states]);
            }
            if let Some(ordered) = ordered_endpoints[field].take() {
                let (token, bytes, ordered_table, ordered_normaliser) =
                    ordered.into_gradients(byte_derivative.take(), self.temperature, &device);
                score = score + token.clone();
                table = table + ordered_table;
                normaliser = normaliser + ordered_normaliser;
                byte_derivative = Some(bytes);
                sum_derivative = Some(match sum_derivative.take() {
                    Some(sum) => sum - token,
                    None => token.neg(),
                });
            }
            // Eq. (10)'s normaliser: each value's prior share under the state posterior, subtracted.
            let (prior_score, prior_table) = match (&empty_mass, &bank.empty_normaliser) {
                (Some(_), Some(_)) => self.relation_normaliser_derivative(bank, normaliser, derivatives.empty.clone()),
                _ => log_product_derivative_with_total(
                    bank.potential.clone(), bank.table.clone(), normaliser, bank.normaliser.clone()),
            };
            let (fixed, _) = self.field_masks(condition, field);
            let fixed = fixed.expand([documents, slots, classes]);
            let mut potential = score.clone() + prior_score;
            if let (Some(mass), Some(_)) = (&empty_mass, &bank.empty_normaliser) {
                // The EMPTY leaf reads b_E = γ a_E: its potential derivative is γ times its mass.
                let at = [0..documents, 0..slots, self.no_relation..self.no_relation + 1];
                let direct = potential.clone().slice(at.clone()) + mass.clone() * (f64::from(self.temperature) - 1.0);
                potential = potential.slice_assign(at, direct);
            }
            if masked {
                potential = potential.mask_fill(fixed.clone(), 0.0);
                if let Some(bytes) = byte_derivative.as_mut() {
                    let byte_classes = bytes.dims()[3];
                    *bytes = bytes.clone().mask_fill(fixed.clone().unsqueeze_dim::<4>(3)
                        .expand([documents, slots, classes, byte_classes]), 0.0);
                }
                if let Some(sum) = sum_derivative.as_mut() { *sum = sum.clone().mask_fill(fixed.clone(), 0.0); }
            }
            let soft = self.virtual_evidence.as_ref().map(|_| score.mask_fill(fixed, 0.0));
            FieldDerivatives { potential, table: table + prior_table, soft, bytes: byte_derivative, byte_sum: sum_derivative }
        };
        let fields: [FieldDerivatives; CHAIN_FIELDS] = std::array::from_fn(field);
        let virtual_evidence = self.virtual_evidence.as_ref().map(|_| {
            std::array::from_fn(|field| fields[field].soft.clone().expect("soft evidence"))
        });
        InputDerivatives {
            potentials: std::array::from_fn(|field| fields[field].potential.clone()),
            tables: std::array::from_fn(|field| fields[field].table.clone()),
            bytes: std::array::from_fn(|field| fields[field + 1].bytes.clone()),
            byte_sums: std::array::from_fn(|field| fields[field + 1].byte_sum.clone()),
            gates: derivatives.gates.expect("gate derivatives"), initial_gates: derivatives.initial_gates.expect("initial gate derivatives"),
            virtual_evidence, flows: derivatives.flows.map(pack),
            role_log_transitions: derivatives.log_transition,
        }
    }

    /// The log posterior masses of each field's values under `evidence` (`pass`, the kept forward
    /// sweep of `inputs`, built from `banks`): the relation law `[Dd,Qm,R]` with EMPTY at the
    /// no-relation class, the alias laws `[Dd,Qm,N+1,C]`, and the β messages entering each slot's
    /// EMPTY branch. Every sum runs in log space, so a legal value keeps its log mass however far
    /// below f32's range it lies; a value outside the law's support is −∞. Endpoint masses include
    /// positive tuples only; inactive endpoints belong to the relation's EMPTY mass.
    fn swept_log_posteriors(&self, evidence: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS], inputs: &ChainInputs,
        intrinsic: &Intrinsic, transfer: &Transfer, pass: &Forward) -> (Tensor<3>, [Tensor<4>; 4], Vec<(Tensor<2>, Tensor<1>)>) {
        let (documents, slots, states) = self.dims();
        let rows = documents * slots;
        let swept = backward(inputs, intrinsic, transfer, pass, Some(Differentiate { posterior: true, flows: false }));
        let mut derivatives = swept.derivatives.expect("a sweep that differentiates");
        let padded = self.padded();
        let mut law = |field: usize| -> (Tensor<3>, Option<Tensor<4>>) {
            let bank = &banks[field];
            let classes = bank.potential.dims()[2];
            let (event, _) = self.leaf_event(bank, evidence, field, &padded);
            let mut sets = derivatives.endpoint_complements[field].take();
            let leaf = derivatives.leaves[field].clone();
            let leaf = match plain_alias_rows(evidence, &leaf, field, &mut sets) {
                Some(moved) => leaf.mask_fill(moved.expand([documents, slots, states]), f32::NEG_INFINITY),
                None => leaf,
            };
            let mut token = log_product_masses_with_total(event, bank.table.clone(), leaf, inputs.event_totals[field].clone());
            if field == RELATION {
                let empty = log_total(derivatives.empty.clone().reshape([rows, states])).reshape([documents, slots, 1]);
                token = token.slice_assign([0..documents, 0..slots, self.no_relation..self.no_relation + 1], empty);
            }
            if let Some(ValueRows { entries, derivative }) = derivatives.values[field].take() {
                let at = entries.iter().map(|&(d, slot, v)| (d * slots + slot) * classes + v).collect::<Vec<_>>();
                let masses = log_total(derivative).reshape([entries.len(), 1]);
                token = log_add(token, log_scatter(masses, &at, rows * classes).reshape([documents, slots, classes]));
            }
            if let Some(complement) = derivatives.complements[field].take() {
                // Slot by slot, as their derivatives (`swept_derivatives`).
                let (mut parts, mut start) = (Vec::new(), 0);
                while start < complement.entries.len() {
                    let slot = complement.entries[start].1;
                    let end = start + complement.entries[start..].iter().take_while(|entry| entry.1 == slot).count();
                    let entries: Vec<(usize, usize, &[usize])> = complement.entries[start..end].iter()
                        .map(|(d, slot, mask)| (*d, *slot, mask.as_slice())).collect();
                    parts.push(complement_log_masses(bank, &entries, complement.derivative.clone().slice([start..end])));
                    start = end;
                }
                let at = complement.entries.iter().map(|(d, slot, _)| d * slots + slot).collect::<Vec<_>>();
                token = log_add(token, log_scatter(Tensor::cat(parts, 0), &at, rows).reshape([documents, slots, classes]));
            }
            if field == RELATION { return (token, None); }
            // A token's mass spreads over its legal bytes by the conditional byte law of this call.
            let bytes = bank.byte_log_probabilities.as_ref().expect("endpoint byte law").clone() / f64::from(bank.byte_temperature);
            let byte_classes = bytes.dims()[3];
            let shift = finite_shift(bytes.clone().max_dim(3));
            let total = safe_log((bytes.clone() - shift.clone()).exp().sum_dim(3)) + shift;
            let share = (bytes.clone() - finite_shift(total)).mask_fill(bytes.equal_elem(f32::NEG_INFINITY), f32::NEG_INFINITY);
            let mut aliases = token.clone().unsqueeze_dim::<4>(3) + share;
            if let Some(endpoint) = derivatives.endpoint_values[field].take() {
                let at = endpoint.entries.iter()
                    .map(|&(d, q, p)| ((d * slots + q) * classes + p.token) * byte_classes + p.byte_offset).collect::<Vec<_>>();
                let masses = log_total(endpoint.derivative).reshape([at.len(), 1]);
                aliases = log_add(aliases, log_scatter(masses, &at, rows * classes * byte_classes).reshape([documents, slots, classes, byte_classes]));
            }
            if let Some(sets) = sets {
                for (sparse, entries, incoming) in endpoint_batches(&sets, evidence) {
                    let masses = if sparse {
                        let mut indices = Vec::new();
                        let mut parts = Vec::new();
                        sparse_endpoint_masses(bank, &entries, incoming, true, |points, mass| {
                            indices.extend(points.iter().map(|&(d, q, p)| ((d * slots + q) * classes + p.token) * byte_classes + p.byte_offset));
                            parts.push(log_total(mass).reshape([points.len(), 1]));
                        });
                        if parts.is_empty() { continue; }
                        log_scatter(Tensor::cat(parts, 0), &indices, rows * classes * byte_classes)
                    } else {
                        let (_, masses) = endpoint_log_masses(bank, &entries, incoming);
                        let at = entries.iter().map(|&(d, q, _, _)| d * slots + q).collect::<Vec<_>>();
                        log_scatter(masses.reshape([at.len(), classes * byte_classes]), &at, rows)
                    };
                    aliases = log_add(aliases, masses.reshape([documents, slots, classes, byte_classes]));
                }
            }
            if let Some(ordered) = derivatives.ordered_endpoints[field].take() {
                aliases = ordered.merge_aliases(aliases);
            }
            (token, Some(aliases))
        };
        let relation = law(RELATION).0;
        let aliases = std::array::from_fn(|field| law(field + 1).1.expect("an endpoint's alias law"));
        (relation, aliases, swept.empty_beta)
    }

    /// ∂/∂a and ∂/∂log π of the split relation normalisers (`ChainCall::relation_normalisers`;
    /// extra adaptation, H107 candidate 1): the positive leaves subtract n⁺ = N_γ⁺ − N₁⁺ + N₁
    /// with derivative `positive`, the EMPTY leaf subtracts N₁ with derivative −`empty`. N₁⁺ and
    /// N₁ read b = γa, so their potential derivatives carry db/da = γ; the table derivatives do
    /// not. Slots without positive relations give zero (`log_product_derivative` of empty rows).
    fn relation_normaliser_derivative(&self, bank: &FieldBank, positive: Tensor<3>, empty: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
        let temperature = f64::from(self.temperature);
        let all = bank.empty_normaliser.as_ref().expect("split relation bank").clone();
        if self.temperature == 1.0 {
            return log_product_derivative_with_total(bank.potential.clone(), bank.table.clone(), positive - empty, all);
        }
        let unit = bank.potential.clone() * temperature;
        let (tempered_score, tempered_table) =
            log_product_derivative(self.without_empty(bank.potential.clone()), bank.table.clone(), positive.clone());
        let (unit_positive_score, unit_positive_table) =
            log_product_derivative(self.without_empty(unit.clone()), bank.table.clone(), positive.clone().neg());
        let (all_score, all_table) = log_product_derivative_with_total(unit, bank.table.clone(), positive - empty, all);
        (tempered_score + (unit_positive_score + all_score) * temperature, tempered_table + unit_positive_table + all_table)
    }

    /// The posterior of documents that are stretches of a longer chain between `boundary`.
    pub(crate) fn log_posteriors_between(&self,evidence:&[ChainEvidence],condition:&[ChainEvidence],boundary:Option<Boundary>,
        prior_transfer:Option<&Transfer>)->(Tensor<1>,Tensor<3>,[Tensor<4>;4]) {
        let call = self.conditioned_bytes(condition);
        let (documents, slots, _) = call.dims();
        let device = call.gates.device();
        if slots == 0 {
            return (Tensor::zeros([documents], &device), Tensor::zeros(call.potentials[RELATION].dims(), &device),
                call.byte_log_probabilities.each_ref().map(|t| Tensor::zeros(t.dims(), &device)));
        }
        let intrinsic=call.intrinsic();
        let owned;
        let transfer=match prior_transfer {
            Some(transfer)=>transfer,
            None=>{owned=call.transfer(&intrinsic); &owned}
        };
        let banks=call.banks(condition);
        let mut inputs=call.inputs_with(evidence,condition,&banks,None);
        inputs.boundary=boundary;
        let pass=forward(&inputs,&intrinsic,transfer,true);
        let (relation,aliases,_)=call.swept_log_posteriors(evidence,&banks,&inputs,&intrinsic,transfer,&pass);
        (pass.log_evidence, relation, aliases)
    }

    /// `log_posteriors` of `condition` under itself from a pass's kept forward sweep `pass` of
    /// `inputs` (this conditioned call's inputs of `condition` under itself, built from `banks`):
    /// the relation and alias log laws and the β messages entering each slot's EMPTY branch that
    /// the backward sweep forms on the way. The call has slots.
    pub(crate) fn swept_log_posterior_laws(&self, condition: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS], inputs: &ChainInputs,
        transfer: &Transfer, pass: &Forward) -> (Tensor<3>, [Tensor<4>; 4], Vec<(Tensor<2>, Tensor<1>)>) {
        self.swept_log_posteriors(condition, banks, inputs, &self.intrinsic(), transfer, pass)
    }

    /// Σ_t sign_t ℓ_t per document through the likelihood operation; with `flows` the
    /// zero log-ω perturbation of each term, whose gradient is that term's signed flows.
    fn likelihood(&self, terms: Vec<Term>, masked: bool, flows: bool) -> (Tensor<1>, Vec<Tensor<1>>) {
        self.likelihood_with_shared_condition(terms, masked, flows, None)
    }

    fn likelihood_with_shared_condition(&self, mut terms: Vec<Term>, masked: bool, flows: bool,
        shared_condition: Option<Arc<Mutex<SharedCondition>>>) -> (Tensor<1>, Vec<Tensor<1>>) {
        if let Some(layout)=self.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis()) {
            for term in &mut terms {
                term.evidence=layout.evidence(&term.evidence);
                term.condition=layout.evidence(&term.condition);
            }
        }
        let call = self.conditioned_bytes(&terms.first().expect("a likelihood term").condition);
        let device = call.gates.device();
        let (documents, slots, states) = call.dims();
        let mut inputs: Vec<DispatchTensor> = Vec::with_capacity(INPUTS);
        inputs.extend(call.potentials.iter().map(|t| t.clone().into_dispatch()));
        inputs.extend(call.tables.iter().map(|t| t.clone().into_dispatch()));
        inputs.push(call.gates.clone().into_dispatch());
        inputs.push(call.initial_gates.clone().into_dispatch());
        inputs.push(call.log_initial.clone().into_dispatch());
        inputs.push(call.log_transition.clone().into_dispatch());
        if let Some(virtual_evidence) = &call.virtual_evidence {
            inputs.extend(virtual_evidence.values.iter().map(|t| t.clone().into_dispatch()));
        }
        let placeholder = || Tensor::<1>::zeros([1], &device).into_dispatch();
        if call.virtual_evidence.is_none() { inputs.extend((0..CHAIN_FIELDS).map(|_| placeholder())); }
        inputs.extend(call.byte_log_probabilities.iter().map(|t| t.clone().into_dispatch()));
        if let Some(sums) = &call.byte_sums {
            inputs.extend(sums.iter().map(|t| t.clone().into_dispatch()));
        } else { inputs.extend((0..4).map(|_| placeholder())); }
        let perturbations: Vec<Tensor<1>> = if flows {
            assert_eq!(terms.len(), 2, "flows of the condition and joint terms");
            terms.iter().map(|_| Tensor::<1>::zeros([packed_flows(states)], &device).require_grad()).collect()
        } else { Vec::new() };
        inputs.extend(perturbations.iter().map(|t| t.clone().into_dispatch()));
        if !flows { inputs.extend((0..2).map(|_| placeholder())); }
        inputs.push(call.role_log_transitions.as_ref().map_or_else(placeholder, |t| t.clone().into_dispatch()));
        // All event coordinates and tensors are now in document layout.
        let owners = call.documents.iter().enumerate().map(|(d, document)| ChainDocument {
            row: d, source_document: document.source_document, slots: (0..call.counts[d]).collect(),
        }).collect();
        let likelihood = Arc::new(Likelihood {
            documents: owners, counts: call.counts.clone(), no_relation: call.no_relation, groups: call.groups,
            rows: documents, queries: slots, temperature: call.temperature, virtual_evidence: call.virtual_evidence.is_some(),
            byte_sums: call.byte_sums.is_some(), role_log_transitions: call.role_log_transitions.is_some(),
            endpoint_order: call.endpoint_order.clone(), terms, masked, flows, shared_condition,
        });
        let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
            a20, a21, a22, a23, a24, a25, a26, a27, a28, a29]: [DispatchTensor; INPUTS] =
            inputs.try_into().unwrap_or_else(|_| unreachable!("every likelihood input"));
        let value = <burn::backend::Dispatch as LikelihoodOps>::chain_likelihood(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12,
            a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, likelihood);
        (Tensor::from_dispatch(value), perturbations)
    }

    /// ℓ(e) = log P(e) per document, attached to ψ, π projections, gates and soft evidence.
    pub fn log_evidence(&self, evidence: &[ChainEvidence]) -> Tensor<1> {
        self.log_evidence_under(evidence, evidence)
    }

    /// log Z(evidence) with the current call's soft factors selected by `condition`.
    pub(crate) fn log_evidence_under(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence]) -> Tensor<1> {
        let term = Term { evidence: evidence.to_vec(), condition: condition.to_vec(), sign: 1.0 };
        self.likelihood(vec![term], false, false).0
    }

    fn event_terms(target: &[ChainEvidence], condition: &[ChainEvidence]) -> [Term; 2] {
        assert_eq!(target.len(), condition.len());
        let joint: Vec<ChainEvidence> = target.iter().zip(condition).map(|(t, c)| conjunction(t, c)).collect();
        [Term { evidence: condition.to_vec(), condition: condition.to_vec(), sign: 1.0 },
            Term { evidence: joint, condition: condition.to_vec(), sign: -1.0 }]
    }

    /// −log P(target | condition) = ℓ(condition) − ℓ(target ∧ condition) per document;
    /// ψ of fields revealed in the condition carry no gradient.
    pub fn event_nll(&self, target: &[ChainEvidence], condition: &[ChainEvidence]) -> Tensor<1> {
        self.likelihood(Self::event_terms(target, condition).into(), true, false).0
    }

    /// The event NLL with the Eq. (9) flows of both recursions read from its backward.
    pub fn event_nll_with_flows(&self, target: &[ChainEvidence], condition: &[ChainEvidence]) -> (Tensor<1>, EventFlowLeaves) {
        let (nll, mut leaves) = self.likelihood(Self::event_terms(target, condition).into(), true, true);
        let joint = leaves.pop().expect("joint perturbation");
        let condition = leaves.pop().expect("condition perturbation");
        (nll, EventFlowLeaves { condition, joint, states: self.dims().2 })
    }

    #[cfg(test)]
    pub(crate) fn eager_event_nll_with_flows(&self, target: &[ChainEvidence], condition: &[ChainEvidence]) -> (Tensor<1>, EventFlowLeaves) {
        let shared = SharedCondition { eager_reference: true, ..SharedCondition::default() };
        let (nll, mut leaves) = self.likelihood_with_shared_condition(Self::event_terms(target, condition).into(), true, true,
            Some(Arc::new(Mutex::new(shared))));
        let joint = leaves.pop().expect("joint perturbation");
        let condition = leaves.pop().expect("condition perturbation");
        (nll, EventFlowLeaves { condition, joint, states: self.dims().2 })
    }

    /// Two event NLLs sharing the conditioned banks and condition sweep. Each event
    /// keeps its own subtraction and backward operation, so caller weights stay separate.
    pub fn paired_event_nll(&self, target: &[ChainEvidence], other_target: &[ChainEvidence], condition: &[ChainEvidence])
        -> (Tensor<1>, Tensor<1>) {
        let shared = Arc::new(Mutex::new(SharedCondition::default()));
        let first = self.likelihood_with_shared_condition(Self::event_terms(target, condition).into(), true, false, Some(shared.clone())).0;
        let second = self.likelihood_with_shared_condition(Self::event_terms(other_target, condition).into(), true, false, Some(shared.clone())).0;
        shared.lock().expect("paired condition cache").banks = None;
        (first, second)
    }

    /// Paired event NLLs with independent condition and joint flow leaves for each event.
    pub fn paired_event_nll_with_flows(&self, target: &[ChainEvidence], other_target: &[ChainEvidence], condition: &[ChainEvidence])
        -> ((Tensor<1>, EventFlowLeaves), (Tensor<1>, EventFlowLeaves)) {
        let shared = Arc::new(Mutex::new(SharedCondition::default()));
        let event = |target, shared| {
            let (nll, mut leaves) = self.likelihood_with_shared_condition(Self::event_terms(target, condition).into(), true, true, Some(shared));
            let joint = leaves.pop().expect("joint perturbation");
            let condition = leaves.pop().expect("condition perturbation");
            (nll, EventFlowLeaves { condition, joint, states: self.dims().2 })
        };
        let result = (event(target, shared.clone()), event(other_target, shared.clone()));
        shared.lock().expect("paired condition cache").banks = None;
        result
    }

    /// Σ_d weight_d · ∂ log Z(evidence_d)/∂ log ω, one sweep per term, on the plain device.
    fn weighted_flows(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> FlowSet {
        assert_eq!(weights.len(), self.documents.len());
        let device = self.gates.device();
        let states = self.dims().2;
        let weights = float(weights.iter().map(|&weight| weight as f32).collect(), [1, weights.len()], &device);
        let evidence=self.compact_evidence(evidence);
        let condition=self.compact_evidence(condition);
        let (_, derivatives) = self.conditioned_bytes(&condition).derivatives(&evidence, &condition, false, true, None);
        unpack(weights.matmul(derivatives.flows.expect("flows")).reshape([packed_flows(states)]), states)
    }

    /// F⁺ from target ∧ condition and F⁻ from the condition (S2 Algorithm 2), each
    /// summed over documents with `weights`.
    pub fn flows(&self, target: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> ChainFlows {
        let call = self.without_autodiff();
        let [negative, positive] = Self::event_terms(target, condition)
            .map(|term| call.weighted_flows(&term.evidence, &term.condition, weights));
        ChainFlows { positive, negative }
    }

    /// The model's own reach (S2 F.2 Eq. (27), T = 1/ρ_n): with nothing revealed every leaf
    /// sums to one, so Z = 1 and ∂ log Z/∂ log ω(n, c) = ρ_n ω(n, c) (S2 Eq. (29)), the
    /// expected count of edge (n, c) in a generative traversal; a row's sum is ρ_n. One sweep
    /// of the unconditioned `evidence`, summed over documents with `weights`.
    pub fn reach(&self, evidence: &[ChainEvidence], weights: &[f64]) -> FlowSet {
        self.without_autodiff().weighted_flows(evidence, evidence, weights)
    }
}

/// The plain-device call rebuilt from the operation's inputs.
fn rebuild<B: Backend>(inputs: Vec<FloatTensor<B>>, likelihood: &Likelihood) -> ChainCall where DispatchTensor: DispatchKindConversion<B> {
    let mut inputs = inputs.into_iter();
    fn take<B: Backend, const D: usize>(inputs: &mut impl Iterator<Item = FloatTensor<B>>) -> Tensor<D>
        where DispatchTensor: DispatchKindConversion<B> {
        Tensor::from_primitive::<B>(inputs.next().expect("a likelihood input"))
    }
    let potentials = std::array::from_fn(|_| take::<B, 3>(&mut inputs));
    let tables = std::array::from_fn(|_| take::<B, 3>(&mut inputs));
    let (gates, initial_gates) = (take(&mut inputs), take(&mut inputs));
    let (log_initial, log_transition) = (take(&mut inputs), take(&mut inputs));
    let virtual_evidence = if likelihood.virtual_evidence {
        Some(VirtualEvidence { values: std::array::from_fn(|_| take::<B, 3>(&mut inputs)), byte_factors: None })
    } else {
        for _ in 0..CHAIN_FIELDS { inputs.next().expect("soft evidence placeholder"); }
        None
    };
    let byte_log_probabilities = std::array::from_fn(|_| take::<B, 4>(&mut inputs));
    let byte_sums = if likelihood.byte_sums {
        Some(std::array::from_fn(|_| take::<B, 3>(&mut inputs)))
    } else {
        for _ in 0..4 { inputs.next().expect("byte sum placeholder"); }
        None
    };
    let role_log_transitions = likelihood.role_log_transitions.then(|| {
        Tensor::from_primitive::<B>(inputs.nth(2).expect("role log weights"))
    });
    ChainCall {
        documents: likelihood.documents.clone(), counts: likelihood.counts.clone(), no_relation:likelihood.no_relation, potentials, tables, gates,
        initial_gates, virtual_evidence, log_initial, log_transition,
        groups: likelihood.groups, rows: likelihood.rows, queries: likelihood.queries, temperature: likelihood.temperature,
        byte_sums, byte_log_probabilities, query_source: None, endpoint_layout:None,
        endpoint_order: likelihood.endpoint_order.clone(), role_log_transitions,
    }
}

fn primitive<B: Backend, const D: usize>(tensor: Tensor<D>) -> FloatTensor<B> where DispatchTensor: DispatchKindConversion<B> {
    tensor.try_into_primitive::<B>().expect("a plain-device tensor of the operation's backend")
}

/// The value alone, for calls without gradient.
fn evaluate<B: Backend>(inputs: Vec<FloatTensor<B>>, likelihood: &Likelihood) -> FloatTensor<B> where DispatchTensor: DispatchKindConversion<B> {
    let call = rebuild::<B>(inputs, likelihood);
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let mut cached_banks: Option<(&[ChainEvidence], [FieldBank; CHAIN_FIELDS])> = None;
    let mut value: Option<Tensor<1>> = None;
    for term in &likelihood.terms {
        let banks = match &cached_banks {
            Some((prev, banks)) if *prev == term.condition.as_slice() => banks,
            _ => {
                let built = if let Some(shared) = &likelihood.shared_condition {
                    let mut shared = shared.lock().expect("paired condition cache");
                    shared.banks.get_or_insert_with(|| call.banks(&term.condition)).clone()
                } else { call.banks(&term.condition) };
                cached_banks = Some((term.condition.as_slice(), built));
                &cached_banks.as_ref().expect("cached banks").1
            }
        };
        let sweep = || {
            let inputs = call.inputs_with(&term.evidence, &term.condition, banks, None);
            forward(&inputs, &intrinsic, &transfer, false).log_evidence
        };
        let log_z = if let Some(shared) = likelihood.shared_condition.as_ref().filter(|_| term.evidence == term.condition) {
            let mut shared = shared.lock().expect("paired condition cache");
            shared.value.get_or_insert_with(sweep).clone()
        } else { sweep() };
        let term_value = log_z * term.sign;
        value = Some(match value.take() { Some(sum) => sum + term_value, None => term_value });
    }
    primitive::<B, 1>(value.expect("a term"))
}

/// The extension takes bare tensors only, in the order above.
#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff)]
trait LikelihoodOps: Backend {
    #[allow(clippy::too_many_arguments)]
    fn chain_likelihood(a0: FloatTensor<Self>, a1: FloatTensor<Self>, a2: FloatTensor<Self>, a3: FloatTensor<Self>,
        a4: FloatTensor<Self>, a5: FloatTensor<Self>, a6: FloatTensor<Self>, a7: FloatTensor<Self>, a8: FloatTensor<Self>,
        a9: FloatTensor<Self>, a10: FloatTensor<Self>, a11: FloatTensor<Self>, a12: FloatTensor<Self>, a13: FloatTensor<Self>,
        a14: FloatTensor<Self>, a15: FloatTensor<Self>, a16: FloatTensor<Self>, a17: FloatTensor<Self>, a18: FloatTensor<Self>,
        a19: FloatTensor<Self>, a20: FloatTensor<Self>, a21: FloatTensor<Self>, a22: FloatTensor<Self>, a23: FloatTensor<Self>,
        a24: FloatTensor<Self>, a25: FloatTensor<Self>, a26: FloatTensor<Self>, a27: FloatTensor<Self>, a28: FloatTensor<Self>, a29: FloatTensor<Self>,
        likelihood: Arc<Likelihood>) -> FloatTensor<Self>;
}

/// `chain_likelihood` of one backend with the inputs gathered into a list for `$body`.
macro_rules! chain_likelihood {
    (|$inputs:ident, $likelihood:ident| $body:expr) => {
        fn chain_likelihood(a0: FloatTensor<Self>, a1: FloatTensor<Self>, a2: FloatTensor<Self>, a3: FloatTensor<Self>,
            a4: FloatTensor<Self>, a5: FloatTensor<Self>, a6: FloatTensor<Self>, a7: FloatTensor<Self>, a8: FloatTensor<Self>,
            a9: FloatTensor<Self>, a10: FloatTensor<Self>, a11: FloatTensor<Self>, a12: FloatTensor<Self>, a13: FloatTensor<Self>,
            a14: FloatTensor<Self>, a15: FloatTensor<Self>, a16: FloatTensor<Self>, a17: FloatTensor<Self>, a18: FloatTensor<Self>,
            a19: FloatTensor<Self>, a20: FloatTensor<Self>, a21: FloatTensor<Self>, a22: FloatTensor<Self>, a23: FloatTensor<Self>,
            a24: FloatTensor<Self>, a25: FloatTensor<Self>, a26: FloatTensor<Self>, a27: FloatTensor<Self>, a28: FloatTensor<Self>, a29: FloatTensor<Self>,
            $likelihood: Arc<Likelihood>) -> FloatTensor<Self> {
            let $inputs = vec![a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                a21, a22, a23, a24, a25, a26, a27, a28, a29];
            $body
        }
    };
}

impl LikelihoodOps for burn::backend::Cube {
    chain_likelihood!(|inputs, likelihood| evaluate::<Self>(inputs, &likelihood));
}

#[cfg(any(test, feature = "cpu-oracle"))]
impl LikelihoodOps for burn::backend::NdArray {
    chain_likelihood!(|inputs, likelihood| evaluate::<Self>(inputs, &likelihood));
}

/// Each input's derivative of every document's value `[D, …]` (shared inputs: the
/// flow perturbations, `[D, P]` with `shared`), or a zero-sized shape marker when a tracked
/// parent (for example `byte_log_probabilities` or `byte_sums` with `require_grad`) has an exact
/// zero derivative so Burn's autodiff still registers a zero gradient without storing any tensor
/// on the forward tape.
#[derive(Debug, Clone)]
enum Derivative {
    Active { per_document: Tensor<2>, shape: Vec<usize>, shared: bool },
    Zero { shape: Vec<usize> },
    Reduced { gradient: Tensor<2>, shape: Vec<usize> },
}

#[derive(Debug, Clone)]
struct LikelihoodMessages {
    call: ChainCall,
    shapes: Vec<Vec<usize>>,
    passes: Vec<Option<Forward>>,
    likelihood: Arc<Likelihood>,
}

#[derive(Debug, Clone)]
enum LikelihoodTape {
    Messages(LikelihoodMessages),
    #[cfg(test)]
    EagerReference(Vec<Option<Derivative>>),
}

fn keep_messages<B: Backend>(inputs: Vec<FloatTensor<B>>, likelihood: Arc<Likelihood>) -> (FloatTensor<B>, LikelihoodMessages)
    where DispatchTensor: DispatchKindConversion<B> {
    let shapes = inputs.iter().map(|t| burn::backend::TensorMetadata::shape(t).to_vec()).collect();
    let call = rebuild::<B>(inputs, &likelihood);
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let mut cached_banks: Option<(&[ChainEvidence], [FieldBank; CHAIN_FIELDS])> = None;
    let mut passes = Vec::with_capacity(likelihood.terms.len());
    let mut value: Option<Tensor<1>> = None;
    let mut normalisers = None;
    for (t, term) in likelihood.terms.iter().enumerate() {
        let (log_z, pass) = if call.dims().1 == 0 {
            assert_eq!(term.evidence.len(), call.documents.len(), "one evidence per chain document");
            assert_eq!(term.condition.len(), call.documents.len(), "one condition per chain document");
            for document in &term.evidence { assert!(document.fields.is_empty(), "evidence covers zero slots"); }
            (Tensor::zeros([call.documents.len()], &call.gates.device()), None)
        } else {
            let banks = match &cached_banks {
                Some((previous, banks)) if *previous == term.condition.as_slice() => banks,
                _ => {
                    let banks = if let Some(shared) = &likelihood.shared_condition {
                        shared.lock().expect("paired condition cache").banks
                            .get_or_insert_with(|| call.banks(&term.condition)).clone()
                    } else { call.banks(&term.condition) };
                    cached_banks = Some((term.condition.as_slice(), banks));
                    &cached_banks.as_ref().expect("cached banks").1
                }
            };
            let sweep = || {
                let inputs = call.inputs_with(&term.evidence, &term.condition, banks, None);
                likelihood_forward(&inputs, &intrinsic, &transfer, normalisers.clone())
            };
            let pass = if let Some(shared) = likelihood.shared_condition.as_ref().filter(|_| t == 0) {
                shared.lock().expect("paired condition cache").pass.get_or_insert_with(sweep).clone()
            } else { sweep() };
            normalisers = Some(pass.log_normalisers.clone());
            (pass.log_evidence.clone(), Some(pass))
        };
        let term_value = log_z * term.sign;
        value = Some(match value.take() { Some(sum) => sum + term_value, None => term_value });
        passes.push(pass);
    }
    (primitive::<B, 1>(value.expect("a term")), LikelihoodMessages { call, shapes, passes, likelihood })
}

#[derive(Debug)]
struct LikelihoodBackward;

impl<B: Backend, const N: usize> Backward<B, N> for LikelihoodBackward where DispatchTensor: DispatchKindConversion<B> {
    type State = LikelihoodTape;

    fn backward(self, ops: Ops<Self::State, N>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
        let weight = Tensor::<1>::from_primitive::<B>(grads.consume::<B>(&ops.node));
        let [documents] = weight.dims();
        let device = weight.device();
        let derivatives = match ops.state {
            LikelihoodTape::Messages(saved) => derivatives_from_messages(&saved.call, &saved.likelihood,
                &saved.shapes, Some(&saved.passes), Some(&weight)).1,
            #[cfg(test)]
            LikelihoodTape::EagerReference(derivatives) => derivatives,
        };
        for (parent, derivative) in ops.parents.iter().zip(derivatives) {
            let (Some(node), Some(derivative)) = (parent, derivative) else { continue };
            let grad = match derivative {
                Derivative::Active { per_document, shape, shared } => {
                    let gradient = if shared {
                        weight.clone().reshape([1, documents]).matmul(per_document)
                    } else {
                        per_document * weight.clone().reshape([documents, 1])
                    };
                    B::float_reshape(primitive::<B, 2>(gradient), Shape::from(shape))
                }
                Derivative::Reduced { gradient, shape } => {
                    B::float_reshape(primitive::<B, 2>(gradient), Shape::from(shape))
                }
                Derivative::Zero { shape } => {
                    let total: usize = shape.iter().product();
                    B::float_reshape(primitive::<B, 1>(Tensor::<1>::zeros([total], &device)), Shape::from(shape))
                }
            };
            grads.register::<B>(node.id, grad);
        }
    }
}

/// Form derivatives on the plain device, reusing kept messages when available.
fn derivatives_from_messages(call: &ChainCall, likelihood: &Likelihood, input_shapes: &[Vec<usize>],
    passes: Option<&[Option<Forward>]>, weight: Option<&Tensor<1>>) -> (Tensor<1>, Vec<Option<Derivative>>) {
    let count = input_shapes.len();
    let documents = call.documents.len();
    let mut value: Option<Tensor<1>> = None;
    let mut derivatives: Vec<Option<Derivative>> = vec![None; count];
    let mut add = |index: usize, tensor: Tensor<2>, shape: Vec<usize>, shared: bool, sign: f32| {
        let tensor = tensor * sign;
        if let Some(weight) = weight.filter(|_| shared) {
            // Each term has its own flow leaf: apply its original per-document
            // cotangent after its sign, before releasing the document flow rows.
            let gradient = weight.clone().reshape([1, documents]).matmul(tensor);
            let gradient = match derivatives[index].take() {
                Some(Derivative::Reduced { gradient: previous, .. }) => previous + gradient,
                _ => gradient,
            };
            derivatives[index] = Some(Derivative::Reduced { gradient, shape });
            return;
        }
        derivatives[index] = Some(match derivatives[index].take() {
            Some(Derivative::Active { per_document, shape, shared }) => {
                Derivative::Active { per_document: per_document + tensor, shape, shared }
            }
            _ => Derivative::Active { per_document: tensor, shape, shared },
        });
    };
    fn flat<const D: usize>(tensor: Tensor<D>, documents: usize) -> (Tensor<2>, Vec<usize>) {
        let shape = tensor.dims().to_vec();
        let rest = shape.iter().skip(1).product::<usize>();
        (tensor.reshape([documents, rest]), shape)
    }
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let mut cached_banks: Option<(&[ChainEvidence], [FieldBank; CHAIN_FIELDS])> = None;
    for (t, term) in likelihood.terms.iter().enumerate() {
        let banks = match &cached_banks {
            Some((prev, banks)) if *prev == term.condition.as_slice() => banks,
            _ => {
                let built = if let Some(shared) = &likelihood.shared_condition {
                    let mut shared = shared.lock().expect("paired condition cache");
                    shared.banks.get_or_insert_with(|| call.banks(&term.condition)).clone()
                } else { call.banks(&term.condition) };
                cached_banks = Some((term.condition.as_slice(), built));
                &cached_banks.as_ref().expect("cached banks").1
            }
        };
        let condition_term = likelihood.shared_condition.as_ref().filter(|_| t == 0);
        let cached = condition_term.and_then(|shared| {
            let mut shared = shared.lock().expect("paired condition cache");
            shared.value.clone().zip(shared.derivatives.take())
        });
        let (log_z, d) = cached.unwrap_or_else(|| {
            let result = if let Some(pass) = passes.and_then(|passes| passes[t].as_ref()) {
                let inputs = call.inputs_with(&term.evidence, &term.condition, banks, None);
                let d = call.swept_derivatives(&term.evidence, &term.condition, banks, &inputs,
                    &intrinsic, &transfer, pass, likelihood.masked, likelihood.flows);
                (pass.log_evidence.clone(), d)
            } else {
                call.derivatives_with(&term.evidence, &term.condition, &intrinsic, &transfer, banks, likelihood.masked, likelihood.flows, None)
            };
            if let Some(shared) = condition_term {
                let mut shared = shared.lock().expect("paired condition cache");
                shared.value = Some(result.0.clone());
                shared.derivatives = Some(result.1.clone());
            }
            result
        });
        value = Some(match value.take() { Some(sum) => sum + log_z.clone() * term.sign, None => log_z * term.sign });
        let mut put = |index: usize, (tensor, shape): (Tensor<2>, Vec<usize>)| add(index, tensor, shape, false, term.sign);
        for field in 0..CHAIN_FIELDS {
            put(field, flat(d.potentials[field].clone(), documents));
            put(CHAIN_FIELDS + field, flat(d.tables[field].clone(), documents));
        }
        for field in 0..4 {
            if let Some(bytes) = &d.bytes[field] { put(BYTES + field, flat(bytes.clone(), documents)); }
            if likelihood.byte_sums {
                if let Some(sums) = &d.byte_sums[field] { put(BYTE_SUMS + field, flat(sums.clone(), documents)); }
            }
        }
        put(10, flat(d.gates, documents));
        put(11, flat(d.initial_gates, documents));
        if let Some(values) = d.virtual_evidence {
            for (field, values) in values.into_iter().enumerate() { put(VIRTUAL + field, flat(values, documents)); }
        }
        if let Some(flows) = d.flows {
            let packed = flows.dims()[1];
            add(FLOWS + t, flows, vec![packed], true, term.sign);
        }
        if let Some(roles) = d.role_log_transitions {
            let [_, edges, from, to] = roles.dims();
            add(ROLE_WEIGHTS, roles.reshape([documents, edges * from * to]),
                vec![edges, from, to], true, term.sign);
        }
    }
    debug_assert!(derivatives[OMEGA..OMEGA + 2].iter().all(Option::is_none));
    for idx in (BYTES..BYTES + 4).chain(BYTE_SUMS..BYTE_SUMS + 4) {
        if derivatives[idx].is_none() {
            derivatives[idx] = Some(Derivative::Zero { shape: input_shapes[idx].clone() });
        }
    }
    if likelihood.role_log_transitions && derivatives[ROLE_WEIGHTS].is_none() {
        derivatives[ROLE_WEIGHTS] = Some(Derivative::Zero { shape: input_shapes[ROLE_WEIGHTS].clone() });
    }
    (value.expect("a term"), derivatives)
}

fn record<B: Backend, C: CheckpointStrategy>(inputs: Vec<FloatTensor<Autodiff<B, C>>>, likelihood: Arc<Likelihood>)
    -> FloatTensor<Autodiff<B, C>> where DispatchTensor: DispatchKindConversion<B> {
    let (primitives, guards): (Vec<_>, Vec<NodeGuard>) = inputs.into_iter().map(|tensor| tensor.into_parts()).unzip();
    let guards: [NodeGuard; INPUTS] = guards.try_into().unwrap_or_else(|_| unreachable!("one guard per input"));
    match LikelihoodBackward.prepare::<C>(guards).compute_bound().stateful() {
        OpsKind::Tracked(prep) => {
            #[cfg(test)]
            if likelihood.shared_condition.as_ref().is_some_and(|shared| shared.lock().expect("paired condition cache").eager_reference) {
                let shapes = primitives.iter().map(|t| burn::backend::TensorMetadata::shape(t).to_vec()).collect::<Vec<_>>();
                let call = rebuild::<B>(primitives, &likelihood);
                let (value, derivatives) = derivatives_from_messages(&call, &likelihood, &shapes, None, None);
                return prep.finish(LikelihoodTape::EagerReference(derivatives), primitive::<B, 1>(value));
            }
            let (value, messages) = keep_messages::<B>(primitives, likelihood);
            prep.finish(LikelihoodTape::Messages(messages), value)
        }
        OpsKind::UnTracked(prep) => prep.finish(evaluate::<B>(primitives, &likelihood)),
    }
}

impl<B: Backend, C: CheckpointStrategy> LikelihoodOps for Autodiff<B, C> where DispatchTensor: DispatchKindConversion<B> {
    chain_likelihood!(|inputs, likelihood| record::<B, C>(inputs, likelihood));
}
