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
use burn::tensor::IndexingUpdateOp;

use crate::chain_circuit::*;
use crate::chain_kernels::{AliasEntry, Boundary, ChainInputs, Differentiate, DocumentFlows, EndpointComplementDerivatives, Forward,
    Intrinsic, Transfer, ValueRows, WeightedFlows, backward, backward_weighted, complement_derivatives, complement_log_masses, endpoint_derivatives, endpoint_log_masses,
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
    byte_layout: Option<ByteLayout>,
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

#[derive(Debug)]
struct ByteLayout {
    outside: Tensor<3, Bool>,
    tilt: Option<(Tensor<3, Int>, f32)>,
}

#[derive(Default)]
struct SharedCondition {
    banks: Option<Arc<[FieldBank; CHAIN_FIELDS]>>,
    value: Option<Tensor<1>>,
    kept: Option<Arc<KeptTerm>>,
    #[cfg(test)]
    eager_reference: bool,
}

impl std::fmt::Debug for SharedCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedCondition").finish_non_exhaustive()
    }
}

/// Inputs: potentials ×5, tables ×5, transition/start gates, intrinsic log ρ/W,
/// soft evidence ×5, byte law inputs ×4, gathered tempered byte sums ×4,
/// and the two flow perturbations. Absent inputs are `[1]` zeros.
const OMEGA: usize = 12;
const VIRTUAL: usize = 14;
const BYTES: usize = 19;
const BYTE_SUMS: usize = 23;
const FLOWS: usize = 27;
const INPUTS: usize = 29;

/// Packed Eq. (9) flows: log W `[5·S·S]`, then log ρ `[S]`.
fn packed_flows(states: usize) -> usize { CHAIN_FIELDS * states * states + states }

fn pack(flows: DocumentFlows) -> Tensor<2> {
    let [documents, edges, states, _] = flows.transition.dims();
    Tensor::cat(vec![flows.transition.reshape([documents, edges * states * states]), flows.initial], 1)
}

fn unpack(packed: Tensor<1>, states: usize) -> FlowSet {
    let square = CHAIN_FIELDS * states * states;
    let part = |from: usize, count: usize| packed.clone().slice([from..from + count]);
    FlowSet {
        transition: part(0, square).reshape([CHAIN_FIELDS, states, states]), initial: part(square, states),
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

/// ∂ log Z per document in each tensor of the call. A weighted backward
/// contracts the Eq. (9) flows over documents early.
struct InputDerivatives {
    potentials: [Tensor<3>; CHAIN_FIELDS],
    tables: [Tensor<3>; CHAIN_FIELDS],
    gates: Tensor<5>,
    initial_gates: Tensor<2>,
    bytes: [ByteDerivatives; 4],
    byte_sums: [Option<Tensor<3>>; 4],
    virtual_evidence: Option<[Tensor<3>; CHAIN_FIELDS]>,
    flows: Option<Tensor<2>>,
}

struct FieldDerivatives {
    potential: Tensor<3>,
    table: Tensor<3>,
    soft: Option<Tensor<3>>,
    bytes: ByteDerivatives,
    byte_sum: Option<Tensor<3>>,
}

#[derive(Default)]
struct ByteDerivatives {
    factored: Option<ByteAdjoints>,
    #[cfg(test)]
    dense: Option<Tensor<4>>,
}

impl ByteDerivatives {
    fn add(&mut self, law: &ByteLaw, entries: &[ByteEntry], mass: Tensor<1>, temperature: f32) {
        if entries.is_empty() { return; }
        let gradient = mass / f64::from(temperature);
        match law {
            ByteLaw::Factored(law) => {
                // Each selected token normalizes over its legal bytes. Limit the
                // temporary row bank independently of the size of the document.
                let bytes = law.dims()[3];
                let tile = ((1 << 20) / bytes).max(1);
                for (i, entries) in entries.chunks(tile).enumerate() {
                    let next = law.adjoint(entries, gradient.clone().narrow(0, i * tile, entries.len()));
                    self.factored = Some(match self.factored.take() {
                        None => next,
                        Some(previous) => ByteAdjoints {
                            query: previous.query + next.query,
                            source: previous.source + next.source,
                            canonical: previous.canonical.zip(next.canonical).map(|(a, b)| a + b),
                            log_partition: previous.log_partition.zip(next.log_partition).map(|(a, b)| a + b),
                        },
                    });
                }
            }
            #[cfg(test)]
            ByteLaw::Dense(law) => {
                let [documents, slots, tokens, bytes] = law.dims();
                let device = law.device();
                let at = crate::plan::int(entries.iter().map(|&(d, q, p)| {
                    (((d * slots + q) * tokens + p.token) * bytes + p.byte_offset) as i32
                }).collect(), [entries.len()], &device);
                let length = documents * slots * tokens * bytes;
                let previous = self.dense.take().map_or_else(|| Tensor::<1>::zeros([length], &device), |previous| previous.reshape([length]));
                self.dense = Some(previous.select_assign(0, at, gradient, IndexingUpdateOp::Add).reshape(law.dims()));
            }
        }
    }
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

fn endpoint_batches<'a>(rows: &'a EndpointComplementDerivatives, evidence: &[ChainEvidence], factored: bool)
    -> impl Iterator<Item = (bool, Vec<AliasEntry<'a>>, Tensor<2>)> {
    let mut dense = Vec::new();
    let mut sparse = Vec::new();
    for (index, (d, q, points, except)) in rows.entries.iter().enumerate() {
        let structured = !*except && (factored || paired_slot(&evidence[*d], *q));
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
    /// derivatives in every tensor of the call. On the plain device, reusing caller-supplied
    /// `intrinsic`, `transfer`, and `banks` across terms sharing a condition.
    #[allow(clippy::too_many_arguments)]
    fn derivatives_with(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], intrinsic: &Intrinsic,
        transfer: &Transfer, banks: Option<&[FieldBank; CHAIN_FIELDS]>, masked: bool, flows: bool,
        weights: Option<WeightedFlows<'_>>) -> (Tensor<1>, InputDerivatives) {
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
                bytes: std::array::from_fn(|_| ByteDerivatives::default()),
                byte_sums: [None, None, None, None],
                virtual_evidence: self.virtual_evidence.as_ref().map(|v| v.values.each_ref().map(zero)),
                flows: flows.then(|| Tensor::zeros([if weights.is_some() {1} else {documents}, packed_flows(states)], &device)),
            });
        }
        let banks = banks.expect("field banks for a call with slots");
        let inputs = self.inputs_with(evidence, condition, banks, None);
        let pass = forward(&inputs, intrinsic, transfer, true);
        let derivatives = self.swept_derivatives(evidence, condition, banks, &inputs, intrinsic, transfer, &pass, masked, flows, weights);
        (pass.log_evidence, derivatives)
    }

    /// `derivatives` from `pass`, the kept forward sweep of `inputs` (this call's inputs of
    /// `evidence` under `condition`, built from `banks`).
    #[allow(clippy::too_many_arguments)]
    fn swept_derivatives(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS],
        inputs: &ChainInputs, intrinsic: &Intrinsic, transfer: &Transfer, pass: &Forward, masked: bool, flows: bool,
        weights: Option<WeightedFlows<'_>>) -> InputDerivatives {
        let (documents, slots, states) = self.dims();
        let device = self.gates.device();
        let classes: [usize; CHAIN_FIELDS] = std::array::from_fn(|field| self.potentials[field].dims()[2]);
        let swept = match weights {
            Some(weights) => backward_weighted(inputs, intrinsic, transfer, pass, flows, weights),
            None => backward(inputs, intrinsic, transfer, pass, Some(Differentiate { posterior: false, flows })),
        };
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
            let mut byte_derivative = ByteDerivatives::default();
            let mut sum_derivative: Option<Tensor<3>> = None;
            let mut record = |entries: &[ByteEntry], mass: Tensor<1>| {
                let Some(law) = bank.byte_law.as_ref() else { return; };
                if masked {
                    let allowed: Vec<(usize, ByteEntry)> = entries.iter().copied().enumerate()
                        .filter(|&(_, (d, q, _))| condition[d].fields.get(q)
                            .is_some_and(|fields| matches!(fields[field], FieldEvidence::Hidden))).collect();
                    if allowed.len() != entries.len() {
                        if allowed.is_empty() { return; }
                        let at = crate::plan::int(allowed.iter().map(|&(i, _)| i as i32).collect(), [allowed.len()], &device);
                        let entries = allowed.into_iter().map(|(_, entry)| entry).collect::<Vec<_>>();
                        byte_derivative.add(law, &entries, mass.select(0, at), self.temperature);
                        return;
                    }
                }
                byte_derivative.add(law, entries, mass, self.temperature);
            };
            let add = IndexingUpdateOp::Add;
            let token_gradient = |points: &[ByteEntry], values: Tensor<1>| {
                let at = crate::plan::int(points.iter().map(|&(d, q, p)| ((d * slots + q) * classes + p.token) as i32)
                    .collect(), [points.len()], &device);
                Tensor::<1>::zeros([documents * slots * classes], &device)
                    .select_assign(0, at, values, add).reshape([documents, slots, classes])
            };
            if let Some(endpoint) = endpoint_values[field].take() {
                let count = endpoint.entries.len();
                let index = |values: Vec<i32>| crate::plan::int(values, [count], &device);
                let slot_at = index(endpoint.entries.iter().map(|&(d, q, _)| (d * slots + q) as i32).collect());
                let table_at = index(endpoint.entries.iter().map(|&(d, _, p)| (d * classes + p.token) as i32).collect());
                let mass = endpoint.derivative.clone().sum_dim(1).reshape([count]);
                let token = token_gradient(&endpoint.entries, mass.clone());
                score = score + token.clone();
                table = table + Tensor::<2>::zeros([documents * classes, states], &device)
                    .select_assign(0, table_at, endpoint.derivative.clone(), add).reshape([documents, classes, states]);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, slot_at, endpoint.derivative.neg(), add).reshape([documents, slots, states]);
                record(&endpoint.entries, mass);
                sum_derivative = Some(token.neg());
            }
            if let Some(endpoint) = endpoint_rows[field].take() {
                let count = endpoint.entries.len();
                let factored = matches!(&bank.byte_law, Some(ByteLaw::Factored(_)));
                for (sparse, entries, incoming) in endpoint_batches(&endpoint, evidence, factored) {
                    let token = if sparse {
                        let mut table_rows = Some(table.reshape([documents * classes, states]));
                        let mut token = None;
                        sparse_endpoint_masses(bank, &entries, incoming, false, |points, mass| {
                            let at = crate::plan::int(points.iter().map(|&(d, _, p)| (d * classes + p.token) as i32)
                                .collect(), [points.len()], &device);
                            table_rows = Some(table_rows.take().expect("table gradient").select_assign(0, at, mass.clone(), add));
                            let scalar = mass.sum_dim(1).reshape([points.len()]);
                            record(points, scalar.clone());
                            let part = token_gradient(points, scalar);
                            token = Some(match token.take() { Some(prev) => prev + part, None => part });
                        });
                        table = table_rows.expect("table gradient").reshape([documents, classes, states]);
                        let Some(token) = token else { continue; };
                        token
                    } else {
                        // Complements may contain every legal endpoint. Read one
                        // selected slot at a time, keeping no padded byte rectangle.
                        let byte_classes = bank.byte_law.as_ref().expect("endpoint byte law").dims()[3];
                        let mut token_parts = Vec::with_capacity(entries.len());
                        for (row, &(d, q, _, _)) in entries.iter().enumerate() {
                            let (token, mass, entry_table) = endpoint_derivatives(
                                bank, &entries[row..row+1], incoming.clone().narrow(0, row, 1));
                            table = table + entry_table;
                            let points: Vec<_> = (0..classes).flat_map(|t| (0..byte_classes).map(move |byte_offset| {
                                (d, q, crate::pointer::PointerEndpoint { token: t, byte_offset })
                            })).collect();
                            record(&points, mass.reshape([classes * byte_classes]));
                            token_parts.push(token);
                        }
                        let at = crate::plan::int(entries.iter().map(|&(d, q, _, _)| (d * slots + q) as i32).collect(),
                            [entries.len()], &device);
                        Tensor::<2>::zeros([documents * slots, classes], &device)
                            .select_assign(0, at, Tensor::cat(token_parts, 0), add).reshape([documents, slots, classes])
                    };
                    score = score + token.clone();
                    sum_derivative = Some(match sum_derivative.take() {
                        Some(sum) => sum - token,
                        None => token.neg(),
                    });
                }
                let at = crate::plan::int(endpoint.entries.iter().map(|(d, q, _, _)| (d * slots + q) as i32).collect(),
                    [count], &device);
                normaliser = normaliser + Tensor::<2>::zeros([documents * slots, states], &device)
                    .select_assign(0, at, endpoint.derivative.neg(), add).reshape([documents, slots, states]);
            }
            if let Some(ordered) = ordered_endpoints[field].take() {
                let (token, ordered_table, ordered_normaliser) = ordered.into_sparse_gradients(1.0, &device, record);
                score = score + token.clone();
                table = table + ordered_table;
                normaliser = normaliser + ordered_normaliser;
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
                if let Some(sum) = sum_derivative.as_mut() { *sum = sum.clone().mask_fill(fixed.clone(), 0.0); }
            }
            let soft = self.virtual_evidence.as_ref().map(|_| score.mask_fill(fixed, 0.0));
            FieldDerivatives { potential, table: table + prior_table, soft, bytes: byte_derivative, byte_sum: sum_derivative }
        };
        let mut fields: [FieldDerivatives; CHAIN_FIELDS] = std::array::from_fn(field);
        let virtual_evidence = self.virtual_evidence.as_ref().map(|_| {
            std::array::from_fn(|field| fields[field].soft.clone().expect("soft evidence"))
        });
        InputDerivatives {
            potentials: std::array::from_fn(|field| fields[field].potential.clone()),
            tables: std::array::from_fn(|field| fields[field].table.clone()),
            bytes: std::array::from_fn(|field| std::mem::take(&mut fields[field + 1].bytes)),
            byte_sums: std::array::from_fn(|field| fields[field + 1].byte_sum.take()),
            gates: derivatives.gates.expect("gate derivatives"), initial_gates: derivatives.initial_gates.expect("initial gate derivatives"),
            virtual_evidence, flows: derivatives.flows.map(pack),
        }
    }

    /// The log posterior masses of each field's values under `evidence` (`pass`, the kept forward
    /// sweep of `inputs`, built from `banks`): the relation law `[Dd,Qm,R]` with EMPTY at the
    /// no-relation class, the alias laws `[Dd,Qm,N+1,C]`, and the β messages entering each slot's
    /// EMPTY branch. Every sum runs in log space, so a legal value keeps its log mass however far
    /// below f32's range it lies; a value outside the law's support is −∞. Endpoint masses include
    /// positive tuples only; inactive endpoints belong to the relation's EMPTY mass.
    fn swept_log_posteriors<const ENDPOINTS: bool, const ALIASES: bool>(&self, evidence: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS], inputs: &ChainInputs,
        intrinsic: &Intrinsic, transfer: &Transfer, pass: &Forward) -> (Tensor<3>, [(Tensor<3>, Option<Tensor<4>>); 4], Vec<(Tensor<2>, Tensor<1>)>) {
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
            let byte_law=bank.byte_law.as_ref().expect("endpoint byte law");
            let byte_classes=byte_law.dims()[3];
            let mut aliases=ALIASES.then(|| {
                // An explicit alias posterior spreads each token's mass over its legal bytes.
                let bytes=byte_law.dense()/f64::from(bank.byte_temperature);
                let shift=finite_shift(bytes.clone().max_dim(3));
                let total=safe_log((bytes.clone()-shift.clone()).exp().sum_dim(3))+shift;
                let share=(bytes.clone()-finite_shift(total)).mask_fill(bytes.equal_elem(f32::NEG_INFINITY),f32::NEG_INFINITY);
                token.clone().unsqueeze_dim::<4>(3)+share
            });
            let point_index=|(d,q,p):ByteEntry| {
                let at=(d*slots+q)*classes+p.token;
                if ALIASES {at*byte_classes+p.byte_offset} else {at}
            };
            let mut add_points=|indices:&[usize],masses:Tensor<2>| {
                if let Some(previous)=aliases.take() {
                    let part=log_scatter(masses,indices,rows*classes*byte_classes).reshape([documents,slots,classes,byte_classes]);
                    aliases=Some(log_add(previous,part));
                } else {
                    let part=log_scatter(masses,indices,rows*classes).reshape([documents,slots,classes]);
                    token=log_add(token.clone(),part);
                }
            };
            if let Some(endpoint)=derivatives.endpoint_values[field].take() {
                let indices=endpoint.entries.into_iter().map(point_index).collect::<Vec<_>>();
                let masses=log_total(endpoint.derivative).reshape([indices.len(),1]);
                add_points(&indices,masses);
            }
            if let Some(sets)=sets {
                let factored=matches!(byte_law,ByteLaw::Factored(_));
                for (sparse,entries,incoming) in endpoint_batches(&sets,evidence,factored) {
                    if sparse {
                        let mut indices=Vec::new();
                        let mut parts=Vec::new();
                        sparse_endpoint_masses(bank,&entries,incoming,true,|points,mass| {
                            indices.extend(points.iter().copied().map(point_index));
                            parts.push(log_total(mass).reshape([points.len(),1]));
                        });
                        if !parts.is_empty() { add_points(&indices,Tensor::cat(parts,0)); }
                    } else {
                        // Only selected complement rows need their byte support.
                        for (row,&(d,q,_,_)) in entries.iter().enumerate() {
                            let (token_rows,byte_rows)=endpoint_log_masses(bank,&entries[row..row+1],incoming.clone().narrow(0,row,1));
                            let (width,masses)=if ALIASES {(classes*byte_classes,byte_rows.reshape([classes*byte_classes,1]))}
                                else {(classes,token_rows.reshape([classes,1]))};
                            let first=(d*slots+q)*width;
                            let at=(first..first+width).collect::<Vec<_>>();
                            add_points(&at,masses);
                        }
                    }
                }
            }
            if let Some(ordered)=derivatives.ordered_endpoints[field].take() {
                if let Some(previous)=aliases.take() { aliases=Some(ordered.merge_aliases(previous)); }
                else { token=ordered.merge_tokens(token); }
            }
            (token,aliases)
        };
        let relation=law(RELATION).0;
        let endpoints=if ENDPOINTS {std::array::from_fn(|field|law(field+1))}
            else {std::array::from_fn(|_| (Tensor::zeros([0,0,0],&self.gates.device()),None))};
        (relation,endpoints,swept.empty_beta)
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
        let (log_z,relation,endpoints)=self.log_laws_between::<true,true>(evidence,condition,boundary,prior_transfer);
        (log_z,relation,endpoints.map(|(_,aliases)|aliases.expect("endpoint aliases")))
    }

    pub(crate) fn log_relation_between(&self,evidence:&[ChainEvidence],condition:&[ChainEvidence],boundary:Option<Boundary>,
        prior_transfer:Option<&Transfer>)->Tensor<3> {
        self.log_laws_between::<false,false>(evidence,condition,boundary,prior_transfer).1
    }

    fn log_laws_between<const ENDPOINTS:bool,const ALIASES:bool>(&self,evidence:&[ChainEvidence],condition:&[ChainEvidence],boundary:Option<Boundary>,
        prior_transfer:Option<&Transfer>)->(Tensor<1>,Tensor<3>,[(Tensor<3>,Option<Tensor<4>>);4]) {
        let call = self.conditioned_bytes(condition);
        let (documents, slots, _) = call.dims();
        let device = call.gates.device();
        if slots == 0 {
            return (Tensor::zeros([documents], &device), Tensor::zeros(call.potentials[RELATION].dims(), &device),
                std::array::from_fn(|field| (Tensor::zeros(call.potentials[field+1].dims(),&device),
                    ALIASES.then(|| Tensor::zeros(call.byte_dims(field), &device)))));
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
        let (relation,endpoints,_)=call.swept_log_posteriors::<ENDPOINTS,ALIASES>(evidence,&banks,&inputs,&intrinsic,transfer,&pass);
        (pass.log_evidence,relation,endpoints)
    }

    /// `log_posteriors` of `condition` under itself from a pass's kept forward sweep `pass` of
    /// `inputs` (this conditioned call's inputs of `condition` under itself, built from `banks`):
    /// the relation and alias log laws and the β messages entering each slot's EMPTY branch that
    /// the backward sweep forms on the way. The call has slots.
    pub(crate) fn swept_log_posterior_laws(&self, condition: &[ChainEvidence], banks: &[FieldBank; CHAIN_FIELDS], inputs: &ChainInputs,
        transfer: &Transfer, pass: &Forward) -> (Tensor<3>, [Tensor<4>; 4], Vec<(Tensor<2>, Tensor<1>)>) {
        let (relation,endpoints,right)=self.swept_log_posteriors::<true,true>(condition,banks,inputs,&self.intrinsic(),transfer,pass);
        (relation,endpoints.map(|(_,aliases)|aliases.expect("endpoint aliases")),right)
    }

    /// Token-only posterior for matching and other consumers that do not need raw aliases.
    pub(crate) fn swept_log_token_laws(&self,evidence:&[ChainEvidence],banks:&[FieldBank;CHAIN_FIELDS],
        inputs:&ChainInputs,transfer:&Transfer,pass:&Forward)->(Tensor<3>,[Tensor<3>;4],Vec<(Tensor<2>,Tensor<1>)>) {
        let (relation,endpoints,right)=self.swept_log_posteriors::<true,false>(evidence,banks,inputs,&self.intrinsic(),transfer,pass);
        (relation,endpoints.map(|(tokens,_)|tokens),right)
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
        let condition = &terms.first().expect("a likelihood term").condition;
        debug_assert!(terms.iter().all(|term| &term.condition == condition), "one byte law and bank set for all likelihood terms");
        debug_assert!(shared_condition.is_none() || terms[0].evidence == *condition,
            "the shared likelihood term is the condition itself");
        let call = self.conditioned_bytes(condition);
        let device = call.gates.device();
        let (documents, slots, states) = call.dims();
        let mut inputs: Vec<DispatchTensor> = Vec::with_capacity(INPUTS);
        inputs.extend(call.potentials.iter().map(|t| t.clone().into_dispatch()));
        inputs.extend(call.tables.iter().map(|t| t.clone().into_dispatch()));
        inputs.push(call.gates.clone().into_dispatch());
        inputs.push(call.initial_gates.clone().into_dispatch());
        inputs.push(call.log_initial.clone().into_dispatch());
        let weights = call.role_log_transitions.clone().unwrap_or_else(|| call.log_transition.clone().unsqueeze_dim::<3>(0));
        inputs.push(weights.into_dispatch());
        if let Some(virtual_evidence) = &call.virtual_evidence {
            inputs.extend(virtual_evidence.values.iter().map(|t| t.clone().into_dispatch()));
        }
        let placeholder = || Tensor::<1>::zeros([1], &device).into_dispatch();
        if call.virtual_evidence.is_none() { inputs.extend((0..CHAIN_FIELDS).map(|_| placeholder())); }
        let byte_layout = call.query_source.as_ref().and_then(|source| source.laws.as_ref()).map(|laws| {
            let first = &laws[0];
            let query = Tensor::stack(laws.iter().map(|law| law.query.clone()).collect(), 1);
            inputs.push(Tensor::<4>::into_dispatch(query));
            inputs.push(first.source.clone().into_dispatch());
            let tilt = first.tilt.as_ref().map(|first| {
                let stack = |select: fn(&ByteTilt) -> &Tensor<3>| -> Tensor<4> {
                    Tensor::stack(laws.iter().map(|law| select(law.tilt.as_ref().expect("a tilt for every byte law")).clone()).collect(), 1)
                };
                inputs.push(stack(|tilt| &tilt.canonical).into_dispatch());
                inputs.push(stack(|tilt| &tilt.log_partition).into_dispatch());
                (first.alias.clone().inner(), first.temperature)
            });
            if tilt.is_none() { inputs.extend((0..2).map(|_| placeholder())); }
            ByteLayout { outside: first.outside.clone().inner(), tilt }
        });
        if byte_layout.is_none() {
            #[cfg(test)]
            inputs.extend(call.byte_log_probabilities.iter().map(|t| t.clone().into_dispatch()));
            #[cfg(not(test))]
            inputs.extend((0..4).map(|_| placeholder()));
        }
        if let Some(sums) = &call.byte_sums {
            inputs.extend(sums.iter().map(|t| t.clone().into_dispatch()));
        } else { inputs.extend((0..4).map(|_| placeholder())); }
        let perturbations: Vec<Tensor<1>> = if flows {
            assert_eq!(terms.len(), 2, "flows of the condition and joint terms");
            terms.iter().map(|_| Tensor::<1>::zeros([packed_flows(states)], &device).require_grad()).collect()
        } else { Vec::new() };
        inputs.extend(perturbations.iter().map(|t| t.clone().into_dispatch()));
        if !flows { inputs.extend((0..2).map(|_| placeholder())); }
        // All event coordinates and tensors are now in document layout.
        let owners = call.documents.iter().enumerate().map(|(d, document)| ChainDocument {
            row: d, source_document: document.source_document, slots: (0..call.counts[d]).collect(),
        }).collect();
        let likelihood = Arc::new(Likelihood {
            documents: owners, counts: call.counts.clone(), no_relation: call.no_relation, groups: call.groups,
            rows: documents, queries: slots, temperature: call.temperature, virtual_evidence: call.virtual_evidence.is_some(),
            byte_sums: call.byte_sums.is_some(), byte_layout, role_log_transitions: call.role_log_transitions.is_some(),
            endpoint_order: call.endpoint_order.clone(), terms, masked, flows, shared_condition,
        });
        let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
            a20, a21, a22, a23, a24, a25, a26, a27, a28]: [DispatchTensor; INPUTS] =
            inputs.try_into().unwrap_or_else(|_| unreachable!("every likelihood input"));
        let value = <burn::backend::Dispatch as LikelihoodOps>::chain_likelihood(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12,
            a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, likelihood);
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
        (event(target, shared.clone()), event(other_target, shared))
    }

    /// Σ_d weight_d · ∂ log Z(evidence_d)/∂ log ω, one sweep per term, on the plain device.
    fn weighted_flows(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> FlowSet {
        assert_eq!(weights.len(), self.documents.len());
        let device = self.gates.device();
        let states = self.dims().2;
        let weights = float(weights.iter().map(|&weight| weight as f32).collect(), [weights.len()], &device);
        let evidence=self.compact_evidence(evidence);
        let condition=self.compact_evidence(condition);
        let call = self.conditioned_bytes(&condition);
        let intrinsic = call.intrinsic();
        let transfer = call.transfer(&intrinsic);
        let inputs = call.inputs(&evidence, &condition);
        let pass = likelihood_forward(&inputs, &intrinsic, &transfer, None);
        let d = backward_weighted(&inputs, &intrinsic, &transfer, &pass, true,
            WeightedFlows { documents: &weights, flows_only: true }).derivatives.expect("flow sweep");
        unpack(pack(d.flows.expect("flows")).reshape([packed_flows(states)]), states)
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
    let (gates, initial_gates) = (take::<B, 5>(&mut inputs), take::<B, 2>(&mut inputs));
    let (log_initial, weights) = (take(&mut inputs), take::<B, 3>(&mut inputs));
    let states = weights.dims()[1];
    let log_transition = weights.clone().narrow(0, 0, 1).reshape([states, states]);
    let role_log_transitions = likelihood.role_log_transitions.then_some(weights);
    let virtual_evidence = if likelihood.virtual_evidence {
        Some(VirtualEvidence { values: std::array::from_fn(|_| take::<B, 3>(&mut inputs)), byte_factors: None })
    } else {
        for _ in 0..CHAIN_FIELDS { inputs.next().expect("soft evidence placeholder"); }
        None
    };
    let query_source = if let Some(layout) = &likelihood.byte_layout {
        let query = take::<B, 4>(&mut inputs);
        let source = take::<B, 3>(&mut inputs);
        let [documents, _, slots, bytes] = query.dims();
        let field = |stack: &Tensor<4>, f| stack.clone().narrow(1, f, 1).reshape([documents, slots, stack.dims()[3]]);
        let tilt = if let Some((alias, temperature)) = &layout.tilt {
            Some((alias, *temperature, take::<B, 4>(&mut inputs), take::<B, 4>(&mut inputs)))
        } else {
            for _ in 0..2 { inputs.next().expect("byte tilt placeholder"); }
            None
        };
        let laws = std::array::from_fn(|f| FactoredByteLaw {
            query: query.clone().narrow(1, f, 1).reshape([documents, slots, bytes]),
            source: source.clone(), outside: layout.outside.clone(),
            tilt: tilt.as_ref().map(|(alias, temperature, canonical, partition)| ByteTilt {
                canonical: field(canonical, f), log_partition: field(partition, f),
                alias: (*alias).clone(), temperature: *temperature,
            }),
        });
        Some(QuerySource { source, outside: layout.outside.clone(), tokens: Arc::new(Vec::new()), laws: Some(laws) })
    } else { None };
    #[cfg(test)]
    let byte_log_probabilities = if query_source.is_none() {
        std::array::from_fn(|_| take::<B, 4>(&mut inputs))
    } else {
        std::array::from_fn(|_| Tensor::zeros([0, 0, 0, 0], &gates.device()))
    };
    #[cfg(not(test))]
    if query_source.is_none() {
        for _ in 0..4 { inputs.next().expect("byte law placeholder"); }
    }
    let byte_sums = if likelihood.byte_sums {
        Some(std::array::from_fn(|_| take::<B, 3>(&mut inputs)))
    } else {
        for _ in 0..4 { inputs.next().expect("byte sum placeholder"); }
        None
    };
    ChainCall {
        documents: likelihood.documents.clone(), counts: likelihood.counts.clone(), no_relation:likelihood.no_relation, potentials, tables, gates,
        initial_gates, virtual_evidence, log_initial, log_transition,
        groups: likelihood.groups, rows: likelihood.rows, queries: likelihood.queries, temperature: likelihood.temperature,
        byte_sums, #[cfg(test)] byte_log_probabilities, query_source, endpoint_layout:None,
        endpoint_order: likelihood.endpoint_order.clone(), role_log_transitions,
    }
}

fn primitive<B: Backend, const D: usize>(tensor: Tensor<D>) -> FloatTensor<B> where DispatchTensor: DispatchKindConversion<B> {
    tensor.try_into_primitive::<B>().expect("a plain-device tensor of the operation's backend")
}

fn likelihood_banks(call: &ChainCall, likelihood: &Likelihood) -> Arc<[FieldBank; CHAIN_FIELDS]> {
    let build = || Arc::new(call.banks(&likelihood.terms[0].condition));
    match &likelihood.shared_condition {
        Some(shared) => shared.lock().expect("paired condition cache").banks.get_or_insert_with(build).clone(),
        None => build(),
    }
}

/// The value alone, for calls without gradient.
fn evaluate<B: Backend>(inputs: Vec<FloatTensor<B>>, likelihood: &Likelihood) -> FloatTensor<B> where DispatchTensor: DispatchKindConversion<B> {
    let call = rebuild::<B>(inputs, likelihood);
    if call.dims().1==0 {
        for term in &likelihood.terms { call.inputs(&term.evidence, &term.condition); }
        return primitive::<B,1>(Tensor::zeros([call.documents.len()],&call.gates.device()));
    }
    let intrinsic = call.intrinsic();
    let transfer = call.transfer(&intrinsic);
    let banks = likelihood_banks(&call, likelihood);
    let mut value: Option<Tensor<1>> = None;
    for (index,term) in likelihood.terms.iter().enumerate() {
        let sweep = || {
            let inputs = call.inputs_with(&term.evidence, &term.condition, &banks, None);
            forward(&inputs, &intrinsic, &transfer, false).log_evidence
        };
        let log_z = if let Some(shared) = likelihood.shared_condition.as_ref().filter(|_| index==0) {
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
        a24: FloatTensor<Self>, a25: FloatTensor<Self>, a26: FloatTensor<Self>, a27: FloatTensor<Self>, a28: FloatTensor<Self>,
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
            a24: FloatTensor<Self>, a25: FloatTensor<Self>, a26: FloatTensor<Self>, a27: FloatTensor<Self>, a28: FloatTensor<Self>,
            $likelihood: Arc<Likelihood>) -> FloatTensor<Self> {
            let $inputs = vec![a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                a21, a22, a23, a24, a25, a26, a27, a28];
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

#[derive(Debug)]
struct KeptTerm {
    inputs: ChainInputs,
    pass: Forward,
}

#[derive(Debug, Clone)]
struct LikelihoodMessages {
    call: ChainCall,
    shapes: Vec<Vec<usize>>,
    intrinsic: Intrinsic,
    transfer: Transfer,
    banks: Option<Arc<[FieldBank; CHAIN_FIELDS]>>,
    terms: Vec<Option<Arc<KeptTerm>>>,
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
    let banks = (call.dims().1>0).then(|| likelihood_banks(&call, &likelihood));
    let mut terms = Vec::with_capacity(likelihood.terms.len());
    let mut value: Option<Tensor<1>> = None;
    let mut normalisers = None;
    for (t, term) in likelihood.terms.iter().enumerate() {
        let (log_z, kept) = if call.dims().1 == 0 {
            assert_eq!(term.evidence.len(), call.documents.len(), "one evidence per chain document");
            assert_eq!(term.condition.len(), call.documents.len(), "one condition per chain document");
            for document in &term.evidence { assert!(document.fields.is_empty(), "evidence covers zero slots"); }
            (Tensor::zeros([call.documents.len()], &call.gates.device()), None)
        } else {
            let sweep = || {
                let inputs = call.inputs_with(&term.evidence, &term.condition, banks.as_deref().expect("field banks"), None);
                let pass = likelihood_forward(&inputs, &intrinsic, &transfer, normalisers.clone());
                Arc::new(KeptTerm { inputs, pass })
            };
            let kept = if let Some(shared) = likelihood.shared_condition.as_ref().filter(|_| t == 0) {
                shared.lock().expect("paired condition cache").kept.get_or_insert_with(sweep).clone()
            } else { sweep() };
            normalisers = Some(kept.pass.log_normalisers.clone());
            (kept.pass.log_evidence.clone(), Some(kept))
        };
        let term_value = log_z * term.sign;
        value = Some(match value.take() { Some(sum) => sum + term_value, None => term_value });
        terms.push(kept);
    }
    (primitive::<B, 1>(value.expect("a term")), LikelihoodMessages { call, shapes, intrinsic, transfer, banks, terms, likelihood })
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
                &saved.shapes, Some(&saved), Some(&weight)).1,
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
    saved: Option<&LikelihoodMessages>, weight: Option<&Tensor<1>>) -> (Tensor<1>, Vec<Option<Derivative>>) {
    let count = input_shapes.len();
    let documents = call.documents.len();
    let mut value: Option<Tensor<1>> = None;
    let mut derivatives: Vec<Option<Derivative>> = vec![None; count];
    let mut add = |index: usize, tensor: Tensor<2>, shape: Vec<usize>, shared: bool, sign: f32| {
        let tensor = tensor * sign;
        if shared && weight.is_some() {
            // Weighted shared gradients were summed inside the pair products.
            debug_assert_eq!(tensor.dims()[0], 1);
            let gradient = match derivatives[index].take() {
                Some(Derivative::Reduced { gradient: previous, .. }) => previous + tensor,
                _ => tensor,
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
    let built;
    let (intrinsic,transfer) = match saved {
        Some(saved) => (&saved.intrinsic, &saved.transfer),
        None => {
            let intrinsic = call.intrinsic();
            let transfer = call.transfer(&intrinsic);
            built = (intrinsic,transfer);
            (&built.0,&built.1)
        }
    };
    let banks = saved.map(|saved| saved.banks.clone()).unwrap_or_else(||
        (call.dims().1>0).then(|| likelihood_banks(call, likelihood)));
    for (t, term) in likelihood.terms.iter().enumerate() {
        let weights = weight.map(|documents| WeightedFlows { documents, flows_only: false });
        let (log_z, d) = if let Some(kept) = saved.and_then(|saved| saved.terms[t].as_deref()) {
            let d = call.swept_derivatives(&term.evidence, &term.condition, banks.as_deref().expect("field banks"), &kept.inputs,
                intrinsic, transfer, &kept.pass, likelihood.masked, likelihood.flows, weights);
            (kept.pass.log_evidence.clone(), d)
        } else {
            call.derivatives_with(&term.evidence, &term.condition, intrinsic, transfer, banks.as_deref(), likelihood.masked, likelihood.flows, weights)
        };
        value = Some(match value.take() { Some(sum) => sum + log_z.clone() * term.sign, None => log_z * term.sign });
        let mut put = |index: usize, (tensor, shape): (Tensor<2>, Vec<usize>)| add(index, tensor, shape, false, term.sign);
        for field in 0..CHAIN_FIELDS {
            put(field, flat(d.potentials[field].clone(), documents));
            put(CHAIN_FIELDS + field, flat(d.tables[field].clone(), documents));
        }
        if likelihood.byte_layout.is_some() && d.bytes.iter().any(|field| field.factored.is_some()) {
            let stack = |index: usize, select: fn(&ByteAdjoints) -> Option<&Tensor<3>>| -> Tensor<4> {
                let shape = &input_shapes[index];
                Tensor::stack(d.bytes.iter().map(|field| field.factored.as_ref().and_then(select).cloned()
                    .unwrap_or_else(|| Tensor::zeros([shape[0], shape[2], shape[3]], &call.gates.device()))).collect(), 1)
            };
            put(BYTES, flat(stack(BYTES, |gradient| Some(&gradient.query)), documents));
            let source = d.bytes.iter().filter_map(|field| field.factored.as_ref().map(|gradient| gradient.source.clone()))
                .reduce(|total, part| total + part).expect("a byte source adjoint");
            put(BYTES + 1, flat(source, documents));
            if likelihood.byte_layout.as_ref().is_some_and(|layout| layout.tilt.is_some()) {
                put(BYTES + 2, flat(stack(BYTES + 2, |gradient| gradient.canonical.as_ref()), documents));
                put(BYTES + 3, flat(stack(BYTES + 3, |gradient| gradient.log_partition.as_ref()), documents));
            }
        }
        for field in 0..4 {
            #[cfg(test)]
            if let Some(bytes) = &d.bytes[field].dense { put(BYTES + field, flat(bytes.clone(), documents)); }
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
    }
    debug_assert!(derivatives[OMEGA..OMEGA + 2].iter().all(Option::is_none));
    for idx in (BYTES..BYTES + 4).chain(BYTE_SUMS..BYTE_SUMS + 4) {
        if derivatives[idx].is_none() {
            derivatives[idx] = Some(Derivative::Zero { shape: input_shapes[idx].clone() });
        }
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

#[cfg(all(test, debug_assertions))]
#[test]
#[should_panic(expected = "one byte law and bank set for all likelihood terms")]
fn wave4a_likelihood_rejects_mixed_term_conditions_cpu() {
    let call = crate::chain_oracle::Toy::random(149,1,2,1,2,1,false).call(&Device::cpu());
    let hidden = vec![ChainEvidence::hidden(1)];
    let mut revealed = hidden.clone();
    revealed[0].fields[0][RELATION] = FieldEvidence::Values(vec![1]);
    call.likelihood(vec![
        Term { evidence: hidden.clone(), condition: hidden, sign: 1.0 },
        Term { evidence: revealed.clone(), condition: revealed, sign: -1.0 },
    ],true,false);
}
