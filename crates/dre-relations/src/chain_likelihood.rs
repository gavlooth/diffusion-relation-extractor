//! The likelihood queries of the chain (ℓ(e), the event NLL and the Eq. (9) flows) as one
//! custom autodiff operation. Its inputs are the call's head outputs (ψ/γ, the π tables,
//! the gate grid, stop and start gates, soft evidence); its forward runs the recursion and
//! one backward sweep on the plain device and keeps only each input's derivative of every
//! document's value, so autodiff never records the recursion. Its backward returns those
//! derivatives times the incoming weight of each document.
//!
//! The derivatives are closed forms over the sweep's posteriors: a leaf's is α ∘ e^leaf ∘ β / Z
//! per state; ψ's is the posterior mass of each value minus its share of the Eq. (10)
//! normaliser under the state posterior; the gate grid's is the expected count of each
//! gated transition minus its share of the row normaliser n_i; stop, continue and start
//! gates likewise. The Eq. (9) flows are the derivatives in log ω with the local normalisers
//! held; they reach the caller as the gradient of a zero perturbation of log ω.
use std::sync::Arc;

use burn::backend::{Backend, DispatchKindConversion, DispatchTensor, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
        ops::{Backward, NodeGuard, Ops, OpsKind}},
    tensor::FloatTensor};
use burn::prelude::*;

use crate::chain_circuit::*;
use crate::chain_kernels::{Differentiate, DocumentFlows, backward, complement_derivatives, forward, log_product_derivative};
use crate::plan::float;

/// What a likelihood call computes: Σ_t sign_t ℓ(evidence_t | condition_t) per document.
#[derive(Debug, Clone)]
struct Term { evidence: Vec<ChainEvidence>, condition: Vec<ChainEvidence>, sign: f32 }

/// The host part of one likelihood call: the call's layout and its terms.
#[derive(Debug)]
pub(crate) struct Likelihood {
    documents: Vec<ChainDocument>,
    counts: Vec<usize>,
    ends: Vec<crate::plan::CanvasEnd>,
    groups: usize,
    rows: usize,
    queries: usize,
    temperature: f32,
    virtual_evidence: bool,
    terms: Vec<Term>,
    /// ψ of fields revealed in each term's condition carry no gradient (S2 A.1).
    masked: bool,
    /// The two inputs after the soft evidence are the zero log-ω perturbations of the
    /// condition and joint terms.
    flows: bool,
}

/// Inputs in order: ψ/γ ×5, π tables ×5, gates, stop gates, start gates, s₀ gate, log ρ, log W,
/// stop logits, s₀ logit, soft evidence ×5 and END factors, the two flow perturbations; an
/// input the call lacks (soft evidence at call 1, perturbations without flows) is a `[1]` zero.
const OMEGA: usize = 14;
const VIRTUAL: usize = 18;
const FLOWS: usize = 24;
const INPUTS: usize = 26;

/// Packed Eq. (9) flows: log W `[S·S]`, log ρ, log s, log(1 − s) `[S]` each, the slot-0 pair `[2]`.
fn packed_flows(states: usize) -> usize { states * states + 3 * states + 2 }

fn pack(flows: DocumentFlows) -> Tensor<2> {
    let [documents, states, _] = flows.transition.dims();
    Tensor::cat(vec![flows.transition.reshape([documents, states * states]), flows.initial, flows.stop, flows.cont,
        flows.stop_initial], 1)
}

fn unpack(packed: Tensor<1>, states: usize) -> FlowSet {
    let square = states * states;
    let part = |from: usize, count: usize| packed.clone().slice([from..from + count]);
    FlowSet {
        transition: part(0, square).reshape([states, states]), initial: part(square, states),
        stop: part(square + states, states), cont: part(square + 2 * states, states), stop_initial: part(square + 3 * states, 2),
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
struct InputDerivatives {
    potentials: [Tensor<3>; CHAIN_FIELDS],
    tables: [Tensor<3>; CHAIN_FIELDS],
    gates: Tensor<4>,
    stop_gates: Tensor<3>,
    initial_gates: Tensor<2>,
    stop_initial_gate: Tensor<1>,
    virtual_evidence: Option<([Tensor<3>; CHAIN_FIELDS], Tensor<3>)>,
    flows: Option<Tensor<2>>,
}

impl ChainCall {
    /// log Z of one evidence under its condition per document, with the closed-form
    /// derivatives in every tensor of the call. On the plain device.
    fn derivatives(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], masked: bool, flows: bool)
        -> (Tensor<1>, InputDerivatives) {
        let (documents, slots, states) = self.dims();
        let device = self.gates.device();
        let intrinsic = self.intrinsic();
        let transfer = self.transfer(&intrinsic);
        let inputs = self.inputs(evidence, condition);
        let pass = forward(&inputs, &intrinsic, &transfer, true);
        let classes = std::array::from_fn(|field| self.potentials[field].dims()[2]);
        let derivatives = backward(&inputs, &intrinsic, &transfer, &pass, Some(Differentiate { flows, classes })).derivatives
            .expect("a sweep that differentiates");
        let banks = self.banks(condition);
        let padded = self.padded();
        let mut values = derivatives.values;
        let mut complements = derivatives.complements;
        let field = |field: usize| {
            let bank = &banks[field];
            let classes = classes[field];
            let (event, unit) = self.leaf_event(bank, evidence, field, &padded);
            let leaf = derivatives.leaves[field].clone().mask_fill(unit.expand([documents, slots, states]), 0.0);
            let (event_score, event_table) = log_product_derivative(event, bank.table.clone(), leaf.clone());
            let mut score = event_score;
            let mut table = event_table;
            let mut normaliser = leaf.neg();
            // Program entries of one value: leaf = score + log π row − normaliser.
            if let Some(value) = values[field].take() {
                score = score + value.score.reshape([documents, slots, classes]);
                table = table + value.table.reshape([documents, classes, states]);
                normaliser = normaliser + value.normaliser.reshape([documents, slots, states]);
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
            // Eq. (10)'s normaliser: each value's prior share under the state posterior, subtracted.
            let (prior_score, prior_table) = log_product_derivative(bank.potential.clone(), bank.table.clone(), normaliser);
            let (fixed, _) = self.field_masks(condition, field);
            let fixed = fixed.expand([documents, slots, classes]);
            let mut potential = score.clone() + prior_score;
            if masked { potential = potential.mask_fill(fixed.clone(), 0.0); }
            let soft = self.virtual_evidence.as_ref().map(|_| score.mask_fill(fixed, 0.0));
            (potential, table + prior_table, soft)
        };
        let fields: [(Tensor<3>, Tensor<3>, Option<Tensor<3>>); CHAIN_FIELDS] = std::array::from_fn(field);
        let virtual_evidence = self.virtual_evidence.as_ref().map(|_| {
            let end = derivatives.end.clone().matmul(end_suffix(slots, &device).swap_dims(0, 1))
                .mask_fill(padded.clone().reshape([documents, slots]), 0.0);
            (std::array::from_fn(|field| fields[field].2.clone().expect("soft evidence")),
                end.reshape([documents, slots, 1]).expand([documents, slots, CHAIN_FIELDS]))
        });
        (pass.log_evidence, InputDerivatives {
            potentials: std::array::from_fn(|field| fields[field].0.clone()),
            tables: std::array::from_fn(|field| fields[field].1.clone()),
            gates: derivatives.gates, stop_gates: derivatives.stop_gates,
            initial_gates: derivatives.initial_gates, stop_initial_gate: derivatives.stop_initial_gate,
            virtual_evidence, flows: derivatives.flows.map(pack),
        })
    }

    /// Σ_t sign_t ℓ_t per document through the likelihood operation; with `flows` the
    /// zero log-ω perturbation of each term, whose gradient is that term's signed flows.
    fn likelihood(&self, terms: Vec<Term>, masked: bool, flows: bool) -> (Tensor<1>, Vec<Tensor<1>>) {
        let device = self.gates.device();
        let states = self.dims().2;
        let mut inputs: Vec<DispatchTensor> = Vec::new();
        inputs.extend(self.potentials.iter().map(|t| t.clone().into_dispatch()));
        inputs.extend(self.tables.iter().map(|t| t.clone().into_dispatch()));
        inputs.push(self.gates.clone().into_dispatch());
        inputs.push(self.stop_gates.clone().into_dispatch());
        inputs.push(self.initial_gates.clone().into_dispatch());
        inputs.push(self.stop_initial_gate.clone().into_dispatch());
        inputs.push(self.log_initial.clone().into_dispatch());
        inputs.push(self.log_transition.clone().into_dispatch());
        inputs.push(self.stop.clone().into_dispatch());
        inputs.push(self.stop_initial.clone().into_dispatch());
        if let Some(virtual_evidence) = &self.virtual_evidence {
            inputs.extend(virtual_evidence.values.iter().map(|t| t.clone().into_dispatch()));
            inputs.push(virtual_evidence.end.clone().into_dispatch());
        }
        let placeholder = || Tensor::<1>::zeros([1], &device).into_dispatch();
        if self.virtual_evidence.is_none() { inputs.extend((0..CHAIN_FIELDS + 1).map(|_| placeholder())); }
        let perturbations: Vec<Tensor<1>> = if flows {
            assert_eq!(terms.len(), 2, "flows of the condition and joint terms");
            terms.iter().map(|_| Tensor::<1>::zeros([packed_flows(states)], &device).require_grad()).collect()
        } else { Vec::new() };
        inputs.extend(perturbations.iter().map(|t| t.clone().into_dispatch()));
        if !flows { inputs.extend((0..2).map(|_| placeholder())); }
        let likelihood = Arc::new(Likelihood {
            documents: self.documents.clone(), counts: self.counts.clone(), ends: self.ends.clone(), groups: self.groups, rows: self.rows,
            queries: self.queries, temperature: self.temperature, virtual_evidence: self.virtual_evidence.is_some(),
            terms, masked, flows,
        });
        let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25]: [DispatchTensor; INPUTS] =
            inputs.try_into().unwrap_or_else(|_| unreachable!("every likelihood input"));
        let value = <burn::backend::Dispatch as LikelihoodOps>::chain_likelihood(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12,
            a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, likelihood);
        (Tensor::from_dispatch(value), perturbations)
    }

    /// ℓ(e) = log P(e) per document, attached to ψ, π projections, gates and soft evidence.
    pub fn log_evidence(&self, evidence: &[ChainEvidence]) -> Tensor<1> {
        let term = Term { evidence: evidence.to_vec(), condition: evidence.to_vec(), sign: 1.0 };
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

    /// Σ_d weight_d · ∂ log Z(evidence_d)/∂ log ω, one sweep per term, on the plain device.
    fn weighted_flows(&self, evidence: &[ChainEvidence], condition: &[ChainEvidence], weights: &[f64]) -> FlowSet {
        assert_eq!(weights.len(), self.documents.len());
        let device = self.gates.device();
        let states = self.dims().2;
        let weights = float(weights.iter().map(|&weight| weight as f32).collect(), [1, weights.len()], &device);
        let (_, derivatives) = self.derivatives(evidence, condition, false, true);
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
    let (gates, stop_gates, initial_gates, stop_initial_gate) = (take(&mut inputs), take(&mut inputs), take(&mut inputs), take(&mut inputs));
    let (log_initial, log_transition, stop, stop_initial) = (take(&mut inputs), take(&mut inputs), take(&mut inputs), take(&mut inputs));
    let virtual_evidence = likelihood.virtual_evidence.then(|| VirtualEvidence {
        values: std::array::from_fn(|_| take::<B, 3>(&mut inputs)), end: take(&mut inputs) });
    ChainCall {
        documents: likelihood.documents.clone(), counts: likelihood.counts.clone(), ends: likelihood.ends.clone(), potentials, tables, gates, stop_gates,
        initial_gates, stop_initial_gate, virtual_evidence, log_initial, log_transition, stop, stop_initial,
        groups: likelihood.groups, rows: likelihood.rows, queries: likelihood.queries, temperature: likelihood.temperature,
        byte_sums: None,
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
    let value = likelihood.terms.iter().map(|term| forward(&call.inputs(&term.evidence, &term.condition), &intrinsic, &transfer, false)
        .log_evidence * term.sign).reduce(|a, b| a + b).expect("a term");
    primitive::<B, 1>(value)
}

/// The extension takes bare tensors only, so the call's tensors are 26 arguments.
#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff)]
trait LikelihoodOps: Backend {
    #[allow(clippy::too_many_arguments)]
    fn chain_likelihood(a0: FloatTensor<Self>, a1: FloatTensor<Self>, a2: FloatTensor<Self>, a3: FloatTensor<Self>,
        a4: FloatTensor<Self>, a5: FloatTensor<Self>, a6: FloatTensor<Self>, a7: FloatTensor<Self>, a8: FloatTensor<Self>,
        a9: FloatTensor<Self>, a10: FloatTensor<Self>, a11: FloatTensor<Self>, a12: FloatTensor<Self>, a13: FloatTensor<Self>,
        a14: FloatTensor<Self>, a15: FloatTensor<Self>, a16: FloatTensor<Self>, a17: FloatTensor<Self>, a18: FloatTensor<Self>,
        a19: FloatTensor<Self>, a20: FloatTensor<Self>, a21: FloatTensor<Self>, a22: FloatTensor<Self>, a23: FloatTensor<Self>,
        a24: FloatTensor<Self>, a25: FloatTensor<Self>, likelihood: Arc<Likelihood>) -> FloatTensor<Self>;
}

/// `chain_likelihood` of one backend with the 26 inputs gathered into a list for `$body`.
macro_rules! chain_likelihood {
    (|$inputs:ident, $likelihood:ident| $body:expr) => {
        fn chain_likelihood(a0: FloatTensor<Self>, a1: FloatTensor<Self>, a2: FloatTensor<Self>, a3: FloatTensor<Self>,
            a4: FloatTensor<Self>, a5: FloatTensor<Self>, a6: FloatTensor<Self>, a7: FloatTensor<Self>, a8: FloatTensor<Self>,
            a9: FloatTensor<Self>, a10: FloatTensor<Self>, a11: FloatTensor<Self>, a12: FloatTensor<Self>, a13: FloatTensor<Self>,
            a14: FloatTensor<Self>, a15: FloatTensor<Self>, a16: FloatTensor<Self>, a17: FloatTensor<Self>, a18: FloatTensor<Self>,
            a19: FloatTensor<Self>, a20: FloatTensor<Self>, a21: FloatTensor<Self>, a22: FloatTensor<Self>, a23: FloatTensor<Self>,
            a24: FloatTensor<Self>, a25: FloatTensor<Self>, $likelihood: Arc<Likelihood>) -> FloatTensor<Self> {
            let $inputs = vec![a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                a21, a22, a23, a24, a25];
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
/// flow perturbations, `[D, P]` with `shared`), none for the stored ω.
#[derive(Debug, Clone)]
struct Derivative { per_document: Tensor<2>, shape: Vec<usize>, shared: bool }

#[derive(Debug)]
struct LikelihoodBackward;

impl<B: Backend, const N: usize> Backward<B, N> for LikelihoodBackward where DispatchTensor: DispatchKindConversion<B> {
    type State = Vec<Option<Derivative>>;

    fn backward(self, ops: Ops<Self::State, N>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
        let weight = Tensor::<1>::from_primitive::<B>(grads.consume::<B>(&ops.node));
        let [documents] = weight.dims();
        for (parent, derivative) in ops.parents.iter().zip(ops.state) {
            let (Some(node), Some(derivative)) = (parent, derivative) else { continue };
            let gradient = if derivative.shared {
                weight.clone().reshape([1, documents]).matmul(derivative.per_document)
            } else {
                derivative.per_document * weight.clone().reshape([documents, 1])
            };
            grads.register::<B>(node.id, B::float_reshape(primitive::<B, 2>(gradient), Shape::from(derivative.shape)));
        }
    }
}

/// The value and, per input, its derivative of every document's value.
fn differentiate<B: Backend>(inputs: Vec<FloatTensor<B>>, likelihood: &Likelihood) -> (FloatTensor<B>, Vec<Option<Derivative>>)
    where DispatchTensor: DispatchKindConversion<B> {
    let count = inputs.len();
    let call = rebuild::<B>(inputs, likelihood);
    let documents = call.documents.len();
    let mut value: Option<Tensor<1>> = None;
    let mut derivatives: Vec<Option<Derivative>> = vec![None; count];
    let mut add = |index: usize, tensor: Tensor<2>, shape: Vec<usize>, shared: bool, sign: f32| {
        let tensor = tensor * sign;
        derivatives[index] = Some(match derivatives[index].take() {
            Some(sum) => Derivative { per_document: sum.per_document + tensor, ..sum },
            None => Derivative { per_document: tensor, shape, shared },
        });
    };
    fn flat<const D: usize>(tensor: Tensor<D>, documents: usize) -> (Tensor<2>, Vec<usize>) {
        let shape = tensor.dims().to_vec();
        let rest = shape.iter().skip(1).product::<usize>();
        (tensor.reshape([documents, rest]), shape)
    }
    for (t, term) in likelihood.terms.iter().enumerate() {
        let (log_z, d) = call.derivatives(&term.evidence, &term.condition, likelihood.masked, likelihood.flows);
        value = Some(match value.take() { Some(sum) => sum + log_z.clone() * term.sign, None => log_z * term.sign });
        let mut put = |index: usize, (tensor, shape): (Tensor<2>, Vec<usize>)| add(index, tensor, shape, false, term.sign);
        for field in 0..CHAIN_FIELDS {
            put(field, flat(d.potentials[field].clone(), documents));
            put(CHAIN_FIELDS + field, flat(d.tables[field].clone(), documents));
        }
        put(10, flat(d.gates, documents));
        put(11, flat(d.stop_gates, documents));
        put(12, flat(d.initial_gates, documents));
        put(13, flat(d.stop_initial_gate, documents));
        if let Some((values, end)) = d.virtual_evidence {
            for (field, values) in values.into_iter().enumerate() { put(VIRTUAL + field, flat(values, documents)); }
            put(VIRTUAL + CHAIN_FIELDS, flat(end, documents));
        }
        if let Some(flows) = d.flows {
            let packed = flows.dims()[1];
            add(FLOWS + t, flows, vec![packed], true, term.sign);
        }
    }
    debug_assert!(derivatives[OMEGA..OMEGA + 4].iter().all(Option::is_none));
    (primitive::<B, 1>(value.expect("a term")), derivatives)
}

fn record<B: Backend, C: CheckpointStrategy>(inputs: Vec<FloatTensor<Autodiff<B, C>>>, likelihood: Arc<Likelihood>)
    -> FloatTensor<Autodiff<B, C>> where DispatchTensor: DispatchKindConversion<B> {
    let (primitives, guards): (Vec<_>, Vec<NodeGuard>) = inputs.into_iter().map(|tensor| tensor.into_parts()).unzip();
    let guards: [NodeGuard; INPUTS] = guards.try_into().unwrap_or_else(|_| unreachable!("one guard per input"));
    match LikelihoodBackward.prepare::<C>(guards).compute_bound().stateful() {
        OpsKind::Tracked(prep) => {
            let (value, derivatives) = differentiate::<B>(primitives, &likelihood);
            prep.finish(derivatives, value)
        }
        OpsKind::UnTracked(prep) => prep.finish(evaluate::<B>(primitives, &likelihood)),
    }
}

impl<B: Backend, C: CheckpointStrategy> LikelihoodOps for Autodiff<B, C> where DispatchTensor: DispatchKindConversion<B> {
    chain_likelihood!(|inputs, likelihood| record::<B, C>(inputs, likelihood));
}
