//! Encoder-only state circuit (PLAN §0.7): the soft denoiser state given continuous
//! provisional evidence on every legal value.
//!
//! A second five-field circuit with its own parameters. Its potentials read only an
//! encoder-side query vector and the source bank, never a denoiser output or a circuit
//! posterior. Separation does not remove feedback: earlier draws of the coupling circuit,
//! which read the denoiser, return here as provisional evidence. Each call rebuilds
//!
//!   log P_t(x) = log P_enc(x | E) + Σ_f log L_t,f(x_f) - log Z_t
//!
//! from the batch's unchanged encoder potentials, exact evidence `E` (supplied facts and
//! finalized queries) and the current call's evidence `L_t` only. Earlier posteriors are
//! never multiplied in as further observations: `L_t` holds one center per field.
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use crate::joint_circuit::{CircuitCall, CircuitEvidence, JointCircuit, JointCircuitConfig, JointGoldEvents, RelationDomains, CIRCUIT_FIELDS};
use crate::pointer::SourcePointerContext;

/// Evidence strength at level 1, in nats of posterior odds of the center against all other
/// legal values together under a uniform prior. Also the numerical floor: no legal value's
/// weight falls below `exp(-(cap + ln(n - 1)))`, so evidence never becomes exact.
/// Engineering default, not measured.
pub const STATE_EVIDENCE_CAP: f64 = 9.0;
/// Consecutive calls with the same draw until a field's evidence reaches level 1.
pub const STATE_EVIDENCE_RAMP_CALLS: usize = 3;
/// Training gold-centered fields are fully masked with this probability (engineering default).
pub const STATE_FULL_MASK_PROBABILITY: f64 = 0.25;

#[derive(Config, Debug)]
pub struct StateCircuitConfig {
    pub hidden: usize,
    pub relations: usize,
    /// Smaller than the coupling circuit's K64 by default; the state only summarizes evidence.
    #[config(default = 32)]
    pub states: usize,
    /// Coherent joint tuples sampled per call for the denoiser to attend to (2–4 natively;
    /// 0 turns tuple attention off for comparisons).
    #[config(default = 3)]
    pub tuples: usize,
    /// Comparison only: exclude values outside a top-k allowed set around each center
    /// (the superseded state1 evidence) instead of continuous weights.
    #[config(default = false)]
    pub top_k_sets: bool,
    #[config(default = 64)]
    pub tuple_attention_width: usize,
}

impl StateCircuitConfig {
    pub fn init(&self, device: &Device) -> StateCircuit {
        assert!(self.tuples <= 8, "a small number of tuple samples");
        let square = || LinearConfig::new(self.hidden, self.hidden).with_bias(false).init(device);
        StateCircuit {
            circuit: JointCircuitConfig::new(self.hidden, self.relations).with_states(self.states).init(device),
            relation_prior: LinearConfig::new(self.hidden, self.relations).init(device),
            endpoint_queries: std::array::from_fn(|_| square()),
            input_gate: Param::from_tensor(Tensor::zeros([CIRCUIT_FIELDS], device)),
            tuple_attention: TupleAttention::new(self.hidden, self.tuple_attention_width, device),
            tuples: self.tuples,
            top_k_sets: self.top_k_sets,
        }
    }
}

#[derive(Module, Debug)]
pub struct StateCircuit {
    pub circuit: JointCircuit,
    /// Encoder-only relation potential.
    pub relation_prior: Linear,
    /// Encoder-only source-token potentials in field order SS, SE, OS, OE.
    pub endpoint_queries: [Linear; 4],
    /// Per-field scale of the marginal expected embedding, zero at initialization: an
    /// imported v9 model computes exactly its v9 function until training opens it.
    pub input_gate: Param<Tensor<1>>,
    pub tuple_attention: TupleAttention,
    tuples: usize,
    top_k_sets: bool,
}

/// Sampled joint tuples `[B,Q,M,5]` in field order R, SS, SE, OS, OE, with draw validity
/// `[B,Q,M]`. Exactly known fields hold their known value in every tuple.
#[derive(Debug, Clone)]
pub struct StateTuples {
    pub values: Tensor<4, Int>,
    pub valid: Tensor<3, Bool>,
}

/// Per-field log marginals `log P_t(x_f | E, L_t)`: R `[B,Q,R]`, endpoints `[B,Q,V]`, the
/// marginal input gate `[5]` and the call's tuple samples. Padding rows are `-∞`.
#[derive(Debug, Clone)]
pub struct StateReadout {
    pub relation: Tensor<3>,
    pub tokens: [Tensor<3>; 4],
    pub gate: Tensor<1>,
    /// `None` when the state circuit samples no tuples.
    pub tuples: Option<StateTuples>,
}

impl StateReadout {
    /// Field gate broadcastable to `[B,Q,H]` in the dtype of `like`.
    pub fn field_gate(&self, field: usize, like: &Tensor<3>) -> Tensor<3> {
        self.gate.clone().slice([field..field + 1]).reshape([1, 1, 1]).cast(like.dtype())
    }
    pub fn slot_view(&self, row: usize, queries: std::ops::Range<usize>) -> Self {
        let view = |tensor: &Tensor<3>| tensor.clone().slice([row..row + 1, queries.clone()]);
        Self { relation: view(&self.relation), tokens: self.tokens.each_ref().map(view), gate: self.gate.clone(),
            tuples: self.tuples.as_ref().map(|tuples| {
                let [_, _, samples, fields] = tuples.values.dims();
                StateTuples { values: tuples.values.clone().slice([row..row + 1, queries.clone(), 0..samples, 0..fields]),
                    valid: tuples.valid.clone().slice([row..row + 1, queries.clone()]) }
            }) }
    }
}

/// One call's provisional evidence: a center per field (`known` where one exists) and an
/// evidence level in `[0,1]` (`[B,Q,5]`). Level 0 or no center is all-one evidence (fully
/// masked); lowering the level interpolates toward all-one, which remasks.
#[derive(Debug, Clone)]
pub struct ProvisionalEvidence {
    pub centers: CircuitEvidence,
    pub level: Tensor<3>,
    /// Comparison only: read the level as a top-k allowed set (see `top_k_log_weights`).
    pub top_k_sets: bool,
}

impl ProvisionalEvidence {
    pub fn masked(batch: usize, queries: usize, device: &Device) -> Self {
        Self { centers: CircuitEvidence::empty(batch, queries, device), level: Tensor::zeros([batch, queries, CIRCUIT_FIELDS], device),
            top_k_sets: false }
    }

    /// The superseded state1 evidence, kept for comparison: allow the center and the
    /// `round(n^(1-level)) - 1` legal values ranked highest by `rankings` (the state's detached
    /// unweighted marginals), exclude every other value (`-∞`). Level 0 or no center allows all.
    pub fn top_k_log_weights(&self, rankings: &[Tensor<3>; CIRCUIT_FIELDS], legal: &[Tensor<3, Bool>; CIRCUIT_FIELDS])
        -> [Option<Tensor<3>>; CIRCUIT_FIELDS] {
        let [batch, queries, _] = self.level.dims();
        std::array::from_fn(|field| {
            let column = [0..batch, 0..queries, field..field + 1];
            let width = legal[field].dims()[2];
            let device = self.level.device();
            let legal = legal[field].clone().inner();
            let count = legal.clone().int().sum_dim(2).float();
            let known = self.centers.known.clone().inner().slice(column.clone());
            let level = self.level.clone().inner().slice(column.clone()).mask_fill(known.clone().bool_not(), 0.0);
            let size = count.powf(level.clone().neg().add_scalar(1.0)).round().sub_scalar(1.0).clamp_min(0.0);
            let positions = Tensor::<1, Int>::arange(0..width as i64, &device).reshape([1, 1, width]).expand([batch, queries, width]);
            let center = positions.equal(self.centers.values.clone().inner().slice(column).expand([batch, queries, width]))
                .bool_and(known.expand([batch, queries, width]));
            let score = rankings[field].clone().inner().mask_fill(center.clone(), f32::NEG_INFINITY);
            let threshold = score.clone().sort_descending(2).gather(2, size.clone().sub_scalar(1.0).clamp_min(0.0).int())
                .mask_fill(size.equal_elem(0.0), f32::INFINITY);
            let allowed = score.greater_equal(threshold.expand([batch, queries, width])).bool_and(legal).bool_or(center)
                .bool_or(level.equal_elem(0.0).expand([batch, queries, width]));
            let weights = Tensor::<3>::zeros([batch, queries, width], &device).mask_fill(allowed.bool_not(), f32::NEG_INFINITY);
            Some(if device.is_autodiff() { weights.autodiff() } else { weights })
        })
    }

    /// `log L_f(v) = 0` at the center and `-level · (cap + ln(max(n_f - 1, 1)))` at every other
    /// legal value, for `n_f` legal values of that query (`legal: [B,Q,V_f]`). Weights need no
    /// normalization: the circuit renormalizes. Illegal values stay impossible through the
    /// potentials, whatever their weight.
    pub fn log_weights(&self, legal: &[Tensor<3, Bool>; CIRCUIT_FIELDS]) -> [Option<Tensor<3>>; CIRCUIT_FIELDS] {
        let [batch, queries, _] = self.level.dims();
        std::array::from_fn(|field| {
            let column = [0..batch, 0..queries, field..field + 1];
            let width = legal[field].dims()[2];
            let device = self.level.device();
            let count = legal[field].clone().inner().int().sum_dim(2).float().sub_scalar(1.0).clamp_min(1.0);
            let level = self.level.clone().inner().slice(column.clone())
                .mask_fill(self.centers.known.clone().inner().slice(column.clone()).bool_not(), 0.0);
            let penalty = (count.log().add_scalar(STATE_EVIDENCE_CAP) * level).neg();
            let positions = Tensor::<1, Int>::arange(0..width as i64, &device).reshape([1, 1, width]).expand([batch, queries, width]);
            let center = positions.equal(self.centers.values.clone().inner().slice(column).expand([batch, queries, width]));
            let weights = penalty.expand([batch, queries, width]).mask_fill(center, 0.0);
            Some(if device.is_autodiff() { weights.autodiff() } else { weights })
        })
    }

    pub fn slot_view(&self, row: usize, queries: std::ops::Range<usize>) -> Self {
        Self { centers: self.centers.slot_view(row, queries.clone()), level: self.level.clone().slice([row..row + 1, queries]),
            top_k_sets: self.top_k_sets }
    }
}

/// The evidence rule shared by inference and training sample episodes, with no learned
/// decision: each field with a defined draw is centered on it; its level is
/// `min(repeats, RAMP) / RAMP`, where `repeats` counts consecutive calls ending in this draw.
/// A changed draw restarts at one repeat (partial remask around the new value); a field
/// without a draw has no center (fully masked). Returns the next evidence and repeats.
pub fn next_provisional_evidence(previous: &ProvisionalEvidence, repeats: &Tensor<3, Int>, draws: &Tensor<3, Int>,
    drawn: &Tensor<3, Bool>) -> (ProvisionalEvidence, Tensor<3, Int>) {
    let same = drawn.clone().bool_and(previous.centers.known.clone())
        .bool_and(draws.clone().equal(previous.centers.values.clone()));
    let repeats = repeats.clone().add_scalar(1).mask_fill(same.bool_not(), 1).mask_fill(drawn.clone().bool_not(), 0);
    let level = repeats.clone().float().div_scalar(STATE_EVIDENCE_RAMP_CALLS as f64).clamp_max(1.0);
    let centers = CircuitEvidence { values: draws.clone().mask_fill(drawn.clone().bool_not(), 0), known: drawn.clone() };
    (ProvisionalEvidence { centers, level, top_k_sets: previous.top_k_sets }, repeats)
}

/// Training levels for gold-centered fields from one replayable variate each:
/// `u < p` is fully masked, otherwise `(u - p) / (1 - p)`.
pub fn gold_evidence_levels(uniforms: &Tensor<3>, full_probability: f64) -> Tensor<3> {
    assert!((0.0..1.0).contains(&full_probability));
    uniforms.clone().sub_scalar(full_probability).div_scalar(1.0 - full_probability).clamp(0.0, 1.0)
}

/// Cranley–Patterson rotation of one call's proposal variates: tuple `m` of `M` uses
/// `frac(u + m / M)`, so tuples replay with the proposal draws in training and inference
/// alike and cover the conditional CDFs in `M` evenly spaced strata.
pub fn stratified_uniforms(base: &Tensor<3>, sample: usize, samples: usize) -> Tensor<3> {
    let shifted = base.clone().add_scalar(sample as f64 / samples as f64);
    shifted.clone() - shifted.floor()
}

/// How evidence evolves across one rollout. Queries whose `gold.1` is true center on
/// `gold.0` where it is known, at levels drawn from `evidence_uniforms` (one `[B,Q,5]` per
/// call); all other fields follow `next_provisional_evidence`, as in inference.
#[derive(Debug, Clone)]
pub struct StateSchedule {
    pub evidence_uniforms: Option<Vec<Tensor<3>>>,
    pub gold: Option<(CircuitEvidence, Tensor<2, Bool>)>,
    pub full_probability: f64,
}

impl StateCircuit {
    /// Build once per batch. `queries: [B,Q,H]` must be encoder-side (e.g. source-query
    /// pair features), not a denoiser hidden state.
    pub fn potentials(&self, queries: Tensor<3>, context: &SourcePointerContext, domains: &RelationDomains,
        valid: &Tensor<2>) -> CircuitCall {
        let [batch, count, hidden] = queries.dims();
        let relation = domains.mask_logits(self.relation_prior.forward(queries.clone()));
        let keys = context.values.clone().swap_dims(1, 2);
        let tokens = self.endpoint_queries.each_ref().map(|query| (query.forward(queries.clone()).matmul(keys.clone())
            / (hidden as f64).sqrt()).mask_fill(context.outside.clone(), f32::NEG_INFINITY));
        self.circuit.call(queries, relation, &tokens, &self.circuit.endpoint_tables(context), valid,
            &CircuitEvidence::empty(batch, count, &context.values.device()))
    }

    /// The call's state distribution: encoder potentials, exact evidence and provisional evidence.
    pub fn conditioned(potentials: &CircuitCall, provisional: &ProvisionalEvidence, exact: &CircuitEvidence) -> CircuitCall {
        let legal = potentials.legal_values();
        let weights = if provisional.top_k_sets {
            let [batch, queries] = potentials.layout();
            let (relation, tokens) = potentials.prepared_decisions(&CircuitEvidence::empty(batch, queries, &potentials.device()))
                .conditional_log_marginals(false);
            provisional.top_k_log_weights(&[relation, tokens[0].clone(), tokens[1].clone(), tokens[2].clone(), tokens[3].clone()], &legal)
        } else { provisional.log_weights(&legal) };
        potentials.weighted(&weights).with_gradient_evidence(exact)
    }

    /// Evidence shape this circuit reads: continuous weights, or top-k sets for comparison.
    pub fn uses_top_k_sets(&self) -> bool { self.top_k_sets }

    /// Soft state for one refinement call: differentiable marginals and `M` detached joint tuples.
    /// Exactly observed potentials receive no gradient through their own value.
    pub fn read(&self, potentials: &CircuitCall, provisional: &ProvisionalEvidence, exact: &CircuitEvidence,
        proposal_uniforms: &Tensor<3>) -> StateReadout {
        let call = Self::conditioned(potentials, provisional, exact);
        let (relation, tokens) = call.prepared(exact).conditional_log_marginals(false);
        let tuples = (self.tuples > 0).then(|| sample_tuples(&call, exact, proposal_uniforms, self.tuples));
        StateReadout { relation, tokens, gate: self.input_gate.val(), tuples }
    }

    /// Direct supervision per gold group: `-log P_t(gold | E_sup, L_t)` under the call's
    /// provisional evidence (`None`: the unweighted distribution). Evidence built on wrong
    /// earlier draws teaches the state to let gold survive them.
    pub fn gold_event_nll(potentials: &CircuitCall, provisional: Option<&ProvisionalEvidence>, gold: &JointGoldEvents,
        supplied: &CircuitEvidence) -> Tensor<1> {
        let call = match provisional {
            Some(provisional) => Self::conditioned(potentials, provisional, supplied),
            None => potentials.with_gradient_evidence(supplied),
        };
        call.joint_event_nll(gold, supplied)
    }

    pub fn tuple_samples(&self) -> usize { self.tuples }
}

/// `M` exact joint draws from the conditioned state, one per stratum of the call's variates.
fn sample_tuples(call: &CircuitCall, exact: &CircuitEvidence, proposal_uniforms: &Tensor<3>, samples: usize) -> StateTuples {
    let [batch, queries] = call.layout();
    let prepared = call.prepared_decisions(exact);
    let candidates = exact.known.clone().inner().bool_not();
    let draws = (0..samples).map(|sample| prepared.sample(&candidates, &stratified_uniforms(&proposal_uniforms.clone().inner(), sample, samples)))
        .collect::<Vec<_>>();
    StateTuples {
        values: Tensor::stack(draws.iter().map(|draw| draw.values.clone()).collect(), 2),
        valid: Tensor::cat(draws.iter().map(|draw| draw.valid.clone().reshape([batch, queries, 1])).collect(), 2),
    }
}

/// Gated attention of each query over its `M` tuple embeddings. The gate starts at zero, so
/// imported behavior is unchanged; at zero only the gate itself receives gradient, and the
/// projections train once the first update opens it.
#[derive(Module, Debug)]
pub struct TupleAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub gate: Param<Tensor<1>>,
}

impl TupleAttention {
    pub fn new(hidden: usize, width: usize, device: &Device) -> Self {
        let linear = |inputs, outputs| LinearConfig::new(inputs, outputs).with_bias(false).init(device);
        Self { query: linear(hidden, width), key: linear(hidden, width), value: linear(hidden, width),
            output: linear(width, hidden), gate: Param::from_tensor(Tensor::zeros([1], device)) }
    }

    /// `queries: [B,Q,H]`, `tuples: [B,Q,M,H]`, `valid: [B,Q,M]` → gated `[B,Q,H]` in the queries' dtype.
    /// A query with no valid tuple receives zero.
    pub fn forward(&self, queries: Tensor<3>, tuples: Tensor<4>, valid: Tensor<3, Bool>) -> Tensor<3> {
        let [batch, count, samples, _] = tuples.dims();
        let dtype = queries.dtype();
        let width = self.query.weight.dims()[1];
        let query = self.query.forward(queries.cast(burn::tensor::DType::F32)).reshape([batch, count, 1, width]);
        let tuples = tuples.cast(burn::tensor::DType::F32);
        let scores = (self.key.forward(tuples.clone()) * query).sum_dim(3).reshape([batch, count, samples])
            .div_scalar((width as f64).sqrt()).mask_fill(valid.clone().bool_not(), -1.0e9);
        let weights = burn::tensor::activation::softmax(scores, 2).reshape([batch, count, samples, 1]);
        let mixed = (self.value.forward(tuples) * weights).sum_dim(2).reshape([batch, count, width]);
        let any = valid.int().sum_dim(2).greater_elem(0).float();
        (self.output.forward(mixed) * any * self.gate.val().reshape([1, 1, 1])).cast(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{SlotPlan, boolean, float, int};
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    fn host<const D: usize>(value: &Tensor<D>) -> Vec<f64> {
        value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
    }
    fn ints<const D: usize>(value: &Tensor<D, Int>) -> Vec<i64> { value.to_data().try_to_vec_as::<i64>().unwrap() }
    fn bools<const D: usize>(value: &Tensor<D, Bool>) -> Vec<bool> { value.to_data().try_to_vec_as::<bool>().unwrap() }
    fn close(actual: f64, expected: f64) {
        if expected.is_finite() { assert!((actual - expected).abs() <= 3e-5 * (1.0 + expected.abs()), "{actual} != {expected}"); }
        else { assert_eq!(actual, expected); }
    }
    fn softmax(values: &[f64]) -> Vec<f64> {
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values.iter().map(|value| (value - maximum).exp()).sum();
        values.iter().map(|value| (value - maximum).exp() / total).collect()
    }

    // Two packed rows of two-token documents; row 1 has one real query and one padding slot.
    struct Fixture { plan: SlotPlan, context: SourcePointerContext, queries: Tensor<3>, valid: Tensor<2> }
    fn fixture(device: &Device) -> Fixture {
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2], vec![2]], 2), &[vec![2], vec![1]]).unwrap();
        let source = [0.2, -0.8, 0.7, 0.3, -0.5, 0.9, 0.4, 0.1];
        let context = SourcePointerContext::new(&plan, float(source.to_vec(), [2, 2, 2], device).require_grad(), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
            SourcePointerDocument { row: 1, document: 0, first_token: 0, text: "xy", token_offsets: &[(0, 1), (1, 2)] },
        ], float(vec![-0.4, 0.5], [2], device)).unwrap();
        let queries = float(vec![0.4, -0.6, -0.3, 0.8, 0.9, 0.2, 0.0, 0.0], [2, 2, 2], device).require_grad();
        Fixture { plan, context, queries, valid: float(vec![1.0, 1.0, 1.0, 0.0], [2, 2], device) }
    }
    fn half(device: &Device) -> Tensor<3> { Tensor::full([2, 2, 5], 0.5, device) }

    /// With zero circuit reweighting and one state, the unweighted readout is exactly the
    /// encoder-only potentials: domain-masked relation softmax and source-token softmax.
    fn potential_wiring_case(device: &Device) {
        let f = fixture(device);
        let mut model = StateCircuitConfig::new(2, 3).with_states(1).init(device);
        model.circuit.relation_table = Param::from_tensor(Tensor::zeros([3, 1], device));
        for endpoint in &mut model.circuit.endpoints { endpoint.weight = Param::from_tensor(Tensor::zeros([2, 1], device)); }
        let domains = RelationDomains::all(&f.plan, 3, 2, device);
        let call = model.potentials(f.queries.clone(), &f.context, &domains, &f.valid);
        let state = model.read(&call, &ProvisionalEvidence::masked(2, 2, device), &CircuitEvidence::empty(2, 2, device), &half(device));
        let queries = host(&f.queries);
        let weight = |linear: &Linear| host(&linear.weight.val());
        let relation_bias = host(&model.relation_prior.bias.as_ref().unwrap().val());
        let values = host(&f.context.values);
        let outside = bools(&f.context.outside);
        let relation = host(&state.relation);
        let tokens = state.tokens.each_ref().map(host);
        for (row, query) in [(0, 0), (0, 1), (1, 0)] {
            let input = &queries[(row * 2 + query) * 2..(row * 2 + query) * 2 + 2];
            let project = |w: &[f64], bias: &[f64], outputs: usize| -> Vec<f64> {
                (0..outputs).map(|o| input[0] * w[o] + input[1] * w[outputs + o] + bias.get(o).copied().unwrap_or(0.0)).collect()
            };
            let expected = softmax(&project(&weight(&model.relation_prior), &relation_bias, 3));
            for label in 0..3 { close(relation[(row * 2 + query) * 3 + label], expected[label].ln()); }
            for field in 0..4 {
                let projected = project(&weight(&model.endpoint_queries[field]), &[], 2);
                let scores: Vec<f64> = (0..3).map(|token| if outside[(row * 2 + query) * 3 + token] { f64::NEG_INFINITY } else {
                    (projected[0] * values[(row * 3 + token) * 2] + projected[1] * values[(row * 3 + token) * 2 + 1]) / 2f64.sqrt()
                }).collect();
                let expected = softmax(&scores);
                for token in 0..3 { close(tokens[field][(row * 2 + query) * 3 + token], expected[token].ln()); }
            }
        }
        assert!(relation[9..12].iter().chain(&tokens[0][9..12]).all(|value| *value == f64::NEG_INFINITY), "padding has no state");
        assert!(bools(&state.tuples.as_ref().unwrap().valid)[9..12].iter().all(|valid| !valid), "padding has no tuple");
    }

    /// Weights: zero at the center, `-level (cap + ln(n-1))` at other legal values, all-one
    /// without a center or at level 0.
    #[test]
    fn provisional_evidence_weights_follow_level_cap_and_legal_count() {
        let device = Device::ndarray();
        let legal = boolean(vec![true, true, true, true, false, true, true, false], [1, 2, 4], &device);
        let legal = std::array::from_fn(|_| legal.clone());
        let centers = CircuitEvidence::from_host(vec![2, 0, 0, 0, 0, 1, 3, 0, 0, 0],
            vec![true, true, false, false, false, true, true, false, false, false], 1, 2, &device);
        let level = float(vec![1.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5], [1, 2, 5], &device);
        let weights = ProvisionalEvidence { centers, level, top_k_sets: false }.log_weights(&legal).map(|weights| host(&weights.unwrap()));
        let full = STATE_EVIDENCE_CAP + 3f64.ln();
        // Query 1 has two legal values, so ln(n - 1) = 0.
        let half = 0.5 * STATE_EVIDENCE_CAP;
        assert_eq!(weights[0][0..4].iter().map(|value| (value * 1e4).round() / 1e4).collect::<Vec<_>>(),
            vec![(-full * 1e4).round() / 1e4, (-full * 1e4).round() / 1e4, 0.0, (-full * 1e4).round() / 1e4]);
        for (index, expected) in [-half, 0.0, -half, -half].into_iter().enumerate() { close(weights[0][4 + index], expected); }
        assert!(weights[1][0..4].iter().all(|value| *value == 0.0), "level 0 is all-one evidence");
        assert!(weights[2].iter().all(|value| *value == 0.0), "no center is all-one evidence");
        for (index, expected) in [-half, -half, -half, 0.0].into_iter().enumerate() { close(weights[1][4 + index], expected); }
    }

    /// Comparison evidence: the center plus the `round(n^(1-level)) - 1` best-ranked legal values.
    #[test]
    fn top_k_sets_keep_the_center_and_follow_the_geometric_size_schedule() {
        let device = Device::ndarray();
        // Five legal values (index 1 illegal); the center 2 is excluded from the ranking.
        let ranking = float(vec![0.5, f32::NEG_INFINITY, 2.0, 1.0, 3.0, -1.0], [1, 1, 6], &device);
        let legal = ranking.clone().greater_elem(f32::NEG_INFINITY);
        let allowed = |level: f32, known: bool| {
            let evidence = ProvisionalEvidence { centers: CircuitEvidence::from_host(vec![2; 5], vec![known; 5], 1, 1, &device),
                level: Tensor::full([1, 1, 5], level, &device), top_k_sets: true };
            host(&evidence.top_k_log_weights(&std::array::from_fn(|_| ranking.clone()), &std::array::from_fn(|_| legal.clone()))[0]
                .clone().unwrap()).iter().map(|value| value.is_finite()).collect::<Vec<_>>()
        };
        assert_eq!(allowed(0.0, true), vec![true; 6], "level 0 is fully masked");
        assert_eq!(allowed(1.0, false), vec![true; 6], "no center");
        assert_eq!(allowed(1.0, true), vec![false, false, true, false, false, false], "level 1 is the singleton");
        // 1 - level = ln 3.2 / ln 5: round(5^t) = 3, so the two best non-center legal values join.
        let level = 1.0 - (3.2f64.ln() / 5f64.ln()) as f32;
        assert_eq!(allowed(level, true), vec![false, false, true, true, true, false]);
    }

    /// The evidence rule: a repeated draw strengthens, a changed draw restarts around the new
    /// value, and a field without a draw is fully masked.
    #[test]
    fn provisional_evidence_strengthens_on_repeats_and_partially_remasks_on_change() {
        let device = Device::ndarray();
        let mut evidence = ProvisionalEvidence::masked(1, 1, &device);
        let mut repeats = Tensor::<3, Int>::zeros([1, 1, 5], &device);
        let drawn = boolean(vec![true, true, true, true, false], [1, 1, 5], &device);
        let mut levels = Vec::new();
        for draws in [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [2, 0, 1, 0, 0]] {
            (evidence, repeats) = next_provisional_evidence(&evidence, &repeats, &int(draws.to_vec(), [1, 1, 5], &device), &drawn);
            levels.push(host(&evidence.level));
        }
        let ramp = STATE_EVIDENCE_RAMP_CALLS as f64;
        close(levels[0][0], 1.0 / ramp);
        close(levels[2][0], 1.0);
        close(levels[3][0], 1.0);
        for (actual, expected) in [(levels[4][0], 1.0 / ramp), (levels[4][1], 1.0), (levels[4][2], 1.0 / ramp)] { close(actual, expected); }
        assert_eq!(levels[4][4], 0.0, "no draw, no center");
        assert_eq!(ints(&evidence.centers.values)[0..3], [2, 0, 1]);
        assert_eq!(bools(&evidence.centers.known), vec![true, true, true, true, false]);
    }

    /// Strongly coupled two-state circuit: one latent state picks both subject start and object
    /// start. The prior favors state 0 (SS = token 0); token 1 is the low-ranked SS candidate.
    fn coupled(device: &Device) -> (StateCircuit, CircuitCall) {
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]], 2), &[vec![1]]).unwrap();
        let mut context = SourcePointerContext::new(&plan, Tensor::zeros([1, 2, 2], device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
        ], Tensor::zeros([2], device)).unwrap();
        context.values = float(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1, 3, 2], device);
        let mut model = StateCircuitConfig::new(2, 3).with_states(2).with_tuples(4).init(device);
        let zero = |linear: &mut Linear| { linear.weight = Param::from_tensor(Tensor::zeros(linear.weight.dims(), device));
            if let Some(bias) = &linear.bias { linear.bias = Some(Param::from_tensor(Tensor::zeros(bias.dims(), device))); } };
        zero(&mut model.relation_prior);
        for query in &mut model.endpoint_queries { zero(query); }
        for gate in &mut model.circuit.gates { zero(gate); }
        model.circuit.relation_table = Param::from_tensor(Tensor::zeros([3, 2], device));
        model.circuit.initial_logits = Param::from_tensor(float(vec![2.0, -2.0], [2], device));
        model.circuit.transition_logits = Param::from_tensor(float(vec![12.0, -12.0, -12.0, 12.0], [2, 2], device));
        for (field, endpoint) in model.circuit.endpoints.iter_mut().enumerate() {
            let strength = if field == 0 || field == 2 { 12.0 } else { 0.0 };
            endpoint.weight = Param::from_tensor(float(vec![strength, -strength, -strength, strength], [2, 2], device));
        }
        let domains = RelationDomains::all(&plan, 3, 2, device);
        let call = model.potentials(Tensor::zeros([1, 1, 2], device), &context, &domains, &Tensor::ones([1, 1], device));
        (model, call)
    }

    /// Later exact object-start evidence restores the low-ranked subject start that strong
    /// provisional evidence on the earlier draw disfavored, and every tuple now carries it; an
    /// allowed set around the earlier draw would have made the restored value impossible.
    fn restore_case(device: &Device) {
        let (model, call) = coupled(device);
        let probability = |state: &StateReadout, field: usize, value: usize| host(&state.tokens[field - 1])[value].exp();
        let none = CircuitEvidence::empty(1, 1, device);
        let prior = model.read(&call, &ProvisionalEvidence::masked(1, 1, device), &none, &Tensor::full([1, 1, 5], 0.3, device));
        assert!(probability(&prior, 1, 0) > 0.9 && probability(&prior, 1, 1) < 0.1, "token 1 is the low-ranked SS value");
        // An earlier call drew SS = token 0 three times: full-strength provisional evidence.
        let provisional = ProvisionalEvidence { centers: CircuitEvidence::from_host(vec![0, 0, 0, 0, 0],
            vec![false, true, false, false, false], 1, 1, device), level: Tensor::ones([1, 1, 5], device), top_k_sets: false };
        let held = model.read(&call, &provisional, &none, &Tensor::full([1, 1, 5], 0.3, device));
        assert!(probability(&held, 1, 0) > 0.99);
        // Exact cross-field evidence arrives: OS = token 1, which only the low-ranked state explains.
        let object = CircuitEvidence::from_host(vec![0, 0, 0, 1, 0], vec![false, false, false, true, false], 1, 1, device);
        let restored = model.read(&call, &provisional, &object, &Tensor::full([1, 1, 5], 0.3, device));
        assert!(probability(&restored, 1, 1) > 0.9, "the low-ranked SS candidate is restored: {}", probability(&restored, 1, 1));
        let tuples = ints(&restored.tuples.as_ref().unwrap().values);
        assert!(bools(&restored.tuples.as_ref().unwrap().valid).iter().all(|valid| *valid));
        assert!((0..4).all(|sample| tuples[sample * 5 + 3] == 1), "exact evidence is in every tuple");
        assert!((0..4).filter(|sample| tuples[sample * 5 + 1] == 1).count() >= 3, "tuples move SS to the restored value");
        // The next call's center follows the new draw: the earlier provisional endpoint changes.
        let (next, _) = next_provisional_evidence(&provisional, &Tensor::full([1, 1, 5], 3, device),
            &int(tuples[0..5].iter().map(|&value| value as i32).collect(), [1, 1, 5], device), &boolean(vec![false, true, false, false, false], [1, 1, 5], device));
        assert_eq!(ints(&next.centers.values)[1], tuples[1]);
        // With hard set exclusion S = {token 0} the restored value has zero probability.
        let set = Some(boolean(vec![true, false, false], [1, 1, 3], device));
        let excluded = call.restricted(&[None, set, None, None, None]).with_gradient_evidence(&object);
        let (_, tokens) = excluded.prepared(&object).conditional_log_marginals(false);
        assert_eq!(host(&tokens[0])[1], f64::NEG_INFINITY, "set exclusion cannot restore it");
    }

    /// Tuples are exact chain-rule draws from the conditioned state with rotated variates:
    /// they replay, respect exact evidence and stay jointly consistent.
    fn tuple_case(device: &Device) {
        let (model, call) = coupled(device);
        let none = CircuitEvidence::empty(1, 1, device);
        let base = float(vec![0.1, 0.7, 0.2, 0.9, 0.4], [1, 1, 5], device);
        let first = model.read(&call, &ProvisionalEvidence::masked(1, 1, device), &none, &base);
        let again = model.read(&call, &ProvisionalEvidence::masked(1, 1, device), &none, &base);
        assert_eq!(ints(&first.tuples.as_ref().unwrap().values), ints(&again.tuples.as_ref().unwrap().values), "tuples replay from the proposal variates");
        assert_eq!(first.tuples.as_ref().unwrap().values.dims(), [1, 1, 4, 5]);
        let prepared = call.prepared_decisions(&none);
        let all = boolean(vec![true; 5], [1, 1, 5], device);
        let values = ints(&first.tuples.as_ref().unwrap().values);
        for sample in 0..4 {
            let direct = prepared.sample(&all, &stratified_uniforms(&base, sample, 4));
            assert_eq!(values[sample * 5..sample * 5 + 5], ints(&direct.values)[..], "tuple {sample} is the rotated chain-rule draw");
            // The shared latent state keeps SS and OS together in each tuple.
            assert_eq!(values[sample * 5 + 1], values[sample * 5 + 3]);
        }
        close(host(&stratified_uniforms(&float(vec![0.9; 5], [1, 1, 5], device), 1, 4))[0], 0.15);
    }

    /// Weighted readouts stay normalized, keep exact evidence, and the per-call gold NLL under
    /// wrong provisional evidence trains every potential group with finite gradients.
    fn support_and_gradient_case(device: &Device) {
        let f = fixture(device);
        let model = StateCircuitConfig::new(2, 3).with_states(4).init(device);
        let domains = RelationDomains::all(&f.plan, 3, 2, device);
        let call = model.potentials(f.queries.clone(), &f.context, &domains, &f.valid);
        // Query (0,0): provisional R = 1 and SS = token 1 at level 1; query (0,1): SE committed to token 1.
        let provisional = ProvisionalEvidence { centers: CircuitEvidence::from_host(
            vec![1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            (0..20).map(|index| index == 0 || index == 1).collect(), 2, 2, device), level: Tensor::ones([2, 2, 5], device), top_k_sets: false };
        let mut values = vec![0; 20]; let mut known = vec![false; 20];
        values[5 + 2] = 1; known[5 + 2] = true;
        let committed = CircuitEvidence::from_host(values, known, 2, 2, device);
        let state = model.read(&call, &provisional, &committed, &Tensor::full([2, 2, 5], 0.5, device));
        let logs = [state.relation.clone(), state.tokens[0].clone(), state.tokens[1].clone(), state.tokens[2].clone(), state.tokens[3].clone()];
        for log in &logs {
            let values = host(log);
            for query in 0..3 { close(values[query * 3..query * 3 + 3].iter().map(|value| value.exp()).sum(), 1.0); }
            assert!(values[9..].iter().all(|value| *value == f64::NEG_INFINITY));
            assert!(values[0..9].iter().all(|value| value.is_finite() || *value == f64::NEG_INFINITY));
        }
        // Every legal value survives provisional evidence; committed SE is a delta at its value.
        assert!(host(&state.relation)[0..3].iter().all(|value| value.is_finite()));
        close(host(&state.tokens[1])[3 + 1], 0.0);
        let tuples = ints(&state.tuples.as_ref().unwrap().values);
        assert!((0..3).all(|sample| tuples[(3 + sample) * 5 + 2] == 1), "committed SE is in every tuple of query (0,1)");
        // Gold R = 2 against the provisional draw R = 1.
        let gold = JointGoldEvents::from_host(vec![0], vec![2, 0, 0, 0, 0], vec![0], vec![true, false, false, false, false], 1, device);
        let empty = CircuitEvidence::empty(2, 2, device);
        let corrected = StateCircuit::gold_event_nll(&call, Some(&provisional), &gold, &empty);
        let unweighted = StateCircuit::gold_event_nll(&call, None, &gold, &empty);
        assert!(host(&corrected)[0] > host(&unweighted)[0], "wrong provisional evidence makes gold harder");
        let gradients = (corrected.sum() + state.tokens[2].clone().slice([0..1, 1..2, 1..2]).exp().sum()).backward();
        let nonzero = |values: Vec<f64>| values.iter().all(|value| value.is_finite()) && values.iter().any(|value| value.abs() > 1e-7);
        assert!(nonzero(host(&model.relation_prior.weight.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&model.endpoint_queries[2].weight.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&model.circuit.relation_table.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&f.queries.grad(&gradients).unwrap())));
    }

    /// The tuple attention adds nothing at its zero gate; there only the gate is trained, and
    /// the projections train once it is open. Queries without a valid tuple receive zero.
    fn tuple_attention_case(device: &Device) {
        let mut attention = TupleAttention::new(2, 3, device);
        let queries = float(vec![0.3, -0.2, 0.5, 0.1], [1, 2, 2], device).require_grad();
        let tuples = float(vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8], [1, 2, 2, 2], device).require_grad();
        let valid = boolean(vec![true, true, false, false], [1, 2, 2], device);
        let closed = attention.forward(queries.clone(), tuples.clone(), valid.clone());
        assert!(host(&closed).iter().all(|value| *value == 0.0));
        let gradients = closed.sum().backward();
        assert!(host(&attention.gate.val().grad(&gradients).unwrap())[0].abs() > 1e-6, "the closed gate is trained");
        assert!(host(&attention.query.weight.val().grad(&gradients).unwrap()).iter().all(|value| *value == 0.0));
        attention.gate = Param::from_tensor(Tensor::ones([1], device));
        let open = attention.forward(queries, tuples, valid);
        let values = host(&open);
        assert!(values[0..2].iter().any(|value| value.abs() > 1e-6) && values[2..4].iter().all(|value| *value == 0.0));
        let gradients = open.sum().backward();
        for linear in [&attention.query, &attention.key, &attention.value, &attention.output] {
            assert!(host(&linear.weight.val().grad(&gradients).unwrap()).iter().all(|value| value.is_finite()));
        }
        assert!(host(&attention.output.weight.val().grad(&gradients).unwrap()).iter().any(|value| value.abs() > 1e-7));
    }

    #[test]
    fn state_circuit_unweighted_readout_is_the_encoder_only_potentials_cpu() {
        potential_wiring_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn state_circuit_later_cross_field_evidence_restores_a_low_ranked_candidate_cpu() {
        restore_case(&Device::ndarray());
    }
    #[test]
    fn state_tuples_are_replayable_jointly_consistent_chain_rule_draws_cpu() {
        tuple_case(&Device::ndarray());
    }
    #[test]
    fn state_circuit_weighted_readout_is_normalized_and_its_gold_nll_trains_it_cpu() {
        support_and_gradient_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn tuple_attention_is_inert_at_its_zero_gate_and_trains_once_open_cpu() {
        tuple_attention_case(&Device::ndarray().autodiff());
    }
}

/// Per-call state-circuit cost at the measured production microbatch shape (4 rows × 512
/// tokens, 256 queries per row, H 512, R 942, K32, three tuples) against one coupling-circuit
/// decision call at K64. CPU only; prints seconds and peak RSS for the part named by
/// `DRE_STATE_COST_PART` (potentials, read, train, coupling), one part per process.
#[cfg(test)]
mod cost {
    use super::*;
    use crate::plan::SlotPlan;
    use crate::pointer::SourcePointerDocument;
    use burn::tensor::Distribution;
    use dre_core::DocumentLayout;

    fn peak_rss_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status").unwrap().lines().find(|line| line.starts_with("VmHWM:"))
            .and_then(|line| line.split_whitespace().nth(1)).and_then(|value| value.parse().ok()).unwrap_or(0)
    }

    #[test]
    #[ignore = "CPU cost measurement; run with DRE_STATE_COST_PART set, in release mode"]
    fn state_circuit_cost_at_production_microbatch_shape() {
        let part = std::env::var("DRE_STATE_COST_PART").expect("DRE_STATE_COST_PART");
        let (rows, tokens, queries, hidden, relations) = (4, 512, 256, 512, 942);
        let device = if part.ends_with("train") { Device::ndarray().autodiff() } else { Device::ndarray() };
        device.seed(7);
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![tokens]; rows], tokens), &vec![vec![queries]; rows]).unwrap();
        let offsets = (0..tokens).map(|token| (token, token + 1)).collect::<Vec<_>>();
        let text = "a".repeat(tokens);
        let documents = (0..rows).map(|row| SourcePointerDocument { row, document: 0, first_token: 0, text: &text, token_offsets: &offsets })
            .collect::<Vec<_>>();
        let context = SourcePointerContext::new(&plan, Tensor::random([rows, tokens, hidden], Distribution::Normal(0.0, 1.0), &device),
            &documents, Tensor::zeros([hidden], &device)).unwrap();
        let queries_tensor = Tensor::<3>::random([rows, queries, hidden], Distribution::Normal(0.0, 1.0), &device);
        let valid = Tensor::<2>::ones([rows, queries], &device);
        let domains = RelationDomains::all(&plan, relations, 0, &device);
        let base = Tensor::<3>::random([rows, queries, CIRCUIT_FIELDS], Distribution::Uniform(0.0, 1.0), &device);
        let exact = CircuitEvidence::empty(rows, queries, &device);
        let draws = Tensor::<3>::random([rows, queries, CIRCUIT_FIELDS], Distribution::Uniform(0.0, 1.0), &device)
            .mul_scalar(tokens as f64).int().clamp_max(tokens as i64 - 1);
        let provisional = ProvisionalEvidence { centers: CircuitEvidence { values: draws, known: Tensor::<3>::ones([rows, queries, CIRCUIT_FIELDS], &device).equal_elem(1.0) },
            level: Tensor::full([rows, queries, CIRCUIT_FIELDS], 2.0 / 3.0, &device), top_k_sets: false };
        let sync = |tensor: Tensor<3>| { let _ = tensor.slice([0..1, 0..1, 0..1]).into_data(); };
        let start = std::time::Instant::now();
        let seconds = match part.as_str() {
            "potentials" | "read" | "marginals" | "train" => {
                let model = StateCircuitConfig::new(hidden, relations).init(&device);
                let potentials = model.potentials(queries_tensor.clone(), &context, &domains, &valid);
                sync(potentials.legal_values()[1].clone().float());
                let built = start.elapsed().as_secs_f64();
                if part == "potentials" { built } else {
                    let call = std::time::Instant::now();
                    if part == "marginals" {
                        // The read without tuple samples: weighted marginals only.
                        let conditioned = StateCircuit::conditioned(&potentials, &provisional, &exact);
                        let (_, tokens) = conditioned.prepared(&exact).conditional_log_marginals(false);
                        sync(tokens[3].clone());
                        return eprintln!("{}", serde_json::json!({"part": part, "seconds": call.elapsed().as_secs_f64(), "peak_rss_kib": peak_rss_kib()}));
                    }
                    let state = model.read(&potentials, &provisional, &exact, &base);
                    sync(state.tokens[3].clone());
                    let _ = state.tuples.as_ref().unwrap().values.clone().into_data();
                    if part == "train" {
                        let gold = crate::joint_circuit::JointGoldEvents::from_host((0..(rows * queries) as i64).collect(),
                            (0..rows * queries).flat_map(|index| [1, (index % tokens) as i64, 3, 5, 7]).collect(),
                            (0..(rows * queries) as i64).collect(), vec![true; 5 * rows * queries], rows * queries, &device);
                        let nll = StateCircuit::gold_event_nll(&potentials, Some(&provisional), &gold, &exact);
                        let objective = nll.sum() + state.tokens[0].clone().exp().sum() + state.relation.clone().exp().sum();
                        let _ = objective.backward();
                    }
                    call.elapsed().as_secs_f64()
                }
            }
            "coupling" | "coupling_train" => {
                let circuit = JointCircuitConfig::new(hidden, relations).with_states(64).init(&device);
                let tables = circuit.endpoint_tables(&context);
                let relation = Tensor::<3>::random([rows, queries, relations], Distribution::Normal(0.0, 1.0), &device);
                let token = std::array::from_fn(|_| Tensor::<3>::random([rows, queries, tokens + 1], Distribution::Normal(0.0, 1.0), &device)
                    .mask_fill(context.outside.clone(), f32::NEG_INFINITY));
                let call_start = std::time::Instant::now();
                let call = circuit.call(queries_tensor.clone(), relation, &token, &tables, &valid, &exact);
                let prepared = call.prepared_decisions(&exact);
                let all = Tensor::<3>::ones([rows, queries, CIRCUIT_FIELDS], &device).equal_elem(1.0);
                let sample = prepared.sample(&all, &base);
                let (_, marginals) = prepared.conditional_log_marginals(true);
                sync(marginals[3].clone());
                let _ = sample.values.into_data();
                if part == "coupling_train" {
                    // One supervised call: the joint gold NLL and the differentiable readouts, then backward.
                    let gold = crate::joint_circuit::JointGoldEvents::from_host((0..(rows * queries) as i64).collect(),
                        (0..rows * queries).flat_map(|index| [1, (index % tokens) as i64, 3, 5, 7]).collect(),
                        (0..(rows * queries) as i64).collect(), vec![true; 5 * rows * queries], rows * queries, &device);
                    let (relation, endpoints) = call.prepared(&exact).conditional_log_marginals(true);
                    let objective = call.joint_nll_from_call(&gold, &exact).0 + endpoints[0].clone().exp().sum() + relation.exp().sum();
                    let _ = objective.backward();
                }
                call_start.elapsed().as_secs_f64()
            }
            other => panic!("unknown part {other}"),
        };
        eprintln!("{}", serde_json::json!({"part": part, "seconds": seconds, "peak_rss_kib": peak_rss_kib(),
            "shape": {"rows": rows, "tokens": tokens, "queries": queries, "hidden": hidden, "relations": relations}}));
    }
}
