//! Encoder-only state circuit (PLAN §0.7): the soft denoiser state given allowed-value sets S.
//!
//! A second five-field circuit with its own parameters. Its potentials read only an
//! encoder-side query vector and the source bank, never a denoiser output or any circuit
//! posterior, so its readout cannot feed its own evidence back. Refinement progress enters
//! only through S and supplied/committed hard evidence; potentials are built once per batch
//! and every call only restricts and re-reads them.
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use crate::joint_circuit::{CircuitCall, CircuitEvidence, JointCircuit, JointCircuitConfig, RelationDomains, CIRCUIT_FIELDS};
use crate::pointer::SourcePointerContext;

#[derive(Config, Debug)]
pub struct StateCircuitConfig {
    pub hidden: usize,
    pub relations: usize,
    /// Smaller than the coupling circuit's K64 by default; the state only summarizes S.
    #[config(default = 32)]
    pub states: usize,
}

impl StateCircuitConfig {
    pub fn init(&self, device: &Device) -> StateCircuit {
        let square = || LinearConfig::new(self.hidden, self.hidden).with_bias(false).init(device);
        StateCircuit {
            circuit: JointCircuitConfig::new(self.hidden, self.relations).with_states(self.states).init(device),
            relation_prior: LinearConfig::new(self.hidden, self.relations).init(device),
            endpoint_queries: std::array::from_fn(|_| square()),
            actions: StateActions::new(self.hidden, device),
            input_gate: Param::from_tensor(Tensor::zeros([CIRCUIT_FIELDS], device)),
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
    pub actions: StateActions,
    /// Per-field scale of the soft input, zero at initialization: an imported v9 model
    /// computes exactly its v9 function until training opens the gate.
    pub input_gate: Param<Tensor<1>>,
}

/// Per-field log marginals `log P_s(x_f | S, E)`: R `[B,Q,R]`, endpoints `[B,Q,V]`.
/// Each includes its own S and hard evidence; padding rows are `-∞`.
/// `gate: [5]` scales each field's expected embedding where the denoiser reads it.
#[derive(Debug, Clone)]
pub struct StateReadout {
    pub relation: Tensor<3>,
    pub tokens: [Tensor<3>; 4],
    pub gate: Tensor<1>,
}

impl StateReadout {
    /// Field gate broadcastable to `[B,Q,H]` in the dtype of `like`.
    pub fn field_gate(&self, field: usize, like: &Tensor<3>) -> Tensor<3> {
        self.gate.clone().slice([field..field + 1]).reshape([1, 1, 1]).cast(like.dtype())
    }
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

    /// Soft state for one refinement call. Observed potentials receive no gradient
    /// through their own fixed value, as in the coupling circuit's likelihood path.
    pub fn read(potentials: &CircuitCall, allowed: &[Option<Tensor<3, Bool>>; CIRCUIT_FIELDS],
        evidence: &CircuitEvidence, gate: Tensor<1>) -> StateReadout {
        let call = potentials.restricted(allowed).with_gradient_evidence(evidence);
        let (relation, tokens) = call.prepared(evidence).conditional_log_marginals(false);
        StateReadout { relation, tokens, gate }
    }

    /// Direct supervision: the weighted gold-event NLL under the unrestricted state circuit
    /// given supplied evidence, the distribution whose detached prior ranks S.
    pub fn gold_nll(potentials: &CircuitCall, gold: &crate::joint_circuit::JointGoldEvents,
        supplied: &CircuitEvidence) -> Tensor<1> {
        potentials.with_gradient_evidence(supplied).joint_nll_from_call(gold, supplied).0
    }

    /// Detached full-support prior log marginals, the distractor ranking for every call of a batch.
    pub fn rankings(potentials: &CircuitCall) -> [Tensor<3>; CIRCUIT_FIELDS] {
        let [batch, queries] = potentials.layout();
        let empty = CircuitEvidence::empty(batch, queries, &potentials.device());
        let (relation, tokens) = potentials.prepared_decisions(&empty).conditional_log_marginals(false);
        [relation, tokens[0].clone(), tokens[1].clone(), tokens[2].clone(), tokens[3].clone()].map(|ranking| ranking.inner())
    }

    /// S around known centers (PLAN §0.7 steps 3 and 5): gold in training, the previous
    /// sample in both training and inference, one kernel for both. `levels: [B,Q,5]`.
    pub fn around(rankings: &[Tensor<3>; CIRCUIT_FIELDS], centers: &CircuitEvidence, levels: &Tensor<3>,
        full_probability: f64) -> [Option<Tensor<3, Bool>>; CIRCUIT_FIELDS] {
        let [batch, queries, fields] = levels.dims();
        assert_eq!(fields, CIRCUIT_FIELDS);
        std::array::from_fn(|field| {
            let column = [0..batch, 0..queries, field..field + 1];
            Some(allowed_around(&centers.values.clone().inner().slice(column.clone()), &centers.known.clone().inner().slice(column.clone()),
                rankings[field].clone(), levels.clone().inner().slice(column), full_probability))
        })
    }
}

/// Engineering default for the kernel's full-mask probability p; tuned in step 7, not measured.
pub const STATE_FULL_MASK_PROBABILITY: f64 = 0.25;

/// Kernel variates for per-field levels `t ∈ [0,1]` (`[B,Q,5]`): `t = 1` is fully masked
/// (the kernel's full branch); otherwise `u = p + (1-p) t`, so `k = round(n^t) - 1`.
pub fn kernel_uniforms(levels: &Tensor<3>, full_probability: f64) -> Tensor<3> {
    levels.clone().mul_scalar(1.0 - full_probability).add_scalar(full_probability)
        .mask_fill(levels.clone().greater_equal_elem(1.0), 0.0)
}

/// How S evolves across one rollout. Queries whose `gold.1` is true center on `gold.0`
/// where it is known; all others center on the previous call's exact draw. Training
/// samples state actions with `action_uniforms` (one `[B,Q,5]` per call, replayable);
/// `None` takes the argmax action, as inference does.
#[derive(Debug, Clone)]
pub struct StateSchedule {
    pub action_uniforms: Option<Vec<Tensor<3>>>,
    pub gold: Option<(CircuitEvidence, Tensor<2, Bool>)>,
    pub full_probability: f64,
}

/// Per-field state actions, in logit order.
pub const STATE_SHRINK: usize = 0;
pub const STATE_HOLD: usize = 1;
pub const STATE_REMASK: usize = 2;
const STATE_ACTION_COUNT: usize = 3;
const STATE_FIELD_FEATURES: usize = 5;
pub const STATE_ACTION_FEATURES: usize = CIRCUIT_FIELDS * STATE_FIELD_FEATURES + 2;
const STATE_ACTION_HIDDEN: usize = 32;
/// Initial shrink preference: the untrained argmax reproduces the fixed narrowing schedule.
const STATE_SHRINK_BIAS: f32 = 2.0;

/// Learned shrink/hold/remask controller for each unresolved field's level (PLAN §0.7 step 6).
/// Hard commitment stays the separate stop action; S is the reversible provisional state.
#[derive(Module, Debug)]
pub struct StateActions {
    pub projection: Linear,
    pub actions: Linear,
    pub baseline: Linear,
}

impl StateActions {
    pub fn new(hidden: usize, device: &Device) -> Self {
        let mut bias = vec![0.0f32; CIRCUIT_FIELDS * STATE_ACTION_COUNT];
        for field in 0..CIRCUIT_FIELDS { bias[field * STATE_ACTION_COUNT + STATE_SHRINK] = STATE_SHRINK_BIAS; }
        let mut actions = LinearConfig::new(STATE_ACTION_HIDDEN, CIRCUIT_FIELDS * STATE_ACTION_COUNT)
            .with_initializer(burn::nn::Initializer::Zeros).init(device);
        actions.bias = Some(burn::module::Param::from_tensor(Tensor::from_data(
            TensorData::new(bias, [CIRCUIT_FIELDS * STATE_ACTION_COUNT]), device)));
        Self { projection: LinearConfig::new(hidden + STATE_ACTION_FEATURES, STATE_ACTION_HIDDEN).init(device),
            actions, baseline: LinearConfig::new(STATE_ACTION_HIDDEN, 1).init(device) }
    }

    /// Choose next-call levels for fields with a defined draw (`centered: [B,Q,5]`) of active
    /// queries. Features are detached extractor readouts, like the existing action heads.
    /// One record row per real query; its log probability sums over its centered fields.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(&self, hidden: &Tensor<3>, state: &StateReadout, levels: &Tensor<3>, proposals: &Tensor<3, Int>,
        centered: &Tensor<3, Bool>, uniforms: Option<&Tensor<3>>, index: usize, calls: usize,
        slot_documents: &[std::sync::Arc<Vec<Option<usize>>>]) -> (Tensor<3>, crate::refinement_action::ActionRecord) {
        let [b, q, h] = hidden.dims();
        let device = hidden.device();
        let detach = |value: Tensor<3>| if device.is_autodiff() { value.inner().autodiff() } else { value };
        let logs = [state.relation.clone(), state.tokens[0].clone(), state.tokens[1].clone(), state.tokens[2].clone(), state.tokens[3].clone()];
        let centered_float = centered.clone().float();
        let fields = (0..CIRCUIT_FIELDS).map(|field| {
            let log = detach(logs[field].clone());
            let width = log.dims()[2];
            let probability = log.clone().exp();
            let entropy = -(probability.clone() * log.clone().clamp_min(-80.0)).sum_dim(2) / (width.max(2) as f64).ln();
            let draw = proposals.clone().slice([0..b, 0..q, field..field + 1]).clamp(0, width as i64 - 1);
            Tensor::cat(vec![levels.clone().slice([0..b, 0..q, field..field + 1]), entropy, probability.max_dim(2),
                log.gather(2, draw).clamp_min(-80.0) / 80.0, centered_float.clone().slice([0..b, 0..q, field..field + 1])], 2)
        }).collect::<Vec<_>>();
        let step = 1.0 / (calls - 1).max(1) as f32;
        let progress = Tensor::<3>::full([b, q, 1], (index + 1) as f32 * step, &device);
        let features = Tensor::cat([vec![detach(hidden.clone()).cast(burn::tensor::DType::F32)], fields,
            vec![progress.clone(), progress.neg().add_scalar(1.0)]].concat(), 2);
        let mut rows = Vec::new(); let mut owners = Vec::new(); let mut queries = Vec::new();
        for (row, slots) in slot_documents.iter().enumerate() {
            for (query, document) in slots.iter().enumerate() {
                if let Some(document) = document { rows.push((row * q + query) as i32); owners.push((row, *document)); queries.push(Some(query)); }
            }
        }
        let count = rows.len();
        let select = Tensor::<1, Int>::from_data(TensorData::new(rows.clone(), [count]), &device);
        let hidden_actions = burn::tensor::activation::relu(self.projection.forward(
            features.reshape([b * q, h + STATE_ACTION_FEATURES]).select(0, select.clone())));
        let logp = burn::tensor::activation::log_softmax(
            self.actions.forward(hidden_actions.clone()).reshape([count, CIRCUIT_FIELDS, STATE_ACTION_COUNT]), 2);
        let mask = centered.clone().reshape([b * q, CIRCUIT_FIELDS]).select(0, select.clone());
        let chosen = match uniforms {
            // Inverse CDF over the three actions with one replayable variate per field.
            Some(uniforms) => {
                let uniform = uniforms.clone().inner().reshape([b * q, CIRCUIT_FIELDS]).select(0, select.clone())
                    .reshape([count, CIRCUIT_FIELDS, 1]);
                logp.clone().inner().exp().cumsum(2).lower_equal(uniform.expand([count, CIRCUIT_FIELDS, STATE_ACTION_COUNT]))
                    .int().sum_dim(2).clamp_max(STATE_ACTION_COUNT as i64 - 1)
            }
            None => logp.clone().inner().argmax(2),
        };
        let chosen = chosen.mask_fill(mask.clone().bool_not().unsqueeze_dim(2), STATE_HOLD as i64);
        let log_probability = (logp.gather(2, chosen.clone()).squeeze_dim::<2>(2) * mask.clone().float()).sum_dim(1).squeeze_dim(1);
        let baseline = self.baseline.forward(hidden_actions).squeeze_dim(1);
        let action = Tensor::<3, Int>::from_data(TensorData::new(vec![STATE_HOLD as i64; b * q * CIRCUIT_FIELDS], [b, q, CIRCUIT_FIELDS]), &device)
            .reshape([b * q, CIRCUIT_FIELDS]).select_assign(0, select, chosen.reshape([count, CIRCUIT_FIELDS])
                .sub_scalar(STATE_HOLD as i64), burn::tensor::IndexingUpdateOp::Add).reshape([b, q, CIRCUIT_FIELDS]);
        let next = levels.clone().sub_scalar(step).clamp_min(0.0).mask_where(action.clone().equal_elem(STATE_HOLD as i64), levels.clone())
            .mask_fill(action.equal_elem(STATE_REMASK as i64), 1.0);
        let eligible = mask.int().sum_dim(1).greater_elem(0).reshape([count]).to_data().try_to_vec_as::<bool>()
            .expect("state action eligibility");
        let executed_rows = eligible.iter().filter(|&&live| live).count();
        let record = crate::refinement_action::ActionRecord { log_probability, baseline, owners, queries,
            selected: vec![false; count], forced: vec![false; count], eligible, executed_rows, padded_rows: b * q - executed_rows,
            costs: vec![0.0; count], at_cap: false };
        (next.inner(), record)
    }
}


/// Allowed set around `center: [B,Q,1]`: the center plus the `k` legal values with the
/// highest `ranking: [B,Q,V]` (`-∞` = illegal); ties at the k-th score enter together.
/// With probability `full_probability` (and always for unknown centers) the field is
/// fully masked, returned as all-true; legality already lives in the potentials.
/// Otherwise `t = (u-p)/(1-p)` and `k = round(n^t) - 1` for `n` legal values: geometric
/// in t, from a singleton toward full support. The explicit full-mask mass covers the
/// first inference call, which a continuous schedule would almost never sample.
pub fn allowed_around(center: &Tensor<3, Int>, known: &Tensor<3, Bool>, ranking: Tensor<3>, uniform: Tensor<3>,
    full_probability: f64) -> Tensor<3, Bool> {
    assert!((0.0..1.0).contains(&full_probability));
    let [batch, queries, values] = ranking.dims();
    assert_eq!(center.dims(), [batch, queries, 1]);
    let device = ranking.device();
    let legal = ranking.clone().greater_elem(f32::NEG_INFINITY);
    let count = legal.clone().int().sum_dim(2).float();
    let level = (uniform.clone().sub_scalar(full_probability) / (1.0 - full_probability)).clamp(0.0, 1.0);
    let size = (count.powf(level).round().sub_scalar(1.0)).clamp_min(0.0);
    let positions = Tensor::<1, Int>::arange(0..values as i64, &device).reshape([1, 1, values]).expand([batch, queries, values]);
    let is_center = positions.equal(center.clone().expand([batch, queries, values]));
    let score = ranking.mask_fill(is_center.clone(), f32::NEG_INFINITY);
    let threshold = score.clone().sort_descending(2).gather(2, size.clone().sub_scalar(1.0).clamp_min(0.0).int())
        .mask_fill(size.equal_elem(0.0), f32::INFINITY);
    let allowed = score.greater_equal(threshold.expand([batch, queries, values])).bool_and(legal).bool_or(is_center);
    let full = uniform.lower_elem(full_probability).bool_or(known.clone().bool_not());
    allowed.bool_or(full.expand([batch, queries, values]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{SlotPlan, boolean, float};
    use crate::pointer::SourcePointerDocument;
    use burn::module::Param;
    use dre_core::DocumentLayout;

    fn host<const D: usize>(value: &Tensor<D>) -> Vec<f64> {
        value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
    }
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
    fn unrestricted() -> [Option<Tensor<3, Bool>>; CIRCUIT_FIELDS] { std::array::from_fn(|_| None) }

    /// With zero circuit reweighting and one state, the full-S readout is exactly the
    /// encoder-only potentials: domain-masked relation softmax and source-token softmax.
    fn potential_wiring_case(device: &Device) {
        let f = fixture(device);
        let mut model = StateCircuitConfig::new(2, 3).with_states(1).init(device);
        model.circuit.relation_table = Param::from_tensor(Tensor::zeros([3, 1], device));
        for endpoint in &mut model.circuit.endpoints { endpoint.weight = Param::from_tensor(Tensor::zeros([2, 1], device)); }
        let domains = RelationDomains::all(&f.plan, 3, 2, device);
        let call = model.potentials(f.queries.clone(), &f.context, &domains, &f.valid);
        let state = StateCircuit::read(&call, &unrestricted(), &CircuitEvidence::empty(2, 2, device), Tensor::ones([5], device));
        let queries = host(&f.queries);
        let weight = |linear: &Linear| host(&linear.weight.val());
        let relation_bias = host(&model.relation_prior.bias.as_ref().unwrap().val());
        let values = host(&f.context.values);
        let outside = f.context.outside.to_data().try_to_vec_as::<bool>().unwrap();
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
    }

    fn support_and_gradient_case(device: &Device) {
        let f = fixture(device);
        let model = StateCircuitConfig::new(2, 3).with_states(4).init(device);
        let domains = RelationDomains::all(&f.plan, 3, 2, device);
        let call = model.potentials(f.queries.clone(), &f.context, &domains, &f.valid);
        // Row 0, query 0: R ∈ {0,2}, SS = token 1, SE ∈ {0,1}; other queries unrestricted.
        let relation = boolean(vec![true, false, true].into_iter().chain(std::iter::repeat_n(true, 9)).collect(), [2, 2, 3], device);
        let subject = boolean(vec![false, true, false].into_iter().chain(std::iter::repeat_n(true, 9)).collect(), [2, 2, 3], device);
        let end = boolean(vec![true, true, false].into_iter().chain(std::iter::repeat_n(true, 9)).collect(), [2, 2, 3], device);
        let allowed = [Some(relation), Some(subject), Some(end), None, None];
        let mut values = vec![0; 20]; let mut known = vec![false; 20];
        values[5 + 2] = 1; known[5 + 2] = true;
        let committed = CircuitEvidence::from_host(values, known, 2, 2, device);
        let state = StateCircuit::read(&call, &allowed, &committed, Tensor::ones([5], device));
        let logs = [state.relation.clone(), state.tokens[0].clone(), state.tokens[1].clone(), state.tokens[2].clone(), state.tokens[3].clone()];
        for (field, log) in logs.iter().enumerate() {
            let values = host(log);
            for query in 0..3 {
                let row = &values[query * 3..query * 3 + 3];
                close(row.iter().map(|value| value.exp()).sum(), 1.0);
            }
            assert!(values[9..].iter().all(|value| *value == f64::NEG_INFINITY));
            if field == 0 { assert_eq!(values[1], f64::NEG_INFINITY); }
            if field == 1 { close(values[1], 0.0); }
            if field == 2 { assert_eq!(values[2], f64::NEG_INFINITY); }
        }
        // Committed SE (query 1) is a delta at its value.
        close(host(&state.tokens[1])[3 + 1], 0.0);
        // A soft readout trains every state-circuit parameter group and the encoder-side query.
        let objective = state.relation.clone().slice([0..1, 0..1, 2..3]).exp().sum()
            + state.tokens[2].clone().slice([0..1, 1..2, 1..2]).exp().sum();
        let gradients = objective.backward();
        let nonzero = |values: Vec<f64>| values.iter().all(|value| value.is_finite()) && values.iter().any(|value| value.abs() > 1e-7);
        assert!(nonzero(host(&model.relation_prior.weight.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&model.endpoint_queries[2].weight.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&model.circuit.relation_table.val().grad(&gradients).unwrap())));
        assert!(nonzero(host(&f.queries.grad(&gradients).unwrap())));
    }

    fn bools(tensor: &Tensor<3, Bool>) -> Vec<bool> { tensor.to_data().try_to_vec_as::<bool>().unwrap() }

    fn allowed_around_case(device: &Device) {
        // Five legal values (index 1 illegal); center 2 is excluded from the distractor ranking.
        let ranking = float(vec![0.5, f32::NEG_INFINITY, 2.0, 1.0, 3.0, -1.0], [1, 1, 6], device);
        let center = crate::plan::int(vec![2], [1, 1, 1], device);
        let known = boolean(vec![true], [1, 1, 1], device);
        let around = |uniform: f32, known: &Tensor<3, Bool>| bools(&allowed_around(&center, known, ranking.clone(),
            float(vec![uniform], [1, 1, 1], device), 0.25));
        assert_eq!(around(0.1, &known), vec![true; 6], "full-mask draw");
        assert_eq!(around(0.9, &boolean(vec![false], [1, 1, 1], device)), vec![true; 6], "unknown center");
        assert_eq!(around(0.25, &known), vec![false, false, true, false, false, false], "t=0 is the singleton");
        // t = ln 3.2 / ln 5: round(5^t) = 3, so the two best non-center legal values join.
        let level = 3.2f64.ln() / 5f64.ln();
        assert_eq!(around((0.25 + 0.75 * level) as f32, &known), vec![false, false, true, true, true, false]);
        assert_eq!(around(0.999, &known), vec![true, false, true, true, true, true], "t→1 reaches all legal values");
    }

    fn corruption_case(device: &Device) {
        let f = fixture(device);
        let model = StateCircuitConfig::new(2, 3).with_states(4).init(device);
        let domains = RelationDomains::all(&f.plan, 3, 2, device);
        let call = model.potentials(f.queries.clone(), &f.context, &domains, &f.valid);
        let gold = CircuitEvidence::from_host(vec![2, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0],
            vec![true, true, true, true, true, true, false, true, true, true, true, true, true, true, true,
                false, false, false, false, false], 2, 2, device);
        let mut uniforms = vec![0.6f32; 20]; uniforms[2] = 0.1; uniforms[4] = 0.25;
        let allowed = StateCircuit::around(&StateCircuit::rankings(&call), &gold, &float(uniforms, [2, 2, 5], device), 0.25);
        let values = gold.values.to_data().try_to_vec_as::<i64>().unwrap();
        let known = bools(&gold.known);
        let outside = bools(&f.context.outside);
        for (field, allowed) in allowed.iter().enumerate() {
            let allowed = bools(allowed.as_ref().unwrap());
            for query in 0..4 {
                let set = &allowed[query * 3..query * 3 + 3];
                let index = query * 5 + field;
                if !known[index] || index == 2 { assert_eq!(set, [true; 3]); continue; }
                assert!(set[values[index] as usize], "gold stays in S");
                if index == 4 { assert_eq!(set.iter().filter(|value| **value).count(), 1); }
                if field > 0 {
                    for token in 0..3 { assert!(!set[token] || !outside[query * 3 + token] || token == values[index] as usize); }
                }
            }
        }
        // Training readouts under corrupted S stay normalized and contain their gold value.
        let state = StateCircuit::read(&call, &allowed, &CircuitEvidence::empty(2, 2, device), Tensor::ones([5], device));
        close(host(&state.relation)[0..3].iter().map(|value| value.exp()).sum(), 1.0);
        assert!(host(&state.relation)[2].is_finite());
    }

    #[test]
    fn state_levels_map_full_to_the_mask_branch_and_zero_to_a_singleton() {
        let device = Device::ndarray();
        let uniforms = host(&kernel_uniforms(&float(vec![1.0, 0.0, 0.5], [1, 1, 3], &device), 0.25));
        assert_eq!(uniforms[0], 0.0, "t = 1 is fully masked");
        close(uniforms[1], 0.25);
        close(uniforms[2], 0.625);
    }
    #[test]
    fn state_corruption_keeps_center_and_follows_the_geometric_size_schedule_cpu() {
        allowed_around_case(&Device::ndarray());
    }
    #[test]
    fn state_corruption_from_own_prior_keeps_gold_and_legal_support_cpu() {
        corruption_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn state_circuit_full_support_reads_encoder_only_potentials_cpu() {
        potential_wiring_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn state_circuit_restricted_readout_is_normalized_on_s_and_trains_its_parameters_cpu() {
        support_and_gradient_case(&Device::ndarray().autodiff());
    }
}
