//! Encoder-only state circuit (PLAN §0.7): the soft denoiser state given allowed-value sets S.
//!
//! A second five-field circuit with its own parameters. Its potentials read only an
//! encoder-side query vector and the source bank, never a denoiser output or any circuit
//! posterior, so its readout cannot feed its own evidence back. Refinement progress enters
//! only through S and supplied/committed hard evidence; potentials are built once per batch
//! and every call only restricts and re-reads them.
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
}

/// Per-field log marginals `log P_s(x_f | S, E)`: R `[B,Q,R]`, endpoints `[B,Q,V]`.
/// Each includes its own S and hard evidence; padding rows are `-∞`.
#[derive(Debug, Clone)]
pub struct StateReadout {
    pub relation: Tensor<3>,
    pub tokens: [Tensor<3>; 4],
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
        evidence: &CircuitEvidence) -> StateReadout {
        let call = potentials.restricted(allowed).with_gradient_evidence(evidence);
        let (relation, tokens) = call.prepared(evidence).conditional_log_marginals(false);
        StateReadout { relation, tokens }
    }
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
        let state = StateCircuit::read(&call, &unrestricted(), &CircuitEvidence::empty(2, 2, device));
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
        let state = StateCircuit::read(&call, &allowed, &committed);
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

    #[test]
    fn state_circuit_full_support_reads_encoder_only_potentials_cpu() {
        potential_wiring_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn state_circuit_restricted_readout_is_normalized_on_s_and_trains_its_parameters_cpu() {
        support_and_gradient_case(&Device::ndarray().autodiff());
    }
}
