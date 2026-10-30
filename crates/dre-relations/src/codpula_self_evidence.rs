//! Learned soft evidence from Codpula's own previous draw, with no second circuit.
//!
//! After each call, every field with a valid draw becomes evidence for the next call's Codpula:
//! `log L_f(v) = 0` at the draw and `-s_f` elsewhere, so `P(x) ∝ P(x | E) Π_f L_f(x_f)`. No
//! value is removed, the draw stays joint, and a lower `s_f` remasks. A small MLP reads detached
//! confidence features of the previous call and sets `s_f = cap · tanh(z_f)`. Its output layer
//! starts at zero, so `s = 0` reproduces the model without it. Codpula's gold likelihood is taken
//! through the weighted call, so `s` grows where earlier draws are right and shrinks (or turns
//! negative, pushing away from the draw) where they are wrong: the self-reinforcement is learned,
//! not fixed.
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use crate::joint_circuit::{CircuitEvidence, CIRCUIT_FIELDS};

/// Per field: the draw's previous log probability, normalized entropy, repeats; plus call progress.
pub const SELF_EVIDENCE_FEATURES: usize = 3 * CIRCUIT_FIELDS + 1;
/// Largest strength magnitude in nats.
pub const SELF_EVIDENCE_CAP: f64 = 9.0;
/// Repeats saturate here in the features.
const REPEAT_SCALE: f64 = 3.0;

#[derive(Module, Debug)]
pub struct CodpulaSelfEvidence {
    pub hidden: Linear,
    pub strength: Linear,
}

impl CodpulaSelfEvidence {
    pub fn new(width: usize, device: &Device) -> Self {
        let mut strength = LinearConfig::new(width, CIRCUIT_FIELDS).init(device);
        strength.weight = Param::from_tensor(Tensor::zeros([width, CIRCUIT_FIELDS], device));
        strength.bias = Some(Param::from_tensor(Tensor::zeros([CIRCUIT_FIELDS], device)));
        Self { hidden: LinearConfig::new(SELF_EVIDENCE_FEATURES, width).init(device), strength }
    }

    /// `features: [B,Q,F]` (detached) → strengths `[B,Q,5]` in `(-cap, cap)`, zero at initialization.
    pub fn strength(&self, features: Tensor<3>) -> Tensor<3> {
        burn::tensor::activation::tanh(self.strength.forward(burn::tensor::activation::relu(self.hidden.forward(features))))
            .mul_scalar(SELF_EVIDENCE_CAP)
    }
}

/// The previous call's draws on fields that had a valid draw, and consecutive repeats.
#[derive(Debug, Clone)]
pub struct PreviousDraws {
    pub draws: CircuitEvidence,
    pub repeats: Tensor<3, Int>,
}

impl PreviousDraws {
    /// Append one call's draws (`drawn`: candidate fields with a valid draw).
    pub fn next(previous: Option<&Self>, draws: Tensor<3, Int>, drawn: Tensor<3, Bool>) -> Self {
        let repeats = match previous {
            Some(previous) => {
                let same = drawn.clone().bool_and(previous.draws.known.clone()).bool_and(draws.clone().equal(previous.draws.values.clone()));
                previous.repeats.clone().add_scalar(1).mask_fill(same.bool_not(), 1)
            }
            None => Tensor::ones(draws.dims(), &draws.device()),
        }.mask_fill(drawn.clone().bool_not(), 0);
        Self { draws: CircuitEvidence { values: draws.mask_fill(drawn.clone().bool_not(), 0), known: drawn }, repeats }
    }

    /// Detached `[B,Q,F]` features from the previous call's Codpula log marginals.
    pub fn features(&self, relation: &Tensor<3>, tokens: &[Tensor<3>; 4], progress: f32) -> Tensor<3> {
        let [batch, queries, _] = relation.dims();
        let logs = [relation, &tokens[0], &tokens[1], &tokens[2], &tokens[3]];
        let known = self.draws.known.clone().inner();
        let mut columns = Vec::with_capacity(SELF_EVIDENCE_FEATURES);
        for (field, log) in logs.into_iter().enumerate() {
            let log = log.clone().inner();
            let width = log.dims()[2];
            let column = [0..batch, 0..queries, field..field + 1];
            let missing = known.clone().slice(column.clone()).bool_not();
            let draw = self.draws.values.clone().inner().slice(column.clone()).clamp(0, width as i64 - 1);
            let chosen = log.clone().gather(2, draw).clamp_min(-20.0).div_scalar(20.0).mask_fill(missing.clone(), 0.0);
            let probability = log.clone().exp();
            let entropy = (-(probability * log.clamp_min(-80.0)).sum_dim(2) / (width.max(2) as f64).ln()).mask_fill(missing.clone(), 0.0);
            let repeats = self.repeats.clone().inner().slice(column).float().div_scalar(REPEAT_SCALE).clamp_max(1.0);
            columns.extend([chosen, entropy, repeats]);
        }
        columns.push(columns[0].clone().mul_scalar(0.0).add_scalar(progress));
        let features = Tensor::cat(columns, 2);
        if relation.device().is_autodiff() { features.autodiff() } else { features }
    }

    /// `log L_f(v) = 0` at the draw and `-s_f` at every other value of drawn fields; undrawn
    /// fields get no evidence. `widths` are the field axes (R, then token axes).
    pub fn log_weights(&self, strength: &Tensor<3>, widths: [usize; CIRCUIT_FIELDS]) -> [Option<Tensor<3>>; CIRCUIT_FIELDS] {
        let [batch, queries, _] = strength.dims();
        let device = strength.device();
        std::array::from_fn(|field| {
            let column = [0..batch, 0..queries, field..field + 1];
            let width = widths[field];
            let known = self.draws.known.clone().slice(column.clone());
            let penalty = strength.clone().slice(column.clone()).mask_fill(known.clone().bool_not(), 0.0).neg();
            let positions = Tensor::<1, Int>::arange(0..width as i64, &device).reshape([1, 1, width]).expand([batch, queries, width]);
            let at_draw = positions.equal(self.draws.values.clone().slice(column).expand([batch, queries, width]));
            Some(penalty.expand([batch, queries, width]).mask_fill(at_draw, 0.0))
        })
    }

    pub fn slot_view(&self, row: usize, queries: std::ops::Range<usize>) -> Self {
        Self { draws: self.draws.slot_view(row, queries.clone()), repeats: self.repeats.clone().slice([row..row + 1, queries]) }
    }
}
