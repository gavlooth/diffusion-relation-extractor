//! Confidence-asynchronous annotation refinement (spec §6.5, ablation A8).
//!
//! Fixed remains the default until a real held-out comparison passes the quality/cost gate.
//! Training uses the same update rates and regret rule, but never stops slots early.
use burn::prelude::*;
use burn::tensor::{DType, activation::softmax};

use crate::state::{DenoiseSchedule, EVIDENCE, FIELDS, MASKED_FIELDS, RELATION, SoftState, StepOutput};

/// Inference and training update policy. No learned parameters are added.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RefinementPolicy {
    #[default]
    Fixed,
    Adaptive(AdaptiveConfig),
}

/// Choices left open by §6.5. Rates interpolate linearly with the current top-two margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveConfig {
    pub eta_min: f64,
    pub eta_max: f64,
    pub visibility_min: f64,
    pub visibility_max: f64,
    pub change_epsilon: f64,
    pub stable_steps: usize,
    pub minimum_steps: usize,
    /// A high margin still requires a small distribution change; top-1 alone never stops a slot.
    pub stop_margin: f64,
    pub margin_change_epsilon: f64,
    pub regret_drop: f64,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            eta_min: 0.35, eta_max: 0.8, visibility_min: 0.5, visibility_max: 2.0,
            change_epsilon: 0.01, stable_steps: 2, minimum_steps: 2,
            stop_margin: 0.9, margin_change_epsilon: 0.03, regret_drop: 0.15,
        }
    }
}

impl AdaptiveConfig {
    pub fn validate(&self) {
        assert!(0.0 < self.eta_min && self.eta_min <= self.eta_max && self.eta_max <= 1.0);
        assert!(0.0 <= self.visibility_min && self.visibility_min <= self.visibility_max);
        assert!(self.change_epsilon >= 0.0 && self.margin_change_epsilon >= 0.0);
        assert!(self.stable_steps > 0 && self.minimum_steps > 0);
        assert!((0.0..=1.0).contains(&self.stop_margin) && (0.0..=1.0).contains(&self.regret_drop));
    }
}

/// Original fixed η/ρ update, relocated from `SoftState::update` without changing arithmetic.
pub fn fixed(state: &SoftState, output: &StepOutput, schedule: &DenoiseSchedule) -> SoftState {
    let eta = schedule.eta;
    let blend = |state: &Tensor<3>, logits: &Tensor<3>| {
        state.clone().cast(DType::F32).mul_scalar(1.0 - eta)
            + softmax(logits.clone().cast(DType::F32).div_scalar(schedule.temperature), 2).mul_scalar(eta)
    };
    let device = state.visibility.device();
    let increment = Tensor::<1>::from_floats(MASKED_FIELDS, &device)
        .mul_scalar(schedule.visibility_step()).reshape([1, 1, FIELDS]);
    SoftState {
        relation: blend(&state.relation, &output.relation),
        evidence_start: blend(&state.evidence_start, &output.evidence_start),
        evidence_end: blend(&state.evidence_end, &output.evidence_end),
        visibility: (state.visibility.clone() + increment).clamp(0.0, 1.0),
        subject: state.subject.clone(), object: state.object.clone(), step: state.step.clone().add_scalar(1),
    }
}

/// Top-two probability margin, `[B,M,1]`; unlike entropy it is independent of padded class count.
fn margin(probabilities: &Tensor<3>) -> Tensor<3> {
    if probabilities.dims()[2] == 1 {
        return Tensor::ones([probabilities.dims()[0], probabilities.dims()[1], 1], &probabilities.device());
    }
    let (values, _) = probabilities.clone().topk_with_indices(2, 2);
    let [b, m, _] = values.dims();
    values.clone().slice([0..b, 0..m, 0..1]) - values.slice([0..b, 0..m, 1..2])
}

/// Transition for one masked categorical field, including annotation-only regret re-masking.
/// Observed-field masks must be applied by the caller (observed values and rho=1 stay untouched).
pub fn update_field(
    old: &Tensor<3>, logits: &Tensor<3>, rho: &Tensor<3>,
    schedule: &DenoiseSchedule, policy: &RefinementPolicy,
) -> (Tensor<3>, Tensor<3>) {
    let prediction = softmax(logits.clone().cast(DType::F32).div_scalar(schedule.temperature), 2);
    match policy {
        RefinementPolicy::Fixed => (
            old.clone().cast(DType::F32).mul_scalar(1.0 - schedule.eta) + prediction.mul_scalar(schedule.eta),
            (rho.clone() + schedule.visibility_step()).clamp(0.0, 1.0),
        ),
        RefinementPolicy::Adaptive(config) => {
            let confidence = margin(old);
            adaptive_field(old, prediction, rho, confidence.clone(), confidence, schedule, config)
        }
    }
}

fn adaptive_field(
    old: &Tensor<3>, prediction: Tensor<3>, rho: &Tensor<3>, confidence: Tensor<3>, old_margin: Tensor<3>,
    schedule: &DenoiseSchedule, config: &AdaptiveConfig,
) -> (Tensor<3>, Tensor<3>) {
    config.validate();
    let eta = confidence.clone().mul_scalar(config.eta_max - config.eta_min).add_scalar(config.eta_min);
    let next = old.clone().cast(DType::F32) * eta.clone().neg().add_scalar(1.0) + prediction * eta;
    let delta = confidence.mul_scalar(config.visibility_max - config.visibility_min)
        .add_scalar(config.visibility_min).mul_scalar(schedule.visibility_step());
    let dropped = (old_margin - margin(&next)).greater_elem(config.regret_drop);
    (next, (rho.clone() + delta).clamp(0.0, 1.0).mask_fill(dropped, 0.0))
}

/// Same field rates during unrolled training and inference. Stopping is handled separately.
pub fn update(state: &SoftState, output: &StepOutput, schedule: &DenoiseSchedule, policy: &RefinementPolicy) -> SoftState {
    let RefinementPolicy::Adaptive(config) = policy else { return fixed(state, output, schedule); };
    config.validate();
    let [b, m, _] = state.relation.dims();
    let relation_rho = state.visibility.clone().slice([0..b, 0..m, RELATION..RELATION + 1]);
    let (relation, relation_rho) = update_field(&state.relation, &output.relation, &relation_rho, schedule, policy);
    let evidence_rho = state.visibility.clone().slice([0..b, 0..m, EVIDENCE..EVIDENCE + 1]);
    let start_margin = margin(&state.evidence_start);
    let end_margin = margin(&state.evidence_end);
    let confidence = start_margin.clone().min_pair(end_margin.clone());
    let prediction = |logits: &Tensor<3>| softmax(logits.clone().cast(DType::F32).div_scalar(schedule.temperature), 2);
    let (evidence_start, start_rho) = adaptive_field(&state.evidence_start, prediction(&output.evidence_start), &evidence_rho, confidence.clone(), start_margin, schedule, config);
    let (evidence_end, end_rho) = adaptive_field(&state.evidence_end, prediction(&output.evidence_end), &evidence_rho, confidence, end_margin, schedule, config);
    let visibility = state.visibility.clone()
        .slice_assign([0..b, 0..m, RELATION..RELATION + 1], relation_rho)
        .slice_assign([0..b, 0..m, EVIDENCE..EVIDENCE + 1], start_rho.min_pair(end_rho));
    SoftState { relation, evidence_start, evidence_end, visibility, subject: state.subject.clone(), object: state.object.clone(), step: state.step.clone().add_scalar(1) }
}

/// Host stopping state contains only one counter per real slot, never source tokens or gold annotations.
#[derive(Debug, Clone)]
pub struct StopTracker {
    pub active: Vec<bool>,
    pub steps: Vec<usize>,
    stable: Vec<usize>,
    maximum: usize,
}

impl StopTracker {
    pub fn new(valid: Vec<bool>, maximum: usize) -> Self {
        assert!(maximum > 0);
        let n = valid.len();
        Self { active: valid, steps: vec![0; n], stable: vec![0; n], maximum }
    }

    pub fn observe(&mut self, indices: &[usize], changes: &[f32], margins: &[f32], config: &AdaptiveConfig) {
        assert_eq!(indices.len(), changes.len());
        assert_eq!(indices.len(), margins.len());
        for ((&index, &change), &margin) in indices.iter().zip(changes).zip(margins) {
            assert!(self.active[index], "stopped slots must not be computed");
            self.steps[index] += 1;
            self.stable[index] = if f64::from(change) <= config.change_epsilon { self.stable[index] + 1 } else { 0 };
            let settled = self.stable[index] >= config.stable_steps
                || (f64::from(margin) >= config.stop_margin && f64::from(change) <= config.margin_change_epsilon);
            if self.steps[index] >= self.maximum || (self.steps[index] >= config.minimum_steps && settled) {
                self.active[index] = false;
            }
        }
    }

    pub fn average_steps(&self) -> f64 {
        let real = self.steps.iter().filter(|&&steps| steps > 0).count();
        self.steps.iter().sum::<usize>() as f64 / real.max(1) as f64
    }
}

/// Per-slot maximum change and minimum field margin, copied to host only for inference decisions.
fn convergence(previous: &SoftState, next: &SoftState) -> (Vec<f32>, Vec<f32>) {
    let (changes, margins) = convergence_tensors(previous, next);
    (changes.to_data().try_to_vec_as::<f32>().expect("FP32 changes"), margins.to_data().try_to_vec_as::<f32>().expect("FP32 margins"))
}

fn convergence_tensors(previous: &SoftState, next: &SoftState) -> (Tensor<3>, Tensor<3>) {
    let change = |a: &Tensor<3>, b: &Tensor<3>| (a.clone() - b.clone()).abs().max_dim(2);
    let changes = change(&previous.relation, &next.relation)
        .max_pair(change(&previous.evidence_start, &next.evidence_start))
        .max_pair(change(&previous.evidence_end, &next.evidence_end));
    let margins = margin(&next.relation).min_pair(margin(&next.evidence_start)).min_pair(margin(&next.evidence_end));
    (changes, margins)
}

use crate::{AnnotationDenoiser, DenoiseOutput, DocumentCache, PairFeatures, SlotPlan, SlotTensors};
use crate::plan::int;
use crate::sparse_global_attention::SourceBank;
use dre_core::project;
use crate::pointer::{PointerBank, PointerDenoiseOutput, PointerLogits, PointerState, PointerStepOutput};

/// Full original slot layout, plus actual work performed for each real slot (padding has zero steps).
#[derive(Debug, Clone)]
pub struct ScheduledOutput {
    pub output: DenoiseOutput,
    pub slot_steps: Vec<usize>,
    pub average_steps: f64,
}

#[derive(Debug, Clone)]
pub struct ScheduledPointerOutput {
    pub output: PointerDenoiseOutput,
    pub slot_steps: Vec<usize>,
    pub average_steps: f64,
}

fn gather3(tensor: &Tensor<3>, indices: &Tensor<1, Int>) -> Tensor<3> {
    let [b, m, width] = tensor.dims();
    tensor.clone().reshape([b * m, width]).select(0, indices.clone()).unsqueeze_dim(0)
}

fn assign3(tensor: &Tensor<3>, indices: &Tensor<1, Int>, values: Tensor<3>) -> Tensor<3> {
    let [b, m, width] = tensor.dims();
    let count = indices.dims()[0];
    tensor.clone().reshape([b * m, width])
        .select_assign(0, indices.clone(), values.reshape([count, width]), burn::tensor::IndexingUpdateOp::Assign)
        .reshape([b, m, width])
}

fn gather_state(state: &SoftState, indices: &Tensor<1, Int>) -> SoftState {
    let count = indices.dims()[0];
    let gather = |tensor: &Tensor<2, Int>| {
        let [b, m] = tensor.dims();
        tensor.clone().reshape([b * m]).select(0, indices.clone()).reshape([1, count])
    };
    SoftState {
        relation: gather3(&state.relation, indices),
        evidence_start: gather3(&state.evidence_start, indices),
        evidence_end: gather3(&state.evidence_end, indices),
        visibility: gather3(&state.visibility, indices),
        subject: gather(&state.subject), object: gather(&state.object), step: gather(&state.step),
    }
}

fn assign_state(state: &SoftState, indices: &Tensor<1, Int>, values: SoftState) -> SoftState {
    let [b, m] = state.step.dims();
    let count = indices.dims()[0];
    SoftState {
        relation: assign3(&state.relation, indices, values.relation),
        evidence_start: assign3(&state.evidence_start, indices, values.evidence_start),
        evidence_end: assign3(&state.evidence_end, indices, values.evidence_end),
        visibility: assign3(&state.visibility, indices, values.visibility),
        subject: state.subject.clone(), object: state.object.clone(),
        step: state.step.clone().reshape([b * m])
            .select_assign(0, indices.clone(), values.step.reshape([count]), burn::tensor::IndexingUpdateOp::Assign)
            .reshape([b, m]),
    }
}

impl AnnotationDenoiser {
    /// Fixed is exactly `run`; adaptive gathers only live slots before queries, source reads, graph
    /// queries and heads. Stopped slots retain their last graph keys/values, not recomputed features.
    pub fn run_with_policy(
        &self,
        plan: &SlotPlan,
        pairs: &PairFeatures,
        cache: &DocumentCache,
        slots: &SlotTensors,
        schedule: &DenoiseSchedule,
        relation_prior: Option<&[f32]>,
        policy: &RefinementPolicy,
    ) -> ScheduledOutput {
        self.run_with_policy_hooks(plan, pairs, cache, slots, schedule, relation_prior, policy, |_, output, _| output, |_| {})
    }

    /// Per-pass integration hooks. `transform` sees the full original-layout state, compact
    /// `[1,A,*]` logits, and their original flat indices (fixed includes padded positions).
    /// It runs before the scheduler update; `observe` runs after every complete iteration,
    /// with a one-based iteration index. No hook runs for an empty episode.
    pub fn run_with_policy_hooks(
        &self,
        plan: &SlotPlan,
        pairs: &PairFeatures,
        cache: &DocumentCache,
        slots: &SlotTensors,
        schedule: &DenoiseSchedule,
        relation_prior: Option<&[f32]>,
        policy: &RefinementPolicy,
        mut transform: impl FnMut(&SoftState, StepOutput, &[usize]) -> StepOutput,
        mut observe: impl FnMut(usize),
    ) -> ScheduledOutput {
        self.check_schedule(schedule);
        let mut valid = vec![false; slots.batch * slots.slots_per_row];
        for (row, entries) in plan.rows().iter().enumerate() {
            valid[row * slots.slots_per_row..row * slots.slots_per_row + entries.len()].fill(true);
        }
        let RefinementPolicy::Adaptive(config) = policy else {
            let device = pairs.pairs.device();
            let mut state = SoftState::initial(plan, slots, self.labels(), relation_prior, &device);
            let (b, m, t) = (slots.batch, slots.slots_per_row, slots.tokens);
            let steps = if m == 0 { 0 } else { schedule.steps };
            let mut last = StepOutput {
                relation: Tensor::empty([b, 0, self.labels()], &device),
                evidence_start: Tensor::empty([b, 0, t], &device),
                evidence_end: Tensor::empty([b, 0, t], &device),
            };
            let indices: Vec<_> = (0..b * m).collect();
            for step in 0..steps {
                let output = self.step(pairs, cache, slots, &state, schedule.slot_chunk);
                let compact = StepOutput {
                    relation: output.relation.reshape([1, b * m, self.labels()]),
                    evidence_start: output.evidence_start.reshape([1, b * m, t]),
                    evidence_end: output.evidence_end.reshape([1, b * m, t]),
                };
                let transformed = transform(&state, compact, &indices);
                let output = StepOutput {
                    relation: transformed.relation.reshape([b, m, self.labels()]),
                    evidence_start: transformed.evidence_start.reshape([b, m, t]),
                    evidence_end: transformed.evidence_end.reshape([b, m, t]),
                };
                state = fixed(&state, &output, schedule);
                last = output;
                observe(step + 1);
            }
            let output = DenoiseOutput { state, last, steps };
            let slot_steps = valid.iter().map(|&real| if real { output.steps } else { 0 }).collect();
            return ScheduledOutput { average_steps: if valid.iter().any(|&v| v) { output.steps as f64 } else { 0.0 }, output, slot_steps };
        };
        config.validate();
        let device = pairs.pairs.device();
        assert!(!device.is_autodiff(), "adaptive stopping is inference-only");
        let mut state = SoftState::initial(plan, slots, self.labels(), relation_prior, &device);
        let [b, m, labels] = state.relation.dims();
        let t = slots.tokens;
        let mut last = StepOutput {
            relation: Tensor::zeros([b, m, labels], &device),
            evidence_start: Tensor::zeros([b, m, t], &device),
            evidence_end: Tensor::zeros([b, m, t], &device),
        };
        let mut tracker = StopTracker::new(valid, schedule.steps);
        let (mut keys, mut values) = self.graph.active_cache(b * m, &device);
        let mut iterations = 0;
        while tracker.active.iter().any(|&active| active) && iterations < schedule.steps {
            for row in 0..b {
                let active: Vec<usize> = (row * m..(row + 1) * m).filter(|&i| tracker.active[i]).collect();
                if active.is_empty() { continue; }
                let indices = int(active.iter().map(|&i| i as i32).collect(), [active.len()], &device);
                let compact_state = gather_state(&state, &indices);
                let (output, _) = self.active_row_step(plan, pairs, cache, slots, &compact_state, row, &active, &indices, &mut keys, &mut values, schedule.slot_chunk, None);
                let output = transform(&state, output, &active);
                let next = update(&compact_state, &output, schedule, policy);
                let (changes, margins) = convergence(&compact_state, &next);
                tracker.observe(&active, &changes, &margins, config);
                state = assign_state(&state, &indices, next);
                last.relation = assign3(&last.relation, &indices, output.relation);
                last.evidence_start = assign3(&last.evidence_start, &indices, output.evidence_start);
                last.evidence_end = assign3(&last.evidence_end, &indices, output.evidence_end);
            }
            iterations += 1;
            observe(iterations);
        }
        ScheduledOutput { output: DenoiseOutput { state, last, steps: iterations }, average_steps: tracker.average_steps(), slot_steps: tracker.steps }
    }

    fn active_row_step(
        &self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        state: &SoftState, row: usize, active: &[usize], indices: &Tensor<1, Int>,
        keys: &mut Tensor<3>, values: &mut Tensor<3>, chunk: usize,
        pointers: Option<(&PointerState, &PointerBank)>,
    ) -> (StepOutput, Option<PointerLogits>) {
        let device = pairs.pairs.device();
        let (b, m, c, t) = (slots.batch, slots.slots_per_row, active.len(), slots.tokens);
        let mut compact = slots.clone();
        compact.batch = 1;
        compact.slots_per_row = c;
        let gather = |tensor: &Tensor<2, Int>| tensor.clone().reshape([b * m]).select(0, indices.clone()).reshape([1, c]);
        compact.slot_first = gather(&slots.slot_first);
        compact.slot_last = gather(&slots.slot_last);
        compact.subject = slots.subject.clone().select(0, indices.clone());
        compact.object = slots.object.clone().select(0, indices.clone());
        compact.subject_pointer = gather(&slots.subject_pointer);
        compact.object_pointer = gather(&slots.object_pointer);
        compact.slot_valid = Tensor::ones([1, c], &device);
        let select_bank = |bank: &SourceBank| SourceBank {
            key: bank.key.clone().slice([row..row + 1]),
            value: bank.value.clone().slice([row..row + 1]),
        };
        let cache = DocumentCache {
            early_bank: select_bank(&cache.early_bank), final_bank: select_bank(&cache.final_bank),
            evidence_values: cache.evidence_values.clone().slice([row..row + 1]),
            evidence_start_keys: cache.evidence_start_keys.clone().slice([row..row + 1]),
            evidence_end_keys: cache.evidence_end_keys.clone().slice([row..row + 1]),
        };
        let pairs = PairFeatures { entities: pairs.entities.clone(), pairs: gather3(&pairs.pairs, indices) };
        let pointer_bank = pointers.map(|(_, bank)| PointerBank {
            spans: bank.spans.clone().slice([row..row + 1]),
            outside: bank.outside.clone().reshape([b * m, bank.none + 1]).select(0, indices.clone()).unsqueeze_dim(0),
            prior: gather3(&bank.prior, indices),
            span_indices: vec![bank.span_indices[row].clone()], none: bank.none,
        });
        let query = match (pointers, &pointer_bank) {
            (Some((pointers, _)), Some(bank)) => self.queries_pointer(&pairs, &cache, &compact, state, pointers, bank),
            _ => self.queries(&pairs, &cache, &compact, state),
        };
        let ranges: Vec<_> = (0..c).step_by(chunk).map(|start| start..(start + chunk).min(c)).collect();
        let early = Tensor::cat(ranges.iter().map(|range| self.sparse_global_attention_1.forward(
            query.clone().slice([0..1, range.clone()]), &cache.early_bank, compact.outside_document(range.clone())
        )).collect(), 1);
        let mut offsets = vec![0i32];
        let mut edges = Vec::new();
        for &original in active {
            edges.extend(plan.neighbors(original).iter().map(|&i| i as i32));
            offsets.push(edges.len() as i32);
        }
        let edge_count = edges.len();
        let graph = self.graph.forward_active(early, indices.clone(), int(offsets, [c + 1], &device),
            int(edges, [edge_count], &device), keys, values);
        let h = pairs.pairs.dims()[2];
        let mut relation = Vec::new();
        let mut start = Vec::new();
        let mut end = Vec::new();
        let mut subject = Vec::new();
        let mut object = Vec::new();
        for range in ranges {
            let outside = compact.outside_document(range.clone());
            let normed = self.head_norm.forward(self.sparse_global_attention_2.forward(
                graph.clone().slice([0..1, range.clone()]), &cache.final_bank, outside.clone()));
            if let Some(bank) = &pointer_bank {
                let logits = self.pointer_head.logits(normed.clone(), bank, range);
                subject.push(logits.subject);
                object.push(logits.object);
            }
            relation.push(project(&self.relation_head, normed.clone(), false));
            let boundary = |projection: &burn::nn::Linear, keys: &Tensor<3>| {
                project(projection, normed.clone(), false).matmul(keys.clone().swap_dims(1, 2))
                    .mul_scalar(1.0 / (h as f64).sqrt()).mask_fill(outside.clone(), f32::NEG_INFINITY)
            };
            start.push(boundary(&self.evidence_start_query, &cache.evidence_start_keys));
            end.push(boundary(&self.evidence_end_query, &cache.evidence_end_keys));
        }
        debug_assert_eq!(cache.evidence_values.dims()[1], t);
        let annotations = StepOutput { relation: Tensor::cat(relation, 1), evidence_start: Tensor::cat(start, 1), evidence_end: Tensor::cat(end, 1) };
        let pointers = pointer_bank.map(|_| PointerLogits { subject: Tensor::cat(subject, 1), object: Tensor::cat(object, 1) });
        (annotations, pointers)
    }
}

fn gather_pointers(state: &PointerState, indices: &Tensor<1, Int>) -> PointerState {
    PointerState {
        subject: gather3(&state.subject, indices), object: gather3(&state.object, indices),
        visibility: gather3(&state.visibility, indices), observed: gather3(&state.observed, indices),
    }
}

fn assign_pointers(state: &PointerState, indices: &Tensor<1, Int>, values: PointerState) -> PointerState {
    PointerState {
        subject: assign3(&state.subject, indices, values.subject),
        object: assign3(&state.object, indices, values.object),
        visibility: assign3(&state.visibility, indices, values.visibility), observed: state.observed.clone(),
    }
}

fn pointer_convergence(
    old: &SoftState, next: &SoftState, previous: &PointerState, pointers: &PointerState,
) -> (Vec<f32>, Vec<f32>) {
    let (mut changes, mut margins) = convergence_tensors(old, next);
    let [b, m, _] = previous.subject.dims();
    for (field, old, next) in [(0, &previous.subject, &pointers.subject), (1, &previous.object, &pointers.object)] {
        let observed = previous.observed.clone().slice([0..b, 0..m, field..field + 1]).greater_elem(0.5);
        let change = (old.clone() - next.clone()).abs().max_dim(2).mask_fill(observed.clone(), 0.0);
        let confidence = margin(next).mask_fill(observed, 1.0);
        changes = changes.max_pair(change);
        margins = margins.min_pair(confidence);
    }
    (changes.to_data().try_to_vec_as::<f32>().expect("FP32 changes"), margins.to_data().try_to_vec_as::<f32>().expect("FP32 margins"))
}

impl AnnotationDenoiser {
    /// Pointer-mode counterpart of `run_with_policy`; all masked fields must settle before a slot stops.
    pub fn run_pointer_with_policy(
        &self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        bank: &PointerBank, schedule: &DenoiseSchedule, relation_prior: Option<&[f32]>,
        policy: &RefinementPolicy,
    ) -> ScheduledPointerOutput {
        self.run_pointer_with_policy_hooks(plan, pairs, cache, slots, bank, None, schedule, relation_prior, policy,
            |_, output, _| output, |_| {})
    }

    /// Same hooks as `run_with_policy_hooks`. Optional initial pointers support independently observed
    /// subject/object fields; `None` initializes every pointer from the legal masked prior.
    pub fn run_pointer_with_policy_hooks(
        &self, plan: &SlotPlan, pairs: &PairFeatures, cache: &DocumentCache, slots: &SlotTensors,
        bank: &PointerBank, initial_pointers: Option<&PointerState>, schedule: &DenoiseSchedule,
        relation_prior: Option<&[f32]>, policy: &RefinementPolicy,
        mut transform: impl FnMut(&SoftState, StepOutput, &[usize]) -> StepOutput,
        mut observe: impl FnMut(usize),
    ) -> ScheduledPointerOutput {
        self.check_schedule(schedule);
        let device = pairs.pairs.device();
        let (b, m, t, e) = (slots.batch, slots.slots_per_row, slots.tokens, bank.none + 1);
        let mut annotations = SoftState::initial(plan, slots, self.labels(), relation_prior, &device);
        let mut pointers = initial_pointers.cloned().unwrap_or_else(|| PointerState::masked(bank));
        let mut valid = vec![false; b * m];
        for (row, entries) in plan.rows().iter().enumerate() {
            valid[row * m..row * m + entries.len()].fill(true);
        }
        if matches!(policy, RefinementPolicy::Fixed) {
            let steps = if m == 0 { 0 } else { schedule.steps };
            let indices: Vec<_> = (0..b * m).collect();
            let mut last = None;
            for step in 0..steps {
                let output = self.step_pointer(pairs, cache, slots, &annotations, &pointers, bank, schedule.slot_chunk);
                let compact = StepOutput {
                    relation: output.annotations.relation.reshape([1, b * m, self.labels()]),
                    evidence_start: output.annotations.evidence_start.reshape([1, b * m, t]),
                    evidence_end: output.annotations.evidence_end.reshape([1, b * m, t]),
                };
                let transformed = transform(&annotations, compact, &indices);
                let output = PointerStepOutput {
                    annotations: StepOutput {
                        relation: transformed.relation.reshape([b, m, self.labels()]),
                        evidence_start: transformed.evidence_start.reshape([b, m, t]),
                        evidence_end: transformed.evidence_end.reshape([b, m, t]),
                    },
                    pointers: output.pointers,
                };
                annotations = fixed(&annotations, &output.annotations, schedule);
                pointers = pointers.update(&output.pointers, schedule);
                last = Some(output);
                observe(step + 1);
            }
            let slot_steps = valid.iter().map(|&real| if real { steps } else { 0 }).collect();
            return ScheduledPointerOutput {
                output: PointerDenoiseOutput { annotations, pointers, last, steps }, slot_steps,
                average_steps: if valid.iter().any(|&v| v) { steps as f64 } else { 0.0 },
            };
        }
        let RefinementPolicy::Adaptive(config) = policy else { unreachable!() };
        config.validate();
        assert!(!device.is_autodiff(), "adaptive stopping is inference-only");
        let mut last = PointerStepOutput {
            annotations: StepOutput {
                relation: Tensor::zeros([b, m, self.labels()], &device),
                evidence_start: Tensor::zeros([b, m, t], &device),
                evidence_end: Tensor::zeros([b, m, t], &device),
            },
            pointers: PointerLogits { subject: Tensor::zeros([b, m, e], &device), object: Tensor::zeros([b, m, e], &device) },
        };
        let mut tracker = StopTracker::new(valid, schedule.steps);
        let (mut keys, mut values) = self.graph.active_cache(b * m, &device);
        let mut iterations = 0;
        while tracker.active.iter().any(|&active| active) && iterations < schedule.steps {
            for row in 0..b {
                let active: Vec<usize> = (row * m..(row + 1) * m).filter(|&i| tracker.active[i]).collect();
                if active.is_empty() { continue; }
                let indices = int(active.iter().map(|&i| i as i32).collect(), [active.len()], &device);
                let compact = gather_state(&annotations, &indices);
                let pointer_state = gather_pointers(&pointers, &indices);
                let (output, pointer_output) = self.active_row_step(plan, pairs, cache, slots, &compact, row,
                    &active, &indices, &mut keys, &mut values, schedule.slot_chunk, Some((&pointer_state, bank)));
                let output = transform(&annotations, output, &active);
                let pointer_output = pointer_output.expect("pointer heads requested");
                let next = update(&compact, &output, schedule, policy);
                let next_pointers = pointer_state.update_with_policy(&pointer_output, schedule, policy);
                let (changes, margins) = pointer_convergence(&compact, &next, &pointer_state, &next_pointers);
                tracker.observe(&active, &changes, &margins, config);
                annotations = assign_state(&annotations, &indices, next);
                pointers = assign_pointers(&pointers, &indices, next_pointers);
                last.annotations.relation = assign3(&last.annotations.relation, &indices, output.relation);
                last.annotations.evidence_start = assign3(&last.annotations.evidence_start, &indices, output.evidence_start);
                last.annotations.evidence_end = assign3(&last.annotations.evidence_end, &indices, output.evidence_end);
                last.pointers.subject = assign3(&last.pointers.subject, &indices, pointer_output.subject);
                last.pointers.object = assign3(&last.pointers.object, &indices, pointer_output.object);
            }
            iterations += 1;
            observe(iterations);
        }
        ScheduledPointerOutput {
            output: PointerDenoiseOutput { annotations, pointers, last: (iterations > 0).then_some(last), steps: iterations },
            average_steps: tracker.average_steps(), slot_steps: tracker.steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnnotationDenoiserConfig, Candidates, DocumentEntities, Entity, GraphMixerConfig, PairEncoderConfig, TokenSpan};
    use crate::plan::float;
    use dre_core::{BatchLayout, DocumentLayout, gpu_device};

    fn host<const D: usize>(x: &Tensor<D>) -> Vec<f32> { x.to_data().try_to_vec_as::<f32>().unwrap() }
    fn close(actual: &[f32], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&x, &y) in actual.iter().zip(expected) {
            assert!((f64::from(x) - y).abs() <= 1e-5 + 1e-4 * y.abs(), "{x} != {y}");
        }
    }
    fn plan() -> SlotPlan {
        let documents = vec![vec![DocumentEntities { entities: vec![
            Entity::provided(vec![TokenSpan::new(0, 1)]),
            Entity::provided(vec![TokenSpan::new(1, 2)]),
            Entity::provided(vec![TokenSpan::new(2, 3)]),
        ] }]];
        SlotPlan::new(&DocumentLayout::packed(vec![vec![3]], 3), &documents, &Candidates::AllOrderedPairs).unwrap()
    }

    #[test]
    fn stopping_mixed_times_and_hard_maximum() {
        let config = AdaptiveConfig { minimum_steps: 1, stable_steps: 2, ..AdaptiveConfig::default() };
        let mut tracker = StopTracker::new(vec![true, true, false], 4);
        tracker.observe(&[0, 1], &[0.0, 0.2], &[0.0, 0.0], &config);
        tracker.observe(&[0, 1], &[0.0, 0.2], &[0.0, 0.0], &config);
        assert_eq!(tracker.active, [false, true, false]);
        tracker.observe(&[1], &[0.2], &[0.0], &config);
        tracker.observe(&[1], &[0.2], &[0.0], &config);
        assert_eq!(tracker.steps, [2, 4, 0]);
        assert!(!tracker.active.iter().any(|&x| x));
        assert_eq!(tracker.average_steps(), 3.0);
    }

    #[test]
    fn adaptive_update_f64_simplex_observed_and_remask() {
        let device = gpu_device();
        let plan = plan();
        let slots = plan.tensors(&device);
        let mut state = SoftState::initial(&plan, &slots, 2, Some(&[0.7, 0.3]), &device);
        let schedule = DenoiseSchedule { steps: 4, eta: 0.5, temperature: 1.0, slot_chunk: 2 };
        let logits = float([0.9f32.ln(), 0.1f32.ln()].repeat(6), [1, 6, 2], &device);
        let evidence = float(vec![0.0; 18], [1, 6, 3], &device);
        let output = StepOutput { relation: logits, evidence_start: evidence.clone(), evidence_end: evidence };
        let config = AdaptiveConfig::default();
        let next = update(&state, &output, &schedule, &RefinementPolicy::Adaptive(config));
        let eta = config.eta_min + (config.eta_max - config.eta_min) * 0.4;
        let reference = [(1.0 - eta) * 0.7 + eta * 0.9, (1.0 - eta) * 0.3 + eta * 0.1].repeat(6);
        close(&host(&next.relation), &reference);
        for distribution in [&next.relation, &next.evidence_start, &next.evidence_end] {
            for row in host(distribution).chunks(distribution.dims()[2]) {
                assert!(row.iter().all(|&p| p >= 0.0));
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            }
        }
        assert_eq!(state.subject.to_data(), next.subject.to_data());
        assert_eq!(state.object.to_data(), next.object.to_data());
        for rho in host(&next.visibility).chunks(FIELDS) { assert_eq!((rho[0], rho[2]), (1.0, 1.0)); }
        state.relation = float([0.99, 0.01].repeat(6), [1, 6, 2], &device);
        state.visibility = Tensor::ones([1, 6, FIELDS], &device);
        let uncertain = StepOutput { relation: Tensor::zeros([1, 6, 2], &device), ..output };
        let remasked = update(&state, &uncertain, &schedule, &RefinementPolicy::Adaptive(config));
        for rho in host(&remasked.visibility).chunks(FIELDS) { assert_eq!(rho[RELATION], 0.0); }
    }

    #[test]
    fn stopped_slots_unchanged_and_batch_equivalent() {
        let device = gpu_device();
        let plan = plan();
        let slots = plan.tensors(&device);
        let mut state = SoftState::initial(&plan, &slots, 2, None, &device);
        let schedule = DenoiseSchedule { steps: 4, eta: 0.5, temperature: 1.0, slot_chunk: 2 };
        let policy = RefinementPolicy::Adaptive(AdaptiveConfig::default());
        let original = state.clone();
        // Slot 0 has stopped, the others keep running. Every active slot matches its separate update.
        let indices = int(vec![1, 2, 3, 4, 5], [5], &device);
        for _ in 0..3 {
            let compact = gather_state(&state, &indices);
            let output = StepOutput {
                relation: float([2.0, -1.0].repeat(5), [1, 5, 2], &device),
                evidence_start: Tensor::zeros([1, 5, 3], &device),
                evidence_end: Tensor::zeros([1, 5, 3], &device),
            };
            let next = update(&compact, &output, &schedule, &policy);
            for i in 0..5 {
                let index = int(vec![i], [1], &device);
                let single = gather_state(&compact, &index);
                let single_output = StepOutput {
                    relation: gather3(&output.relation, &index),
                    evidence_start: gather3(&output.evidence_start, &index),
                    evidence_end: gather3(&output.evidence_end, &index),
                };
                let expected = update(&single, &single_output, &schedule, &policy);
                close(&host(&gather3(&next.relation, &index)), &host(&expected.relation).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
            }
            state = assign_state(&state, &indices, next);
        }
        let stopped = int(vec![0], [1], &device);
        assert_eq!(gather_state(&state, &stopped).relation.to_data(), gather_state(&original, &stopped).relation.to_data());
        assert_eq!(gather_state(&state, &stopped).evidence_start.to_data(), gather_state(&original, &stopped).evidence_start.to_data());
        assert_eq!(gather_state(&state, &stopped).evidence_end.to_data(), gather_state(&original, &stopped).evidence_end.to_data());
        assert_eq!(state.subject.to_data(), original.subject.to_data());
        assert_eq!(state.object.to_data(), original.object.to_data());
        assert_eq!(gather_state(&state, &stopped).visibility.to_data(), gather_state(&original, &stopped).visibility.to_data());
        assert_eq!(gather_state(&state, &stopped).step.to_data(), gather_state(&original, &stopped).step.to_data());
    }

    #[test]
    fn active_graph_retains_frozen_neighbors_and_matches_f64() {
        let device = gpu_device();
        let plan = plan();
        let slots = plan.tensors(&device);
        let graph = GraphMixerConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(5).init(&device);
        let x = float((0..24).map(|i| (i as f32 * 0.7).sin()).collect(), [1, 6, 4], &device);
        let full = graph.forward(x.clone(), &slots);
        let (mut keys, mut values) = graph.active_cache(6, &device);
        let all = int((0..6).collect(), [6], &device);
        let active = graph.forward_active(x.clone(), all, slots.graph_offsets.clone(), slots.graph_edges.clone(), &mut keys, &mut values);
        close(&host(&active), &host(&full).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        let selected = [1usize, 4];
        let indices = int(selected.iter().map(|&i| i as i32).collect(), [2], &device);
        let mut offsets = vec![0];
        let mut edges = Vec::new();
        for &i in &selected { edges.extend(plan.neighbors(i).iter().map(|&n| n as i32)); offsets.push(edges.len() as i32); }
        let count = edges.len();
        let compact = gather3(&x, &indices);
        let subset = graph.forward_active(compact.clone(), indices.clone(), int(offsets.clone(), [3], &device),
            int(edges.clone(), [count], &device), &mut keys, &mut values);
        close(&host(&subset), &host(&gather3(&full, &indices)).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        // Independent f64 softmax over all original neighbors, including the frozen slots.
        let normed = graph.norm.forward(compact.clone()).reshape([2, 4]);
        let q = host(&graph.query.forward(normed).reshape([2, 1, 4]));
        let k = host(&keys); let v = host(&values);
        let mut message = vec![0.0f64; 8];
        for i in 0..2 {
            let neighbors = &edges[offsets[i] as usize..offsets[i + 1] as usize];
            let scores: Vec<f64> = neighbors.iter().map(|&j| (0..4).map(|d| f64::from(q[i * 4 + d]) * f64::from(k[j as usize * 4 + d])).sum::<f64>() / 2.0).collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for (&j, &weight) in neighbors.iter().zip(&weights) {
                for d in 0..4 { message[i * 4 + d] += weight / sum * f64::from(v[j as usize * 4 + d]); }
            }
        }
        let message = float(message.iter().map(|&x| x as f32).collect(), [1, 2, 4], &device);
        let residual = compact + graph.output.forward(message);
        let reference = residual.clone() + graph.update_out.forward(burn::tensor::activation::silu(graph.update_in.forward(graph.update_norm.forward(residual))));
        close(&host(&subset), &host(&reference).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    }

    #[test]
    fn gathered_episode_matches_full_with_stopping_disabled() {
        let device = gpu_device();
        let entities = |n| DocumentEntities { entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect() };
        let document_layout = DocumentLayout::packed(vec![vec![3, 3], vec![2]], 6);
        let plan = SlotPlan::new(&document_layout, &[vec![entities(3), entities(2)], vec![entities(2)]], &Candidates::AllOrderedPairs).unwrap();
        let slots = plan.tensors(&device);
        let layout = BatchLayout::new(document_layout, &device);
        let h = float((0..48).map(|i| (i as f32).sin()).collect(), [2, 6, 4], &device);
        let pairs = PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device).forward(h.clone(), &slots);
        let denoiser = AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(5).with_labels(2).init(&device);
        let cache = denoiser.prepare(h.clone(), h, &layout);
        let schedule = DenoiseSchedule { steps: 4, eta: 0.5, temperature: 1.0, slot_chunk: 2 };
        let fixed = denoiser.run(&plan, &pairs, &cache, &slots, &schedule, None);
        let scheduled_fixed = denoiser.run_with_policy(&plan, &pairs, &cache, &slots, &schedule, None, &RefinementPolicy::Fixed);
        assert_eq!(fixed.state.relation.to_data(), scheduled_fixed.output.state.relation.to_data());
        assert_eq!(fixed.state.visibility.to_data(), scheduled_fixed.output.state.visibility.to_data());
        let policy = RefinementPolicy::Adaptive(AdaptiveConfig { minimum_steps: 8, ..AdaptiveConfig::default() });
        let actual = denoiser.run_with_policy(&plan, &pairs, &cache, &slots, &schedule, None, &policy);
        let mut reference = SoftState::initial(&plan, &slots, 2, None, &device);
        for _ in 0..4 {
            let output = denoiser.step(&pairs, &cache, &slots, &reference, 2);
            reference = update(&reference, &output, &schedule, &policy);
        }
        let real = int((0..10).collect(), [10], &device);
        close(&host(&gather3(&actual.output.state.relation, &real)), &host(&gather3(&reference.relation, &real)).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        close(&host(&gather3(&actual.output.state.evidence_start, &real)), &host(&gather3(&reference.evidence_start, &real)).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        assert_eq!(actual.slot_steps, [vec![4; 10], vec![0; 6]].concat());
        assert_eq!(actual.average_steps, 4.0);
        let settled = RefinementPolicy::Adaptive(AdaptiveConfig {
            minimum_steps: 2, stable_steps: 1, change_epsilon: 1.0, ..AdaptiveConfig::default()
        });
        let mut observed = Vec::new();
        let stopped = denoiser.run_with_policy_hooks(&plan, &pairs, &cache, &slots, &schedule, None, &settled,
            |full, output, active| {
                assert_eq!(full.relation.dims(), [2, 8, 2]);
                assert_eq!(output.relation.dims(), [1, active.len(), 2]);
                output
            }, |step| observed.push(step));
        assert_eq!(observed, [1, 2]);
        assert_eq!(stopped.output.steps, 2);
        assert_eq!(stopped.slot_steps, [vec![2; 10], vec![0; 6]].concat());
        assert_eq!(stopped.average_steps, 2.0);
    }

    #[test]
    fn pointer_gathered_episode_observed_freeze_simplex_and_maximum() {
        let device = gpu_device();
        let plan = plan();
        let slots = plan.tensors(&device);
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![3]], 3), &device);
        let h = float((0..12).map(|i| (i as f32 * 0.8).sin()).collect(), [1, 3, 4], &device);
        let pairs = PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device).forward(h.clone(), &slots);
        let denoiser = AnnotationDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(5).with_labels(2).init(&device);
        let cache = denoiser.prepare(h.clone(), h, &layout);
        let bank = PointerBank::from_plan(&plan, &pairs, denoiser.pointer_head.none.val());
        let initial = PointerState::initial(&bank, &[Some(0), None, None, None, None, None],
            &[Some(1), None, None, None, None, None]);
        let schedule = DenoiseSchedule { steps: 4, eta: 0.5, temperature: 1.0, slot_chunk: 2 };
        let policy = RefinementPolicy::Adaptive(AdaptiveConfig { minimum_steps: 8, ..AdaptiveConfig::default() });
        let actual = denoiser.run_pointer_with_policy_hooks(&plan, &pairs, &cache, &slots, &bank, Some(&initial),
            &schedule, None, &policy, |_, output, _| output, |_| {});
        let mut state = SoftState::initial(&plan, &slots, 2, None, &device);
        let mut pointers = initial.clone();
        for _ in 0..4 {
            let output = denoiser.step_pointer(&pairs, &cache, &slots, &state, &pointers, &bank, 2);
            state = update(&state, &output.annotations, &schedule, &policy);
            pointers = pointers.update_with_policy(&output.pointers, &schedule, &policy);
        }
        close(&host(&actual.output.annotations.relation), &host(&state.relation).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        close(&host(&actual.output.pointers.subject), &host(&pointers.subject).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        close(&host(&actual.output.pointers.object), &host(&pointers.object).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        assert_eq!(actual.slot_steps, vec![4; 6]);
        assert_eq!(actual.output.steps, 4);
        for distribution in [&actual.output.pointers.subject, &actual.output.pointers.object] {
            for values in host(distribution).chunks(bank.none + 1) {
                assert!(values.iter().all(|&p| p >= 0.0));
                assert!((values.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            }
        }
        let first = int(vec![0], [1], &device);
        let observed = gather_pointers(&initial, &first);
        let final_observed = gather_pointers(&actual.output.pointers, &first);
        assert_eq!(observed.subject.to_data(), final_observed.subject.to_data());
        assert_eq!(observed.object.to_data(), final_observed.object.to_data());
        assert_eq!(observed.visibility.to_data(), final_observed.visibility.to_data());
        let settled = RefinementPolicy::Adaptive(AdaptiveConfig {
            change_epsilon: 1.0, stable_steps: 1, minimum_steps: 2, ..AdaptiveConfig::default()
        });
        let stopped = denoiser.run_pointer_with_policy(&plan, &pairs, &cache, &slots, &bank, &schedule, None, &settled);
        assert_eq!(stopped.slot_steps, vec![2; 6]);
        assert_eq!(stopped.output.steps, 2);
    }

    #[test]
    fn pointer_changes_prevent_early_exit_and_stopped_pointers_are_unchanged() {
        let device = gpu_device();
        let plan = plan();
        let slots = plan.tensors(&device);
        let state = SoftState::initial(&plan, &slots, 2, None, &device);
        let prior = float([0.25; 4].repeat(6), [1, 6, 4], &device);
        let previous = PointerState {
            subject: prior.clone(), object: prior, visibility: Tensor::zeros([1, 6, 2], &device),
            observed: Tensor::zeros([1, 6, 2], &device),
        };
        let active = int(vec![1, 2, 3, 4, 5], [5], &device);
        let mut changed = gather_pointers(&previous, &active);
        changed.subject = float([0.7, 0.1, 0.1, 0.1].repeat(5), [1, 5, 4], &device);
        let next = assign_pointers(&previous, &active, changed);
        let (changes, margins) = pointer_convergence(&state, &state, &previous, &next);
        assert_eq!(changes[0], 0.0);
        assert!(changes[1..].iter().all(|&change| change > 0.4));
        let config = AdaptiveConfig { minimum_steps: 1, stable_steps: 2, ..AdaptiveConfig::default() };
        let mut tracker = StopTracker::new(vec![true; 6], 4);
        tracker.observe(&[0, 1, 2, 3, 4, 5], &changes, &margins, &config);
        tracker.observe(&[0, 1, 2, 3, 4, 5], &changes, &margins, &config);
        assert!(!tracker.active[0]);
        assert!(tracker.active[1..].iter().all(|&active| active));
        let stopped = int(vec![0], [1], &device);
        assert_eq!(gather_pointers(&previous, &stopped).subject.to_data(), gather_pointers(&next, &stopped).subject.to_data());
        assert_eq!(gather_pointers(&previous, &stopped).visibility.to_data(), gather_pointers(&next, &stopped).visibility.to_data());
        // Separate-slot and gathered pointer transitions are equivalent for the still-active set.
        let schedule = DenoiseSchedule { steps: 4, eta: 0.5, temperature: 1.0, slot_chunk: 2 };
        let policy = RefinementPolicy::Adaptive(config);
        let logits = PointerLogits {
            subject: float([2.0, 0.0, -1.0, -2.0].repeat(5), [1, 5, 4], &device),
            object: float([0.0, 2.0, -1.0, -2.0].repeat(5), [1, 5, 4], &device),
        };
        let compact = gather_pointers(&next, &active);
        let batch = compact.update_with_policy(&logits, &schedule, &policy);
        for slot in 0..5 {
            let index = int(vec![slot], [1], &device);
            let single = gather_pointers(&compact, &index).update_with_policy(&PointerLogits {
                subject: gather3(&logits.subject, &index), object: gather3(&logits.object, &index),
            }, &schedule, &policy);
            close(&host(&gather3(&batch.subject, &index)), &host(&single.subject).iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
        }
    }
}
