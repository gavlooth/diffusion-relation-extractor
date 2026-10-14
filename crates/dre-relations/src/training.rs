//! Training objective of the relation modules (spec §8.1): gold targets per slot, the `NO_RELATION`-weighted
//! cross-entropy, evidence boundary loss, annotation-field corruption and self-conditioning.
//!
//! Corruption touches only the annotation state (`Z`, `rho`, step index) of masked fields. Its inputs are the slot
//! plan and the gold targets; it never sees token ids or document features, so it cannot alter the source.

use std::collections::{HashMap, VecDeque};

use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::DType;
use rand::Rng;
use rand::rngs::StdRng;

use crate::denoiser::{AnnotationDenoiser, DocumentCache};
use crate::entities::PairFeatures;
use crate::plan::{PlanError, SlotPlan, SlotTensors, TokenSpan, float, int};
use crate::state::{DenoiseSchedule, FIELDS, HostPriors, MASKED_FIELDS, SoftState};

/// One gold annotation: a directed entity pair of a document, its label and optional evidence span
/// (document-relative tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct GoldRelation {
    pub row: usize,
    pub document: usize,
    pub subject: usize,
    pub object: usize,
    pub label: usize,
    pub evidence: Option<TokenSpan>,
}

/// Per-slot targets on the host. Real slots without a gold relation are `NO_RELATION` hard negatives; none is
/// dropped, they are down-weighted by `no_relation_weight`.
#[derive(Debug, Clone)]
pub struct RelationTargets {
    batch: usize,
    slots_per_row: usize,
    labels: Vec<i32>,
    label_sets: Vec<Vec<usize>>,
    label_count: usize,
    weights: Vec<f32>,
    /// Row positions of the gold evidence boundaries (inclusive), or `None`.
    evidence: Vec<Option<(usize, usize)>>,
    evidence_sets: Vec<Vec<(usize, usize)>>,
    /// First position of each slot's document (index used where a slot has no evidence target).
    document_first: Vec<i32>,
    gold_relations: usize,
    gold_in_candidates: usize,
}

/// Device copy of [`RelationTargets`].
#[derive(Debug, Clone)]
pub struct TargetTensors {
    /// `[B, M]` gold label index.
    pub labels: Tensor<2, Int>,
    /// `[B, M, R]` uniform distribution over all annotated labels of a slot.
    pub relation_distribution: Tensor<3>,
    /// `[B, M]` loss weight `ω` (0 at padded slots).
    pub weights: Tensor<2>,
    /// `[B, M]` gold evidence boundaries as row positions (the document's first position when absent).
    pub evidence_start: Tensor<2, Int>,
    pub evidence_end: Tensor<2, Int>,
    /// `[B, M]` 1 where the slot has a gold evidence span.
    pub evidence_weights: Tensor<2>,
}

impl RelationTargets {
    /// Maps gold relations onto the plan's slots. Relations whose pair is not a candidate count against
    /// candidate recall instead of being silently dropped from the report.
    pub fn new(
        plan: &SlotPlan,
        gold: &[GoldRelation],
        labels: usize,
        no_relation_label: usize,
        no_relation_weight: f32,
    ) -> Result<Self, PlanError> {
        assert!(no_relation_label < labels, "NO_RELATION label outside the label set");
        assert!(no_relation_weight > 0.0, "NO_RELATION weight must be positive so hard negatives stay in the loss");
        let m = plan.slots_per_row();
        let n = plan.batch() * m;
        let mut slot_of = HashMap::new();
        let mut document_first = vec![0i32; n];
        let mut target_labels = vec![no_relation_label as i32; n];
        let mut label_sets = vec![Vec::new(); n];
        let mut evidence_sets = vec![Vec::new(); n];
        let mut weights = vec![0.0f32; n];
        for (row, slots) in plan.rows().iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                slot_of.insert((row, slot.document, slot.subject, slot.object), row * m + k);
                document_first[row * m + k] = plan.document_range(row, slot.document).0 as i32;
                weights[row * m + k] = no_relation_weight;
            }
        }
        let mut evidence = vec![None; n];
        let mut seen = std::collections::HashSet::new();
        let mut gold_in_candidates = 0;
        for relation in gold {
            if relation.row >= plan.batch() || relation.document >= plan_documents(plan, relation.row) {
                return Err(PlanError::GoldRelationOutsideBatch { row: relation.row, document: relation.document });
            }
            if relation.label >= labels {
                return Err(PlanError::GoldLabelOutOfRange { label: relation.label, labels });
            }
            let pair = (relation.subject, relation.object);
            if !seen.insert((relation.row, relation.document, pair, relation.label, relation.evidence)) {
                return Err(PlanError::GoldPairRepeated { row: relation.row, document: relation.document, pair });
            }
            let (first, last) = plan.document_range(relation.row, relation.document);
            let span = match relation.evidence {
                Some(span) if span.is_empty() || first + span.end > last + 1 => {
                    return Err(PlanError::GoldEvidenceOutsideDocument {
                        row: relation.row,
                        document: relation.document,
                        span,
                    });
                }
                Some(span) => Some((first + span.start, first + span.end - 1)),
                None => None,
            };
            let Some(&flat) = slot_of.get(&(relation.row, relation.document, relation.subject, relation.object)) else {
                continue;
            };
            gold_in_candidates += 1;
            if label_sets[flat].is_empty() {
                target_labels[flat] = relation.label as i32;
            }
            if !label_sets[flat].contains(&relation.label) {
                label_sets[flat].push(relation.label);
            }
            if relation.label != no_relation_label {
                weights[flat] = 1.0;
            }
            if let Some(span) = span {
                if !evidence_sets[flat].contains(&span) {
                    evidence_sets[flat].push(span);
                }
                evidence[flat].get_or_insert(span);
            }
        }
        for set in &mut label_sets {
            if set.is_empty() {
                set.push(no_relation_label);
            }
        }
        Ok(Self {
            batch: plan.batch(),
            slots_per_row: m,
            labels: target_labels,
            label_sets,
            label_count: labels,
            weights,
            evidence,
            evidence_sets,
            document_first,
            gold_relations: gold.len(),
            gold_in_candidates,
        })
    }

    /// Fraction of gold relations whose pair is a candidate slot (1 when there is no gold relation).
    pub fn candidate_recall(&self) -> f64 {
        if self.gold_relations == 0 { 1.0 } else { self.gold_in_candidates as f64 / self.gold_relations as f64 }
    }

    /// First gold label of flat slot `row · M + m`; use [`Self::labels`] for set-aware evaluation.
    pub fn label(&self, flat_slot: usize) -> usize {
        self.labels[flat_slot] as usize
    }

    /// All distinct annotated labels of a slot (singleton `NO_RELATION` for an absent relation).
    pub fn labels(&self, flat_slot: usize) -> &[usize] {
        &self.label_sets[flat_slot]
    }

    /// All annotated evidence boundaries, as inclusive row positions.
    pub fn evidence_spans(&self, flat_slot: usize) -> &[(usize, usize)] {
        &self.evidence_sets[flat_slot]
    }

    /// Gold evidence boundaries (row positions, inclusive) of flat slot `row · M + m`.
    pub fn evidence(&self, flat_slot: usize) -> Option<(usize, usize)> {
        self.evidence[flat_slot]
    }

    pub fn tensors(&self, device: &Device) -> TargetTensors {
        let start = self.evidence.iter().zip(&self.document_first).map(|(span, &first)| span.map_or(first, |s| s.0 as i32));
        let end = self.evidence.iter().zip(&self.document_first).map(|(span, &first)| span.map_or(first, |s| s.1 as i32));
        self.tensors_with_boundaries(device, start.collect(), end.collect())
    }

    fn tensors_with_boundaries(&self, device: &Device, start: Vec<i32>, end: Vec<i32>) -> TargetTensors {
        let shape = [self.batch, self.slots_per_row];
        let mut distribution = vec![0.0; self.batch * self.slots_per_row * self.label_count];
        for (flat, labels) in self.label_sets.iter().enumerate() {
            for &label in labels {
                distribution[flat * self.label_count + label] = 1.0 / labels.len() as f32;
            }
        }
        TargetTensors {
            labels: int(self.labels.clone(), shape, device),
            relation_distribution: float(distribution, [self.batch, self.slots_per_row, self.label_count], device),
            weights: float(self.weights.clone(), shape, device),
            evidence_start: int(start, shape, device),
            evidence_end: int(end, shape, device),
            evidence_weights: float(self.evidence.iter().map(|span| f32::from(u8::from(span.is_some()))).collect(), shape, device),
        }
    }

    /// Uniformly chooses among annotated evidence spans without changing the label-set objective.
    pub fn sampled_tensors(&self, device: &Device, rng: &mut StdRng) -> TargetTensors {
        let mut start = self.document_first.clone();
        let mut end = self.document_first.clone();
        for (flat, spans) in self.evidence_sets.iter().enumerate() {
            if !spans.is_empty() {
                let span = spans[if spans.len() == 1 { 0 } else { rng.random_range(0..spans.len()) }];
                start[flat] = span.0 as i32;
                end[flat] = span.1 as i32;
            }
        }
        self.tensors_with_boundaries(device, start, end)
    }
}

fn plan_documents(plan: &SlotPlan, row: usize) -> usize {
    (0..).take_while(|&document| plan.try_document_range(row, document).is_some()).count()
}

/// Weighted mean cross-entropy against a uniform distribution over each slot's annotated label set.
pub fn relation_loss(logits: Tensor<3>, targets: &TargetTensors, temperature: f64) -> Tensor<1> {
    let [b, m, _] = logits.dims();
    let picked = (log_softmax(logits.cast(DType::F32).div_scalar(temperature), 2) * targets.relation_distribution.clone()).sum_dim(2);
    let weighted = picked.reshape([b, m]) * targets.weights.clone();
    weighted.sum().neg() / targets.weights.clone().sum().clamp_min(f32::MIN_POSITIVE)
}

/// Mean over slots with gold evidence of `−log P(start*) − log P(end*)` (§8.1 `L_span`); 0 when no slot has
/// evidence. `start, end: [B, M, T]`.
pub fn evidence_loss(start: Tensor<3>, end: Tensor<3>, targets: &TargetTensors) -> Tensor<1> {
    let [b, m, _] = start.dims();
    let pick = |logits: Tensor<3>, index: &Tensor<2, Int>| {
        log_softmax(logits.cast(DType::F32), 2).gather(2, index.clone().unsqueeze_dim::<3>(2)).reshape([b, m])
    };
    let total = pick(start, &targets.evidence_start) + pick(end, &targets.evidence_end);
    (total * targets.evidence_weights.clone()).sum().neg() / targets.evidence_weights.clone().sum().clamp_min(1.0)
}

#[derive(Config, Debug)]
pub struct CorruptionConfig {
    /// Probability that the corrupted label/boundary centre is replaced by a different random value
    /// (teaches revision of wrong intermediate states).
    #[config(default = 0.1)]
    pub label_flip_probability: f64,
    /// Upper limit of the per-slot noise share `κ ~ U(0, max_noise)`.
    #[config(default = 1.0)]
    pub max_noise: f64,
    /// Extra probability of sampling the exact inference start, independent of the random step.
    /// Zero retains uniform step sampling; one trains only from the prior.
    #[config(default = 0.0)]
    pub prior_probability: f64,
}

/// Samples a partially denoised training state (§8.1 "corrupting/masking annotation fields").
///
/// For each real slot: step `s ~ U{0..=latest_step}`, prior weight `w = (1 − η)^s` (the share of the start state
/// that survives `s` updates), noise share `κ ~ U(0, max_noise)`, centre `y` = gold value, replaced by another
/// random value with `label_flip_probability`, and `π ~ Dirichlet(1)`:
///
/// ```text
/// Z_s = w · prior + (1 − w) · ((1 − κ) onehot(y) + κ π),    rho_s = s / K_diff on masked fields
/// ```
///
/// Evidence uses the same rule over the slot's document positions when the slot has gold evidence, and stays at
/// the document-uniform prior otherwise. Observed pointers and padded slots keep their initial values.
#[allow(clippy::too_many_arguments)]
pub fn corrupt(
    plan: &SlotPlan,
    slots: &SlotTensors,
    targets: &RelationTargets,
    labels: usize,
    relation_prior: Option<&[f32]>,
    schedule: &DenoiseSchedule,
    latest_step: usize,
    config: &CorruptionConfig,
    rng: &mut StdRng,
    device: &Device,
) -> SoftState {
    assert!(latest_step < schedule.steps, "corruption step must be below K_diff");
    assert!((0.0..=1.0).contains(&config.prior_probability), "prior_probability must be in [0, 1]");
    let priors = HostPriors::new(plan, labels, relation_prior);
    let (b, m, t) = (plan.batch(), plan.slots_per_row(), plan.tokens());
    let mut relation: Vec<f32> = priors.relation.iter().copied().cycle().take(b * m * labels).collect();
    let mut start = priors.evidence.clone();
    let mut end = priors.evidence;
    let mut visibility: Vec<f32> = MASKED_FIELDS.iter().map(|&masked| 1.0 - masked).cycle().take(b * m * FIELDS).collect();
    let mut step = vec![0i32; b * m];

    for (row, row_slots) in plan.rows().iter().enumerate() {
        for (k, slot) in row_slots.iter().enumerate() {
            let flat = row * m + k;
            let s = if config.prior_probability > 0.0 && rng.random_bool(config.prior_probability) {
                0
            } else {
                rng.random_range(0..=latest_step)
            };
            let keep = (1.0 - schedule.eta).powi(s as i32) as f32;
            step[flat] = s as i32;
            let rho = schedule.visibility_at(s) as f32;
            for (field, &masked) in MASKED_FIELDS.iter().enumerate() {
                if masked > 0.0 {
                    visibility[flat * FIELDS + field] = rho;
                }
            }

            let gold_labels = targets.labels(flat);
            let gold = gold_labels[if gold_labels.len() == 1 { 0 } else { rng.random_range(0..gold_labels.len()) }];
            let mixed = noisy_one_hot(gold, labels, config, rng);
            for (value, noisy) in relation[flat * labels..(flat + 1) * labels].iter_mut().zip(mixed) {
                *value = keep * *value + (1.0 - keep) * noisy;
            }

            let spans = targets.evidence_spans(flat);
            let evidence = if spans.is_empty() {
                None
            } else {
                Some(spans[if spans.len() == 1 { 0 } else { rng.random_range(0..spans.len()) }])
            };
            if let Some((gold_start, gold_end)) = evidence {
                let (first, last) = plan.document_range(row, slot.document);
                let width = last - first + 1;
                for (boundary, state) in [(gold_start, &mut start), (gold_end, &mut end)] {
                    let mixed = noisy_one_hot(boundary - first, width, config, rng);
                    let base = flat * t + first;
                    for (value, noisy) in state[base..base + width].iter_mut().zip(mixed) {
                        *value = keep * *value + (1.0 - keep) * noisy;
                    }
                }
            }
        }
    }

    SoftState {
        relation: float(relation, [b, m, labels], device),
        evidence_start: float(start, [b, m, t], device),
        evidence_end: float(end, [b, m, t], device),
        visibility: float(visibility, [b, m, FIELDS], device),
        subject: slots.subject_pointer.clone(),
        object: slots.object_pointer.clone(),
        step: int(step, [b, m], device),
    }
}

/// `(1 − κ) onehot(y) + κ π` over `size` values, `y` = `centre` or (with the flip probability) another value.
fn noisy_one_hot(centre: usize, size: usize, config: &CorruptionConfig, rng: &mut StdRng) -> Vec<f32> {
    let centre = if size > 1 && rng.random_bool(config.label_flip_probability) {
        let other = rng.random_range(0..size - 1);
        if other >= centre { other + 1 } else { other }
    } else {
        centre
    };
    let noise_share = rng.random_range(0.0..=config.max_noise) as f32;
    let draws: Vec<f32> = (0..size).map(|_| -(1.0 - rng.random::<f32>()).ln()).collect();
    let total: f32 = draws.iter().sum();
    draws
        .iter()
        .enumerate()
        .map(|(value, draw)| {
            let hot = if value == centre { 1.0 - noise_share } else { 0.0 };
            hot + noise_share * draw / total
        })
        .collect()
}

#[derive(Config, Debug)]
pub struct DenoiserTrainingConfig {
    pub corruption: CorruptionConfig,
    /// `λ_span` for the evidence boundary loss.
    #[config(default = 1.0)]
    pub evidence_loss_weight: f64,
    /// Temperature applied to the no-gradient first prediction before it is mixed into the state; values above 1
    /// soften it.
    #[config(default = 1.0)]
    pub self_condition_temperature: f64,
    /// `ω` of `NO_RELATION` slots relative to 1 for labeled relations.
    #[config(default = 0.25)]
    pub no_relation_weight: f32,
    #[config(default = 0)]
    pub no_relation_label: usize,
    /// Start detached self-conditioning rollouts at the inference prior instead of gold-corrupted states.
    #[config(default = false)]
    pub self_condition_from_prior: bool,
    /// Train every step of a complete inference chain, starting at the prior (selected by the FP32 ablation).
    #[config(default = true)]
    pub unroll_refinement: bool,
    /// Stop gradients through intermediate states while retaining the loss of every step.
    #[config(default = true)]
    pub detach_between_steps: bool,
    /// Sample a chain length uniformly in 1..=K_diff (covers different visibility increments).
    #[config(default = false)]
    pub randomize_chain_length: bool,
    /// Fixed training horizon. Zero uses the denoiser's maximum supported step count, so all step embeddings
    /// are trained even when the configured inference episode is shorter.
    #[config(default = 0)]
    pub refinement_chain_steps: usize,
}

/// Inputs of one denoiser training step.
#[derive(Debug, Clone, Copy)]
pub struct TrainingInputs<'a> {
    pub plan: &'a SlotPlan,
    pub slots: &'a SlotTensors,
    pub pairs: &'a PairFeatures,
    pub cache: &'a DocumentCache,
    pub targets: &'a RelationTargets,
    pub relation_prior: Option<&'a [f32]>,
}

/// Loss terms of one denoiser training step.
#[derive(Debug, Clone)]
pub struct DenoiserLoss {
    pub total: Tensor<1>,
    pub relation: Tensor<1>,
    pub evidence: Tensor<1>,
    /// Whether this step trained a refinement of a no-gradient first prediction.
    pub self_conditioned: bool,
}

impl AnnotationDenoiser {
    /// One training step of the denoiser (§8.1).
    ///
    /// Each switch is independent: random gold corruption, detached model rollouts from the prior,
    /// or mean supervision at every step of an inference chain. A randomized chain length also
    /// exposes the model to the visibility schedules used by shorter inference episodes.
    pub fn training_loss(
        &self,
        inputs: TrainingInputs<'_>,
        schedule: &DenoiseSchedule,
        config: &DenoiserTrainingConfig,
        self_condition: bool,
        rng: &mut StdRng,
    ) -> DenoiserLoss {
        self.training_loss_with_policy(inputs, schedule, config, self_condition, rng, &crate::RefinementPolicy::Fixed)
    }

    /// Same complete training chain as `training_loss`, with the inference update policy.
    /// Early stopping is deliberately disabled so all eight default steps receive supervision.
    pub fn training_loss_with_policy(
        &self,
        inputs: TrainingInputs<'_>,
        schedule: &DenoiseSchedule,
        config: &DenoiserTrainingConfig,
        self_condition: bool,
        rng: &mut StdRng,
        policy: &crate::RefinementPolicy,
    ) -> DenoiserLoss {
        self.check_schedule(schedule);
        if config.unroll_refinement {
            return self.refinement_chain_loss(inputs, schedule, config, rng, policy);
        }
        let device = inputs.pairs.pairs.device();
        let self_conditioned = self_condition && schedule.steps >= 2;
        let latest_step = if self_conditioned { schedule.steps - 2 } else { schedule.steps - 1 };
        let from_prior = self_conditioned && config.self_condition_from_prior;
        let corrupted = if from_prior {
            SoftState::initial(inputs.plan, inputs.slots, self.labels(), inputs.relation_prior, &device)
        } else {
            corrupt(
                inputs.plan,
                inputs.slots,
                inputs.targets,
                self.labels(),
                inputs.relation_prior,
                schedule,
                latest_step,
                &config.corruption,
                rng,
                &device,
            )
        };
        let state = if self_conditioned {
            let frozen = self.valid();
            let mut refined = corrupted.without_autodiff();
            let pairs = inputs.pairs.without_autodiff();
            let cache = inputs.cache.without_autodiff();
            let slots = inputs.slots.without_autodiff();
            let softened = DenoiseSchedule { temperature: config.self_condition_temperature, ..*schedule };
            let depth = if from_prior { rng.random_range(1..schedule.steps) } else { 1 };
            for _ in 0..depth {
                let first = frozen.step(&pairs, &cache, &slots, &refined, schedule.slot_chunk);
                refined = crate::diffusion_scheduler::update(&refined, &first, &softened, policy);
            }
            if device.is_autodiff() { refined.with_autodiff() } else { refined }
        } else {
            corrupted
        };

        let output = self.step(inputs.pairs, inputs.cache, inputs.slots, &state, schedule.slot_chunk);
        let targets = inputs.targets.sampled_tensors(&device, rng);
        let relation = relation_loss(output.relation, &targets, schedule.temperature);
        let evidence = evidence_loss(output.evidence_start, output.evidence_end, &targets);
        DenoiserLoss {
            total: relation.clone() + evidence.clone().mul_scalar(config.evidence_loss_weight),
            relation,
            evidence,
            self_conditioned,
        }
    }

    fn refinement_chain_loss(
        &self,
        inputs: TrainingInputs<'_>,
        schedule: &DenoiseSchedule,
        config: &DenoiserTrainingConfig,
        rng: &mut StdRng,
        policy: &crate::RefinementPolicy,
    ) -> DenoiserLoss {
        let steps = if config.refinement_chain_steps == 0 {
            self.max_refinement_steps()
        } else {
            config.refinement_chain_steps
        };
        let mut schedule = DenoiseSchedule { steps, ..*schedule };
        self.check_schedule(&schedule);
        if config.randomize_chain_length {
            schedule.steps = rng.random_range(1..=steps);
        }
        let device = inputs.pairs.pairs.device();
        let targets = inputs.targets.sampled_tensors(&device, rng);
        let mut state = SoftState::initial(inputs.plan, inputs.slots, self.labels(), inputs.relation_prior, &device);
        let mut relation = Tensor::zeros([1], &device);
        let mut evidence = Tensor::zeros([1], &device);
        for step in 0..schedule.steps {
            let output = self.step(inputs.pairs, inputs.cache, inputs.slots, &state, schedule.slot_chunk);
            relation = relation + relation_loss(output.relation.clone(), &targets, schedule.temperature);
            evidence = evidence + evidence_loss(output.evidence_start.clone(), output.evidence_end.clone(), &targets);
            if step + 1 < schedule.steps {
                state = crate::diffusion_scheduler::update(&state, &output, &schedule, policy);
                if config.detach_between_steps && device.is_autodiff() {
                    state = state.without_autodiff().with_autodiff();
                }
            }
        }
        let relation = relation.div_scalar(schedule.steps as f64);
        let evidence = evidence.div_scalar(schedule.steps as f64);
        DenoiserLoss {
            total: relation.clone() + evidence.clone().mul_scalar(config.evidence_loss_weight),
            relation,
            evidence,
            self_conditioned: schedule.steps > 1,
        }
    }
}

#[derive(Config, Debug)]
pub struct SelfConditioningConfig {
    /// Fraction of self-conditioned minibatches at the end of the ramp; 0 disables self-conditioning.
    #[config(default = 0.0)]
    pub final_fraction: f64,
    /// Optimizer steps after convergence over which the fraction rises linearly to `final_fraction`.
    #[config(default = 1000)]
    pub ramp_steps: usize,
    /// Number of recorded losses per window of the convergence criterion.
    #[config(default = 200)]
    pub window: usize,
    /// Supervised training counts as converged once the mean losses of the latest window and the window before it
    /// are finite and differ by less than this fraction of the earlier mean, in either direction: a plateau.
    /// Rising loss is not convergence.
    #[config(default = 0.01)]
    pub min_relative_improvement: f64,
    /// Initial fraction, including optimizer step zero. With a zero ramp this is replaced by final_fraction.
    #[config(default = 0.0)]
    pub initial_fraction: f64,
    /// Wait for a loss plateau before ramping; false starts the fraction schedule at optimizer step zero.
    #[config(default = true)]
    pub wait_for_plateau: bool,
}

/// Serializable self-conditioning policy and runtime state, shared by all training entry points.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SelfConditioningSchedule {
    config: SelfConditioningConfig,
    recent: VecDeque<f64>,
    steps: usize,
    converged_at: Option<usize>,
}

impl SelfConditioningSchedule {
    pub fn new(config: SelfConditioningConfig) -> Self {
        assert!(config.window > 0, "window must be positive");
        assert!((0.0..=1.0).contains(&config.final_fraction), "final_fraction must be in [0, 1]");
        assert!((0.0..=1.0).contains(&config.initial_fraction), "initial_fraction must be in [0, 1]");
        let converged_at = if config.wait_for_plateau { None } else { Some(0) };
        Self { recent: VecDeque::with_capacity(2 * config.window), config, steps: 0, converged_at }
    }

    /// Records the supervised loss of one optimizer step.
    pub fn record_loss(&mut self, loss: f64) {
        self.steps += 1;
        if self.converged_at.is_some() {
            return;
        }
        let window = self.config.window;
        if self.recent.len() == 2 * window {
            self.recent.pop_front();
        }
        self.recent.push_back(loss);
        if self.recent.len() == 2 * window {
            let earlier: f64 = self.recent.iter().take(window).sum::<f64>() / window as f64;
            let latest: f64 = self.recent.iter().skip(window).sum::<f64>() / window as f64;
            let plateau = earlier.is_finite()
                && latest.is_finite()
                && (earlier - latest).abs() < self.config.min_relative_improvement * earlier.abs();
            if plateau {
                self.converged_at = Some(self.steps);
            }
        }
    }

    /// Optimizer step at which convergence was detected.
    pub fn converged_at(&self) -> Option<usize> {
        self.converged_at
    }

    /// Current fraction of self-conditioned minibatches.
    pub fn fraction(&self) -> f64 {
        match self.converged_at {
            None => self.config.initial_fraction,
            Some(at) => {
                let progress = if self.config.ramp_steps == 0 {
                    1.0
                } else {
                    ((self.steps - at) as f64 / self.config.ramp_steps as f64).min(1.0)
                };
                self.config.initial_fraction + (self.config.final_fraction - self.config.initial_fraction) * progress
            }
        }
    }

    /// Draws whether the next minibatch is self-conditioned.
    pub fn sample(&self, rng: &mut StdRng) -> bool {
        let fraction = self.fraction();
        fraction > 0.0 && rng.random_bool(fraction)
    }
}
