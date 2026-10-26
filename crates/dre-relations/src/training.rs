//! Annotation target metadata, baseline-only relation classification, and retained evidence loss.
//! Production five-field supervision uses exact conditional event likelihoods from `joint_circuit`;
//! [`query_chain`] supplies the recurrent per-call circuits without separate raw relation/token CE.

use std::collections::HashMap;

use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use burn::tensor::DType;
use rand::Rng;
use rand::rngs::StdRng;

use crate::plan::{PlanError, SlotPlan, TokenSpan, float, int};

#[path = "training_query.rs"]
pub mod query;
#[path = "training_query_chain.rs"]
pub mod query_chain;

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

/// Per-slot host targets. `new` assumes every real candidate is source-rated; absent facts are
/// down-weighted NO_RELATION. Inference-like graphs must use `new_with_eligibility` for unknown context.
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
    eligibility: Option<TargetEligibility>,
}

/// Explicit field eligibility for inference-like graphs. False means unknown/unavailable,
/// never an absence label. Arrays include physical padding and are indexed row*M+slot.
#[derive(Debug,Clone,PartialEq)]
pub struct TargetEligibility {
    pub relation:Vec<bool>, pub evidence:Vec<bool>, pub subject:Vec<bool>, pub object:Vec<bool>,
}
impl TargetEligibility {
    pub fn none(plan:&SlotPlan)->Self {
        let n=plan.batch()*plan.slots_per_row();
        Self {relation:vec![false;n],evidence:vec![false;n],subject:vec![false;n],object:vec![false;n]}
    }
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
    /// Maps validated gold relations onto the plan's real slots. A relation whose pair has no candidate slot is
    /// still validated but has no target; callers that need coverage of their gold inventory count it themselves.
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
            eligibility: None,
        })
    }

    /// Default-negative construction is safe only after the explicit source-rated mask is applied.
    pub fn new_with_eligibility(plan:&SlotPlan,gold:&[GoldRelation],labels:usize,no_relation:usize,
        negative_weight:f32,eligibility:TargetEligibility)->Result<Self,PlanError> {
        let mut targets=Self::new(plan,gold,labels,no_relation,negative_weight)?;
        let n=targets.weights.len();
        for field in [&eligibility.relation,&eligibility.evidence,&eligibility.subject,&eligibility.object] {
            assert_eq!(field.len(),n,"field eligibility shape");
        }
        for (weight,&eligible) in targets.weights.iter_mut().zip(&eligibility.relation) {
            if !eligible { *weight=0.0; }
        }
        targets.eligibility=Some(eligibility);
        Ok(targets)
    }
    pub fn eligibility(&self)->Option<&TargetEligibility> { self.eligibility.as_ref() }
    pub fn relation_weight(&self,flat:usize)->f32 { self.weights[flat] }
    pub fn evidence_weight(&self,flat:usize)->f32 {
        if self.evidence[flat].is_some() && self.eligibility.as_ref().is_none_or(|mask|mask.evidence[flat]) {1.0} else {0.0}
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
            evidence_weights: float((0..self.evidence.len()).map(|flat|self.evidence_weight(flat)).collect(), shape, device),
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

/// Baseline/annotation-only weighted cross-entropy; never part of the production circuit objective.
pub fn relation_loss(logits: Tensor<3>, targets: &TargetTensors, temperature: f64) -> Tensor<1> {
    let [b, m, _] = logits.dims();
    let log_probability=log_softmax(logits.cast(DType::F32).div_scalar(temperature),2)
        .mask_fill(targets.relation_distribution.clone().equal_elem(0.0),0.0);
    let picked=(log_probability*targets.relation_distribution.clone()).sum_dim(2);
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

/// Retained auxiliary weights and recurrent gradient behavior for [`query_chain`].
/// The model's configured call count determines the chain length.
#[derive(Config, Debug)]
pub struct DenoiserTrainingConfig {
    /// `λ_span` for the evidence boundary loss.
    #[config(default = 1.0)]
    pub evidence_loss_weight: f64,
    /// `ω` of `NO_RELATION` slots relative to 1 for labeled relations.
    #[config(default = 0.25)]
    pub no_relation_weight: f32,
    #[config(default = 0)]
    pub no_relation_label: usize,
    /// Stop gradients through intermediate states while retaining the loss of every step.
    #[config(default = true)]
    pub detach_between_steps: bool,
}

#[cfg(test)]
#[path = "eligibility_tests.rs"]
mod eligibility_tests;

#[cfg(test)]
mod schema_loss_tests {
    use super::*;

    #[test]
    fn schema_masked_baseline_nll_has_native_gradients_and_zero_unknown_gradients() {
        let device=Device::ndarray().autodiff();
        let plan=SlotPlan::queries(&dre_core::DocumentLayout::packed(vec![vec![1]],1),&[vec![2]]).unwrap();
        let domains=crate::joint_circuit::RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,&device).unwrap();
        let targets=RelationTargets::from_queries(&plan,&[
            super::query::QuerySupervision {labels:vec![1],evidence:Vec::new(),relation_weight:1.0},
            super::query::QuerySupervision::default(),
        ],3,0);
        let logits=Tensor::from_data(TensorData::new(vec![-0.4f32,0.6,1000.0,1.0,2.0,1000.0],[1,2,3]),&device).require_grad();
        let loss=relation_loss(domains.mask_logits(logits.clone()),&targets.tensors(&device),1.0);
        let actual=loss.clone().to_data().try_to_vec_as::<f32>().unwrap()[0];
        assert!((f64::from(actual)-(1.0+(-1.0f64).exp()).ln()).abs()<1e-6);
        let gradients=loss.backward();
        let gradient=logits.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        assert!(gradient[0]>0.0&&gradient[1]<0.0);
        assert_eq!(&gradient[2..],&[0.0,0.0,0.0,0.0]);
    }
}
