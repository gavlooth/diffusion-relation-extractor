//! A8 paired evaluation on native validation examples prepared by the production loader.
use std::collections::BTreeMap;
use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::{AdaptiveConfig, Candidates, DocumentEntities, Entity, RefinementPolicy, RelationTargets, SlotPlan};
use serde::{Deserialize, Serialize};
use crate::{config::RelationExtractorConfig, model::RelationExtractor, train::production_data::ProductionExample};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RefinementMetrics {
    pub true_positive: u64,
    pub false_positive: u64,
    pub false_negative: u64,
    pub slots: usize,
    pub slot_steps: usize,
}
impl RefinementMetrics {
    pub fn f1(&self) -> f64 {
        let denominator = 2 * self.true_positive + self.false_positive + self.false_negative;
        if denominator == 0 { 0.0 } else { 2.0 * self.true_positive as f64 / denominator as f64 }
    }
    pub fn average_steps(&self) -> f64 { self.slot_steps as f64 / self.slots.max(1) as f64 }
    fn add(&mut self, label: usize, gold: &[usize], no_relation: usize, steps: usize) {
        let positives = gold.iter().filter(|&&label| label != no_relation).count() as u64;
        let hit = u64::from(label != no_relation && gold.contains(&label));
        self.true_positive += hit;
        self.false_positive += u64::from(label != no_relation) - hit;
        self.false_negative += positives - hit;
        self.slots += 1;
        self.slot_steps += steps;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PolicyResult {
    pub counts: RefinementMetrics,
    pub f1: f64,
    pub average_steps_per_slot: f64,
}
impl From<RefinementMetrics> for PolicyResult {
    fn from(counts: RefinementMetrics) -> Self {
        Self { f1: counts.f1(), average_steps_per_slot: counts.average_steps(), counts }
    }
}

#[derive(Debug, Serialize)]
pub struct RefinementComparison {
    pub kind: &'static str,
    pub documents: usize,
    pub document_ids: Vec<String>,
    pub maximum_steps: usize,
    pub fixed: PolicyResult,
    pub adaptive: PolicyResult,
    pub slices: BTreeMap<String, [PolicyResult; 2]>,
    pub adaptive_passes_screening_gate: bool,
    pub semantics: &'static str,
}

/// One document at a time, with exactly the production loader's rated/exhaustive candidate set.
/// Encoder features and both source banks are identical for each paired policy comparison.
pub fn compare(
    model: &RelationExtractor, config: &RelationExtractorConfig, examples: &[ProductionExample],
    pad_id: u32, device: &Device,
) -> Result<RefinementComparison, String> {
    if examples.is_empty() { return Err("refinement evaluation needs native validation examples".into()); }
    if examples.iter().any(|example| example.record.split != "validation") {
        return Err("A8 comparison accepts only native validation records".into());
    }
    if device.is_autodiff() { return Err("A8 inference evaluation needs a non-autodiff device".into()); }
    let no_relation = config.no_relation_label();
    let mut schedule = config.schedule();
    schedule.steps = 4;
    model.denoiser.check_schedule(&schedule);
    let policies = [RefinementPolicy::Fixed, RefinementPolicy::Adaptive(AdaptiveConfig::default())];
    let mut metrics = [RefinementMetrics::default(), RefinementMetrics::default()];
    let mut slices: BTreeMap<String, [RefinementMetrics; 2]> = BTreeMap::new();
    let mut ids = Vec::new();
    for example in examples {
        ids.push(format!("{}/{}/{}", example.record.source, example.record.language, example.record.id));
        if example.candidate_pairs.is_empty() { continue; }
        let tokens = example.tokenized.len();
        let layout_host = DocumentLayout::packed(vec![vec![tokens]], tokens);
        let documents = vec![vec![DocumentEntities {
            entities: example.entities.iter().map(|mentions| Entity::provided(mentions.clone())).collect(),
        }]];
        let candidates = Candidates::Supplied(vec![vec![example.candidate_pairs.clone()]]);
        let plan = SlotPlan::new(&layout_host, &documents, &candidates).map_err(|e| e.to_string())?;
        let slots = plan.tensors(device);
        let layout = BatchLayout::new(layout_host, device);
        let mut token_ids = vec![pad_id as i32; tokens];
        for (destination, &id) in token_ids.iter_mut().zip(example.tokenized.ids()) { *destination = id as i32; }
        let input_ids = Tensor::from_data(TensorData::new(token_ids, [1, tokens]), device);
        let targets = RelationTargets::new(&plan, &example.gold, config.ontology.labels.len(), no_relation,
            config.train.denoiser.no_relation_weight).map_err(|e| e.to_string())?;
        let encoded = model.encode(&input_ids, &layout);
        let pairs = model.pair_features(&encoded, &slots);
        let cache = model.denoiser.prepare(encoded.h_early, encoded.h_final, &layout);
        let key = format!("{}/{}", example.record.source, example.record.language);
        for (index, policy) in policies.iter().enumerate() {
            let output = model.denoiser.run_with_policy(&plan, &pairs, &cache, &slots, &schedule, None, policy);
            let predictions = dre_relations::decode(&plan, &output.output.state, no_relation, 1.0);
            for (flat, prediction) in predictions.iter().enumerate() {
                let steps = output.slot_steps[flat];
                metrics[index].add(prediction.label, targets.labels(flat), no_relation, steps);
                slices.entry(key.clone()).or_default()[index].add(prediction.label, targets.labels(flat), no_relation, steps);
            }
        }
    }
    let [fixed, adaptive] = metrics.map(PolicyResult::from);
    let adaptive_passes_screening_gate = adaptive.f1 >= fixed.f1
        && adaptive.average_steps_per_slot < fixed.average_steps_per_slot;
    Ok(RefinementComparison {
        kind: "exploratory_real_native_validation_a8", documents: examples.len(), document_ids: ids, maximum_steps: 4,
        fixed, adaptive, slices: slices.into_iter().map(|(key, values)| (key, values.map(PolicyResult::from))).collect(),
        adaptive_passes_screening_gate,
        semantics: "provided_entity_mode; paired_same_encoder; raw_argmax_without_guidance_or_calibration_for_scheduler_ablation; native_candidate_semantics; one_prediction_against_complete_gold_label_set; no_unknown_pair_negatives; screening_does_not_change_default",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn label_set_metrics_and_slot_work() {
        let mut metrics = RefinementMetrics::default();
        metrics.add(2, &[1, 2], 0, 2);
        metrics.add(3, &[0], 0, 4);
        metrics.add(0, &[1], 0, 3);
        assert_eq!((metrics.true_positive, metrics.false_positive, metrics.false_negative), (1, 1, 2));
        assert_eq!(metrics.f1(), 0.4);
        assert_eq!(metrics.average_steps(), 3.0);
    }
}
