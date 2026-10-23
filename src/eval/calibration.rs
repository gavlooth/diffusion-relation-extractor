//! Validation-only post-hoc temperatures and set-aware reliability metrics (spec §1.3, §9–10).
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use dre_text::source::{sha256, sha256_hex};
use crate::train::checkpoint_bundle::{BundleManifest, FileChecksum, MANIFEST_FILE, WEIGHTS_FILE};

pub const CALIBRATION_FILE: &str = "calibration.json";
pub const REPORT_FILE: &str = "calibration_report.json";
pub const CALIBRATION_FORMAT_VERSION:u32=5;


/// Fingerprint the complete posterior policy, not only the model bytes. The version also binds
/// non-configurable inference conventions (full-source boundary queries and deterministic reranking).
pub fn posterior_policy_sha256(config:&crate::RelationExtractorConfig)->String {
    sha256_hex(&sha256(&serde_json::to_vec(&posterior_policy(config)).expect("posterior policy serializes")))
}
fn posterior_policy(config:&crate::RelationExtractorConfig)->serde_json::Value {
    let schedule=config.schedule();
    let refinement=serde_json::json!({"mode":"retained_answers_and_outcome_trained_remasking","rounds":8,
        "features":"raw_factor_summaries_observations_visibilities_retained_filled_agreement_age_token_support_joint_dependencies",
        "summary_width":118,"retained_factor_stats":72,"round_embedding":512,
        "hidden_layers":2,"width":512,"activation":"GELU_LN_dropout_0.1",
        "acceptance":"eight_prebuffer_forwards_accept_or_replace_ge_zero_coherent_complete_spans",
        "outcomes":"seven_postbuffer_forwards_remask_iff_q_remask_gt_q_keep_ties_keep",
        "input_priority":"external_observation_then_action_mask_then_retained_then_soft_proposal",
        "retained_confidence":"writing_call_masked_normalized_factor_statistics_and_relation_posterior",
        "training":"eight_live_calls_taken_arm_only_first_call_policy_assignment",
        "inference":"eight_live_calls_no_exploration_no_settlement"});
    let definitions=serde_json::to_vec(&config.guidance.constraint_specs).expect("constraint definitions serialize");
    let mut policy=serde_json::json!({"version":8,"learned_output_policy":config.learned_output_policy,
        "candidate_policy":"length_scaled_joint_annotation_queries_exp004_a4_20261021",
        "refinement":refinement,"schedule":{"steps":schedule.steps,"eta":schedule.eta,"temperature":schedule.temperature,"slot_chunk":schedule.slot_chunk},
        "joint_circuit":{"states":config.denoiser.circuit_states,"leaf_bound":config.denoiser.circuit_leaf_bound,
            "coupling_loss_weight":config.train.coupling_loss_weight,
            "proposals":"greedy_chain_R_SS_SE_OS_OE_given_supplied",
            "feedback":"conditional_marginals_supplied_and_other_visible_retained_values_exclude_own",
            "dependencies":"five_conditional_minus_marginal_log_probabilities_and_joint_minus_factorized_log_probability"},
        "guidance":{"energy_enabled":config.guidance.energy_enabled,"energy_rerank_candidates":config.guidance.energy_rerank_candidates,
            "max_component_slots":config.guidance.max_component_slots,"max_assignments":config.guidance.max_assignments,
            "max_total_assignments":config.guidance.max_total_assignments},
        "constraint_definitions_sha256":sha256_hex(&sha256(&definitions)),
        "pointer_policy":"joint_conditional_top8_start_x_top8_end_plus_none_65_joint_span_argmax;masked_invalid_utf8_or_order;external_observed_roles_bypass;retained_roles_exact_span_plus_NONE_or_NONE_only_unobserved_scored_with_writing_call_stats;retained_non_NR_label_fixed_with_learned_rejection;retained_evidence_exact_pair",
        "entropy_policy":"exact_zero_mass_selection_before_log;positive_probabilities_unclamped;invalid_nonfinite_inputs_preserved;observed_pointer_field_entropy_constant_zero",
        "output_heads":{"width":512,"mlp_layers":3,"fact_feature_scalars":27,"probability_convention":"joint_relation_given_chosen_spans_or_retained_writing_call_relation_posterior_and_boundary_head_probabilities;no_duplicate_logits",
            "fact":"sigmoid_ge_half;unretained_positive_label_argmax;retained_label_no_substitution;retained_NR_no_fact_row;no_NR_posterior_gate;no_head_temperature",
            "duplicate":"predicted_symmetric_links_ge_half;connected_components;maximum_fact_probability_then_source_index",
            "same_entity":"predicted_symmetric_links_ge_half;connected_components;no_byte_or_string_equality_merge;provided_groups_observed"},
        "energy_context":"pre_link_endpoint_instances_or_provided_clusters_for_fact_features;actual_learned_groups_after_duplicate_selection_for_final_ranking;cached_textual_pair_encoder_local_terms",
        "hard_projection":"mandatory_hard_rules_always_on;trusted_canonical_equivalence_union_predicted_groups;fact_mass_then_count_then_positive_scores;reported_hard_valid_priority_fallback;no_blanket_self_drop",
        "grounding":"each_fact_selected_raw_spans_are_members_of_its_referenced_entity_groups",
        "ontology":config.ontology,
        "text":config.text,"encoder":config.encoder,"pairs":config.pairs,"denoiser":config.denoiser,"energy":config.energy,
        "energy_ranking":"categorical_host_f64_local_then_edges_then_feature_counts_candidate_index_v1",
        "rerank_rng_seed":config.train.sampling_seed,
        "training_exploration":{"probability":config.train.refinement_exploration_probability,
            "seed":config.train.refinement_exploration_seed,"seed_contract":config.train.refinement_exploration_seed_contract}});
    if config.is_a5(){
        policy["version"]=serde_json::json!(10);
        policy["candidate_policy"]=serde_json::json!("length_scaled_mentions_first_exp004_a5_20261023");
        policy["refinement"]["rounds"]=serde_json::json!(config.denoiser.refinement_steps);
        policy["refinement"]["acceptance"]=serde_json::json!("ten_live_calls_span_layout1_to3_pair_layout4_to10");
        policy["refinement"]["outcomes"]=serde_json::json!("within_layout_taken_arm_only_no_outcome_across3_to4_or_after10");
        policy["refinement"]["training"]=serde_json::json!("three_span_calls_seven_pair_calls_known_only_gold_predicted_bank_mixture");
        policy["refinement"]["inference"]=serde_json::json!("spans1-3_bankfixed_pairs4-10_global_embeddings");
        policy["joint_circuit"]["proposals"]=serde_json::json!("span_rounds_marginalize_relation_then_retained;pair_rounds_provided_endpoints");
        policy["mention_head"]=serde_json::json!(config.mention_head);
        policy["mentions_first"]=serde_json::json!(config.mentions_first);
        policy["predicted_entity_selection"]=serde_json::json!("per_document_retained_span_first_then_maximum_head_score_then_earliest_raw_start_end");
    }else{
        // Legacy A4 fingerprints predate explicit per-block configs; omit the new absent field.
        policy["encoder"]["backbone"].as_object_mut().expect("encoder backbone object").remove("block_configs");
    }
    policy
}

/// Dominant Unicode script by scalar count, ignoring Common/Inherited/Unknown.
/// Ties use the lexicographically first ISO 15924 name; non-letter-only text is Zyyy.
pub fn dominant_script(text: &str) -> String {
    use unicode_script::{Script, UnicodeScript};
    let mut counts = BTreeMap::new();
    for ch in text.chars() {
        let script = ch.script();
        if !matches!(script, Script::Common | Script::Inherited | Script::Unknown) {
            *counts.entry(script.short_name()).or_insert(0usize) += 1;
        }
    }
    counts.into_iter().max_by(|(a, x), (b, y)| x.cmp(y).then_with(|| b.cmp(a)))
        .map_or("Zyyy", |(name, _)| name).to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationField { Relation, ProposedRelation }

/// One *rated* candidate. Unknown pairs must never be supplied as negatives.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationExample {
    pub split: String,
    pub native_validation: bool,
    pub namespace: String,
    pub language: String,
    pub script: String,
    pub source: String,
    pub field: CalibrationField,
    /// Final FP32 model distribution, promoted to f64 on the CPU.
    pub probabilities: Vec<f64>,
    /// Unique labels on this pair; the fitting/Brier target is uniform over this set.
    pub gold_labels: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationConfig {
    pub bins: usize,
    pub per_language: bool,
    pub language_min_candidates: usize,
    pub language_min_correct: usize,
    pub language_min_incorrect: usize,
}
impl Default for CalibrationConfig {
    fn default() -> Self {
        Self { bins: 15, per_language: true, language_min_candidates: 200,
            language_min_correct: 20, language_min_incorrect: 20 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Temperature {
    pub namespace: String,
    pub language: Option<String>,
    pub field: CalibrationField,
    pub temperature: f64,
    pub candidates: usize,
    pub nll_before: f64,
    pub nll_after: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub version: u32,
    pub model_sha256: String,
    pub posterior_policy_sha256: String,
    pub fit_split: String,
    pub config: CalibrationConfig,
    pub temperatures: Vec<Temperature>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub count: usize,
    pub lower_confidence: f64,
    pub upper_confidence: f64,
    pub mean_confidence: f64,
    /// A top label is correct iff it belongs to the complete gold set.
    pub accuracy: f64,
    pub uniform_target_mass: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub candidates: usize,
    pub ece: f64,
    /// ECE against set-hit correctness, separate from the uniform-target primary ECE.
    pub set_hit_ece: f64,
    pub brier: f64,
    pub nll: f64,
    pub bins: Vec<ReliabilityBin>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricComparison { pub raw: CalibrationMetrics, pub calibrated: CalibrationMetrics }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub split: String,
    pub overall: MetricComparison,
    pub by_namespace: BTreeMap<String, MetricComparison>,
    pub by_language: BTreeMap<String, MetricComparison>,
    pub by_script: BTreeMap<String, MetricComparison>,
    pub by_source: BTreeMap<String, MetricComparison>,
    pub by_field: BTreeMap<String, MetricComparison>,
}

pub type Result<T, E = String> = std::result::Result<T, E>;

fn validate_distribution(p: &[f64]) -> Result<()> {
    if p.len() < 2 || p.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
        || (p.iter().sum::<f64>() - 1.0).abs() > 1e-4 {
        return Err("calibration requires a finite normalized distribution with >=2 classes".into());
    }
    Ok(())
}

fn validate_targets(p: &[f64], labels: &[usize]) -> Result<()> {
    validate_distribution(p)?;
    if labels.is_empty() || labels.iter().enumerate().any(|(j, &i)| i >= p.len() || labels[..j].contains(&i)) {
        return Err("calibration gold labels must be a nonempty unique in-range set".into());
    }
    Ok(())
}

fn validate_example(example: &CalibrationExample) -> Result<()> {
    let p = &example.probabilities;
    validate_targets(p, &example.gold_labels)?;
    Ok(())
}

/// Stable softmax(log(p)/T). Zero model probabilities stay zero.
pub fn temperature_scale(probabilities: &[f64], temperature: f64) -> Result<Vec<f64>> {
    validate_distribution(probabilities)?;
    if !temperature.is_finite() || temperature <= 0.0 { return Err("invalid calibration temperature".into()); }
    let max = probabilities.iter().copied().fold(0.0, f64::max).ln();
    let mut scaled: Vec<_> = probabilities.iter().map(|p| ((p.ln() - max) / temperature).exp()).collect();
    let sum: f64 = scaled.iter().sum();
    for p in &mut scaled { *p /= sum; }
    Ok(scaled)
}

pub(crate) fn argmax(p: &[f64]) -> usize {
    p.iter().enumerate().max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i))).unwrap().0
}
fn nll(p: &[f64], gold: &[usize]) -> f64 {
    -gold.iter().map(|&i| p[i].max(1e-300).ln()).sum::<f64>() / gold.len() as f64
}

fn fit_temperature(examples: &[&CalibrationExample]) -> Result<(f64, f64, f64)> {
    let data: Vec<_> = examples.iter().map(|example| {
        let probabilities=&example.probabilities;
        let max=probabilities.iter().copied().fold(0.0,f64::max).ln();
        (probabilities.iter().map(|p|p.ln()-max).collect::<Vec<_>>(),&example.gold_labels)
    }).collect();
    let objective = |log_t: f64| -> f64 {
        let inverse = (-log_t).exp();
        data.iter().map(|(logits, gold)| {
            let log_sum = logits.iter().map(|z| (z * inverse).exp()).sum::<f64>().ln();
            -gold.iter().map(|&i| (logits[i] * inverse - log_sum).max(-690.7755278982137)).sum::<f64>() / gold.len() as f64
        }).sum::<f64>() / data.len() as f64
    };
    // NLL is convex in inverse temperature. Golden-section search in log(T) has the same unique minimum.
    let (mut lo, mut hi) = (0.01_f64.ln(), 100.0_f64.ln());
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
    let (mut fa, mut fb) = (objective(a), objective(b));
    for _ in 0..96 {
        if fa <= fb { hi = b; b = a; fb = fa; a = hi - ratio * (hi - lo); fa = objective(a); }
        else { lo = a; a = b; fa = fb; b = lo + ratio * (hi - lo); fb = objective(b); }
    }
    let fitted = ((lo + hi) / 2.0).exp();
    let before = objective(0.0);
    let after = objective(fitted.ln());
    // Keep identity for flat objectives or an optimizer result worse than identity.
    Ok(if after >= before - 1e-12 { (1.0, before, before) } else { (fitted, before, after) })
}

impl Calibration {
    /// All rows are checked *before* fitting; a mixed validation/test input is an error, never filtered silently.
    pub fn fit(examples: &[CalibrationExample], model_sha256: String, posterior_policy_sha256:String, config: CalibrationConfig) -> Result<Self> {
        if examples.is_empty() || config.bins == 0 { return Err("calibration needs native validation candidates and nonzero bins".into()); }
        for example in examples {
            if example.split != "validation" || !example.native_validation {
                return Err(format!("calibration rejects non-native-validation split {} from {}", example.split, example.source));
            }
            validate_example(example)?;
        }
        let mut groups: BTreeMap<(&str, CalibrationField, Option<&str>), Vec<&CalibrationExample>> = BTreeMap::new();
        for example in examples {
            groups.entry((&example.namespace, example.field, None)).or_default().push(example);
            if config.per_language { groups.entry((&example.namespace, example.field, Some(&example.language))).or_default().push(example); }
        }
        let mut temperatures = Vec::new();
        for ((namespace, field, language), group) in groups {
            if language.is_some() {
                let correct = group.iter().filter(|e| e.gold_labels.contains(&argmax(&e.probabilities))).count();
                if group.len() < config.language_min_candidates || correct < config.language_min_correct
                    || group.len() - correct < config.language_min_incorrect { continue; }
            }
            let (temperature, nll_before, nll_after) = fit_temperature(&group)?;
            temperatures.push(Temperature { namespace: namespace.into(), language: language.map(str::to_owned), field,
                temperature, candidates: group.len(), nll_before, nll_after });
        }
        Ok(Self {version:CALIBRATION_FORMAT_VERSION,model_sha256,posterior_policy_sha256,fit_split:"native_validation".into(),config,temperatures})
    }

    pub fn matches_policy(&self,config:&crate::RelationExtractorConfig)->bool {
        self.version==CALIBRATION_FORMAT_VERSION && self.posterior_policy_sha256==posterior_policy_sha256(config)
    }

    /// A namespace is input context, not a value guessed from the predicted label.
    pub fn resolve_namespace(&self, requested: Option<&str>, field: CalibrationField) -> Result<Option<&str>> {
        let mut names = self.temperatures.iter().filter(|t| t.field == field && t.language.is_none()).map(|t| t.namespace.as_str());
        if let Some(requested) = requested {
            return Ok(names.find(|name| *name == requested));
        }
        let Some(first) = names.next() else { return Ok(None); };
        if names.any(|name| name != first) {
            return Err("calibrated extraction with multiple namespaces requires an explicit namespace".into());
        }
        Ok(Some(first))
    }

    pub fn temperature(&self, namespace: &str, language: Option<&str>, field: CalibrationField) -> Result<f64> {
        let base = self.temperatures.iter().find(|t| t.namespace == namespace && t.field == field && t.language.is_none())
            .ok_or_else(|| format!("no validation calibration for {namespace}/{field:?}"))?;
        Ok(self.temperatures.iter().find(|t| t.namespace == namespace && t.field == field && t.language.as_deref() == language && language.is_some())
            .unwrap_or(base).temperature)
    }

    pub fn apply(&self, namespace: &str, language: Option<&str>, field: CalibrationField,
        probabilities: &[f64]) -> Result<Vec<f64>> {
        temperature_scale(probabilities, self.temperature(namespace, language, field)?)
    }

    pub fn report(&self, examples: &[CalibrationExample]) -> Result<CalibrationReport> {
        let compare = |rows: &[&CalibrationExample]| -> Result<MetricComparison> {
            let raw: Vec<_> = rows.iter().map(|e| e.probabilities.clone()).collect();
            let calibrated: Vec<_> = rows.iter().map(|e| self.apply(&e.namespace, Some(&e.language), e.field, &e.probabilities)).collect::<Result<_>>()?;
            let gold: Vec<_> = rows.iter().map(|e| e.gold_labels.clone()).collect();
            Ok(MetricComparison { raw: metrics(&raw, &gold, self.config.bins)?, calibrated: metrics(&calibrated, &gold, self.config.bins)? })
        };
        let grouped = |key: fn(&CalibrationExample) -> String| -> Result<BTreeMap<String, MetricComparison>> {
            let mut groups: BTreeMap<String, Vec<&CalibrationExample>> = BTreeMap::new();
            for e in examples { validate_example(e)?; groups.entry(key(e)).or_default().push(e); }
            groups.into_iter().map(|(k, rows)| compare(&rows).map(|v| (k, v))).collect()
        };
        let splits: BTreeSet<_> = examples.iter().map(|e| e.split.as_str()).collect();
        let split = if splits.len() == 1 && splits.contains("validation") && examples.iter().all(|e| e.native_validation) {
            "native_validation_fit_in_sample".to_string()
        } else {
            splits.into_iter().collect::<Vec<_>>().join("+")
        };
        Ok(CalibrationReport { split, overall: compare(&examples.iter().collect::<Vec<_>>())?,
            by_namespace: grouped(|e| e.namespace.clone())?, by_language: grouped(|e| e.language.clone())?,
            by_script: grouped(|e| e.script.clone())?, by_source: grouped(|e| e.source.clone())?,
            by_field: grouped(|e| format!("{:?}", e.field).to_lowercase())? })
    }
}

/// Equal-mass top-label ECE, unnormalized multiclass Brier and uniform-label-set NLL.
/// Equal-confidence ties use input order; every row appears in exactly one reported bin.
pub fn metrics(probabilities: &[Vec<f64>], gold: &[Vec<usize>], requested_bins: usize) -> Result<CalibrationMetrics> {
    if probabilities.is_empty() || probabilities.len() != gold.len() || requested_bins == 0 { return Err("invalid calibration metric inputs".into()); }
    let mut rows = Vec::with_capacity(gold.len());
    let (mut brier, mut loss) = (0.0, 0.0);
    for (p, labels) in probabilities.iter().zip(gold) {
        validate_targets(p, labels)?;
        let top = argmax(p);
        let hit = labels.contains(&top);
        rows.push((p[top], if hit { 1.0 } else { 0.0 }, if hit { 1.0 / labels.len() as f64 } else { 0.0 }));
        brier += p.iter().enumerate().map(|(i, p)| (p - if labels.contains(&i) { 1.0 / labels.len() as f64 } else { 0.0 }).powi(2)).sum::<f64>();
        loss += nll(p, labels);
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count = rows.len();
    let bin_count = requested_bins.min(count);
    let mut bins = Vec::with_capacity(bin_count);
    let (mut ece, mut set_hit_ece) = (0.0, 0.0);
    for i in 0..bin_count {
        let slice = &rows[i * count / bin_count..(i + 1) * count / bin_count];
        let n = slice.len() as f64;
        let confidence = slice.iter().map(|r| r.0).sum::<f64>() / n;
        let accuracy = slice.iter().map(|r| r.1).sum::<f64>() / n;
        let uniform_target_mass = slice.iter().map(|r| r.2).sum::<f64>() / n;
        ece += n / count as f64 * (confidence - uniform_target_mass).abs();
        set_hit_ece += n / count as f64 * (confidence - accuracy).abs();
        bins.push(ReliabilityBin { count: slice.len(), lower_confidence: slice[0].0, upper_confidence: slice[slice.len()-1].0,
            mean_confidence: confidence, accuracy, uniform_target_mass });
    }
    Ok(CalibrationMetrics { candidates: count, ece, set_hit_ece, brier: brier / count as f64, nll: loss / count as f64, bins })
}

/// Hash large FP32 weights without allocating a second model-sized host buffer.
pub fn model_sha256(dir: &Path) -> Result<String> {
    use std::io::Read;
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(dir.join(WEIGHTS_FILE)).map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Ok(sha256_hex(&hash.finalize().into()))
}

/// Write the calibration, report and checksums into an existing bundle.
pub fn write_bundle(dir: &Path, calibration: &Calibration, report: &CalibrationReport) -> Result<()> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let mut manifest: BundleManifest = serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if manifest.phase < 2 { return Err("calibration requires a phase-2 bundle".into()); }
    let model_hash = model_sha256(dir)?;
    if calibration.model_sha256 != model_hash { return Err("calibration belongs to different model weights".into()); }
    for (name, bytes) in [(CALIBRATION_FILE, serde_json::to_vec_pretty(calibration).map_err(|e| e.to_string())?),
        (REPORT_FILE, serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?)] {
        std::fs::write(dir.join(name), &bytes).map_err(|e| e.to_string())?;
        manifest.files.retain(|entry| entry.file != name);
        manifest.files.push(FileChecksum { file: name.into(), sha256: sha256_hex(&sha256(&bytes)) });
    }
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

/// Missing calibration is explicit; malformed/stale calibration is never ignored.
pub fn read_bundle(dir: &Path) -> Result<Option<Calibration>> {
    let path = dir.join(CALIBRATION_FILE);
    if !path.exists() { return Ok(None); }
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    let calibration: Calibration = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let manifest: BundleManifest = serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if manifest.phase < 2 { return Err("calibration requires a phase-2 bundle".into()); }
    let expected = manifest.files.iter().find(|e| e.file == CALIBRATION_FILE).ok_or("calibration missing from bundle checksums")?;
    if expected.sha256 != sha256_hex(&sha256(&bytes)) { return Err("calibration checksum mismatch".into()); }
    let model_hash = model_sha256(dir)?;
    if calibration.version!=CALIBRATION_FORMAT_VERSION || calibration.fit_split!="native_validation" || calibration.model_sha256!=model_hash
        || calibration.posterior_policy_sha256.len()!=64 || calibration.temperatures.is_empty() || calibration.config.bins == 0
        || calibration.temperatures.iter().any(|t| !t.temperature.is_finite() || !(0.01..=100.0).contains(&t.temperature) || t.candidates == 0) {
        return Err("invalid or stale calibration metadata".into());
    }
    Ok(Some(calibration))
}


#[cfg(test)]
mod tests {
    use super::*;
    fn example(label: usize) -> CalibrationExample {
        CalibrationExample { split: "validation".into(), native_validation: true, namespace: "test".into(), language: "en".into(), script: "Latn".into(), source: "test".into(), field: CalibrationField::Relation,
            probabilities: vec![0.9, 0.1], gold_labels: vec![label] }
    }
    #[test]
    fn exp004_calibration_rows_reject_obsolete_adjustment_fields() {
        let mut row=serde_json::to_value(example(0)).unwrap();
        row["mention_confidence"]=serde_json::json!(0.25);
        assert!(serde_json::from_value::<CalibrationExample>(row).is_err());
        let config=crate::RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"fixture".into(),4099),crate::OntologyConfig::synthetic());
        let mut fit=Calibration::fit(&[example(0),example(1)],"weights".into(),posterior_policy_sha256(&config),
            CalibrationConfig::default()).unwrap();
        assert!(fit.matches_policy(&config));
        fit.version=2;
        assert!(!fit.matches_policy(&config));
    }
    #[test]
    fn refinement_policy_and_replay_contract_change_calibration_identity() {
        let config=crate::RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"fixture".into(),4099),crate::OntologyConfig::synthetic());
        let identity=posterior_policy_sha256(&config);
        let mut changed=config.clone();
        changed.learned_output_policy="learned_output_heads_v2".into();
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.train.refinement_exploration_probability=0.0;
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.train.refinement_exploration_seed+=1;
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.train.refinement_exploration_seed_contract.push_str("_changed");
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.denoiser.circuit_states+=1;
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.denoiser.circuit_leaf_bound=4.0;
        assert_ne!(posterior_policy_sha256(&changed),identity);
        changed=config.clone();
        changed.train.coupling_loss_weight=0.5;
        assert_ne!(posterior_policy_sha256(&changed),identity);
    }
    #[test]
    fn temperature_recovers_known_value() {
        // logit gap log(9), empirical odds 3 => T=2, independent analytic reference.
        let data = vec![example(0), example(0), example(0), example(1)];
        let cal = Calibration::fit(&data, "model".into(), "0".repeat(64), CalibrationConfig::default()).unwrap();
        assert!((cal.temperatures[0].temperature - 2.0).abs() < 1e-6);
        let p = cal.apply("test", None, CalibrationField::Relation, &[0.9,0.1]).unwrap();
        assert!((p[0] - 0.75).abs() < 1e-8);
    }
    #[test]
    fn equal_mass_ece_brier_hand_reference() {
        let result = metrics(&[vec![0.8,0.2],vec![0.4,0.6],vec![0.7,0.3],vec![0.1,0.9]], &[vec![0],vec![0],vec![1],vec![1]],2).unwrap();
        assert!((result.ece - 0.4).abs() < 1e-12);
        assert!((result.brier - 0.45).abs() < 1e-12);
        assert_eq!(result.bins.iter().map(|b| b.count).collect::<Vec<_>>(),vec![2,2]);
        assert!((result.bins[0].mean_confidence-0.65).abs()<1e-12);
    }
    #[test]
    fn multilabel_uses_uniform_targets_and_set_hits() {
        let result = metrics(&[vec![0.5,0.5,0.0]], &[vec![0,1]], 15).unwrap();
        assert_eq!(result.brier,0.0);
        assert_eq!(result.ece,0.0);
        assert_eq!(result.set_hit_ece,0.5);
        assert_eq!(result.bins[0].accuracy,1.0);
        assert_eq!(result.bins[0].uniform_target_mass,0.5);
    }
    #[test]
    fn rejects_test_and_checked_splits_before_fitting() {
        for split in ["test", "train", "dev"] {
            let mut e = example(0); e.split=split.into();
            assert!(Calibration::fit(&[example(0),e],"model".into(),"0".repeat(64),CalibrationConfig::default()).is_err());
        }
        let mut e=example(0); e.native_validation=false;
        assert!(Calibration::fit(&[e],"model".into(),"0".repeat(64),CalibrationConfig::default()).is_err());
    }
    #[test]
    fn bundle_round_trip_and_model_mismatch() {
        let dir=std::env::temp_dir().join(format!("dre-calibration-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let weights=b"independent calibration fixture weights";
        std::fs::write(dir.join(WEIGHTS_FILE),weights).unwrap();
        let manifest=BundleManifest {format:crate::train::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:1,relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),files:vec![]};
        std::fs::write(dir.join(MANIFEST_FILE),serde_json::to_vec(&manifest).unwrap()).unwrap();
        let rows=vec![example(0),example(1)];
        let cal=Calibration::fit(&rows,sha256_hex(&sha256(weights)),"0".repeat(64),CalibrationConfig::default()).unwrap();
        write_bundle(&dir,&cal,&cal.report(&rows).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(read_bundle(&dir).unwrap().unwrap()).unwrap(),serde_json::to_value(&cal).unwrap());
        let original = std::fs::read(dir.join(CALIBRATION_FILE)).unwrap();
        let mut altered = original.clone(); altered.push(b' ');
        std::fs::write(dir.join(CALIBRATION_FILE),altered).unwrap();
        assert!(read_bundle(&dir).unwrap_err().contains("checksum"));
        std::fs::write(dir.join(CALIBRATION_FILE),original).unwrap();
        std::fs::write(dir.join(WEIGHTS_FILE),b"changed").unwrap();
        assert!(read_bundle(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn exp004_temperature_changes_confidence_not_raw_distribution_or_winner() {
        let probabilities=[0.2,0.8,0.0];
        for temperature in [0.01,1.0,100.0] {
            let calibrated=temperature_scale(&probabilities,temperature).unwrap();
            assert_eq!(argmax(&calibrated),1);
            assert_eq!(calibrated[2],0.0);
            assert_eq!(probabilities,[0.2,0.8,0.0]);
        }
    }
    #[test]
    fn language_fit_requires_enough_correct_and_incorrect_candidates() {
        let mut rows=vec![example(0);200];
        let cal=Calibration::fit(&rows,"model".into(),"0".repeat(64),CalibrationConfig::default()).unwrap();
        assert_eq!(cal.temperatures.len(),1);
        for e in &mut rows[100..] { e.gold_labels=vec![1]; }
        let cal=Calibration::fit(&rows,"model".into(),"0".repeat(64),CalibrationConfig::default()).unwrap();
        assert_eq!(cal.temperatures.len(),2);
        assert!(cal.temperatures.iter().any(|t|t.language.as_deref()==Some("en")));
        assert_eq!(cal.temperature("test",Some("unknown"),CalibrationField::Relation).unwrap(), cal.temperature("test",None,CalibrationField::Relation).unwrap());
    }
    #[test]
    fn exp004_relation_diagnostic_temperature_and_mode_namespace_are_explicit() {
        let mut rows = vec![example(0),example(0),example(0),example(1)];
        for row in &mut rows{row.field=CalibrationField::ProposedRelation;}
        let mut cal=Calibration::fit(&rows,"model".into(),"0".repeat(64),CalibrationConfig::default()).unwrap();
        assert!((cal.apply("test",None,CalibrationField::ProposedRelation,&[0.9,0.1]).unwrap()[1]-0.25).abs()<1e-8);
        assert_eq!(cal.resolve_namespace(None,CalibrationField::ProposedRelation).unwrap(),Some("test"));
        assert_eq!(cal.resolve_namespace(None,CalibrationField::Relation).unwrap(),None);
        let mut second=cal.temperatures[0].clone(); second.namespace="other".into();
        cal.temperatures.push(second);
        assert!(cal.resolve_namespace(None,CalibrationField::ProposedRelation).is_err());
        assert_eq!(cal.resolve_namespace(Some("test"),CalibrationField::ProposedRelation).unwrap(),Some("test"));
    }
    #[test]
    fn scripts_are_measured_from_actual_source_characters() {
        assert_eq!(dominant_script("Αλφα 🙂"),"Grek");
        assert_eq!(dominant_script("مرحبا"),"Arab");
        assert_eq!(dominant_script("🙂 123"),"Zyyy");
        assert_eq!(dominant_script("aα"),"Grek");
    }

    #[test]
    fn exp004_policy_fingerprint_binds_learned_remask_output_rules_and_queries_not_generic_controls() {
        let config=crate::RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"fixture".into(),4099),crate::OntologyConfig::synthetic());
        let hash=posterior_policy_sha256(&config);
        let fit=Calibration::fit(&[example(0),example(1)],"weights".into(),hash.clone(),CalibrationConfig::default()).unwrap();
        assert!(fit.matches_policy(&config));
        let restored:Calibration=serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap();
        assert!(restored.matches_policy(&config));
        let mut changed=config.clone();changed.learned_output_policy.push_str("_different");
        assert!(!restored.matches_policy(&changed));
        changed=config.clone();changed.guidance.energy_step_guidance=true;
        assert!(restored.matches_policy(&changed),"annotation-only generic controls do not change deployment inference");
        changed=config.clone();changed.guidance.constraint_specs[0].rules.clear();
        assert_ne!(posterior_policy_sha256(&changed),hash,"constraint definitions are part of provenance");
        changed=config.clone();changed.denoiser.source_queries.minimum+=1;
        assert!(!restored.matches_policy(&changed));
        changed=config.clone();changed.denoiser.refinement_steps+=1;
        assert!(!restored.matches_policy(&changed));
    }
    #[test]
    fn a5_policy_records_mention_chain_without_changing_a4_payload(){
        let mut a4=crate::RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"fixture".into(),4099),crate::OntologyConfig::synthetic());
        a4.guidance.constraint_specs.clear();
        let legacy=posterior_policy(&a4);
        assert_eq!(legacy["version"],8);
        assert_eq!(legacy["refinement"]["rounds"],8);
        assert!(legacy["encoder"]["backbone"].get("block_configs").is_none());
        assert!(legacy.get("mention_head").is_none());assert!(legacy.get("mentions_first").is_none());
        let mut a5=a4.clone();a5.model=crate::config::A5_MODEL.into();a5.learned_output_policy=crate::config::A5_LEARNED_OUTPUT_POLICY.into();
        a5.denoiser.refinement_steps=10;a5.denoiser.max_refinement_steps=10;
        a5.mentions_first.prior_on=true;a5.mentions_first.schedule_on=true;a5.mentions_first.entity_bank_on=true;
        a5.mentions_first.max_predicted_entities=Some(32);
        let policy=posterior_policy(&a5);
        assert_eq!(policy["version"],10);
        assert_eq!(policy["candidate_policy"],"length_scaled_mentions_first_exp004_a5_20261023");
        assert_eq!(policy["refinement"]["rounds"],10);
        assert_eq!(policy["refinement"]["inference"],"spans1-3_bankfixed_pairs4-10_global_embeddings");
        assert_eq!(policy["mentions_first"]["max_predicted_entities"],32);
        assert_eq!(policy["predicted_entity_selection"],
            "per_document_retained_span_first_then_maximum_head_score_then_earliest_raw_start_end");
        let capped_hash=posterior_policy_sha256(&a5);
        a5.mentions_first.max_predicted_entities=None;
        assert_ne!(capped_hash,posterior_policy_sha256(&a5),"old uncapped calibration cannot be reused");
        a5.mentions_first.max_predicted_entities=Some(32);
        let hash=posterior_policy_sha256(&a5);a5.mentions_first.prior_on=false;
        assert_ne!(hash,posterior_policy_sha256(&a5));
        // Historical A4 policy from commit 7a358e896e453de10d2e94c6fed0deb16821a1bd,
        // using the same tokenizer/ontology defaults and an empty constraint list.
        assert_eq!(posterior_policy_sha256(&a4),"82729ef7d84cff070a46054b22237b92ca946f953b93871beaf33c0718100b2a");
    }

}
