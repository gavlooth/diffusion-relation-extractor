//! Validation-only post-hoc temperatures and set-aware reliability metrics (spec §1.3, §9–10).
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use dre_text::source::{sha256, sha256_hex};
use crate::train::checkpoint_bundle::{BundleManifest, FileChecksum, MANIFEST_FILE, WEIGHTS_FILE};

pub const CALIBRATION_FILE: &str = "calibration.json";
pub const REPORT_FILE: &str = "calibration_report.json";

/// Fingerprint the complete posterior policy, not only the model bytes. The version also binds
/// non-configurable inference conventions (all ordered pairs and deterministic reranking).
pub fn posterior_policy_sha256(config:&crate::RelationExtractorConfig)->String {
    let schedule=config.schedule();
    let refinement=match config.refinement_policy() {
        dre_relations::RefinementPolicy::Fixed=>serde_json::json!({"mode":"fixed"}),
        dre_relations::RefinementPolicy::Adaptive(c)=>serde_json::json!({"mode":"adaptive",
            "eta_min":c.eta_min,"eta_max":c.eta_max,"visibility_min":c.visibility_min,"visibility_max":c.visibility_max,
            "change_epsilon":c.change_epsilon,"stable_steps":c.stable_steps,"minimum_steps":c.minimum_steps,
            "stop_margin":c.stop_margin,"margin_change_epsilon":c.margin_change_epsilon,"regret_drop":c.regret_drop}),
    };
    let definitions=serde_json::to_vec(&config.guidance.constraint_specs).expect("constraint definitions serialize");
    let policy=serde_json::json!({"version":1,"candidate_policy":"all_ordered_pairs",
        "refinement":refinement,"schedule":{"steps":schedule.steps,"eta":schedule.eta,"temperature":schedule.temperature,"slot_chunk":schedule.slot_chunk},
        "guidance":config.guidance,"constraint_definitions_sha256":sha256_hex(&sha256(&definitions)),
        "proposal_policy":config.span_proposer,"ontology":config.ontology,
        "text":config.text,"encoder":config.encoder,"pairs":config.pairs,"denoiser":config.denoiser,"energy":config.energy,
        "rerank_rng_seed":config.train.sampling_seed});
    sha256_hex(&sha256(&serde_json::to_vec(&policy).expect("posterior policy serializes")))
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
pub enum CalibrationField { Relation, ProposedRelation, MaskedRelation, Pointer, Span }

/// One *rated* candidate. Unknown pairs must never be supplied as negatives.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// Product of subject/object mention confidences; absent for provided entities.
    pub mention_confidence: Option<f64>,
    pub no_relation: Option<usize>,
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
    if example.mention_confidence.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        || example.no_relation.is_some_and(|i| i >= p.len())
        || (example.mention_confidence.is_some() && example.no_relation.is_none()) {
        return Err("mention confidence needs a valid NO_RELATION index and probability".into());
    }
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

/// Propagate mention uncertainty into relation calibration without changing the model state.
pub fn mention_adjusted(probabilities: &[f64], confidence: Option<f64>, no_relation: Option<usize>) -> Result<Vec<f64>> {
    validate_distribution(probabilities)?;
    let sum: f64 = probabilities.iter().sum();
    let mut p: Vec<_> = probabilities.iter().map(|p| p / sum).collect();
    if let Some(confidence) = confidence {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) { return Err("invalid mention confidence".into()); }
        let none = no_relation.filter(|&i| i < p.len()).ok_or("mention confidence requires NO_RELATION")?;
        for (i, value) in p.iter_mut().enumerate() { if i != none { *value *= confidence; } }
        p[none] = (1.0 - p.iter().enumerate().filter(|(i, _)| *i != none).map(|(_, v)| v).sum::<f64>()).max(0.0);
    }
    Ok(p)
}
fn argmax(p: &[f64]) -> usize {
    p.iter().enumerate().max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i))).unwrap().0
}
fn nll(p: &[f64], gold: &[usize]) -> f64 {
    -gold.iter().map(|&i| p[i].max(1e-300).ln()).sum::<f64>() / gold.len() as f64
}
fn adjusted(example: &CalibrationExample) -> Result<Vec<f64>> {
    mention_adjusted(&example.probabilities, example.mention_confidence, example.no_relation)
}

fn fit_temperature(examples: &[&CalibrationExample]) -> Result<(f64, f64, f64)> {
    let data: Vec<_> = examples.iter().map(|e| adjusted(e).map(|p| {
        let max = p.iter().copied().fold(0.0, f64::max).ln();
        (p.iter().map(|p| p.ln() - max).collect::<Vec<_>>(), &e.gold_labels)
    })).collect::<Result<_>>()?;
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
        Ok(Self { version: 2, model_sha256, posterior_policy_sha256, fit_split: "native_validation".into(), config, temperatures })
    }

    pub fn matches_policy(&self,config:&crate::RelationExtractorConfig)->bool {
        self.posterior_policy_sha256==posterior_policy_sha256(config)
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
        probabilities: &[f64], mention_confidence: Option<f64>, no_relation: Option<usize>) -> Result<Vec<f64>> {
        temperature_scale(&mention_adjusted(probabilities, mention_confidence, no_relation)?, self.temperature(namespace, language, field)?)
    }

    pub fn report(&self, examples: &[CalibrationExample]) -> Result<CalibrationReport> {
        let compare = |rows: &[&CalibrationExample]| -> Result<MetricComparison> {
            let raw: Vec<_> = rows.iter().map(|e| e.probabilities.clone()).collect();
            let calibrated: Vec<_> = rows.iter().map(|e| self.apply(&e.namespace, Some(&e.language), e.field, &e.probabilities, e.mention_confidence, e.no_relation)).collect::<Result<_>>()?;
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
    if calibration.version != 2 || calibration.fit_split != "native_validation" || calibration.model_sha256 != model_hash
        || calibration.posterior_policy_sha256.len()!=64 || calibration.temperatures.is_empty() || calibration.config.bins == 0
        || calibration.temperatures.iter().any(|t| !t.temperature.is_finite() || !(0.01..=100.0).contains(&t.temperature) || t.candidates == 0) {
        return Err("invalid or stale calibration metadata".into());
    }
    Ok(Some(calibration))
}

/// Binary span confidence can use the same categorical fitter with [1-p, p].
pub fn calibrate_binary(calibration: &Calibration, namespace: &str, language: Option<&str>, field: CalibrationField, probability: f64) -> Result<f64> {
    Ok(calibration.apply(namespace, language, field, &[1.0 - probability, probability], None, None)?[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example(label: usize) -> CalibrationExample {
        CalibrationExample { split: "validation".into(), native_validation: true, namespace: "test".into(), language: "en".into(), script: "Latn".into(), source: "test".into(), field: CalibrationField::Relation,
            probabilities: vec![0.9, 0.1], gold_labels: vec![label], mention_confidence: None, no_relation: Some(1) }
    }
    #[test]
    fn temperature_recovers_known_value() {
        // logit gap log(9), empirical odds 3 => T=2, independent analytic reference.
        let data = vec![example(0), example(0), example(0), example(1)];
        let cal = Calibration::fit(&data, "model".into(), "0".repeat(64), CalibrationConfig::default()).unwrap();
        assert!((cal.temperatures[0].temperature - 2.0).abs() < 1e-6);
        let p = cal.apply("test", None, CalibrationField::Relation, &[0.9,0.1], None,None).unwrap();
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
            assert!(Calibration::fit(&[example(0),e],"model".into(),"0".repeat(64),CalibrationConfig::default()).unwrap_err().contains("rejects"));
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
        let manifest=BundleManifest { format:crate::train::checkpoint_bundle::BUNDLE_FORMAT.into(),phase:2,optimizer_steps:1,self_conditioning_converged_at:None,relation_prior:"uniform".into(),ablation_switches:BTreeMap::new(),files:vec![] };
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
    fn mention_uncertainty_reaches_relation_distribution() {
        let p=mention_adjusted(&[0.2,0.8],Some(0.25),Some(0)).unwrap();
        assert!((p[0]-0.8).abs()<1e-12 && (p[1]-0.2).abs()<1e-12);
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
    fn binary_temperature_and_namespace_selection_are_explicit() {
        let mut rows = vec![example(0),example(0),example(0),example(1)];
        for row in &mut rows { row.field=CalibrationField::Span; }
        let mut cal=Calibration::fit(&rows,"model".into(),"0".repeat(64),CalibrationConfig::default()).unwrap();
        assert!((calibrate_binary(&cal,"test",None,CalibrationField::Span,0.1).unwrap()-0.25).abs()<1e-8);
        assert_eq!(cal.resolve_namespace(None,CalibrationField::Span).unwrap(),Some("test"));
        assert_eq!(cal.resolve_namespace(None,CalibrationField::Pointer).unwrap(),None);
        let mut second=cal.temperatures[0].clone(); second.namespace="other".into();
        cal.temperatures.push(second);
        assert!(cal.resolve_namespace(None,CalibrationField::Span).is_err());
        assert_eq!(cal.resolve_namespace(Some("test"),CalibrationField::Span).unwrap(),Some("test"));
    }
    #[test]
    fn scripts_are_measured_from_actual_source_characters() {
        assert_eq!(dominant_script("Αλφα 🙂"),"Grek");
        assert_eq!(dominant_script("مرحبا"),"Arab");
        assert_eq!(dominant_script("🙂 123"),"Zyyy");
        assert_eq!(dominant_script("aα"),"Grek");
    }

    #[test]
    fn posterior_policy_fingerprint_binds_refinement_guidance_constraints_and_proposals() {
        let config=crate::RelationExtractorConfig::for_tokenizer(
            crate::TextConfig::new("fixture.model".into(),"fixture".into(),4099),crate::OntologyConfig::synthetic());
        let hash=posterior_policy_sha256(&config);
        let fit=Calibration::fit(&[example(0),example(1)],"weights".into(),hash.clone(),CalibrationConfig::default()).unwrap();
        assert!(fit.matches_policy(&config));
        let restored:Calibration=serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap();
        assert!(restored.matches_policy(&config));
        let mut changed=config.clone();changed.train.adaptive_refinement=!changed.train.adaptive_refinement;
        assert!(!restored.matches_policy(&changed));
        changed=config.clone();changed.guidance.energy_step_guidance=true;
        assert!(!restored.matches_policy(&changed));
        changed=config.clone();changed.guidance.constraint_specs[0].rules.clear();
        assert_ne!(posterior_policy_sha256(&changed),hash,"constraint definitions are part of provenance");
        changed=config.clone();changed.span_proposer.max_spans+=1;
        assert!(!restored.matches_policy(&changed));
        changed=config.clone();changed.denoiser.refinement_steps+=1;
        assert!(!restored.matches_policy(&changed));
    }
}
