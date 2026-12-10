//! Relation precision/recall/F1 excluding `NO_RELATION` (spec §10), overall and per language, on the true
//! class prior of the evaluated split; evidence-span exact match on correctly labeled relations.

use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    pub true_positive: usize,
    pub false_positive: usize,
    pub false_negative: usize,
}

impl Counts {
    /// Adds one slot: `predicted` and `gold` labels; `NO_RELATION` is never a positive.
    pub fn add(&mut self, predicted: usize, gold: usize, no_relation: usize) {
        if predicted != no_relation && predicted == gold {
            self.true_positive += 1;
            return;
        }
        if predicted != no_relation {
            self.false_positive += 1;
        }
        if gold != no_relation {
            self.false_negative += 1;
        }
    }

    pub fn precision(&self) -> f64 {
        ratio(self.true_positive, self.true_positive + self.false_positive)
    }

    pub fn recall(&self) -> f64 {
        ratio(self.true_positive, self.true_positive + self.false_negative)
    }

    pub fn f1(&self) -> f64 {
        ratio(2 * self.true_positive, 2 * self.true_positive + self.false_positive + self.false_negative)
    }
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 { 0.0 } else { numerator as f64 / denominator as f64 }
}

/// Micro counts overall and per language slice.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RelationMetrics {
    pub overall: Counts,
    pub per_language: BTreeMap<String, Counts>,
    /// Correctly labeled relations whose predicted evidence equals the gold evidence token span, and the number
    /// of correctly labeled relations with gold evidence (denoiser only; the baseline head has no evidence).
    pub evidence_exact: usize,
    pub evidence_total: usize,
    pub slots: usize,
}

impl RelationMetrics {
    pub fn add(&mut self, language: &str, predicted: usize, gold: usize, no_relation: usize) {
        self.slots += 1;
        self.overall.add(predicted, gold, no_relation);
        self.per_language.entry(language.to_string()).or_default().add(predicted, gold, no_relation);
    }

    pub fn summary(&self) -> String {
        let per_language: Vec<String> =
            self.per_language.iter().map(|(language, counts)| format!("{language}={:.3}", counts.f1())).collect();
        let evidence = if self.evidence_total > 0 {
            format!(" evidence_exact={}/{}", self.evidence_exact, self.evidence_total)
        } else {
            String::new()
        };
        format!(
            "P={:.3} R={:.3} F1={:.3} (tp={} fp={} fn={}, {} slots) per-language F1: {}{}",
            self.overall.precision(),
            self.overall.recall(),
            self.overall.f1(),
            self.overall.true_positive,
            self.overall.false_positive,
            self.overall.false_negative,
            self.slots,
            per_language.join(" "),
            evidence
        )
    }
}
