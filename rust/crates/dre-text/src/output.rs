//! §9 output JSON, built only from ids, labels, probabilities and raw byte offsets.
//!
//! No field carries text taken from the model; a reader recovers surfaces by slicing the original UTF-8 bytes
//! with the offsets. `source_text_unchanged` is computed by hashing the caller's raw bytes against the snapshot.

use serde::Serialize;

use crate::source::ByteSpan;

/// One entity in the output.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EntityOutput {
    pub id: String,
    /// First mention, in raw source bytes.
    pub span: ByteSpan,
    /// All mentions when there is more than one (spec §1.3); omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mentions: Option<Vec<ByteSpan>>,
    /// Calibrated span probability in proposed-entity mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_score: Option<f32>,
}

/// One relation in the output.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RelationOutput {
    pub subject_entity_id: String,
    pub predicate_id: String,
    pub object_entity_id: String,
    /// The actual mention intervals used for this fact, independently of entity grouping.
    pub subject_span:ByteSpan,
    pub object_span:ByteSpan,
    /// Raw learned fact-correctness probability, never a relation temperature.
    #[serde(skip_serializing_if="Option::is_none")]
    pub fact_probability:Option<f32>,
    /// Validation-calibrated probability. Absent until an extraction calibration is applied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Model probability before post-hoc calibration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_score: Option<f32>,
    pub evidence: Vec<ByteSpan>,
    pub fields_resolved_from_masks: Vec<&'static str>,
}

/// Exact-solver diagnostics. A fallback is an independent Level-1 decision, not an exact result.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConstraintComponentOutput {
    pub slots: Vec<usize>,
    pub status: String,
    pub assignments: usize,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ConstraintOutput {
    pub namespace: String,
    pub fallback: bool,
    pub components: Vec<ConstraintComponentOutput>,
}

/// The §9 document.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExtractionOutput {
    pub source_id: String,
    pub source_text_unchanged: bool,
    /// Confidence provenance is explicit even when all confidence fields are absent.
    pub calibration_status: String,
    pub entities: Vec<EntityOutput>,
    pub relations: Vec<RelationOutput>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<ConstraintOutput>,
}

impl ExtractionOutput {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("output holds only strings, numbers and booleans")
    }
}
