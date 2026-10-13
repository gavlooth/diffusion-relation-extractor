//! §9 output JSON, built only from ids, labels, probabilities and raw byte offsets.
//!
//! No field carries text taken from the model; a reader recovers surfaces by slicing the original UTF-8 bytes
//! with the offsets. `source_text_unchanged` is computed by hashing the caller's raw bytes against the snapshot.

use std::fmt;

use serde::Serialize;

use crate::annotation::{AnnotationOverlay, FieldName};
use crate::source::{ByteSpan, SpanError};

/// One entity in the output.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EntityOutput {
    pub id: String,
    /// First mention, in raw source bytes.
    pub span: ByteSpan,
    /// All mentions when there is more than one (spec §1.3); omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mentions: Option<Vec<ByteSpan>>,
}

/// One relation in the output.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RelationOutput {
    pub subject_entity_id: String,
    pub predicate_id: String,
    pub object_entity_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    pub evidence: Vec<ByteSpan>,
    pub fields_resolved_from_masks: Vec<&'static str>,
}

/// The §9 document.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExtractionOutput {
    pub source_id: String,
    pub source_text_unchanged: bool,
    pub entities: Vec<EntityOutput>,
    pub relations: Vec<RelationOutput>,
}

impl ExtractionOutput {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("output holds only strings, numbers and booleans")
    }
}

/// The overlay cannot be written out yet.
#[derive(Clone, Debug, PartialEq)]
pub enum OutputError {
    /// A masked field has no value.
    Unresolved { slot: usize, field: FieldName },
    /// A stored span no longer slices the source.
    Span(SpanError),
}

impl fmt::Display for OutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unresolved { slot, field } => write!(f, "slot {slot}: field {} is still masked", field.as_str()),
            Self::Span(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for OutputError {}

impl AnnotationOverlay {
    /// Builds the §9 output. Every field of every slot must be observed or resolved; slots whose predicate is the
    /// ontology's no-relation label are left out. `text_raw` is the caller's original input; it is hashed and
    /// compared with the snapshot to fill `source_text_unchanged`.
    pub fn to_output(&self, source_id: &str, text_raw: &[u8]) -> Result<ExtractionOutput, OutputError> {
        let source = self.source();
        let mut entities = Vec::with_capacity(self.entities().len());
        for entity in self.entities() {
            for &span in entity.mentions() {
                source.check_span(span).map_err(OutputError::Span)?;
            }
            let mentions = entity.mentions();
            entities.push(EntityOutput {
                id: entity.id().to_owned(),
                span: mentions[0],
                mentions: (mentions.len() > 1).then(|| mentions.to_vec()),
            });
        }
        let mut relations = Vec::new();
        for (index, slot) in self.slots().iter().enumerate() {
            let missing = |field| OutputError::Unresolved { slot: index, field };
            let subject = *slot.subject().value().ok_or_else(|| missing(FieldName::Subject))?;
            let predicate = *slot.predicate().value().ok_or_else(|| missing(FieldName::Predicate))?;
            let object = *slot.object().value().ok_or_else(|| missing(FieldName::Object))?;
            let evidence = slot.evidence().value().ok_or_else(|| missing(FieldName::Evidence))?;
            if Some(predicate) == self.ontology().no_relation() {
                continue;
            }
            for &span in evidence {
                source.check_span(span).map_err(OutputError::Span)?;
            }
            relations.push(RelationOutput {
                subject_entity_id: self.entity(subject).id().to_owned(),
                predicate_id: self.ontology().label(predicate).to_owned(),
                object_entity_id: self.entity(object).id().to_owned(),
                confidence: slot.confidence(),
                evidence: evidence.clone(),
                fields_resolved_from_masks: slot.fields_resolved_from_masks().into_iter().map(FieldName::as_str).collect(),
            });
        }
        Ok(ExtractionOutput {
            source_id: source_id.to_owned(),
            source_text_unchanged: source.matches(text_raw),
            entities,
            relations,
        })
    }
}
