//! Source-anchored annotation overlay (spec §0.1, §6.1).
//!
//! An overlay holds annotation slots attached to one immutable [`SourceText`]. Each slot has four fields —
//! subject, predicate, object, evidence — that are either observed (given and frozen) or masked. A masked field
//! can be resolved, and later revised, only with values that point into the existing source: subject and object
//! select a registered entity (a provided entity or a span-candidate entry), evidence is a list of validated
//! source byte spans, and the predicate is a label of the fixed ontology. Nothing in the overlay holds or
//! produces text; surfaces come only from [`SourceText::slice`].

use std::collections::HashSet;
use std::fmt;

use crate::source::{ByteSpan, SourceText, SpanError};

/// Index of an entity registered in an overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntityRef(usize);

impl EntityRef {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Index of a label in the ontology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PredicateRef(usize);

impl PredicateRef {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Index of an annotation slot in an overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotRef(usize);

impl SlotRef {
    pub fn index(self) -> usize {
        self.0
    }
}

/// Fixed relation label set; `no_relation` marks slots that hold no relation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ontology {
    labels: Vec<String>,
    no_relation: Option<PredicateRef>,
}

impl Ontology {
    /// `labels` must be unique; `no_relation`, when given, must be one of them.
    pub fn new(labels: Vec<String>, no_relation: Option<&str>) -> Result<Self, OverlayError> {
        let mut seen = HashSet::new();
        for label in &labels {
            if !seen.insert(label.as_str()) {
                return Err(OverlayError::DuplicateLabel(label.clone()));
            }
        }
        let no_relation = match no_relation {
            None => None,
            Some(name) => Some(
                labels
                    .iter()
                    .position(|l| l == name)
                    .map(PredicateRef)
                    .ok_or_else(|| OverlayError::UnknownLabel(name.to_owned()))?,
            ),
        };
        Ok(Self { labels, no_relation })
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn label(&self, predicate: PredicateRef) -> &str {
        &self.labels[predicate.0]
    }

    pub fn find(&self, label: &str) -> Option<PredicateRef> {
        self.labels.iter().position(|l| l == label).map(PredicateRef)
    }

    pub fn no_relation(&self) -> Option<PredicateRef> {
        self.no_relation
    }
}

/// State of one annotation field.
#[derive(Clone, Debug, PartialEq)]
pub enum Field<T> {
    /// Given with the input; frozen.
    Observed(T),
    /// Hidden; to be filled from the source.
    Masked,
    /// Was masked; currently filled with this value (may still be revised).
    Resolved(T),
}

impl<T> Field<T> {
    /// Observed or resolved value.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Observed(v) | Self::Resolved(v) => Some(v),
            Self::Masked => None,
        }
    }

    pub fn is_observed(&self) -> bool {
        matches!(self, Self::Observed(_))
    }

    pub fn is_masked(&self) -> bool {
        matches!(self, Self::Masked)
    }

    pub fn is_resolved(&self) -> bool {
        matches!(self, Self::Resolved(_))
    }

    fn of(given: Option<T>) -> Self {
        given.map_or(Self::Masked, Self::Observed)
    }
}

/// Annotation field names (spec §6.1 table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldName {
    Subject,
    Predicate,
    Object,
    Evidence,
}

impl FieldName {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Subject => "subject",
            Self::Predicate => "predicate",
            Self::Object => "object",
            Self::Evidence => "evidence",
        }
    }
}

/// An entity: an id and one or more mention spans in raw source bytes (spec §1.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entity {
    id: String,
    mentions: Vec<ByteSpan>,
}

impl Entity {
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Mention spans in raw source bytes, exactly as supplied.
    pub fn mentions(&self) -> &[ByteSpan] {
        &self.mentions
    }
}

/// Initial slot fields: `Some` = observed, `None` = masked.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotFields {
    pub subject: Option<EntityRef>,
    pub predicate: Option<PredicateRef>,
    pub object: Option<EntityRef>,
    pub evidence: Option<Vec<ByteSpan>>,
}

/// One annotation slot: a directed candidate link over the source.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotationSlot {
    subject: Field<EntityRef>,
    predicate: Field<PredicateRef>,
    object: Field<EntityRef>,
    evidence: Field<Vec<ByteSpan>>,
    confidence: Option<f32>,
}

impl AnnotationSlot {
    pub fn subject(&self) -> &Field<EntityRef> {
        &self.subject
    }

    pub fn predicate(&self) -> &Field<PredicateRef> {
        &self.predicate
    }

    pub fn object(&self) -> &Field<EntityRef> {
        &self.object
    }

    pub fn evidence(&self) -> &Field<Vec<ByteSpan>> {
        &self.evidence
    }

    /// Probability attached to the resolved predicate, if any.
    pub fn confidence(&self) -> Option<f32> {
        self.confidence
    }

    /// Fields that started masked and now hold a value, in §6.1 order.
    pub fn fields_resolved_from_masks(&self) -> Vec<FieldName> {
        let mut fields = Vec::new();
        if self.subject.is_resolved() {
            fields.push(FieldName::Subject);
        }
        if self.predicate.is_resolved() {
            fields.push(FieldName::Predicate);
        }
        if self.object.is_resolved() {
            fields.push(FieldName::Object);
        }
        if self.evidence.is_resolved() {
            fields.push(FieldName::Evidence);
        }
        fields
    }
}

/// Overlay construction or resolution error.
#[derive(Clone, Debug, PartialEq)]
pub enum OverlayError {
    Span(SpanError),
    EmptyMention { entity: String },
    NoMentions { entity: String },
    DuplicateEntity(String),
    DuplicateLabel(String),
    UnknownLabel(String),
    UnknownEntity(usize),
    UnknownPredicate(usize),
    UnknownSlot(usize),
    /// Observed fields are frozen.
    FieldObserved { slot: usize, field: FieldName },
    InvalidConfidence(f32),
}

impl fmt::Display for OverlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Span(e) => write!(f, "{e}"),
            Self::EmptyMention { entity } => write!(f, "entity {entity} has an empty mention span"),
            Self::NoMentions { entity } => write!(f, "entity {entity} has no mention"),
            Self::DuplicateEntity(id) => write!(f, "entity id {id} is registered twice"),
            Self::DuplicateLabel(l) => write!(f, "ontology label {l} appears twice"),
            Self::UnknownLabel(l) => write!(f, "label {l} is not in the ontology"),
            Self::UnknownEntity(i) => write!(f, "entity index {i} is not registered"),
            Self::UnknownPredicate(i) => write!(f, "predicate index {i} is not in the ontology"),
            Self::UnknownSlot(i) => write!(f, "slot index {i} does not exist"),
            Self::FieldObserved { slot, field } => {
                write!(f, "slot {slot}: field {} is observed and cannot change", field.as_str())
            }
            Self::InvalidConfidence(c) => write!(f, "confidence {c} is not in [0, 1]"),
        }
    }
}

impl std::error::Error for OverlayError {}

impl From<SpanError> for OverlayError {
    fn from(e: SpanError) -> Self {
        Self::Span(e)
    }
}

/// Annotation slots over one immutable source.
#[derive(Clone, Debug)]
pub struct AnnotationOverlay {
    source: SourceText,
    ontology: Ontology,
    entities: Vec<Entity>,
    slots: Vec<AnnotationSlot>,
}

impl AnnotationOverlay {
    pub fn new(source: SourceText, ontology: Ontology) -> Self {
        Self { source, ontology, entities: Vec::new(), slots: Vec::new() }
    }

    pub fn source(&self) -> &SourceText {
        &self.source
    }

    pub fn ontology(&self) -> &Ontology {
        &self.ontology
    }

    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    pub fn entity(&self, entity: EntityRef) -> &Entity {
        &self.entities[entity.0]
    }

    pub fn slots(&self) -> &[AnnotationSlot] {
        &self.slots
    }

    pub fn slot(&self, slot: SlotRef) -> &AnnotationSlot {
        &self.slots[slot.0]
    }

    /// Registers an entity (provided entity or span-candidate entry) with non-empty raw mention spans.
    pub fn add_entity(&mut self, id: &str, mentions: &[ByteSpan]) -> Result<EntityRef, OverlayError> {
        if self.entities.iter().any(|e| e.id == id) {
            return Err(OverlayError::DuplicateEntity(id.to_owned()));
        }
        if mentions.is_empty() {
            return Err(OverlayError::NoMentions { entity: id.to_owned() });
        }
        for &span in mentions {
            self.source.check_span(span)?;
            if span.is_empty() {
                return Err(OverlayError::EmptyMention { entity: id.to_owned() });
            }
        }
        self.entities.push(Entity { id: id.to_owned(), mentions: mentions.to_vec() });
        Ok(EntityRef(self.entities.len() - 1))
    }

    /// Adds a slot; `None` fields start masked, `Some` fields are observed and frozen.
    pub fn add_slot(&mut self, fields: SlotFields) -> Result<SlotRef, OverlayError> {
        for entity in [fields.subject, fields.object].into_iter().flatten() {
            self.check_entity(entity)?;
        }
        if let Some(predicate) = fields.predicate {
            self.check_predicate(predicate)?;
        }
        if let Some(evidence) = &fields.evidence {
            self.check_evidence(evidence)?;
        }
        self.slots.push(AnnotationSlot {
            subject: Field::of(fields.subject),
            predicate: Field::of(fields.predicate),
            object: Field::of(fields.object),
            evidence: Field::of(fields.evidence),
            confidence: None,
        });
        Ok(SlotRef(self.slots.len() - 1))
    }

    /// Fills (or revises) a masked subject pointer with a registered entity.
    pub fn resolve_subject(&mut self, slot: SlotRef, entity: EntityRef) -> Result<(), OverlayError> {
        self.check_entity(entity)?;
        let field = &mut self.slot_mut(slot)?.subject;
        Self::fill(field, entity, slot, FieldName::Subject)
    }

    /// Fills (or revises) a masked object pointer with a registered entity.
    pub fn resolve_object(&mut self, slot: SlotRef, entity: EntityRef) -> Result<(), OverlayError> {
        self.check_entity(entity)?;
        let field = &mut self.slot_mut(slot)?.object;
        Self::fill(field, entity, slot, FieldName::Object)
    }

    /// Fills (or revises) a masked predicate with an ontology label and its probability.
    pub fn resolve_predicate(
        &mut self,
        slot: SlotRef,
        predicate: PredicateRef,
        confidence: f32,
    ) -> Result<(), OverlayError> {
        self.check_predicate(predicate)?;
        if !(0.0..=1.0).contains(&confidence) {
            return Err(OverlayError::InvalidConfidence(confidence));
        }
        let target = self.slot_mut(slot)?;
        Self::fill(&mut target.predicate, predicate, slot, FieldName::Predicate)?;
        target.confidence = Some(confidence);
        Ok(())
    }

    /// Fills (or revises) masked evidence with source spans.
    pub fn resolve_evidence(&mut self, slot: SlotRef, evidence: Vec<ByteSpan>) -> Result<(), OverlayError> {
        self.check_evidence(&evidence)?;
        let field = &mut self.slot_mut(slot)?.evidence;
        Self::fill(field, evidence, slot, FieldName::Evidence)
    }

    fn fill<T>(field: &mut Field<T>, value: T, slot: SlotRef, name: FieldName) -> Result<(), OverlayError> {
        if field.is_observed() {
            return Err(OverlayError::FieldObserved { slot: slot.0, field: name });
        }
        *field = Field::Resolved(value);
        Ok(())
    }

    fn slot_mut(&mut self, slot: SlotRef) -> Result<&mut AnnotationSlot, OverlayError> {
        self.slots.get_mut(slot.0).ok_or(OverlayError::UnknownSlot(slot.0))
    }

    fn check_entity(&self, entity: EntityRef) -> Result<(), OverlayError> {
        if entity.0 < self.entities.len() { Ok(()) } else { Err(OverlayError::UnknownEntity(entity.0)) }
    }

    fn check_predicate(&self, predicate: PredicateRef) -> Result<(), OverlayError> {
        if predicate.0 < self.ontology.len() { Ok(()) } else { Err(OverlayError::UnknownPredicate(predicate.0)) }
    }

    fn check_evidence(&self, evidence: &[ByteSpan]) -> Result<(), OverlayError> {
        for &span in evidence {
            self.source.check_span(span)?;
        }
        Ok(())
    }
}
