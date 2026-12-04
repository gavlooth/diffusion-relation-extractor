//! Fixed relation label set (spec §6.1).

use std::collections::HashSet;
use std::fmt;

/// Index of a label in the ontology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PredicateRef(usize);

impl PredicateRef {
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
    pub fn new(labels: Vec<String>, no_relation: Option<&str>) -> Result<Self, OntologyError> {
        let mut seen = HashSet::new();
        for label in &labels {
            if !seen.insert(label.as_str()) {
                return Err(OntologyError::DuplicateLabel(label.clone()));
            }
        }
        let no_relation = match no_relation {
            None => None,
            Some(name) => Some(
                labels
                    .iter()
                    .position(|l| l == name)
                    .map(PredicateRef)
                    .ok_or_else(|| OntologyError::UnknownLabel(name.to_owned()))?,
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

/// Ontology construction error.
#[derive(Clone, Debug, PartialEq)]
pub enum OntologyError {
    DuplicateLabel(String),
    UnknownLabel(String),
}

impl fmt::Display for OntologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateLabel(l) => write!(f, "ontology label {l} appears twice"),
            Self::UnknownLabel(l) => write!(f, "label {l} is not in the ontology"),
        }
    }
}

impl std::error::Error for OntologyError {}
