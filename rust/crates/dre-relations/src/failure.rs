//! What a failed training batch's error is about. The code that raises the error writes the kind
//! into its text as a fixed leading tag (`FailureKind::error`), and the training loop reads the kind
//! back with `FailureKind::of`, so the loop compares kinds, never message texts.
use std::fmt::Display;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    /// The alignment draw placed fewer labelled facts than a partial document has (review D17).
    DroppedFact,
    /// One document's backward draw refused its own inputs or state.
    DocumentDraw,
    /// The packer left a document without a slot.
    Packing,
    /// The dry-run hook's failure (`DRE_FAIL_FIRST_BATCH_AT_STEP`).
    Injected,
    /// Anything else: a non-finite update or a fault not tied to one document.
    Other,
}

impl FailureKind {
    const TAGGED: [FailureKind; 4] = [FailureKind::DroppedFact, FailureKind::DocumentDraw, FailureKind::Packing, FailureKind::Injected];

    fn tag(self) -> &'static str {
        match self {
            FailureKind::DroppedFact => "[dropped_fact] ",
            FailureKind::DocumentDraw => "[document_draw] ",
            FailureKind::Packing => "[packing] ",
            FailureKind::Injected => "[injected] ",
            FailureKind::Other => "",
        }
    }

    /// The error text of this kind.
    pub fn error(self, message: impl Display) -> String { format!("{}{message}", self.tag()) }

    /// The kind an error text was raised with; `Other` for an untagged text.
    pub fn of(error: &str) -> Self {
        Self::TAGGED.into_iter().find(|kind| error.starts_with(kind.tag())).unwrap_or(FailureKind::Other)
    }

    /// A failure of one document of the batch, which says nothing about the model's state.
    pub fn names_one_document(self) -> bool {
        matches!(self, FailureKind::DroppedFact | FailureKind::DocumentDraw | FailureKind::Packing)
    }
}

#[cfg(test)]
#[test]
fn each_kind_reads_back_from_its_error_text() {
    for kind in [FailureKind::DroppedFact, FailureKind::DocumentDraw, FailureKind::Packing, FailureKind::Injected, FailureKind::Other] {
        assert_eq!(FailureKind::of(&kind.error("document 1071550: x")), kind);
    }
    assert_eq!(FailureKind::of("document 3 [packing] elsewhere"), FailureKind::Other);
}
