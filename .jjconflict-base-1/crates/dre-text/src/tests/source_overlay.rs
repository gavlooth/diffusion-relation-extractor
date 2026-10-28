//! `source_overlay`: the §0.1 `Alice founded Acme.` example (spec §0.1, §6.1, §9, §15.1.1).

use serde_json::{Value, json};

use super::span;
use crate::annotation::{AnnotationOverlay, Field, FieldName, Ontology, OverlayError, SlotFields};
use crate::output::OutputError;
use crate::source::{SourceText, SpanError};

const TEXT: &str = "Alice founded Acme.";

fn ontology() -> Ontology {
    Ontology::new(
        vec!["NO_RELATION".to_owned(), "FOUNDED".to_owned(), "EMPLOYED_BY".to_owned()],
        Some("NO_RELATION"),
    )
    .unwrap()
}

/// All four fields masked; resolved only by pointing into the existing source.
#[test]
fn source_overlay_all_fields_masked() {
    let text_raw = TEXT.as_bytes().to_vec();
    let source = SourceText::from_bytes(&text_raw).unwrap();
    let mut overlay = AnnotationOverlay::new(source.clone(), ontology());
    // Span-candidate entries: the only values a masked subject/object pointer can take.
    let alice = overlay.add_entity("e1", &[span(0, 5)]).unwrap();
    let acme = overlay.add_entity("e2", &[span(14, 18)]).unwrap();
    let slot = overlay.add_slot(SlotFields::default()).unwrap();

    let s = overlay.slot(slot);
    assert!(s.subject().is_masked() && s.predicate().is_masked() && s.object().is_masked() && s.evidence().is_masked());
    assert_eq!(
        overlay.to_output("doc-001", &text_raw),
        Err(OutputError::Unresolved { slot: 0, field: FieldName::Subject })
    );

    // Pointers outside the source or inside a character are refused.
    assert!(matches!(overlay.add_entity("bad", &[span(14, 40)]), Err(OverlayError::Span(SpanError::OutOfRange { .. }))));
    assert!(matches!(overlay.add_entity("empty", &[span(3, 3)]), Err(OverlayError::EmptyMention { .. })));
    assert!(matches!(overlay.resolve_evidence(slot, vec![span(6, 20)]), Err(OverlayError::Span(_))));

    let founded = overlay.ontology().find("FOUNDED").unwrap();
    let employed = overlay.ontology().find("EMPLOYED_BY").unwrap();
    overlay.resolve_subject(slot, alice).unwrap();
    overlay.resolve_object(slot, acme).unwrap();
    // Masked fields stay revisable.
    overlay.resolve_predicate(slot, employed, 0.40).unwrap();
    overlay.resolve_predicate(slot, founded, 0.91).unwrap();
    overlay.resolve_evidence(slot, vec![span(6, 13)]).unwrap();
    assert!(matches!(overlay.resolve_predicate(slot, founded, 1.5), Err(OverlayError::InvalidConfidence(_))));

    // Exact substring reconstruction, only by slicing the immutable source.
    let s = overlay.slot(slot);
    let subject = overlay.entity(*s.subject().value().unwrap());
    let object = overlay.entity(*s.object().value().unwrap());
    assert_eq!(source.slice(subject.mentions()[0]).unwrap(), "Alice");
    assert_eq!(source.slice(object.mentions()[0]).unwrap(), "Acme");
    assert_eq!(source.slice(s.evidence().value().unwrap()[0]).unwrap(), "founded");
    assert_eq!(overlay.ontology().label(*s.predicate().value().unwrap()), "FOUNDED");

    let output = overlay.to_output("doc-001", &text_raw).unwrap();
    let expected = json!({
        "source_id": "doc-001",
        "source_text_unchanged": true,
        "calibration_status": "uncalibrated_missing",
        "entities": [
            {"id": "e1", "span": {"start_byte": 0, "end_byte": 5}},
            {"id": "e2", "span": {"start_byte": 14, "end_byte": 18}}
        ],
        "relations": [{
            "subject_entity_id": "e1",
            "predicate_id": "FOUNDED",
            "object_entity_id": "e2",
            "subject_span":{"start_byte":0,"end_byte":5},
            "object_span":{"start_byte":14,"end_byte":18},
            "raw_score": 0.91,
            "evidence": [{"start_byte": 6, "end_byte": 13}],
            "fields_resolved_from_masks": ["subject", "predicate", "object", "evidence"]
        }]
    });
    assert_eq!(serde_json::from_str::<Value>(&output.to_json()).unwrap(), expected);

    // Source bytes and snapshot unchanged; a different input is reported, not hidden.
    assert_eq!(text_raw, TEXT.as_bytes());
    assert_eq!(overlay.source().as_bytes(), TEXT.as_bytes());
    assert!(overlay.source().is_intact());
    let changed = overlay.to_output("doc-001", b"Alice founded Acme!").unwrap();
    assert!(!changed.source_text_unchanged);
}

/// Provided-entity mode: observed subject/object pointers are frozen and bitwise unchanged.
#[test]
fn source_overlay_provided_entities() {
    let text_raw = TEXT.as_bytes();
    let mut overlay = AnnotationOverlay::new(SourceText::new(TEXT), ontology());
    let alice = overlay.add_entity("e1", &[span(0, 5)]).unwrap();
    let acme = overlay.add_entity("e2", &[span(14, 18)]).unwrap();
    let slot = overlay
        .add_slot(SlotFields { subject: Some(alice), object: Some(acme), ..SlotFields::default() })
        .unwrap();
    // The reverse direction is its own slot and ends as NO_RELATION.
    let reverse = overlay
        .add_slot(SlotFields { subject: Some(acme), object: Some(alice), ..SlotFields::default() })
        .unwrap();

    let subject_before = overlay.slot(slot).subject().clone();
    let object_before = overlay.slot(slot).object().clone();
    let entities_before = overlay.entities().to_vec();
    assert_eq!(subject_before, Field::Observed(alice));

    let founded = overlay.ontology().find("FOUNDED").unwrap();
    let employed = overlay.ontology().find("EMPLOYED_BY").unwrap();
    let no_relation = overlay.ontology().no_relation().unwrap();
    // A few refinement steps that revise only masked fields.
    for (step, (predicate, confidence)) in [(employed, 0.3), (founded, 0.7), (founded, 0.91)].into_iter().enumerate() {
        overlay.resolve_predicate(slot, predicate, confidence).unwrap();
        overlay.resolve_evidence(slot, vec![span(6, 13 - (2 - step))]).unwrap();
        overlay.resolve_predicate(reverse, no_relation, 0.8).unwrap();
        overlay.resolve_evidence(reverse, Vec::new()).unwrap();
        assert_eq!(
            overlay.resolve_subject(slot, acme),
            Err(OverlayError::FieldObserved { slot: 0, field: FieldName::Subject })
        );
        assert_eq!(
            overlay.resolve_object(slot, alice),
            Err(OverlayError::FieldObserved { slot: 0, field: FieldName::Object })
        );
        assert_eq!(overlay.slot(slot).subject(), &subject_before);
        assert_eq!(overlay.slot(slot).object(), &object_before);
        assert_eq!(overlay.entities(), &entities_before[..]);
    }

    let output = overlay.to_output("doc-001", text_raw).unwrap();
    let expected = json!({
        "source_id": "doc-001",
        "source_text_unchanged": true,
        "calibration_status": "uncalibrated_missing",
        "entities": [
            {"id": "e1", "span": {"start_byte": 0, "end_byte": 5}},
            {"id": "e2", "span": {"start_byte": 14, "end_byte": 18}}
        ],
        "relations": [{
            "subject_entity_id": "e1",
            "predicate_id": "FOUNDED",
            "object_entity_id": "e2",
            "subject_span":{"start_byte":0,"end_byte":5},
            "object_span":{"start_byte":14,"end_byte":18},
            "raw_score": 0.91,
            "evidence": [{"start_byte": 6, "end_byte": 13}],
            "fields_resolved_from_masks": ["predicate", "evidence"]
        }]
    });
    assert_eq!(serde_json::from_str::<Value>(&output.to_json()).unwrap(), expected);
}

/// Multi-byte and right-to-left sources: offsets are raw UTF-8 bytes in logical order; several mentions per entity.
#[test]
fn source_overlay_multibyte_mentions() {
    let text = "דוד ייסד את Acme. דוד גר בחיפה.";
    let source = SourceText::new(text);
    let mut overlay = AnnotationOverlay::new(source.clone(), ontology());
    let first = text.find("דוד").unwrap();
    let second = text.rfind("דוד").unwrap();
    let david = overlay.add_entity("e1", &[span(first, first + "דוד".len()), span(second, second + "דוד".len())]).unwrap();
    let acme_start = text.find("Acme").unwrap();
    let acme = overlay.add_entity("e2", &[span(acme_start, acme_start + 4)]).unwrap();
    // Offset 1 is inside the two-byte letter ד.
    assert!(matches!(
        overlay.add_entity("bad", &[span(1, 6)]),
        Err(OverlayError::Span(SpanError::NotCharBoundary { offset: 1, .. }))
    ));
    let founded = overlay.ontology().find("FOUNDED").unwrap();
    let evidence = span(text.find("ייסד").unwrap(), text.find("ייסד").unwrap() + "ייסד".len());
    overlay
        .add_slot(SlotFields {
            subject: Some(david),
            predicate: Some(founded),
            object: Some(acme),
            evidence: Some(vec![evidence]),
        })
        .unwrap();
    let output = overlay.to_output("doc-he", text.as_bytes()).unwrap();
    assert!(output.source_text_unchanged);
    assert_eq!(output.entities[0].mentions.as_ref().unwrap().len(), 2);
    for mention in output.entities[0].mentions.as_ref().unwrap() {
        assert_eq!(source.slice(*mention).unwrap(), "דוד");
    }
    assert_eq!(source.slice(output.relations[0].evidence[0]).unwrap(), "ייסד");
    assert!(output.relations[0].fields_resolved_from_masks.is_empty());
    assert_eq!(output.relations[0].confidence, None);
}
