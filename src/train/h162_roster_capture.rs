//! Test 0 captures the replay targets before the attached content forward.
use serde::Deserialize;
use serde_json::{Value, json};

use super::source_training::RosterObservation;

const TEMPLATE: &str = include_str!("../../crates/dre-relations/src/h162_test0/rosters.json");

#[derive(Deserialize)]
struct Archive {
    cases: Vec<ArchivedCase>,
}

#[derive(Deserialize)]
struct ArchivedCase {
    id: String,
    #[cfg(feature = "cuda")]
    archive: String,
    #[cfg(feature = "cuda")]
    pre_update_step: usize,
    #[cfg(feature = "cuda")]
    batch_sha256: String,
    physical_shape: PackedShape,
    unpacked_shape: UnpackedShape,
    byte_classes: usize,
    source_tokens: usize,
    live_slots: usize,
    active_graph_edges: usize,
    padding_graph_edges: usize,
    metrics: ArchivedMetrics,
    #[serde(rename = "per_document_live_count_vectors_inferred_from_aggregates")]
    allowed_live_counts: Option<Vec<Vec<usize>>>,
    documents: Vec<ArchivedDocument>,
}

#[derive(Deserialize)]
struct PackedShape {
    batch: usize,
    queries: usize,
    tokens: usize,
}

#[derive(Deserialize)]
struct UnpackedShape {
    rows: usize,
    queries: usize,
    tokens: usize,
}

#[derive(Deserialize)]
struct ArchivedMetrics {
    pre_birth_slots: f64,
    openings: f64,
    absent_sets: f64,
    repeat_excluded_slots: f64,
    own_documents: f64,
    detached_passes: f64,
    assigned_facts: f64,
}

#[derive(Deserialize)]
struct ArchivedDocument {
    id: String,
    record_sha256: String,
    row: usize,
    first_token: usize,
    tokens: usize,
    #[cfg(feature = "cuda")]
    gold_count: usize,
    document_absent_sets: usize,
    alias_fanout: usize,
    own: bool,
    forward_pre_birth_slots: Option<usize>,
}

fn require<T: std::fmt::Debug + PartialEq>(
    scope: &str,
    name: &str,
    observed: T,
    expected: T,
) -> Result<(), String> {
    if observed == expected {
        Ok(())
    } else {
        Err(format!(
            "{scope} {name}: observed {observed:?}, expected {expected:?}"
        ))
    }
}

fn captured_case(
    archived: &ArchivedCase,
    capture: &RosterObservation,
    template: &mut Value,
) -> Result<(), String> {
    let id = &archived.id;
    let docs = &capture.documents;
    let check = |name, actual, expected| require(id, name, actual, expected);
    check("document count", docs.len(), archived.documents.len())?;
    check("unpacked rows", docs.len(), archived.unpacked_shape.rows)?;
    check("byte classes", capture.byte_classes, archived.byte_classes)?;
    for (name, current, expected) in [
        ("rows", "batch", archived.physical_shape.batch),
        ("tokens", "tokens", archived.physical_shape.tokens),
        ("queries", "queries", archived.physical_shape.queries),
    ] {
        let value = template[name].as_u64().unwrap_or_default() as usize;
        check(current, value, expected)?;
    }
    let source_tokens = archived.documents.iter().map(|d| d.tokens);
    check(
        "source tokens",
        source_tokens.clone().sum(),
        archived.source_tokens,
    )?;
    check(
        "unpacked tokens",
        source_tokens.max().unwrap_or_default(),
        archived.unpacked_shape.tokens,
    )?;
    let live_counts = docs.iter().map(|d| d.slots).collect::<Vec<_>>();
    let live = live_counts.iter().sum::<usize>();
    let queries = live_counts.iter().copied().max().unwrap_or_default();
    check("live slots", live, archived.live_slots)?;
    check("unpacked queries", queries, archived.unpacked_shape.queries)?;
    check(
        "active graph edges",
        live_counts
            .iter()
            .map(|&s| s * s.saturating_sub(1).max(1))
            .sum(),
        archived.active_graph_edges,
    )?;
    check(
        "padding graph edges",
        docs.len() * queries - live,
        archived.padding_graph_edges,
    )?;
    if let Some(allowed) = &archived.allowed_live_counts {
        require(
            id,
            "live slot vector fits the archived solutions",
            allowed.contains(&live_counts),
            true,
        )?;
    }

    let mut before = 0;
    let mut absent = 0;
    let mut repeats = 0;
    let mut assigned = 0;
    let mut own = 0;
    let mut documents = Vec::with_capacity(docs.len());
    for (saved, observed) in archived.documents.iter().zip(docs) {
        let scope = format!("{id}/{}", saved.id);
        require(&scope, "own exposure", observed.own, saved.own)?;
        require(
            &scope,
            "alias fanout",
            observed.alias_fanout,
            saved.alias_fanout,
        )?;
        require(
            &scope,
            "document absent sets",
            observed.document_absent_sets,
            saved.document_absent_sets,
        )?;
        require(
            &scope,
            "exclusion vector length",
            observed.slot_exclusion_counts.len(),
            observed.slots,
        )?;
        if let Some(expected) = saved.forward_pre_birth_slots {
            require(
                &scope,
                "forward slots before births",
                observed.before,
                expected,
            )?;
        }
        let repeated = observed
            .slot_exclusion_counts
            .iter()
            .filter(|&&n| n > 0)
            .count();
        let executable_absent = if observed.slots > 0 {
            observed.document_absent_sets
        } else {
            0
        };
        documents.push(json!({
            "row": saved.row, "first_token": saved.first_token, "tokens": saved.tokens,
            "slots": observed.slots, "exclusion_count": executable_absent,
            "slot_exclusion_counts": observed.slot_exclusion_counts, "repeat_excluded_slots": 0,
            "observed_document_absent_sets": observed.document_absent_sets,
            "observed_repeat_excluded_slots": repeated, "alias_fanout": observed.alias_fanout,
            "id": saved.id, "record_sha256": saved.record_sha256,
        }));
        before += observed.before;
        absent += observed.document_absent_sets;
        repeats += repeated;
        assigned += observed.assigned_facts;
        own += usize::from(observed.own);
    }
    let births = live
        .checked_sub(before)
        .ok_or_else(|| format!("{id} lost live slots at birth"))?;
    let m = &archived.metrics;
    for (name, actual, expected) in [
        ("pre-birth slots", before, m.pre_birth_slots),
        ("births", births, m.openings),
        ("document absent sets", absent, m.absent_sets),
        ("repeat-excluded slots", repeats, m.repeat_excluded_slots),
        ("assigned facts", assigned, m.assigned_facts),
        ("own documents", own, m.own_documents),
        (
            "detached passes",
            capture.detached_passes,
            m.detached_passes,
        ),
    ] {
        require(id, name, actual as f64, expected)?;
    }
    template["documents"] = Value::Array(documents);
    template["byte_classes"] = json!(capture.byte_classes);
    Ok(())
}

fn assemble(
    archive: &Archive,
    captures: &std::collections::BTreeMap<String, RosterObservation>,
    mut template: Value,
) -> Result<Value, String> {
    require(
        "roster",
        "captured microbatches",
        captures.len(),
        archive.cases.len(),
    )?;
    let cases = template["cases"]
        .as_array_mut()
        .ok_or("missing template cases")?;
    for case in &archive.cases {
        let observation = captures
            .get(&case.id)
            .ok_or_else(|| format!("missing capture {}", case.id))?;
        let mut matches = cases.iter_mut().filter(|item| item["id"] == case.id);
        let target = matches
            .next()
            .ok_or_else(|| format!("missing template {}", case.id))?;
        require(
            &case.id,
            "unique template case",
            matches.next().is_none(),
            true,
        )?;
        captured_case(case, observation, target)?;
    }
    template["evidence_gaps"] = json!([]);
    Ok(template)
}

#[test]
fn h162_roster_assembly_checks_every_input_before_removing_evidence_gaps_cpu() {
    fn fixture() -> (
        Archive,
        std::collections::BTreeMap<String, RosterObservation>,
        Value,
    ) {
        let archive = serde_json::from_value(json!({"cases": [{
            "id": "pinned", "archive": "fixture", "pre_update_step": 7, "batch_sha256": "fixture",
            "physical_shape": {"batch": 1, "tokens": 16, "queries": 4},
            "unpacked_shape": {"rows": 2, "tokens": 8, "queries": 2},
            "byte_classes": 5, "source_tokens": 15, "live_slots": 2,
            "active_graph_edges": 2, "padding_graph_edges": 2,
            "metrics": {"pre_birth_slots": 1, "openings": 1, "absent_sets": 4,
                        "repeat_excluded_slots": 1, "assigned_facts": 1, "own_documents": 1, "detached_passes": 3},
            "per_document_live_count_vectors_inferred_from_aggregates": [[2, 0]],
            "documents": [
                {"id": "a", "record_sha256": "hash-a", "row": 0, "first_token": 0, "tokens": 8,
                 "gold_count": 1, "document_absent_sets": 1, "alias_fanout": 4, "own": true},
                {"id": "b", "record_sha256": "hash-b", "row": 0, "first_token": 8, "tokens": 7,
                 "gold_count": 0, "document_absent_sets": 3, "alias_fanout": 2, "own": false, "forward_pre_birth_slots": 0}
            ]
        }]})).unwrap();
        let observed = serde_json::from_value(json!({
            "byte_classes":5, "detached_passes":3, "documents": [
                {"before":1,"slots":2,"document_absent_sets":1,"slot_exclusion_counts":[0,3],"alias_fanout":4,"own":true,"assigned_facts":1},
                {"before":0,"slots":0,"document_absent_sets":3,"slot_exclusion_counts":[],"alias_fanout":2,"own":false,"assigned_facts":0}
            ]
        })).unwrap();
        let mut template: Value = serde_json::from_str(TEMPLATE).unwrap();
        template["cases"] =
            json!([{"id":"pinned","rows":1,"tokens":16,"queries":4}, template["cases"][11]]);
        (archive, [("pinned".into(), observed)].into(), template)
    }
    let (archive, mut observations, template) = fixture();
    let exact = assemble(&archive, &observations, template.clone()).unwrap();
    assert_eq!(exact["evidence_gaps"], json!([]));
    assert_eq!(
        exact["cases"][0]["documents"][0]["slot_exclusion_counts"],
        json!([0, 3])
    );
    assert_eq!(
        exact["cases"][0]["documents"][0]["repeat_excluded_slots"],
        0
    );
    assert_eq!(exact["cases"][0]["documents"][1]["exclusion_count"], 0);
    assert_eq!(
        exact["cases"][0]["documents"][1]["observed_document_absent_sets"],
        3
    );
    assert_eq!(exact["cases"][1], template["cases"][1]);

    let observation = observations.get_mut("pinned").unwrap();
    observation.documents[0].alias_fanout = 2;
    assert!(
        assemble(&archive, &observations, template.clone())
            .unwrap_err()
            .contains("alias fanout")
    );
    let observation = observations.get_mut("pinned").unwrap();
    observation.documents[0].alias_fanout = 4;
    observation.documents[0].slot_exclusion_counts[0] = 3;
    assert!(
        assemble(&archive, &observations, template.clone())
            .unwrap_err()
            .contains("repeat-excluded slots")
    );
    observations.clear();
    assert!(
        assemble(&archive, &observations, template)
            .unwrap_err()
            .contains("captured microbatches")
    );
}

#[cfg(feature = "cuda")]
#[path = "h162_roster_replay.rs"]
mod replay;
