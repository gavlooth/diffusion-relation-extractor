//! The trusted training documents of a fit: the split is by document, pinned, and refuses the
//! validation cohort; part prefixes never cross parts.
use super::*;
use serde_json::json;

fn inventory() -> Value {
    let row = |index: usize, split: &str| json!({"record_sha256": format!("{index:064x}"), "text_sha256": format!("{:064x}", index + 1000),
        "source": "redocred", "language": "en", "id": format!("doc-{index}"), "split": split, "facts": []});
    json!({"version": 1, "inputs": {}, "records": (0..40).map(|index| row(index, if index % 4 == 0 { "scoring" } else { "training" })).collect::<Vec<_>>()})
}

#[test]
fn fit_split_is_by_document_pinned_and_refuses_the_cohort_cpu() {
    let rows = training_rows(&inventory()).unwrap();
    assert_eq!(rows.len(), 30, "scoring rows are never fit-side documents");
    let selection = select(&rows, "h091", [10, 5, 12], &BTreeSet::new()).unwrap();
    assert_eq!(selection, select(&rows, "h091", [10, 5, 12], &BTreeSet::new()).unwrap(), "the pinned order reproduces");
    let parts = [&selection.fit, &selection.stopping, &selection.reporting];
    assert_eq!(parts.map(Vec::len), [10, 5, 12]);
    let all = parts.iter().flat_map(|part| part.iter()).collect::<BTreeSet<_>>();
    assert_eq!(all.len(), 27, "no document in two parts");
    let scoring = (0..40).step_by(4).map(|index| format!("{index:064x}")).collect::<BTreeSet<_>>();
    assert!(all.iter().all(|hash| !scoring.contains(*hash)));
    assert_ne!(selection.fit, select(&rows, "other", [10, 5, 12], &BTreeSet::new()).unwrap().fit, "the order depends on the seed");
    let refused = [format!("{:064x}", 5)].into_iter().collect::<BTreeSet<_>>();
    assert!(select(&rows, "h091", [10, 5, 12], &refused).is_err(), "a cohort document in the training split is refused");
    assert!(select(&rows, "h091", [20, 5, 12], &BTreeSet::new()).is_err(), "more documents than the split holds");
}

/// Part prefixes are prefixes of the pinned parts and never cross parts.
#[test]
fn part_prefixes_never_cross_parts_cpu() {
    let entry = |hash: &str| json!({"hash": hash});
    let split = json!({"fit": [entry("f0"), entry("f1"), entry("f2")], "stopping": [entry("s0"), entry("s1")], "reporting": [entry("r0")]});
    let pairs = |first| part_hashes(&split, "fit,stopping", first).unwrap().into_iter().map(|(part, hash)| format!("{part}:{hash}")).collect::<Vec<_>>();
    assert_eq!(pairs(None), ["fit:f0", "fit:f1", "fit:f2", "stopping:s0", "stopping:s1"]);
    assert_eq!(pairs(Some("fit=2,stopping=1")), ["fit:f0", "fit:f1", "stopping:s0"]);
    assert!(part_hashes(&split, "fit", Some("fit=4")).is_err(), "a prefix longer than its part");
}
