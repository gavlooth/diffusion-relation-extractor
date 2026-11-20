//! CPU checks of the objective's host parts. The bound (T10) and the gradient mask (T11) are
//! tested on the chain in `dre_relations::triplet_head::tests`; the groups (T12) in
//! `production_loop`'s tests.
use super::*;

fn example() -> (ProductionExample, RelationExtractorConfig) {
    super::super::exp004_tests::example()
}

/// n_d (S2 App. E): five fields per labelled fact plus END on an exhaustive document with free
/// capacity; a partial document adds the variable c only with facts or known negatives.
#[test]
fn target_variables_count_fields_and_the_extra_variable_cpu() {
    let (mut example, config) = example();
    assert!(exhaustive_source(&example.record.source));
    let facts = gold_identities(&example, &config).unwrap().len();
    assert_eq!(facts, 1);
    assert_eq!(target_variables(&example, &config).unwrap(), 5 * facts + 1);
    example.record.source = "redfm".into();
    assert_eq!(target_variables(&example, &config).unwrap(), 5 * facts + 1);
    example.record.relations.clear();
    let without = target_variables(&example, &config).unwrap();
    assert_eq!(without, usize::from(has_negatives(&example, &config).unwrap()));
}

/// The fresh draws are keyed by the document, never by packing: the same document at another
/// row or with another neighbour draws the same time, coin and masks.
#[test]
fn time_and_masks_are_keyed_by_the_document_cpu() {
    let (example, _) = example();
    let key = source_key(&example, 3, 7, 11);
    assert_eq!(key, source_key(&example, 3, 7, 11));
    assert_ne!(key, source_key(&example, 4, 7, 11));
    let times = (0..4096u64).map(|seed| f64::from(indexed_uniform(seed, key, 0, 0, 0, TIME_PURPOSE))).collect::<Vec<_>>();
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    assert!((mean - 0.5).abs() < 0.02 && times.iter().all(|t| (0.0..1.0).contains(t)), "t is uniform on [0,1): mean {mean}");
}

/// The width limit of the span prior's intervals sets the normaliser of L_span.
#[test]
fn scored_intervals_follow_the_width_limit_cpu() {
    assert_eq!(scored_intervals(3, 28), 6);
    assert_eq!(scored_intervals(5, 2), 9);
    assert_eq!(scored_intervals(0, 28), 0);
}
