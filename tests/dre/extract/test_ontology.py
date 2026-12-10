"""The relation inventory per dataset and the hard rules, on the tracked ontology files."""

import pytest

from dre.extract.ontology import EntityFacts, NO_RELATION, Ontology, canonical_inventory, constraint_spec


def test_each_dataset_has_its_own_legal_relations_and_shares_empty():
    ontology = Ontology()
    inventory = canonical_inventory()
    assert ontology.labels == tuple(row["id"] for row in inventory["relations"])
    for dataset in ("klue", "redfm", "redocred", "sredfm", "webred"):
        allowed = ontology.allowed_relations(dataset)
        native = [row for row in inventory["native_labels"] if row["source"] == dataset]
        assert ontology.no_relation in allowed and len(allowed) == len(native) + 1
        for row in native:
            relation = ontology.relation_index(dataset, row["label"])
            assert ontology.labels[relation] == row["canonical"] and ontology.native_label(dataset, relation) == row["label"]
    assert ontology.relation_index("klue", NO_RELATION) == ontology.relation_index("redocred", NO_RELATION) == ontology.no_relation
    foreign = ontology.relation_index("klue", "klue:org:alternate_names")
    assert foreign not in ontology.allowed_relations("redocred")
    assert not ontology.unary_legal("redocred", foreign, EntityFacts("a"), EntityFacts("b"))
    assert not ontology.unary_legal("redocred", ontology.no_relation, EntityFacts("a"), EntityFacts("b"))
    with pytest.raises(ValueError):
        ontology.native_label("redocred", foreign)


def test_a_snapshot_configuration_decides_the_label_order_schemas_and_rules():
    spec = constraint_spec("sredfm")
    rule = next(rule for rule in spec["rules"] if rule["hard"] and rule["kind"] == "cardinality")
    candidate = dict(rule, id="only a regularity of the training data", hard=False, maximum=0)
    label = rule["label"]
    config = dict(
        ontology=dict(labels=["x:other", NO_RELATION, "canonical:launch"], no_relation=NO_RELATION),
        output_schemas=[dict(id="sredfm", labels=[NO_RELATION, label], label_mapping={NO_RELATION: NO_RELATION, label: "canonical:launch"})],
        guidance=dict(constraint_specs=[dict(version=1, namespace="sredfm", rules=[rule, candidate])]))
    ontology = Ontology(config)
    assert ontology.no_relation == 1 and ontology.allowed_relations("sredfm") == [1, 2]
    assert [found.declaration["id"] for found in ontology.rules("sredfm")] == [rule["id"]]
    entities = [EntityFacts(i) for i in range(3)]
    # The rule that is not hard would forbid the relation outright; it is not applied.
    assert ontology.feasible("sredfm", [(0, 2, 1)], entities)
    assert not ontology.feasible("sredfm", [(0, 2, 1), (0, 2, 2)], entities)


def test_only_complete_types_from_labels_or_the_user_exclude_a_relation():
    ontology = Ontology()
    relation = ontology.relation_index("redocred", "redocred:P569")
    other = EntityFacts("a", types=frozenset({"not a person"}), provenance="provided", types_complete=True)
    date = EntityFacts("b", provenance="gold", types_complete=True)
    assert not ontology.unary_legal("redocred", relation, other, date)
    person = EntityFacts("a", types=frozenset({"Q5"}), provenance="gold", types_complete=True)
    assert ontology.unary_legal("redocred", relation, person, date)
    assert ontology.unary_legal("redocred", relation, EntityFacts("a"), date)
    predicted = EntityFacts("a", types=frozenset({"not a person"}), provenance="predicted", types_complete=True)
    assert ontology.unary_legal("redocred", relation, predicted, date)
    incomplete = EntityFacts("a", types=frozenset({"not a person"}), provenance="gold")
    assert ontology.unary_legal("redocred", relation, incomplete, date)
    # Both entities must be known, also for a rule on the subject only.
    assert ontology.unary_legal("redocred", relation, other, EntityFacts("b"))


def test_a_declared_exception_keeps_a_relation_its_types_would_exclude():
    ontology = Ontology()
    relation = ontology.relation_index("redfm", "redfm:occupation")
    object_ = EntityFacts("b", provenance="provided", types_complete=True)
    wrong_type = dict(types=frozenset({"not a person"}), provenance="provided", types_complete=True)
    assert not ontology.unary_legal("redfm", relation, EntityFacts("a", "Q1", **wrong_type), object_)
    assert ontology.unary_legal("redfm", relation, EntityFacts("a", "Q99393050", **wrong_type), object_)


def test_cardinality_counts_distinct_objects_after_linking():
    ontology = Ontology()
    relation = ontology.relation_index("sredfm", "sredfm:space launch vehicle")
    facts = [(0, relation, 1), (0, relation, 2)]
    unknown = [EntityFacts("s"), EntityFacts("a"), EntityFacts("b")]
    assert ontology.feasible("sredfm", facts[:1], unknown)
    assert not ontology.feasible("sredfm", facts, unknown)
    # One object by a link between its two mentions, or by a trusted identity.
    assert ontology.feasible("sredfm", facts, unknown, groups=[0, 1, 1])
    assert ontology.feasible("sredfm", facts, [EntityFacts("s"), EntityFacts("a", "Q1"), EntityFacts("b", "Q1")])
    # The anchor is the subject: two subjects with one object each are fine.
    assert ontology.feasible("sredfm", [(1, relation, 0), (2, relation, 0)], unknown)


def test_mutual_exclusion_is_checked_between_linked_subjects():
    ontology = Ontology()
    position, quantity = (ontology.relation_index("sredfm", f"sredfm:{name}") for name in ("position held", "quantity"))
    entities = [EntityFacts(i) for i in range(4)]
    facts = [(0, position, 1), (2, quantity, 3)]
    assert ontology.feasible("sredfm", facts, entities)
    assert not ontology.feasible("sredfm", facts, entities, [0, 1, 0, 3])
    assert ontology.feasible("sredfm", [(0, position, 1), (2, position, 3)], entities, [0, 1, 0, 3])
