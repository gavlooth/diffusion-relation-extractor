"""The output choice, the pooling over trajectories and the scoring, each against a hand case."""

from itertools import combinations, permutations

import pytest
import torch

from dre.extract.ontology import EntityFacts, Ontology
from dre.extract.readout import (Fact, SizeJoint, SolverLimits, decide, drawn_facts, gold_call, lost_facts, matched_volume,
                                 metrics, pool_trajectories, readout, recorded_output, score, select, step_metrics,
                                 step_summary, METRICS)

LIMITS = SolverLimits(4, 16, 16)
alone = lambda spans: list(spans)


def test_expected_f1_choice_equals_exhaustive_search_over_subsets():
    samples = [{0: .9, 1: .6}, {1: .8, 2: .4}, {}, {0: .7, 2: .3}, {3: .2}]
    law = SizeJoint.from_samples(samples, 4)
    assert law.max_output_size == 2 and law.empty == pytest.approx(.2)
    for allowed in ((True, True, True, True), (False, True, True, True), (False, False, False, True)):
        decision = decide(law, allowed)
        candidates = [i for i in range(4) if allowed[i]]
        best = max(law.expected_f1(subset) for size in range(law.max_output_size + 1) for subset in combinations(candidates, size))
        assert decision.expected_f1 == pytest.approx(best)
        assert law.expected_f1(decision.chosen) == pytest.approx(best)
        assert all(allowed[i] for i in decision.chosen)
    # Hand value: P(0 in Y, |Y| = 2) = (.9 + .7) / 5, P(1 in Y, |Y| = 2) = (.6 + .8) / 5; E[F1({0, 1})] = 2 (.32 + .28) / 4.
    assert decide(law, [True] * 4).chosen == (0, 1)
    assert decide(law, [True] * 4).expected_f1 == pytest.approx(.3)
    # A rare fact does not beat the mass of the empty document.
    assert decide(SizeJoint.from_samples([{}, {0: .1}], 1), [True]).chosen == ()


def test_a_choice_that_breaks_a_rule_is_replaced_by_the_best_feasible_one():
    law = SizeJoint.from_samples([{0: 1., 1: .9, 2: .8}], 3)
    feasible = lambda chosen: not {0, 1} <= set(chosen)
    result = select(law, [True] * 3, [[0], [0], [1]], feasible, LIMITS)
    choices = [c for size in range(4) for c in combinations(range(3), size) if feasible(c)]
    assert result.decision.chosen == (0, 1, 2) and result.chosen == (0, 2) and result.repaired == (1,)
    assert law.expected_f1(result.chosen) == pytest.approx(max(map(law.expected_f1, choices)))
    assert {report["status"] for report in result.components} == {"exact"}
    # Beyond the budget only the prefixes of one greedy feasible set compete, and the report says so.
    limited = select(law, [True] * 3, [[0], [0], [0]], feasible, SolverLimits(2, 16, 16))
    assert limited.chosen == (0, 2) and limited.components[0]["status"] == "fallback_size_limit"


def test_pooling_does_not_depend_on_the_order_of_the_trajectories():
    samples = [[Fact((0, 1), 1, (4, 5), .7, 3), Fact((2, 3), 1, (4, 5), .8, 2), Fact((4, 5), 2, (0, 1), .1, 0)],
               [Fact((2, 3), 1, (4, 5), .6), Fact((6, 7), 1, (4, 5), .3)], [], [Fact((6, 7), 1, (4, 5), .2)]]
    groups = {(0, 1): "a", (2, 3): "a", (4, 5): "b", (6, 7): "c"}
    expected = pool_trajectories(samples, groups)
    for reordered in permutations(samples):
        assert pool_trajectories(reordered, groups) == expected
    assert [fact.query for fact in pool_trajectories([list(reversed(sample)) for sample in samples], groups).facts] == \
        [fact.query for fact in expected.facts]
    held = expected.facts[0]
    # The two aliases of one entity are one fact, with the larger circuit probability, not their sum;
    # the first trajectory therefore holds two facts, not three.
    assert (held.subject, held.relation, held.object, held.query) == ((0, 1), 1, (4, 5), 3)
    assert held.probability == pytest.approx(2 / 4)
    assert expected.law.joint[0] == pytest.approx((0, 0, (.8 + .6) / 4))
    assert expected.law.empty == pytest.approx(1 / 4) and expected.law.max_output_size == 2


def test_a_relation_illegal_for_the_dataset_is_never_output():
    ontology = Ontology()
    legal = ontology.relation_index("redocred", "redocred:P17")
    illegal = ontology.relation_index("klue", "klue:org:alternate_names")
    assert illegal not in ontology.allowed_relations("redocred")
    facts, invalid = drawn_facts([[illegal, 0, 1, 2, 3], [legal, 0, 1, 2, 3]], [1., .8], [0, 1, 2, 3], "a b", ontology, "redocred")
    assert [fact.relation for fact in facts] == [legal] and invalid == 1
    # Even when such a fact reaches the pool with full support, it stays out of the answer.
    samples = [[Fact((0, 1), illegal, (2, 3), 1.), Fact((0, 1), legal, (2, 3), .2)]] * 2
    result = readout(samples, "doc", "redocred", ontology, LIMITS, alone)
    assert [fact.relation for fact, ok in zip(result.pooled.facts, result.legal) if ok] == [legal]
    assert [relation["predicate_id"] for relation in result.output["relations"]] == ["redocred:P17"]


def test_drawn_spans_must_be_whole_characters_of_the_source():
    ontology = Ontology()
    relation = ontology.relation_index("redocred", "redocred:P17")
    none = 4
    drawn = [[relation, 0, 1, 2, 3], [relation, 0, 2, 2, 3], [relation, 2, 0, 2, 3], [relation, 0, 2, none, none],
             [ontology.no_relation, none, none, none, none]]
    facts, invalid = drawn_facts(drawn, [1.] * 5, [0, 1, 2, 3], "é x", ontology, "redocred")
    assert [(fact.subject, fact.object, fact.query) for fact in facts] == [((0, 2), (2, 3), 1)]
    assert invalid == 3


def _record(source="redocred"):
    return dict(id="tiny", source=source, language="en", entities=[
        dict(id=0, mentions=[dict(start=0, end=1), dict(start=4, end=5)]),
        dict(id=1, mentions=[dict(start=2, end=3)])],
        relations=[dict(subject=0, object=1, label=f"{source}:P17", metadata=None)])


def _tuple(subject, label, object_, sid="subject", oid="object"):
    return dict(subject=dict(entity_id=sid, start_byte=subject[0], end_byte=subject[1]), predicate_id=label,
                object=dict(entity_id=oid, start_byte=object_[0], end_byte=object_[1]))


def test_scoring_of_a_hand_case():
    record = _record()
    output = recorded_output([_tuple((0, 1), "redocred:P17", (2, 3)),       # right
                              _tuple((4, 5), "redocred:P17", (2, 3)),       # the same labelled fact by its alias: counted once
                              _tuple((6, 7), "redocred:P17", (2, 3), "unmatched"),  # a span of no labelled entity
                              _tuple((0, 1), "redocred:P27", (2, 3))], "tiny")      # wrong relation
    complete = [(0, 1, "redocred:P17"), (1, 0, "redocred:P17")]
    counts = score(record, output, trusted_facts=complete)
    assert (counts["tp"], counts["fp"], counts["fn_"]) == (1, 2, 1)
    assert (counts["missing_span"], counts["wrong_boundary_or_no_answer"], counts["wrong_relation"]) == (0, 1, 0)
    assert (counts["span_matched"], counts["span_gold"], counts["decoded_spans"]) == (3, 3, 4)
    assert (counts["pair_covered"], counts["pair_gold"], counts["emitted_positive_slots"]) == (2, 2, 4)
    result = metrics(counts)
    assert (result["precision"], result["recall"], result["f1"]) == pytest.approx((1 / 3, .5, .4))
    # Without a complete list, a fact on a span of no labelled entity is unknown, not wrong.
    partial = score(record, output)
    assert (partial["tp"], partial["fp"], partial["fn_"], partial["unscored_positive_slots"]) == (1, 1, 0, 1)
    # KLUE judges only its annotated pair; the reverse pair is unknown.
    klue = _record("klue")
    reverse = recorded_output([_tuple((2, 3), "klue:P17", (0, 1), "object", "subject")], "tiny")
    assert score(klue, reverse)["unscored_positive_slots"] == 1


def test_first_and_last_call_rows_and_lost_facts_of_a_hand_case():
    ontology = Ontology()
    p17, p27 = (ontology.relation_index("redocred", f"redocred:{name}") for name in ("P17", "P27"))
    record = _record()
    complete = [(0, 1, "redocred:P17"), (1, 0, "redocred:P17")]
    # Two trajectories, each with the labelled fact (by two aliases), a wrong relation and a span of no labelled entity.
    samples = [[Fact((0, 1), p17, (2, 3), .9, 0), Fact((0, 1), p27, (2, 3), .8, 1), Fact((6, 7), p17, (2, 3), .9, 2)],
               [Fact((4, 5), p17, (2, 3), .7, 0), Fact((6, 7), p17, (2, 3), .9, 1), Fact((0, 1), p27, (2, 3), .6, 2)]]
    groups = {(0, 1): 0, (4, 5): 0, (2, 3): 1, (6, 7): 2}
    result = readout(samples, "tiny", "redocred", ontology, LIMITS, lambda spans: [groups[span] for span in spans],
                     queries=3, boundary_no_answer=0)
    assert {(fact.subject, fact.relation, fact.probability) for fact in result.pooled.facts} == \
        {((0, 1), p17, 1.), ((0, 1), p27, 1.), ((6, 7), p17, 1.)}
    # E[F1] of all three: 2 (.8 + .7 + .9) / (3 + 3).
    assert result.selection.chosen == (0, 1, 2) and result.selection.decision.expected_f1 == pytest.approx(.8)
    counts = score(record, result.output, result.slots, complete, result.diagnostics, tokens=5)
    row, rows, ranked = step_summary(record, result, ontology, complete, call=7)
    assert row["counts"] == [counts["tp"], counts["fp"], counts["fn_"]] == [1, 2, 1]
    assert (row["right_slots"], row["wrong_slots"], row["emitted_slots"], row["pooled_facts"]) == (1, 2, 3, 3)
    assert sorted(fact["judgement"] for fact in rows) == ["right", "wrong", "wrong"]
    assert row["calibration"][9] == dict(candidates=3, emitted=3, right=1, wrong=2, mixed=0, unjudged=0, probability_sum=3.)
    assert row["trusted_absolute_error_sum"] == 1 and row["step"] == 7
    matched_volume([row], [ranked])
    assert (row["matched_volume_facts"], row["matched_volume_true_positives"]) == (3, 1)
    stages = lost_facts(record, result, result.slots, ontology, complete)["stages"]
    assert (stages["gold"], stages["output"], stages["pair_not_in_pool"]) == (2, 1, 1)
    values = dict(zip(METRICS, step_metrics(row)))
    assert values["f1"] == pytest.approx(.4) and values["fixed_target_gold_log_p"] is None


def test_loss_diagnostics_keep_drawn_alias_pairs_without_crediting_the_emitted_wrong_span():
    ontology = Ontology()
    relation = ontology.relation_index("redocred", "redocred:P17")
    record = _record()
    complete = [(0, 1, "redocred:P17")]
    groups = {(1, 2): 0, (4, 5): 0, (2, 3): 1, (3, 4): 1}
    grouping = lambda spans: [groups[span] for span in spans]
    wrong = Fact((1, 2), relation, (2, 3), .8)
    exact = Fact((4, 5), relation, (2, 3), .9)
    result = readout([[wrong, exact]], "tiny", "redocred", ontology, LIMITS, grouping)
    counts = score(record, result.output, result.slots, complete)
    assert (counts["tp"], counts["fp"], counts["fn_"]) == (0, 1, 1)
    stages = lost_facts(record, result, result.slots, ontology, complete)["stages"]
    assert (stages["gold_mentions_in_pool"], stages["lost_after_selection"], stages["pair_not_in_pool"]) == (2, 1, 0)

    # A perfect subject and object in different draws do not make a grounded fact.
    crossed = Fact(exact.subject, relation, (3, 4), .9)
    result = readout([[wrong, crossed]], "tiny", "redocred", ontology, LIMITS, grouping)
    stages = lost_facts(record, result, result.slots, ontology, complete)["stages"]
    assert (stages["gold_mentions_in_pool"], stages["lost_after_selection"], stages["pair_not_in_pool"]) == (2, 0, 1)


def test_supplied_entities_fix_the_groups_and_identities():
    ontology = Ontology()
    p17 = ontology.relation_index("redocred", "redocred:P17")
    record = _record()
    provided = [dict(id=f"e{entity['id']}", mentions=[dict(start_byte=m["start"], end_byte=m["end"]) for m in entity["mentions"]])
                for entity in record["entities"]]
    position = {(m["start_byte"], m["end_byte"]): i for i, entity in enumerate(provided) for m in entity["mentions"]}
    samples = [[Fact((0, 1), p17, (2, 3), .9)], [Fact((4, 5), p17, (2, 3), .8)]]
    result = readout(samples, "tiny", "redocred", ontology, LIMITS, lambda spans: [position[span] for span in spans],
                     provided, [EntityFacts("e0"), EntityFacts("e1")])
    assert [(r["subject_entity_id"], r["object_entity_id"]) for r in result.output["relations"]] == [("e0", "e1")]
    counts = score(record, result.output, result.slots, provided=True)
    assert (counts["tp"], counts["fp"], counts["fn_"]) == (1, 0, 0)


def test_labelled_facts_log_probability_counts_only_facts_with_a_slot():
    placed = dict(fact=(0, 1, 1), fixed_slot=0, rematched_slot=1, fixed_log_p=-1., rematched_log_p=-.5)
    missing = dict(fact=(0, 2, 1), fixed_slot=2, rematched_slot=None, fixed_log_p=None, rematched_log_p=None)
    assert gold_call([placed, missing], 4) == dict(
        gold_call=4, gold_likelihood_targets=[dict(placed, fixed_slot_available=True), dict(missing, fixed_slot_available=False)],
        labelled_log_p_sum=-1., labelled_facts=1, rematched_log_p_sum=-.5, rematched_assigned=1, rematched_moved_targets=1,
        fixed_missing_targets=1, rematched_missing_targets=1, fixed_zero_probability_targets=0, rematched_zero_probability_targets=0)
    zero = gold_call([dict(placed, fixed_log_p=-torch.inf)], 4)
    assert zero["labelled_facts"] == zero["fixed_zero_probability_targets"] == 1
    assert zero["labelled_log_p_sum"] == -torch.inf and zero["fixed_missing_targets"] == 0
    assert gold_call(None, 4) == dict(gold_likelihood_unavailable_documents=1)
