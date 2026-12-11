"""D9: the log probability of each labelled fact on an actual denoiser frame.

Ports the unit reference of `rust/src/train/production_gold_likelihood.rs`: gold facts are placed on
the frame's slots by training's own-trajectory placement (`placed_facts`: a slot whose shown values
agree with a fact keeps one, the others take the uncovered facts in source order). The placement of
the anchor frame is held for the fixed-target number; only the anchor's placed facts enter later
matching. The scored event is the union of
the fact's exact aliases at one slot, with every other slot summed out, under supplied values only:
a predicted value stays in the neural state but is not hard evidence of the probe.
"""

import torch

from dre.circuit.evidence import Point
from dre.circuit.queries import SlotRoleQuery, condition_pass, role_slot_queries
from dre.head.rules import conditional_log_probability
from dre.head.state import FieldState
from dre.train.targets import gold_facts, placed_facts


@torch.no_grad()
def gold_log_probabilities(frame, documents, anchors=None, supplied_mentions=None, *, row=None):
    """Per document, return each anchor fact's identity, its slots and paired-endpoint log P.

    `anchors` holds the target rows returned at each document's anchor call. When absent, this
    call's placement chooses the targets. A missing slot has no score, and zero mass has log P −inf.
    `supplied_mentions[d]` are the endpoint pairs a caller supplied (compact coordinates), or None.
    With `row`, probe just that trajectory in a shared extraction frame.
    """
    state = frame.state
    values, supplied = state.values.tolist(), state.supplied.tolist()
    condition = frame.evidence(FieldState(state.values.masked_fill(~state.supplied, -1), state.supplied))
    circuit = frame.circuit
    rows = range(len(frame.documents)) if row is None else (row,)
    if row is not None:
        circuit = circuit.document(row)
        condition = [condition[row]]
    if supplied_mentions is not None:
        for own, pairs in zip(condition, supplied_mentions, strict=True):
            own.supplied_endpoint_mentions = pairs
    pass_ = None
    result = []
    for d, (source_row, document) in enumerate(zip(rows, documents, strict=True)):
        chain = frame.documents[source_row]
        facts = gold_facts(document, frame.encoded.support, source_row, chain.first, circuit.no_relation)
        if anchors is not None:
            fixed_slots = {target["fact"]: target["fixed_slot"] for target in anchors[d]}
            facts = [fact for fact in facts if fact.identity in fixed_slots]
            if len(facts) != len(fixed_slots):
                raise ValueError(f"unknown anchor fact for document {document.record['id']}")
        held = [[None if value < 0 else value for value in values[chain.row][slot]] for slot in chain.slots]
        exact = [[value if fixed_field else None for value, fixed_field in zip(values[chain.row][slot], supplied[chain.row][slot])]
                 for slot in chain.slots]
        placed = placed_facts(held, facts, supplied=exact)
        positions = {facts[index].identity: slot for slot, index in enumerate(placed) if index is not None}
        if anchors is None:
            fixed_slots = positions
        targets = []
        queries, addresses = [], []
        for fact in facts:
            if fact.identity not in fixed_slots:
                continue
            target = dict(fact=fact.identity, fixed_slot=fixed_slots[fact.identity], rematched_slot=positions.get(fact.identity),
                          fixed_log_p=None, rematched_log_p=None)
            targets.append(target)
            pairs = tuple([(Point(start.token - chain.first, start.byte), Point(end.token - chain.first, end.byte))
                           for start, end in role] for role in (fact.subjects, fact.objects))
            for name in ("fixed", "rematched"):
                slot = target[name + "_slot"]
                if slot is None or slot >= len(chain.slots):
                    continue
                queries.append(SlotRoleQuery(slot, fact.label, pairs))
                addresses.append((target, name + "_log_p"))
        if queries:
            if pass_ is None:
                pass_ = condition_pass(circuit, condition)
            answers = role_slot_queries(pass_, d, queries, [])
            log_probabilities = conditional_log_probability(
                answers.log_evidence, answers.log_condition[d], circuit.counts[d])
            if log_probabilities.isnan().any():
                raise ValueError(f"invalid gold likelihood score or condition for document {document.record['id']}")
            for (target, key), log_p in zip(addresses, log_probabilities.to(circuit.dtype).tolist(), strict=True):
                target[key] = log_p
        result.append(targets)
    return result
