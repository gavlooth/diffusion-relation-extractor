"""D9: the log probability of each labelled fact on an actual denoiser frame.

Ports the unit reference of `rust/src/train/production_gold_likelihood.rs`: gold facts are placed on
the frame's slots by training's own-trajectory placement (`placed_facts`: a slot whose shown values
agree with a fact keeps one, the others take the uncovered facts in source order). The placement of
the first frame is held for the fixed-target number; every frame is placed again for the re-matched
one, scoring only the facts that had a slot in the first frame. The scored event is the union of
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
def gold_log_probabilities(frame, documents, fixed=None, supplied_mentions=None, *, row=None):
    """Per document of `frame` (a `ModelCall`), with `documents` its prepared `Document`s in order:

    - `fixed[d]`, `rematched[d]`: `[facts]` log P of each first-frame assigned fact (in source order)
      at its first-frame slot and at this frame's slot; −inf for an unassigned fact;
    - `positions[d]`: this frame's slot of each first-frame assigned fact, or None;
    - `fixed_positions[d]`: the positions the fixed number used (`fixed`, or this frame's when None);
    - `moved`: the first-frame assigned facts whose slot differs between the two.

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
    pass_ = condition_pass(circuit, condition) if any(circuit.counts) else None
    result = {"fixed": [], "rematched": [], "positions": [], "fixed_positions": [], "moved": 0}
    for d, (source_row, document) in enumerate(zip(rows, documents, strict=True)):
        chain = frame.documents[source_row]
        facts = gold_facts(document, frame.encoded.support, source_row, chain.first, circuit.no_relation)
        held = [[None if value < 0 else value for value in values[chain.row][slot]] for slot in chain.slots]
        exact = [[value if fixed_field else None for value, fixed_field in zip(values[chain.row][slot], supplied[chain.row][slot])]
                 for slot in chain.slots]
        placed = placed_facts(held, facts, supplied=exact)
        positions = [next((slot for slot, fact in enumerate(placed) if fact == index), None) for index in range(len(facts))]
        held_positions = positions if fixed is None else fixed[d]
        if len(held_positions) != len(facts):
            raise ValueError("the fixed positions were taken from another document")
        if fixed is not None:
            # Later births may cover more facts, but D9 compares the same gold events.
            positions = [slot if first is not None else None
                         for first, slot in zip(held_positions, positions, strict=True)]
        queries, addresses = [], []
        for name, slots in (("fixed", held_positions), ("rematched", positions)):
            for index, slot in enumerate(slots):
                if slot is None or slot >= len(chain.slots):
                    continue
                # The circuit's coordinates are the document's own tokens.
                pairs = tuple([(Point(start.token - chain.first, start.byte), Point(end.token - chain.first, end.byte))
                               for start, end in role] for role in (facts[index].subjects, facts[index].objects))
                queries.append(SlotRoleQuery(slot, facts[index].label, pairs))
                addresses.append((name, index))
        scores = {name: torch.full((len(facts),), -torch.inf, dtype=circuit.dtype, device=circuit.device)
                  for name in ("fixed", "rematched")}
        if queries:
            answers = role_slot_queries(pass_, d, queries, [])
            log_probabilities = conditional_log_probability(
                answers.log_evidence, answers.log_condition[d], circuit.counts[d])
            if log_probabilities.isnan().any():
                raise ValueError(f"invalid gold likelihood score or condition for document {document.record['id']}")
            for name in scores:
                indices = [(query, index) for query, (kind, index) in enumerate(addresses) if kind == name]
                if indices:
                    query, index = torch.tensor(indices, device=circuit.device).unbind(1)
                    scores[name][index] = log_probabilities[query].to(circuit.dtype)
        result["fixed"].append(scores["fixed"])
        result["rematched"].append(scores["rematched"])
        result["positions"].append(positions)
        result["fixed_positions"].append(list(held_positions))
        result["moved"] += sum(a != b for a, b in zip(held_positions, positions, strict=True))
    return result
