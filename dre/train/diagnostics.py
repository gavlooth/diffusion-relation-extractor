"""D9 fixed and re-placed clean gold likelihoods on an actual denoiser frame."""

import torch

from dre.circuit.circuit import compact_evidence
from dre.circuit.evidence import ChainEvidence
from dre.circuit.queries import SlotRoleQuery, condition_pass, role_slot_queries
from dre.train.targets import gold_facts, placed_facts


@torch.no_grad()
def gold_log_probabilities(frame, documents, fixed=None):
    """Return per-fact fixed/rematched logP and first-frame positions.

    This is the trained ordered-slot placement, not a sum over permutations.
    Predicted holds remain neural inputs but only supplied truth conditions the
    diagnostic reference likelihood (the Rust unit-reference report).
    """
    state = frame.state
    values, supplied = state.values.tolist(), state.supplied.tolist()
    only_supplied = type(state)(state.values.masked_fill(~state.supplied, -1), state.supplied, state.soft)
    condition = frame.evidence(only_supplied)
    pass_ = condition_pass(frame.circuit, condition)
    facts, positions, placements = [], [], []
    for d, (chain, document) in enumerate(zip(frame.documents, documents, strict=True)):
        own = gold_facts(document, frame.encoded.support, d, chain.first, frame.circuit.no_relation)
        facts.append(own)
        held = [[None if v < 0 else v for v in values[chain.row][q]] for q in chain.slots]
        exact = [[values[chain.row][q][f] if supplied[chain.row][q][f] else None for f in range(5)] for q in chain.slots]
        placed = placed_facts(held, own, supplied=exact)
        placements.append(placed)
        positions.append([next((slot for slot, fact in enumerate(placed) if fact == f), None) for f in range(len(own))])
    fixed = positions if fixed is None else fixed
    result = {'fixed': [], 'rematched': [], 'positions': positions, 'fixed_positions': fixed, 'moved': 0}
    for d, (chain, own) in enumerate(zip(frame.documents, facts, strict=True)):
        queries, addresses = [], []
        physical = frame.encoded.layout.tokens + 1
        for name, slots in (('fixed', fixed[d]), ('rematched', positions[d])):
            for f, slot in enumerate(slots):
                if slot is None or slot >= len(chain.slots):
                    continue
                fact = own[f]
                # Compact all exact aliases with the circuit's public coordinate map.
                event = ChainEvidence.hidden(len(chain.slots))
                for role, pairs in enumerate((fact.subjects, fact.objects)):
                    event.set_slot_endpoint_pairs(slot, role, pairs)
                event = compact_evidence([event], [chain], physical)[0]
                queries.append(SlotRoleQuery(slot, fact.label,
                    (list(event.endpoint_pairs(slot, 0)), list(event.endpoint_pairs(slot, 1)))))
                addresses.append((name, f))
        answers = role_slot_queries(pass_, d, queries, []) if queries else None
        values_out = {name: torch.full((len(own),), -torch.inf, dtype=frame.circuit.dtype, device=frame.circuit.device)
                      for name in ('fixed', 'rematched')}
        if answers is not None:
            for (name, f), log_z in zip(addresses, answers.log_evidence, strict=True):
                values_out[name][f] = min(log_z - answers.log_condition, 0.)
        for name in values_out:
            result[name].append(values_out[name])
        result['moved'] += sum(a != b for a, b in zip(fixed[d], positions[d], strict=True))
    return result
