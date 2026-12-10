"""One fixed joint for the clean event and its inverse-noise survivor projection."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dre.circuit.evidence import ChainEvidence, Hidden, Points, Values
from dre.train.optimizer import FlowUpdate


@dataclass
class LossTerms:
    content: torch.Tensor
    forward_hidden: torch.Tensor
    forward_extra: torch.Tensor
    count: torch.Tensor
    linker: torch.Tensor
    role_argument: torch.Tensor

    @property
    def per_document(self):
        return self.content + self.forward_extra + self.count + self.linker + self.role_argument

    def total(self, documents):
        return self.per_document.sum() / documents

    def report(self):
        return {name: value.detach().tolist() for name, value in vars(self).items()}


def count_loss(log_probabilities, targets):
    """Only a trusted complete inventory labels missing counts; overflow is not zero."""
    result = log_probabilities.new_zeros(len(targets))
    rows = [i for i, target in enumerate(targets) if target is not None]
    if rows:
        indices = torch.tensor(rows, device=log_probabilities.device)
        values = torch.tensor([targets[i] for i in rows], device=log_probabilities.device)
        if any(targets[i] >= log_probabilities.shape[1] for i in rows):
            raise ValueError('pre-opening missing-count target exceeds the legal count support')
        result = result.index_copy(0, indices, -log_probabilities[indices, values])
    return result


def event_loss(call, targets, conditions, forward_targets, extra_weights, scored):
    rows = [i for i, weight in enumerate(extra_weights) if weight and forward_targets[i] is not None]
    forward = None
    if rows:
        projected = [target if target is not None else condition for target, condition in zip(forward_targets, conditions)]
        forward = projected, rows
    content, hidden = call.training_event_nll(targets, conditions, forward)
    mask = content.new_tensor(scored)
    content = content * mask
    hidden = torch.zeros_like(content) if hidden is None else hidden * mask
    return content, hidden, hidden * content.new_tensor(extra_weights)


def circuit_flows(call, targets, conditions, forward_targets, extra_weights, scored, target_variables):
    """Unnormalised flow sums: neural document averaging does not scale Eq. (27)."""
    if not any(scored):
        return None
    positive, negative = call.flows(targets, conditions, scored)
    rows = [i for i, weight in enumerate(extra_weights) if weight and forward_targets[i] is not None and scored[i]]
    if rows:
        projected = [target if target is not None else condition for target, condition in zip(forward_targets, conditions)]
        weights = [extra_weights[i] if i in rows else 0. for i in range(len(scored))]
        p, n = call.flows(projected, conditions, weights)
        positive = tuple(a + b for a, b in zip(positive, p))
        negative = tuple(a + b for a, b in zip(negative, n))
    hidden = [ChainEvidence.hidden(count) for count in call.counts]
    reach = call.reach(hidden, scored)
    return FlowUpdate(positive, negative, reach, sum(scored), sum(target_variables))


def role_pointer_loss(frame, facts, placements):
    """H152 direct token+byte role supervision; pair aliases remain coupled."""
    heads, support = frame.heads, frame.encoded.support
    potential = heads.endpoint_log_potential
    # The source-conditioned byte score is field query plus token source features.
    result = heads.relation_log_potential.new_zeros(len(placements))
    state, slots = frame.state, frame.slots
    supplied, values = state.supplied.tolist(), state.values.tolist()
    for d, (document, placement) in enumerate(zip(frame.documents, placements)):
        for q, fact_id in enumerate(placement):
            if fact_id is None:
                continue
            slot = document.slots[q]
            for role, aliases in enumerate((facts[d][fact_id].subjects, facts[d][fact_id].objects)):
                fields = (1 + 2 * role, 2 + 2 * role)
                scored = [not supplied[document.row][slot][f] for f in fields]
                if not any(scored):
                    continue
                terms = []
                seen = set()
                for pair in aliases:
                    compatible = True
                    for side, field in enumerate(fields):
                        if not scored[side]:
                            point = pair[side]
                            canonical = int(support.alias[d, point.token, point.byte])
                            compatible &= values[document.row][slot][field] == canonical
                    projected = tuple(point if free else None for point, free in zip(pair, scored))
                    if not compatible or projected in seen:
                        continue
                    seen.add(projected)
                    term = result.new_zeros(())
                    for field, point in zip(fields, projected):
                        if point is None:
                            continue
                        f = field - 1
                        token = potential[f][document.row, slot].log_softmax(-1)[point.token]
                        logits = heads.byte_queries[f][document.row, slot] + heads.byte_source[document.row, point.token]
                        outside = frame.encoded.byte_outside[document.row, point.token]
                        byte = logits.masked_fill(outside, -torch.inf).log_softmax(-1)[point.byte]
                        term = term + token + byte
                    terms.append(term)
                if not terms:
                    raise ValueError('placed fact has no legal pointer mention')
                result[d] = result[d] - torch.stack(terms).logsumexp(0).clamp_max(0)
    return result
