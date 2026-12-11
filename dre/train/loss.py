"""The loss terms of one microbatch: the clean event under one fixed joint, its inverse-noise survivor
projection, the trusted missing count and the direct role-pointer supervision.

Ports `rollout` (attached part), `supervised_count`, `role_pointer_losses` and `UpdateFlows::new` of
`rust/src/train/production_triplet.rs` and `production_circuit_optimizer.rs`.
"""

from dataclasses import dataclass

import torch

from dre.circuit.evidence import ChainEvidence, conjunction
from dre.circuit.log_space import scatter_log_sum
from dre.train.optimizer import FlowUpdate


@dataclass
class LossTerms:
    """Per document `[D]`. `content` is −log P(T | C); `forward_extra` is (w(t) − 1)·(−log P(B | C))."""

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
        """The update's document mean: `documents` is the whole logical batch, not this microbatch."""
        return self.per_document.sum() / documents

    def report(self):
        return {name: value.detach().tolist() for name, value in vars(self).items()}


def count_loss(log_probabilities, targets):
    """−log q(missing) where a complete inventory gives the missing count; zero where it is unknown."""
    result = log_probabilities.new_zeros(len(targets))
    rows = [row for row, target in enumerate(targets) if target is not None]
    if rows:
        index = torch.tensor(rows, device=log_probabilities.device)
        values = torch.tensor([targets[row] for row in rows], device=log_probabilities.device)
        result = result.index_copy(0, index, -log_probabilities[index, values])
    return result


@dataclass
class EventLoss:
    content: torch.Tensor  # [D] −log P(T | C); zero on a document without a target variable
    forward_hidden: torch.Tensor  # [D] −log P(B | C); zero on a document without forward-hidden fields
    #: Zero log-ω perturbations read by ℓ(T ∧ C) and ℓ(B ∧ C), and by ℓ(C). After the backward
    #: pass of the loss their gradients are the Eq. (9) flows.
    positive: tuple[torch.Tensor, torch.Tensor]
    negative: tuple[torch.Tensor, torch.Tensor]


def event_loss(call, targets, conditions, forward_targets, scored) -> EventLoss | None:
    """NLL(T | C) and NLL(B | C) under one joint and one condition C; None without scored variables.

    `forward_targets[d]` is the projected event B of document d, or None. The three log evidences
    share the condition's leaf banks; a field revealed in C passes no gradient to its potential.
    """
    if not any(scored):
        return None
    conditioned = call.conditioned(conditions, fixed_without_gradient=True)
    positive, negative = call.flow_leaves(), call.flow_leaves()
    denominator = call.log_evidence_conditioned(conditions, conditioned, negative)
    joint = [conjunction(target, condition) for target, condition in zip(targets, conditions, strict=True)]
    content = (denominator - call.log_evidence_conditioned(joint, conditioned, positive)) * denominator.new_tensor(scored)
    hidden = torch.zeros_like(content)
    rows = [row for row, target in enumerate(forward_targets) if target is not None]
    if rows:
        projected = [conjunction(target if target is not None else condition, condition)
                     for target, condition in zip(forward_targets, conditions, strict=True)]
        score = denominator - call.log_evidence_conditioned(projected, conditioned, positive)
        index = torch.tensor(rows, device=score.device)
        hidden = hidden.index_copy(0, index, score[index])
    return EventLoss(content, hidden, positive, negative)


def flow_update(event: EventLoss, call, scored, target_variables, documents) -> FlowUpdate:
    """Σ_d w(t_d)·F_d of this microbatch, read after the loss's backward pass.

    The loss carries 1/`documents`; the flows do not (`UpdateFlows::new`). Reach is the model's own:
    the flows of the all-hidden call over the scored documents.
    """
    positive = tuple(-documents * leaf.grad for leaf in event.positive)
    negative = tuple(documents * leaf.grad for leaf in event.negative)
    reach = call.reach([ChainEvidence.hidden(count) for count in call.counts], [float(flag) for flag in scored])
    return FlowUpdate(positive, negative, reach, sum(scored), sum(target_variables))


def role_pointer_loss(frame, facts, placements):
    """Direct argument supervision on the pointer head (H152) `[D]`.

    Per placed fact and role: −log Σ_alias p(start token) p(start byte | token) p(end token) p(end byte | token)
    over the role's exact aliases; a side the caller supplied is left out and its aliases are
    projected away before duplicates are removed. A value the model itself revealed is still scored.
    """
    heads, state = frame.heads, frame.state
    documents = len(placements)
    device = heads.relation_log_potential.device
    result = heads.relation_log_potential.new_zeros(documents)
    supplied, values = state.supplied.tolist(), state.values.tolist()
    alias = frame.encoded.boundary_alias_host
    entries = [[] for _ in range(4)]  # per field: (term, row, slot, token, byte)
    term_role, role_document = [], []
    for d, (document, placement) in enumerate(zip(frame.documents, placements, strict=True)):
        for q, fact in enumerate(placement):
            if fact is None:
                continue
            slot = document.slots[q]
            for role, pairs in enumerate((facts[d][fact].subjects, facts[d][fact].objects)):
                fields = (1 + 2 * role, 2 + 2 * role)
                free = [not supplied[document.row][slot][field] for field in fields]
                if not any(free):
                    continue
                seen = set()
                for pair in pairs:
                    if any(not side_free and values[document.row][slot][field] != alias[d][point.token - document.first][point.byte]
                           for side_free, field, point in zip(free, fields, pair)):
                        continue
                    projected = tuple(point if side_free else None for point, side_free in zip(pair, free))
                    if projected in seen:
                        continue
                    seen.add(projected)
                    for field, point in zip(fields, projected):
                        if point is not None:
                            entries[field - 1].append((len(term_role), document.row, slot, point.token, point.byte))
                    term_role.append(len(role_document))
                if not seen:
                    raise ValueError("placed fact has no legal pointer mention")
                role_document.append(d)
    if not role_document:
        return result
    terms = result.new_zeros(len(term_role))
    for field, own in enumerate(entries):
        if not own:
            continue
        term, row, slot, token, byte = (torch.tensor(column, device=device) for column in zip(*own))
        token_law = heads.endpoint_log_potential[field][row, slot].log_softmax(-1)
        logits = heads.byte_queries[field][row, slot] + heads.byte_source[row, token]
        byte_law = logits.masked_fill(frame.encoded.byte_outside[row, token], -torch.inf).log_softmax(-1)
        scores = token_law.gather(-1, token.unsqueeze(-1)).squeeze(-1) + byte_law.gather(-1, byte.unsqueeze(-1)).squeeze(-1)
        terms = terms.index_add(0, term, scores)
    roles = scatter_log_sum(terms.unsqueeze(-1), torch.tensor(term_role, device=device), len(role_document)).squeeze(-1)
    return result.index_add(0, torch.tensor(role_document, device=device), -roles.clamp_max(0))
